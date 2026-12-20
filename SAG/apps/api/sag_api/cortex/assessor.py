"""Coverage Assessor (Phase 5a deterministic + 5b conditional narrow LLM assess).

Enforces invariant I7: LLM semantic assessment may ONLY lower slot coverage,
NEVER raise it above the deterministic evidence ceiling.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from sag_api.core.config import settings
from sag_api.core.logging import get_logger
from sag_api.cortex.frame import _call_narrow_json_operator
from sag_api.cortex.governor import MetacognitiveGovernor
from sag_api.cortex.ledger import EvidenceLedger
from sag_api.cortex.state import (
    AnswerSlot,
    CardinalityKind,
    CognitiveState,
    CortexPhase,
    EvidenceItem,
    Gap,
    GapType,
    Plane,
    SlotStatus,
)
from sag_api.services.cognitive_router import evaluate_gear2_escalation

log = get_logger("cortex.assessor")

_BRIDGE_ROLES = frozenset({"IMPACT_DOWNSTREAM", "CAUSAL_UPSTREAM", "LINEAGE_SUPERSEDED", "ENTITY_BRIDGE"})
_SENTENCE_END_RE = re.compile(r"[.!?。！？\"'\)\]…]\s*$")


class _SlotAssessItem(BaseModel):
    slot_id: str
    answers: str = "partial"  # yes | partial | no
    missing: str = ""
    bridge_entities: list[str] = Field(default_factory=list)
    expand_refs: list[str] = Field(default_factory=list)


class _AssessPayload(BaseModel):
    slots: list[_SlotAssessItem] = Field(default_factory=list)


def _looks_truncated(item: EvidenceItem) -> bool:
    if item.expanded:
        return False
    if item.truncated:
        return True
    txt = (item.content or "").strip()
    if len(txt) < 120:
        return False
    if txt.endswith("...") or txt.endswith("…"):
        return True
    # Cut mid-sentence (does not end with sentence punctuation and isn't a markdown table row)
    last_line = txt.splitlines()[-1].strip()
    if last_line and not last_line.startswith("|") and not _SENTENCE_END_RE.search(last_line):
        return True
    return False


def _detect_deterministic_gaps_for_slot(
    slot: AnswerSlot,
    *,
    items: list[EvidenceItem],
    slot_stats: list[dict[str, Any]],
    state: CognitiveState,
    tau: float,
) -> list[Gap]:
    """0ms deterministic gap detection reusing SAG v2 escalation signals."""
    gaps: list[Gap] = []
    if slot.status == SlotStatus.UNANSWERABLE:
        return gaps

    if slot.plane == Plane.OPS:
        has_ops = any(it.namespace == "ops" for it in items)
        if not has_ops:
            # Session chat/voice context [S#] must NEVER satisfy a live operational slot
            slot.coverage = 0.0
            slot.status = SlotStatus.OPEN
            gaps.append(Gap(slot_id=slot.id, type=GapType.OPS_MISSING, detail="No operational record fetched"))
        return gaps

    if not items:
        gaps.append(Gap(slot_id=slot.id, type=GapType.EMPTY, detail="Zero verified evidence items"))
        return gaps

    # Sort by raw retrieval / rerank score to inspect top hits
    ranked = sorted(
        items,
        key=lambda it: (
            it.rerank_score if it.rerank_score is not None else it.raw_retrieval_score,
            it.confidence,
        ),
        reverse=True,
    )
    top_item = ranked[0]

    # 1) SUPERSEDED_TOP
    if top_item.is_superseded or str(top_item.conflict_status or "").upper() == "SUPERSEDED_BY_UNIT":
        gaps.append(
            Gap(
                slot_id=slot.id,
                type=GapType.SUPERSEDED_TOP,
                detail=f"Top hit [{top_item.ref}] ({top_item.document_name}) is superseded",
                related_refs=[top_item.ref],
            )
        )

    # 2) CONFLICT (from metadata, lineage edges, or known_conflicts in KnowledgeMap)
    conflict_refs = [
        it.ref
        for it in ranked
        if str(it.conflict_status or "").strip().upper() == "ACTIVE_CONFLICT"
    ]
    slot_unit_ids = {it.unit_id for it in ranked}
    has_contradicts_edge = any(
        e.edge_type == "CONTRADICTS"
        and (e.source_unit_id in slot_unit_ids or e.target_unit_id in slot_unit_ids)
        for e in state.lineage_edges
    )
    if conflict_refs or has_contradicts_edge:
        slot.status = SlotStatus.CONFLICTED
        gaps.append(
            Gap(
                slot_id=slot.id,
                type=GapType.CONFLICT,
                detail="Active conflict detected among retrieved units",
                related_refs=conflict_refs or [top_item.ref],
            )
        )

    # 3) Reuse SAG Propagation v2 escalation check (coverage gap & multi-hop bridges)
    raw_sections = [it.raw_section for it in ranked if it.raw_section is not None]
    merged_stats = slot_stats[-1] if slot_stats else {}
    _should_esc, esc_reasons = evaluate_gear2_escalation(
        sections=raw_sections,
        stats=merged_stats,
        evidence_status="sufficient" if slot.coverage >= tau else "weak",
    )
    if "COVERAGE_GAP" in esc_reasons:
        routing = merged_stats.get("routing") if isinstance(merged_stats, Mapping) else None
        prop_v2 = routing.get("propagation_v2") if isinstance(routing, Mapping) else None
        missing_terms: list[str] = []
        if isinstance(prop_v2, Mapping):
            raw_terms = prop_v2.get("uncovered_terms") or prop_v2.get("residual_terms") or ()
            missing_terms = [str(t).strip() for t in raw_terms if str(t).strip()][:6]
        gaps.append(
            Gap(
                slot_id=slot.id,
                type=GapType.COVERAGE_GAP,
                detail="Propagation v2 reported lexical/semantic coverage gap",
                missing_terms=missing_terms,
            )
        )

    # 4) BRIDGE_NEEDED
    has_bridge_role = any(
        str(it.evidence_role or "").strip().upper() in _BRIDGE_ROLES for it in ranked[:4]
    )
    if (
        ("MULTI_HOP_BRIDGE" in esc_reasons or has_bridge_role or slot.depends_on_slot is not None)
        and slot.coverage < tau
    ):
        gaps.append(
            Gap(
                slot_id=slot.id,
                type=GapType.BRIDGE_NEEDED,
                detail="Multi-hop bridge evidence required to resolve slot",
                related_refs=[it.ref for it in ranked[:2]],
            )
        )

    # 5) TRUNCATED
    trunc_refs = [it.ref for it in ranked[:3] if _looks_truncated(it)]
    if trunc_refs and slot.coverage < tau:
        gaps.append(
            Gap(
                slot_id=slot.id,
                type=GapType.TRUNCATED,
                detail="Top excerpt appears truncated mid-clause",
                related_refs=trunc_refs[:2],
            )
        )

    # 6) CARDINALITY (exhaustive list / count)
    if slot.expected_cardinality == CardinalityKind.EXHAUSTIVE:
        distinct_docs = {it.document_id or it.document_name for it in ranked}
        expected_min = min(len(state.knowledge_map.documents), 4) if state.knowledge_map.documents else 2
        if len(distinct_docs) < expected_min and slot.coverage < tau:
            gaps.append(
                Gap(
                    slot_id=slot.id,
                    type=GapType.CARDINALITY,
                    detail=f"Only {len(distinct_docs)} distinct docs retrieved for exhaustive slot",
                )
            )

    # 7) WEAK (generic fallback when coverage < tau and no specific structural gap captured)
    if slot.coverage < tau and not gaps:
        gaps.append(
            Gap(
                slot_id=slot.id,
                type=GapType.WEAK,
                detail=f"Slot coverage {slot.coverage:.2f} below threshold {tau:.2f}",
                related_refs=[top_item.ref],
            )
        )

    return gaps


async def assess_state(
    state: CognitiveState,
    ledger: EvidenceLedger,
    governor: MetacognitiveGovernor,
    *,
    stats_by_slot: Mapping[str, list[dict[str, Any]]] | None = None,
    llm: Any = None,
    use_llm_assess: bool = True,
) -> list[Gap]:
    """Phase 5a (0ms deterministic) + 5b (conditional lower-only LLM assess, I7)."""
    tau = governor.budget.coverage_threshold
    slot_stats_map = stats_by_slot or {}

    # Score every slot in parallel (reranker + deterministic hard rules)
    await asyncio.gather(
        *(ledger.score_slot(slot, budget=state.budget) for slot in state.frame.contract.slots)
    )

    # Keep unresolved PROBE_FAILED / UNVERIFIED_CLAIM gaps from current round; recompute coverage gaps cleanly
    retained_gaps = [
        g
        for g in state.gaps
        if not g.resolved and g.type in {GapType.PROBE_FAILED, GapType.UNVERIFIED_CLAIM}
    ]
    new_gaps: list[Gap] = list(retained_gaps)

    slots_for_llm: list[AnswerSlot] = []
    for slot in state.frame.contract.slots:
        items = ledger.items_for_slot(slot.id)
        det_gaps = _detect_deterministic_gaps_for_slot(
            slot,
            items=items,
            slot_stats=list(slot_stats_map.get(slot.id, ())),
            state=state,
            tau=tau,
        )
        new_gaps.extend(det_gaps)
        has_hard_gap = any(
            g.type in {GapType.EMPTY, GapType.CONFLICT, GapType.SUPERSEDED_TOP, GapType.OPS_MISSING}
            for g in det_gaps
        )
        if not has_hard_gap and slot.coverage >= tau and slot.status != SlotStatus.CONFLICTED:
            slot.status = SlotStatus.COVERED
        # Skip LLM assess on pure document_list once authoritative CATALOG completed
        catalog_completed = (
            state.frame.contract.shape == "document_list"
            and any(p.kind.value == "catalog" and p.status.value == "completed" for p in state.probes)
            and bool(state.knowledge_map.documents)
        )
        if catalog_completed and slot.plane == Plane.DOCS:
            slot.coverage = 1.0
            slot.status = SlotStatus.COVERED
            continue
        if slot.plane == Plane.OPS and any(it.namespace == "ops" for it in items):
            slot.coverage = max(slot.coverage, tau)
            slot.status = SlotStatus.COVERED
            continue
        # Trigger conditional LLM semantic check only when evidence exists and isn't already obviously empty/conflicted
        if (
            use_llm_assess
            and llm is not None
            and items
            and not has_hard_gap
            and slot.deterministic_ceiling >= 0.35
            and not governor.is_budget_exhausted(reserve_for_synthesis_s=3.0)
        ):
            slots_for_llm.append(slot)

    # Phase 5b: Conditional narrow LLM assess obeying I7 (LLM can ONLY lower coverage, never raise!)
    if slots_for_llm and llm is not None:
        per_slot_budget = min(1000, max(500, 3200 // max(1, len(slots_for_llm))))
        slot_blocks: list[str] = []
        for s in slots_for_llm:
            ev_text = ledger.render_for_reasoning(slot_id=s.id, token_budget=per_slot_budget)
            slot_blocks.append(f"### Slot {s.id}: {s.question}\n{ev_text}")
        messages = [
            {
                "role": "system",
                "content": (
                    "You are Cortex Coverage Assessor. For each slot, check whether the Evidence ACTUALLY answers "
                    "the slot question directly and completely. Return ONLY JSON:\n"
                    '{"slots": [{"slot_id": "s1", "answers": "yes"|"partial"|"no", '
                    '"missing": "<concise missing fact or empty>", '
                    '"bridge_entities": ["<discovered entity name>"], '
                    '"expand_refs": ["u1"]}]}\n'
                    "Rules:\n"
                    "- Be strict: if a required sub-question, number, or condition is missing from Evidence, "
                    "set answers='partial' or 'no' and specify missing.\n"
                    "- Write `missing` concisely in the SAME language as Original question (Vietnamese when the question is Vietnamese).\n"
                    "- Extract exact bridge_entities discovered in Evidence so dependent slots can search them."
                ),
            },
            {
                "role": "user",
                "content": f"Original question: {state.frame.standalone_query}\n\n" + "\n\n".join(slot_blocks),
            },
        ]
        timeout_s = min(
            float(getattr(settings, "cortex_operator_timeout_seconds", 18.0)),
            max(2.0, governor.remaining_seconds() - 2.0),
        )
        fast_model = getattr(settings, "cortex_fast_model", None)
        state.budget.llm_calls += 1
        parsed = await _call_narrow_json_operator(
            llm,
            messages,
            component="cortex_assess",
            timeout_seconds=timeout_s,
            model_override=fast_model,
        )
        if parsed is not None:
            try:
                payload = _AssessPayload.model_validate(parsed)
                slot_by_id = {s.id: s for s in state.frame.contract.slots}
                for item in payload.slots:
                    slot = slot_by_id.get(item.slot_id)
                    if slot is None:
                        continue
                    ans = item.answers.strip().lower()
                    if item.bridge_entities:
                        slot.bridge_entities = list(
                            dict.fromkeys(
                                [*slot.bridge_entities, *(b.strip() for b in item.bridge_entities if b.strip())]
                            )
                        )[:6]
                    # Invariant I7: LLM may ONLY lower coverage, NEVER raise above deterministic_ceiling!
                    if ans == "no":
                        slot.coverage = round(min(slot.deterministic_ceiling, 0.25), 4)
                        slot.status = SlotStatus.OPEN
                        slot.missing_detail = item.missing.strip()
                        new_gaps.append(
                            Gap(
                                slot_id=slot.id,
                                type=GapType.WEAK,
                                detail=item.missing.strip() or "Evidence does not answer slot directly",
                                related_refs=list(item.expand_refs[:2]),
                            )
                        )
                    elif ans == "partial":
                        lowered = min(slot.deterministic_ceiling, max(0.0, tau - 0.15))
                        slot.coverage = round(lowered, 4)
                        slot.status = SlotStatus.OPEN
                        slot.missing_detail = item.missing.strip()
                        gap_type = GapType.TRUNCATED if item.expand_refs else GapType.WEAK
                        new_gaps.append(
                            Gap(
                                slot_id=slot.id,
                                type=gap_type,
                                detail=item.missing.strip() or "Evidence partially covers slot",
                                related_refs=list(item.expand_refs[:2]),
                            )
                        )
                    else:
                        # "yes": clamp strictly to deterministic_ceiling (never raise!)
                        slot.coverage = round(min(slot.coverage, slot.deterministic_ceiling), 4)
                        if slot.coverage >= tau and slot.status != SlotStatus.CONFLICTED:
                            slot.status = SlotStatus.COVERED
            except ValidationError:
                state.budget.mark_degraded("assess_schema_validation_failed")
        else:
            state.budget.mark_degraded("assess_operator_fallback")

    state.gaps = new_gaps
    mean_cov = round(state.mean_required_coverage(), 4)
    state.coverage_history.append(mean_cov)
    state.record_trace(
        CortexPhase.ASSESSING,
        "assess",
        details={
            "mean_coverage": mean_cov,
            "gap_types": [g.type.value for g in new_gaps],
        },
    )
    return new_gaps
