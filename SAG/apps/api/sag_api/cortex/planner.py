"""Investigation Planner (Phase 3): deterministic DAG templates + Governor cost admission.

Generates typed ProbeSpecs for uncovered AnswerSlots using KnowledgeMap hints,
exact-identifier grep probes, temporal/lineage probes, and operational delegation.
"""

from __future__ import annotations

import unicodedata
from typing import Any

from sag_api.cortex.governor import MetacognitiveGovernor
from sag_api.cortex.ledger import EvidenceLedger
from sag_api.cortex.state import (
    AnswerSlot,
    CardinalityKind,
    CognitiveState,
    GapType,
    Plane,
    ProbeKind,
    ProbeSpec,
    RiskLevel,
    SlotStatus,
)
from sag_api.cortex.trace import ProbePolicyStats, get_probe_policy_stats

_PROBE_COSTS: dict[ProbeKind, float] = {
    ProbeKind.SEMANTIC: 1.5,
    ProbeKind.EXACT_GREP: 0.7,
    ProbeKind.EXPAND: 0.6,
    ProbeKind.READ_SECTION: 0.9,
    ProbeKind.CATALOG: 0.5,
    ProbeKind.LINEAGE_CHECK: 0.8,
    ProbeKind.DELEGATE_REACT: 3.0,
    ProbeKind.OUTLINE: 0.4,
    ProbeKind.ENTITY_HOP: 1.0,
}


def _match_map_documents(slot: AnswerSlot, state: CognitiveState) -> list[str]:
    """Infer candidate filenames from KnowledgeMap when filenames clearly overlap slot tokens."""
    if not state.knowledge_map.documents:
        return []
    text = unicodedata.normalize("NFC", f"{slot.question} {' '.join(state.frame.entities)}").casefold()
    matched: list[str] = []
    for doc in state.knowledge_map.documents:
        fname = str(doc.get("filename") or "").strip()
        if not fname:
            continue
        stem = unicodedata.normalize("NFC", fname.rsplit(".", 1)[0]).casefold()
        tokens = [tok for tok in stem.replace("-", "_").split("_") if len(tok) >= 3]
        hits = sum(1 for tok in tokens if tok in text)
        if hits >= 2 or (len(tokens) == 1 and tokens[0] in text):
            matched.append(fname)
    return matched[:3]


def _semantic_mode_for_slot(slot: AnswerSlot, state: CognitiveState) -> str | None:
    shape = state.frame.contract.shape
    t_mode = state.frame.time_anchor.mode
    if t_mode in {"current_effective", "change_lineage", "past_point"}:
        return "temporal"
    if shape in {"causal", "multi_facet_compare"} or slot.depends_on_slot:
        return "multi_hop"
    if slot.expected_cardinality == CardinalityKind.EXHAUSTIVE:
        return "global_topic"
    return None


def build_investigation_dag(
    state: CognitiveState,
    governor: MetacognitiveGovernor,
    *,
    ledger: EvidenceLedger | None = None,
    round_index: int = 1,
    stats: ProbePolicyStats | None = None,
) -> list[ProbeSpec]:
    """Compile a typed Investigation DAG for all open/conflicted slots that need evidence."""
    policy_stats = stats or get_probe_policy_stats()
    existing_sig = {
        (p.kind, str(sorted(p.args.items())), tuple(p.target_slots))
        for p in state.probes
    }
    next_idx = len(state.probes) + 1
    candidates: list[ProbeSpec] = []
    slot_primary_probe: dict[str, str] = {}

    def _new_id(prefix: str) -> str:
        nonlocal next_idx
        pid = f"{prefix}_{round_index}_{next_idx}"
        next_idx += 1
        return pid

    def _add(probe: ProbeSpec) -> None:
        sig = (probe.kind, str(sorted(probe.args.items())), tuple(probe.target_slots))
        if sig in existing_sig:
            return
        existing_sig.add(sig)
        candidates.append(probe)

    frame = state.frame
    contract_shape = frame.contract.shape

    # If Probe-first already surfaced superseded or conflicting units, schedule LINEAGE_CHECK immediately in Phase 3!
    if Plane.DOCS in frame.planes and ledger is not None:
        has_lineage_trigger = (
            contract_shape == "change_lineage"
            or any(
                g.type in {GapType.SUPERSEDED_TOP, GapType.CONFLICT} and not g.resolved
                for g in state.gaps
            )
        )
        if has_lineage_trigger:
            flagged_uids = [
                it.unit_id
                for it in ledger.items
                if it.namespace == "doc"
                and it.unit_id
                and (
                    it.is_superseded
                    or str(it.conflict_status or "").upper() in {"ACTIVE_CONFLICT", "SUPERSEDED_BY_UNIT"}
                )
            ][:4]
            flagged_vids = list(
                dict.fromkeys(
                    it.document_version_id
                    for it in ledger.items
                    if it.namespace == "doc"
                    and it.document_version_id
                    and (
                        it.is_superseded
                        or str(it.conflict_status or "").upper() in {"ACTIVE_CONFLICT", "SUPERSEDED_BY_UNIT"}
                    )
                )
            )[:4]
            if flagged_uids or flagged_vids:
                doc_slot_ids = [s.id for s in frame.contract.slots if s.plane == Plane.DOCS]
                _add(
                    ProbeSpec(
                        id=_new_id("lin"),
                        kind=ProbeKind.LINEAGE_CHECK,
                        args={"unit_ids": flagged_uids, "version_ids": flagged_vids, "limit": 12},
                        target_slots=doc_slot_ids or ["s1"],
                        cost_estimate=_PROBE_COSTS[ProbeKind.LINEAGE_CHECK],
                        round_index=round_index,
                    )
                )

    # Catalog probe upfront if exhaustive count/list or document_list and CATALOG hasn't run yet.
    # (Even if Orient populated KnowledgeMap.documents, CATALOG must still run once for document_list
    # so authoritative catalog sections & citations enter EvidenceLedger!)
    already_ran_catalog = any(p.kind == ProbeKind.CATALOG for p in state.probes)
    is_doc_inventory_query = contract_shape in {"document_list", "exhaustive_count"}
    if (
        Plane.DOCS in frame.planes
        and not already_ran_catalog
        and (
            is_doc_inventory_query
            or (
                frame.contract.cardinality == CardinalityKind.EXHAUSTIVE
                and not state.knowledge_map.documents
            )
        )
    ):
        all_doc_slots = [s.id for s in frame.contract.slots if s.plane == Plane.DOCS]
        if all_doc_slots:
            _add(
                ProbeSpec(
                    id=_new_id("cat"),
                    kind=ProbeKind.CATALOG,
                    args={"limit": 100},
                    target_slots=all_doc_slots,
                    cost_estimate=_PROBE_COSTS[ProbeKind.CATALOG],
                    round_index=round_index,
                )
            )

    # Exact-identifier grep probes for explicit IDs (FR-*, FT-*, RISK-*, ADR-*, HTTP 409)
    if Plane.DOCS in frame.planes and frame.exact_identifiers:
        for ident in frame.exact_identifiers[:3]:
            target_slots = [
                s.id
                for s in frame.contract.slots
                if s.plane == Plane.DOCS and ident.casefold() in s.question.casefold()
            ]
            if not target_slots:
                target_slots = [s.id for s in frame.contract.slots if s.plane == Plane.DOCS][:2]
            if target_slots:
                _add(
                    ProbeSpec(
                        id=_new_id("grep"),
                        kind=ProbeKind.EXACT_GREP,
                        args={"pattern": ident, "limit": 12},
                        target_slots=target_slots,
                        cost_estimate=_PROBE_COSTS[ProbeKind.EXACT_GREP],
                        round_index=round_index,
                    )
                )

    ops_slots: list[AnswerSlot] = []
    for slot in frame.contract.slots:
        if slot.status == SlotStatus.UNANSWERABLE:
            continue
        if slot.coverage >= governor.budget.coverage_threshold and slot.status != SlotStatus.CONFLICTED:
            continue

        if slot.plane == Plane.OPS:
            ops_slots.append(slot)
            continue

        if slot.plane != Plane.DOCS:
            continue

        # On pure document_list queries, CATALOG already returns every authorized READY document
        # with human display title + top headings; avoid redundant Round-1 semantic fan-out.
        if contract_shape == "document_list" and any(p.kind == ProbeKind.CATALOG for p in candidates):
            continue

        depends: list[str] = []
        if slot.depends_on_slot and slot.depends_on_slot in slot_primary_probe:
            depends.append(slot_primary_probe[slot.depends_on_slot])

        mode = _semantic_mode_for_slot(slot, state)
        inferred_docs = _match_map_documents(slot, state)
        args: dict[str, Any] = {
            "query": slot.question,
            "top_k": 12 if slot.expected_cardinality == CardinalityKind.EXHAUSTIVE else 10,
        }
        if mode:
            args["mode"] = mode
        if frame.time_anchor.mode != "atemporal":
            args["temporal_mode"] = frame.time_anchor.mode
        if frame.time_anchor.as_of is not None:
            args["as_of"] = frame.time_anchor.as_of.isoformat()
        if frame.entities:
            args["entities"] = list(frame.entities[:8])
        if inferred_docs:
            args["documents"] = inferred_docs

        pid = _new_id("sem")
        slot_primary_probe[slot.id] = pid
        _add(
            ProbeSpec(
                id=pid,
                kind=ProbeKind.SEMANTIC,
                args=args,
                depends_on=depends,
                target_slots=[slot.id],
                cost_estimate=_PROBE_COSTS[ProbeKind.SEMANTIC],
                system_inferred_filters=bool(inferred_docs),
                round_index=round_index,
            )
        )

    # Coalesce ALL open operational slots into ONE single DELEGATE_REACT execution so Python
    # execute_code fetches tasks/members once in parallel via asyncio.gather instead of spawning
    # multiple competing ReAct sub-agents.
    if ops_slots:
        combined_goal = (
            ops_slots[0].question
            if len(ops_slots) == 1
            else "\n".join(f"- ({s.id}) {s.question}" for s in ops_slots)
        )
        _add(
            ProbeSpec(
                id=_new_id("ops"),
                kind=ProbeKind.DELEGATE_REACT,
                args={
                    "goal": combined_goal,
                    "max_turns": 3 if frame.risk == RiskLevel.WRITE else 2,
                    "expect_write": frame.risk == RiskLevel.WRITE,
                },
                target_slots=[s.id for s in ops_slots],
                cost_estimate=_PROBE_COSTS[ProbeKind.DELEGATE_REACT],
                round_index=round_index,
            )
        )

    # Order independent probes by empirical ProbePolicyStats yield (preserving dependencies)
    candidates.sort(
        key=lambda p: (
            bool(p.depends_on),
            -policy_stats.yield_score(contract_shape, p.kind),
            p.cost_estimate,
        )
    )
    # Policy/write risk gets priority budget without exceeding governor cap
    if frame.risk in {RiskLevel.POLICY, RiskLevel.WRITE} and not candidates:
        return []
    return governor.admit_probes(candidates)
