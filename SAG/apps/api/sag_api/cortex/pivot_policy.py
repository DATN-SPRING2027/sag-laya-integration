"""Deterministic Pivot Policy (Phase 5c): maps typed Gap -> recovery ProbeSpec[].

Strictly enforces R2:
  - May ONLY relax document filters that were inferred by the planner/KnowledgeMap
    (`system_inferred_filters=True`).
  - NEVER relaxes user-selected `@source` scope (`user_scoped_source_ids`) or ACL partitions.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sag_api.cortex.frame import extract_exact_identifiers
from sag_api.cortex.governor import MetacognitiveGovernor
from sag_api.cortex.ledger import EvidenceLedger
from sag_api.cortex.state import (
    AnswerSlot,
    CognitiveState,
    GapType,
    Plane,
    ProbeKind,
    ProbeSpec,
    SlotStatus,
)


def _already_tried_signature(state: CognitiveState) -> set[tuple[str, str]]:
    sigs: set[tuple[str, str]] = set()
    for p in state.probes:
        key_args = str(sorted((k, str(v)) for k, v in p.args.items() if k != "top_k"))
        sigs.add((p.kind.value, key_args))
    return sigs


def _slot_probes(state: CognitiveState, slot_id: str) -> list[ProbeSpec]:
    return [p for p in state.probes if slot_id in p.target_slots]


def plan_pivot_probes(
    state: CognitiveState,
    ledger: EvidenceLedger,
    governor: MetacognitiveGovernor,
    *,
    round_index: int,
) -> list[ProbeSpec]:
    """Deterministically turn active Gaps into targeted recovery ProbeSpecs."""
    slot_by_id = {s.id: s for s in state.frame.contract.slots}
    tried = _already_tried_signature(state)
    next_idx = len(state.probes) + 1
    proposed: list[ProbeSpec] = []

    def _new_id(prefix: str) -> str:
        nonlocal next_idx
        pid = f"piv_{prefix}_{round_index}_{next_idx}"
        next_idx += 1
        return pid

    def _enqueue(probe: ProbeSpec) -> bool:
        key_args = str(sorted((k, str(v)) for k, v in probe.args.items() if k != "top_k"))
        sig = (probe.kind.value, key_args)
        if sig in tried:
            return False
        tried.add(sig)
        proposed.append(probe)
        return True

    def _enqueue_sibling_expand(slot_obj: AnswerSlot, explicit_refs: list[str], prefix: str) -> None:
        """Expand top unexpanded doc unit (explicit ref, slot top hit, or sibling doc hit) in <150ms."""
        candidates = []
        for ref in explicit_refs[:2]:
            ev = ledger.resolve_ref(ref)
            if ev is not None and ev.namespace == "doc" and not ev.expanded and ev.unit_id:
                candidates.append(ev)
        if not candidates:
            slot_docs = [
                it
                for it in ledger.items_for_slot(slot_obj.id)
                if it.namespace == "doc" and not it.expanded and it.unit_id and not it.is_superseded
            ]
            pool = slot_docs or [
                it
                for it in ledger.items
                if it.namespace == "doc" and not it.expanded and it.unit_id and not it.is_superseded
            ]
            pool.sort(
                key=lambda it: (
                    it.rerank_score if it.rerank_score is not None else it.raw_retrieval_score,
                    it.confidence,
                ),
                reverse=True,
            )
            candidates = pool[:1]
        for ev in candidates[:1]:
            _enqueue(
                ProbeSpec(
                    id=_new_id(prefix),
                    kind=ProbeKind.EXPAND,
                    args={"unit_id": ev.unit_id, "before": 3, "after": 5},
                    target_slots=[slot_obj.id],
                    cost_estimate=0.5,
                    round_index=round_index,
                )
            )

    for gap in state.gaps:
        if gap.resolved:
            continue
        slot: AnswerSlot | None = slot_by_id.get(gap.slot_id)
        if slot is None or slot.status == SlotStatus.UNANSWERABLE:
            continue
        prior_slot_probes = _slot_probes(state, slot.id)

        if gap.type == GapType.EMPTY:
            # Step 1 (R2): relax ONLY system-inferred document filters, NEVER user @source or ACL!
            last_inferred = next(
                (p for p in reversed(prior_slot_probes) if p.kind == ProbeKind.SEMANTIC and p.system_inferred_filters),
                None,
            )
            if last_inferred is not None:
                relaxed_args = {k: v for k, v in last_inferred.args.items() if k != "documents"}
                relaxed_args["top_k"] = 12
                if _enqueue(
                    ProbeSpec(
                        id=_new_id("relax"),
                        kind=ProbeKind.SEMANTIC,
                        args=relaxed_args,
                        target_slots=[slot.id],
                        cost_estimate=1.5,
                        system_inferred_filters=False,
                        round_index=round_index,
                    )
                ):
                    continue

            # Step 2: widen mode to global_topic + relax temporal to atemporal
            added_global = _enqueue(
                ProbeSpec(
                    id=_new_id("glob"),
                    kind=ProbeKind.SEMANTIC,
                    args={
                        "query": slot.question,
                        "mode": "global_topic",
                        "temporal_mode": "atemporal",
                        "top_k": 14,
                    },
                    target_slots=[slot.id],
                    cost_estimate=1.5,
                    round_index=round_index,
                )
            )
            # Step 3: if even global_topic was already tried and still EMPTY -> mark unanswerable!
            if not added_global:
                slot.status = SlotStatus.UNANSWERABLE
                gap.resolved = True

        elif gap.type == GapType.SUPERSEDED_TOP:
            slot_items = ledger.items_for_slot(slot.id)
            sup_uids = [it.unit_id for it in slot_items if it.is_superseded and it.unit_id][:4]
            sup_vids = [it.document_version_id for it in slot_items if it.is_superseded and it.document_version_id][:4]
            if sup_uids or sup_vids:
                _enqueue(
                    ProbeSpec(
                        id=_new_id("lin"),
                        kind=ProbeKind.LINEAGE_CHECK,
                        args={"unit_ids": sup_uids, "version_ids": sup_vids, "limit": 10},
                        target_slots=[slot.id],
                        cost_estimate=0.8,
                        round_index=round_index,
                    )
                )
            _enqueue(
                ProbeSpec(
                    id=_new_id("cur"),
                    kind=ProbeKind.SEMANTIC,
                    args={
                        "query": slot.question,
                        "mode": "temporal",
                        "temporal_mode": "current_effective",
                        "as_of": datetime.now(UTC).isoformat(),
                        "top_k": 10,
                    },
                    target_slots=[slot.id],
                    cost_estimate=1.5,
                    round_index=round_index,
                )
            )

        elif gap.type == GapType.CONFLICT:
            slot_items = ledger.items_for_slot(slot.id)
            uids = [it.unit_id for it in slot_items[:4] if it.unit_id]
            vids = list(dict.fromkeys(it.document_version_id for it in slot_items[:4] if it.document_version_id))
            if uids or vids:
                _enqueue(
                    ProbeSpec(
                        id=_new_id("cfl"),
                        kind=ProbeKind.LINEAGE_CHECK,
                        args={"unit_ids": uids, "version_ids": vids, "limit": 12},
                        target_slots=[slot.id],
                        cost_estimate=0.8,
                        round_index=round_index,
                    )
                )
            # Also read both sides if known conflicts name specific peer documents
            for kc in state.knowledge_map.known_conflicts[:2]:
                for doc_key in ("source_doc", "target_doc"):
                    dname = str(kc.get(doc_key) or "").strip()
                    if dname:
                        _enqueue(
                            ProbeSpec(
                                id=_new_id("rd"),
                                kind=ProbeKind.READ_SECTION,
                                args={"document": dname},
                                target_slots=[slot.id],
                                cost_estimate=0.9,
                                round_index=round_index,
                            )
                        )

        elif gap.type == GapType.TRUNCATED:
            for ref in gap.related_refs[:2]:
                ev = ledger.resolve_ref(ref)
                if ev is None or ev.expanded or not ev.unit_id:
                    continue
                _enqueue(
                    ProbeSpec(
                        id=_new_id("exp"),
                        kind=ProbeKind.EXPAND,
                        args={"unit_id": ev.unit_id, "before": 3, "after": 3},
                        target_slots=[slot.id],
                        cost_estimate=0.6,
                        round_index=round_index,
                    )
                )

        elif gap.type == GapType.BRIDGE_NEEDED:
            bridges: list[str] = list(slot.bridge_entities)
            if slot.depends_on_slot and slot.depends_on_slot in slot_by_id:
                parent = slot_by_id[slot.depends_on_slot]
                bridges.extend(parent.bridge_entities)
                # Also extract exact IDs surfaced in parent slot's evidence!
                for parent_ev in ledger.items_for_slot(parent.id)[:3]:
                    bridges.extend(extract_exact_identifiers(parent_ev.content)[:3])
            for ev in ledger.items_for_slot(slot.id)[:3]:
                bridges.extend(extract_exact_identifiers(ev.content)[:3])
            clean_bridges = list(dict.fromkeys(b.strip() for b in bridges if b.strip()))[:4]
            if clean_bridges:
                bridge_query = f"{' '.join(clean_bridges[:2])} {slot.question}".strip()
                _enqueue(
                    ProbeSpec(
                        id=_new_id("brg"),
                        kind=ProbeKind.SEMANTIC,
                        args={
                            "query": bridge_query,
                            "mode": "multi_hop",
                            "entities": clean_bridges,
                            "top_k": 10,
                        },
                        target_slots=[slot.id],
                        cost_estimate=1.5,
                        round_index=round_index,
                    )
                )
                # Also grep the primary bridge code directly if it looks like an artifact ID
                for ident in extract_exact_identifiers(" ".join(clean_bridges))[:2]:
                    _enqueue(
                        ProbeSpec(
                            id=_new_id("bgrep"),
                            kind=ProbeKind.EXACT_GREP,
                            args={"pattern": ident, "limit": 10},
                            target_slots=[slot.id],
                            cost_estimate=0.7,
                            round_index=round_index,
                        )
                    )

        elif gap.type == GapType.COVERAGE_GAP:
            extra_terms = " ".join(gap.missing_terms[:4]).strip()
            q = f"{slot.question} {extra_terms}".strip() if extra_terms else slot.question
            _enqueue(
                ProbeSpec(
                    id=_new_id("cov"),
                    kind=ProbeKind.SEMANTIC,
                    args={"query": q, "mode": "multi_hop", "top_k": 12},
                    target_slots=[slot.id],
                    cost_estimate=1.5,
                    round_index=round_index,
                )
            )
            _enqueue_sibling_expand(slot, list(gap.related_refs), "cexp")

        elif gap.type == GapType.CARDINALITY:
            if not state.knowledge_map.documents:
                _enqueue(
                    ProbeSpec(
                        id=_new_id("cat"),
                        kind=ProbeKind.CATALOG,
                        args={"limit": 100},
                        target_slots=[slot.id],
                        cost_estimate=0.5,
                        round_index=round_index,
                    )
                )
            # Exact-prefix grep for requirement/test tables (e.g. FR-PAY-, FT-PAY-, RISK-)
            for ident in extract_exact_identifiers(f"{slot.question} {state.frame.standalone_query}")[:2]:
                _enqueue(
                    ProbeSpec(
                        id=_new_id("cgrep"),
                        kind=ProbeKind.EXACT_GREP,
                        args={"pattern": ident, "limit": 20},
                        target_slots=[slot.id],
                        cost_estimate=0.7,
                        round_index=round_index,
                    )
                )
            # Read top unread relevant documents from catalog
            seen_docs = {it.document_name.casefold() for it in ledger.items_for_slot(slot.id)}
            for doc in state.knowledge_map.documents:
                fname = str(doc.get("filename") or "").strip()
                if not fname or fname.casefold() in seen_docs:
                    continue
                if any(
                    kw in fname.casefold()
                    for kw in ("matrix", "annex", "index", "register", "catalog", "report")
                ):
                    if _enqueue(
                        ProbeSpec(
                            id=_new_id("cread"),
                            kind=ProbeKind.READ_SECTION,
                            args={"document": fname},
                            target_slots=[slot.id],
                            cost_estimate=0.9,
                            round_index=round_index,
                        )
                    ):
                        break

        elif gap.type == GapType.OPS_MISSING and Plane.OPS in state.frame.planes:
            _enqueue(
                ProbeSpec(
                    id=_new_id("ops"),
                    kind=ProbeKind.DELEGATE_REACT,
                    args={"goal": slot.question, "max_turns": 4},
                    target_slots=[slot.id],
                    cost_estimate=3.0,
                    round_index=round_index,
                )
            )

        elif gap.type == GapType.PROBE_FAILED:
            # Retry once with narrowed top_k=6
            failed_retries = sum(
                1 for p in prior_slot_probes if p.id.startswith("piv_retry_")
            )
            if failed_retries == 0 and slot.plane == Plane.DOCS:
                _enqueue(
                    ProbeSpec(
                        id=_new_id("retry"),
                        kind=ProbeKind.SEMANTIC,
                        args={"query": slot.question, "top_k": 6},
                        target_slots=[slot.id],
                        cost_estimate=1.2,
                        round_index=round_index,
                    )
                )
            gap.resolved = True

        elif gap.type in {GapType.WEAK, GapType.UNVERIFIED_CLAIM}:
            # Try exact grep on identifiers in missing detail or slot, plus rewritten semantic query
            missing_ids = extract_exact_identifiers(f"{gap.detail} {slot.question}")
            for ident in missing_ids[:2]:
                _enqueue(
                    ProbeSpec(
                        id=_new_id("wgrep"),
                        kind=ProbeKind.EXACT_GREP,
                        args={"pattern": ident, "limit": 12},
                        target_slots=[slot.id],
                        cost_estimate=0.7,
                        round_index=round_index,
                    )
                )
            focus = gap.detail.strip()
            rewritten = f"{slot.question} {focus}".strip() if focus and len(focus) < 120 else slot.question
            _enqueue(
                ProbeSpec(
                    id=_new_id("wsem"),
                    kind=ProbeKind.SEMANTIC,
                    args={"query": rewritten, "mode": "multi_hop", "top_k": 12},
                    target_slots=[slot.id],
                    cost_estimate=1.5,
                    round_index=round_index,
                )
            )
            _enqueue_sibling_expand(slot, list(gap.related_refs), "wexp")

    return governor.admit_probes(proposed)
