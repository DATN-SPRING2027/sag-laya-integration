"""Cortex Controller: full typed state machine replacing ad-hoc prompt loops.

State transitions:
  Framing (+ parallel Probe-first, R1)
    -> FastPath (System 1: measured coverage >= tau on single low-risk slot)
    -> Orienting (Lazy, ACL-partition-cached KnowledgeMap, R3/I2)
    -> Planning (Typed Investigation DAG)
    -> Gathering (Parallel DAG waves)
    -> Assessing (0ms deterministic + lower-only LLM assess, I7)
    <-> Pivoting (Deterministic GapType -> ProbeSpec, never relaxing user @source, R2)
    -> Reasoning + Composing (Combined claims+compose + R4 ConflictResolver, I3)
    -> Verifying (0ms gate + claim repair; loops back to Pivoting if budget permits)
    -> Done / PartialDone (Anytime guarantee + M4 claim.verified events + ProbePolicyStats)
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from sag_api.core.logging import get_logger
from sag_api.cortex.assessor import assess_state
from sag_api.cortex.executor import ProbeEventCallback, ProbeExecutor
from sag_api.cortex.frame import build_question_frame
from sag_api.cortex.governor import MetacognitiveGovernor
from sag_api.cortex.knowledge_map import build_knowledge_map
from sag_api.cortex.ledger import EvidenceLedger
from sag_api.cortex.narrator import (
    build_answer_verification_thought,
    build_assessment_thought,
    build_framing_thought,
    build_probe_result_summary,
    friendly_doc_title,
)
from sag_api.cortex.pivot_policy import plan_pivot_probes
from sag_api.cortex.planner import build_investigation_dag
from sag_api.cortex.probes import ProbeAPI
from sag_api.cortex.reasoner import reason_and_compose, verify_answer
from sag_api.cortex.reranker import RerankerProtocol, SiliconFlowReranker
from sag_api.cortex.state import (
    CardinalityKind,
    CognitiveState,
    CortexPhase,
    GapType,
    Plane,
    ProbeKind,
    ProbeSpec,
    RiskLevel,
    SlotStatus,
)
from sag_api.cortex.trace import export_investigation_trace, get_probe_policy_stats
from sag_api.tools.base import ToolContext

log = get_logger("cortex.controller")


@dataclass
class CortexResult:
    answer: str
    answer_status: str
    no_answer_reason: str | None
    partial: bool
    citations: list[dict[str, Any]]
    verifier_content_by_n: dict[int, str]
    verifier_meta_by_n: dict[int, dict[str, Any]]
    verification_meta: dict[str, Any]
    state: CognitiveState
    trace_export: dict[str, Any]
    degraded: bool
    degraded_reason: str | None
    steps: list[dict[str, Any]] = field(default_factory=list)
    streamed_live: bool = False
    spoken_script: str = ""
    speech_mode: str = "brief"


def _qualifies_for_fast_path(
    state: CognitiveState,
    governor: MetacognitiveGovernor,
) -> bool:
    """R1: System 1 Fast Path decided STRICTLY by measured coverage & structural risk (NEVER router confidence)."""
    frame = state.frame
    if len(frame.contract.slots) != 1:
        return False
    slot = frame.contract.slots[0]
    if slot.plane != Plane.DOCS:
        return False
    if frame.risk == RiskLevel.WRITE:
        return False
    if frame.contract.cardinality != CardinalityKind.ONE:
        return False
    if frame.time_anchor.mode not in {"atemporal", "current_effective"}:
        return False
    if frame.exact_identifiers:
        return False
    required_cov = (
        max(0.85, governor.budget.coverage_threshold)
        if frame.risk == RiskLevel.POLICY
        else governor.budget.coverage_threshold
    )
    if slot.coverage < required_cov:
        return False
    if slot.status == SlotStatus.CONFLICTED:
        return False
    blocking_gaps = {
        GapType.EMPTY,
        GapType.CONFLICT,
        GapType.SUPERSEDED_TOP,
        GapType.COVERAGE_GAP,
        GapType.TRUNCATED,
        GapType.BRIDGE_NEEDED,
        GapType.CARDINALITY,
        GapType.OPS_MISSING,
    }
    if any(g.type in blocking_gaps and not g.resolved for g in state.gaps):
        return False
    return True


class CortexController:
    """Executes the complete Cortex v2 cognitive cycle on a typed Blackboard."""

    def __init__(
        self,
        *,
        llm: Any,
        host_context: ToolContext,
        probe_api: ProbeAPI | None = None,
        reranker: RerankerProtocol | None = None,
        operational_catalog: Any = None,
        operational_ipc: Any = None,
        sandbox_runner: Any = None,
        on_event: ProbeEventCallback | None = None,
        use_llm_frame: bool = True,
        use_llm_assess: bool = True,
        session_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.llm = llm
        self.host_context = host_context
        self.probe_api = probe_api or ProbeAPI(
            host_context=host_context,
            session_factory=session_factory,
        )
        self.reranker = reranker or SiliconFlowReranker()
        self.operational_catalog = operational_catalog
        self.operational_ipc = operational_ipc
        self.sandbox_runner = sandbox_runner
        self.on_event = on_event
        self.use_llm_frame = use_llm_frame
        self.use_llm_assess = use_llm_assess

    def _emit(self, payload: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(payload)

    async def run(
        self,
        *,
        query: str,
        prior_turns: Sequence[Mapping[str, Any]] = (),
        route_decision: Mapping[str, Any] | None = None,
        session_citations: Sequence[Mapping[str, Any]] = (),
        user_scoped_source_ids: Sequence[str] = (),
        user_name: str | None = None,
        channel_profile: str | None = None,
        speech_mode: str = "brief",
        needs_clarification: bool = False,
        operational_available: bool = False,
        web_enabled: bool = False,
        thinking_budget: int = 0,
        empty_response: str = "",
        run_id: str | None = None,
        manifest_version: str = "v1",
    ) -> CortexResult:
        eff_channel = (channel_profile or self.host_context.channel_profile or "chat").strip() or "chat"
        governor = MetacognitiveGovernor.for_channel(eff_channel)
        has_sources = bool(self.host_context.sources)

        ledger = EvidenceLedger(
            initial_citation_offset=self.host_context.citation_offset,
            seen_unit_citations=self.host_context.seen_unit_citations,
            unit_alias_map=self.host_context.unit_alias_map,
            reranker=self.reranker,
        )

        # ── Phase 1: Probe-first (R1) — run FrameBuilder AND initial semantic probe in parallel! ──
        # Skip Qdrant probe0 on pure operational queries so Confluence chunks never pollute live task queries.
        from sag_api.cortex.frame import _DOC_KNOWLEDGE_CUES_RE, _PURE_DOC_LIST_CUES_RE, _slot_targets_operational_plane

        rd_scope = str((route_decision or {}).get("question_scope") or "").strip().lower()
        looks_pure_ops = (
            operational_available
            and not user_scoped_source_ids
            and (
                rd_scope == "application"
                or (
                    _slot_targets_operational_plane(query)
                    and not _DOC_KNOWLEDGE_CUES_RE.search(query)
                    and not _PURE_DOC_LIST_CUES_RE.search(query)
                )
            )
        )
        run_probe0 = has_sources and not looks_pure_ops and not needs_clarification

        t_frame = time.perf_counter()
        frame_coro = build_question_frame(
            self.llm,
            query=query,
            prior_turns=prior_turns,
            route_decision=route_decision,
            has_sources=has_sources,
            operational_available=operational_available,
            has_session_citations=bool(session_citations),
            web_enabled=web_enabled,
            user_scoped_source_ids=user_scoped_source_ids,
            budget=governor.budget,
            use_llm=self.use_llm_frame,
        )
        initial_probe_spec = ProbeSpec(
            id="probe_first_sem_0",
            kind=ProbeKind.SEMANTIC,
            args={"query": query, "top_k": 8},
            target_slots=["s1"],
            cost_estimate=1.5,
            round_index=0,
        )
        probe0_emitted_early = False

        async def _run_probe0_streaming() -> tuple[Any | None, str | None, int]:
            nonlocal probe0_emitted_early
            self._emit(
                {
                    "event": "tool.started",
                    "tool_call_id": initial_probe_spec.id,
                    "name": "search_context",
                    "label": "Tìm trong kho tri thức",
                    "arguments": dict(initial_probe_spec.args),
                    "details": {
                        "probe_kind": ProbeKind.SEMANTIC.value,
                        "slot_ids": ["s1"],
                        "round": 0,
                    },
                }
            )
            outcome = await self._run_initial_probe_safe(initial_probe_spec, governor)
            p_res, p_err, p_ms = outcome
            probe0_emitted_early = True
            if p_err is not None or p_res is None:
                early_err_summary, _ = build_probe_result_summary(
                    initial_probe_spec,
                    res=None,
                    error_name=p_err or "probe_first_failed",
                )
                self._emit(
                    {
                        "event": "tool.completed",
                        "tool_call_id": initial_probe_spec.id,
                        "name": "search_context",
                        "label": "Tìm trong kho tri thức",
                        "ms": p_ms,
                        "count": 0,
                        "error": p_err or "probe_first_failed",
                        "details": {
                            "probe_kind": ProbeKind.SEMANTIC.value,
                            "slot_ids": ["s1"],
                            "round": 0,
                            "failed": True,
                            "error": p_err or "probe_first_failed",
                            "result_summary": early_err_summary,
                        },
                    }
                )
            else:
                # Emit immediate progress so UI TTFS fires in ~1.2s instead of waiting for FrameBuilder!
                sec_count = len(getattr(p_res, "sections", None) or ())
                early_docs = list(
                    dict.fromkeys(
                        friendly_doc_title(
                            getattr(sec, "document_name", "") or "",
                            getattr(sec, "heading", "") or "",
                        )
                        for sec in (getattr(p_res, "sections", None) or ())
                    )
                )
                doc_hint = f" từ {', '.join(early_docs[:3])}" if early_docs else ""
                q_prev = (query[:72] + "…") if len(query) > 72 else query
                self._emit(
                    {
                        "event": "tool.completed",
                        "tool_call_id": initial_probe_spec.id,
                        "name": "search_context",
                        "label": "Tìm trong kho tri thức",
                        "ms": p_ms,
                        "count": sec_count,
                        "details": {
                            "probe_kind": ProbeKind.SEMANTIC.value,
                            "slot_ids": ["s1"],
                            "round": 0,
                            "result_summary": f'Truy vấn "{q_prev}" → {sec_count} đoạn{doc_hint}.',
                        },
                    }
                )
            return outcome

        if run_probe0:
            frame, probe0_outcome = await asyncio.gather(
                frame_coro,
                _run_probe0_streaming(),
            )
        else:
            frame = await frame_coro
            probe0_outcome = None

        frame_ms = round((time.perf_counter() - t_frame) * 1000)
        state = CognitiveState(
            run_id=run_id or uuid4().hex,
            channel_profile=eff_channel,
            speech_mode=(speech_mode or "brief").strip().lower() or "brief",
            needs_clarification=bool(needs_clarification),
            phase=CortexPhase.FRAMING,
            frame=frame,
            budget=governor.budget,
        )
        state.record_trace(
            CortexPhase.FRAMING,
            "frame_and_probe_first",
            ms=frame_ms,
            details={
                "shape": frame.contract.shape,
                "slot_count": len(frame.contract.slots),
                "planes": [p.value for p in frame.planes],
                "risk": frame.risk.value,
            },
        )

        steps: list[dict[str, Any]] = []
        authorized_source_entries = [
            {"id": str(s.id), "name": str(getattr(s, "name", "") or "")}
            for s in self.host_context.sources
            if getattr(s, "id", None)
        ]

        def _capture_and_forward(ev: dict[str, Any]) -> None:
            if ev.get("event") == "tool.completed":
                details = dict(ev.get("details") or {})
                tool_name = str(ev.get("name") or "")
                probe_kind = str(details.get("probe_kind") or "")
                if tool_name == "execute_code" or probe_kind == ProbeKind.DELEGATE_REACT.value:
                    details.setdefault("scope", "operational")
                    if "project_ids" not in details:
                        op_pids: list[str] = []
                        for rec in (self.host_context.operational_evidence or {}).values():
                            if not isinstance(rec, Mapping):
                                continue
                            raw_pids = rec.get("project_ids")
                            if isinstance(raw_pids, list):
                                op_pids.extend(
                                    str(pid).strip().lower()
                                    for pid in raw_pids
                                    if isinstance(pid, str) and pid.strip()
                                )
                            single_pid = rec.get("project_id")
                            if isinstance(single_pid, str) and single_pid.strip():
                                op_pids.append(single_pid.strip().lower())
                        dedup_pids = sorted(set(op_pids))
                        if dedup_pids:
                            details["project_ids"] = dedup_pids
                        else:
                            details.setdefault("operational_scope", "no_data")
                else:
                    # Canonical knowledge provenance required by fail-closed ACL history filter
                    # (`agent_domain._message_source_ids` / `filter_messages_for_scope`).
                    details.setdefault("scope", "knowledge")
                    details.setdefault("sources", list(authorized_source_entries))
                ev = {**ev, "details": details}
                step_entry: dict[str, Any] = {
                    "kind": "tool",
                    "step": int(details.get("round") or 1),
                    "name": ev.get("name"),
                    "label": ev.get("label"),
                    "ms": ev.get("ms", 0),
                    "count": ev.get("count", 0),
                    "details": details,
                }
                if ev.get("error"):
                    step_entry["error"] = ev.get("error")
                steps.append(step_entry)
            self._emit(ev)

        thought_turn_seq = 0

        def _record_thought(phase: str, text: str, *, ms: int = 0) -> None:
            nonlocal thought_turn_seq
            clean = (text or "").strip()
            if not clean:
                return
            thought_turn_seq += 1
            steps.append(
                {
                    "kind": "thinking",
                    "step": thought_turn_seq,
                    "phase": phase,
                    "ms": max(0, int(ms)),
                    "thought": clean,
                }
            )
            self._emit(
                {
                    "event": "cortex.thought",
                    "turn": thought_turn_seq,
                    "phase": phase,
                    "ms": max(0, int(ms)),
                    "text": clean,
                }
            )

        def _ledger_doc_titles() -> list[str]:
            return list(
                dict.fromkeys(
                    friendly_doc_title(it.document_name, it.section_path)
                    for it in ledger.items
                )
            )

        executor = ProbeExecutor(
            probe_api=self.probe_api,
            ledger=ledger,
            governor=governor,
            llm=self.llm,
            operational_catalog=self.operational_catalog,
            operational_ipc=self.operational_ipc,
            sandbox_runner=self.sandbox_runner,
            on_event=_capture_and_forward,
        )

        # Admit session memory citations into ledger for session-relevant slots
        if session_citations:
            sess_slots = [s.id for s in frame.contract.slots if s.plane == Plane.SESSION] or [
                s.id for s in frame.contract.slots
            ]
            ledger.add_session_citations(session_citations, slot_ids=sess_slots)

        # Admit initial Probe-first results into ledger & executor stats ONLY when doc slots exist
        doc_slots = [s.id for s in frame.contract.slots if s.plane == Plane.DOCS]
        probe0_admitted_count = 0
        probe0_err_name: str | None = None
        probe0_top_docs: list[str] = []
        if probe0_outcome is not None and doc_slots:
            probe0_res, probe0_err, probe0_ms = probe0_outcome
            initial_probe_spec.latency_ms = probe0_ms
            initial_probe_spec.target_slots = doc_slots
            state.probes.append(initial_probe_spec)
            governor.record_probe_execution(initial_probe_spec)
            if probe0_err is not None or probe0_res is None:
                probe0_err_name = probe0_err or "probe_first_failed"
                initial_probe_spec.status = initial_probe_spec.status.FAILED
                initial_probe_spec.error = probe0_err_name
                state.budget.mark_degraded(f"probe_first_failed:{probe0_err_name}")
                err_summary, _ = build_probe_result_summary(
                    initial_probe_spec,
                    res=None,
                    error_name=probe0_err_name,
                )
                err_ev = {
                    "event": "tool.completed",
                    "tool_call_id": initial_probe_spec.id,
                    "name": "search_context",
                    "label": "Tìm trong kho tri thức",
                    "ms": probe0_ms,
                    "count": 0,
                    "error": probe0_err_name,
                    "details": {
                        "probe_kind": ProbeKind.SEMANTIC.value,
                        "slot_ids": list(initial_probe_spec.target_slots),
                        "round": 0,
                        "failed": True,
                        "error": probe0_err_name,
                        "result_summary": err_summary,
                    },
                }
                if probe0_emitted_early:
                    steps.append(
                        {
                            "kind": "tool",
                            "step": 0,
                            "name": "search_context",
                            "label": "Tìm trong kho tri thức",
                            "ms": probe0_ms,
                            "count": 0,
                            "error": probe0_err_name,
                            "details": {
                                **err_ev["details"],
                                "scope": "knowledge",
                                "sources": list(authorized_source_entries),
                            },
                        }
                    )
                else:
                    _capture_and_forward(err_ev)
            else:
                initial_probe_spec.status = initial_probe_spec.status.COMPLETED
                admitted0 = ledger.add_sections(
                    probe0_res.sections,
                    slot_ids=initial_probe_spec.target_slots,
                    probe_id=initial_probe_spec.id,
                )
                probe0_admitted_count = len(admitted0)
                initial_probe_spec.result_count = probe0_admitted_count
                probe0_top_docs = list(
                    dict.fromkeys(
                        friendly_doc_title(it.document_name, it.section_path)
                        for it in admitted0
                    )
                )
                if probe0_res.stats:
                    for sid in initial_probe_spec.target_slots:
                        executor.stats_by_slot.setdefault(sid, []).append(dict(probe0_res.stats))
                summary0, refs0 = build_probe_result_summary(
                    initial_probe_spec,
                    res=probe0_res,
                    admitted_items=admitted0,
                )
                probe0_details: dict[str, Any] = {
                    "probe_kind": ProbeKind.SEMANTIC.value,
                    "slot_ids": list(initial_probe_spec.target_slots),
                    "round": 0,
                    "result_summary": summary0,
                }
                if refs0:
                    probe0_details["refs"] = refs0
                if probe0_emitted_early:
                    steps.append(
                        {
                            "kind": "tool",
                            "step": 0,
                            "name": "search_context",
                            "label": "Tìm trong kho tri thức",
                            "ms": probe0_ms,
                            "count": probe0_admitted_count,
                            "details": {
                                **probe0_details,
                                "scope": "knowledge",
                                "sources": list(authorized_source_entries),
                            },
                        }
                    )
                else:
                    _capture_and_forward(
                        {
                            "event": "tool.completed",
                            "tool_call_id": initial_probe_spec.id,
                            "name": "search_context",
                            "label": "Tìm trong kho tri thức",
                            "ms": probe0_ms,
                            "count": probe0_admitted_count,
                            "details": probe0_details,
                        }
                    )

        # Emit & persist Phase 1 cognitive framing summary for UI Activity Progress
        _record_thought(
            "plan",
            build_framing_thought(
                state,
                probe0_admitted=probe0_admitted_count,
                probe0_error=probe0_err_name,
                top_initial_docs=probe0_top_docs,
            ),
            ms=frame_ms,
        )

        # Circuit-break immediately if initial semantic search failed with vector index unavailability
        # (prevents burning 15-20s on redundant failing semantic probes!)
        infra_search_unavailable = bool(
            probe0_err_name
            and ("ServiceUnavailable" in probe0_err_name or "SearchIndexUnavailable" in probe0_err_name)
            and not ledger.items
            and all(s.plane == Plane.DOCS for s in frame.contract.slots)
        )

        # Assess Probe-first results (0ms deterministic first, no LLM assess yet to keep Fast Path ultra-fast!)
        await assess_state(
            state,
            ledger,
            governor,
            stats_by_slot=executor.stats_by_slot,
            llm=None,
            use_llm_assess=False,
        )

        if needs_clarification:
            state.phase = CortexPhase.FAST_PATH
            state.used_fast_path = True
            state.record_trace(
                CortexPhase.FAST_PATH,
                "clarification_direct_turn",
                details={"needs_clarification": True},
            )
        elif infra_search_unavailable:
            _record_thought(
                "replan_error",
                build_assessment_thought(
                    state,
                    ledger_item_count=0,
                    distinct_docs=(),
                    infra_error=probe0_err_name,
                ),
                ms=0,
            )
        elif _qualifies_for_fast_path(state, governor):
            state.phase = CortexPhase.FAST_PATH
            state.used_fast_path = True
            state.record_trace(
                CortexPhase.FAST_PATH,
                "system1_fast_path",
                details={"coverage": state.frame.contract.slots[0].coverage},
            )
            _record_thought(
                "drill_down",
                build_assessment_thought(
                    state,
                    ledger_item_count=len(ledger.items),
                    distinct_docs=_ledger_doc_titles(),
                    fast_path=True,
                ),
                ms=0,
            )
        else:
            # ── System 2: Orient -> Plan -> Gather -> Assess <-> Pivot ──────
            if not governor.is_budget_exhausted(reserve_for_synthesis_s=3.0):
                state.phase = CortexPhase.ORIENTING
                t_orient = time.perf_counter()
                project_id = self.host_context.operational_project_id
                if not project_id and self.host_context.principal is not None:
                    allowed_projs = self.host_context.principal.allowed_project_ids
                    if len(allowed_projs) == 1:
                        project_id = next(iter(allowed_projs))
                kmap, orient_degraded = await build_knowledge_map(
                    frame=state.frame,
                    probe_api=self.probe_api,
                    principal=self.host_context.principal,
                    project_id=project_id,
                    manifest_version=manifest_version,
                    timeout_seconds=min(4.0, max(1.0, governor.remaining_seconds() * 0.25)),
                )
                state.knowledge_map = kmap
                for reason in orient_degraded:
                    state.budget.mark_degraded(reason)
                state.record_trace(
                    CortexPhase.ORIENTING,
                    "knowledge_map",
                    ms=round((time.perf_counter() - t_orient) * 1000),
                    details={
                        "parts": list(kmap.populated_parts),
                        "doc_count": len(kmap.documents),
                        "conflict_count": len(kmap.known_conflicts),
                    },
                )

            # Phase 3: Plan DAG for uncovered slots
            state.phase = CortexPhase.PLANNING
            dag_probes = build_investigation_dag(state, governor, ledger=ledger, round_index=1)
            state.record_trace(
                CortexPhase.PLANNING,
                "investigation_dag",
                details={"planned_probes": [f"{p.id}:{p.kind.value}" for p in dag_probes]},
            )
            last_assess_ms = 0
            if dag_probes:
                state.phase = CortexPhase.GATHERING
                await executor.execute_batch(state, dag_probes)
                state.phase = CortexPhase.ASSESSING
                t_assess = time.perf_counter()
                await assess_state(
                    state,
                    ledger,
                    governor,
                    stats_by_slot=executor.stats_by_slot,
                    llm=self.llm,
                    use_llm_assess=self.use_llm_assess,
                )
                last_assess_ms = round((time.perf_counter() - t_assess) * 1000)
            elif self.use_llm_assess and ledger.items:
                # System 2 entered despite empty Round-1 DAG (e.g. multi-slot / policy question
                # covered only by probe_first reranker scores): still run LLM semantic check
                # so missing sub-facts lower coverage and trigger sibling EXPAND / pivot probes.
                state.phase = CortexPhase.ASSESSING
                t_assess = time.perf_counter()
                await assess_state(
                    state,
                    ledger,
                    governor,
                    stats_by_slot=executor.stats_by_slot,
                    llm=self.llm,
                    use_llm_assess=True,
                )
                last_assess_ms = round((time.perf_counter() - t_assess) * 1000)

            # Phase 5c: Pivot <-> Gather loop governed by deterministic stop criteria
            # Off-topic abstention early-stop: if Round-1 reranked hits for ALL doc slots are < 0.25
            # and there are no exact IDs or operational slots, mark slots UNANSWERABLE right away
            # instead of burning 2 extra pivot rounds and 7+ fruitless searches.
            if (
                not frame.exact_identifiers
                and all(s.plane == Plane.DOCS for s in frame.contract.slots)
                and frame.contract.shape != "document_list"
            ):
                reranked_doc_items = [
                    it for it in ledger.items if it.namespace == "doc" and it.rerank_score is not None
                ]
                if reranked_doc_items and max(float(it.rerank_score or 0.0) for it in reranked_doc_items) < 0.25:
                    for s in frame.contract.slots:
                        if s.coverage < 0.30:
                            s.status = SlotStatus.UNANSWERABLE
                    state.record_trace(
                        CortexPhase.ASSESSING,
                        "off_topic_abstention_early_stop",
                        details={
                            "max_rerank_score": round(
                                max(float(it.rerank_score or 0.0) for it in reranked_doc_items), 4
                            )
                        },
                    )

            assess_round_counter = 1
            while True:
                should_stop, stop_reason = governor.should_stop(state)
                if should_stop:
                    state.record_trace(
                        CortexPhase.ASSESSING,
                        "stop_decision",
                        details={"reason": stop_reason, "mean_coverage": state.mean_required_coverage()},
                    )
                    _record_thought(
                        "drill_down",
                        build_assessment_thought(
                            state,
                            ledger_item_count=len(ledger.items),
                            distinct_docs=_ledger_doc_titles(),
                            round_index=assess_round_counter,
                            should_stop=True,
                            stop_reason=stop_reason,
                        ),
                        ms=last_assess_ms,
                    )
                    break

                # Stop early if all semantic probes just failed with search index outage
                recent_sem_failures = [
                    p.error
                    for p in state.probes
                    if p.kind == ProbeKind.SEMANTIC and p.error
                ]
                if (
                    not ledger.items
                    and recent_sem_failures
                    and all(
                        "ServiceUnavailable" in e or "SearchIndexUnavailable" in e
                        for e in recent_sem_failures
                    )
                ):
                    _record_thought(
                        "replan_error",
                        build_assessment_thought(
                            state,
                            ledger_item_count=0,
                            distinct_docs=(),
                            infra_error=recent_sem_failures[-1],
                        ),
                        ms=last_assess_ms,
                    )
                    break

                state.budget.pivot_rounds_used += 1
                state.phase = CortexPhase.PIVOTING
                pivot_probes = plan_pivot_probes(
                    state,
                    ledger,
                    governor,
                    round_index=state.budget.pivot_rounds_used + 1,
                )
                state.record_trace(
                    CortexPhase.PIVOTING,
                    "pivot_plan",
                    details={
                        "round": state.budget.pivot_rounds_used,
                        "probes": [f"{p.id}:{p.kind.value}" for p in pivot_probes],
                    },
                )
                if not pivot_probes:
                    _record_thought(
                        "drill_down",
                        build_assessment_thought(
                            state,
                            ledger_item_count=len(ledger.items),
                            distinct_docs=_ledger_doc_titles(),
                            round_index=assess_round_counter,
                            should_stop=True,
                            stop_reason="no_pivot_probes",
                        ),
                        ms=last_assess_ms,
                    )
                    break
                pivot_phase = (
                    "pivot_plane"
                    if any(p.kind == ProbeKind.DELEGATE_REACT for p in pivot_probes)
                    else "replan_error"
                    if any(g.type == GapType.PROBE_FAILED and not g.resolved for g in state.gaps)
                    else "drill_down"
                )
                _record_thought(
                    pivot_phase,
                    build_assessment_thought(
                        state,
                        ledger_item_count=len(ledger.items),
                        distinct_docs=_ledger_doc_titles(),
                        round_index=assess_round_counter,
                        should_stop=False,
                        pivot_probes=pivot_probes,
                    ),
                    ms=last_assess_ms,
                )
                assess_round_counter += 1
                state.phase = CortexPhase.GATHERING
                await executor.execute_batch(state, pivot_probes)
                state.phase = CortexPhase.ASSESSING
                t_assess = time.perf_counter()
                await assess_state(
                    state,
                    ledger,
                    governor,
                    stats_by_slot=executor.stats_by_slot,
                    llm=self.llm,
                    use_llm_assess=self.use_llm_assess,
                )
                last_assess_ms = round((time.perf_counter() - t_assess) * 1000)

        # ── Phase 6 & 7: Reason + Compose + Verify (with Verify->Pivot loop) ──
        source_refs = {
            s.sag_source_config_id: {"id": s.id, "name": s.name}
            for s in self.host_context.sources
        }
        has_pending_proposal = self.host_context.pending_proposal is not None
        if not ledger.items and not state.needs_clarification and not has_pending_proposal:
            from sag_api.cortex.reasoner import clean_spoken_text_for_tts

            state.phase = CortexPhase.PARTIAL_DONE
            state.answer_status = "no_answer"
            state.no_answer_reason = "empty_evidence"
            state.answer_markdown = empty_response
            state.spoken_script = (
                ""
                if eff_channel != "meeting_voice" or state.speech_mode == "visual_only"
                else clean_spoken_text_for_tts(empty_response)
            )
            state.verification_meta = {
                "status": "rejected",
                "verified": False,
                "degraded": state.budget.degraded,
                "reason": "empty_evidence",
            }
            trace_export = export_investigation_trace(state, ledger)
            return CortexResult(
                answer=empty_response,
                answer_status="no_answer",
                no_answer_reason="empty_evidence",
                partial=False,
                citations=[],
                verifier_content_by_n={},
                verifier_meta_by_n={},
                verification_meta=state.verification_meta,
                state=state,
                trace_export=trace_export,
                degraded=state.budget.degraded,
                degraded_reason=state.budget.degraded_reasons[0] if state.budget.degraded_reasons else None,
                steps=steps,
                spoken_script=state.spoken_script,
                speech_mode=state.speech_mode,
            )

        verdict = None
        streamed_live = False
        answer_turn = state.budget.pivot_rounds_used + 3
        for verify_attempt in range(2):
            state.phase = CortexPhase.REASONING
            t_reason = time.perf_counter()
            allow_live_stream = verify_attempt == 0 and self.on_event is not None

            def _emit_token(tok: str) -> None:
                self._emit({"event": "cortex.delta", "delta": tok, "turn": answer_turn})

            def _emit_spoken_sentence(sentence: str, idx: int) -> None:
                self._emit(
                    {
                        "event": "cortex.spoken_sentence",
                        "sentence": sentence,
                        "index": idx,
                        "speech_mode": state.speech_mode,
                        "turn": answer_turn,
                    }
                )

            if allow_live_stream:
                self._emit({"event": "cortex.answer_start", "turn": answer_turn})

            _claims, _ans, did_stream = await reason_and_compose(
                self.llm,
                state,
                ledger,
                history=prior_turns,
                user_name=user_name,
                thinking_budget=thinking_budget,
                on_token_delta=_emit_token if allow_live_stream else None,
                on_spoken_sentence=_emit_spoken_sentence
                if (allow_live_stream and eff_channel == "meeting_voice")
                else None,
                operational_evidence=self.host_context.operational_evidence,
                pending_proposal=self.host_context.pending_proposal,
            )
            streamed_live = streamed_live or did_stream
            reason_ms = round((time.perf_counter() - t_reason) * 1000)

            state.phase = CortexPhase.VERIFYING
            verdict = await verify_answer(
                self.llm,
                state,
                ledger,
                source_refs=source_refs,
                operational_evidence=self.host_context.operational_evidence,
                session_citations=session_citations,
                empty_response=empty_response,
                pending_proposal=self.host_context.pending_proposal,
            )
            # If verification rejected claims AND budget permits 1 more pivot, loop back to Pivot!
            if (
                verify_attempt == 0
                and verdict.failed_claim_gaps
                and state.budget.pivot_rounds_used < state.budget.max_pivot_rounds
                and not governor.is_budget_exhausted(reserve_for_synthesis_s=3.5)
            ):
                state.gaps.extend(verdict.failed_claim_gaps)
                state.budget.pivot_rounds_used += 1
                recovery_probes = plan_pivot_probes(
                    state,
                    ledger,
                    governor,
                    round_index=state.budget.pivot_rounds_used + 1,
                )
                if recovery_probes:
                    state.record_trace(
                        CortexPhase.VERIFYING,
                        "verify_to_pivot",
                        details={"probes": [f"{p.id}:{p.kind.value}" for p in recovery_probes]},
                    )
                    await executor.execute_batch(state, recovery_probes)
                    await assess_state(
                        state,
                        ledger,
                        governor,
                        stats_by_slot=executor.stats_by_slot,
                        llm=None,
                        use_llm_assess=False,
                    )
                    continue

            ver_status = verdict.verification_meta.get("status")
            used_cit_count = len(ledger.items)
            answer_thought = build_answer_verification_thought(
                state,
                ledger_item_count=used_cit_count,
                distinct_docs=_ledger_doc_titles(),
                verification_status=ver_status,
                answer_status=verdict.answer_status,
                partial=verdict.partial,
                citation_count=used_cit_count,
            )
            self._emit(
                {
                    "event": "cortex.answer_done",
                    "turn": answer_turn,
                    "ms": reason_ms,
                    "verification_status": ver_status,
                    "count": used_cit_count,
                    "thought": answer_thought,
                }
            )
            steps.append(
                {
                    "kind": "answer",
                    "step": answer_turn,
                    "ms": reason_ms,
                    "count": used_cit_count,
                    "verification_status": ver_status,
                    "thought": answer_thought,
                }
            )
            break

        assert verdict is not None
        state.answer_markdown = verdict.answer
        state.answer_status = verdict.answer_status
        state.no_answer_reason = verdict.no_answer_reason
        state.partial = verdict.partial
        state.verification_meta = verdict.verification_meta
        state.phase = CortexPhase.PARTIAL_DONE if verdict.partial else CortexPhase.DONE

        # Emit M4 `claim.verified` events for verified claims (enables voice early-speech!)
        if verdict.answer_status == "answered":
            for claim in state.claims:
                if claim.verified:
                    self._emit(
                        {
                            "event": "claim.verified",
                            "claim_id": claim.id,
                            "slot_id": claim.slot_id,
                            "text": claim.text,
                            "support": list(claim.support),
                            "resolution": claim.resolution.value,
                        }
                    )

        # Phase 8: Record empirical probe yield stats & export structured InvestigationTrace
        get_probe_policy_stats().record_run(state, ledger)
        citations, verifier_content, verifier_meta, _ = ledger.build_citations_and_verifier_maps(source_refs)
        self.host_context.search_context_called = any(
            p.kind in {ProbeKind.SEMANTIC, ProbeKind.EXACT_GREP, ProbeKind.LINEAGE_CHECK}
            for p in state.probes
        )
        self.host_context.knowledge_tool_called = self.host_context.search_context_called or any(
            p.kind in {ProbeKind.CATALOG, ProbeKind.READ_SECTION, ProbeKind.EXPAND}
            for p in state.probes
        )
        self.host_context.citation_offset = max(
            self.host_context.citation_offset,
            max((int(c["n"]) for c in citations if isinstance(c.get("n"), int)), default=0),
        )
        trace_export = export_investigation_trace(state, ledger)
        if eff_channel == "meeting_voice" and verdict.answer_status == "no_answer":
            from sag_api.cortex.reasoner import _format_voice_answer

            state.spoken_script = (
                "" if state.speech_mode == "visual_only" else _format_voice_answer(verdict.answer, speech_mode=state.speech_mode)
            )
        return CortexResult(
            answer=verdict.answer,
            answer_status=verdict.answer_status,
            no_answer_reason=verdict.no_answer_reason,
            partial=verdict.partial,
            citations=citations,
            verifier_content_by_n=verifier_content,
            verifier_meta_by_n=verifier_meta,
            verification_meta=verdict.verification_meta,
            state=state,
            trace_export=trace_export,
            degraded=state.budget.degraded,
            degraded_reason=state.budget.degraded_reasons[0] if state.budget.degraded_reasons else None,
            steps=steps,
            streamed_live=streamed_live,
            spoken_script=state.spoken_script,
            speech_mode=state.speech_mode,
        )

    async def _run_initial_probe_safe(
        self,
        probe: ProbeSpec,
        governor: MetacognitiveGovernor,
    ) -> tuple[Any, str | None, int]:
        t0 = time.perf_counter()
        try:
            res = await asyncio.wait_for(
                self.probe_api.semantic(
                    query=str(probe.args.get("query") or ""),
                    top_k=int(probe.args.get("top_k") or 8),
                ),
                timeout=governor.per_probe_timeout_seconds(),
            )
            return res, None, round((time.perf_counter() - t0) * 1000)
        except Exception as exc:  # noqa: BLE001
            log.warning("Initial probe-first semantic search failed (%s)", type(exc).__name__)
            return None, type(exc).__name__, round((time.perf_counter() - t0) * 1000)
