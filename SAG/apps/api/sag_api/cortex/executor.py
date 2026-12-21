"""Parallel DAG Probe Executor (Phase 4 — Act).

Executes ProbeSpecs in topological dependency waves bounded by channel concurrency
and per-probe timeouts. Never silently swallows errors: failures become explicit
PROBE_FAILED gaps and mark budget degraded. Emits legacy-compatible SSE tool events (R5).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

from sag_api.core.logging import get_logger
from sag_api.cortex.governor import MetacognitiveGovernor
from sag_api.cortex.ledger import EvidenceLedger
from sag_api.cortex.narrator import build_probe_result_summary
from sag_api.cortex.probes import ProbeAPI, ProbeResult
from sag_api.cortex.state import (
    PROBE_KIND_TO_LEGACY_TOOL_NAME,
    CognitiveState,
    CortexPhase,
    Gap,
    GapType,
    ProbeKind,
    ProbeSpec,
    ProbeStatus,
)

log = get_logger("cortex.executor")

ProbeEventCallback = Callable[[dict[str, Any]], Any]

_PROBE_LABELS_VI: dict[ProbeKind, str] = {
    ProbeKind.SEMANTIC: "Tìm trong kho tri thức",
    ProbeKind.EXACT_GREP: "Tìm khớp chính xác mã/từ khóa",
    ProbeKind.EXPAND: "Đọc mở rộng ngữ cảnh",
    ProbeKind.READ_SECTION: "Đọc mục tài liệu",
    ProbeKind.CATALOG: "Liệt kê danh mục tài liệu",
    ProbeKind.LINEAGE_CHECK: "Kiểm tra lịch sử thay thế & xung đột",
    ProbeKind.DELEGATE_REACT: "Truy vấn dữ liệu vận hành dự án",
    ProbeKind.OUTLINE: "Xem mục lục tài liệu",
    ProbeKind.ENTITY_HOP: "Tra cứu liên kết thực thể",
}


class ProbeExecutor:
    """Runs Investigation DAG waves concurrently and updates Blackboard + EvidenceLedger."""

    def __init__(
        self,
        *,
        probe_api: ProbeAPI,
        ledger: EvidenceLedger,
        governor: MetacognitiveGovernor,
        llm: Any = None,
        operational_catalog: Any = None,
        operational_ipc: Any = None,
        sandbox_runner: Any = None,
        on_event: ProbeEventCallback | None = None,
    ) -> None:
        self.probe_api = probe_api
        self.ledger = ledger
        self.governor = governor
        self.llm = llm
        self.operational_catalog = operational_catalog
        self.operational_ipc = operational_ipc
        self.sandbox_runner = sandbox_runner
        self.on_event = on_event
        self.stats_by_slot: dict[str, list[dict[str, Any]]] = {}

    def _emit(self, payload: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(payload)

    async def execute_batch(
        self,
        state: CognitiveState,
        probes: list[ProbeSpec],
    ) -> list[ProbeResult]:
        """Execute probes respecting depends_on topological order and channel semaphore."""
        if not probes:
            return []
        for p in probes:
            if all(existing.id != p.id for existing in state.probes):
                state.probes.append(p)

        pending = {p.id: p for p in probes if p.status == ProbeStatus.PENDING}
        completed_ids = {
            p.id for p in state.probes if p.status in {ProbeStatus.COMPLETED, ProbeStatus.FAILED, ProbeStatus.SKIPPED}
        }
        all_results: list[ProbeResult] = []
        sem = asyncio.Semaphore(max(1, self.governor.budget.max_parallel_probes))
        # Cap concurrent remote semantic probes (embedding + Qdrant) to prevent cloud contention timeouts
        semantic_sem = asyncio.Semaphore(min(3, max(1, self.governor.budget.max_parallel_probes)))

        while pending:
            has_unfetched_round1 = (
                not any(it.namespace != "session" for it in self.ledger.items)
                and any(p.round_index <= 1 for p in pending.values())
            )
            if not has_unfetched_round1 and self.governor.is_budget_exhausted(reserve_for_synthesis_s=1.5):
                for leftover in pending.values():
                    leftover.status = ProbeStatus.SKIPPED
                    leftover.error = "budget_exhausted"
                break

            ready = [
                p
                for p in pending.values()
                if all(dep in completed_ids for dep in p.depends_on)
            ]
            if not ready:
                # Cycle or unmet external dependency: break safely by running remaining probes
                ready = list(pending.values())

            async def _run_one(probe: ProbeSpec) -> tuple[ProbeSpec, ProbeResult | None, Exception | None]:
                probe.status = ProbeStatus.RUNNING
                legacy_name = PROBE_KIND_TO_LEGACY_TOOL_NAME.get(probe.kind, "search_context")
                label = _PROBE_LABELS_VI.get(probe.kind, legacy_name)
                self._emit(
                    {
                        "event": "tool.started",
                        "tool_call_id": probe.id,
                        "name": legacy_name,
                        "label": label,
                        "arguments": dict(probe.args),
                        "details": {
                            "probe_kind": probe.kind.value,
                            "slot_ids": list(probe.target_slots),
                            "round": probe.round_index,
                        },
                    }
                )
                t0 = time.perf_counter()
                try:
                    async with sem:
                        if probe.kind == ProbeKind.SEMANTIC:
                            async with semantic_sem:
                                timeout_s = self.governor.per_probe_timeout_seconds()
                                res = await asyncio.wait_for(
                                    self.probe_api.execute_spec(
                                        probe.kind,
                                        probe.args,
                                        llm=self.llm,
                                        operational_catalog=self.operational_catalog,
                                        operational_ipc=self.operational_ipc,
                                        sandbox_runner=self.sandbox_runner,
                                    ),
                                    timeout=timeout_s,
                                )
                        else:
                            if probe.kind == ProbeKind.DELEGATE_REACT:
                                timeout_s = min(35.0, max(25.0, self.governor.remaining_seconds() - 2.0))
                            else:
                                timeout_s = self.governor.per_probe_timeout_seconds()
                            res = await asyncio.wait_for(
                                self.probe_api.execute_spec(
                                    probe.kind,
                                    probe.args,
                                    llm=self.llm,
                                    operational_catalog=self.operational_catalog,
                                    operational_ipc=self.operational_ipc,
                                    sandbox_runner=self.sandbox_runner,
                                ),
                                timeout=timeout_s,
                            )
                    probe.latency_ms = round((time.perf_counter() - t0) * 1000)
                    return probe, res, None
                except Exception as probe_exc:  # noqa: BLE001
                    probe.latency_ms = round((time.perf_counter() - t0) * 1000)
                    return probe, None, probe_exc

            wave_outcomes = await asyncio.gather(*(_run_one(p) for p in ready))
            for probe, res, exc in wave_outcomes:
                pending.pop(probe.id, None)
                completed_ids.add(probe.id)
                self.governor.record_probe_execution(probe)
                legacy_name = PROBE_KIND_TO_LEGACY_TOOL_NAME.get(probe.kind, "search_context")
                label = _PROBE_LABELS_VI.get(probe.kind, legacy_name)

                if exc is not None or res is None:
                    err_name = type(exc).__name__ if exc is not None else "EmptyProbeResult"
                    probe.status = ProbeStatus.FAILED
                    probe.error = err_name
                    state.budget.mark_degraded(f"probe_failed:{probe.kind.value}:{err_name}")
                    log.warning("Probe %s (%s) failed: %s", probe.id, probe.kind.value, err_name)
                    for sid in probe.target_slots or ["s1"]:
                        state.gaps.append(
                            Gap(
                                slot_id=sid,
                                type=GapType.PROBE_FAILED,
                                detail=f"{probe.kind.value} failed ({err_name})",
                            )
                        )
                    err_summary, _ = build_probe_result_summary(
                        probe,
                        res=None,
                        error_name=err_name,
                    )
                    self._emit(
                        {
                            "event": "tool.completed",
                            "tool_call_id": probe.id,
                            "name": legacy_name,
                            "label": label,
                            "ms": probe.latency_ms,
                            "count": 0,
                            "error": err_name,
                            "details": {
                                "probe_kind": probe.kind.value,
                                "slot_ids": list(probe.target_slots),
                                "round": probe.round_index,
                                "failed": True,
                                "error": err_name,
                                "result_summary": err_summary,
                            },
                        }
                    )
                    continue

                probe.status = ProbeStatus.COMPLETED
                if res.degraded and res.degraded_reason:
                    state.budget.mark_degraded(res.degraded_reason)

                admitted_items = []
                if res.sections:
                    admitted = self.ledger.add_sections(
                        res.sections,
                        slot_ids=probe.target_slots or [s.id for s in state.frame.contract.slots[:1]],
                        probe_id=probe.id,
                        expanded=(probe.kind in {ProbeKind.EXPAND, ProbeKind.READ_SECTION}),
                        truncated=res.truncated,
                    )
                    admitted_items.extend(admitted)
                if res.operational_records:
                    admitted_ops = self.ledger.add_operational_evidence(
                        res.operational_records,
                        slot_ids=probe.target_slots or [s.id for s in state.frame.contract.slots[:1]],
                        probe_id=probe.id,
                    )
                    admitted_items.extend(admitted_ops)
                admitted_count = len(admitted_items)
                if res.lineage_edges:
                    existing_edges = {
                        (e.edge_type, e.source_unit_id, e.target_unit_id) for e in state.lineage_edges
                    }
                    for edge in res.lineage_edges:
                        key = (edge.edge_type, edge.source_unit_id, edge.target_unit_id)
                        if key not in existing_edges:
                            existing_edges.add(key)
                            state.lineage_edges.append(edge)
                if res.catalog_items and not state.knowledge_map.documents:
                    state.knowledge_map.documents = list(res.catalog_items)
                    if "catalog" not in state.knowledge_map.populated_parts:
                        state.knowledge_map.populated_parts.append("catalog")

                for sid in probe.target_slots:
                    if res.stats:
                        self.stats_by_slot.setdefault(sid, []).append(dict(res.stats))

                probe.result_count = admitted_count
                result_summary, step_refs = build_probe_result_summary(
                    probe,
                    res=res,
                    admitted_items=admitted_items,
                )
                state.record_trace(
                    CortexPhase.GATHERING,
                    f"probe:{probe.kind.value}",
                    ms=probe.latency_ms,
                    details={
                        "probe_id": probe.id,
                        "slots": list(probe.target_slots),
                        "count": admitted_count,
                    },
                )
                probe_details: dict[str, Any] = {
                    "probe_kind": probe.kind.value,
                    "slot_ids": list(probe.target_slots),
                    "round": probe.round_index,
                    "result_summary": result_summary,
                }
                if step_refs:
                    probe_details["refs"] = step_refs
                self._emit(
                    {
                        "event": "tool.completed",
                        "tool_call_id": probe.id,
                        "name": legacy_name,
                        "label": label,
                        "ms": probe.latency_ms,
                        "count": admitted_count,
                        "details": probe_details,
                    }
                )
                all_results.append(res)

        return all_results
