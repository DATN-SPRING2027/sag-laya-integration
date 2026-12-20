"""InvestigationTrace serialization and in-memory ProbePolicyStats tracker (Phase 8)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from threading import RLock
from typing import Any

from sag_api.cortex.ledger import EvidenceLedger
from sag_api.cortex.state import CognitiveState, ProbeKind


@dataclass
class _YieldBucket:
    runs: int = 0
    useful: int = 0

    @property
    def yield_rate(self) -> float:
        # Smoothed Laplace prior so unexplored probe kinds stay viable
        return (self.useful + 1.0) / (self.runs + 2.0)


class ProbePolicyStats:
    """Tracks empirical probe yield per (contract_shape, probe_kind) without fine-tuning."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._buckets: dict[tuple[str, str], _YieldBucket] = defaultdict(_YieldBucket)

    def record_run(self, state: CognitiveState, ledger: EvidenceLedger) -> None:
        shape = state.frame.contract.shape
        cited_refs: set[str] = set()
        for claim in state.claims:
            cited_refs.update(claim.support)
            cited_refs.update(claim.contradict)

        useful_probe_ids: set[str] = set()
        for ref in cited_refs:
            item = ledger.resolve_ref(ref)
            if item is not None:
                useful_probe_ids.update(item.probe_ids)

        with self._lock:
            for probe in state.probes:
                if probe.status.value != "completed":
                    continue
                bucket = self._buckets[(shape, probe.kind.value)]
                bucket.runs += 1
                if probe.id in useful_probe_ids:
                    bucket.useful += 1

    def yield_score(self, contract_shape: str, kind: ProbeKind) -> float:
        with self._lock:
            bucket = self._buckets.get((contract_shape, kind.value))
            if bucket is None:
                return 0.5
            return round(bucket.yield_rate, 4)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                f"{shape}:{kind}": {
                    "runs": b.runs,
                    "useful": b.useful,
                    "yield_rate": round(b.yield_rate, 4),
                }
                for (shape, kind), b in sorted(self._buckets.items())
            }


_GLOBAL_PROBE_STATS = ProbePolicyStats()


def get_probe_policy_stats() -> ProbePolicyStats:
    return _GLOBAL_PROBE_STATS


def export_investigation_trace(
    state: CognitiveState,
    ledger: EvidenceLedger,
) -> dict[str, Any]:
    """Export structured trace compatible with tracing/admin inspection and M0 eval harness."""
    return {
        "run_id": state.run_id,
        "channel_profile": state.channel_profile,
        "phase": state.phase.value,
        "used_fast_path": state.used_fast_path,
        "answer_status": state.answer_status,
        "no_answer_reason": state.no_answer_reason,
        "partial": state.partial,
        "frame": {
            "original_query": state.frame.original_query,
            "standalone_query": state.frame.standalone_query,
            "shape": state.frame.contract.shape,
            "cardinality": state.frame.contract.cardinality.value,
            "planes": [p.value for p in state.frame.planes],
            "risk": state.frame.risk.value,
            "temporal_mode": state.frame.time_anchor.mode,
            "exact_identifiers": list(state.frame.exact_identifiers),
            "slots": [
                {
                    "id": s.id,
                    "question": s.question,
                    "status": s.status.value,
                    "coverage": s.coverage,
                    "deterministic_ceiling": s.deterministic_ceiling,
                    "plane": s.plane.value,
                }
                for s in state.frame.contract.slots
            ],
        },
        "probes": [
            {
                "id": p.id,
                "kind": p.kind.value,
                "target_slots": list(p.target_slots),
                "depends_on": list(p.depends_on),
                "status": p.status.value,
                "latency_ms": p.latency_ms,
                "result_count": p.result_count,
                "error": p.error,
            }
            for p in state.probes
        ],
        "gaps": [
            {"slot_id": g.slot_id, "type": g.type.value, "detail": g.detail, "resolved": g.resolved}
            for g in state.gaps
        ],
        "claims": [
            {
                "id": c.id,
                "slot_id": c.slot_id,
                "support": list(c.support),
                "contradict": list(c.contradict),
                "resolution": c.resolution.value,
                "verified": c.verified,
            }
            for c in state.claims
        ],
        "budget": {
            "pivot_rounds_used": state.budget.pivot_rounds_used,
            "probes_executed": state.budget.probes_executed,
            "probe_cost_used": round(state.budget.probe_cost_used, 2),
            "llm_calls": state.budget.llm_calls,
            "degraded": state.budget.degraded,
            "degraded_reasons": list(state.budget.degraded_reasons),
        },
        "ledger_count": len(ledger.items),
        "coverage_history": list(state.coverage_history),
        "events": [
            {"phase": ev.phase.value, "name": ev.name, "ms": ev.ms, "details": ev.details}
            for ev in state.trace
        ],
    }
