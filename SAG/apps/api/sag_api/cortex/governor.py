"""Metacognitive Governor: channel-calibrated budgets, cost control, and stop criteria."""

from __future__ import annotations

import time
from dataclasses import dataclass

from sag_api.core.config import settings
from sag_api.cortex.state import BudgetState, CognitiveState, ProbeSpec, SlotStatus


@dataclass(frozen=True, slots=True)
class ChannelProfileSpec:
    channel: str
    deadline_total_s: float
    deadline_first_claim_s: float | None
    max_pivot_rounds: int
    max_parallel_probes: int
    max_total_probe_cost: float
    coverage_threshold: float
    marginal_gain_epsilon: float


def resolve_channel_profile(channel_profile: str | None) -> ChannelProfileSpec:
    """Build deterministic budget spec calibrated to the active channel."""
    norm = (channel_profile or "chat").strip().lower() or "chat"
    eps = float(getattr(settings, "cortex_marginal_gain_epsilon", 0.05))
    if norm == "meeting_voice":
        return ChannelProfileSpec(
            channel="meeting_voice",
            deadline_total_s=float(getattr(settings, "cortex_voice_deadline_seconds", 30.0)),
            deadline_first_claim_s=4.0,
            max_pivot_rounds=1,
            max_parallel_probes=4,
            max_total_probe_cost=8.0,
            coverage_threshold=float(getattr(settings, "cortex_voice_coverage_threshold", 0.60)),
            marginal_gain_epsilon=eps,
        )
    if norm == "meeting_private_text":
        return ChannelProfileSpec(
            channel="meeting_private_text",
            deadline_total_s=float(getattr(settings, "cortex_private_deadline_seconds", 35.0)),
            deadline_first_claim_s=None,
            max_pivot_rounds=2,
            max_parallel_probes=4,
            max_total_probe_cost=12.0,
            coverage_threshold=float(getattr(settings, "cortex_private_coverage_threshold", 0.70)),
            marginal_gain_epsilon=eps,
        )
    if norm == "deep_research":
        return ChannelProfileSpec(
            channel="deep_research",
            deadline_total_s=90.0,
            deadline_first_claim_s=None,
            max_pivot_rounds=5,
            max_parallel_probes=8,
            max_total_probe_cost=35.0,
            coverage_threshold=float(getattr(settings, "cortex_deep_coverage_threshold", 0.80)),
            marginal_gain_epsilon=eps,
        )
    return ChannelProfileSpec(
        channel="chat",
        deadline_total_s=45.0,
        deadline_first_claim_s=None,
        max_pivot_rounds=3,
        max_parallel_probes=6,
        max_total_probe_cost=18.0,
        coverage_threshold=float(getattr(settings, "cortex_chat_coverage_threshold", 0.70)),
        marginal_gain_epsilon=eps,
    )


class MetacognitiveGovernor:
    """Enforces wall-clock deadlines, probe cost budgets, and measurable stop criteria."""

    def __init__(self, budget: BudgetState) -> None:
        self.budget = budget

    @classmethod
    def for_channel(cls, channel_profile: str | None) -> MetacognitiveGovernor:
        spec = resolve_channel_profile(channel_profile)
        return cls(
            BudgetState(
                channel=spec.channel,
                deadline_total_s=spec.deadline_total_s,
                deadline_first_claim_s=spec.deadline_first_claim_s,
                max_pivot_rounds=spec.max_pivot_rounds,
                max_parallel_probes=spec.max_parallel_probes,
                max_total_probe_cost=spec.max_total_probe_cost,
                coverage_threshold=spec.coverage_threshold,
                marginal_gain_epsilon=spec.marginal_gain_epsilon,
                started_monotonic=time.monotonic(),
            )
        )

    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.budget.started_monotonic)

    def remaining_seconds(self) -> float:
        return max(0.0, self.budget.deadline_total_s - self.elapsed_seconds())

    def is_budget_exhausted(self, *, reserve_for_synthesis_s: float = 2.0) -> bool:
        if self.remaining_seconds() <= reserve_for_synthesis_s:
            return True
        if self.budget.probe_cost_used >= self.budget.max_total_probe_cost:
            return True
        return False

    def per_probe_timeout_seconds(self) -> float:
        configured = float(getattr(settings, "cortex_probe_timeout_seconds", 12.0))
        rem = max(0.5, self.remaining_seconds() - 1.5)
        return min(configured, rem)

    def admit_probes(self, candidates: list[ProbeSpec]) -> list[ProbeSpec]:
        """Filter planned probes to fit remaining probe cost budget without exceeding cap."""
        admitted: list[ProbeSpec] = []
        projected = self.budget.probe_cost_used
        for probe in candidates:
            if projected + probe.cost_estimate > self.budget.max_total_probe_cost and admitted:
                continue
            if projected + probe.cost_estimate > self.budget.max_total_probe_cost + 1e-9:
                # Allow at most one essential probe if zero probes have executed yet
                if self.budget.probes_executed > 0:
                    continue
            admitted.append(probe)
            projected += probe.cost_estimate
        return admitted

    def record_probe_execution(self, probe: ProbeSpec) -> None:
        self.budget.probes_executed += 1
        self.budget.probe_cost_used += float(probe.cost_estimate)

    def should_stop(self, state: CognitiveState) -> tuple[bool, str]:
        """Deterministic stop criteria:
        stop iff (all required slots >= tau and no unresolved conflict)
                 OR budget exhausted / max pivot rounds reached
                 OR marginal coverage gain across last 2 rounds < epsilon.
        """
        req_slots = [s for s in state.frame.contract.slots if s.required]
        all_resolved_or_unanswerable = bool(req_slots) and all(
            (s.coverage >= self.budget.coverage_threshold and s.status != SlotStatus.CONFLICTED)
            or s.status == SlotStatus.UNANSWERABLE
            for s in req_slots
        )
        if all_resolved_or_unanswerable:
            return True, "coverage_threshold_met"

        if self.budget.pivot_rounds_used >= self.budget.max_pivot_rounds:
            return True, "max_pivot_rounds_reached"

        if self.is_budget_exhausted():
            return True, "budget_exhausted_anytime"

        # Marginal gain check across last 2 pivot evaluations (at least 3 snapshots = initial + 2 pivots)
        hist = state.coverage_history
        if len(hist) >= 3:
            gain_prev = hist[-2] - hist[-3]
            gain_last = hist[-1] - hist[-2]
            if gain_prev < self.budget.marginal_gain_epsilon and gain_last < self.budget.marginal_gain_epsilon:
                return True, "marginal_gain_below_epsilon"

        return False, "continue"
