"""Adaptive Compute Triage (Tier 0 Instant | Tier 1 Fast Grounded | Tier 2 Deep OODA).

Maps Kev-4b / UnifiedRouteDecision signals into an execution budget without stripping
knowledge tools on factual queries when project sources exist.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from sag_api.core.config import settings
from sag_api.services.decision_router import CHAT_HIGH_CONFIDENCE

CognitiveTier = Literal["tier0_instant", "tier1_fast_grounded", "tier2_deep_ooda"]

_COMPLEX_QUERY_RE = re.compile(
    r"(?:\bso\s+sánh\b|\bkhác\s+nhau\b|\bđối\s+chiếu\b|\bmâu\s+thuẫn\b|\bngoại\s+lệ\b|"
    r"\btrừ\s+trường\s+hợp\b|\bthay\s+đổi\b.*\bnhư\s+thế\s+nào\b|\bthay\s+thế\s+bản\s+cũ\b|"
    r"\bvì\s+sao\b|\btại\s+sao\b|\bnguyên\s+nhân\b|\bdo\s+đâu\b|"
    r"\bảnh\s+hưởng\b|\btác\s+động\b|\bliên\s+đới\b|\bkéo\s+theo\b|"
    r"\bdự\s+án\b.*?\b(?:đang\s+)?(?:làm|triển\s+khai|xây\s+dựng|về)\s+(?:cái\s+)?gì\b|\btổng\s+quan\b|"
    r"\btình\s+hình\s+(?:chung|hiện\s+tại|dự\s+án|nhóm)\b|\bbức\s+tranh\s+chung\b|\bmục\s+tiêu\b|\bphạm\s+vi\b|"
    r"\bđiểm\s+nghẽn\b|\bnghẽn\s+ở\s+đâu\b|\bvướng\s+ở\s+đâu\b|\brủi\s+ro\b|"
    r"\bquá\s+tải\b|\bdồn\s+việc\b|\bphân\s+tích\b|\bđánh\s+giá\b|"
    r"\bnên\s+ưu\s+tiên\b|\bcần\s+(?:ưu\s+tiên|tập\s+trung)\b|"
    r"\bcompare\b|\bcontrast\b|\bcontradict|\bexception\b|\bdiffers?\s+from\b|"
    r"\broot\s+cause\b|\bdownstream\b|\bimpact\s+(?:on|of|to)\b|"
    r"\bwhat\s+is\s+(?:the\s+|this\s+)?project\s+doing\b|\bproject\s+overview\b|"
    r"\bbottlenecks?\b|\bat\s+risk\b|\bprioriti[sz]e\b|\banaly[sz]e\b)",
    re.IGNORECASE,
)

_VOICE_THINKING_BUDGET_CAP = 256


def resolve_cognitive_thinking_budget(
    channel_profile: str | None,
    *,
    configured_budget: int | None = None,
) -> int:
    """Return channel-calibrated thinking token budget (256 cap for live voice; configured budget otherwise)."""
    raw = (
        int(configured_budget)
        if configured_budget is not None
        else int(getattr(settings, "cognitive_thinking_budget", 4096))
    )
    if raw <= 0:
        return 0
    if channel_profile == "meeting_voice":
        return min(raw, _VOICE_THINKING_BUDGET_CAP)
    return raw

_BRIDGE_EVIDENCE_ROLES = frozenset(
    {"IMPACT_DOWNSTREAM", "CAUSAL_UPSTREAM", "LINEAGE_SUPERSEDED"}
)


@dataclass(frozen=True, slots=True)
class CognitiveExecutionPlan:
    tier: CognitiveTier
    reason_codes: tuple[str, ...]
    max_ooda_iterations: int
    enable_bounded_thinking: bool
    prefer_catalog_tool: bool
    allow_auto_escalate: bool
    operational_plane: bool = False


def select_cognitive_plan(
    query: str,
    route_decision: Mapping[str, Any] | None,
    *,
    has_sources: bool,
    knowledge_only: bool,
    session_grounded: bool,
    operational_available: bool = False,
) -> CognitiveExecutionPlan:
    """Select the optimal compute tier from UnifiedRouteDecision + structural signals."""
    rd = route_decision or {}
    coarse_intent = str(rd.get("coarse_intent") or "AMBIGUOUS").upper()
    question_scope = str(rd.get("question_scope") or "unknown").lower()
    memory_scope = str(rd.get("memory_scope") or "none").lower()
    temporal_mode = str(rd.get("temporal_mode") or "atemporal").lower()
    answer_shape = str(rd.get("answer_shape") or "fact_answer").lower()
    hint = str(rd.get("retrieval_mode_hint") or "auto").lower()
    raw_reasons = tuple(str(r) for r in (rd.get("reason_codes") or ()) if str(r))
    try:
        confidence = float(rd.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0

    raw_flags = rd.get("intent_flags")
    if isinstance(raw_flags, Mapping):
        needs_retrieval = bool(raw_flags.get("needs_retrieval", True))
        needs_time = bool(raw_flags.get("needs_time", False))
        is_math_or_transform = bool(raw_flags.get("is_pure_math_or_transform", False))
    else:
        needs_retrieval = bool(rd.get("need_retrieval", True))
        needs_time = False
        is_math_or_transform = False

    is_chat = (
        (coarse_intent == "CHAT" and confidence >= CHAT_HIGH_CONFIDENCE)
        or (bool(rd.get("is_chitchat")) and confidence >= CHAT_HIGH_CONFIDENCE)
    )
    is_time_only = needs_time and not needs_retrieval

    # Compute structural & router deep-reasoning cues upfront so open-ended / diagnostic
    # operational & meeting queries can enter Tier 2 Deep OODA with bounded thinking!
    deep_reasons: list[str] = []
    if hint in {"multi_hop", "entity_relational", "temporal"}:
        deep_reasons.append(f"HINT_{hint.upper()}")
    if answer_shape == "multi_facet_compare":
        deep_reasons.append("SHAPE_COMPARE")
    if temporal_mode == "change_lineage":
        deep_reasons.append("TEMPORAL_LINEAGE")
    if "SYSTEMONE_COMPLEX_REASONING" in raw_reasons:
        deep_reasons.append("COMPLEX_REASONING")
    if _COMPLEX_QUERY_RE.search(query or ""):
        deep_reasons.append("STRUCTURAL_COMPLEX_CUE")

    pure_session_recall = (
        session_grounded
        and memory_scope in {"session_history", "full_session_audit"}
        and not operational_available
    )
    can_run_deep = (has_sources or operational_available) and not pure_session_recall

    # Operational lane: simple point lookups & direct actions route to Tier 1 Fast Grounded
    # (with auto-escalation enabled), while open-ended / diagnostic queries enter Tier 2 Deep OODA!
    if question_scope == "application" and operational_available and not is_chat and not is_math_or_transform and not is_time_only:
        if deep_reasons:
            max_iters = max(2, int(getattr(settings, "cognitive_max_ooda_iterations", 3)))
            thinking_budget = int(getattr(settings, "cognitive_thinking_budget", 4096))
            return CognitiveExecutionPlan(
                tier="tier2_deep_ooda",
                reason_codes=(*raw_reasons, *deep_reasons, "TIER2_OPERATIONAL_DEEP"),
                max_ooda_iterations=max_iters,
                enable_bounded_thinking=(thinking_budget > 0),
                prefer_catalog_tool=False,
                allow_auto_escalate=False,
                operational_plane=True,
            )
        return CognitiveExecutionPlan(
            tier="tier1_fast_grounded",
            reason_codes=(*raw_reasons, "TIER1_OPERATIONAL_PLANE"),
            max_ooda_iterations=1,
            enable_bounded_thinking=False,
            prefer_catalog_tool=False,
            allow_auto_escalate=True,
            operational_plane=True,
        )

    # Tier 0: Instant conversational, transform, time-only, pure application-refusal (no doc/session memory),
    # or pure-general no-retrieval. Never drop queries requiring project_documents/session memory into Tier 0.
    has_grounding_memory = memory_scope in {
        "project_documents",
        "hybrid_both",
        "session_history",
        "full_session_audit",
    }
    if (
        is_chat
        or is_math_or_transform
        or is_time_only
        or (question_scope == "application" and not has_grounding_memory)
        or (
            question_scope == "general"
            and not needs_retrieval
            and memory_scope == "none"
        )
    ):
        return CognitiveExecutionPlan(
            tier="tier0_instant",
            reason_codes=(*raw_reasons, "TIER0_INSTANT"),
            max_ooda_iterations=0,
            enable_bounded_thinking=False,
            prefer_catalog_tool=False,
            allow_auto_escalate=False,
            operational_plane=False,
        )

    prefer_catalog = answer_shape in {"document_list", "exhaustive_count"}
    if prefer_catalog:
        return CognitiveExecutionPlan(
            tier="tier1_fast_grounded",
            reason_codes=(*raw_reasons, "TIER1_CATALOG"),
            max_ooda_iterations=1,
            enable_bounded_thinking=False,
            prefer_catalog_tool=True,
            allow_auto_escalate=bool(has_sources or operational_available),
            operational_plane=operational_available,
        )

    # Tier 2: Deep Interleaved Reasoning for multi-hop, open synthesis, entity-relational, comparison, or causal/impact cues
    if can_run_deep and deep_reasons:
        max_iters = max(2, int(getattr(settings, "cognitive_max_ooda_iterations", 3)))
        thinking_budget = int(getattr(settings, "cognitive_thinking_budget", 4096))
        return CognitiveExecutionPlan(
            tier="tier2_deep_ooda",
            reason_codes=(*raw_reasons, *deep_reasons),
            max_ooda_iterations=max_iters,
            enable_bounded_thinking=(thinking_budget > 0),
            prefer_catalog_tool=False,
            allow_auto_escalate=False,
            operational_plane=operational_available,
        )

    return CognitiveExecutionPlan(
        tier="tier1_fast_grounded",
        reason_codes=(*raw_reasons, "TIER1_FAST_GROUNDED"),
        max_ooda_iterations=1,
        enable_bounded_thinking=False,
        prefer_catalog_tool=False,
        allow_auto_escalate=can_run_deep,
        operational_plane=operational_available,
    )


def evaluate_gear2_escalation(
    *,
    sections: Sequence[Any],
    stats: Mapping[str, Any] | None = None,
    evidence_status: str = "sufficient",
    missing_exact_anchors: Sequence[str] = (),
) -> tuple[bool, tuple[str, ...]]:
    """0ms deterministic SAG v2 escalation check from Gear 1 to Gear 2."""
    reasons: list[str] = []
    sec_list = list(sections or ())
    status_norm = str(evidence_status or "").strip().lower()
    if not sec_list or status_norm in {"empty", "weak", "insufficient"}:
        reasons.append("WEAK_OR_EMPTY_EVIDENCE")

    has_active_conflict = any(
        str(getattr(s, "conflict_status", "") or "").strip().upper() == "ACTIVE_CONFLICT"
        for s in sec_list
    )
    top_hit_superseded = bool(
        sec_list
        and (
            bool(getattr(sec_list[0], "is_superseded", False))
            or str(getattr(sec_list[0], "conflict_status", "") or "").strip().upper()
            == "SUPERSEDED_BY_UNIT"
        )
    )
    if has_active_conflict or top_hit_superseded:
        reasons.append("CONFLICT_OR_MULTI_AUTHORITY")

    raw_stats = stats or {}
    routing = raw_stats.get("routing") if isinstance(raw_stats, Mapping) else None
    prop_v2 = routing.get("propagation_v2") if isinstance(routing, Mapping) else None
    trig_reason = (
        str(prop_v2.get("triggered_reason") or "").strip().lower()
        if isinstance(prop_v2, Mapping)
        else ""
    )
    gap_threshold = float(getattr(settings, "search_propagation_coverage_gap_threshold", 0.28))
    gap_ratio = (
        float(prop_v2.get("coverage_gap_ratio") or 0.0)
        if isinstance(prop_v2, Mapping)
        else 0.0
    )
    has_prop_gap = bool(
        isinstance(prop_v2, Mapping)
        and (
            prop_v2.get("has_coverage_gap")
            or prop_v2.get("coverage_gap")
            or trig_reason == "coverage_gap"
            or (
                trig_reason not in {"", "coverage_sufficient", "seed_below_ood_floor"}
                and gap_ratio >= gap_threshold
            )
        )
    )
    if missing_exact_anchors or has_prop_gap or bool(raw_stats.get("coverage_gap")):
        reasons.append("COVERAGE_GAP")

    top_window = sec_list[:4]
    has_causal_bridge = any(
        str(getattr(s, "evidence_role", "") or "").strip().upper() in _BRIDGE_EVIDENCE_ROLES
        for s in top_window
    )
    has_entity_gap_bridge = trig_reason in {"coverage_gap", "explicit_intent"} and any(
        str(getattr(s, "evidence_role", "") or "").strip().upper() == "ENTITY_BRIDGE"
        for s in top_window
    )
    if has_causal_bridge or has_entity_gap_bridge:
        reasons.append("MULTI_HOP_BRIDGE")

    return (bool(reasons), tuple(reasons))
