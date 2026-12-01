"""Adaptive Compute Triage (Tier 0 Instant | Tier 1 Fast Grounded | Tier 2 Deep OODA).

Maps Kev-4b / UnifiedRouteDecision signals into an execution budget without stripping
knowledge tools on factual queries when project sources exist.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from sag_api.core.config import settings
from sag_api.services.decision_router import CHAT_HIGH_CONFIDENCE

CognitiveTier = Literal["tier0_instant", "tier1_fast_grounded", "tier2_deep_ooda"]

_COMPLEX_QUERY_RE = re.compile(
    r"(?:\bso\s+sánh\b|\bkhác\s+nhau\b|\bđối\s+chiếu\b|\bmâu\s+thuẫn\b|\bngoại\s+lệ\b|"
    r"\btrừ\s+trường\s+hợp\b|\bthay\s+đổi\b.*\bnhư\s+thế\s+nào\b|\bvì\s+sao\b.*\bchuyển\b|"
    r"\bcompare\b|\bcontrast\b|\bcontradict|\bexception\b|\bdiffers?\s+from\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class CognitiveExecutionPlan:
    tier: CognitiveTier
    reason_codes: tuple[str, ...]
    max_ooda_iterations: int
    enable_bounded_thinking: bool
    prefer_catalog_tool: bool
    allow_auto_escalate: bool


def select_cognitive_plan(
    query: str,
    route_decision: Mapping[str, Any] | None,
    *,
    has_sources: bool,
    knowledge_only: bool,
    session_grounded: bool,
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
    degraded = bool(rd.get("degraded", False))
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
        )

    prefer_catalog = answer_shape in {"document_list", "exhaustive_count"}
    if prefer_catalog:
        return CognitiveExecutionPlan(
            tier="tier1_fast_grounded",
            reason_codes=(*raw_reasons, "TIER1_CATALOG"),
            max_ooda_iterations=1,
            enable_bounded_thinking=False,
            prefer_catalog_tool=True,
            allow_auto_escalate=False,
        )

    # Tier 2: Deep Host-Orchestrated OODA for multi-hop, comparison, lineage, or complex reasoning
    deep_reasons: list[str] = []
    if hint in {"multi_hop", "entity_relational", "temporal"}:
        deep_reasons.append(f"HINT_{hint.upper()}")
    if answer_shape == "multi_facet_compare":
        deep_reasons.append("SHAPE_COMPARE")
    if temporal_mode == "change_lineage":
        deep_reasons.append("TEMPORAL_LINEAGE")
    if "SYSTEMONE_COMPLEX_REASONING" in raw_reasons:
        deep_reasons.append("COMPLEX_REASONING")
    if not deep_reasons and (degraded or confidence < 0.78) and _COMPLEX_QUERY_RE.search(query or ""):
        deep_reasons.append("STRUCTURAL_COMPLEX_CUE")

    can_run_deep = has_sources and not session_grounded
    if can_run_deep and deep_reasons:
        max_iters = max(1, int(getattr(settings, "cognitive_max_ooda_iterations", 2)))
        thinking_budget = int(getattr(settings, "cognitive_thinking_budget", 0))
        return CognitiveExecutionPlan(
            tier="tier2_deep_ooda",
            reason_codes=(*raw_reasons, *deep_reasons),
            max_ooda_iterations=max_iters,
            enable_bounded_thinking=(thinking_budget > 0),
            prefer_catalog_tool=False,
            allow_auto_escalate=False,
        )

    return CognitiveExecutionPlan(
        tier="tier1_fast_grounded",
        reason_codes=(*raw_reasons, "TIER1_FAST_GROUNDED"),
        max_ooda_iterations=1,
        enable_bounded_thinking=False,
        prefer_catalog_tool=False,
        allow_auto_escalate=(has_sources and knowledge_only and not session_grounded),
    )
