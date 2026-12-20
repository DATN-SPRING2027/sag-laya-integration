"""Frame Builder (Phase 1 — Perceive): QuestionFrame + AnswerContract.

Combines deterministic contract templates & exact-identifier extraction with a narrow
JSON-object LLM operator (`frame`, temperature=0, no thinking, optional fast model override).
Enforces Smart Grounding and immutable user @source scopes.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from sag_api.core.config import settings
from sag_api.core.logging import get_logger
from sag_api.cortex.state import (
    AnswerContract,
    AnswerSlot,
    BudgetState,
    CardinalityKind,
    Plane,
    QuestionFrame,
    RiskLevel,
    TimeAnchor,
)
from sag_api.generation.json_parser import decode_json_object
from sag_api.services.claim_repair_service import strip_think_tags

log = get_logger("cortex.frame")

# Exact artifact/requirement/test/risk/ADR/HTTP code extractor (zero false misses on IDs!)
_EXACT_ID_RE = re.compile(
    r"\b(?:"
    r"(?:FR|FT|RISK|DOC|ADR|PR|ISSUE|EPIC|REQ|BUG|CHKO|PAY|CAT|ORD|INV|PLAT|SRCH|CART|NSC|M)"
    r"-[A-Z0-9]{2,}(?:-[A-Z0-9]+)*"
    r"|HTTP\s+[45]\d\d"
    r"|v\d+(?:\.\d+)+"
    r")\b",
    re.IGNORECASE,
)

_CAUSAL_CUES_RE = re.compile(
    r"(?:vì sao|tại sao|nguyên nhân|xuất phát từ đâu|khắc phục|do đâu|why\b|root cause|caused by)",
    re.IGNORECASE,
)
_POLICY_CUES_RE = re.compile(
    r"(?:quy định|chính sách|hiện hành|có hiệu lực|bản cũ|thay thế|ngoại lệ|trả hàng|hoàn tiền|"
    r"policy|effective|supersede|current|active|compliance|adr|sla|retry)",
    re.IGNORECASE,
)
_WRITE_CUES_RE = re.compile(
    r"(?:tạo task|cập nhật task|chuyển trạng thái|đổi assignee|xóa|tạo ghi chú|gửi báo cáo|"
    r"create task|update task|transition|delete|assign to)",
    re.IGNORECASE,
)
_COUNT_LIST_CUES_RE = re.compile(
    r"(?:bao nhiêu|liệt kê|danh sách|tất cả các|đếm|how many|list all|enumerate|count)",
    re.IGNORECASE,
)
_OPS_WORKSPACE_CUES_RE = re.compile(
    r"(?:\btasks?\b|nhiệm vụ|đầu việc|thành viên|người phụ trách|assignee|sprint|"
    r"quá hạn|overdue|tỷ lệ hoàn thành|phân bổ\s+task|trạng thái\s+task|task\s+(?:đang mở|chưa|theo|ưu tiên|hiện có)|"
    r"công việc\s+(?:đang mở|tồn đọng|quá hạn|của|theo)|work\s*notes?|ghi chú công việc|báo cáo công việc|"
    r"project\s+members?|open\s+tasks?|backlog|độ ưu tiên cao)",
    re.IGNORECASE,
)
_DOC_KNOWLEDGE_CUES_RE = re.compile(
    r"(?:kho tri thức|chính sách|tiêu chuẩn|quy định|đặc tả|runbook|faq|"
    r"\bkms\b|encryption|mã hóa|xoay khóa|key rotation|\badr\b|\bsla\b|"
    r"policy|standard|compliance|specification|knowledge\s*base|"
    r"tài liệu\s+(?:và tiêu chuẩn|trong kho|dự án|kỹ thuật|chính sách))",
    re.IGNORECASE,
)
_PURE_DOC_LIST_CUES_RE = re.compile(
    r"(?:liệt kê|danh sách|tất cả)\s+(?:toàn bộ\s+)?(?:các\s+)?(?:tài liệu|tiêu chuẩn|kho tri thức|documents?|files?)",
    re.IGNORECASE,
)


def _slot_targets_operational_plane(slot_question: str) -> bool:
    """Return True when a sub-question clearly targets live workspace operational records."""
    if not slot_question or _PURE_DOC_LIST_CUES_RE.search(slot_question):
        return False
    return bool(_OPS_WORKSPACE_CUES_RE.search(slot_question))


def extract_exact_identifiers(text: str) -> list[str]:
    """Deterministically pull structured IDs (FR-PAY-001, FT-CHKO-007, RISK-001, ADR-003, HTTP 409)."""
    found: list[str] = []
    seen: set[str] = set()
    for m in _EXACT_ID_RE.finditer(text or ""):
        tok = " ".join(m.group(0).split()).strip()
        key = tok.casefold()
        if tok and key not in seen:
            seen.add(key)
            found.append(tok)
    return found[:12]


class _SlotPayload(BaseModel):
    id: str = Field(min_length=1, max_length=24)
    question: str = Field(min_length=2, max_length=400)
    required: bool = True
    plane: str = "docs"
    depends_on_slot: str | None = None
    expected_cardinality: str = "one"


class _FramePayload(BaseModel):
    standalone_query: str = Field(min_length=2, max_length=800)
    shape: str = "fact_answer"
    planes: list[str] = Field(default_factory=lambda: ["docs"])
    entities: list[str] = Field(default_factory=list)
    temporal_mode: str = "atemporal"
    as_of: str | None = None
    risk: str = "low"
    cardinality: str = "one"
    slots: list[_SlotPayload] = Field(default_factory=list)


def _deterministic_slots_for_shape(
    query: str,
    *,
    shape: str,
    temporal_mode: str,
    primary_plane: Plane,
) -> tuple[list[AnswerSlot], CardinalityKind]:
    if shape == "causal":
        return (
            [
                AnswerSlot(
                    id="s1",
                    question=f"Hiện tượng, nguyên nhân gốc và khắc phục: {query}",
                    plane=primary_plane,
                ),
                AnswerSlot(
                    id="s2",
                    question=f"Quy định/kiến trúc hiện hành hoặc liên kết liên quan: {query}",
                    plane=primary_plane,
                ),
            ],
            CardinalityKind.N,
        )
    if shape == "change_lineage" or temporal_mode == "change_lineage":
        return (
            [
                AnswerSlot(id="s1", question=f"Quy định/bản hiện hành: {query}", plane=primary_plane),
                AnswerSlot(
                    id="s2",
                    question=f"Bản cũ bị thay thế, mốc hiệu lực và điểm khác biệt: {query}",
                    plane=primary_plane,
                ),
            ],
            CardinalityKind.N,
        )
    if shape == "multi_facet_compare":
        return (
            [
                AnswerSlot(id="s1", question=f"Vế thứ nhất của phép so sánh: {query}", plane=primary_plane),
                AnswerSlot(id="s2", question=f"Vế thứ hai / đối chiếu của phép so sánh: {query}", plane=primary_plane),
            ],
            CardinalityKind.N,
        )
    if shape in {"document_list", "exhaustive_count"}:
        return (
            [
                AnswerSlot(
                    id="s1",
                    question=query,
                    plane=primary_plane,
                    expected_cardinality=CardinalityKind.EXHAUSTIVE,
                )
            ],
            CardinalityKind.EXHAUSTIVE,
        )
    return ([AnswerSlot(id="s1", question=query, plane=primary_plane)], CardinalityKind.ONE)


def build_deterministic_frame(
    query: str,
    *,
    route_decision: Mapping[str, Any] | None,
    has_sources: bool,
    operational_available: bool,
    has_session_citations: bool,
    web_enabled: bool,
    user_scoped_source_ids: Sequence[str] = (),
) -> QuestionFrame:
    """Zero-LLM deterministic baseline frame obeying Smart Grounding & ACL scope."""
    rd = route_decision or {}
    q = " ".join((query or "").split()).strip()
    raw_shape = str(rd.get("answer_shape") or "fact_answer").strip().lower()
    raw_temporal = str(rd.get("temporal_mode") or "atemporal").strip().lower()
    q_scope = str(rd.get("question_scope") or "project").strip().lower()
    coarse_intent = str(rd.get("coarse_intent") or "KNOWLEDGE").strip().upper()
    mem_scope = str(rd.get("memory_scope") or "project_documents").strip().lower()

    if raw_shape == "fact_answer":
        if _CAUSAL_CUES_RE.search(q):
            raw_shape = "causal"
        elif _COUNT_LIST_CUES_RE.search(q) and not has_session_citations:
            raw_shape = "exhaustive_count"

    ops_cued = operational_available and _slot_targets_operational_plane(q)
    doc_cued = bool(_DOC_KNOWLEDGE_CUES_RE.search(q) or _PURE_DOC_LIST_CUES_RE.search(q) or user_scoped_source_ids)

    planes: list[Plane] = []
    if ops_cued and not doc_cued:
        planes.append(Plane.OPS)
    else:
        if has_sources and (q_scope in {"project", "unknown"} or mem_scope in {"project_documents", "hybrid_both"} or doc_cued):
            planes.append(Plane.DOCS)
        if operational_available and (q_scope == "application" or coarse_intent == "COMMAND" or ops_cued):
            planes.append(Plane.OPS)
    if has_session_citations and mem_scope in {"session_history", "hybrid_both", "full_session_audit"}:
        planes.append(Plane.SESSION)
    if web_enabled and bool((rd.get("intent_flags") or {}).get("needs_web")):
        planes.append(Plane.WEB)
    if not planes:
        planes.append(Plane.DOCS if has_sources else (Plane.OPS if operational_available else Plane.SESSION))

    risk = RiskLevel.LOW
    if coarse_intent == "COMMAND" or _WRITE_CUES_RE.search(q):
        risk = RiskLevel.WRITE
    elif _POLICY_CUES_RE.search(q) or raw_temporal in {"current_effective", "change_lineage", "past_point"}:
        risk = RiskLevel.POLICY

    as_of_dt = None
    try:
        from sag_api.services.temporal_date_parser import extract_as_of_datetime

        as_of_dt = extract_as_of_datetime(q)
    except Exception:  # noqa: BLE001
        as_of_dt = None
    if as_of_dt is not None and raw_temporal == "atemporal":
        raw_temporal = "past_point"

    primary_plane = planes[0]
    slots, card = _deterministic_slots_for_shape(
        q,
        shape=raw_shape,
        temporal_mode=raw_temporal,
        primary_plane=primary_plane,
    )
    router_entities = [
        str(e).strip() for e in (rd.get("entities") or ()) if isinstance(e, str) and e.strip()
    ]
    exact_ids = extract_exact_identifiers(q)
    merged_entities = list(dict.fromkeys([*exact_ids, *router_entities]))[:12]

    return QuestionFrame(
        original_query=q,
        standalone_query=q,
        intent=coarse_intent,
        planes=planes,
        entities=merged_entities,
        exact_identifiers=exact_ids,
        time_anchor=TimeAnchor(mode=raw_temporal, as_of=as_of_dt),
        risk=risk,
        contract=AnswerContract(shape=raw_shape, slots=slots, cardinality=card),
        user_scoped_source_ids=tuple(str(s) for s in user_scoped_source_ids if str(s)),
    )


async def _call_narrow_json_operator(
    llm: Any,
    messages: list[dict[str, Any]],
    *,
    component: str,
    timeout_seconds: float,
    model_override: str | None = None,
) -> Mapping[str, Any] | None:
    """Invoke a narrow JSON-object LLM operator (no thinking, temp=0, 1 retry on malformed JSON, I4)."""
    from sag_api.core.token_usage import token_usage_scope

    complete_with_opts = getattr(llm, "complete_with_options", None)
    last_err: str | None = None
    for attempt in range(2):
        call_messages = list(messages)
        if attempt == 1:
            call_messages.append(
                {
                    "role": "user",
                    "content": "Return ONLY a valid JSON object matching the exact schema above, with no extra text.",
                }
            )
        try:
            with token_usage_scope(component=component):
                if callable(complete_with_opts):
                    raw = await asyncio.wait_for(
                        complete_with_opts(
                            call_messages,
                            response_format={"type": "json_object"},
                            temperature=0.0,
                            max_tokens=512,
                            model_override=model_override,
                            enable_thinking=False,
                        ),
                        timeout=timeout_seconds,
                    )
                else:
                    raw = await asyncio.wait_for(
                        llm.complete(
                            call_messages,
                            response_format={"type": "json_object"},
                            temperature=0.0,
                        ),
                        timeout=timeout_seconds,
                    )
            parsed = decode_json_object(strip_think_tags(str(raw or "")))
            if isinstance(parsed, Mapping):
                return parsed
            last_err = "non_object_json"
        except Exception as exc:  # noqa: BLE001
            last_err = type(exc).__name__
            log.warning("%s attempt %d failed (%s)", component, attempt + 1, last_err)
    return None


async def build_question_frame(
    llm: Any,
    *,
    query: str,
    prior_turns: Sequence[Mapping[str, Any]] = (),
    route_decision: Mapping[str, Any] | None = None,
    has_sources: bool = True,
    operational_available: bool = False,
    has_session_citations: bool = False,
    web_enabled: bool = False,
    user_scoped_source_ids: Sequence[str] = (),
    budget: BudgetState | None = None,
    use_llm: bool = True,
) -> QuestionFrame:
    """Build typed QuestionFrame + AnswerContract with deterministic safety overrides."""
    baseline = build_deterministic_frame(
        query,
        route_decision=route_decision,
        has_sources=has_sources,
        operational_available=operational_available,
        has_session_citations=has_session_citations,
        web_enabled=web_enabled,
        user_scoped_source_ids=user_scoped_source_ids,
    )
    if not use_llm or llm is None:
        return baseline

    history_block = ""
    if prior_turns:
        recent = [
            f"{m.get('role', 'user')}: {str(m.get('content') or '')[:260]}"
            for m in list(prior_turns)[-4:]
            if str(m.get("content") or "").strip()
        ]
        if recent:
            history_block = "Recent conversation:\n" + "\n".join(recent) + "\n\n"

    avail_planes = [p.value for p in baseline.planes]
    if has_sources and "docs" not in avail_planes:
        avail_planes.append("docs")
    # Only expose "ops" plane to FrameBuilder when the query has operational workspace cues,
    # application/command intent, or no knowledge sources — prevents inventing bogus ops slots
    # on pure policy/FAQ knowledge questions (e.g. T6).
    if (
        operational_available
        and "ops" not in avail_planes
        and (
            Plane.OPS in baseline.planes
            or _slot_targets_operational_plane(baseline.original_query)
            or not has_sources
        )
    ):
        avail_planes.append("ops")
    if has_session_citations and "session" not in avail_planes:
        avail_planes.append("session")

    messages = [
        {
            "role": "system",
            "content": (
                "You are Cortex Frame Builder. Analyze the user's question and return ONLY JSON:\n"
                "{\n"
                '  "standalone_query": "<self-contained question resolving pronouns from history, same language>",\n'
                '  "shape": "fact_answer" | "causal" | "multi_facet_compare" | "change_lineage" | '
                '"document_list" | "exhaustive_count" | "summarize_set",\n'
                f'  "planes": subset of {avail_planes},\n'
                '  "entities": ["<entity or code name>"],\n'
                '  "temporal_mode": "atemporal" | "current_effective" | "change_lineage" | "past_point",\n'
                '  "as_of": null | "YYYY-MM-DD",\n'
                '  "risk": "low" | "policy" | "write",\n'
                '  "cardinality": "one" | "n" | "exhaustive",\n'
                '  "slots": [{"id": "s1", "question": "<specific sub-question to answer>", '
                '"required": true, "plane": "docs"|"ops"|"session", "depends_on_slot": null|"s1", '
                '"expected_cardinality": "one"|"n"|"exhaustive"}]\n'
                "}\n"
                "Rules:\n"
                "- Decompose multi-part questions into 1..5 distinct slots so EVERY distinct sub-question "
                "(e.g. root cause, active policy, direction A vs B, count/list, unanswerable detail) has its own slot.\n"
                "- Use depends_on_slot when slot B needs an unknown bridge entity found by slot A.\n"
                "- Keep exact codes/IDs (FR-*, FT-*, RISK-*, ADR-*, HTTP 409) in entities.\n"
                "- Set risk='policy' for rules, compliance, retention, refund, retry, SLA, or superseded versions.\n"
                "- When 'ops' is in available planes, ALWAYS set plane='ops' for any slot asking about live project "
                "tasks, assignees, task counts/status/completion %, overdue/priority tasks, members, sprints, or work notes."
            ),
        },
        {"role": "user", "content": f"{history_block}Question: {baseline.original_query}"},
    ]

    timeout_s = float(getattr(settings, "cortex_operator_timeout_seconds", 18.0))
    fast_model = getattr(settings, "cortex_fast_model", None)
    if budget is not None:
        budget.llm_calls += 1
    parsed = await _call_narrow_json_operator(
        llm,
        messages,
        component="cortex_frame",
        timeout_seconds=timeout_s,
        model_override=fast_model,
    )
    if parsed is None:
        baseline.degraded = True
        baseline.degraded_reason = "frame_operator_fallback"
        if budget is not None:
            budget.mark_degraded("frame_operator_fallback")
        return baseline

    try:
        payload = _FramePayload.model_validate(parsed)
    except ValidationError:
        baseline.degraded = True
        baseline.degraded_reason = "frame_schema_validation_failed"
        if budget is not None:
            budget.mark_degraded("frame_schema_validation_failed")
        return baseline

    # Merge validated payload with deterministic safety invariants
    allowed_plane_set = set(avail_planes)
    chosen_planes = [
        Plane(p)
        for p in payload.planes
        if p in allowed_plane_set and p in {pl.value for pl in Plane}
    ]
    # Smart Grounding invariant: never strip docs when sources exist and baseline required docs
    if Plane.DOCS in baseline.planes and Plane.DOCS not in chosen_planes:
        chosen_planes.insert(0, Plane.DOCS)
    if Plane.OPS in baseline.planes and Plane.OPS not in chosen_planes:
        chosen_planes.append(Plane.OPS)
    if not chosen_planes:
        chosen_planes = list(baseline.planes)

    valid_shapes = {
        "fact_answer",
        "causal",
        "multi_facet_compare",
        "change_lineage",
        "document_list",
        "exhaustive_count",
        "summarize_set",
    }
    shape = payload.shape if payload.shape in valid_shapes else baseline.contract.shape

    valid_temporal = {"atemporal", "current_effective", "change_lineage", "past_point"}
    t_mode = payload.temporal_mode if payload.temporal_mode in valid_temporal else baseline.time_anchor.mode
    as_of_dt = baseline.time_anchor.as_of
    if payload.as_of:
        from sag_api.cortex.probes import _parse_as_of

        parsed_dt = _parse_as_of(payload.as_of)
        if parsed_dt is not None:
            as_of_dt = parsed_dt

    risk = baseline.risk
    if payload.risk in {r.value for r in RiskLevel}:
        llm_risk = RiskLevel(payload.risk)
        # Never downgrade write/policy safety detected deterministically
        risk_rank = {RiskLevel.LOW: 0, RiskLevel.POLICY: 1, RiskLevel.WRITE: 2}
        risk = llm_risk if risk_rank[llm_risk] >= risk_rank[baseline.risk] else baseline.risk

    card = (
        CardinalityKind(payload.cardinality)
        if payload.cardinality in {c.value for c in CardinalityKind}
        else baseline.contract.cardinality
    )
    if shape in {"document_list", "exhaustive_count"}:
        card = CardinalityKind.EXHAUSTIVE

    slots: list[AnswerSlot] = []
    seen_ids: set[str] = set()
    for idx, sp in enumerate(payload.slots[:5], start=1):
        sid = sp.id.strip() or f"s{idx}"
        if sid in seen_ids:
            sid = f"s{idx}"
        seen_ids.add(sid)
        slot_q = sp.question.strip()
        slot_plane = Plane(sp.plane) if sp.plane in allowed_plane_set else chosen_planes[0]
        if operational_available and _slot_targets_operational_plane(slot_q):
            slot_plane = Plane.OPS
            if Plane.OPS not in chosen_planes:
                chosen_planes.append(Plane.OPS)
        slot_card = (
            CardinalityKind(sp.expected_cardinality)
            if sp.expected_cardinality in {c.value for c in CardinalityKind}
            else card
        )
        dep = sp.depends_on_slot.strip() if isinstance(sp.depends_on_slot, str) and sp.depends_on_slot.strip() else None
        if dep == sid:
            dep = None
        slots.append(
            AnswerSlot(
                id=sid,
                question=slot_q,
                required=bool(sp.required),
                plane=slot_plane,
                depends_on_slot=dep,
                expected_cardinality=slot_card,
            )
        )
    if not slots:
        slots = list(baseline.contract.slots)
    if slots and all(s.plane == Plane.OPS for s in slots) and not baseline.user_scoped_source_ids:
        chosen_planes = [Plane.OPS]

    merged_entities = list(
        dict.fromkeys(
            [
                *baseline.exact_identifiers,
                *(str(e).strip() for e in payload.entities if str(e).strip()),
                *baseline.entities,
            ]
        )
    )[:15]

    return QuestionFrame(
        original_query=baseline.original_query,
        standalone_query=payload.standalone_query.strip() or baseline.standalone_query,
        intent=baseline.intent,
        planes=chosen_planes,
        entities=merged_entities,
        exact_identifiers=baseline.exact_identifiers,
        time_anchor=TimeAnchor(mode=t_mode, as_of=as_of_dt, raw_expression=payload.as_of),
        risk=risk,
        contract=AnswerContract(shape=shape, slots=slots, cardinality=card),
        user_scoped_source_ids=baseline.user_scoped_source_ids,
    )
