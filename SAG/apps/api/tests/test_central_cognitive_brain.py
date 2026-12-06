"""TDD suite for Central Cognitive Brain on SAG Propagation v2 (7 locked architectural decisions)."""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from sag_agent import (
    Agent,
    AgentMessage,
    AgentRuntime,
    CancellationToken,
    EventType,
    ModelChunk,
    ModelRequest,
    ToolCall,
    Usage,
)
from sag_agent.tools import AgentTool, ToolSpec
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.sag.dto import RetrievedSection, SearchOutcome
from sag_api.services import agent_service, search_unit_retrieval_service
from sag_api.services.agent_domain import AskPlan
from sag_api.tools.base import ToolContext
from sag_api.tools.builtin import ExpandEvidenceTool, SearchContextTool
from sag_api.tools.registry import ToolRegistry


def _principal() -> VerifiedPrincipal:
    return VerifiedPrincipal(
        subject="u-brain",
        organization_id="org-1",
        allowed_project_ids=frozenset({"proj-1"}),
        issuer="test",
        key_id="k1",
        token_id="t1",
        issued_at=1,
        expires_at=9999999999,
        tenant_id="org-1",
        allowed_partition_ids=frozenset({"part-1"}),
    )


def _sec(
    uid: str,
    doc_name: str,
    content: str,
    *,
    ver_id: str | None = None,
    authority_tier: int | None = None,
    conflict_status: str | None = None,
    is_superseded: bool = False,
    evidence_role: str | None = None,
    propagation_trace: tuple[str, ...] = (),
) -> RetrievedSection:
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return RetrievedSection(
        chunk_id=uid,
        search_unit_id=uid,
        block_from_id=f"b-{uid}-1",
        block_to_id=f"b-{uid}-2",
        section_path="Kiến trúc › Thanh toán",
        heading="Thanh toán",
        content=content,
        content_hash=digest,
        score=0.91,
        raw_dense_score=0.88,
        rank=0,
        source_id="src-1",
        source_config_id="cfg-1",
        canonical_evidence_verified=True,
        document_id=f"doc-{uid}",
        document_version_id=ver_id or f"ver-{uid}",
        document_name=doc_name,
        version_no=1,
        page_from=1,
        page_to=1,
        anchor=f"p1-{uid}",
        authority_tier=authority_tier,
        conflict_status=conflict_status,
        is_superseded=is_superseded,
        evidence_role=evidence_role,
        propagation_trace=propagation_trace,
    )


def test_entry_triage_catches_impact_causal_and_evaluates_gear2_escalation() -> None:
    """Decisions 1 & 3: Structured router signals enter Gear 2 directly (zero regex gating),
    while Tier 1 enables bounded thinking + auto-escalation on the 4 locked SAG v2 signals."""
    from sag_api.services.cognitive_router import (
        evaluate_gear2_escalation,
        select_cognitive_plan,
    )

    # Structured router signal (requires_deep_reasoning / multi_hop) enters Gear 2 directly
    plan_impact = select_cognitive_plan(
        "Đổi quy định idempotency key ở checkout thì ảnh hưởng những module nào?",
        {
            "coarse_intent": "KNOWLEDGE",
            "confidence": 0.89,
            "question_scope": "project",
            "memory_scope": "project_documents",
            "answer_shape": "fact_answer",
            "retrieval_mode_hint": "multi_hop",
            "intent_flags": {"needs_retrieval": True},
        },
        has_sources=True,
        knowledge_only=True,
        session_grounded=False,
    )
    assert plan_impact.tier == "tier2_deep_ooda"
    assert plan_impact.enable_bounded_thinking is True

    # Without a structured deep hint, Tier 1 still enables bounded thinking & auto-escalates in 0ms
    plan_t1 = select_cognitive_plan(
        "Đổi quy định idempotency key ở checkout thì ảnh hưởng những module nào?",
        {
            "coarse_intent": "KNOWLEDGE",
            "confidence": 0.89,
            "question_scope": "project",
            "memory_scope": "project_documents",
            "answer_shape": "fact_answer",
            "retrieval_mode_hint": "auto",
            "intent_flags": {"needs_retrieval": True},
        },
        has_sources=True,
        knowledge_only=True,
        session_grounded=False,
    )
    assert plan_t1.tier == "tier1_fast_grounded"
    assert plan_t1.enable_bounded_thinking is True
    assert plan_t1.allow_auto_escalate is True

    # Clean 1-hop result -> no escalation
    clean_sec = _sec("u1", "DOC-REL-009.md", "Ngưỡng rollback khi lỗi 5xx vượt 1.5% trong 5 phút.")
    esc_clean, reasons_clean = evaluate_gear2_escalation(
        sections=[clean_sec],
        stats={},
        evidence_status="sufficient",
        missing_exact_anchors=(),
    )
    assert esc_clean is False
    assert reasons_clean == ()

    # Trigger 1: Conflict / multi-authority
    esc_conf, r_conf = evaluate_gear2_escalation(
        sections=[_sec("u2", "A.md", "Text", conflict_status="ACTIVE_CONFLICT")],
        stats={},
        evidence_status="sufficient",
        missing_exact_anchors=(),
    )
    assert esc_conf is True and "CONFLICT_OR_MULTI_AUTHORITY" in r_conf

    # Trigger 2a: Real SAG v2 coverage gap (without missing_exact_anchors)
    esc_gap, r_gap = evaluate_gear2_escalation(
        sections=[clean_sec],
        stats={
            "routing": {
                "propagation_v2": {
                    "engine": "v2",
                    "triggered_reason": "coverage_gap",
                    "coverage_gap_ratio": 0.42,
                }
            }
        },
        evidence_status="sufficient",
        missing_exact_anchors=(),
    )
    assert esc_gap is True and "COVERAGE_GAP" in r_gap

    # Trigger 2b: Missing exact anchors independently (with empty stats)
    esc_anc, r_anc = evaluate_gear2_escalation(
        sections=[clean_sec],
        stats={},
        evidence_status="sufficient",
        missing_exact_anchors=("ADR-003",),
    )
    assert esc_anc is True and "COVERAGE_GAP" in r_anc

    # Trigger 3: Multi-hop bridge evidence role
    esc_bridge, r_bridge = evaluate_gear2_escalation(
        sections=[_sec("u3", "B.md", "Text", evidence_role="IMPACT_DOWNSTREAM")],
        stats={},
        evidence_status="sufficient",
        missing_exact_anchors=(),
    )
    assert esc_bridge is True and "MULTI_HOP_BRIDGE" in r_bridge

    # Trigger 4: Weak / empty evidence
    esc_weak, r_weak = evaluate_gear2_escalation(
        sections=[],
        stats={},
        evidence_status="weak",
        missing_exact_anchors=(),
    )
    assert esc_weak is True and "WEAK_OR_EMPTY_EVIDENCE" in r_weak


@pytest.mark.asyncio
async def test_agent_runtime_preserves_internal_reasoning_strips_blank_tool_deltas_and_hides_cot_from_sse() -> None:
    """Decisions 4 & 7: Internal reasoning_content survives transform_context + normalize_messages across turns,
    never leaks to MESSAGE_COMPLETED SSE, and Qwen3.5 blank '\\n\\n\\n\\n' before tool_calls emits 0 MESSAGE_DELTA."""
    seen_turn2_messages: list[dict[str, Any]] = []

    class TwoTurnThinkingModel:
        async def stream_turn(
            self, request: ModelRequest, cancellation: CancellationToken
        ) -> AsyncIterator[ModelChunk]:
            del cancellation
            if request.turn == 1:
                yield ModelChunk(reasoning_delta="Need to check ADR-003 first.")
                yield ModelChunk(text_delta="\n\n\n\n")
                yield ModelChunk(
                    tool_calls=(ToolCall(id="tc-1", name="echo_kb", arguments={"q": "ADR-003"}),),
                    finish_reason="tool_calls",
                    usage=Usage(input_tokens=100, output_tokens=40, reasoning_tokens=20),
                )
            else:
                seen_turn2_messages.extend(m.to_model_dict() for m in request.messages)
                yield ModelChunk(reasoning_delta="Evidence confirms 72 hours.")
                yield ModelChunk(text_delta="Thời gian lưu khóa là ")
                yield ModelChunk(
                    text_delta="72 giờ [1].",
                    finish_reason="stop",
                    usage=Usage(input_tokens=200, output_tokens=30, reasoning_tokens=15),
                )

    async def _echo_exec(args: dict[str, Any], _ctx: Any):
        from sag_agent.types import ToolResult as RtToolResult

        return RtToolResult(content=f"[1] ADR-003: Thời gian lưu khóa là 72 giờ ({args['q']}).")

    tool = AgentTool(
        spec=ToolSpec(
            name="echo_kb",
            description="Echo KB",
            parameters={"type": "object", "properties": {"q": {"type": "string"}}},
        ),
        executor=_echo_exec,
    )

    def _fit_passthrough(messages: tuple[AgentMessage, ...], _ctx: Any):
        # Simulate agent_service._fit_agent_context dict round-trip!
        return [agent_service._runtime_message_dict(m) for m in messages]

    async with AgentRuntime() as runtime:
        agent = Agent(
            name="brain",
            model=TwoTurnThinkingModel(),
            tools=(tool,),
            max_turns=4,
            transform_context=_fit_passthrough,
        )
        handle = runtime.run(agent, "Khóa lưu bao lâu?")
        events = [ev async for ev in handle]

    # 1) Turn 1 blank "\n\n\n\n" before tool_calls MUST NOT emit any MESSAGE_DELTA
    turn1_deltas = [e for e in events if e.type == EventType.MESSAGE_DELTA and e.turn == 1]
    assert turn1_deltas == []

    # 2) Turn 2 final answer streams live MESSAGE_DELTA tokens immediately
    turn2_deltas = [e.payload["delta"] for e in events if e.type == EventType.MESSAGE_DELTA and e.turn == 2]
    assert "".join(turn2_deltas) == "Thời gian lưu khóa là 72 giờ [1]."

    # 3) Turn 2 ModelRequest received Turn 1's assistant reasoning_content intact
    assistant_t1 = next(m for m in seen_turn2_messages if m.get("role") == "assistant")
    assert assistant_t1.get("reasoning_content") == "Need to check ADR-003 first."
    assert assistant_t1.get("content") == ""

    # 4) External MESSAGE_COMPLETED SSE events NEVER leak reasoning_content
    for ev in events:
        if ev.type == EventType.MESSAGE_COMPLETED:
            msg_payload = ev.payload.get("message") or {}
            assert "reasoning_content" not in msg_payload


@pytest.mark.asyncio
async def test_search_context_renders_clue_rich_trace_and_append_only_delta_dedup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decision 6: SearchContextTool surfaces bracket-free propagation clues + truncation hints and
    replaces already-seen SearchUnits with a ~12-token reference stub without duplicating citation numbers."""
    sec1 = _sec(
        "su-adr3",
        "DOC-PAY-ADR-003.md",
        "Khóa idempotency phải được lưu tối thiểu 72 giờ trong kho trạng thái nguyên tử.",
        authority_tier=1,
        evidence_role="AUTHORITY_OVERRIDE",
    )
    sec2_cut_table = _sec(
        "su-rca8",
        "DOC-CHKO-RCA-008.md",
        "Bảng thống kê lỗi làm tròn thuế:\n| Bước | Sai số |\n| Tính thuế | 0.005 |",
        evidence_role="IMPACT_DOWNSTREAM",
        propagation_trace=("ATTACHED_TO_TASK: TASK-42",),
    )
    sec3_new = _sec(
        "su-api2",
        "DOC-CHKO-API-002.md",
        "Khi đối tác thanh toán quá hạn chờ, API trả về mã 202 kèm tham chiếu đối soát.",
    )

    call_idx = 0

    async def fake_retrieve(*_args, **_kwargs) -> SearchOutcome:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return SearchOutcome(query="q1", sections=[sec1, sec2_cut_table], stats={})
        # Call 2 overlaps on sec1 ("su-adr3") and adds sec3_new ("su-api2")!
        return SearchOutcome(query="q2", sections=[sec1, sec3_new], stats={})

    monkeypatch.setattr(
        search_unit_retrieval_service, "retrieve_search_unit_sections", fake_retrieve
    )
    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    ctx = ToolContext(
        engine_manager=SimpleNamespace(),
        sources=[source],
        principal=_principal(),
        evidence_token_budget=8000,
    )
    tool = SearchContextTool()

    # Call 1
    res1 = await tool.invoke({"query": "idempotency key"}, ctx)
    assert len(res1.citations) == 2
    assert [c["n"] for c in res1.citations] == [1, 2]
    assert "ATTACHED_TO_TASK: TASK-42" in res1.content
    # Clue suffix must NOT introduce extra [n]-like brackets that confuse citation parsing
    header_line_2 = next(ln for ln in res1.content.splitlines() if ln.startswith("[2] "))
    assert "ATTACHED_TO_TASK: TASK-42" in header_line_2
    assert "expand_evidence" in header_line_2 or "cắt" in header_line_2.lower()

    # Simulate host advancing citation_offset after Call 1
    ctx.citation_offset = 2

    # Call 2 (parallel/follow-up search hitting sec1 again + sec3_new)
    res2 = await tool.invoke({"query": "checkout timeout"}, ctx)
    # Only sec3_new gets a new citation [3]! sec1 is NOT re-emitted as [3].
    assert [c["n"] for c in res2.citations] == [3]
    assert "tối thiểu 72 giờ" not in res2.content  # Full body of sec1 NOT duplicated!
    assert "[1] DOC-PAY-ADR-003.md" in res2.content and "ref:u1" in res2.content
    assert "[3] DOC-CHKO-API-002.md" in res2.content


def test_deterministic_0ms_audit_gate_fast_passes_clean_answers_and_escalates_risky_ones() -> None:
    """Decision 5: can_fast_pass_claim_audit passes clean same-language grounded answers in 0ms
    and rejects suspect numbers, partial hallucinated sentences, cross-lingual claims, or active conflicts."""
    from sag_api.services.claim_repair_service import can_fast_pass_claim_audit

    ev = {
        1: "1. Phạt tiền từ 1.000.000 đồng đến 2.000.000 đồng đối với người điều khiển xe khách đe dọa, xúc phạm hành khách."
    }
    meta = {1: "Nghi_dinh_100.md (Chính thức) [ref:u1]"}

    # 1) Clean grounded Vietnamese answer -> FAST PASS (True)
    assert (
        can_fast_pass_claim_audit(
            query="Tài xế xe khách đe dọa hành khách bị phạt bao nhiêu?",
            answer="Tài xế xe khách có hành vi đe dọa, xúc phạm hành khách bị phạt tiền từ 1.000.000 đồng đến 2.000.000 đồng [1].",
            evidence_by_n=ev,
            evidence_meta_by_n=meta,
            session_evidence_by_ref={},
            search_context_called=True,
        )
        is True
    )

    # 2) Partial hallucination: 2nd sentence invents license revocation without numbers -> REJECT fast-pass (False)
    assert (
        can_fast_pass_claim_audit(
            query="Tài xế đe dọa hành khách bị phạt thế nào?",
            answer=(
                "Tài xế xe khách đe dọa, xúc phạm hành khách bị phạt từ 1.000.000 đồng đến 2.000.000 đồng [1]. "
                "Ngoài ra nhà xe còn bị đình chỉ kinh doanh vĩnh viễn trên toàn quốc [1]."
            ),
            evidence_by_n=ev,
            evidence_meta_by_n=meta,
            session_evidence_by_ref={},
            search_context_called=True,
        )
        is False
    )

    # 3) Cross-lingual answer (Vietnamese claim over English passage) -> REJECT fast-pass so semantic LLM verifier checks it
    assert (
        can_fast_pass_claim_audit(
            query="Số ngày nghỉ phép năm?",
            answer="Chính sách quy định nhân viên có 15 ngày nghỉ phép mỗi năm [1].",
            evidence_by_n={1: "Annual leave entitlement is 15 days per calendar year."},
            evidence_meta_by_n={1: "hr_policy.pdf [ref:u1]"},
            session_evidence_by_ref={},
            search_context_called=True,
        )
        is False
    )

    # 4) Active conflict present in metadata -> REJECT fast-pass
    assert (
        can_fast_pass_claim_audit(
            query="Tài xế xe khách đe dọa hành khách bị phạt bao nhiêu?",
            answer="Tài xế xe khách đe dọa, xúc phạm hành khách bị phạt từ 1.000.000 đồng đến 2.000.000 đồng [1].",
            evidence_by_n=ev,
            evidence_meta_by_n={1: "Nghi_dinh_100.md (Xung đột · Quy chuẩn) [ref:u1]"},
            session_evidence_by_ref={},
            search_context_called=True,
        )
        is False
    )

    # 5) Adversarial polarity inversion (English 'not' & Vietnamese 'không') -> REJECT fast-pass
    assert (
        can_fast_pass_claim_audit(
            query="Can contractors access production DBs?",
            answer="Contractors are not permitted to access production databases [1].",
            evidence_by_n={1: "Contractors are permitted to access production databases."},
            evidence_meta_by_n={1: "sec_policy.md [ref:u1]"},
            session_evidence_by_ref={},
            search_context_called=True,
        )
        is False
    )
    assert (
        can_fast_pass_claim_audit(
            query="Nhân viên thử việc có được truy cập thanh toán nội bộ không?",
            answer="Nhân viên thử việc được phép truy cập hệ thống thanh toán nội bộ [1].",
            evidence_by_n={1: "Nhân viên thử việc không được phép truy cập hệ thống thanh toán nội bộ."},
            evidence_meta_by_n={1: "hr_sec.md [ref:u1]"},
            session_evidence_by_ref={},
            search_context_called=True,
        )
        is False
    )

    # 6) Adversarial 1-digit / 2-digit substring numeric hallucination ('2 giờ' inside '72 giờ' / date) -> REJECT
    assert (
        can_fast_pass_claim_audit(
            query="Khóa idempotency lưu bao lâu?",
            answer="Khóa idempotency phải được lưu tối thiểu 2 giờ [1].",
            evidence_by_n={1: "Khóa idempotency phải được lưu tối thiểu 72 giờ."},
            evidence_meta_by_n={1: "DOC-PAY-ADR-003.md (Chính thức · Hiệu lực 2024-12-30) [ref:u1]"},
            session_evidence_by_ref={},
            search_context_called=True,
        )
        is False
    )

    # 7) Adversarial subject-echo + fabricated non-numeric predicate -> REJECT
    assert (
        can_fast_pass_claim_audit(
            query="Tài xế xe khách đe dọa hành khách bị xử lý sao?",
            answer="Theo quy định đối với người điều khiển xe khách đe dọa xúc phạm hành khách, tài xế bị tước bằng lái [1].",
            evidence_by_n=ev,
            evidence_meta_by_n=meta,
            session_evidence_by_ref={},
            search_context_called=True,
        )
        is False
    )


@pytest.mark.asyncio
async def test_unified_generate_stream_gear1_auto_escalates_to_gear2_and_skips_redundant_critic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decisions 2, 3, 5, 7 end-to-end: Gear 1 starts with enable_thinking=False on Turn 1, sees
    IMPACT_DOWNSTREAM clue from SAG v2, escalates Turn 2+ to Gear 2 (enable_thinking=True, budget=512),
    streams live MESSAGE_DELTA tokens, and skips llm.complete Critic via the 0ms deterministic gate."""

    @asynccontextmanager
    async def _noop_session():
        yield SimpleNamespace()

    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-e2e-1"))

    sec_bridge = _sec(
        "su-b1",
        "DOC-CHKO-RCA-008.md",
        "Nguyên nhân lỗi 409 ở checkout là do làm tròn số thực thuế giỏ hàng trước khi băm khóa idempotency.",
        evidence_role="IMPACT_DOWNSTREAM",
        propagation_trace=("REFERENCES_DOC: DOC-PAY-ADR-003",),
    )

    async def fake_retrieve(*_args, **_kwargs) -> SearchOutcome:
        return SearchOutcome(query="lỗi 409 checkout", sections=[sec_bridge], stats={})

    monkeypatch.setattr(
        search_unit_retrieval_service, "retrieve_search_unit_sections", fake_retrieve
    )

    turn_metadatas: list[dict[str, Any]] = []
    critic_mock = AsyncMock(side_effect=AssertionError("LLM Critic should be skipped on clean fast-pass!"))

    class ScriptedStreamingLLM:
        configured = True
        complete = critic_mock

        async def stream_turn(
            self, request: ModelRequest, cancellation: CancellationToken
        ) -> AsyncIterator[ModelChunk]:
            del cancellation
            turn_metadatas.append(dict(request.metadata))
            if request.turn == 1:
                yield ModelChunk(
                    tool_calls=(
                        ToolCall(
                            id="call-1",
                            name="search_context",
                            arguments={"query": "lỗi 409 checkout"},
                        ),
                    ),
                    finish_reason="tool_calls",
                    usage=Usage(input_tokens=120, output_tokens=20),
                )
            else:
                yield ModelChunk(reasoning_delta="Found root cause in DOC-CHKO-RCA-008.")
                yield ModelChunk(text_delta="Nguyên nhân lỗi 409 ở checkout là do ")
                yield ModelChunk(
                    text_delta="làm tròn số thực thuế giỏ hàng trước khi băm khóa idempotency [1].",
                    finish_reason="stop",
                    usage=Usage(input_tokens=300, output_tokens=45, reasoning_tokens=18),
                )

    reg = ToolRegistry()
    reg.register(SearchContextTool())
    reg.register(ExpandEvidenceTool())

    plan = AskPlan(
        query="Lỗi 409 ở checkout xuất phát từ đâu?",
        user_message_id="u-e2e-1",
        messages=[
            {"role": "system", "content": "Bạn là trợ lý phân tích."},
            {"role": "user", "content": "Lỗi 409 ở checkout xuất phát từ đâu?"},
        ],
        citations=[],
        # Router initially thinks this is simple Gear 1 (fact_answer + hint=auto)!
        route_decision={
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "project_documents",
            "answer_shape": "fact_answer",
            "retrieval_mode_hint": "auto",
            "confidence": 0.92,
            "intent_flags": {"needs_retrieval": True},
        },
    )
    agent = SimpleNamespace(id="a-1", name="Continuum AI", persona={}, is_default=True)

    async with AgentRuntime() as rt:
        events = [
            ev
            async for ev in agent_service.generate_stream(
                _noop_session,
                plan=plan,
                agent=agent,
                thread_id="t-e2e-1",
                engine_manager=SimpleNamespace(),
                llm=ScriptedStreamingLLM(),
                tool_registry=reg,
                runtime=rt,
                knowledge_only=True,
                principal=_principal(),
            )
        ]

    # Turn 1 starts in Gear 1 with bounded thinking enabled (enable_thinking=True, budget=4096);
    # Turn 2 escalates cognitive_tier to Gear 2 (tier2_deep_ooda) on IMPACT_DOWNSTREAM!
    assert len(turn_metadatas) == 2
    assert turn_metadatas[0].get("enable_thinking") is True
    assert turn_metadatas[0].get("thinking_budget") == 4096
    assert turn_metadatas[1].get("enable_thinking") is True
    assert turn_metadatas[1].get("thinking_budget") == 4096

    # Live MESSAGE_DELTA events streamed BEFORE RUN_COMPLETED!
    event_types = [e.type for e in events]
    assert EventType.MESSAGE_DELTA.value in event_types
    assert event_types.index(EventType.MESSAGE_DELTA.value) < event_types.index(
        EventType.RUN_COMPLETED.value
    )

    # Clean answer fast-passed the 0ms gate with ZERO Critic LLM calls!
    critic_mock.assert_not_called()
    completed = next(e for e in events if e.type == EventType.RUN_COMPLETED.value)
    assert completed.data["payload"]["answer_status"] == "answered"
    assert completed.data["payload"]["cognitive_tier"] == "tier2_deep_ooda"
    assert completed.data["payload"]["usage"]["reasoning_tokens"] == 18


@pytest.mark.asyncio
async def test_unified_generate_stream_tier2_runs_on_agent_runtime_with_parallel_fanout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decision 2: Direct tier2_deep_ooda runs on unified AgentRuntime (never _stream_tier2_ooda_run)
    with initial_tool_choice='required' and enable_thinking=True from Turn 1 for parallel tool fan-out."""

    @asynccontextmanager
    async def _noop_session():
        yield SimpleNamespace()

    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-e2e-2"))
    legacy_ooda_spy = AsyncMock(side_effect=AssertionError("_stream_tier2_ooda_run must not be called!"))
    monkeypatch.setattr(agent_service, "_stream_tier2_ooda_run", legacy_ooda_spy)

    sec_a = _sec("su-a", "DOC-A.md", "Bản 2023 quy định thời gian giữ khóa thanh toán là 24 giờ.")
    sec_b = _sec("su-b", "DOC-B.md", "Bản 2025 nâng thời gian giữ khóa thanh toán lên 72 giờ.")

    async def fake_retrieve(*_args, **kwargs) -> SearchOutcome:
        q = str(kwargs.get("query") or (_args[2] if len(_args) > 2 else ""))
        if "2023" in q:
            return SearchOutcome(query=q, sections=[sec_a], stats={})
        return SearchOutcome(query=q, sections=[sec_b], stats={})

    monkeypatch.setattr(
        search_unit_retrieval_service, "retrieve_search_unit_sections", fake_retrieve
    )

    seen_requests: list[tuple[Any, dict[str, Any]]] = []

    class ParallelGear2LLM:
        configured = True
        complete = AsyncMock(side_effect=AssertionError("Clean answer must fast-pass Critic!"))

        async def stream_turn(
            self, request: ModelRequest, cancellation: CancellationToken
        ) -> AsyncIterator[ModelChunk]:
            del cancellation
            seen_requests.append((request.tool_choice, dict(request.metadata)))
            if request.turn == 1:
                yield ModelChunk(reasoning_delta="Decompose into 2023 and 2025 parallel lookups.")
                yield ModelChunk(text_delta="\n\n")
                yield ModelChunk(
                    tool_calls=(
                        ToolCall(id="c-1", name="search_context", arguments={"query": "khóa thanh toán 2023"}),
                        ToolCall(id="c-2", name="search_context", arguments={"query": "khóa thanh toán 2025"}),
                    ),
                    finish_reason="tool_calls",
                    usage=Usage(input_tokens=150, output_tokens=50, reasoning_tokens=25),
                )
            else:
                yield ModelChunk(
                    text_delta=(
                        "Bản 2023 quy định thời gian giữ khóa thanh toán là 24 giờ [1], "
                        "còn bản 2025 nâng thời gian giữ khóa thanh toán lên 72 giờ [2]."
                    ),
                    finish_reason="stop",
                    usage=Usage(input_tokens=320, output_tokens=40, reasoning_tokens=15),
                )

    reg = ToolRegistry()
    reg.register(SearchContextTool())

    plan = AskPlan(
        query="So sánh thời gian giữ khóa thanh toán giữa bản 2023 và bản 2025",
        user_message_id="u-e2e-2",
        messages=[
            {"role": "system", "content": "Bạn là trợ lý phân tích."},
            {"role": "user", "content": "So sánh thời gian giữ khóa thanh toán giữa bản 2023 và bản 2025"},
        ],
        citations=[],
        route_decision={
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "project_documents",
            "answer_shape": "multi_facet_compare",
            "retrieval_mode_hint": "multi_hop",
            "confidence": 0.90,
            "intent_flags": {"needs_retrieval": True},
        },
    )
    agent = SimpleNamespace(id="a-1", name="Continuum AI", persona={}, is_default=True)

    async with AgentRuntime() as rt:
        events = [
            ev
            async for ev in agent_service.generate_stream(
                _noop_session,
                plan=plan,
                agent=agent,
                thread_id="t-e2e-2",
                engine_manager=SimpleNamespace(),
                llm=ParallelGear2LLM(),
                tool_registry=reg,
                runtime=rt,
                knowledge_only=True,
                principal=_principal(),
            )
        ]

    legacy_ooda_spy.assert_not_called()
    assert len(seen_requests) == 2
    assert seen_requests[0][0] == "required"
    assert seen_requests[0][1].get("enable_thinking") is True
    assert seen_requests[0][1].get("thinking_budget") == 4096
    completed = next(e for e in events if e.type == EventType.RUN_COMPLETED.value)
    assert completed.data["payload"]["cognitive_tier"] == "tier2_deep_ooda"
    assert completed.data["payload"]["answer_status"] == "answered"


@pytest.mark.asyncio
async def test_memory_store_wipes_reasoning_inline_think_blocked_and_litellm_policy_scopes_provider() -> None:
    """Decisions 3, 4 & Provider Scoping: MemoryRunStore wipes reasoning_content on completion,
    inline <think>...</think> in text_delta never leaks to MESSAGE_DELTA, and non-Qwen OpenAI requests
    never receive enable_thinking in extra_body."""
    from sag_api.core.config import Settings
    from sag_api.core.litellm_policy import apply_litellm_completion_policy

    # 1) Provider scoping: gpt-4o must NOT receive enable_thinking or reasoning_effort='none'
    openai_settings = Settings(_env_file=None, llm_provider="openai", llm_model="gpt-4o", llm_api_key="sk-test")
    norm_gpt = apply_litellm_completion_policy(
        openai_settings,
        {"model": "openai/gpt-4o", "messages": [], "_sag_thinking_override": (False, None)},
    )
    assert "extra_body" not in norm_gpt
    assert "reasoning_effort" not in norm_gpt

    qwen_settings = Settings(
        _env_file=None,
        llm_provider="openai",
        llm_base_url="https://api.siliconflow.cn/v1",
        llm_model="Qwen/Qwen3.5-35B-A3B",
        llm_api_key="sk-test",
    )
    norm_qwen = apply_litellm_completion_policy(
        qwen_settings,
        {"model": "openai/Qwen/Qwen3.5-35B-A3B", "messages": [], "_sag_thinking_override": (True, 512)},
    )
    assert norm_qwen["extra_body"] == {"enable_thinking": True, "thinking_budget": 512}

    # 2) Inline <think> blocked from MESSAGE_DELTA + MemoryRunStore wipes reasoning_content after run
    class InlineThinkModel:
        async def stream_turn(
            self, _request: ModelRequest, _cancellation: CancellationToken
        ) -> AsyncIterator[ModelChunk]:
            yield ModelChunk(reasoning_delta="native cot")
            yield ModelChunk(text_delta="<think>secret inline ")
            yield ModelChunk(text_delta="thought</think>Câu trả lời sạch.")
            yield ModelChunk(finish_reason="stop", usage=Usage(input_tokens=50, output_tokens=20))

    async with AgentRuntime() as rt:
        handle = rt.run(Agent(name="clean", model=InlineThinkModel()), "Hi")
        events = [ev async for ev in handle]
        res = await handle.result()
        stored = await rt.store.result(res.run_id)

    deltas = [e.payload["delta"] for e in events if e.type == EventType.MESSAGE_DELTA]
    assert "".join(deltas) == "Câu trả lời sạch."
    assert all(m.reasoning_content is None for m in res.messages)
    assert stored is not None
    assert all(m.reasoning_content is None for m in stored.messages)


@pytest.mark.asyncio
async def test_reasoning_delta_and_message_completed_thought_and_result_summary() -> None:
    """Native & inline reasoning streams via EventType.REASONING_DELTA and attaches top-level
    'thought' on MESSAGE_COMPLETED while keeping message.reasoning_content stripped."""
    from sag_api.services.agent_service import _build_safe_tool_result_summary

    class ThinkingModel:
        async def stream_turn(
            self, _request: ModelRequest, _cancellation: CancellationToken
        ) -> AsyncIterator[ModelChunk]:
            yield ModelChunk(reasoning_delta="Phân tích mục đích câu hỏi: ")
            yield ModelChunk(reasoning_delta="kiểm tra mô tả dự án và tài liệu.")
            yield ModelChunk(text_delta="Dự án đang xây dựng hệ thống quản lý.")
            yield ModelChunk(finish_reason="stop", usage=Usage(input_tokens=40, output_tokens=15))

    async with AgentRuntime() as rt:
        handle = rt.run(Agent(name="thinker", model=ThinkingModel()), "Dự án đang làm gì?")
        events = [ev async for ev in handle]

    reasoning_deltas = [
        e.payload["delta"] for e in events if e.type == EventType.REASONING_DELTA
    ]
    assert "".join(reasoning_deltas) == (
        "Phân tích mục đích câu hỏi: kiểm tra mô tả dự án và tài liệu."
    )
    msg_done = next(e for e in events if e.type == EventType.MESSAGE_COMPLETED)
    assert msg_done.payload.get("thought") == (
        "Phân tích mục đích câu hỏi: kiểm tra mô tả dự án và tài liệu."
    )
    assert "reasoning_content" not in msg_done.payload["message"]

    rag_summary = _build_safe_tool_result_summary(
        "search_context",
        {
            "count": 2,
            "matches": [
                {"document_name": "Architecture Spec"},
                {"document_name": "Deployment Runbook"},
            ],
        },
    )
    assert rag_summary == "2: Architecture Spec, Deployment Runbook"

    op_summary = _build_safe_tool_result_summary(
        "execute_code",
        {
            "count": 1,
            "sub_tools": ["continuum_get_project", "continuum_list_documents"],
            "output_preview": '{"status": "ok", "result": {"project": {"name": "DATN-KI8"}, "docs": [{"id": "1"}, {"id": "2"}]}}',
        },
    )
    assert op_summary is not None
    assert "DATN-KI8" in op_summary
    assert "docs (2)" in op_summary


@pytest.mark.asyncio
async def test_llm_stream_turn_retries_once_on_first_chunk_stall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When an upstream stream stalls with TimeoutError before any chunk arrives,
    LLMClient.stream_turn retries once on a fresh stream instead of failing immediately."""
    from types import SimpleNamespace

    from sag_agent.types import AgentMessage
    from sag_api.core.config import Settings
    from sag_api.generation.llm import LLMClient

    attempts = 0

    async def _fake_acompletion(**_kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        current_attempt = attempts

        async def _gen():
            if current_attempt == 1:
                raise TimeoutError("Timeout on reading data from socket")
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            reasoning_content="Recovered reasoning.",
                            content="Recovered answer.",
                            tool_calls=None,
                        ),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        return _gen()

    import litellm

    monkeypatch.setattr(litellm, "acompletion", _fake_acompletion)
    client = LLMClient(
        Settings(
            _env_file=None,
            llm_provider="openai",
            llm_base_url="https://api.siliconflow.cn/v1",
            llm_model="Qwen/Qwen3.5-35B-A3B",
            llm_api_key="sk-test",
        )
    )
    request = ModelRequest(
        messages=(AgentMessage(role="user", content="Ping"),),
        tools=(),
        metadata={"enable_thinking": True, "thinking_budget": 512},
    )
    chunks = [chunk async for chunk in client.stream_turn(request, CancellationToken())]
    assert attempts == 2
    assert any(c.reasoning_delta == "Recovered reasoning." for c in chunks)
    assert any(c.text_delta == "Recovered answer." for c in chunks)



