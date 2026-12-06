"""Phase 2 TDD tests: Adaptive Compute Triage (Tier 0/1/2), WorkingMemory, and Host-Orchestrated OODA Loop."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from sag_api.sag import RetrievedSection, SearchOutcome


class _OodaScriptedLLM:
    def __init__(self, responses: list[str]) -> None:
        self.configured = True
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append(
            {
                "messages": messages,
                "response_format": response_format,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if not self._responses:
            raise RuntimeError("Out of scripted LLM responses")
        return self._responses.pop(0)


def _sec(uid: str, doc: str, content: str, *, page: int = 1, tier: int | None = None) -> RetrievedSection:
    return RetrievedSection(
        chunk_id=uid,
        search_unit_id=uid,
        block_from_id=f"b-{uid}",
        block_to_id=f"b-{uid}",
        section_path=doc,
        heading=doc,
        content=content,
        score=0.9,
        source_id="src-1",
        source_config_id="cfg-1",
        document_id=f"doc-{uid}",
        document_version_id=f"ver-{uid}",
        document_name=doc,
        version_no=1,
        page_from=page,
        page_to=page,
        anchor=f"p{page}:b1",
        authority_tier=tier,
        canonical_evidence_verified=True,
    )


def test_cognitive_router_selects_tier0_tier1_and_tier2() -> None:
    from sag_api.services.cognitive_router import select_cognitive_plan

    p0 = select_cognitive_plan(
        "Xin chào bạn!",
        {"coarse_intent": "CHAT", "confidence": 0.9, "question_scope": "general", "memory_scope": "none"},
        has_sources=True,
        knowledge_only=True,
        session_grounded=False,
    )
    assert p0.tier == "tier0_instant"
    assert p0.max_ooda_iterations == 0

    p1 = select_cognitive_plan(
        "Mức phạt đe dọa hành khách là bao nhiêu?",
        {
            "coarse_intent": "KNOWLEDGE",
            "confidence": 0.91,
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
    assert p1.tier == "tier1_fast_grounded"
    assert p1.allow_auto_escalate is True

    p2_hop = select_cognitive_plan(
        "Đạo diễn phim Mắt Biếc từng học trường đại học nào?",
        {
            "coarse_intent": "KNOWLEDGE",
            "confidence": 0.88,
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
    assert p2_hop.tier == "tier2_deep_ooda"
    assert p2_hop.max_ooda_iterations >= 2

    p2_cmp = select_cognitive_plan(
        "So sánh quy định nghỉ phép giữa bản 2023 và bản 2025",
        {
            "coarse_intent": "KNOWLEDGE",
            "confidence": 0.85,
            "question_scope": "project",
            "memory_scope": "project_documents",
            "answer_shape": "multi_facet_compare",
            "temporal_mode": "change_lineage",
            "retrieval_mode_hint": "auto",
            "intent_flags": {"needs_retrieval": True},
        },
        has_sources=True,
        knowledge_only=True,
        session_grounded=False,
    )
    assert p2_cmp.tier == "tier2_deep_ooda"

    # Pure workspace app record (no doc/session memory) stays tier0_instant
    p0_app = select_cognitive_plan(
        "Liệt kê các task quá hạn của tôi",
        {
            "coarse_intent": "KNOWLEDGE",
            "confidence": 0.85,
            "question_scope": "application",
            "memory_scope": "none",
            "intent_flags": {"needs_retrieval": False},
        },
        has_sources=True,
        knowledge_only=True,
        session_grounded=False,
    )
    assert p0_app.tier == "tier0_instant"

    # Contradictory (question_scope="application", memory_scope="project_documents") MUST NOT drop to tier0_instant
    p2_app_docs = select_cognitive_plan(
        "Hệ thống xử lý thế nào khi gặp KMS timeout và có nên GO cutover không?",
        {
            "coarse_intent": "KNOWLEDGE",
            "confidence": 0.62,
            "question_scope": "application",
            "memory_scope": "project_documents",
            "retrieval_mode_hint": "multi_hop",
            "reason_codes": ["SYSTEMONE_COMPLEX_REASONING"],
            "intent_flags": {"needs_retrieval": True},
        },
        has_sources=True,
        knowledge_only=True,
        session_grounded=False,
    )
    assert p2_app_docs.tier == "tier2_deep_ooda"


@pytest.mark.asyncio
async def test_ooda_orchestrator_executes_two_hop_bridge_and_strips_think_tags() -> None:
    from sag_api.services.ooda_orchestrator import run_ooda_investigation
    from sag_api.tools.base import ToolContext

    llm = _OodaScriptedLLM(
        [
            # 1. Plan: decompose into hop-1 (director) and hop-2 (university depends_on g1)
            json.dumps(
                {
                    "sub_goals": [
                        {
                            "id": "g1",
                            "question": "Ai là đạo diễn phim Mắt Biếc?",
                            "search_query": "đạo diễn phim Mắt Biếc",
                            "depends_on": None,
                        },
                        {
                            "id": "g2",
                            "question": "Đạo diễn đó từng học trường đại học nào?",
                            "search_query": "trường đại học",
                            "depends_on": "g1",
                        },
                    ],
                    "check_exceptions": False,
                }
            ),
            # 2. Assess after Hop 1: g1 resolved with bridge entity "Victor Vũ"
            json.dumps(
                {
                    "goal_updates": [
                        {
                            "id": "g1",
                            "status": "resolved",
                            "findings": "Đạo diễn phim Mắt Biếc là Victor Vũ [1].",
                            "bridge_entities": ["Victor Vũ"],
                        }
                    ],
                    "expand_refs": [],
                    "followup_goals": [],
                    "contradictions": [],
                }
            ),
            # 3. Synthesize after Hop-2 gather (final iteration goes straight to synthesis!)
            "<think>Hop 1 gave Victor Vũ, Hop 2 gave Loyola Marymount.</think>\n"
            "Đạo diễn phim Mắt Biếc là Victor Vũ [1], và ông từng theo học tại Đại học Loyola Marymount [2].",
        ]
    )

    searched_queries: list[str] = []

    async def fake_retrieve(query: str, *, top_k: int) -> SearchOutcome:
        del top_k
        searched_queries.append(query)
        if "Victor Vũ" in query:
            return SearchOutcome(
                query=query,
                sections=[_sec("su-2", "Victor_Vu.md", "Victor Vũ tốt nghiệp Đại học Loyola Marymount tại Mỹ.")],
            )
        return SearchOutcome(
            query=query,
            sections=[_sec("su-1", "Mat_Biec.md", "Phim điện ảnh Mắt Biếc (2019) do Victor Vũ làm đạo diễn.")],
        )

    src = SimpleNamespace(id="src-1", name="Wiki KB", sag_source_config_id="cfg-1")
    host_ctx = ToolContext(engine_manager=SimpleNamespace(), sources=[src])
    emitted_steps: list[dict[str, Any]] = []

    res = await run_ooda_investigation(
        llm,
        query="Đạo diễn phim Mắt Biếc từng học trường đại học nào?",
        host_context=host_ctx,
        retrieve_fn=fake_retrieve,
        expand_fn=None,
        emit_step=emitted_steps.append,
        max_iterations=2,
    )

    assert len(searched_queries) == 2
    assert "Mắt Biếc" in searched_queries[0]
    assert "Victor Vũ" in searched_queries[1]
    assert "<think>" not in res.answer
    assert "Victor Vũ [1]" in res.answer
    assert "Loyola Marymount [2]" in res.answer
    assert len(res.citations) == 2
    assert len(emitted_steps) >= 3


@pytest.mark.asyncio
async def test_ooda_orchestrator_skips_duplicate_and_advice_followup_queries() -> None:
    from sag_api.services.ooda_orchestrator import run_ooda_investigation
    from sag_api.tools.base import ToolContext

    llm = _OodaScriptedLLM(
        [
            json.dumps(
                {
                    "sub_goals": [
                        {
                            "id": "g1",
                            "question": "Tìm thực thể trung gian",
                            "search_query": "thực thể X",
                            "depends_on": None,
                        },
                        {
                            "id": "g2",
                            "question": "Tìm thuộc tính đích",
                            "search_query": "dân số thành phố",
                            "depends_on": "g1",
                        },
                    ],
                    "check_exceptions": False,
                }
            ),
            # Assessor resolves g1 AND erroneously tries to add an off-corpus advice follow-up + duplicate
            json.dumps(
                {
                    "goal_updates": [
                        {
                            "id": "g1",
                            "status": "resolved",
                            "findings": "Thực thể là Thành phố Y [1].",
                            "bridge_entities": ["Thành phố Y"],
                        }
                    ],
                    "expand_refs": [],
                    "followup_goals": [
                        {
                            "question": "Liên hệ nguồn ngoài",
                            "search_query": "Liên hệ với các nguồn tin tức hoặc cơ quan chức năng để xác minh",
                        },
                        {
                            "question": "Trùng lặp truy vấn",
                            "search_query": "thực thể X",
                        },
                    ],
                    "contradictions": [],
                }
            ),
            "Thực thể là Thành phố Y [1] với dân số 5000 người [2].",
        ]
    )
    searched: list[str] = []

    async def fake_retrieve(query: str, *, top_k: int) -> SearchOutcome:
        del top_k
        searched.append(query)
        if "Thành phố Y" in query:
            return SearchOutcome(query=query, sections=[_sec("u2", "Y.md", "Thành phố Y có dân số 5000 người.")])
        return SearchOutcome(query=query, sections=[_sec("u1", "X.md", "Thực thể X nằm ở Thành phố Y.")])

    src = SimpleNamespace(id="src-1", name="KB", sag_source_config_id="cfg-1")
    res = await run_ooda_investigation(
        llm,
        query="Dân số thành phố nơi đặt X?",
        host_context=ToolContext(engine_manager=SimpleNamespace(), sources=[src]),
        retrieve_fn=fake_retrieve,
        max_iterations=2,
    )
    # Only g1 ("thực thể X") and materialized g2 ("Thành phố Y dân số thành phố") should run;
    # off-corpus advice & duplicate query must be filtered out.
    assert len(searched) == 2
    assert not any("liên hệ" in q.lower() for q in searched)
    assert "5000 người [2]" in res.answer


@pytest.mark.asyncio
async def test_tier2_ooda_stream_emits_clean_run_failed_on_upstream_rate_limit(monkeypatch) -> None:
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from sag_agent import EventType
    from sag_api.core.errors import ServiceUnavailableError
    from sag_api.services import agent_service
    from sag_api.services.agent_domain import AskPlan
    from sag_api.tools.base import ToolContext

    @asynccontextmanager
    async def _noop_sf():
        yield None

    async def _boom(*_args, **_kwargs):
        raise ServiceUnavailableError("Rate limit 429 from upstream model")

    monkeypatch.setattr("sag_api.services.ooda_orchestrator.run_ooda_investigation", _boom)
    persist_mock = AsyncMock(return_value="msg-failed-1")
    monkeypatch.setattr(agent_service, "persist_answer", persist_mock)

    src = SimpleNamespace(id="src-1", name="KB", sag_source_config_id="cfg-1")
    plan = AskPlan(
        query="So sánh 2 quy định",
        user_message_id="u-fail-1",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "So sánh 2 quy định"}],
    )
    events = [
        ev
        async for ev in agent_service._stream_tier2_ooda_run(
            session_factory=_noop_sf,
            plan=plan,
            thread_id="thread-1",
            llm=SimpleNamespace(configured=True),
            host_context=ToolContext(engine_manager=SimpleNamespace(), sources=[src]),
            sources=[src],
            principal=None,
            prior_turns=[],
            plan_session_citations=[],
            plan_audit_trace=None,
            route_mem_scope="project_documents",
            question_scope="project",
            coarse_intent="KNOWLEDGE",
            knowledge_only=True,
            tool_names=["search_context"],
            tool_warnings=[],
            frozen_prompt_preview="",
            empty_response="",
            overall_degraded=False,
            overall_degraded_reason=None,
            max_ooda_iterations=2,
            thinking_budget=0,
        )
    ]
    failed_ev = next((e for e in events if e.type == EventType.RUN_FAILED.value), None)
    assert failed_ev is not None
    payload = failed_ev.data["payload"]
    assert payload["error"]["type"] == "ServiceUnavailableError"
    assert "429" in payload["error"]["message"]
    assert payload["cognitive_tier"] == "tier2_deep_ooda"
    assert payload["degraded"] is True
    assert payload["message_id"] == "msg-failed-1"
    persist_mock.assert_awaited_once()


def test_cognitive_router_enables_deep_ooda_for_open_diagnostic_and_channel_budgets() -> None:
    from sag_api.services.cognitive_router import (
        resolve_cognitive_thinking_budget,
        select_cognitive_plan,
    )

    # 1) Simple operational count query stays in tier1_fast_grounded with bounded thinking & auto-escalate enabled
    simple_op = select_cognitive_plan(
        "Tôi có mấy task quá hạn?",
        {
            "coarse_intent": "FACTUAL",
            "question_scope": "application",
            "memory_scope": "none",
            "intent_flags": {"needs_retrieval": False},
            "confidence": 0.94,
        },
        has_sources=True,
        knowledge_only=True,
        session_grounded=False,
        operational_available=True,
    )
    assert simple_op.tier == "tier1_fast_grounded"
    assert simple_op.enable_bounded_thinking is True
    assert simple_op.operational_plane is True
    assert simple_op.allow_auto_escalate is True

    # 2) Structured deep-reasoning operational query enters tier2_deep_ooda with bounded thinking (zero regex gating)
    open_overview = select_cognitive_plan(
        "Dự án hiện tại đang làm gì?",
        {
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "application",
            "memory_scope": "none",
            "requires_deep_reasoning": True,
            "intent_flags": {"needs_retrieval": True},
            "confidence": 0.92,
        },
        has_sources=False,
        knowledge_only=True,
        session_grounded=False,
        operational_available=True,
    )
    assert open_overview.tier == "tier2_deep_ooda"
    assert open_overview.enable_bounded_thinking is True
    assert open_overview.operational_plane is True

    # 3) Diagnostic multi-hop query inside an active meeting (session_grounded=True) still enters tier2_deep_ooda!
    meeting_diag = select_cognitive_plan(
        "Phân tích giúp mình hiện tại nhóm đang nghẽn ở đâu và tuần này nên ưu tiên việc gì?",
        {
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "hybrid_both",
            "retrieval_mode_hint": "multi_hop",
            "intent_flags": {"needs_retrieval": True},
            "confidence": 0.90,
        },
        has_sources=True,
        knowledge_only=True,
        session_grounded=True,
        operational_available=True,
    )
    assert meeting_diag.tier == "tier2_deep_ooda"
    assert meeting_diag.enable_bounded_thinking is True

    # 4) Adaptive channel thinking budget: Voice capped at 256, Private / Web Chat preserves configured budget (0 stays 0)
    assert resolve_cognitive_thinking_budget("meeting_voice", configured_budget=512) == 256
    assert resolve_cognitive_thinking_budget("meeting_private_text", configured_budget=512) == 512
    assert resolve_cognitive_thinking_budget(None, configured_budget=512) == 512
    assert resolve_cognitive_thinking_budget(None, configured_budget=0) == 0

