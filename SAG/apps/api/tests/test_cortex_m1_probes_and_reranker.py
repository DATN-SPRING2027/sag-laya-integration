"""TDD tests for Cortex M1: SiliconFlow Reranker, ProbeAPI, extended SAG tools, and escalation directive."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from sag_agent import AgentRuntime, CancellationToken, EventType, ModelChunk, ModelRequest, ToolCall, Usage
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.cortex.probes import ProbeAPI
from sag_api.cortex.reranker import SiliconFlowReranker
from sag_api.cortex.state import ProbeKind
from sag_api.sag.dto import RetrievedSection, SearchOutcome
from sag_api.services import agent_service, search_unit_retrieval_service
from sag_api.services.agent_domain import AskPlan
from sag_api.tools.base import ToolContext
from sag_api.tools.builtin import FindExactTool, OutlineDocumentTool, SearchContextTool
from sag_api.tools.registry import ToolRegistry, registry


def _principal() -> VerifiedPrincipal:
    return VerifiedPrincipal(
        subject="u-m1",
        organization_id="org-1",
        tenant_id="tenant-1",
        allowed_project_ids=frozenset({"proj-1"}),
        allowed_partition_ids=frozenset({"part-pay", "part-chko"}),
        issuer="test",
        key_id="kid-1",
        token_id="tok-m1",
        issued_at=1_700_000_000,
        expires_at=1_900_000_000,
    )


def _sec(
    uid: str,
    doc: str,
    content: str,
    *,
    score: float = 0.8,
    verified: bool = True,
    evidence_role: str | None = None,
    is_superseded: bool = False,
) -> RetrievedSection:
    return RetrievedSection(
        chunk_id=uid,
        search_unit_id=uid,
        document_id=f"doc-{uid}",
        document_version_id=f"ver-{uid}",
        document_name=doc,
        heading=doc,
        section_path="Section 1",
        page_from=1,
        page_to=1,
        anchor="p1:b0",
        source_id="src-1",
        source_config_id="cfg-1",
        content=content,
        score=score,
        canonical_evidence_verified=verified,
        evidence_role=evidence_role,
        is_superseded=is_superseded,
    )


@pytest.mark.asyncio
async def test_siliconflow_reranker_happy_path_cap_and_explicit_degraded_fallbacks() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/rerank")
        assert request.headers.get("Authorization") == "Bearer sf-test-key"
        import json

        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.94},
                    {"index": 0, "relevance_score": 0.31},
                ]
            },
        )

    transport = httpx.MockTransport(_ok_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        rr = SiliconFlowReranker(
            enabled=True,
            base_url="https://api.siliconflow.com/v1",
            api_key="sf-test-key",
            model="BAAI/bge-reranker-v2-m3",
            max_candidates=2,
            http_client=client,
        )
        res = await rr.rerank(
            "idempotency retention",
            ["doc zero", "doc one", "doc two beyond cap"],
            fallback_scores=[0.4, 0.5, 0.2],
        )

    assert res.used_reranker is True
    assert res.degraded is False
    assert len(captured_payloads[0]["documents"]) == 2  # max_candidates enforced
    assert res.scores == (0.31, 0.94, 0.2)

    # HTTP 500 MUST return explicit degraded=True (zero silent fail-open!)
    def _err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "upstream down"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_err_handler)) as err_client:
        rr_err = SiliconFlowReranker(
            enabled=True,
            base_url="https://api.siliconflow.com/v1",
            api_key="sf-test-key",
            http_client=err_client,
        )
        res_err = await rr_err.rerank("q", ["a", "b"], fallback_scores=[0.7, 0.3])
    assert res_err.used_reranker is False
    assert res_err.degraded is True
    assert res_err.degraded_reason == "reranker_http_500"
    assert res_err.scores == (0.7, 0.3)

    # Missing API key when enabled -> explicit degraded=True
    rr_missing = SiliconFlowReranker(
        enabled=True, base_url="https://api.siliconflow.com/v1", api_key=None
    )
    res_missing = await rr_missing.rerank("q", ["a"], fallback_scores=[0.6])
    assert res_missing.degraded is True
    assert res_missing.degraded_reason == "reranker_not_configured"


@pytest.mark.asyncio
async def test_search_context_tool_typed_params_top_k_cap_and_doc_filtering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_plans: list[Any] = []
    captured_top_k: list[int | None] = []

    sec_adr = _sec("su-adr3", "Payment_Orchestration_ADR_v3.md", "Persist keys for 72 hours.")
    sec_other = _sec("su-other", "User_Manual.md", "Unrelated text.")

    async def fake_retrieve(_em, _sources, query, *, principal=None, top_k=None, query_strategy_plan=None):
        del principal
        captured_top_k.append(top_k)
        captured_plans.append(query_strategy_plan)
        return SearchOutcome(query=query, sections=[sec_adr, sec_other], stats={})

    monkeypatch.setattr(search_unit_retrieval_service, "retrieve_search_unit_sections", fake_retrieve)

    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    ctx = ToolContext(
        engine_manager=SimpleNamespace(),
        sources=[source],
        principal=_principal(),
        route_decision={"question_scope": "project", "answer_shape": "fact_answer"},
    )
    tool = SearchContextTool()
    assert tool.meta.parameters["properties"]["top_k"]["maximum"] == 30

    res = await tool.invoke(
        {
            "query": "idempotency key retention",
            "top_k": 999,  # Must clamp to 30!
            "mode": "temporal",
            "temporal_mode": "past_point",
            "as_of": "2026-10-12",
            "documents": ["ADR_v3", "RCA_008"],
            "entities": ["DOC-PAY-ADR-003"],
        },
        ctx,
    )
    assert captured_top_k[0] == 30
    assert captured_plans[0].primary_strategy.value.lower() == "temporal"
    assert captured_plans[0].retrieval_plan.temporal_mode == "past_point"
    assert captured_plans[0].retrieval_plan.as_of == datetime(2026, 10, 12, tzinfo=UTC)
    # Multi-doc filter kept only ADR_v3, dropped User_Manual.md
    assert len(res.citations) == 1
    assert res.citations[0]["document_name"] == "Payment_Orchestration_ADR_v3.md"


@pytest.mark.asyncio
async def test_find_exact_and_outline_tools_registered_and_traceable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert registry.has("find_exact")
    assert registry.has("outline_document")

    sec_hit = _sec("su-fr1", "Requirements_Traceability_Matrix.md", "| FR-PAY-001 | High | 72 hours |")

    @asynccontextmanager
    async def _noop_session():
        yield SimpleNamespace()

    import sag_api.core.db as core_db
    import sag_api.services.context_expansion_service as ces

    monkeypatch.setattr(core_db, "SessionLocal", _noop_session)
    monkeypatch.setattr(
        search_unit_retrieval_service,
        "grep_search_unit_sections",
        AsyncMock(return_value=[sec_hit]),
    )
    monkeypatch.setattr(
        ces,
        "outline_authorized_document",
        AsyncMock(
            return_value={
                "document_id": "d1",
                "document_version_id": "v1",
                "document_name": "Payment_Orchestration_ADR_v3.md",
                "version_no": 3,
                "authority_tier": 1,
                "headings": [
                    {"heading": "Architectural Decision", "section_path": "Architectural Decision", "page_from": 1, "ordinal": 1},
                    {"heading": "Provider Retry Policy", "section_path": "Provider Retry Policy", "page_from": 1, "ordinal": 4},
                ],
            }
        ),
    )

    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    ctx = ToolContext(engine_manager=SimpleNamespace(), sources=[source], principal=_principal())

    exact_res = await FindExactTool().invoke({"pattern": "FR-PAY-001"}, ctx)
    assert len(exact_res.citations) == 1
    assert "[1]" in exact_res.content
    assert "FR-PAY-001" in exact_res.content

    # Second call for same unit reuses original citation [1] (dedup continuity)
    exact_res_2 = await FindExactTool().invoke({"pattern": "FR-PAY-001"}, ctx)
    assert exact_res_2.citations == []
    assert "[1]" in exact_res_2.content

    outline_res = await OutlineDocumentTool().invoke({"document": "ADR_v3"}, ctx)
    assert outline_res.data["heading_count"] == 2
    assert "Provider Retry Policy" in outline_res.content


@pytest.mark.asyncio
async def test_probe_api_drops_unverified_sections_and_executes_lineage_and_grep() -> None:
    good = _sec("su-ok", "ADR_v3.md", "72 hours", verified=True)
    bad = _sec("su-bad", "Leak.md", "unverified", verified=False)

    async def fake_retrieve(*_a, **_kw):
        return SearchOutcome(query="q", sections=[good, bad], stats={"candidates": 2})

    async def fake_grep(*_a, **_kw):
        return [good, bad]

    async def fake_lineage(*_a, **_kw):
        return (
            [
                {
                    "edge_type": "SUPERSEDES",
                    "source_unit_id": "su-ok",
                    "target_unit_id": "su-old",
                    "source_version_id": "ver-su-ok",
                    "target_version_id": "ver-su-old",
                    "source_document": "ADR_v3.md",
                    "target_document": "ADR_v1.md",
                }
            ],
            [good, bad],
        )

    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    ctx = ToolContext(engine_manager=SimpleNamespace(), sources=[source], principal=_principal())
    api = ProbeAPI(
        host_context=ctx,
        retrieve_fn=fake_retrieve,
        grep_fn=fake_grep,
        lineage_fn=fake_lineage,
    )

    sem_res = await api.execute_spec(ProbeKind.SEMANTIC, {"query": "72h", "top_k": 5})
    assert [s.search_unit_id for s in sem_res.sections] == ["su-ok"]

    grep_res = await api.execute_spec(ProbeKind.EXACT_GREP, {"pattern": "72 hours"})
    assert [s.search_unit_id for s in grep_res.sections] == ["su-ok"]

    lin_res = await api.execute_spec(ProbeKind.LINEAGE_CHECK, {"unit_ids": ["su-old"]})
    assert len(lin_res.lineage_edges) == 1
    assert lin_res.lineage_edges[0].edge_type == "SUPERSEDES"
    assert [s.search_unit_id for s in lin_res.sections] == ["su-ok"]


@pytest.mark.asyncio
async def test_legacy_react_escalation_injects_escalation_directive_into_turn2_system_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W2 fix: escalation_reasons is no longer silent — Turn 2 receives [Cortex Escalation Signal]."""

    @asynccontextmanager
    async def _noop_session():
        yield SimpleNamespace()

    from sag_api.core.config import settings

    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    monkeypatch.setattr(settings, "cortex_enabled", False)
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-esc-1"))

    sec_bridge = _sec(
        "su-b1",
        "DOC-CHKO-RCA-008.md",
        "Lỗi 409 checkout do làm tròn số thực thuế giỏ hàng.",
        evidence_role="IMPACT_DOWNSTREAM",
    )

    async def fake_retrieve(*_a, **_kw) -> SearchOutcome:
        return SearchOutcome(query="409", sections=[sec_bridge], stats={})

    monkeypatch.setattr(search_unit_retrieval_service, "retrieve_search_unit_sections", fake_retrieve)

    seen_system_prompts: list[str] = []

    class CaptureSystemLLM:
        configured = True
        complete = AsyncMock(side_effect=AssertionError("Clean answer should fast-pass"))

        async def stream_turn(
            self, request: ModelRequest, cancellation: CancellationToken
        ) -> AsyncIterator[ModelChunk]:
            del cancellation
            sys_msg = next((m.content for m in request.messages if m.role == "system"), "")
            seen_system_prompts.append(str(sys_msg))
            if request.turn == 1:
                yield ModelChunk(
                    tool_calls=(ToolCall(id="c1", name="search_context", arguments={"query": "409"}),),
                    finish_reason="tool_calls",
                    usage=Usage(input_tokens=100, output_tokens=20),
                )
            else:
                yield ModelChunk(
                    text_delta="Lỗi 409 checkout do làm tròn số thực thuế giỏ hàng [1].",
                    finish_reason="stop",
                    usage=Usage(input_tokens=200, output_tokens=30),
                )

    reg = ToolRegistry()
    reg.register(SearchContextTool())
    plan = AskPlan(
        query="Lỗi 409 checkout do đâu?",
        user_message_id="u-esc",
        messages=[
            {"role": "system", "content": "Bạn là trợ lý."},
            {"role": "user", "content": "Lỗi 409 checkout do đâu?"},
        ],
        citations=[],
        route_decision={
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "project_documents",
            "answer_shape": "fact_answer",
            "retrieval_mode_hint": "auto",
            "confidence": 0.9,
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
                thread_id="t-esc",
                engine_manager=SimpleNamespace(),
                llm=CaptureSystemLLM(),
                tool_registry=reg,
                runtime=rt,
                knowledge_only=True,
                principal=_principal(),
            )
        ]

    assert len(seen_system_prompts) == 2
    assert "[Cortex Escalation Signal]" not in seen_system_prompts[0]
    assert "[Cortex Escalation Signal]" in seen_system_prompts[1]
    assert "multi-hop" in seen_system_prompts[1].lower()
    comp = next(e for e in events if e.type == EventType.RUN_COMPLETED.value).data["payload"]
    assert comp["cognitive_tier"] == "tier2_deep_ooda"
