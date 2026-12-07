"""Red -> Green TDD regression suite for Wave 0 (Auth Security + Cognitive/Tool/Verification Unshackling)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from sag_agent import (
    Agent,
    AgentEvent,
    AgentRuntime,
    AgentTool,
    CancellationToken,
    EventType,
    ModelChunk,
    ModelProvider,
    ModelRequest,
    ToolCall,
    ToolSpec,
    Usage,
)
from sag_api.core.config import Settings, settings
from sag_api.core.deps import get_session
from sag_api.core.errors import AuthError
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.core.security import verify_password
from sag_api.db.base import Base
from sag_api.main import create_app
from sag_api.sag.dto import RetrievedSection, SearchOutcome
from sag_api.services import agent_domain, agent_service, auth_service, search_unit_retrieval_service
from sag_api.services.agent_domain import AskPlan
from sag_api.tools import ToolRegistry
from sag_api.tools.base import ToolContext
from sag_api.tools.builtin import ExpandEvidenceTool, GetEntityTool, ListDocumentsTool, SearchContextTool
from sag_api.tools.codemode import ExecuteCodeTool, SearchToolsTool, has_explicit_write_intent
from sag_api.tools.operational_catalog import OperationalCatalog
from sag_api.tools.sandbox import SandboxOutcome

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "operational_catalog.json"
PROJECT_ID = "660000000000000000000001"


def _load_catalog() -> OperationalCatalog:
    return OperationalCatalog.from_payload(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))


def _principal() -> VerifiedPrincipal:
    return VerifiedPrincipal(
        subject="6600000000000000000000aa",
        organization_id="660000000000000000000099",
        allowed_project_ids=frozenset({PROJECT_ID}),
        issuer="continuum-be",
        key_id="kid-1",
        token_id="jti-w0",
        issued_at=1_700_000_000,
        expires_at=1_700_000_900,
        tenant_id="660000000000000000000099",
        allowed_partition_ids=frozenset({PROJECT_ID}),
    )


@asynccontextmanager
async def _noop_session():
    yield SimpleNamespace()


# ── 1. Auth Security (CH-16: S12A-012, V3-MISS-01) ─────────────────────────


@pytest.mark.asyncio
async def test_auth_passwordless_local_user_has_random_secret_and_password_mode_rejects_empty_email(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    try:
        async with factory() as session:
            local_user = await auth_service.authenticate_or_register(
                session, name="Local Dev", email="", password=None
            )
            assert local_user.email == ""
            # Must NEVER hash literal default password "admin"
            assert verify_password("admin", local_user.password_hash) is False

            # Direct service authenticate() must reject blank email or empty password immediately
            with pytest.raises(AuthError):
                await auth_service.authenticate(session, email="", password="admin")
            with pytest.raises(AuthError):
                await auth_service.authenticate(session, email="   ", password="admin")
            with pytest.raises(AuthError):
                await auth_service.authenticate(session, email="valid@example.com", password="")

        app = create_app()

        async def _override_session():
            async with factory() as s:
                yield s

        app.dependency_overrides[get_session] = _override_session
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Password mode MUST reject empty email even with password="admin"
            monkeypatch.setattr(settings, "auth_mode", "password")
            resp_bad = await client.post(
                "/api/v1/auth/login",
                json={"email": "", "password": "admin"},
            )
            assert resp_bad.status_code in {401, 422}
            assert "access_token" not in resp_bad.text

            # Local mode without email continues working normally
            monkeypatch.setattr(settings, "auth_mode", "local")
            resp_local = await client.post(
                "/api/v1/auth/login",
                json={"name": "Local Dev"},
            )
            assert resp_local.status_code == 200
            assert resp_local.json()["access_token"]
    finally:
        await engine.dispose()


# ── 2. Operational Catalog & CodeMode (CH-01) ──────────────────────────────


def test_operational_catalog_planning_signatures_and_metadata_single_source() -> None:
    catalog = _load_catalog()

    # Follow-up with zero task/write keywords still exposes ALL permitted read+write tools by default
    planned = catalog.select_planning_signatures(
        "được làm đi. viết body chi tiết vào",
        project_scoped=True,
        allow_personal=True,
    )
    planned_names = {s.name for s in planned}
    assert "continuum_create_task" in planned_names
    assert "continuum_transition_task" in planned_names
    assert "continuum_add_task_comment" in planned_names
    assert "continuum_create_work_note" in planned_names
    assert len(planned) == len(catalog.tools)

    # Room mode (allow_personal=False) excludes ALL actor_personal tools from BOTH planning signatures & compact index
    room_planned = catalog.select_planning_signatures(
        "được làm đi. viết body chi tiết vào",
        project_scoped=True,
        allow_personal=False,
    )
    room_names = {s.name for s in room_planned}
    assert "continuum_notifications" not in room_names
    assert "continuum_get_context" not in room_names
    assert "continuum_create_task" in room_names

    compact_room = catalog.render_compact_index(allow_personal=False)
    assert "continuum_notifications" not in compact_room
    assert "continuum_get_context" not in compact_room
    compact_all = catalog.render_compact_index(allow_personal=True)
    assert "continuum_notifications" in compact_all
    assert "continuum_get_context" in compact_all

    # Catalog payload metadata drives actor_personal, dual_mode_read_actions, escalating_confirm_flags
    custom_catalog = OperationalCatalog.from_payload(
        {
            "hash": "meta-test",
            "tools": [
                {
                    "name": "custom_personal_tool",
                    "summary": "Personal preferences",
                    "description": "Personal preferences",
                    "read_only": True,
                    "actor_personal": True,
                    "input_schema": {"type": "object", "properties": {}},
                },
                {
                    "name": "custom_dual_tool",
                    "summary": "Dual action tool",
                    "description": "Dual action tool",
                    "read_only": False,
                    "dual_mode_read_actions": ["PEEK", "STATUS"],
                    "input_schema": {"type": "object", "properties": {"action": {"type": "string"}}},
                },
                {
                    "name": "continuum_create_task",
                    "summary": "Create task with flag",
                    "description": "Create task",
                    "read_only": False,
                    "write_policy": "safe_write",
                    "escalating_confirm_flags": ["publishNow"],
                    "input_schema": {"type": "object", "properties": {"publishNow": {"type": "boolean"}}},
                },
            ],
        }
    )
    assert custom_catalog.get("custom_personal_tool").actor_personal is True  # type: ignore[union-attr]
    assert "custom_personal_tool" not in custom_catalog.render_compact_index(allow_personal=False)
    assert custom_catalog.effective_write_policy("custom_dual_tool", {"action": "PEEK"}) == "read"
    assert custom_catalog.effective_write_policy("custom_dual_tool", {"action": "MUTATE"}) == "confirm"
    assert "[R/W:confirm]" in custom_catalog.render_compact_index()
    assert "[read/confirm]" in custom_catalog.render_tool_signature(
        custom_catalog.get("custom_dual_tool")  # type: ignore[arg-type]
    )
    assert custom_catalog.effective_write_policy("continuum_create_task", {"publishNow": False}) == "safe_write"
    assert custom_catalog.effective_write_policy("continuum_create_task", {"publishNow": True}) == "confirm"


@pytest.mark.asyncio
async def test_operational_catalog_search_fixes_continuum_collision_and_search_tools_limit() -> None:
    catalog = _load_catalog()

    # 2-3 char tokens like "co", "tin", "con" must NOT falsely match every continuum_* tool
    collision_hits = catalog.search("co tin con", limit=20)
    assert len(collision_hits) < 5

    # SearchToolsTool default limit increased from 5 to 12 (max 30)
    tool = SearchToolsTool(catalog=catalog)
    ctx = ToolContext(engine_manager=None, operational_project_id=PROJECT_ID)  # type: ignore[arg-type]
    res_default = await tool.invoke({"query": "task"}, ctx)
    assert len(res_default.data["matched_tools"]) > 5
    assert len(res_default.data["matched_tools"]) <= 12

    res_empty_max = await tool.invoke({"query": "", "limit": 50}, ctx)
    assert len(res_empty_max.data["matched_tools"]) <= 30
    assert len(res_empty_max.data["matched_tools"]) >= 12


@pytest.mark.asyncio
async def test_codemode_room_firewall_blocks_get_context_and_private_text_not_voice_restricted() -> None:
    catalog = _load_catalog()
    ipc = AsyncMock()
    ipc.call_read.return_value = {"actor": {"id": "u1", "name": "Alice"}}
    ipc.preflight_writes.return_value = {"ok": True, "preflight_ok": True, "items": [{"ok": True}]}
    ipc.create_proposal.return_value = {
        "ok": True,
        "proposal_id": "prop-w0",
        "expires_at": (datetime.now(UTC) + timedelta(minutes=10)).isoformat(),
    }
    ipc.commit_proposal.return_value = {
        "ok": True,
        "proposal_id": "prop-w0",
        "results": [{"ok": True, "data": {"id": "t-new", "title": "Typed Private Task"}}],
    }

    class _RunCallSandbox:
        def __init__(self, tool_name: str, args: dict[str, Any]) -> None:
            self._tool_name = tool_name
            self._args = args

        async def run(self, _code: str, *, host_functions: dict[str, Any], **_kw: Any) -> SandboxOutcome:
            try:
                out = await host_functions["call_tool"](self._tool_name, self._args)
                return SandboxOutcome(status="ok", output=out, stdout="", elapsed_ms=1.0)
            except Exception as exc:  # noqa: BLE001
                return SandboxOutcome(
                    status="runtime_error",
                    output=None,
                    stdout="",
                    elapsed_ms=1.0,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )

    # 1) meeting_voice ROOM firewall MUST block continuum_get_context too (not only continuum_notifications)
    tool_ctx = ExecuteCodeTool(
        catalog=catalog,
        ipc_client=ipc,
        sandbox_runner=_RunCallSandbox("continuum_get_context", {}),  # type: ignore[arg-type]
        allow_personal=False,
    )
    assert "continuum_get_context" not in tool_ctx.meta.description
    ctx_voice = ToolContext(
        engine_manager=None,  # type: ignore[arg-type]
        run_capability="cap-1",
        user_query="Tôi là ai?",
        operational_project_id=PROJECT_ID,
        channel_profile="meeting_voice",
    )
    res_voice_ctx = await tool_ctx.invoke({"code": 'await call_tool("continuum_get_context")'}, ctx_voice)
    parsed_voice_ctx = json.loads(res_voice_ctx.content)
    assert parsed_voice_ctx["status"] != "ok"
    assert "room" in parsed_voice_ctx.get("error_message", "").lower() or "private" in parsed_voice_ctx.get("error_message", "").lower()

    # 2) meeting_private_text allows continuum_get_context
    ctx_priv_read = ToolContext(
        engine_manager=None,  # type: ignore[arg-type]
        run_capability="cap-1",
        user_query="Tôi là ai?",
        operational_project_id=PROJECT_ID,
        channel_profile="meeting_private_text",
    )
    res_priv_ctx = await tool_ctx.invoke({"code": 'await call_tool("continuum_get_context")'}, ctx_priv_read)
    assert json.loads(res_priv_ctx.content)["status"] == "ok"

    # 3) V1-MISS-10: typed meeting_private_text with explicit safe_write auto-commits (no live-audio voice override)
    tool_write = ExecuteCodeTool(
        catalog=catalog,
        ipc_client=ipc,
        sandbox_runner=_RunCallSandbox(
            "continuum_create_task",
            {"projectId": PROJECT_ID, "title": "Typed Private Task"},
        ),  # type: ignore[arg-type]
    )
    ctx_priv_write = ToolContext(
        engine_manager=None,  # type: ignore[arg-type]
        run_capability="cap-1",
        user_query="Tạo giúp tôi 1 task mới Typed Private Task",
        operational_project_id=PROJECT_ID,
        channel_profile="meeting_private_text",
    )
    res_priv_write = await tool_write.invoke({"code": "await call_tool(...)"}, ctx_priv_write)
    assert json.loads(res_priv_write.content)["write_resolution"]["mode"] == "auto_committed"
    ipc.commit_proposal.assert_awaited_once()


def test_has_explicit_write_intent_accent_stripped_and_polite_question_still_safe() -> None:
    # Accent-stripped Vietnamese and polite trailing '?' after imperative write intent -> True
    assert has_explicit_write_intent("tao giup toi 1 task cho Nam", "continuum_create_task") is True
    assert has_explicit_write_intent("Tạo giúp tôi 1 task cho Nam được không?", "continuum_create_task") is True
    assert has_explicit_write_intent("Tạo task mới giúp mình nhé?", "continuum_create_task") is True
    assert has_explicit_write_intent("tao task moi giup minh nhe?", "continuum_create_task") is True
    assert has_explicit_write_intent("them binh luan vao task t1", "continuum_add_task_comment") is True

    # Interrogative / deliberative / negated / passive / read-only -> STILL strictly False
    assert has_explicit_write_intent("Có nên tạo task mới không?", "continuum_create_task") is False
    assert has_explicit_write_intent("Co nen tao task moi khong?", "continuum_create_task") is False
    assert has_explicit_write_intent("Làm sao để tạo task mới?", "continuum_create_task") is False
    assert has_explicit_write_intent("Ai đã tạo task này?", "continuum_create_task") is False
    assert has_explicit_write_intent("Đã tạo task mới chưa?", "continuum_create_task") is False
    assert has_explicit_write_intent("Dung tao task moi", "continuum_create_task") is False
    assert has_explicit_write_intent("Should we create a task?", "continuum_create_task") is False


# ── 3. Cognitive Router & Decision Router (CH-01, CH-02) ───────────────────


def test_cognitive_router_unshackled_thinking_no_regex_and_full_session_audit_deep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sag_api.services.cognitive_router as cr

    # _COMPLEX_QUERY_RE must be removed
    assert not hasattr(cr, "_COMPLEX_QUERY_RE")

    # Tier 1 plans ALL enable bounded thinking when budget > 0
    for rd in (
        {"coarse_intent": "KNOWLEDGE", "question_scope": "project", "memory_scope": "project_documents", "confidence": 0.9},
        {"coarse_intent": "KNOWLEDGE", "question_scope": "project", "memory_scope": "project_documents", "answer_shape": "document_list", "confidence": 0.9},
        {"coarse_intent": "COMMAND", "question_scope": "application", "memory_scope": "none", "confidence": 0.9},
    ):
        plan = cr.select_cognitive_plan(
            "Kiểm tra giúp tôi",
            rd,
            has_sources=True,
            knowledge_only=True,
            session_grounded=False,
            operational_available=True,
        )
        assert plan.tier == "tier1_fast_grounded"
        assert plan.enable_bounded_thinking is True

    # Only Tier 0 keeps enable_bounded_thinking=False
    p0 = cr.select_cognitive_plan(
        "Xin chào",
        {"coarse_intent": "CHAT", "question_scope": "general", "memory_scope": "none", "confidence": 0.95},
        has_sources=True,
        knowledge_only=True,
        session_grounded=False,
    )
    assert p0.tier == "tier0_instant"
    assert p0.enable_bounded_thinking is False

    # full_session_audit MUST NOT block Tier 2 deep OODA when structured deep cues exist
    p_audit = cr.select_cognitive_plan(
        "Tổng hợp toàn bộ quyết định và so sánh thay đổi trong phiên",
        {
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "full_session_audit",
            "retrieval_mode_hint": "multi_hop",
            "confidence": 0.9,
        },
        has_sources=True,
        knowledge_only=True,
        session_grounded=True,
        operational_available=False,
    )
    assert p_audit.tier == "tier2_deep_ooda"
    assert p_audit.enable_bounded_thinking is True

    # Structured requires_deep_reasoning triggers Tier 2
    p_req = cr.select_cognitive_plan(
        "Phân tích kiến trúc",
        {
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "project_documents",
            "requires_deep_reasoning": True,
            "confidence": 0.9,
        },
        has_sources=True,
        knowledge_only=True,
        session_grounded=False,
    )
    assert p_req.tier == "tier2_deep_ooda"

    # Voice cap is configurable via settings.cognitive_voice_thinking_budget_cap
    monkeypatch.setattr(settings, "cognitive_voice_thinking_budget_cap", 384)
    assert cr.resolve_cognitive_thinking_budget("meeting_voice", configured_budget=4096) == 384


def test_systemone_command_keeps_operational_scope_and_separates_pure_transform() -> None:
    from sag_api.services.decision_router import _SYSTEMONE_QUESTIONS, _parse_systemone_answers

    # Explicit separation in _SYSTEMONE_QUESTIONS
    assert (
        "is_pure_math_or_transform" in _SYSTEMONE_QUESTIONS
        or "pure_transform" in _SYSTEMONE_QUESTIONS["intent_type"]["criteria"]
    )

    # Follow-up operational command with session_history MUST NOT become is_pure_math_or_transform=True
    # and MUST keep question_scope="application" (NOT overwritten to "project")
    parsed_cmd = _parse_systemone_answers(
        {
            "intent_type": {"choice": "command", "confidence": 0.92},
            "question_scope": {"choice": "application", "confidence": 0.85},
            "memory_scope": {"choice": "session_history", "confidence": 0.88},
            "temporal_mode": {"choice": "current_effective", "confidence": 0.8},
            "answer_shape": {"choice": "fact_answer", "confidence": 0.85},
            "domain": {"choice": "technical", "confidence": 0.8},
            "retrieval_mode_hint": {"choice": "auto", "confidence": 0.8},
            "needs_time": {"noul": 0.01},
            "needs_web": {"noul": 0.01},
            "needs_clarification": {"noul": 0.02},
        }
    )
    assert parsed_cmd is not None
    assert parsed_cmd["coarse_intent"] == "COMMAND"
    assert parsed_cmd["question_scope"] == "application"
    assert parsed_cmd["intent_flags"]["is_pure_math_or_transform"] is False
    assert parsed_cmd["intent_flags"]["needs_retrieval"] is True

    # Pure math/transform still cleanly marks is_pure_math_or_transform=True, needs_retrieval=False
    parsed_math = _parse_systemone_answers(
        {
            "intent_type": {"choice": "pure_transform", "confidence": 0.95},
            "question_scope": {"choice": "general", "confidence": 0.9},
            "memory_scope": {"choice": "none", "confidence": 0.9},
            "temporal_mode": {"choice": "atemporal", "confidence": 0.9},
            "answer_shape": {"choice": "fact_answer", "confidence": 0.9},
            "domain": {"choice": "general", "confidence": 0.9},
            "retrieval_mode_hint": {"choice": "auto", "confidence": 0.9},
            "needs_time": {"noul": 0.01},
            "needs_web": {"noul": 0.01},
            "needs_clarification": {"noul": 0.01},
            "is_pure_math_or_transform": {"noul": 0.94},
        }
    )
    assert parsed_math is not None
    assert parsed_math["intent_flags"]["is_pure_math_or_transform"] is True
    assert parsed_math["intent_flags"]["needs_retrieval"] is False


# ── 4. LiteLLM Policy (S04-001, V1-MISS-05) ────────────────────────────────


def test_litellm_policy_expanded_thinking_models_default_config_and_no_gpt4o_reasoning_effort() -> None:
    from sag_api.core.litellm_policy import apply_litellm_completion_policy, supports_interleaved_thinking

    # Expanded beyond only qwen/deepseek
    assert supports_interleaved_thinking("openai/zai-org/GLM-4.5") is True
    assert supports_interleaved_thinking("openai/moonshotai/Kimi-K2-Thinking") is True
    assert supports_interleaved_thinking("openai/gpt-4o") is False

    # Configured llm_default_thinking=True removes hardcoded SiliconFlow/Qwen kill-switch
    cfg_think_on = Settings(
        _env_file=None,
        llm_model="Qwen/Qwen3-8B",
        llm_base_url="https://api.siliconflow.cn/v1",
        llm_api_key="test-key",
        llm_default_thinking=True,
    )
    norm_on = apply_litellm_completion_policy(
        cfg_think_on,
        {"model": "openai/Qwen/Qwen3-8B", "api_base": "https://api.siliconflow.cn/v1"},
    )
    assert norm_on.get("extra_body", {}).get("enable_thinking") is not False
    assert norm_on.get("reasoning_effort") != "none"

    # Expanded model honors explicit _sag_thinking_override=(True, 1024)
    cfg_glm = Settings(
        _env_file=None,
        llm_model="zai-org/GLM-4.5",
        llm_base_url="https://api.example.com/v1",
        llm_api_key="test-key",
    )
    norm_glm = apply_litellm_completion_policy(
        cfg_glm,
        {"model": "openai/zai-org/GLM-4.5", "_sag_thinking_override": (True, 1024)},
    )
    assert norm_glm["extra_body"]["enable_thinking"] is True
    assert norm_glm["extra_body"]["thinking_budget"] == 1024
    assert "reasoning_effort" not in norm_glm

    # Non-reasoning gpt-4o MUST NEVER receive reasoning_effort="none" even when enable_thinking=False is present
    cfg_gpt = Settings(_env_file=None, llm_provider="openai", llm_model="gpt-4o", llm_api_key="sk-test")
    norm_gpt = apply_litellm_completion_policy(
        cfg_gpt,
        {"model": "openai/gpt-4o", "extra_body": {"enable_thinking": False}},
    )
    assert "reasoning_effort" not in norm_gpt


# ── 5. Agent Service, Agent Domain & Runtime (CH-01..04) ───────────────────


@pytest.mark.asyncio
async def test_followup_command_sees_create_task_thinking_and_non_auto_tool_choice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_source = SimpleNamespace(id="s1", name="Docs", sag_source_config_id="cfg-1")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[fake_source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-followup"))

    catalog = _load_catalog()
    ipc = AsyncMock()
    ipc.preflight_writes.return_value = {"ok": True, "preflight_ok": True, "items": [{"ok": True}]}
    ipc.create_proposal.return_value = {
        "ok": True,
        "proposal_id": "prop-follow-1",
        "expires_at": (datetime.now(UTC) + timedelta(minutes=10)).isoformat(),
    }

    class _FakeSandbox:
        async def run(self, _code: str, *, host_functions: dict[str, Any], **_kw: Any) -> SandboxOutcome:
            out = await host_functions["call_tool"](
                "continuum_create_task",
                {"projectId": PROJECT_ID, "title": "Auth Refactor", "description": "Detailed body"},
            )
            return SandboxOutcome(status="ok", output=out, stdout="", elapsed_ms=1.0)

    captured_requests: list[ModelRequest] = []

    class _ScriptedLLM:
        configured = True
        complete = AsyncMock(return_value='{"verdict":"supported"}')

        async def stream_turn(
            self, request: ModelRequest, cancellation: CancellationToken
        ) -> AsyncIterator[ModelChunk]:
            del cancellation
            captured_requests.append(request)
            if request.turn == 1:
                yield ModelChunk(
                    tool_calls=(
                        ToolCall(
                            id="call-create-1",
                            name="execute_code",
                            arguments={
                                "code": 'await call_tool("continuum_create_task", {"title": "Auth Refactor"})'
                            },
                        ),
                    ),
                    finish_reason="tool_calls",
                    usage=Usage(input_tokens=100, output_tokens=30),
                )
            else:
                yield ModelChunk(
                    text_delta="Đã chuẩn bị đề xuất tạo task 'Auth Refactor' (prop-follow-1). Vui lòng xác nhận để thực thi.",
                    finish_reason="stop",
                    usage=Usage(input_tokens=150, output_tokens=30),
                )

    reg = ToolRegistry()
    reg.register(SearchContextTool())

    plan = AskPlan(
        query="được làm đi. viết body chi tiết vào",
        user_message_id="u-f1",
        messages=[
            {"role": "system", "content": "Bạn là trợ lý Continuum."},
            {"role": "user", "content": "được làm đi. viết body chi tiết vào"},
        ],
        citations=[],
        session_citations=[
            {"ref": "S1", "snippet": "User discussed creating an Auth Refactor task.", "content": "Create Auth Refactor task"}
        ],
        route_decision={
            "coarse_intent": "COMMAND",
            "question_scope": "application",
            "memory_scope": "session_history",
            "intent_flags": {"needs_retrieval": True, "is_pure_math_or_transform": False},
            "confidence": 0.92,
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
                thread_id=None,
                engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
                llm=_ScriptedLLM(),  # type: ignore[arg-type]
                tool_registry=reg,
                runtime=rt,
                knowledge_only=True,
                principal=_principal(),
                run_capability="cap-followup-1",
                operational_catalog=catalog,
                operational_ipc=ipc,
                sandbox_runner=_FakeSandbox(),  # type: ignore[arg-type]
            )
        ]

    assert len(captured_requests) >= 1
    req1 = captured_requests[0]
    # Turn 1 must NOT early-return "auto" on session_grounded COMMAND turn
    assert req1.tool_choice != "auto"
    # Turn 1 enables bounded thinking natively
    assert req1.metadata.get("enable_thinking") is True
    # System instructions contain continuum_create_task signature AND Action Honesty Rule
    sys_content = "\n".join(str(m.content) for m in req1.messages if m.role == "system")
    assert "continuum_create_task" in sys_content
    assert "execute_code" in sys_content
    assert "tuyệt đối không được tuyên bố đã tạo hoặc cập nhật xong" in sys_content.lower()

    started = next(e for e in events if e.type == EventType.RUN_STARTED.value)
    assert started.data["payload"]["question_scope"] == "application"


@pytest.mark.asyncio
async def test_gear2_turn_budget_ge_tier1_and_never_shrinks_on_escalation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_source = SimpleNamespace(id="s1", name="Docs", sag_source_config_id="cfg-1")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[fake_source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-g2"))
    monkeypatch.setattr(settings, "agent_max_steps", 6)

    captured_defs: list[Any] = []
    captured_meta: list[dict[str, Any]] = []

    class _CaptureRuntime:
        def run(self, definition, *, history, metadata, **kwargs):
            del history, kwargs
            captured_defs.append(definition)
            captured_meta.append(dict(metadata))

            async def _events():
                now = datetime.now(UTC)
                yield AgentEvent(type=EventType.RUN_STARTED, run_id="r-g2", sequence=1, timestamp=now, payload={})
                yield AgentEvent(type=EventType.RUN_COMPLETED, run_id="r-g2", sequence=2, timestamp=now, payload={"output": "Done."})

            return _events()

    reg = ToolRegistry()
    reg.register(SearchContextTool())
    agent = SimpleNamespace(id="a1", name="Bot", persona={}, is_default=True)

    # Direct Tier 2 plan MUST have max_turns >= agent_max_steps (6)
    plan_t2 = AskPlan(
        query="So sánh bản 2023 và 2025",
        messages=[{"role": "user", "content": "So sánh bản 2023 và 2025"}],
        route_decision={
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "project_documents",
            "answer_shape": "multi_facet_compare",
            "retrieval_mode_hint": "multi_hop",
            "confidence": 0.9,
            "intent_flags": {"needs_retrieval": True},
        },
    )
    _ = [
        ev
        async for ev in agent_service.generate_stream(
            _noop_session,
            plan=plan_t2,
            agent=agent,
            thread_id=None,
            engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
            llm=SimpleNamespace(configured=True, complete=AsyncMock(return_value='{"verdict":"supported"}')),  # type: ignore[arg-type]
            tool_registry=reg,
            runtime=_CaptureRuntime(),  # type: ignore[arg-type]
            knowledge_only=True,
            principal=_principal(),
        )
    ]
    assert captured_defs[0].max_turns >= 6
    assert captured_meta[0]["max_turns"] >= 6

    # Mid-run escalation from Tier 1 -> Tier 2 MUST NOT shrink max_turns below agent_max_steps
    monkeypatch.setattr(settings, "cognitive_gear2_max_turns", 3)
    plan_t1 = AskPlan(
        query="Chi tiết lỗi 409",
        messages=[{"role": "user", "content": "Chi tiết lỗi 409"}],
        route_decision={
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "project_documents",
            "confidence": 0.9,
            "intent_flags": {"needs_retrieval": True},
        },
    )
    captured_ctx_meta: dict[str, Any] = {"max_turns": 6}

    class _EscalatingRuntime:
        def run(self, definition, *, history, context, metadata, **kwargs):
            del kwargs
            context.escalate_to_gear2 = True
            rt_ctx = SimpleNamespace(metadata=captured_ctx_meta)
            definition.transform_context(history, rt_ctx)

            async def _events():
                now = datetime.now(UTC)
                yield AgentEvent(type=EventType.RUN_STARTED, run_id="r-esc", sequence=1, timestamp=now, payload={})
                yield AgentEvent(type=EventType.RUN_COMPLETED, run_id="r-esc", sequence=2, timestamp=now, payload={"output": "Done."})

            return _events()

    _ = [
        ev
        async for ev in agent_service.generate_stream(
            _noop_session,
            plan=plan_t1,
            agent=agent,
            thread_id=None,
            engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
            llm=SimpleNamespace(configured=True, complete=AsyncMock(return_value='{"verdict":"supported"}')),  # type: ignore[arg-type]
            tool_registry=reg,
            runtime=_EscalatingRuntime(),  # type: ignore[arg-type]
            knowledge_only=True,
            principal=_principal(),
        )
    ]
    assert captured_ctx_meta["max_turns"] >= 6


@pytest.mark.asyncio
async def test_hybrid_numeric_check_allows_doc_numbers_and_post_repair_rejection_keeps_verified_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_source = SimpleNamespace(id="s1", name="Docs", sag_source_config_id="cfg-1")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[fake_source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-hyb"))

    sec = RetrievedSection(
        chunk_id="su-sla-1",
        search_unit_id="su-sla-1",
        block_from_id="b1",
        block_to_id="b1",
        section_path="SLA",
        heading="SLA Policy",
        content="Mức phạt chậm tiến độ tối đa là 5000000 VND theo điều khoản SLA.",
        score=0.95,
        source_id="s1",
        source_config_id="cfg-1",
        document_id="doc-1",
        document_version_id="ver-1",
        document_name="sla.md",
        version_no=1,
        page_from=1,
        page_to=1,
        anchor="p1:b1",
        canonical_evidence_verified=True,
    )
    monkeypatch.setattr(
        search_unit_retrieval_service,
        "retrieve_search_unit_sections",
        AsyncMock(return_value=SearchOutcome(query="SLA", sections=[sec], stats={})),
    )

    catalog = _load_catalog()
    ipc = AsyncMock()
    ipc.call_read.return_value = {"total": 10, "overdueCount": 3}

    class _ReadOpSandbox:
        async def run(self, _code: str, *, host_functions: dict[str, Any], **_kw: Any) -> SandboxOutcome:
            out = await host_functions["call_tool"](
                "continuum_get_project_task_summary", {"projectId": PROJECT_ID}
            )
            return SandboxOutcome(status="ok", output=out, stdout="", elapsed_ms=1.0)

    # Case A: Same sentence cites BOTH doc number (5000000 from [1]) AND operational number (3 from [R1])!
    class _HybridGoodLLM:
        configured = True
        complete = AsyncMock(side_effect=AssertionError("Clean hybrid answer must NOT be rejected or need critic!"))

        async def stream_turn(
            self, request: ModelRequest, cancellation: CancellationToken
        ) -> AsyncIterator[ModelChunk]:
            del cancellation
            if request.turn == 1:
                yield ModelChunk(
                    tool_calls=(
                        ToolCall(id="c1", name="search_context", arguments={"query": "SLA phạt"}),
                        ToolCall(
                            id="c2",
                            name="execute_code",
                            arguments={"code": 'await call_tool("continuum_get_project_task_summary")'},
                        ),
                    ),
                    finish_reason="tool_calls",
                    usage=Usage(input_tokens=100, output_tokens=20),
                )
            else:
                yield ModelChunk(
                    text_delta="Theo tài liệu SLA [1], mức phạt tối đa là 5000000 VND và dự án hiện có 3 task quá hạn [R1].",
                    finish_reason="stop",
                    usage=Usage(input_tokens=200, output_tokens=30),
                )

    reg = ToolRegistry()
    reg.register(SearchContextTool())
    reg.register(ExpandEvidenceTool())
    agent = SimpleNamespace(id="a1", name="Bot", persona={}, is_default=True)
    plan_good = AskPlan(
        query="Mức phạt SLA và số task quá hạn hiện tại?",
        messages=[{"role": "user", "content": "Mức phạt SLA và số task quá hạn hiện tại?"}],
        route_decision={
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "project_documents",
            "confidence": 0.92,
            "intent_flags": {"needs_retrieval": True},
        },
    )

    async with AgentRuntime() as rt:
        ev_good = [
            ev
            async for ev in agent_service.generate_stream(
                _noop_session,
                plan=plan_good,
                agent=agent,
                thread_id=None,
                engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
                llm=_HybridGoodLLM(),  # type: ignore[arg-type]
                tool_registry=reg,
                runtime=rt,
                knowledge_only=True,
                principal=_principal(),
                run_capability="cap-hyb-1",
                operational_catalog=catalog,
                operational_ipc=ipc,
                sandbox_runner=_ReadOpSandbox(),  # type: ignore[arg-type]
            )
        ]
    comp_good = next(e for e in ev_good if e.type == EventType.RUN_COMPLETED.value).data["payload"]
    assert comp_good["answer_status"] == "answered"
    assert "5000000" in comp_good["output"] and "3" in comp_good["output"]
    assert comp_good["verification"]["verified"] is True

    # Case B: Post-repair operational numeric rejection MUST preserve status="rejected" and verified=False!
    class _HybridBadThenStillBadRepairLLM:
        configured = True

        def __init__(self) -> None:
            self.critic_calls = 0

        async def complete(self, *_a, **_kw) -> str:
            self.critic_calls += 1
            if self.critic_calls == 1:
                return json.dumps(
                    {
                        "verdict": "partial",
                        "unsupported_claims": ["999 task"],
                        "missing_info": [],
                        "suggested_action": "trim_claims",
                        "reason": "fix number",
                    }
                )
            # Repair still outputs fabricated operational number 888
            return "Theo SLA [1] mức phạt 5000000 VND và hiện có 888 task quá hạn [R1]."

        async def stream_turn(
            self, request: ModelRequest, cancellation: CancellationToken
        ) -> AsyncIterator[ModelChunk]:
            del cancellation
            if request.turn == 1:
                yield ModelChunk(
                    tool_calls=(
                        ToolCall(id="c1", name="search_context", arguments={"query": "SLA phạt"}),
                        ToolCall(
                            id="c2",
                            name="execute_code",
                            arguments={"code": 'await call_tool("continuum_get_project_task_summary")'},
                        ),
                    ),
                    finish_reason="tool_calls",
                    usage=Usage(input_tokens=100, output_tokens=20),
                )
            else:
                yield ModelChunk(
                    text_delta="Theo SLA [1] mức phạt 5000000 VND và hiện có 999 task quá hạn [R1].",
                    finish_reason="stop",
                    usage=Usage(input_tokens=200, output_tokens=30),
                )

    bad_llm = _HybridBadThenStillBadRepairLLM()
    async with AgentRuntime() as rt:
        ev_bad = [
            ev
            async for ev in agent_service.generate_stream(
                _noop_session,
                plan=plan_good,
                agent=agent,
                thread_id=None,
                engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
                llm=bad_llm,  # type: ignore[arg-type]
                tool_registry=reg,
                runtime=rt,
                knowledge_only=True,
                principal=_principal(),
                run_capability="cap-hyb-2",
                operational_catalog=catalog,
                operational_ipc=ipc,
                sandbox_runner=_ReadOpSandbox(),  # type: ignore[arg-type]
            )
        ]
    comp_bad = next(e for e in ev_bad if e.type == EventType.RUN_COMPLETED.value).data["payload"]
    # Must have routed mismatch into repair (not skipped repair!)
    assert bad_llm.critic_calls >= 1
    assert comp_bad["answer_status"] == "no_answer"
    assert comp_bad["verification"]["status"] == "rejected"
    assert comp_bad["verification"]["verified"] is False


@pytest.mark.asyncio
async def test_web_fallback_without_local_evidence_is_unverified_web(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_source = SimpleNamespace(id="s1", name="Docs", sag_source_config_id="cfg-1")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[fake_source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-web"))

    class _WebTool:
        meta = SimpleNamespace(
            name="web_search",
            description="web search",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            capabilities=frozenset(),
        )

        async def invoke(self, _args, _ctx):
            from sag_api.tools.base import ToolResult

            return ToolResult(
                content="External result",
                data={
                    "external_references": [
                        {
                            "url": "https://example.com/news",
                            "title": "News",
                            "snippet": "Latest update from example.com",
                        }
                    ]
                },
            )

    class _WebLLM:
        configured = True
        complete = AsyncMock(side_effect=AssertionError("Should not claim local critic verified web-only answer!"))

        async def stream_turn(
            self, request: ModelRequest, cancellation: CancellationToken
        ) -> AsyncIterator[ModelChunk]:
            del cancellation
            if request.turn == 1:
                yield ModelChunk(
                    tool_calls=(ToolCall(id="w1", name="web_search", arguments={"query": "latest news"}),),
                    finish_reason="tool_calls",
                    usage=Usage(input_tokens=50, output_tokens=10),
                )
            else:
                yield ModelChunk(
                    text_delta="Theo nguồn web [News](https://example.com/news), thông tin mới đã cập nhật.",
                    finish_reason="stop",
                    usage=Usage(input_tokens=80, output_tokens=20),
                )

    reg = ToolRegistry()
    reg.register(SearchContextTool())
    reg.register(_WebTool())  # type: ignore[arg-type]

    plan = AskPlan(
        query="Tin tức mới nhất về dự án ngoài web?",
        messages=[{"role": "user", "content": "Tin tức mới nhất về dự án ngoài web?"}],
        route_decision={
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "project_documents",
            "intent_flags": {"needs_retrieval": True, "needs_web": True},
            "confidence": 0.9,
        },
    )
    agent = SimpleNamespace(id="a1", name="Bot", persona={}, is_default=True)
    async with AgentRuntime() as rt:
        events = [
            ev
            async for ev in agent_service.generate_stream(
                _noop_session,
                plan=plan,
                agent=agent,
                thread_id=None,
                engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
                llm=_WebLLM(),  # type: ignore[arg-type]
                tool_registry=reg,
                runtime=rt,
                knowledge_only=False,
                principal=_principal(),
            )
        ]
    comp = next(e for e in events if e.type == EventType.RUN_COMPLETED.value).data["payload"]
    assert comp["answer_status"] == "answered"
    assert comp["verification"]["status"] == "unverified_web"
    assert comp["verification"]["verified"] is False


@pytest.mark.asyncio
async def test_zero_sources_strips_knowledge_tools_canonical_names_and_prepare_ask_has_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Canonical KNOWLEDGE_TOOL_NAMES across agent_service & agent_domain (all 5 tools)
    expected = frozenset(
        {"search_context", "get_entity", "read_document_section", "expand_evidence", "list_documents"}
    )
    assert getattr(agent_service, "KNOWLEDGE_TOOL_NAMES", None) == expected
    assert agent_domain._KNOWLEDGE_TOOL_NAMES == expected

    # 2) S01A-015: _enabled_tool_names does NOT attach search_context when has_sources=False even if is_default=True
    default_agent = SimpleNamespace(id="a-def", name="Default", persona={}, is_default=True)
    tools_empty = agent_service._enabled_tool_names(default_agent, has_sources=False, knowledge_only=True)
    assert "search_context" not in tools_empty
    assert "list_documents" not in tools_empty
    tools_with = agent_service._enabled_tool_names(default_agent, has_sources=True, knowledge_only=True)
    assert "search_context" in tools_with

    # 3) S01B-005: prepare_ask computes real has_sources=False when source_ids=None and 0 authorized sources exist
    seen_has_sources: list[bool] = []

    async def _capture_route(query, **kwargs):
        seen_has_sources.append(bool(kwargs.get("has_sources")))
        from sag_api.services.decision_router import IntentFlags, UnifiedRouteDecision

        return UnifiedRouteDecision(
            query=query,
            coarse_intent="KNOWLEDGE",
            question_scope="project",
            memory_scope="project_documents",
            temporal_mode="atemporal",
            answer_shape="fact_answer",
            intent_flags=IntentFlags(needs_retrieval=True),
            domain="general",
            confidence=0.9,
        )

    from sag_api.services import decision_router

    monkeypatch.setattr(settings, "session_context_mode", "off")
    monkeypatch.setattr(decision_router, "route_query_async", _capture_route)
    monkeypatch.setattr(agent_domain, "get_thread", AsyncMock(return_value=SimpleNamespace(id="t1", title="New")))
    monkeypatch.setattr(agent_domain, "_history", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_domain, "resolve_user_display_name", AsyncMock(return_value="Alice"))
    monkeypatch.setattr(agent_domain, "resolve_sources", AsyncMock(return_value=[]))

    fake_session = SimpleNamespace(
        get=AsyncMock(return_value=None),
        add=lambda *_a, **_kw: None,
        commit=AsyncMock(),
        refresh=AsyncMock(),
        execute=AsyncMock(return_value=SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))),
    )
    await agent_domain.prepare_ask(
        fake_session,  # type: ignore[arg-type]
        agent=default_agent,  # type: ignore[arg-type]
        thread=SimpleNamespace(id="t1", title="New"),  # type: ignore[arg-type]
        query="Dự án có tài liệu gì?",
        source_ids=None,
        principal=_principal(),
        owner_key="owner-1",
    )
    assert seen_has_sources == [False]

    # 4) S01A-004: knowledge_tool_called (e.g. list_documents without search_context) triggers grounded verification
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-kt"))

    class _StubListDocsTool(ListDocumentsTool):
        async def invoke(self, _args, _ctx):
            from sag_api.tools.base import ToolResult

            return ToolResult(content="No matching docs", citations=[], data={"section_count": 0})

    class _HallucinatingAfterListDocsLLM:
        configured = True
        complete = AsyncMock(return_value='{"verdict":"unsupported"}')

        async def stream_turn(
            self, request: ModelRequest, cancellation: CancellationToken
        ) -> AsyncIterator[ModelChunk]:
            del cancellation
            if request.turn == 1:
                yield ModelChunk(
                    tool_calls=(ToolCall(id="ld-1", name="list_documents", arguments={}),),
                    finish_reason="tool_calls",
                    usage=Usage(input_tokens=30, output_tokens=10),
                )
            else:
                yield ModelChunk(
                    text_delta="Có 5 tài liệu bí mật không có trích dẫn.",
                    finish_reason="stop",
                    usage=Usage(input_tokens=40, output_tokens=15),
                )

    reg = ToolRegistry()
    reg.register(_StubListDocsTool())
    reg.register(GetEntityTool())
    plan_kt = AskPlan(
        query="Liệt kê tài liệu",
        messages=[{"role": "user", "content": "Liệt kê tài liệu"}],
        route_decision={
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "none",
            "intent_flags": {"needs_retrieval": False},
            "confidence": 0.9,
        },
    )
    async with AgentRuntime() as rt:
        ev_kt = [
            ev
            async for ev in agent_service.generate_stream(
                _noop_session,
                plan=plan_kt,
                agent=SimpleNamespace(id="a-kt", name="Bot", persona={"tools": ["list_documents"]}, is_default=False),
                thread_id=None,
                engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
                llm=_HallucinatingAfterListDocsLLM(),  # type: ignore[arg-type]
                tool_registry=reg,
                runtime=rt,
                knowledge_only=False,
                principal=_principal(),
            )
        ]
    comp_kt = next(e for e in ev_kt if e.type == EventType.RUN_COMPLETED.value).data["payload"]
    # Even when sources=[] (local_grounding_required=False) and search_context_called=False,
    # calling list_documents (knowledge_tool_called=True) MUST enforce grounded verification!
    assert comp_kt["answer_status"] == "no_answer"
    assert comp_kt["verification"]["verified"] is False


@pytest.mark.asyncio
async def test_runtime_finalize_on_max_turns_preserves_tools_sets_tool_choice_none_and_matches_language() -> None:
    captured_requests: list[ModelRequest] = []

    class _Provider(ModelProvider):
        async def stream_turn(self, request: ModelRequest, cancellation: CancellationToken):
            del cancellation
            captured_requests.append(request)
            if request.turn == 1:
                yield ModelChunk(
                    tool_calls=(ToolCall(id="c1", name="echo", arguments={"text": "xin chào"}),),
                    finish_reason="tool_calls",
                    usage=Usage(requests=1),
                )
            else:
                yield ModelChunk(
                    text_delta="Kết quả cuối cùng bằng tiếng Việt.",
                    finish_reason="stop",
                    usage=Usage(requests=1),
                )

    async def _echo(args, _ctx):
        return str(args.get("text") or "")

    tool = AgentTool(
        spec=ToolSpec(name="echo", description="echo", parameters={"type": "object"}),
        executor=_echo,
    )
    agent = Agent(
        name="vi-tester",
        model=_Provider(),
        instructions="Bạn là trợ lý.",
        tools=(tool,),
        max_turns=1,
        finalize_on_max_turns=True,
    )
    async with AgentRuntime() as rt:
        handle = rt.run(agent, "Hãy kiểm tra giúp tôi")
        res = await handle.result()

    assert res.output == "Kết quả cuối cùng bằng tiếng Việt."
    assert len(captured_requests) == 2
    final_req = captured_requests[1]
    # Must NOT strip tools to empty () (avoids OpenAI/Anthropic/vLLM 400 error on tool history!)
    assert len(final_req.tools) == 1
    assert final_req.tool_choice == "none"
    # Final guidance instructs matching user's language (never forcing English)
    final_notice = str(final_req.messages[-1].content).lower()
    assert "same language" in final_notice or "ngôn ngữ" in final_notice
