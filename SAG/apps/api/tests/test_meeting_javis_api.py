"""Red-first TDD tests for internal Meeting JARVIS Voice endpoint (`POST /api/v1/internal/meeting-javis/ask`)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from sag_agent import EventType
from sag_api.core.config import settings
from sag_api.core.deps import (
    get_agent_runtime,
    get_engine_manager,
    get_llm,
    get_session,
    get_tool_registry,
)
from sag_api.main import create_app
from sag_api.services import agent_domain as svc
from sag_api.services import agent_service
from sag_api.services.proposal_confirmation import classify_confirmation_reply

ENDPOINT = "/api/v1/internal/meeting-javis/ask"
VALID_SERVICE_TOKEN = "s" * 40
VALID_ORG_ID = "6ad88b71ed7cd148fcd0e619"
VALID_PROJECT_ID = "6ad88b71ed7cd148fcd0e620"
VALID_MEETING_ID = "6ad88b71ed7cd148fcd0e621"
SPEAKER_A_ID = "6ad88b6fed7cd148fcd0e616"
SPEAKER_B_ID = "6ad88b6fed7cd148fcd0e617"


def _headers(
    *,
    token: str | None = VALID_SERVICE_TOKEN,
    org_id: str | None = VALID_ORG_ID,
    project_id: str | None = VALID_PROJECT_ID,
    user_id: str | None = SPEAKER_A_ID,
    meeting_id: str | None = VALID_MEETING_ID,
    run_capability: str | None = "rcap_test_voice_01",
) -> dict[str, str]:
    headers: dict[str, str] = {}
    if token is not None:
        headers["X-SAG-BFF-Service-Token"] = token
    if org_id is not None:
        headers["X-Continuum-Organization-Id"] = org_id
    if project_id is not None:
        headers["X-Continuum-Project-Id"] = project_id
    if user_id is not None:
        headers["X-Continuum-User-Id"] = user_id
    if meeting_id is not None:
        headers["X-Continuum-Meeting-Id"] = meeting_id
    if run_capability is not None:
        headers["X-Continuum-Run-Capability"] = run_capability
    return headers


@pytest.mark.parametrize(
    "text,expected",
    [
        ("ừ xác nhận đi", "confirm"),
        ("ờ đồng ý nhé", "confirm"),
        ("vâng chốt đi", "confirm"),
        ("dạ xác nhận ạ", "confirm"),
        ("thôi hủy đi", "cancel"),
        ("ờ thôi bỏ qua đi", "cancel"),
        ("dạ không làm đâu ạ", "cancel"),
        ("ừ để tôi kiểm tra lại báo cáo rồi xác nhận sau nhé", "other"),
    ],
)
def test_colloquial_spoken_vietnamese_confirmation_classifier(text: str, expected: str) -> None:
    assert classify_confirmation_reply(text) == expected


@pytest.mark.asyncio
async def test_meeting_javis_auth_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "bff_service_token", VALID_SERVICE_TOKEN)
    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Missing service token -> 403
        r1 = await client.post(ENDPOINT, headers=_headers(token=None), json={"query": "Xin chào"})
        assert r1.status_code == 403

        # Wrong service token -> 403
        r2 = await client.post(
            ENDPOINT, headers=_headers(token="wrong-token"), json={"query": "Xin chào"}
        )
        assert r2.status_code == 403

        # Non-24-hex project ID -> 403
        r3 = await client.post(
            ENDPOINT, headers=_headers(project_id="not-hex"), json={"query": "Xin chào"}
        )
        assert r3.status_code == 403


@pytest.mark.asyncio
async def test_meeting_javis_multi_speaker_rolling_context_and_voice_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "bff_service_token", VALID_SERVICE_TOKEN)

    fake_llm = SimpleNamespace(configured=True)
    fake_agent = SimpleNamespace(id="agent-default", name="Continuum", persona={}, is_default=True)

    async def _fake_get_default_agent(_session: Any) -> Any:
        return fake_agent

    monkeypatch.setattr(svc, "get_default_agent", _fake_get_default_agent)

    captured_calls: list[dict[str, Any]] = []

    async def _fake_generate_stream(
        _session_factory: Any, **kwargs: Any
    ) -> AsyncIterator[agent_service.AgentStreamEvent]:
        captured_calls.append(kwargs)
        plan = kwargs["plan"]
        yield agent_service.AgentStreamEvent(
            type=EventType.RUN_COMPLETED.value,
            data={
                "version": 1,
                "type": EventType.RUN_COMPLETED.value,
                "run_id": "run-voice-1",
                "sequence": 1,
                "timestamp": datetime.now(UTC).isoformat(),
                "turn": 1,
                "payload": {
                    "output": f"Dự án hiện có 12 công việc đang mở [R1] và Minh vừa nhắc tới API [S1]. (q={plan.query})",
                    "citations": [],
                    "steps": [],
                    "answer_status": "answered",
                },
            },
        )

    monkeypatch.setattr(agent_service, "generate_stream", _fake_generate_stream)

    app = create_app()
    app.dependency_overrides[get_llm] = lambda: fake_llm
    app.dependency_overrides[get_session] = lambda: AsyncMock()
    app.dependency_overrides[get_engine_manager] = lambda: SimpleNamespace()
    app.dependency_overrides[get_tool_registry] = lambda: SimpleNamespace()
    app.dependency_overrides[get_agent_runtime] = lambda: SimpleNamespace()

    payload = {
        "query": "Kiểm tra số công việc đang mở và điều Minh vừa nói",
        "speaker_name": "Nguyễn An",
        "scope": "ROOM",
        "channel_profile": "meeting_voice",
        "rolling_context": [
            {
                "speaker_id": SPEAKER_B_ID,
                "speaker_name": "Trần Minh",
                "ts_ms": 1733200000000,
                "text": "Mình vừa cập nhật endpoint API thanh toán xong nhé.",
            }
        ],
    }

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Speaker A asks
        resp_a = await client.post(ENDPOINT, headers=_headers(user_id=SPEAKER_A_ID), json=payload)
        assert resp_a.status_code == 200
        assert "text/event-stream" in resp_a.headers.get("content-type", "")
        assert "run.completed" in resp_a.text

        # Speaker B asks immediately in the same meeting without single-owner thread lock!
        resp_b = await client.post(ENDPOINT, headers=_headers(user_id=SPEAKER_B_ID), json=payload)
        assert resp_b.status_code == 200

    assert len(captured_calls) == 2
    first_call = captured_calls[0]
    assert first_call["thread_id"] is None
    assert first_call["principal"].subject == SPEAKER_A_ID
    assert first_call["principal"].allowed_project_ids == frozenset({VALID_PROJECT_ID})
    assert first_call["run_capability"] == "rcap_test_voice_01"

    first_plan = first_call["plan"]
    assert first_plan.channel_profile == "meeting_voice"
    assert len(first_plan.session_citations) == 1
    assert first_plan.session_citations[0]["ref"] == "S1"
    assert "Trần Minh" in first_plan.session_citations[0]["snippet"]

    second_call = captured_calls[1]
    assert second_call["principal"].subject == SPEAKER_B_ID


@pytest.mark.asyncio
async def test_stateless_voice_pending_proposal_cancel_and_scene_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AskPlan.channel_profile='meeting_voice' and AskPlan.pending_proposal work with thread_id=None."""
    monkeypatch.setattr(settings, "operational_plane_enabled", True)
    future_iso = (datetime.now(UTC) + timedelta(minutes=5)).isoformat()
    plan = svc.AskPlan(
        query="thôi hủy đi",
        messages=[
            {"role": "system", "content": "System base"},
            {"role": "user", "content": "thôi hủy đi"},
        ],
        channel_profile="meeting_voice",
        pending_proposal={
            "proposal_id": "prop-voice-99",
            "summary": "continuum_transition_task(DONE)",
            "expires_at": future_iso,
        },
    )

    class _DummySessionCtx:
        async def __aenter__(self) -> Any:
            return AsyncMock()

        async def __aexit__(self, *args: Any) -> None:
            return None

    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[]))
    events = [
        ev
        async for ev in agent_service.generate_stream(
            lambda: _DummySessionCtx(),  # type: ignore[arg-type]
            plan=plan,
            agent=SimpleNamespace(id="ag-1", name="Continuum", persona={}),
            thread_id=None,
            engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
            llm=SimpleNamespace(configured=True),  # type: ignore[arg-type]
            tool_registry=SimpleNamespace(has=lambda _n: False),  # type: ignore[arg-type]
            knowledge_only=True,
            run_capability="rcap_voice_cancel",
            operational_ipc=AsyncMock(),
        )
    ]
    completed = [e for e in events if e.type == EventType.RUN_COMPLETED.value]
    assert len(completed) == 1
    payload = completed[0].data["payload"]
    assert "Đã hủy đề xuất" in payload["output"]
    assert payload["steps"][0]["status"] == "cancelled"
    assert payload["steps"][0]["proposal_id"] == "prop-voice-99"
    # Confirm helper builds concise spoken prompt note when channel_profile == 'meeting_voice'
    note = agent_service.build_meeting_voice_scene_note()
    assert "[R1]" in note and "2–4 câu" in note
    assert json.loads(json.dumps(payload))["answer_status"] == "answered"


@pytest.mark.asyncio
async def test_voice_channel_forces_draft_staging_for_create_task_and_supports_patched_writes() -> None:
    """OU.1: Voice turns stage continuum_create_task as an editable Draft instead of auto-committing."""
    from sag_api.services.proposal_confirmation import resolve_pending_proposal_turn
    from sag_api.tools.base import ToolContext
    from sag_api.tools.codemode import ExecuteCodeTool
    from sag_api.tools.operational_catalog import OperationalCatalog
    from sag_api.tools.sandbox import SandboxOutcome

    catalog = OperationalCatalog.from_payload(
        {
            "hash": "h1",
            "tools": [
                {
                    "name": "continuum_create_task",
                    "summary": "Create task",
                    "description": "Create task",
                    "input_schema": {
                        "type": "object",
                        "properties": {"projectId": {"type": "string"}, "title": {"type": "string"}},
                        "required": ["projectId", "title"],
                    },
                    "read_only": False,
                    "destructive": False,
                    "write_policy": "safe_write",
                    "required_scope": "READ_WRITE",
                    "output_hint": "{id, key, title}",
                }
            ],
        }
    )
    ipc = AsyncMock()
    ipc.preflight_writes.return_value = {
        "ok": True,
        "preflight_ok": True,
        "items": [{"name": "continuum_create_task", "ok": True, "preview": {"tool": "continuum_create_task"}}],
    }
    ipc.create_proposal.return_value = {
        "ok": True,
        "proposal_id": "prop-draft-1",
        "expires_at": (datetime.now(UTC) + timedelta(minutes=10)).isoformat(),
    }

    class _FakeSandbox:
        async def run(self, _code: str, *, host_functions: dict[str, Any], **_kw: Any) -> SandboxOutcome:
            out = await host_functions["call_tool"](
                "continuum_create_task",
                {"projectId": VALID_PROJECT_ID, "title": "Sửa lỗi viên bay"},
            )
            return SandboxOutcome(status="ok", output=out, stdout="", elapsed_ms=1.2)

    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=_FakeSandbox())  # type: ignore[arg-type]
    ctx = ToolContext(
        engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
        run_capability="rcap_voice_1",
        user_query="tạo task sửa lỗi viên bay",
        operational_project_id=VALID_PROJECT_ID,
        channel_profile="meeting_voice",
    )
    res = await tool.invoke({"code": "await call_tool(...)"}, ctx)
    parsed = json.loads(res.content)
    assert parsed["write_resolution"]["mode"] == "awaiting_user_confirmation"
    assert ctx.pending_proposal is not None
    assert ctx.pending_proposal["writes"][0]["args"]["title"] == "Sửa lỗi viên bay"
    ipc.commit_proposal.assert_not_called()

    # Now confirm with inline UI patched_writes fixing ASR typo "viên bay" -> "VNPAY"!
    ipc.commit_proposal.return_value = {
        "ok": True,
        "proposal_id": "prop-draft-1",
        "already_committed": False,
        "results": [{"name": "continuum_create_task", "ok": True, "data": {"id": "t9", "key": "BE-118", "title": "Sửa lỗi VNPAY"}}],
    }
    patched = [{"name": "continuum_create_task", "args": {"projectId": VALID_PROJECT_ID, "title": "Sửa lỗi VNPAY", "priority": "HIGH"}}]
    decision = await resolve_pending_proposal_turn(
        user_query="xác nhận",
        pending={**ctx.pending_proposal, "patched_writes": patched},
        cap="rcap_voice_1",
        ipc_client=ipc,
    )
    assert decision.action == "committed"
    ipc.commit_proposal.assert_awaited_once_with(
        cap="rcap_voice_1",
        proposal_id="prop-draft-1",
        depth=0,
        writes_override=patched,
    )


@pytest.mark.asyncio
async def test_meeting_javis_private_profile_prior_turns_roster_and_fast_operational_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify meeting_private_text, ephemeral prior_turns working memory, roster, and fast Vi/En operational routing."""
    monkeypatch.setattr(settings, "bff_service_token", VALID_SERVICE_TOKEN)
    fake_llm = SimpleNamespace(configured=True)
    fake_agent = SimpleNamespace(id="agent-default", name="Continuum", persona={}, is_default=True)
    monkeypatch.setattr(svc, "get_default_agent", AsyncMock(return_value=fake_agent))

    captured_plans: list[Any] = []

    async def _fake_generate_stream(
        _session_factory: Any, **kwargs: Any
    ) -> AsyncIterator[agent_service.AgentStreamEvent]:
        captured_plans.append(kwargs["plan"])
        yield agent_service.AgentStreamEvent(
            type=EventType.RUN_COMPLETED.value,
            data={
                "version": 1,
                "type": EventType.RUN_COMPLETED.value,
                "run_id": "run-priv-1",
                "sequence": 1,
                "timestamp": datetime.now(UTC).isoformat(),
                "turn": 1,
                "payload": {
                    "output": "Đã chuẩn bị bản nháp task mới [R1].",
                    "citations": [],
                    "steps": [],
                    "answer_status": "answered",
                },
            },
        )

    monkeypatch.setattr(agent_service, "generate_stream", _fake_generate_stream)

    app = create_app()
    app.dependency_overrides[get_llm] = lambda: fake_llm
    app.dependency_overrides[get_session] = lambda: AsyncMock()
    app.dependency_overrides[get_engine_manager] = lambda: SimpleNamespace()
    app.dependency_overrides[get_tool_registry] = lambda: SimpleNamespace()
    app.dependency_overrides[get_agent_runtime] = lambda: SimpleNamespace()

    payload = {
        "query": "Tạo giúp tôi một task mới với tiêu đề 'E2E Live Test' mức độ ưu tiên HIGH trong dự án này",
        "speaker_name": "Development Project Leader",
        "scope": "PRIVATE",
        "channel_profile": "meeting_private_text",
        "meeting_title": "Họp Sprint Kỳ 8",
        "participants": ["Development Project Leader", "Trần Minh"],
        "prior_turns": [
            {
                "scope": "ROOM",
                "speaker_name": "Development Project Leader",
                "query": "Dự án có mấy task?",
                "answer": "Dự án hiện có 2 task [R1].",
                "ts_ms": 1733200001000,
            }
        ],
        "rolling_context": [
            {
                "speaker_id": SPEAKER_B_ID,
                "speaker_name": "Trần Minh",
                "ts_ms": 1733200002000,
                "text": "Nhớ tạo thêm task kiểm thử E2E nhé.",
            }
        ],
    }

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(ENDPOINT, headers=_headers(user_id=SPEAKER_A_ID), json=payload)
        assert resp.status_code == 200

        # English summary of tasks also fast-routes into operational application scope
        resp_en = await client.post(
            ENDPOINT,
            headers=_headers(user_id=SPEAKER_A_ID),
            json={
                "query": "Show a summary of all tasks in this project",
                "scope": "ROOM",
                "channel_profile": "meeting_voice",
            },
        )
        assert resp_en.status_code == 200

    assert len(captured_plans) == 2
    priv_plan = captured_plans[0]
    assert priv_plan.channel_profile == "meeting_private_text"
    assert priv_plan.meeting_title == "Họp Sprint Kỳ 8"
    assert priv_plan.meeting_participants == ["Development Project Leader", "Trần Minh"]
    assert priv_plan.route_decision is not None
    assert priv_plan.route_decision["question_scope"] == "project"
    assert priv_plan.route_decision["coarse_intent"] == "KNOWLEDGE"
    assert priv_plan.route_decision["memory_scope"] == "hybrid_both"
    assert priv_plan.route_decision["reason_codes"] == ["MEETING_FAST_HYBRID"]
    # Ephemeral prior turn is present in message history so follow-up pronouns work
    joined_msgs = json.dumps(priv_plan.messages, ensure_ascii=False)
    assert "Dự án hiện có 2 task [R1]." in joined_msgs

    en_plan = captured_plans[1]
    assert en_plan.route_decision is not None
    assert en_plan.route_decision["question_scope"] == "project"
    assert en_plan.route_decision["memory_scope"] == "project_documents"
    assert en_plan.route_decision["reason_codes"] == ["MEETING_FAST_HYBRID"]

    # Colloquial STT-misheard Vietnamese query ("việc nào đang chế" for "trễ") enters unified hybrid workspace plane
    # so both execute_code and search_context remain available without brittle keyword regex blindfolding!
    from sag_api.api.v1.meeting_javis import _fast_meeting_route_decision

    stt_route = _fast_meeting_route_decision(
        "Javis ơi, hiện tại trong dự án có việc nào đang chế hay không?",
        has_session_context=False,
    )
    assert stt_route["question_scope"] == "project"
    assert stt_route["coarse_intent"] == "KNOWLEDGE"
    assert stt_route["memory_scope"] == "project_documents"
    assert stt_route["reason_codes"] == ["MEETING_FAST_HYBRID"]

    # Open-ended & analytical questions enter unified project hybrid plane (`project` + `hybrid_both`) without regex gating
    for analytical_q in (
        "dự án hiện tại đang làm gì?",
        "phân tích rủi ro lớn nhất và điểm nghẽn của nhóm hiện nay",
    ):
        r_ana = _fast_meeting_route_decision(analytical_q, has_session_context=True)
        assert r_ana["question_scope"] == "project"
        assert r_ana["memory_scope"] == "hybrid_both"
        assert r_ana["retrieval_mode_hint"] == "auto"
        assert r_ana["reason_codes"] == ["MEETING_FAST_HYBRID"]

    # Explicit document/runbook question without operational cues keeps hybrid doc search open
    r_doc = _fast_meeting_route_decision("Xem tài liệu runbook KMS nói gì?", has_session_context=False)
    assert r_doc["reason_codes"] == ["MEETING_FAST_HYBRID"]
    assert "Chế độ Đồng nghiệp Giọng nói" in agent_service.build_meeting_voice_scene_note(
        "Javis ơi, hiện tại trong dự án có việc nào đang chế hay không?"
    )
    fallback_msg = agent_service._meeting_or_default_no_answer_text(
        query="hiện tại có việc nào đang chế không?",
        channel_profile="meeting_voice",
    )
    assert "Cơ sở tri thức hiện có" not in fallback_msg
    assert "Mình chưa tìm thấy" in fallback_msg


@pytest.mark.asyncio
async def test_hybrid_tools_do_not_force_search_context_and_private_channel_stages_drafts() -> None:
    """Ensure hybrid mode lets LLM pick execute_code or search_context, and meeting_private_text stages drafts."""
    from sag_api.tools.base import ToolContext
    from sag_api.tools.codemode import ExecuteCodeTool
    from sag_api.tools.operational_catalog import OperationalCatalog
    from sag_api.tools.sandbox import SandboxOutcome

    t_search = SimpleNamespace(
        spec=SimpleNamespace(name="search_context", capabilities=frozenset({"research"}))
    )
    t_exec = SimpleNamespace(
        spec=SimpleNamespace(name="execute_code", capabilities=frozenset({"research"}))
    )
    choice = await agent_service._initial_tool_choice(
        "Show all tasks and architecture docs",
        (t_search, t_exec),
        knowledge_only=True,
        scoped=False,
        route_decision={"coarse_intent": "KNOWLEDGE", "question_scope": "project", "confidence": 0.9},
        session_grounded=False,
        has_prior_turns=False,
        public_scope=False,
        require_project_grounding=True,
        llm_client=None,
    )
    assert choice == "required"

    # When BOTH planes are mounted (`search_context` + `execute_code`), `initial_tool_choice` is `"required"`
    # even for `question_scope == "application"` so the Cognitive Loop chooses freely across both planes;
    # when ONLY `execute_code` is mounted (no project docs), it pins `execute_code`.
    op_choice_both = await agent_service._initial_tool_choice(
        "Cho tôi xem tổng quan các công việc trong dự án này",
        (t_search, t_exec),
        knowledge_only=True,
        scoped=False,
        route_decision={"coarse_intent": "KNOWLEDGE", "question_scope": "application", "confidence": 0.94},
        session_grounded=False,
        has_prior_turns=False,
        public_scope=False,
        require_project_grounding=True,
        llm_client=None,
    )
    assert op_choice_both == "required"

    op_choice_only_exec = await agent_service._initial_tool_choice(
        "Cho tôi xem tổng quan các công việc trong dự án này",
        (t_exec,),
        knowledge_only=True,
        scoped=False,
        route_decision={"coarse_intent": "KNOWLEDGE", "question_scope": "application", "confidence": 0.94},
        session_grounded=False,
        has_prior_turns=False,
        public_scope=False,
        require_project_grounding=False,
        llm_client=None,
    )
    assert op_choice_only_exec == {"type": "function", "function": {"name": "execute_code"}}

    catalog = OperationalCatalog.from_payload(
        {
            "hash": "h2",
            "tools": [
                {
                    "name": "continuum_create_task",
                    "summary": "Create task",
                    "description": "Create task",
                    "input_schema": {
                        "type": "object",
                        "properties": {"projectId": {"type": "string"}, "title": {"type": "string"}},
                        "required": ["projectId", "title"],
                    },
                    "read_only": False,
                    "destructive": False,
                    "write_policy": "safe_write",
                    "required_scope": "READ_WRITE",
                    "output_hint": "{id, key, title}",
                }
            ],
        }
    )
    ipc = AsyncMock()
    ipc.preflight_writes.return_value = {
        "ok": True,
        "preflight_ok": True,
        "items": [{"name": "continuum_create_task", "ok": True}],
    }
    ipc.create_proposal.return_value = {
        "ok": True,
        "proposal_id": "prop-priv-draft-1",
        "expires_at": (datetime.now(UTC) + timedelta(minutes=10)).isoformat(),
    }
    ipc.commit_proposal.return_value = {
        "ok": True,
        "proposal_id": "prop-priv-draft-1",
        "results": [{"ok": True, "data": {"id": "t-priv-1", "title": "Private Draft Task"}}],
    }

    class _FakeSandbox:
        async def run(self, _code: str, *, host_functions: dict[str, Any], **_kw: Any) -> SandboxOutcome:
            out = await host_functions["call_tool"](
                "continuum_create_task",
                {"projectId": VALID_PROJECT_ID, "title": "Private Draft Task"},
            )
            return SandboxOutcome(status="ok", output=out, stdout="", elapsed_ms=1.0)

    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=_FakeSandbox())  # type: ignore[arg-type]
    # Typed meeting_private_text is NOT restricted by live-audio ASR staging overrides (V1-MISS-10)
    ctx_priv = ToolContext(
        engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
        run_capability="rcap_priv_1",
        user_query="Create task Private Draft Task",
        operational_project_id=VALID_PROJECT_ID,
        channel_profile="meeting_private_text",
    )
    res_priv = await tool.invoke({"code": "await call_tool(...)"}, ctx_priv)
    parsed_priv = json.loads(res_priv.content)
    assert parsed_priv["write_resolution"]["mode"] == "auto_committed"
    ipc.commit_proposal.assert_awaited_once()

    # Live-audio meeting_voice STILL stages drafts awaiting confirmation (ASR safety preserved)
    ipc.commit_proposal.reset_mock()
    ctx_voice = ToolContext(
        engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
        run_capability="rcap_voice_1",
        user_query="Create task Private Draft Task",
        operational_project_id=VALID_PROJECT_ID,
        channel_profile="meeting_voice",
    )
    res_voice = await tool.invoke({"code": "await call_tool(...)"}, ctx_voice)
    parsed_voice = json.loads(res_voice.content)
    assert parsed_voice["write_resolution"]["mode"] == "awaiting_user_confirmation"
    ipc.commit_proposal.assert_not_called()


