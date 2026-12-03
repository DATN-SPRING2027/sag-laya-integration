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

