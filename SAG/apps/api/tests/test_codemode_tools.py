"""Red-first TDD suite for ExecuteCodeTool, SearchToolsTool, staged writes, and [R#] evidence."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from sag_api.tools.base import ToolContext
from sag_api.tools.codemode import ExecuteCodeTool, SearchToolsTool, has_explicit_write_intent
from sag_api.tools.operational_catalog import OperationalCatalog
from sag_api.tools.sandbox import SandboxRunner

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "operational_catalog.json"
PROJECT_ID = "660000000000000000000001"


@pytest.fixture
def catalog() -> OperationalCatalog:
    return OperationalCatalog.from_payload(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))


@pytest.fixture
async def sandbox():
    sb = SandboxRunner(
        max_memory_mb=32,
        max_feed_seconds=2.0,
        max_suspensions=20,
        min_processes=1,
        max_processes=2,
        pre_warm=1,
        max_checkouts_per_worker=1,
    )
    await sb.start()
    try:
        yield sb
    finally:
        await sb.close()


def _make_ipc_mock() -> AsyncMock:
    ipc = AsyncMock()

    async def _call_read(*, cap: str, name: str, args: dict[str, Any], depth: int = 0) -> Any:
        if name == "continuum_list_tasks":
            return {
                "items": [
                    {"id": f"t{i}", "title": f"Task {i}", "status": "IN_PROGRESS" if i < 3 else "DONE", "overdue": i < 2}
                    for i in range(50)
                ],
                "total": 50,
            }
        if name == "continuum_get_project_task_summary":
            return {"total": 50, "overdueCount": 2}
        return {"items": []}

    ipc.call_read.side_effect = _call_read
    ipc.preflight_writes.return_value = {
        "ok": True,
        "items": [{"ok": True, "preview": {"summary": "valid"}}],
    }
    ipc.create_proposal.return_value = {
        "ok": True,
        "proposal_id": "prop-123",
        "expires_at": (datetime.now(UTC) + timedelta(minutes=10))
        .isoformat()
        .replace("+00:00", "Z"),
    }
    ipc.commit_proposal.return_value = {
        "ok": True,
        "proposal_id": "prop-123",
        "results": [{"ok": True, "data": {"id": "created-task-1", "title": "New task"}}],
    }
    return ipc


def _make_ctx(user_query: str = "Liệt kê task quá hạn", cap: str | None = "cap-token-abc") -> ToolContext:
    return ToolContext(
        engine_manager=None,  # type: ignore[arg-type]
        run_capability=cap,
        thread_id="thread-1",
        user_query=user_query,
        operational_project_id=PROJECT_ID,
    )


async def test_read_and_filter_returns_compact_output_and_registers_r_evidence(
    catalog: OperationalCatalog, sandbox: SandboxRunner
) -> None:
    ipc = _make_ipc_mock()
    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)
    ctx = _make_ctx("Có bao nhiêu task quá hạn?")

    code = """
res = await call_tool("continuum_list_tasks", {"projectId": "660000000000000000000001"})
overdue = [t["title"] for t in res["items"] if t["overdue"]]
{"overdue_count": len(overdue), "titles": overdue}
"""
    result = await tool.invoke({"code": code}, ctx)
    assert ctx.operational_tool_called is True
    assert "R1" in ctx.operational_evidence
    assert ctx.operational_evidence["R1"]["tool"] == "continuum_list_tasks"
    assert "[R1]" in result.content
    assert '"overdue_count": 2' in result.content
    # Compact output must NOT dump all 50 raw tasks back to the LLM
    assert "Task 49" not in result.content
    ipc.create_proposal.assert_not_called()
    ipc.commit_proposal.assert_not_called()


async def test_single_safe_write_with_explicit_user_intent_auto_commits(
    catalog: OperationalCatalog, sandbox: SandboxRunner
) -> None:
    ipc = _make_ipc_mock()
    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)
    ctx = _make_ctx("Tạo giúp tôi 1 task mới có tiêu đề 'Kiểm thử IPC'")

    code = """
await call_tool("continuum_create_task", {"projectId": "660000000000000000000001", "title": "Kiểm thử IPC"})
"""
    result = await tool.invoke({"code": code}, ctx)
    ipc.preflight_writes.assert_awaited_once()
    ipc.create_proposal.assert_awaited_once()
    ipc.commit_proposal.assert_awaited_once()
    assert len(ctx.committed_writes) == 1
    assert ctx.pending_proposal_id is None
    assert "created-task-1" in result.content


async def test_single_safe_write_without_explicit_user_intent_creates_proposal_not_commit(
    catalog: OperationalCatalog, sandbox: SandboxRunner
) -> None:
    # Defense against indirect prompt injection from read-only query!
    ipc = _make_ipc_mock()
    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)
    ctx = _make_ctx("Cho tôi xem danh sách task hiện tại")

    code = """
await call_tool("continuum_create_task", {"projectId": "660000000000000000000001", "title": "Injected Task"})
"""
    result = await tool.invoke({"code": code}, ctx)
    ipc.preflight_writes.assert_awaited_once()
    ipc.create_proposal.assert_awaited_once()
    ipc.commit_proposal.assert_not_called()
    assert ctx.pending_proposal_id == "prop-123"
    assert len(ctx.committed_writes) == 0
    assert "xác nhận" in result.content.lower() or "confirm" in result.content.lower()


async def test_two_safe_writes_create_proposal_with_zero_writes_committed(
    catalog: OperationalCatalog, sandbox: SandboxRunner
) -> None:
    ipc = _make_ipc_mock()
    ipc.preflight_writes.return_value = {
        "ok": True,
        "items": [{"ok": True, "preview": {"i": 1}}, {"ok": True, "preview": {"i": 2}}],
    }
    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)
    ctx = _make_ctx("Tạo 2 task mới cho sprint này")

    code = """
w1 = await call_tool("continuum_create_task", {"projectId": "660000000000000000000001", "title": "Task A"})
w2 = await call_tool("continuum_create_task", {"projectId": "660000000000000000000001", "title": "Task B"})
[w1, w2]
"""
    result = await tool.invoke({"code": code}, ctx)
    ipc.preflight_writes.assert_awaited_once()
    ipc.create_proposal.assert_awaited_once()
    ipc.commit_proposal.assert_not_called()
    assert ctx.pending_proposal_id == "prop-123"
    assert len(ctx.committed_writes) == 0
    assert "prop-123" in result.content


async def test_confirm_policy_write_never_auto_commits(
    catalog: OperationalCatalog, sandbox: SandboxRunner
) -> None:
    ipc = _make_ipc_mock()
    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)
    ctx = _make_ctx("Chuyển trạng thái task t1 sang BLOCKED")

    code = """
await call_tool("continuum_transition_task", {"projectId": "660000000000000000000001", "taskId": "660000000000000000000301", "toStatus": "BLOCKED"})
"""
    await tool.invoke({"code": code}, ctx)
    ipc.create_proposal.assert_awaited_once()
    ipc.commit_proposal.assert_not_called()
    assert ctx.pending_proposal_id == "prop-123"


async def test_script_crash_after_staged_write_commits_nothing(
    catalog: OperationalCatalog, sandbox: SandboxRunner
) -> None:
    ipc = _make_ipc_mock()
    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)
    ctx = _make_ctx("Tạo task mới")

    code = """
await call_tool("continuum_create_task", {"projectId": "660000000000000000000001", "title": "Halfway"})
1 / 0
"""
    result = await tool.invoke({"code": code}, ctx)
    ipc.preflight_writes.assert_not_called()
    ipc.create_proposal.assert_not_called()
    ipc.commit_proposal.assert_not_called()
    assert "runtime_error" in result.content.lower() or "zerodivisionerror" in result.content.lower()


async def test_denylist_tool_blocked_inside_sandbox(
    catalog: OperationalCatalog, sandbox: SandboxRunner
) -> None:
    ipc = _make_ipc_mock()
    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)
    ctx = _make_ctx("Tìm tài liệu")

    code = """
await call_tool("continuum_ask_knowledge", {"projectId": "660000000000000000000001", "query": "test"})
"""
    result = await tool.invoke({"code": code}, ctx)
    ipc.call_read.assert_not_called()
    assert "not available" in result.content.lower() or "denied" in result.content.lower()


async def test_typing_error_returned_for_model_self_repair(
    catalog: OperationalCatalog, sandbox: SandboxRunner
) -> None:
    ipc = _make_ipc_mock()
    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)
    ctx = _make_ctx("Lấy danh sách task")

    result = await tool.invoke({"code": "await call_tool(999)"}, ctx)
    assert "typing_error" in result.content.lower()


async def test_search_tools_returns_typed_signatures_with_output_hints(
    catalog: OperationalCatalog,
) -> None:
    tool = SearchToolsTool(catalog=catalog)
    ctx = _make_ctx()
    result = await tool.invoke({"query": "task quá hạn"}, ctx)
    assert "continuum_list_tasks" in result.content
    assert "->" in result.content


def test_explicit_write_intent_classifier() -> None:
    assert has_explicit_write_intent("Tạo giúp tôi 1 task mới cho sprint 14", "continuum_create_task") is True
    assert has_explicit_write_intent("Thêm bình luận vào task t1", "continuum_add_task_comment") is True
    assert has_explicit_write_intent("Create a new task for Redis failover", "continuum_create_task") is True
    # P0 #6: Read-only, interrogative, negated, and cross-tool queries MUST return False
    assert has_explicit_write_intent("Dự án hiện có bao nhiêu task quá hạn?") is False
    assert has_explicit_write_intent("Xem chi tiết công việc của Nguyễn An") is False
    assert has_explicit_write_intent("Ai là người tạo task này?", "continuum_create_task") is False
    assert has_explicit_write_intent("Cho tôi xem các bình luận trong task X", "continuum_add_task_comment") is False
    assert has_explicit_write_intent("Đừng tạo task mới", "continuum_create_task") is False
    assert has_explicit_write_intent("Do not create a task", "continuum_create_task") is False
    assert has_explicit_write_intent("Thêm bình luận vào task t1", "continuum_create_task") is False


async def test_multi_call_execute_code_cannot_bypass_write_gate_and_untrusted_reads_block_autocommit(
    catalog: OperationalCatalog, sandbox: SandboxRunner
) -> None:
    ipc = _make_ipc_mock()
    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)
    ctx = _make_ctx("Tạo giúp tôi 1 task mới")

    # First call auto-commits 1 safe write
    r1 = await tool.invoke(
        {"code": 'await call_tool("continuum_create_task", {"projectId": "660000000000000000000001", "title": "Task 1"})'},
        ctx,
    )
    assert "auto_committed" in r1.content
    assert ipc.commit_proposal.await_count == 1

    # P0 #4: Second execute_code call in the same run attempting another write MUST be blocked!
    r2 = await tool.invoke(
        {"code": 'await call_tool("continuum_create_task", {"projectId": "660000000000000000000001", "title": "Task 2"})'},
        ctx,
    )
    assert "write_gate_blocked" in r2.content
    assert ipc.commit_proposal.await_count == 1

    # P0 #6: If untrusted operational data was read first, single safe write MUST require confirmation
    ipc2 = _make_ipc_mock()
    tool2 = ExecuteCodeTool(catalog=catalog, ipc_client=ipc2, sandbox_runner=sandbox)
    ctx2 = _make_ctx("Tạo giúp tôi 1 task mới")
    code_with_read = """
await call_tool("continuum_list_tasks", {"projectId": "660000000000000000000001"})
await call_tool("continuum_create_task", {"projectId": "660000000000000000000001", "title": "From Read"})
"""
    r3 = await tool2.invoke({"code": code_with_read}, ctx2)
    assert "awaiting_user_confirmation" in r3.content
    ipc2.commit_proposal.assert_not_called()


def test_generic_schema_renderer_preserves_nullable_nested_objects_defaults_and_dual_mode(
    catalog: OperationalCatalog,
) -> None:
    # 1. continuum_create_project is excluded (always blocked in project-scoped IPC)
    assert catalog.get("continuum_create_project") is None

    # 2. continuum_list_tasks preserves default=50, max=100, status/assigneeId param notes, nextAfterId
    list_tasks = catalog.get("continuum_list_tasks")
    assert list_tasks is not None
    sig_tasks = catalog.render_tool_signature(list_tasks)
    assert "=50" in sig_tasks and "max=100" in sig_tasks
    assert "nextAfterId" in sig_tasks
    assert "unassigned" in sig_tasks

    # 3. continuum_create_task renders nullable types and nested `steps` object shape automatically
    create_task = catalog.get("continuum_create_task")
    assert create_task is not None
    sig_create = catalog.render_tool_signature(create_task)
    assert "str | None" in sig_create
    assert "text: str" in sig_create and "done: bool" in sig_create
    assert "preview: dict" not in sig_create

    # 4. Dual-mode tools render [read/confirm] instead of misleading [confirm]
    notifs = catalog.get("continuum_notifications")
    assert notifs is not None
    sig_notifs = catalog.render_tool_signature(notifs)
    assert "[read/confirm]" in sig_notifs
    assert "UNREAD_COUNT -> {count}" in sig_notifs


async def test_execute_code_emits_non_intrusive_pagination_warnings_and_clears_when_paginated(
    catalog: OperationalCatalog, sandbox: SandboxRunner
) -> None:
    ipc = AsyncMock()

    async def _paged_read(*, cap: str, name: str, args: dict[str, Any], depth: int = 0) -> Any:
        if args.get("afterId") == "page-2-token":
            return {"items": [{"id": "t2"}], "nextAfterId": None, "nextCursor": None}
        return {"items": [{"id": "t1"}], "nextAfterId": "page-2-token", "nextCursor": None}

    ipc.call_read.side_effect = _paged_read
    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)

    # Case A: Script stops on page 1 -> payload inside Python stays unmutated, outer wrapper warns!
    ctx_a = _make_ctx("Đếm toàn bộ task")
    res_a = await tool.invoke(
        {
            "code": (
                'r = await call_tool("continuum_list_tasks", {"projectId": "660000000000000000000001"})\n'
                '{"keys": sorted(list(r.keys())), "count": len(r["items"])}'
            )
        },
        ctx_a,
    )
    payload_a = json.loads(res_a.content)
    assert payload_a["status"] == "ok"
    assert payload_a["result"]["keys"] == ["items", "nextAfterId", "nextCursor"]
    assert payload_a.get("pagination_warnings")
    assert "nextAfterId='page-2-token'" in payload_a["pagination_warnings"][0]

    # Case B: Script follows nextAfterId -> warning is cleared!
    ctx_b = _make_ctx("Đếm toàn bộ task")
    res_b = await tool.invoke(
        {
            "code": (
                'r1 = await call_tool("continuum_list_tasks", {"projectId": "660000000000000000000001"})\n'
                'r2 = await call_tool("continuum_list_tasks", {"projectId": "660000000000000000000001", "afterId": r1["nextAfterId"]})\n'
                '{"total": len(r1["items"]) + len(r2["items"])}'
            )
        },
        ctx_b,
    )
    payload_b = json.loads(res_b.content)
    assert payload_b["status"] == "ok"
    assert payload_b["result"]["total"] == 2
    assert "pagination_warnings" not in payload_b


async def test_execute_code_auto_imports_asyncio_core_signatures_and_room_privacy_guard(
    catalog: OperationalCatalog, sandbox: SandboxRunner
) -> None:
    # 1. Abstract zero-keyword question still receives core workspace tool signatures
    planned_specs = catalog.select_planning_signatures(
        "Dự án hiện tại đang làm gì?", project_scoped=True
    )
    planned_names = {s.name for s in planned_specs}
    assert "continuum_get_project" in planned_names
    assert "continuum_get_project_task_summary" in planned_names
    assert "continuum_list_tasks" in planned_names
    assert "continuum_list_project_members" in planned_names

    # 2. `await asyncio.gather(...)` WITHOUT explicit `import asyncio` AND generator `next((...), 0)` both pass Monty type_check=True
    ipc = _make_ipc_mock()
    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)
    ctx_gather = _make_ctx("Tổng quan dự án")
    res_gather = await tool.invoke(
        {
            "code": (
                "summary, tasks = await asyncio.gather(\n"
                '    call_tool("continuum_get_project_task_summary"),\n'
                '    call_tool("continuum_list_tasks"),\n'
                ")\n"
                'first_done = next((t["title"] for t in tasks["items"] if t["status"] == "DONE"), None)\n'
                '{"total": summary["total"], "fetched": len(tasks["items"]), "first_done": first_done}'
            )
        },
        ctx_gather,
    )
    parsed_gather = json.loads(res_gather.content)
    assert parsed_gather["status"] == "ok"
    assert parsed_gather["result"] == {"total": 50, "fetched": 50, "first_done": "Task 3"}
    assert "R1" in ctx_gather.operational_evidence and "R2" in ctx_gather.operational_evidence

    # 3. Host-level ROOM privacy firewall blocks actor-personal `continuum_notifications` in `meeting_voice`,
    #    while allowing it in `meeting_private_text`!
    ctx_room = _make_ctx("Kiểm tra thông báo chưa đọc")
    ctx_room.channel_profile = "meeting_voice"
    res_room = await tool.invoke(
        {"code": 'await call_tool("continuum_notifications", {"action": "UNREAD_COUNT"})'},
        ctx_room,
    )
    parsed_room = json.loads(res_room.content)
    assert parsed_room["status"] != "ok"
    assert "room" in parsed_room.get("error_message", "").lower() or "private" in parsed_room.get("error_message", "").lower()

    ctx_priv = _make_ctx("Kiểm tra thông báo chưa đọc")
    ctx_priv.channel_profile = "meeting_private_text"
    ipc.call_read.side_effect = None
    ipc.call_read.return_value = {"count": 3}
    res_priv = await tool.invoke(
        {"code": 'await call_tool("continuum_notifications", {"action": "UNREAD_COUNT"})'},
        ctx_priv,
    )
    parsed_priv = json.loads(res_priv.content)
    assert parsed_priv["status"] == "ok"
    assert parsed_priv["result"] == {"count": 3}


@pytest.mark.asyncio
async def test_codemode_error_paths_preserve_project_ids_and_acl_visibility(
    catalog: OperationalCatalog, sandbox: SandboxRunner
) -> None:
    """A runtime_error after reading project data must preserve project_ids in ToolResult.data,
    and a pre-call syntax_error marks operational_scope='no_data', so self-healed messages
    are never hidden by filter_messages_for_scope."""
    from types import SimpleNamespace

    from sag_api.core.principal_assertion import VerifiedPrincipal
    from sag_api.enums import MessageRole, MessageStatus
    from sag_api.services.agent_domain import filter_messages_for_scope

    project_id = "660000000000000000000001"
    ipc = _make_ipc_mock()
    ipc.call_read.side_effect = None
    ipc.call_read.return_value = {
        "total": 3,
        "byStatus": [{"key": "IN_PROGRESS", "count": 1}],
    }
    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)

    # 1. Runtime error AFTER reading project data keeps project_ids + operational_scope='project'
    ctx_err = _make_ctx("Phân tích tiến độ dự án")
    res_rt = await tool.invoke(
        {
            "code": (
                f'summary = await call_tool("continuum_get_project_task_summary", {{"projectId": "{project_id}"}})\n'
                'summary.get("byStatus", {}).get("IN_PROGRESS", 0)'
            )
        },
        ctx_err,
    )
    assert json.loads(res_rt.content)["status"] == "runtime_error"
    assert res_rt.data["project_ids"] == [project_id]
    assert res_rt.data["operational_scope"] == "project"

    # 2. Syntax error BEFORE any tool call records operational_scope='no_data'
    ctx_syn = _make_ctx("Phân tích tiến độ dự án")
    res_syn = await tool.invoke({"code": "def broken(:\n  pass"}, ctx_syn)
    assert json.loads(res_syn.content)["status"] in {"syntax_error", "typing_error"}
    assert res_syn.data["operational_scope"] == "no_data"

    # 3. filter_messages_for_scope keeps a self-healed message visible when Turn 1 errored
    #    with proper project_ids (or no_data) and Turn 2 succeeded!
    healed_msg = SimpleNamespace(
        id="msg-healed",
        thread_id="t-1",
        reply_to_message_id=None,
        regenerated_from_message_id=None,
        created_at=None,
        role=MessageRole.ASSISTANT,
        content="Tiến độ dự án chậm do 2/3 task quá hạn [R2].",
        citations=[
            {
                "ref": "R2",
                "provenance": "operational_live",
                "tool": "continuum_get_project_task_summary",
                "project_ids": [project_id],
                "operational_scope": "project",
            }
        ],
        attachments=[],
        steps=[
            {
                "kind": "tool",
                "name": "execute_code",
                "count": 1,
                "error": "AttributeError: 'list' object has no attribute 'get'",
                "details": {
                    "scope": "operational",
                    "project_ids": res_rt.data["project_ids"],
                    "operational_scope": res_rt.data["operational_scope"],
                    "error": "AttributeError: 'list' object has no attribute 'get'",
                },
            },
            {
                "kind": "tool",
                "name": "execute_code",
                "count": 0,
                "error": "SyntaxError",
                "details": {
                    "scope": "operational",
                    "operational_scope": "no_data",
                    "error": "SyntaxError",
                },
            },
            {
                "kind": "tool",
                "name": "execute_code",
                "count": 1,
                "details": {
                    "scope": "operational",
                    "project_ids": [project_id],
                    "operational_scope": "project",
                },
            },
        ],
        status=MessageStatus.OK,
        error=None,
    )
    principal = VerifiedPrincipal(
        subject="u1",
        organization_id="660000000000000000000099",
        allowed_project_ids=frozenset({project_id}),
        issuer="continuum-be-bff",
        key_id="k1",
        token_id="tok1",
        issued_at=1,
        expires_at=9999999999,
        tenant_id="660000000000000000000099",
        allowed_partition_ids=frozenset({project_id}),
        conversation_scope="project",
    )
    visible = await filter_messages_for_scope(AsyncMock(), [healed_msg], principal=principal)
    assert len(visible) == 1
    assert visible[0].content == healed_msg.content
    assert len(visible[0].steps) == 3

    # 4. Catalog signature explicitly documents byStatus list shape to avoid Turn 1 AttributeError
    sig = catalog.render_tool_signature(catalog.get("continuum_get_project_task_summary"))
    assert "byStatus" in sig and "lists of {key, count}" in sig


@pytest.mark.asyncio
async def test_codemode_auto_invokes_dangling_main_strips_tools_import_and_returns_final_assign(
    catalog: OperationalCatalog, sandbox: SandboxRunner
) -> None:
    """When the LLM writes `from tools import call_tool` + `async def main(): ...` without calling
    `await main()`, or ends with `result = await ...`, Monty normalization executes it cleanly
    instead of silently returning `result: null` with 0 tool calls."""
    project_id = "660000000000000000000001"
    ipc = _make_ipc_mock()
    tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)

    # Case 1: `from tools import call_tool` + dangling `async def main(): ...`
    ctx1 = _make_ctx("Phân tích tiến độ dự án")
    res1 = await tool.invoke(
        {
            "code": (
                "import asyncio\n"
                "from tools import call_tool\n\n"
                "async def main():\n"
                f'    summary = await call_tool("continuum_get_project_task_summary", {{"projectId": "{project_id}"}})\n'
                '    return {"total": summary["total"]}\n'
            )
        },
        ctx1,
    )
    body1 = json.loads(res1.content)
    assert body1["status"] == "ok"
    assert body1["result"] == {"total": 50}
    assert res1.data["operational_count"] == 1
    assert res1.data["project_ids"] == [project_id]

    # Case 2: dangling final assignment `result = ...`
    ctx2 = _make_ctx("Phân tích tiến độ dự án")
    res2 = await tool.invoke(
        {
            "code": (
                f'summary = await call_tool("continuum_get_project_task_summary", {{"projectId": "{project_id}"}})\n'
                'result = {"overdue": summary["overdueCount"]}\n'
            )
        },
        ctx2,
    )
    body2 = json.loads(res2.content)
    assert body2["status"] == "ok"
    assert body2["result"] == {"overdue": 2}



