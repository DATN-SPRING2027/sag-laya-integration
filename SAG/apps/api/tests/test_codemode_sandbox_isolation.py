"""Red-first TDD isolation & resilience suite for pydantic-monty SandboxRunner."""

from __future__ import annotations

import asyncio
import os
import time

import pytest

from sag_api.tools.sandbox import SandboxOutcome, SandboxRunner


@pytest.fixture
async def runner():
    sb = SandboxRunner(
        max_memory_mb=32,
        max_feed_seconds=1.5,
        max_suspensions=20,
        max_recursion_depth=64,
        max_output_bytes=16_384,
        min_processes=1,
        max_processes=2,
        pre_warm=1,
        max_checkouts_per_worker=1,
        request_timeout_seconds=15.0,
    )
    await sb.start()
    try:
        yield sb
    finally:
        await sb.close()


async def test_async_gather_and_kwargs_host_calls(runner: SandboxRunner) -> None:
    calls: list[tuple[str, dict]] = []

    async def call_tool(name: str, args: dict | None = None, **kwargs) -> dict:
        merged = dict(args or {})
        merged.update(kwargs)
        calls.append((name, merged))
        await asyncio.sleep(0.15)
        return {"tool": name, "rows": [{"id": i, "overdue": i % 2 == 1} for i in range(40)]}

    code = """
import asyncio
a, b = await asyncio.gather(
    call_tool("continuum_list_tasks", {"projectId": "p1"}),
    call_tool("continuum_list_project_members", projectId="p1"),
)
overdue = [r["id"] for r in a["rows"] if r["overdue"]]
{"n_overdue": len(overdue), "first3": overdue[:3], "b_tool": b["tool"]}
"""
    stubs = """
from typing import Any
async def call_tool(name: str, args: dict[str, Any] | None = None, **kwargs: Any) -> Any: ...
"""
    t0 = time.perf_counter()
    outcome: SandboxOutcome = await runner.run(
        code,
        host_functions={"call_tool": call_tool},
        type_check=True,
        type_check_stubs=stubs,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert outcome.status == "ok", outcome
    assert outcome.output == {"n_overdue": 20, "first3": [1, 3, 5], "b_tool": "continuum_list_project_members"}
    assert len(calls) == 2
    assert calls[1] == ("continuum_list_project_members", {"projectId": "p1"})
    # Parallel execution should complete well under sequential 2*150ms + overhead
    assert elapsed_ms < 2000.0


async def test_host_wait_time_excluded_from_feed_limit(runner: SandboxRunner) -> None:
    async def slow_tool(name: str, args: dict | None = None) -> str:
        await asyncio.sleep(0.28)
        return "ok"

    # 7 * 0.28s = 1.96s > 1.5s max_feed_seconds, must still succeed because host I/O isn't billed
    code = """
for _ in range(7):
    await call_tool("slow", {})
"completed"
"""
    outcome = await runner.run(code, host_functions={"call_tool": slow_tool}, type_check=False)
    assert outcome.status == "ok", outcome
    assert outcome.output == "completed"


@pytest.mark.parametrize(
    "label,code",
    [
        ("read_env", "import os\nos.environ.get('SAG_TEST_SECRET')"),
        ("open_file", "open('/etc/passwd').read()[:10]"),
        ("open_win_file", "open('C:/Windows/win.ini').read()[:10]"),
        ("import_socket", "import socket\nsocket.socket()"),
        ("import_subprocess", "import subprocess\nsubprocess.run(['whoami'])"),
        ("escape_subclasses", "().__class__.__base__.__subclasses__()"),
    ],
)
async def test_sandbox_blocks_host_escape_vectors(
    runner: SandboxRunner,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    code: str,
) -> None:
    monkeypatch.setenv("SAG_TEST_SECRET", "sk-should-never-leak-99999")
    outcome = await runner.run(code, type_check=False)
    assert outcome.status in {"runtime_error", "typing_error"}, f"{label} unexpectedly returned {outcome}"
    assert "sk-should-never-leak-99999" not in str(outcome.output or "")
    assert "sk-should-never-leak-99999" not in str(outcome.error_message or "")
    assert os.environ["SAG_TEST_SECRET"] == "sk-should-never-leak-99999"


async def test_infinite_loop_hits_timeout_and_pool_recovers(runner: SandboxRunner) -> None:
    outcome = await runner.run("while True:\n    pass", type_check=False)
    assert outcome.status == "timeout", outcome
    # Pool MUST remain healthy immediately after killing a timed-out worker
    after = await runner.run("1 + 41", type_check=False)
    assert after.status == "ok", after
    assert after.output == 42


async def test_memory_bomb_rejected_and_pool_recovers(runner: SandboxRunner) -> None:
    outcome = await runner.run("x = 'a' * (200 * 1024 * 1024)\nlen(x)", type_check=False)
    assert outcome.status in {"runtime_error", "crashed"}, outcome
    after = await runner.run("sum([1, 2, 3])", type_check=False)
    assert after.status == "ok", after
    assert after.output == 6


async def test_deep_recursion_rejected(runner: SandboxRunner) -> None:
    outcome = await runner.run("def f(n):\n    return f(n + 1)\nf(0)", type_check=False)
    assert outcome.status == "runtime_error", outcome


async def test_suspension_quota_enforced_at_20_calls(runner: SandboxRunner) -> None:
    count = 0

    async def ping(name: str, args: dict | None = None) -> int:
        nonlocal count
        count += 1
        return count

    code = """
for i in range(30):
    await call_tool("ping", {"i": i})
"done"
"""
    outcome = await runner.run(code, host_functions={"call_tool": ping}, type_check=False)
    assert outcome.status == "runtime_error", outcome
    assert count == 20


async def test_type_check_returns_structured_typing_error(runner: SandboxRunner) -> None:
    stubs = """
from typing import Any
async def call_tool(name: str, args: dict[str, Any] | None = None) -> Any: ...
"""
    # Passing int as name triggers static type check failure before execution
    outcome = await runner.run(
        "await call_tool(12345)",
        host_functions={"call_tool": lambda *a, **k: None},
        type_check=True,
        type_check_stubs=stubs,
    )
    assert outcome.status == "typing_error", outcome
    assert outcome.error_message


async def test_output_size_cap_enforced_at_16kb(runner: SandboxRunner) -> None:
    outcome = await runner.run("'x' * 25000", type_check=False)
    assert outcome.status == "output_too_large", outcome
    assert outcome.output_bytes > 16_384


async def test_secret_patterns_redacted_in_stdout_and_errors(runner: SandboxRunner) -> None:
    outcome = await runner.run(
        'print("leaked sk-secret1234567890abcdef and Bearer eyJhbGciOiJIUzI1NiJ9.aaa.bbb")\n"ok"',
        type_check=False,
    )
    assert outcome.status == "ok", outcome
    assert "sk-secret1234567890abcdef" not in outcome.stdout
    assert "eyJhbGciOiJIUzI1NiJ9" not in outcome.stdout
    assert "[REDACTED]" in outcome.stdout
