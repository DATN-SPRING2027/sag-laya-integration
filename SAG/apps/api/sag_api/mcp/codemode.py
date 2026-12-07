"""Sandboxed Python CodeMode runtime (`pydantic-monty`) for SAG Knowledge MCP."""

from __future__ import annotations

import asyncio
import json
import threading
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from sag_api.core.config import settings
from sag_api.core.logging import get_logger
from sag_api.mcp.catalog import (
    KNOWLEDGE_TOOL_SPECS_BY_NAME,
    MCP_META_TOOL_NAMES,
    MCP_TOOL_NAMES,
    MCPScope,
    format_knowledge_tool_docs,
    render_mcp_type_check_stubs,
    require_scope,
    search_knowledge_tools,
)
from sag_api.tools.monty_normalize import normalize_monty_code
from sag_api.tools.sandbox import SandboxRunner, redact_secrets

log = get_logger("mcp.codemode")

_MCP_INJECTED_NAMES = frozenset(MCP_TOOL_NAMES) | {"call_tool"}

_RUNNER_LOCK = threading.Lock()
_MCP_SANDBOX_RUNNER: SandboxRunner | None = None
_MCP_RUNNER_LOOP: asyncio.AbstractEventLoop | None = None


def get_mcp_sandbox_runner() -> SandboxRunner | None:
    """Return the active dedicated SandboxRunner for Knowledge MCP (if started)."""
    with _RUNNER_LOCK:
        return _MCP_SANDBOX_RUNNER


def set_mcp_sandbox_runner(
    runner: SandboxRunner | None,
    *,
    loop: asyncio.AbstractEventLoop | None = None,
) -> None:
    """Register or clear the dedicated SandboxRunner and its owning event loop."""
    global _MCP_SANDBOX_RUNNER, _MCP_RUNNER_LOOP
    with _RUNNER_LOCK:
        _MCP_SANDBOX_RUNNER = runner
        if runner is None:
            _MCP_RUNNER_LOOP = None
        else:
            if loop is None:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None
            _MCP_RUNNER_LOOP = loop


@asynccontextmanager
async def _checkout_mcp_runner() -> AsyncIterator[SandboxRunner]:
    """Use the warm dedicated MCP runner if on the same loop, otherwise run an ephemeral one."""
    current_loop = asyncio.get_running_loop()
    with _RUNNER_LOCK:
        shared = _MCP_SANDBOX_RUNNER
        shared_loop = _MCP_RUNNER_LOOP

    if shared is not None and shared_loop is current_loop:
        yield shared
        return

    ephemeral = SandboxRunner(
        max_memory_mb=settings.mcp_codemode_max_memory_mb,
        max_output_bytes=settings.mcp_codemode_max_output_bytes,
        max_feed_seconds=min(float(settings.mcp_codemode_timeout_seconds), 5.0),
        request_timeout_seconds=settings.mcp_codemode_timeout_seconds,
        min_processes=1,
        max_processes=1,
        pre_warm=0,
        max_checkouts_per_worker=1,
    )
    async with ephemeral:
        yield ephemeral


@dataclass
class _LoopConcurrencyState:
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)
    global_active: int = 0
    principal_active: dict[str, int] = field(default_factory=dict)


_LOOP_STATES_LOCK = threading.Lock()
_LOOP_CONCURRENCY: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopConcurrencyState] = (
    weakref.WeakKeyDictionary()
)


def _get_loop_concurrency_state() -> _LoopConcurrencyState:
    loop = asyncio.get_running_loop()
    with _LOOP_STATES_LOCK:
        state = _LOOP_CONCURRENCY.get(loop)
        if state is None:
            state = _LoopConcurrencyState()
            _LOOP_CONCURRENCY[loop] = state
        return state


@asynccontextmanager
async def _acquire_concurrency_slot(
    principal_key: str,
    *,
    timeout_seconds: float,
) -> AsyncIterator[None]:
    """Enforce bounded global and per-principal concurrency cleanly per event loop."""
    state = _get_loop_concurrency_state()
    max_global = int(settings.mcp_codemode_max_concurrent_global)
    max_principal = int(settings.mcp_codemode_max_concurrent_per_principal)

    async def _wait_for_slot() -> None:
        async with state.cond:
            await state.cond.wait_for(
                lambda: (
                    state.global_active < max_global
                    and state.principal_active.get(principal_key, 0) < max_principal
                )
            )
            state.global_active += 1
            state.principal_active[principal_key] = state.principal_active.get(principal_key, 0) + 1

    await asyncio.wait_for(_wait_for_slot(), timeout=timeout_seconds)
    try:
        yield
    finally:
        async with state.cond:
            state.global_active = max(0, state.global_active - 1)
            next_count = state.principal_active.get(principal_key, 1) - 1
            if next_count <= 0:
                state.principal_active.pop(principal_key, None)
            else:
                state.principal_active[principal_key] = next_count
            state.cond.notify_all()


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _redact_value(v) for k, v in value.items()}
    return value


def run_search_tools(query: str = "") -> str:
    """Return full typed signatures and guidance for matching SAG knowledge tools."""
    specs, exact = search_knowledge_tools(query)
    if exact:
        header = (
            "SAG Knowledge CodeMode tools (all 8 available inside execute_code):"
            if not (query or "").strip()
            else f"Matched SAG Knowledge CodeMode tools for {query!r}:"
        )
    else:
        header = (
            f"No narrow match for {query!r}; listing all {len(specs)} available "
            "SAG Knowledge CodeMode tools:"
        )
    body = format_knowledge_tool_docs(specs)
    usage = (
        "\nUsage inside execute_code:\n"
        "- Call functions directly (`await search(query='...', top_k=5)`) or via "
        "`await call_tool('search', {'query': '...'})`.\n"
        "- Concurrent calls: `import asyncio; a, b = await asyncio.gather(search(...), grep(...))`.\n"
        "- End the script with a final expression (dict/list/str), NOT top-level `return`."
    )
    return f"{header}\n{body}{usage}"


async def execute_knowledge_code(code: str) -> str:
    """Execute isolated Python in pydantic-monty against the captured request MCPScope."""
    # Capture immutable request scope BEFORE spawning any sandbox callbacks or gather tasks.
    captured_scope: MCPScope = require_scope()

    raw_code = (code or "").strip()
    if not raw_code:
        return json.dumps(
            {
                "status": "validation_error",
                "error_type": "ValueError",
                "error_message": "Parameter 'code' must be a non-empty Python snippet.",
                "tools_called": [],
                "tool_call_count": 0,
            },
            ensure_ascii=False,
        )

    principal_key = f"{captured_scope.principal.organization_id}:{captured_scope.principal.subject}"
    timeout_seconds = float(settings.mcp_codemode_timeout_seconds)
    max_calls = int(settings.mcp_codemode_max_tool_calls)

    try:
        async with _acquire_concurrency_slot(principal_key, timeout_seconds=timeout_seconds):
            return await _run_in_sandbox(
                raw_code,
                captured_scope=captured_scope,
                max_calls=max_calls,
                timeout_seconds=timeout_seconds,
            )
    except TimeoutError:
        return json.dumps(
            {
                "status": "timeout",
                "error_type": "TimeoutError",
                "error_message": (
                    f"Knowledge MCP CodeMode execution timed out after {timeout_seconds:.1f}s "
                    "waiting for sandbox capacity or completion."
                ),
                "tools_called": [],
                "tool_call_count": 0,
            },
            ensure_ascii=False,
        )


async def _run_in_sandbox(
    raw_code: str,
    *,
    captured_scope: MCPScope,
    max_calls: int,
    timeout_seconds: float,
) -> str:
    calls_made = 0
    call_lock = asyncio.Lock()
    tools_called: list[str] = []

    async def _invoke_underlying(tool_name: str, raw_args: dict[str, Any]) -> str:
        nonlocal calls_made
        clean_name = (tool_name or "").strip()
        if clean_name in MCP_META_TOOL_NAMES:
            raise ValueError(f"Meta-tool '{clean_name}' cannot be called from inside execute_code.")
        spec = KNOWLEDGE_TOOL_SPECS_BY_NAME.get(clean_name)
        if spec is None:
            raise ValueError(
                f"Unknown SAG knowledge tool '{clean_name}'. Valid tools: {', '.join(MCP_TOOL_NAMES)}."
            )
        try:
            validated = spec.input_model.model_validate(raw_args)
        except ValidationError as exc:
            raise ValueError(f"Invalid arguments for '{clean_name}': {exc}") from exc

        async with call_lock:
            if calls_made >= max_calls:
                raise RuntimeError(
                    f"Tool call limit exceeded (max {max_calls} underlying calls per execute_code)."
                )
            calls_made += 1
            tools_called.append(clean_name)

        return await spec.handler(captured_scope, **validated.model_dump())

    async def call_tool(
        name: str,
        args: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        if args is not None and not isinstance(args, dict):
            raise ValueError("call_tool 'args' must be a dict mapping parameter names to values.")
        merged: dict[str, Any] = dict(args or {})
        if kwargs:
            merged.update(kwargs)
        return await _invoke_underlying(name, merged)

    def _make_direct_fn(tool_name: str) -> Callable[..., Awaitable[str]]:
        if tool_name == "list_sources":
            async def _list_sources() -> str:
                return await _invoke_underlying("list_sources", {})
            return _list_sources
        if tool_name == "search":
            async def _search(query: str, top_k: int | None = None, source_id: str = "") -> str:
                payload: dict[str, Any] = {"query": query, "source_id": source_id}
                if top_k is not None:
                    payload["top_k"] = top_k
                return await _invoke_underlying("search", payload)
            return _search
        if tool_name == "get_entity":
            async def _get_entity(name: str, source_id: str = "") -> str:
                return await _invoke_underlying("get_entity", {"name": name, "source_id": source_id})
            return _get_entity
        if tool_name == "list_documents":
            async def _list_documents(source_id: str = "") -> str:
                return await _invoke_underlying("list_documents", {"source_id": source_id})
            return _list_documents
        if tool_name == "outline":
            async def _outline(document_id: str) -> str:
                return await _invoke_underlying("outline", {"document_id": document_id})
            return _outline
        if tool_name == "grep":
            async def _grep(pattern: str, limit: int = 20, source_id: str = "") -> str:
                return await _invoke_underlying(
                    "grep", {"pattern": pattern, "limit": limit, "source_id": source_id}
                )
            return _grep
        if tool_name == "read":
            async def _read(document_id: str, offset: int = 1, limit: int = 120) -> str:
                return await _invoke_underlying(
                    "read", {"document_id": document_id, "offset": offset, "limit": limit}
                )
            return _read
        async def _get_chunk(chunk_id: str, source_id: str = "") -> str:
            return await _invoke_underlying("get_chunk", {"chunk_id": chunk_id, "source_id": source_id})
        return _get_chunk

    host_functions: dict[str, Callable[..., Any]] = {"call_tool": call_tool}
    for name in MCP_TOOL_NAMES:
        host_functions[name] = _make_direct_fn(name)

    normalized_code = normalize_monty_code(raw_code, injected_names=_MCP_INJECTED_NAMES)

    async with _checkout_mcp_runner() as runner:
        outcome = await asyncio.wait_for(
            runner.run(
                normalized_code,
                host_functions=host_functions,
                type_check=True,
                type_check_stubs=render_mcp_type_check_stubs(),
                max_output_bytes=settings.mcp_codemode_max_output_bytes,
            ),
            timeout=timeout_seconds,
        )

    if outcome.status != "ok":
        err_payload: dict[str, Any] = {
            "status": outcome.status,
            "error_type": outcome.error_type,
            "error_message": redact_secrets(outcome.error_message or ""),
            "elapsed_ms": round(outcome.elapsed_ms, 2),
            "tools_called": tools_called,
            "tool_call_count": len(tools_called),
        }
        if outcome.stdout:
            err_payload["stdout"] = redact_secrets(outcome.stdout)
        return json.dumps(err_payload, ensure_ascii=False)

    redacted_result = _redact_value(outcome.output)
    redacted_stdout = redact_secrets(outcome.stdout or "")
    ok_payload: dict[str, Any] = {
        "status": "ok",
        "result": redacted_result,
        "tools_called": tools_called,
        "tool_call_count": len(tools_called),
        "elapsed_ms": round(outcome.elapsed_ms, 2),
    }
    if redacted_stdout:
        ok_payload["stdout"] = redacted_stdout
    if redacted_result is None and not tools_called and not redacted_stdout:
        ok_payload["hint"] = (
            "Script returned None without invoking any tools. "
            "Await your main coroutine and end with a dict, list, or string expression (not top-level return)."
        )
    return json.dumps(ok_payload, ensure_ascii=False, default=str)
