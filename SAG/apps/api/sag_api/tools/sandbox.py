"""Isolated Rust-VM Python sandbox runner backed by pydantic-monty."""

from __future__ import annotations

import asyncio
import json
import math
import re
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import pydantic_monty as _monty
from pydantic_monty import AsyncMonty, ResourceLimits

from sag_api.core.config import settings
from sag_api.core.logging import get_logger

log = get_logger("codemode.sandbox")

SandboxStatus = Literal[
    "ok",
    "runtime_error",
    "typing_error",
    "crashed",
    "timeout",
    "output_too_large",
]

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bctm_mcp_[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\b"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9._~+/=-]{8,}['\"]?"),
)

_MONTY_TYPING_ERROR = getattr(_monty, "MontyTypingError", None)
_MONTY_SYNTAX_ERROR = getattr(_monty, "MontySyntaxError", None)
_MONTY_RUNTIME_ERROR = getattr(_monty, "MontyRuntimeError", None)


_SENSITIVE_KEY_RE = re.compile(
    r"(?i)^(?:authorization|cookie|cookies|set-cookie|x[-_]?csrf[-_]?token|x[-_]?sag[-_]?principal[-_]?assertion|x[-_]?api[-_]?key|x[-_]?auth[-_]?token|api[_-]?keys?|secret[_-]?keys?|access[_-]?tokens?|refresh[_-]?tokens?|token|secret|secrets|password|passwords|passphrase|credential|credentials|client[_-]?secrets?)$"
)


def redact_secrets(text: str) -> str:
    """Redact common bearer tokens, API keys, and JWTs from sandbox text output."""
    if not text:
        return ""
    cleaned = text
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


def _redact_all_leaves(
    value: Any,
    *,
    _seen: set[int] | None = None,
    depth: int = 0,
) -> Any:
    if depth > 32:
        return "[REDACTED]"
    if value is None or value == "" or value == []:
        return value
    if isinstance(value, (bool, int, float, str)):
        return "[REDACTED]"

    seen = _seen if _seen is not None else set()
    obj_id = id(value)
    if obj_id in seen:
        return "[CIRCULAR]"
    seen.add(obj_id)
    try:
        if isinstance(value, (list, tuple, set, frozenset)):
            items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
            return [_redact_all_leaves(item, _seen=seen, depth=depth + 1) for item in items]
        if isinstance(value, Mapping):
            return {
                redact_secrets(str(k)): _redact_all_leaves(v, _seen=seen, depth=depth + 1)
                for k, v in value.items()
            }
        return "[REDACTED]"
    finally:
        seen.discard(obj_id)


def _redact_value(value: Any, *, _seen: set[int] | None = None, _depth: int = 0) -> Any:
    if _depth > 32:
        return "[TRUNCATED_DEPTH]"
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return redact_secrets(value)
    if value is None or isinstance(value, (bool, int)):
        return value

    seen = _seen if _seen is not None else set()
    obj_id = id(value)
    if obj_id in seen:
        return "[CIRCULAR]"
    seen.add(obj_id)
    try:
        if isinstance(value, list):
            return [_redact_value(item, _seen=seen, _depth=_depth + 1) for item in value]
        if isinstance(value, tuple):
            return [_redact_value(item, _seen=seen, _depth=_depth + 1) for item in value]
        if isinstance(value, (set, frozenset)):
            return [
                _redact_value(item, _seen=seen, _depth=_depth + 1)
                for item in sorted(value, key=repr)
            ]
        if isinstance(value, Mapping):
            cleaned: dict[str, Any] = {}
            for k, v in value.items():
                key_str = redact_secrets(str(k))
                is_sensitive = bool(_SENSITIVE_KEY_RE.match(key_str)) or (
                    key_str.lower() == "headers" and isinstance(v, Mapping)
                )
                if is_sensitive and v not in (None, "", []):
                    cleaned[key_str] = _redact_all_leaves(v, _seen=seen, depth=_depth + 1)
                else:
                    cleaned[key_str] = _redact_value(v, _seen=seen, _depth=_depth + 1)
            return cleaned
        return redact_secrets(str(value))
    finally:
        seen.discard(obj_id)


def _default_execution_clock() -> Literal["cpu", "wall"]:
    return "cpu" if sys.platform.startswith("linux") else "wall"


@dataclass(frozen=True, slots=True)
class SandboxOutcome:
    status: SandboxStatus
    output: Any = None
    stdout: str = ""
    error_type: str | None = None
    error_message: str | None = None
    elapsed_ms: float = 0.0
    output_bytes: int = 0


class SandboxRunner:
    """Process-isolated pydantic-monty pool for executing LLM-generated Python snippets."""

    def __init__(
        self,
        *,
        max_memory_mb: int | None = None,
        max_feed_seconds: float | None = None,
        max_suspensions: int | None = None,
        max_recursion_depth: int | None = None,
        max_output_bytes: int | None = None,
        min_processes: int | None = None,
        max_processes: int | None = None,
        pre_warm: int | None = None,
        max_checkouts_per_worker: int | None = None,
        request_timeout_seconds: float | None = None,
        execution_clock: Literal["cpu", "wall"] | None = None,
    ) -> None:
        self._max_memory_bytes = int(
            (max_memory_mb if max_memory_mb is not None else settings.codemode_max_memory_mb)
            * 1024
            * 1024
        )
        self._max_feed_seconds = float(
            max_feed_seconds if max_feed_seconds is not None else settings.codemode_max_feed_seconds
        )
        self._max_suspensions = int(
            max_suspensions if max_suspensions is not None else settings.codemode_max_suspensions
        )
        self._max_recursion_depth = int(
            max_recursion_depth if max_recursion_depth is not None else settings.codemode_max_recursion_depth
        )
        self._max_output_bytes = int(
            max_output_bytes if max_output_bytes is not None else settings.codemode_max_output_bytes
        )
        self._min_processes = int(
            min_processes if min_processes is not None else settings.codemode_pool_min_processes
        )
        self._max_processes = max(
            self._min_processes,
            int(max_processes if max_processes is not None else settings.codemode_pool_max_processes),
        )
        self._pre_warm = min(
            self._max_processes,
            int(pre_warm if pre_warm is not None else settings.codemode_pool_pre_warm),
        )
        self._max_checkouts_per_worker = int(
            max_checkouts_per_worker
            if max_checkouts_per_worker is not None
            else settings.codemode_pool_max_checkouts_per_worker
        )
        self._request_timeout_seconds = float(
            request_timeout_seconds
            if request_timeout_seconds is not None
            else settings.codemode_request_timeout_seconds
        )
        self._execution_clock: Literal["cpu", "wall"] = execution_clock or _default_execution_clock()
        self._pool: AsyncMonty | None = None
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        async with self._lock:
            if self._pool is not None:
                return
            pool = AsyncMonty(
                min_processes=self._min_processes,
                max_processes=self._max_processes,
                pre_warm=self._pre_warm,
                execution_clock=self._execution_clock,
                max_checkouts_per_worker=self._max_checkouts_per_worker,
                request_timeout=self._request_timeout_seconds,
                feed_duration_limit_grace=1.0,
                turn_duration_limit_grace=1.0,
            )
            await pool.__aenter__()
            self._pool = pool

    async def close(self) -> None:
        async with self._lock:
            pool = self._pool
            self._pool = None
        if pool is not None:
            try:
                await pool.__aexit__(None, None, None)
            except Exception as exc:  # noqa: BLE001
                log.warning("Error closing Monty sandbox pool: %s", exc)

    async def __aenter__(self) -> SandboxRunner:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    def _build_limits(self) -> ResourceLimits:
        return {
            "max_feed_duration_secs": self._max_feed_seconds,
            "max_memory": self._max_memory_bytes,
            "max_recursion_depth": self._max_recursion_depth,
            "max_suspensions": self._max_suspensions,
        }

    async def run(
        self,
        code: str,
        *,
        host_functions: Mapping[str, Callable[..., Any]] | None = None,
        type_check: bool = True,
        type_check_stubs: str | None = None,
        max_output_bytes: int | None = None,
    ) -> SandboxOutcome:
        if self._pool is None:
            await self.start()
        assert self._pool is not None

        cap_bytes = int(max_output_bytes if max_output_bytes is not None else self._max_output_bytes)
        stdout_chunks: list[str] = []
        stdout_len = 0
        stdout_cap = cap_bytes + 4096

        def _on_print(_stream: str, text: str) -> None:
            nonlocal stdout_len
            if stdout_len >= stdout_cap:
                return
            piece = text[: max(0, stdout_cap - stdout_len)]
            stdout_chunks.append(piece)
            stdout_len += len(piece)

        t0 = time.perf_counter()
        try:
            async with self._pool.checkout(
                limits=self._build_limits(),
                type_check=type_check,
                type_check_stubs=type_check_stubs if type_check else None,
            ) as sess:
                raw_output = await sess.feed_run(
                    code,
                    external_lookup=dict(host_functions or {}),
                    print_callback=_on_print,
                )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            status = _classify_exception(exc)
            display_fn = getattr(exc, "display", None)
            raw_err = ""
            if callable(display_fn):
                try:
                    raw_err = str(display_fn("traceback"))
                except Exception:  # noqa: BLE001
                    raw_err = ""
            if not raw_err:
                raw_err = str(exc)
            err_msg = redact_secrets(raw_err)[:2000]
            return SandboxOutcome(
                status=status,
                output=None,
                stdout=redact_secrets("".join(stdout_chunks))[:cap_bytes],
                error_type=type(exc).__name__,
                error_message=err_msg,
                elapsed_ms=elapsed_ms,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        redacted_output = _redact_value(raw_output)
        redacted_stdout = redact_secrets("".join(stdout_chunks))

        try:
            serialized_out = (
                json.dumps(redacted_output, ensure_ascii=False, default=str, allow_nan=False).encode(
                    "utf-8"
                )
                if redacted_output is not None
                else b""
            )
        except Exception:  # noqa: BLE001
            serialized_out = str(redacted_output).encode("utf-8", errors="replace")

        total_bytes = len(serialized_out) + len(redacted_stdout.encode("utf-8", errors="replace"))
        if total_bytes > cap_bytes:
            return SandboxOutcome(
                status="output_too_large",
                output=None,
                stdout="",
                error_type="OutputTooLarge",
                error_message=(
                    f"Sandbox output ({total_bytes} bytes) exceeded the {cap_bytes}-byte limit. "
                    "Filter, aggregate, or slice the result inside Python before returning."
                ),
                elapsed_ms=elapsed_ms,
                output_bytes=total_bytes,
            )

        return SandboxOutcome(
            status="ok",
            output=redacted_output,
            stdout=redacted_stdout,
            elapsed_ms=elapsed_ms,
            output_bytes=total_bytes,
        )


def _classify_exception(exc: Exception) -> SandboxStatus:
    if _MONTY_TYPING_ERROR is not None and isinstance(exc, _MONTY_TYPING_ERROR):
        return "typing_error"
    if _MONTY_SYNTAX_ERROR is not None and isinstance(exc, _MONTY_SYNTAX_ERROR):
        return "typing_error"
    name = type(exc).__name__
    msg_lower = str(exc).lower()
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or "time limit exceeded" in msg_lower:
        return "timeout"
    if "typingerror" in name.lower() or "syntaxerror" in name.lower():
        return "typing_error"
    if isinstance(exc, (BrokenPipeError, ConnectionError, EOFError)) or "worker" in msg_lower and "crash" in msg_lower:
        return "crashed"
    if _MONTY_RUNTIME_ERROR is not None and isinstance(exc, _MONTY_RUNTIME_ERROR):
        return "runtime_error"
    if isinstance(
        exc,
        (
            MemoryError,
            RecursionError,
            PermissionError,
            ModuleNotFoundError,
            AttributeError,
            KeyError,
            ValueError,
            TypeError,
            RuntimeError,
        ),
    ):
        return "runtime_error"
    return "crashed"


_GLOBAL_RUNNER: SandboxRunner | None = None


def get_sandbox_runner() -> SandboxRunner | None:
    return _GLOBAL_RUNNER


def set_sandbox_runner(runner: SandboxRunner | None) -> None:
    global _GLOBAL_RUNNER
    _GLOBAL_RUNNER = runner
