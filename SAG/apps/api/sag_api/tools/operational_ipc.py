"""Single-framing length-prefixed MsgPack IPC client for DATN-BE OperationalIpcServer.

Supports Unix Domain Sockets (`uds`, Linux production) and TCP loopback (`tcp_loopback`,
Windows dev/test only) with persistent multiplexed connections, automatic reconnect,
hard 1 MiB frame bounds, and 1 ms read-call coalescing into `tools.call_batch`.
"""

from __future__ import annotations

import asyncio
import struct
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import msgpack

from sag_api.core.config import settings
from sag_api.core.logging import get_logger

log = get_logger("codemode.ipc")


def _msgpack_ext_hook(code: int, data: bytes) -> Any:
    # msgpackr encodes JS `undefined` as ExtType(code=0, data=b'\x00') by default.
    if code == 0:
        return None
    return msgpack.ExtType(code, data)


def _sanitize_unpacked(value: Any) -> Any:
    """Convert non-Monty MsgPack extension types (e.g. Timestamp) to JSON-safe primitives."""
    if isinstance(value, msgpack.Timestamp):
        return datetime.fromtimestamp(value.to_unix(), tz=UTC).isoformat()
    if isinstance(value, msgpack.ExtType):
        return None if value.code == 0 else value.data.hex()
    if isinstance(value, dict):
        return {str(k): _sanitize_unpacked(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_unpacked(v) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_unpacked(v) for v in value]
    return value

_HEADER_STRUCT = struct.Struct(">I")
_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_BATCH_CALLS = 20


class OperationalIpcError(RuntimeError):
    """Structured error raised by OperationalIpcClient on transport or protocol failures."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.retryable = retryable


@dataclass
class _PendingBatchItem:
    name: str
    args: dict[str, Any]
    future: asyncio.Future[Any]


class OperationalIpcClient:
    """Async multiplexed MsgPack client over UDS or TCP loopback."""

    def __init__(
        self,
        *,
        transport: Literal["uds", "tcp_loopback"] | None = None,
        socket_path: str | None = None,
        host: str | None = None,
        port: int | None = None,
        timeout_seconds: float | None = None,
        max_frame_bytes: int | None = None,
        batch_window_ms: float | None = None,
    ) -> None:
        self._transport: Literal["uds", "tcp_loopback"] = (
            transport if transport is not None else settings.operational_ipc_transport
        )
        self._socket_path = (
            socket_path if socket_path is not None else settings.operational_ipc_socket_path
        )
        self._host = host if host is not None else settings.operational_ipc_host
        self._port = int(port if port is not None else settings.operational_ipc_port)
        self._timeout_seconds = float(
            timeout_seconds if timeout_seconds is not None else settings.operational_ipc_timeout_seconds
        )
        self._max_frame_bytes = int(
            max_frame_bytes if max_frame_bytes is not None else settings.operational_ipc_max_frame_bytes
        )
        self._batch_window_ms = float(
            batch_window_ms if batch_window_ms is not None else settings.operational_ipc_batch_window_ms
        )

        if self._transport == "uds":
            if not (self._socket_path or "").strip():
                raise ValueError("socket_path is required when transport='uds'")
        elif self._transport == "tcp_loopback":
            if self._host not in _ALLOWED_LOOPBACK_HOSTS:
                raise ValueError(
                    f"tcp_loopback host must be one of {sorted(_ALLOWED_LOOPBACK_HOSTS)}, got {self._host!r}"
                )
        else:
            raise ValueError(f"Unsupported IPC transport: {self._transport!r}")

        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._conn_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._inflight: dict[str, tuple[asyncio.StreamWriter, asyncio.Future[dict[str, Any]]]] = {}
        self._pending_batches: dict[tuple[str, int], list[_PendingBatchItem]] = {}
        self._batch_timers: dict[tuple[str, int], asyncio.TimerHandle] = {}
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

    async def _ensure_connected(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        if self._closed:
            raise OperationalIpcError("IPC_CLOSED", "IPC client is closed")
        if self._reader is not None and self._writer is not None and not self._writer.is_closing():
            return self._reader, self._writer

        async with self._conn_lock:
            if self._reader is not None and self._writer is not None and not self._writer.is_closing():
                return self._reader, self._writer
            try:
                if self._transport == "uds":
                    if not hasattr(asyncio, "open_unix_connection"):
                        raise OperationalIpcError(
                            "IPC_UNSUPPORTED_TRANSPORT",
                            "Unix domain sockets are not supported on this OS; use tcp_loopback in dev.",
                        )
                    reader, writer = await asyncio.wait_for(
                        asyncio.open_unix_connection(self._socket_path),
                        timeout=self._timeout_seconds,
                    )
                else:
                    reader, writer = await asyncio.wait_for(
                        asyncio.open_connection(self._host, self._port),
                        timeout=self._timeout_seconds,
                    )
            except OperationalIpcError:
                raise
            except TimeoutError as exc:
                raise OperationalIpcError(
                    "IPC_CONNECT_TIMEOUT",
                    f"Timed out connecting to operational IPC ({self._transport})",
                    retryable=True,
                ) from exc
            except OSError as exc:
                raise OperationalIpcError(
                    "IPC_UNAVAILABLE",
                    f"Cannot connect to operational IPC ({self._transport}): {exc}",
                    retryable=True,
                ) from exc

            self._reader = reader
            self._writer = writer
            self._reader_task = asyncio.create_task(self._read_loop(reader, writer))
            return reader, writer

    async def _read_loop(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        disconnect_code = "IPC_DISCONNECTED"
        disconnect_msg = "Operational IPC connection closed"
        try:
            while True:
                header = await reader.readexactly(4)
                (length,) = _HEADER_STRUCT.unpack(header)
                if length == 0 or length > self._max_frame_bytes:
                    disconnect_code = "IPC_FRAME_TOO_LARGE"
                    disconnect_msg = (
                        f"Inbound IPC frame length {length} exceeds limit {self._max_frame_bytes}"
                    )
                    break
                body = await reader.readexactly(length)
                msg = _sanitize_unpacked(
                    msgpack.unpackb(body, raw=False, ext_hook=_msgpack_ext_hook)
                )
                if not isinstance(msg, dict):
                    continue
                req_id = str(msg.get("id") or "")
                entry = self._inflight.pop(req_id, None)
                if entry is not None:
                    _, fut = entry
                    if not fut.done():
                        fut.set_result(msg)
        except asyncio.CancelledError:
            return
        except (asyncio.IncompleteReadError, ConnectionError, OSError) as exc:
            disconnect_msg = f"Operational IPC disconnected: {exc}"
        except Exception as exc:  # noqa: BLE001
            disconnect_code = "IPC_PROTOCOL_ERROR"
            disconnect_msg = f"Failed to decode IPC frame: {exc}"
        finally:
            if self._writer is writer:
                self._reader = None
                self._writer = None
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass
            # Only fail in-flight requests bound to THIS closing writer (avoid racing a reconnected socket)
            stale_ids = [rid for rid, (w, _) in self._inflight.items() if w is writer]
            for rid in stale_ids:
                entry = self._inflight.pop(rid, None)
                if entry is not None:
                    _, fut = entry
                    if not fut.done():
                        fut.set_exception(
                            OperationalIpcError(
                                disconnect_code,
                                disconnect_msg,
                                retryable=(disconnect_code == "IPC_DISCONNECTED"),
                            )
                        )

    async def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        req_id = uuid.uuid4().hex
        frame_obj = {"v": 1, "id": req_id, **payload}
        encoded = msgpack.packb(frame_obj, use_bin_type=True)
        if len(encoded) > self._max_frame_bytes:
            raise OperationalIpcError(
                "IPC_FRAME_TOO_LARGE",
                f"Outbound IPC frame ({len(encoded)} bytes) exceeds limit {self._max_frame_bytes}",
            )

        _, writer = await self._ensure_connected()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._inflight[req_id] = (writer, fut)

        try:
            async with self._write_lock:
                if writer.is_closing():
                    raise OperationalIpcError(
                        "IPC_DISCONNECTED", "IPC socket closed before write", retryable=True
                    )
                writer.write(_HEADER_STRUCT.pack(len(encoded)) + encoded)
                await writer.drain()
            resp = await asyncio.wait_for(fut, timeout=self._timeout_seconds)
        except TimeoutError as exc:
            self._inflight.pop(req_id, None)
            raise OperationalIpcError(
                "IPC_TIMEOUT",
                f"Operational IPC request '{payload.get('op')}' timed out after {self._timeout_seconds}s",
                retryable=True,
            ) from exc
        except OperationalIpcError:
            self._inflight.pop(req_id, None)
            raise
        except (ConnectionError, OSError) as exc:
            self._inflight.pop(req_id, None)
            raise OperationalIpcError(
                "IPC_DISCONNECTED", f"Operational IPC write failed: {exc}", retryable=True
            ) from exc

        if not resp.get("ok", False):
            err = resp.get("error") or {}
            code = str(err.get("code") or "IPC_REMOTE_ERROR")
            message = str(err.get("message") or "Operational backend rejected request")
            raise OperationalIpcError(code, message, retryable=bool(err.get("retryable", False)))
        return resp

    async def get_catalog(self, cap: str | None = None) -> dict[str, Any]:
        req: dict[str, Any] = {"op": "catalog.get", "depth": 0}
        if cap:
            req["cap"] = cap
        return await self._request(req)

    async def call_batch(
        self,
        *,
        cap: str,
        calls: list[dict[str, Any]],
        depth: int = 0,
    ) -> list[dict[str, Any]]:
        resp = await self._request(
            {
                "op": "tools.call_batch",
                "cap": cap,
                "depth": depth,
                "calls": calls,
            }
        )
        results = resp.get("results")
        if not isinstance(results, list) or len(results) != len(calls):
            raise OperationalIpcError(
                "IPC_PROTOCOL_ERROR",
                f"tools.call_batch returned mismatched result count ({type(results).__name__})",
            )
        return results

    async def call_read(
        self,
        *,
        cap: str,
        name: str,
        args: dict[str, Any],
        depth: int = 0,
    ) -> Any:
        if self._batch_window_ms <= 0:
            results = await self.call_batch(
                cap=cap,
                calls=[{"name": name, "args": args}],
                depth=depth,
            )
            return _unwrap_batch_item(name, results[0])

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        key = (cap, depth)
        bucket = self._pending_batches.setdefault(key, [])
        bucket.append(_PendingBatchItem(name=name, args=args, future=fut))

        if len(bucket) >= _MAX_BATCH_CALLS:
            timer = self._batch_timers.pop(key, None)
            if timer is not None:
                timer.cancel()
            self._schedule_flush_task(key)
        elif key not in self._batch_timers:
            delay_secs = self._batch_window_ms / 1000.0
            self._batch_timers[key] = loop.call_later(delay_secs, self._on_batch_timer, key)

        return await fut

    def _on_batch_timer(self, key: tuple[str, int]) -> None:
        self._batch_timers.pop(key, None)
        self._schedule_flush_task(key)

    def _schedule_flush_task(self, key: tuple[str, int]) -> None:
        items = self._pending_batches.pop(key, [])
        if not items:
            return
        task = asyncio.create_task(self._flush_batch(key, items))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _flush_batch(
        self, key: tuple[str, int], items: list[_PendingBatchItem]
    ) -> None:
        cap, depth = key
        calls = [{"name": item.name, "args": item.args} for item in items]
        try:
            results = await self.call_batch(cap=cap, calls=calls, depth=depth)
        except Exception as exc:  # noqa: BLE001
            for item in items:
                if not item.future.done():
                    item.future.set_exception(exc)
            return

        for item, res in zip(items, results, strict=True):
            if item.future.done():
                continue
            try:
                item.future.set_result(_unwrap_batch_item(item.name, res))
            except Exception as exc:  # noqa: BLE001
                item.future.set_exception(exc)

    async def preflight_writes(
        self,
        *,
        cap: str,
        writes: list[dict[str, Any]],
        depth: int = 0,
    ) -> dict[str, Any]:
        return await self._request(
            {
                "op": "writes.preflight",
                "cap": cap,
                "depth": depth,
                "writes": writes,
            }
        )

    async def create_proposal(
        self,
        *,
        cap: str,
        writes: list[dict[str, Any]],
        thread_id: str,
        summary: str,
        depth: int = 0,
    ) -> dict[str, Any]:
        return await self._request(
            {
                "op": "proposals.create",
                "cap": cap,
                "depth": depth,
                "writes": writes,
                "thread_id": thread_id,
                "summary": summary,
            }
        )

    async def commit_proposal(
        self,
        *,
        cap: str,
        proposal_id: str,
        depth: int = 0,
        writes_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "proposals.commit",
            "cap": cap,
            "depth": depth,
            "proposal_id": proposal_id,
        }
        if writes_override is not None:
            payload["writes_override"] = writes_override
        return await self._request(payload)

    async def cancel_proposal(
        self,
        *,
        cap: str,
        proposal_id: str,
        depth: int = 0,
    ) -> dict[str, Any]:
        return await self._request(
            {
                "op": "proposals.cancel",
                "cap": cap,
                "depth": depth,
                "proposal_id": proposal_id,
            }
        )

    async def close(self) -> None:
        self._closed = True
        for timer in list(self._batch_timers.values()):
            timer.cancel()
        self._batch_timers.clear()
        for bucket in list(self._pending_batches.values()):
            for item in bucket:
                if not item.future.done():
                    item.future.set_exception(OperationalIpcError("IPC_CLOSED", "IPC client closed"))
        self._pending_batches.clear()
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):
                pass
            self._reader_task = None
        if self._writer is not None:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except Exception:  # noqa: BLE001
                pass
            self._writer = None
            self._reader = None
        for task in list(self._background_tasks):
            task.cancel()
        self._background_tasks.clear()


def _unwrap_batch_item(tool_name: str, item: Any) -> Any:
    if not isinstance(item, dict):
        raise OperationalIpcError(
            "IPC_PROTOCOL_ERROR",
            f"Malformed result entry for tool '{tool_name}'",
        )
    if item.get("ok"):
        return item.get("data")
    err = item.get("error") or {}
    if isinstance(err, dict):
        code = str(err.get("code") or "TOOL_ERROR")
        message = str(err.get("message") or f"Tool '{tool_name}' failed")
    else:
        code = "TOOL_ERROR"
        message = str(err)
    raise OperationalIpcError(code, message)


_GLOBAL_IPC_CLIENT: OperationalIpcClient | None = None


def get_operational_ipc_client() -> OperationalIpcClient | None:
    return _GLOBAL_IPC_CLIENT


def set_operational_ipc_client(client: OperationalIpcClient | None) -> None:
    global _GLOBAL_IPC_CLIENT
    _GLOBAL_IPC_CLIENT = client
