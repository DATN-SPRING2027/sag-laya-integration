"""Red-first TDD suite for OperationalIpcClient framing, 1ms coalescing, reconnect, and OperationalCatalog."""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path
from typing import Any

import msgpack
import pytest

from sag_api.tools.operational_catalog import (
    OPERATIONAL_TOOL_DENYLIST,
    OperationalCatalog,
)
from sag_api.tools.operational_ipc import OperationalIpcClient, OperationalIpcError

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "operational_catalog.json"


class _MockIpcServer:
    """Real TCP loopback server speaking the exact u32_be + MsgPack wire protocol."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self._server: asyncio.Server | None = None
        self.port: int = 0
        self.received_frames: list[dict[str, Any]] = []
        self._active_writers: list[asyncio.StreamWriter] = []

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._on_client, "127.0.0.1", 0)
        sock = self._server.sockets[0]
        self.port = sock.getsockname()[1]

    async def close(self) -> None:
        for w in list(self._active_writers):
            w.close()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    def drop_connections(self) -> None:
        for w in list(self._active_writers):
            w.close()
        self._active_writers.clear()

    async def _on_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._active_writers.append(writer)
        try:
            while True:
                header = await reader.readexactly(4)
                length = struct.unpack(">I", header)[0]
                body = await reader.readexactly(length)
                req = msgpack.unpackb(body, raw=False)
                self.received_frames.append(req)
                resp = await self._handler(req, writer)
                if resp is None:
                    continue
                encoded = msgpack.packb(resp, use_bin_type=True)
                writer.write(struct.pack(">I", len(encoded)) + encoded)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            if writer in self._active_writers:
                self._active_writers.remove(writer)
            writer.close()


async def test_coalesces_concurrent_gather_calls_into_single_call_batch_frame() -> None:
    async def handler(req: dict[str, Any], _writer: asyncio.StreamWriter) -> dict[str, Any]:
        assert req["v"] == 1
        assert req["op"] == "tools.call_batch"
        assert req["cap"] == "cap-secret-1"
        results = [
            {"ok": True, "data": {"tool": c["name"], "echo": c["args"]}}
            for c in req["calls"]
        ]
        return {"v": 1, "id": req["id"], "ok": True, "results": results}

    srv = _MockIpcServer(handler)
    await srv.start()
    client = OperationalIpcClient(
        transport="tcp_loopback",
        host="127.0.0.1",
        port=srv.port,
        batch_window_ms=10.0,
        timeout_seconds=3.0,
    )
    try:
        r1, r2, r3 = await asyncio.gather(
            client.call_read(cap="cap-secret-1", name="continuum_list_tasks", args={"projectId": "p1"}),
            client.call_read(cap="cap-secret-1", name="continuum_list_sprints", args={"projectId": "p1"}),
            client.call_read(cap="cap-secret-1", name="continuum_list_project_members", args={"projectId": "p1"}),
        )
        assert r1["tool"] == "continuum_list_tasks"
        assert r2["tool"] == "continuum_list_sprints"
        assert r3["tool"] == "continuum_list_project_members"
        # All 3 concurrent gather calls MUST be coalesced into ONE single wire frame!
        assert len(srv.received_frames) == 1
        assert len(srv.received_frames[0]["calls"]) == 3
    finally:
        await client.close()
        await srv.close()


async def test_ipc_timeout_returns_structured_error() -> None:
    async def slow_handler(req: dict[str, Any], _writer: asyncio.StreamWriter) -> dict[str, Any]:
        await asyncio.sleep(2.0)
        return {"v": 1, "id": req["id"], "ok": True, "results": []}

    srv = _MockIpcServer(slow_handler)
    await srv.start()
    client = OperationalIpcClient(
        transport="tcp_loopback",
        host="127.0.0.1",
        port=srv.port,
        timeout_seconds=0.2,
        batch_window_ms=0.0,
    )
    try:
        with pytest.raises(OperationalIpcError) as exc_info:
            await client.get_catalog()
        assert exc_info.value.code == "IPC_TIMEOUT"
    finally:
        await client.close()
        await srv.close()


async def test_oversized_frame_rejected_both_directions() -> None:
    async def big_handler(req: dict[str, Any], writer: asyncio.StreamWriter) -> None:
        # Send header claiming 2 MiB (> 8 KiB client limit)
        writer.write(struct.pack(">I", 2 * 1024 * 1024))
        await writer.drain()
        return None

    srv = _MockIpcServer(big_handler)
    await srv.start()
    client = OperationalIpcClient(
        transport="tcp_loopback",
        host="127.0.0.1",
        port=srv.port,
        max_frame_bytes=8192,
        timeout_seconds=2.0,
        batch_window_ms=0.0,
    )
    try:
        # Outbound oversized frame rejected before sending
        with pytest.raises(OperationalIpcError) as out_exc:
            await client.call_read(cap="c1", name="continuum_list_tasks", args={"blob": "a" * 10_000})
        assert out_exc.value.code == "IPC_FRAME_TOO_LARGE"
        assert len(srv.received_frames) == 0

        # Inbound oversized frame rejected cleanly
        with pytest.raises(OperationalIpcError) as in_exc:
            await client.get_catalog()
        assert in_exc.value.code in {"IPC_FRAME_TOO_LARGE", "IPC_DISCONNECTED"}
    finally:
        await client.close()
        await srv.close()


async def test_disconnect_mid_flight_recovers_on_next_call() -> None:
    calls = 0

    async def flaky_handler(req: dict[str, Any], writer: asyncio.StreamWriter) -> dict[str, Any] | None:
        nonlocal calls
        calls += 1
        if calls == 1:
            writer.close()
            return None
        return {"v": 1, "id": req["id"], "ok": True, "hash": "h2", "tools": []}

    srv = _MockIpcServer(flaky_handler)
    await srv.start()
    client = OperationalIpcClient(
        transport="tcp_loopback",
        host="127.0.0.1",
        port=srv.port,
        timeout_seconds=2.0,
    )
    try:
        with pytest.raises(OperationalIpcError) as exc_info:
            await client.get_catalog()
        assert exc_info.value.code == "IPC_DISCONNECTED"

        # Next call reconnects cleanly
        cat = await client.get_catalog()
        assert cat["hash"] == "h2"
    finally:
        await client.close()
        await srv.close()


async def test_capability_rejected_surfaces_structured_auth_error() -> None:
    async def auth_handler(req: dict[str, Any], _writer: asyncio.StreamWriter) -> dict[str, Any]:
        return {
            "v": 1,
            "id": req["id"],
            "ok": False,
            "error": {"code": "CAPABILITY_INVALID", "message": "Run capability expired or unknown"},
        }

    srv = _MockIpcServer(auth_handler)
    await srv.start()
    client = OperationalIpcClient(
        transport="tcp_loopback",
        host="127.0.0.1",
        port=srv.port,
        batch_window_ms=0.0,
    )
    try:
        with pytest.raises(OperationalIpcError) as exc_info:
            await client.call_read(cap="expired-cap", name="continuum_list_tasks", args={"projectId": "p1"})
        assert exc_info.value.code == "CAPABILITY_INVALID"
        assert "expired" in exc_info.value.message.lower()
    finally:
        await client.close()
        await srv.close()


def test_ipc_client_rejects_non_loopback_tcp_host() -> None:
    with pytest.raises(ValueError):
        OperationalIpcClient(transport="tcp_loopback", host="0.0.0.0", port=18940)


def test_msgpack_sanitizer_converts_timestamp_and_exttype_for_monty() -> None:
    """P0 #2 defense-in-depth: Timestamp -> ISO-8601 str, msgpackr undefined ExtType(0) -> None."""
    from sag_api.tools.operational_ipc import _msgpack_ext_hook, _sanitize_unpacked

    ts = msgpack.Timestamp(1_700_000_000, 0)
    raw = msgpack.packb({"at": ts, "undef": msgpack.ExtType(0, b"\x00")}, use_bin_type=True)
    unpacked = _sanitize_unpacked(msgpack.unpackb(raw, raw=False, ext_hook=_msgpack_ext_hook))
    assert isinstance(unpacked["at"], str) and unpacked["at"].startswith("2023-11-14T")
    assert unpacked["undef"] is None


def test_operational_catalog_filters_denylist_and_meets_token_budget() -> None:
    import tiktoken

    raw = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    # Inject a denylisted tool to prove defense-in-depth filtering on SAG side too
    raw_with_denied = {
        **raw,
        "tools": [
            *raw["tools"],
            {
                "name": "continuum_ask_knowledge",
                "summary": "Recursive AI tool that must be stripped",
                "description": "Recursive AI tool",
                "read_only": True,
                "destructive": False,
                "write_policy": "read",
                "input_schema": {"type": "object", "properties": {}},
            },
        ],
    }
    catalog = OperationalCatalog.from_payload(raw_with_denied)
    assert len(catalog.tools) == 31
    for denied in OPERATIONAL_TOOL_DENYLIST:
        assert catalog.get(denied) is None

    compact = catalog.render_compact_index()
    enc = tiktoken.get_encoding("cl100k_base")
    assert len(enc.encode(compact)) <= 1000

    # Dual-mode read/write classification checks
    assert catalog.effective_write_policy("continuum_notifications", {"action": "UNREAD_COUNT"}) == "read"
    assert catalog.effective_write_policy("continuum_notifications", {"action": "MARK_READ"}) == "confirm"
    assert catalog.effective_write_policy("continuum_save_work_report_draft", {"submit": False}) == "safe_write"
    assert catalog.effective_write_policy("continuum_save_work_report_draft", {"submit": True}) == "confirm"
    # Server ignores autoApprove and forces PENDING_REVIEW, so it stays safe_write
    assert catalog.effective_write_policy("continuum_create_work_note", {"autoApprove": True}) == "safe_write"

    # Vietnamese operational query matching
    matched_names = [t.name for t in catalog.search("tôi có mấy task quá hạn và ai phụ trách?", limit=3)]
    assert any(n in matched_names for n in ("continuum_list_tasks", "continuum_get_project_task_summary"))
    matched_handover = [t.name for t in catalog.search("xem trước bàn giao nhân sự nghỉ việc", limit=3)]
    assert "continuum_preview_departing_handover" in matched_handover
