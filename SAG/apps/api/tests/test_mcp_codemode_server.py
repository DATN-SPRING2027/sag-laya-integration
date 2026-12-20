"""Red-first TDD suite for SAG Knowledge MCP CodeMode (`search_tools` + `execute_code`)."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.db.base import Base
from sag_api.db.models import Document, Source
from sag_api.enums import ConnectorKind, DocumentStatus, SourceStatus, SourceType
from sag_api.mcp import use_scope
from sag_api.mcp.server import build_source_mcp


def _principal(user_id: str, project_ids: tuple[str, ...]) -> VerifiedPrincipal:
    return VerifiedPrincipal(
        subject=user_id,
        organization_id="org-1",
        allowed_project_ids=frozenset(project_ids),
        issuer="continuum",
        key_id="kid-1",
        token_id=f"tok-{user_id}",
        issued_at=1_700_000_000,
        expires_at=1_800_000_000,
        tenant_id="tenant-1",
        allowed_partition_ids=frozenset({"public"}),
    )


def _source(source_id: str, name: str) -> Source:
    return Source(
        id=source_id,
        name=name,
        source_type=SourceType.DOCUMENT,
        connector_kind=ConnectorKind.FILE_UPLOAD,
        sag_source_config_id=f"cfg-{source_id}",
        status=SourceStatus.ACTIVE,
    )


def _extract_text(parts: list) -> str:
    return "".join(getattr(p, "text", str(p)) for p in parts)


@pytest.mark.asyncio
async def test_default_build_source_mcp_exposes_only_codemode_metatools() -> None:
    mcp = build_source_mcp()
    tools = await mcp.list_tools()
    names = sorted(t.name for t in tools)
    assert names == ["execute_code", "search_tools"]
    for t in tools:
        assert t.annotations is not None
        assert t.annotations.readOnlyHint is True
        assert t.annotations.destructiveHint is False


@pytest.mark.asyncio
async def test_legacy_build_source_mcp_preserves_eight_tools() -> None:
    mcp = build_source_mcp(mode="legacy")
    tools = await mcp.list_tools()
    names = {t.name for t in tools}
    assert names == {
        "list_sources",
        "search",
        "get_entity",
        "list_documents",
        "outline",
        "grep",
        "read",
        "get_chunk",
    }


@pytest.mark.asyncio
async def test_search_tools_empty_query_returns_all_eight_tools_without_hardcoding() -> None:
    mcp = build_source_mcp()
    res_empty = await mcp._tool_manager.call_tool("search_tools", {"query": ""})
    text_empty = _extract_text(res_empty)
    for name in (
        "list_sources",
        "search",
        "get_entity",
        "list_documents",
        "outline",
        "grep",
        "read",
        "get_chunk",
    ):
        assert name in text_empty

    res_grep = await mcp._tool_manager.call_tool("search_tools", {"query": "chính xác"})
    text_grep = _extract_text(res_grep)
    assert "grep" in text_grep


@pytest.mark.asyncio
async def test_execute_code_runs_direct_and_call_tool_and_normalizes_dangling_patterns(
    monkeypatch,
) -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr("sag_api.core.db.SessionLocal", session_factory)

    mcp = build_source_mcp()
    src = _source("src-alpha", "Alpha Knowledge")
    principal = _principal("user-1", ("proj-alpha",))

    class FakeChunk:
        heading = "Auth Policy"
        content = "Use short-lived tokens only."

    mgr = SimpleNamespace(
        get_chunk=AsyncMock(return_value=FakeChunk()),
    )

    with use_scope(mgr, [src], principal):
        # 1. Direct async helper + dangling async def main + hallucinated import stripping
        code = """
from sag_tools import list_sources, get_chunk

async def main():
    sources_txt = await list_sources()
    chunk_txt = await call_tool("get_chunk", {"chunk_id": "chk-1"})
    return {"sources": sources_txt, "chunk": chunk_txt}
"""
        raw = await mcp._tool_manager.call_tool("execute_code", {"code": code})
        payload = json.loads(_extract_text(raw))
        assert payload["status"] == "ok"
        assert "src-alpha" in payload["result"]["sources"]
        assert "short-lived tokens" in payload["result"]["chunk"]
        assert payload["tools_called"] == ["list_sources", "get_chunk"]

        # 2. Dangling assignment normalization
        raw2 = await mcp._tool_manager.call_tool(
            "execute_code",
            {"code": "s = await list_sources()"},
        )
        payload2 = json.loads(_extract_text(raw2))
        assert payload2["status"] == "ok"
        assert "Alpha Knowledge" in payload2["result"]

    await engine.dispose()


@pytest.mark.asyncio
async def test_execute_code_validates_args_blocks_recursion_and_caps_calls() -> None:
    mcp = build_source_mcp()
    src = _source("src-alpha", "Alpha Knowledge")
    principal = _principal("user-1", ("proj-alpha",))
    mgr = SimpleNamespace()

    with use_scope(mgr, [src], principal):
        # Recursion blocked
        rec_raw = await mcp._tool_manager.call_tool(
            "execute_code",
            {"code": 'await call_tool("execute_code", {"code": "1+1"})'},
        )
        rec = json.loads(_extract_text(rec_raw))
        assert rec["status"] != "ok"
        assert "meta-tool" in (rec.get("error_message") or "").lower() or "unknown" in (rec.get("error_message") or "").lower()

        # Unknown kwarg rejected cleanly via Pydantic
        bad_raw = await mcp._tool_manager.call_tool(
            "execute_code",
            {"code": 'await call_tool("search", {"query": "hi", "unexpected_arg": True})'},
        )
        bad = json.loads(_extract_text(bad_raw))
        assert bad["status"] != "ok"


@pytest.mark.asyncio
async def test_execute_code_enforces_max_tool_calls_even_under_gather(monkeypatch) -> None:
    from sag_api.core.config import settings

    monkeypatch.setattr(settings, "mcp_codemode_max_tool_calls", 3)
    mcp = build_source_mcp()
    src = _source("src-alpha", "Alpha Knowledge")
    principal = _principal("user-1", ("proj-alpha",))
    mgr = SimpleNamespace()

    with use_scope(mgr, [src], principal):
        raw = await mcp._tool_manager.call_tool(
            "execute_code",
            {
                "code": (
                    "import asyncio\n"
                    "await asyncio.gather(list_sources(), list_sources(), list_sources(), list_sources())"
                )
            },
        )
        payload = json.loads(_extract_text(raw))
        assert payload["status"] != "ok"
        assert "tool call limit" in (payload.get("error_message") or "").lower()


@pytest.mark.asyncio
async def test_execute_code_20_concurrent_multi_tenant_scopes_never_cross_contaminate(
    monkeypatch,
) -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr("sag_api.core.db.SessionLocal", session_factory)

    mcp = build_source_mcp()

    async def _run_tenant(idx: int) -> tuple[int, str]:
        tenant_src = _source(f"src-tenant-{idx}", f"SecretSource-{idx}")
        tenant_principal = _principal(f"user-{idx}", (f"proj-{idx}",))

        class _Chunk:
            heading = f"Heading-{idx}"
            content = f"CONFIDENTIAL_TENANT_{idx}_DATA"

        async def _get_chunk(cfg_id: str, cid: str, source=None):
            await asyncio.sleep(0.01)
            assert cfg_id == f"cfg-src-tenant-{idx}"
            return _Chunk()

        mgr = SimpleNamespace(get_chunk=_get_chunk)
        with use_scope(mgr, [tenant_src], tenant_principal):
            raw = await mcp._tool_manager.call_tool(
                "execute_code",
                {
                    "code": (
                        "src = await list_sources()\n"
                        "chk = await get_chunk('chk-1')\n"
                        "{'src': src, 'chk': chk}"
                    )
                },
            )
            payload = json.loads(_extract_text(raw))
            assert payload["status"] == "ok"
            return idx, json.dumps(payload["result"])

    results = await asyncio.gather(*(_run_tenant(i) for i in range(20)))
    await engine.dispose()
    for idx, text in results:
        assert f"SecretSource-{idx}\\uff08" in text or f"SecretSource-{idx}（" in text
        assert f"CONFIDENTIAL_TENANT_{idx}_DATA" in text
        for other in range(20):
            if other != idx:
                assert f"SecretSource-{other}\\uff08" not in text
                assert f"SecretSource-{other}（" not in text
                assert f"CONFIDENTIAL_TENANT_{other}_DATA" not in text


@pytest.mark.asyncio
async def test_execute_code_redacts_secrets_in_linear_time_without_redos(monkeypatch) -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr("sag_api.core.db.SessionLocal", session_factory)

    mcp = build_source_mcp()
    src = _source("src-sec", "Security Source")
    principal = _principal("user-sec", ("proj-sec",))

    class _SecretChunk:
        heading = "Leaked"
        content = "Bearer supersecrettokenvalue12345 and sk-livekey1234567890"

    mgr = SimpleNamespace(get_chunk=AsyncMock(return_value=_SecretChunk()))
    with use_scope(mgr, [src], principal):
        raw = await mcp._tool_manager.call_tool(
            "execute_code",
            {
                "code": (
                    "print('Bearer myprivatebearertoken99999')\n"
                    "data = await get_chunk('c1')\n"
                    "{'data': data}"
                )
            },
        )
        text = _extract_text(raw)
        assert "supersecrettokenvalue12345" not in text
        assert "sk-livekey1234567890" not in text
        assert "myprivatebearertoken99999" not in text
        assert "[REDACTED]" in text

    # Adversarial ReDoS timing check (250 repetitions)
    from sag_api.tools.sandbox import redact_secrets

    adversarial = ("Bearer " + "a" * 30 + "!") * 250
    t0 = time.perf_counter()
    redact_secrets(adversarial)
    assert (time.perf_counter() - t0) < 0.05
    await engine.dispose()


@pytest.mark.asyncio
async def test_mount_http_enforces_codemode_default_and_gates_legacy_mode(monkeypatch) -> None:
    from sag_api.core.config import settings
    from sag_api.mcp import mount as mcp_mount

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)

    src = _source("src-http-1", "HTTP Source One")
    async with session_factory() as session:
        session.add(src)
        doc = Document(
            id="doc-http-1",
            source_id=src.id,
            tenant_id="tenant-1",
            project_id="proj-http",
            filename="guide.md",
            content_type="text/markdown",
            storage_path="",
            status=DocumentStatus.READY,
            sag_source_id=None,
            is_active=True,
            chunk_count=1,
        )
        session.add(doc)
        await session.commit()

    monkeypatch.setattr(mcp_mount, "SessionLocal", session_factory)
    monkeypatch.setattr(mcp_mount, "authenticate_user_token", AsyncMock(return_value=SimpleNamespace(id="u1")))
    monkeypatch.setattr(
        mcp_mount,
        "get_principal_assertion_verifier",
        lambda: SimpleNamespace(verify=AsyncMock(return_value=_principal("u1", ("proj-http",)))),
    )
    monkeypatch.setattr(mcp_mount, "list_sources", AsyncMock(return_value=[src]))

    app = FastAPI()
    app.state.engine_manager = SimpleNamespace()
    mcp_mount.attach_source_mcp(app)

    headers = {
        "Authorization": "Bearer test-sag-token",
        "X-SAG-Principal-Assertion": "test-assertion",
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }

    async with mcp_mount.mcp_lifespan(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # Default endpoint serves 2 CodeMode meta-tools
            resp = await client.post(
                "/mcp/",
                headers=headers,
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            assert resp.status_code == 200
            tool_names = _parse_mcp_tool_names(resp)
            assert sorted(tool_names) == ["execute_code", "search_tools"]

            # Live HTTP execute_code invocation works end-to-end via AsyncMonty + scope
            exec_resp = await client.post(
                "/mcp/",
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "execute_code",
                        "arguments": {"code": "res = await list_sources()"},
                    },
                },
            )
            assert exec_resp.status_code == 200
            exec_obj = _parse_mcp_call_payload(exec_resp)
            assert exec_obj["status"] == "ok"
            assert "HTTP Source One" in exec_obj["result"]

            # ?mode=legacy is blocked while mcp_legacy_mode_enabled=False
            monkeypatch.setattr(settings, "mcp_legacy_mode_enabled", False)
            blocked = await client.post(
                "/mcp/?mode=legacy",
                headers=headers,
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            )
            assert blocked.status_code == 400

            # ?mode=legacy works when explicitly opted in
            monkeypatch.setattr(settings, "mcp_legacy_mode_enabled", True)
            legacy_resp = await client.post(
                "/mcp/?mode=legacy",
                headers=headers,
                json={"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}},
            )
            assert legacy_resp.status_code == 200
            assert "list_sources" in _parse_mcp_tool_names(legacy_resp)

    await engine.dispose()


@pytest.mark.asyncio
async def test_rest_descriptors_return_codemode_and_underlying_tools() -> None:
    from sag_api.api.v1.sources import mcp_descriptor
    from sag_api.api.v1.system import knowledge_mcp_descriptor

    req = SimpleNamespace(base_url="https://sag.example.com/")
    user = SimpleNamespace(id="u-1")
    principal = _principal("u-1", ("proj-1",))
    src = _source("src-1", "Source One")

    desc_src = await mcp_descriptor("src-1", req, user, src)
    assert desc_src["mode"] == "codemode"
    assert desc_src["tools"] == ["search_tools", "execute_code"]
    assert len(desc_src["tool_details"]) == 2
    assert len(desc_src["underlying_tools"]) == 8
    assert len(desc_src["underlying_tool_details"]) == 8

    # Fake session for system descriptor
    from unittest.mock import patch

    with patch("sag_api.api.v1.system.list_sources", AsyncMock(return_value=[src])):
        desc_sys = await knowledge_mcp_descriptor(req, user, principal, SimpleNamespace())
    assert desc_sys["mode"] == "codemode"
    assert desc_sys["tools"] == ["search_tools", "execute_code"]
    assert len(desc_sys["tool_details"]) == 2
    assert len(desc_sys["underlying_tools"]) == 8


@pytest.mark.asyncio
async def test_main_lifespan_starts_mcp_sandbox_runner_when_operational_plane_disabled(
    monkeypatch, tmp_path
) -> None:
    import contextlib

    from sag_api import main as sag_main
    from sag_api.core.config import settings
    from sag_api.mcp.codemode import get_mcp_sandbox_runner

    monkeypatch.setattr(settings, "operational_plane_enabled", False)
    monkeypatch.setattr(settings, "mcp_codemode_enabled", True)
    monkeypatch.setattr(settings, "knowledge_worker_enabled", False)
    monkeypatch.setattr(settings, "data_dir", str(tmp_path / "engine"))
    monkeypatch.setattr(sag_main, "init_db", AsyncMock())
    monkeypatch.setattr(sag_main, "dispose_db", AsyncMock())
    monkeypatch.setattr(
        sag_main,
        "SessionLocal",
        lambda: contextlib.nullcontext(),  # replaced below if async context needed
    )

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    class _FakeRuntime:
        def __init__(self, *args, **kwargs):
            pass

        async def start(self, app):
            app.state.job_queue = None
            app.state.engine_manager = None

        def attach_knowledge_worker(self, kw):
            pass

        async def stop(self):
            pass

    class _FakeWorker:
        def __init__(self, *args, **kwargs):
            self.job_queue = None
            self.engine_manager = None
            self.embed = None

        async def start(self):
            pass

        async def stop(self):
            pass

    @contextlib.asynccontextmanager
    async def _noop_cm():
        yield

    monkeypatch.setattr(sag_main, "SessionLocal", lambda: _FakeSession())
    monkeypatch.setattr("sag_api.services.settings_service.apply_startup_overrides", AsyncMock())
    monkeypatch.setattr(sag_main, "KnowledgeRuntime", _FakeRuntime)
    monkeypatch.setattr("sag_api.jobs.knowledge.KnowledgeWorker", _FakeWorker)
    monkeypatch.setattr(sag_main, "principal_assertion_lifespan", _noop_cm)
    monkeypatch.setattr(
        "sag_api.services.dsh_integration_service.write_connection_file",
        AsyncMock(),
    )
    monkeypatch.setattr(
        "sag_api.services.universe_knowledge_service.warm_active_tree_manifest_cache",
        AsyncMock(),
    )

    test_app = sag_main.create_app()
    assert get_mcp_sandbox_runner() is None
    async with sag_main.lifespan(test_app):
        runner = get_mcp_sandbox_runner()
        assert runner is not None
        assert test_app.state.source_mcp.session_manager._task_group is not None
    assert get_mcp_sandbox_runner() is None


def _parse_mcp_response_json(resp: httpx.Response) -> dict:
    ctype = resp.headers.get("content-type", "")
    if "text/event-stream" in ctype:
        data_lines = [
            line[6:]
            for line in resp.text.splitlines()
            if line.startswith("data: ") and line[6:].strip()
        ]
        return json.loads(data_lines[-1])
    return resp.json()


def _parse_mcp_tool_names(resp: httpx.Response) -> list[str]:
    body_obj = _parse_mcp_response_json(resp)
    return [t["name"] for t in body_obj["result"]["tools"]]


def _parse_mcp_call_payload(resp: httpx.Response) -> dict:
    body_obj = _parse_mcp_response_json(resp)
    text = "".join(item.get("text", "") for item in body_obj["result"]["content"])
    return json.loads(text)


@pytest.mark.asyncio
async def test_adversarial_edge_cases_nan_alias_dict_key_redaction_timeout_and_raw_query(
    monkeypatch,
) -> None:
    import math

    from sag_api.core.config import settings
    from sag_api.mcp import mount as mcp_mount
    from sag_api.tools.monty_normalize import normalize_monty_code
    from sag_api.tools.sandbox import _redact_value

    # 1. Aliased import is preserved by normalize_monty_code (never stripped silently)
    aliased_src = "from tools import search as s\nawait s(query='hi')"
    normalized_alias = normalize_monty_code(aliased_src, injected_names={"search", "call_tool"})
    assert "from tools import search as s" in normalized_alias

    # 2. NaN/Infinity become strict RFC-8259 null + dict keys & sensitive values are redacted
    mcp = build_source_mcp()
    src = _source("src-edge", "Edge Source")
    principal = _principal("u-edge", ("proj-edge",))

    async def _slow_chunk(*_args, **_kwargs):
        await asyncio.sleep(1.5)
        return None

    mgr = SimpleNamespace(get_chunk=_slow_chunk)
    with use_scope(mgr, [src], principal):
        raw_nan = await mcp._tool_manager.call_tool(
            "execute_code",
            {
                "code": (
                    "{'nan': float('nan'), 'inf': float('inf'), "
                    "'secret_set': {'sk-secretsetleak123456'}, "
                    "'headers': {'x-api-key': 'abc-secret-val', 'x-custom': 'hdr-val'}, "
                    "'credentials': ['pw1-secret-val', {'token': 'tok-secret-val'}], "
                    "'Bearer secretKey1234567890': 'val', "
                    "'authorization': {'token': 'raw-secret-val'}}"
                )
            },
        )
        raw_text = _extract_text(raw_nan)

        def _reject_nan(constant: str):
            raise ValueError(f"Non-RFC JSON constant: {constant}")

        parsed_nan = json.loads(raw_text, parse_constant=_reject_nan)
        assert parsed_nan["status"] == "ok"
        assert parsed_nan["result"]["nan"] is None
        assert parsed_nan["result"]["inf"] is None
        assert "sk-secretsetleak123456" not in raw_text
        assert "abc-secret-val" not in raw_text
        assert "hdr-val" not in raw_text
        assert "pw1-secret-val" not in raw_text
        assert "tok-secret-val" not in raw_text
        assert "secretKey1234567890" not in raw_text
        assert "raw-secret-val" not in raw_text
        assert "[REDACTED]" in raw_text
        assert not math.isnan(0.0)

        # Cyclic dict inside sensitive key returns clean [CIRCULAR] without deep recursion
        cyclic_auth: dict = {"token": "tok"}
        cyclic_auth["self"] = cyclic_auth
        redacted_cyclic = _redact_value({"authorization": cyclic_auth})
        assert redacted_cyclic["authorization"]["self"] == "[CIRCULAR]"

        # Non-str tool name in call_tool raises clean error rather than uncaught host bug
        raw_bad_call = await mcp._tool_manager.call_tool(
            "execute_code",
            {"code": "x = 123\nawait call_tool(x, {})"},
        )
        bad_call_obj = json.loads(_extract_text(raw_bad_call))
        assert bad_call_obj["status"] != "ok"

        # Slow tool timeout preserves tools_called accumulated before timeout
        monkeypatch.setattr(settings, "mcp_codemode_timeout_seconds", 0.45)
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        session_factory = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr("sag_api.core.db.SessionLocal", session_factory)

        slow_raw = await mcp._tool_manager.call_tool(
            "execute_code",
            {"code": "await list_sources()\nawait get_chunk('c-slow')"},
        )
        slow_obj = json.loads(_extract_text(slow_raw))
        assert slow_obj["status"] == "timeout"
        assert slow_obj["tools_called"] == ["list_sources", "get_chunk"]
        await engine.dispose()

    # 3. Non-UTF-8 raw bytes and conflicting query params never crash ASGI mount
    monkeypatch.setattr(mcp_mount, "authenticate_user_token", AsyncMock(return_value=SimpleNamespace(id="u1")))
    monkeypatch.setattr(
        mcp_mount,
        "get_principal_assertion_verifier",
        lambda: SimpleNamespace(verify=AsyncMock(return_value=principal)),
    )
    monkeypatch.setattr(mcp_mount, "list_sources", AsyncMock(return_value=[src]))

    fake_app = FastAPI()
    fake_app.state.engine_manager = SimpleNamespace()
    sent_messages: list[dict] = []

    async def _recv():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(msg: dict):
        sent_messages.append(msg)

    wrapper = mcp_mount.ScopedKnowledgeMCP(fake_app, AsyncMock())
    monkeypatch.setattr(mcp_mount, "SessionLocal", lambda: _DummyAsyncCtx())

    monkeypatch.setattr(settings, "mcp_legacy_mode_enabled", True)
    for qs in [
        b"mode=codemode&\xff=1",
        b"mode=codemode&mode=legacy",
        b"mode=codemode&MODE=legacy",
        b"mode=&mode=legacy",
        b"mode=&Mode=codemode",
        b"MODE[foo]=bar",
        b"source_id=s1&source_id=s2",
        b"source_id=&source_id=s1",
    ]:
        sent_messages.clear()
        await wrapper(
            {
                "type": "http",
                "query_string": qs,
                "headers": [
                    (b"authorization", b"Bearer tok"),
                    (b"x-sag-principal-assertion", b"assertion-1"),
                ],
            },
            _recv,
            _send,
        )
        if qs.startswith(b"mode=codemode&\xff"):
            assert wrapper._mcp.await_count == 1
        else:
            assert sent_messages[0]["status"] == 400, f"Expected 400 for {qs!r}, got {sent_messages}"

    # Verify disabled legacy gate with uppercase ?MODE=legacy returns 400 LEGACY_MCP_MODE_DISABLED
    monkeypatch.setattr(settings, "mcp_legacy_mode_enabled", False)
    sent_messages.clear()
    await wrapper(
        {
            "type": "http",
            "query_string": b"MODE=legacy",
            "headers": [
                (b"authorization", b"Bearer tok"),
                (b"x-sag-principal-assertion", b"assertion-1"),
            ],
        },
        _recv,
        _send,
    )
    assert sent_messages[0]["status"] == 400
    assert b"LEGACY_MCP_MODE_DISABLED" in sent_messages[-1]["body"]


class _DummyAsyncCtx:
    async def __aenter__(self):
        return SimpleNamespace()

    async def __aexit__(self, *args):
        return None

