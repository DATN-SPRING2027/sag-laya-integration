"""把 scoped MCP endpoint 挂载进 FastAPI 主应用（无需额外端口）。

/mcp 路径同时承载全知识库和单信源视图，作用域完全由已验证的主体断言决定；
可选 `?source_id=…` 只能收窄主体可见范围。
"""

from __future__ import annotations

import contextlib
from urllib.parse import parse_qs

from fastapi import FastAPI
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from sag_api.core.config import settings
from sag_api.core.db import SessionLocal
from sag_api.core.deps import authenticate_user_token
from sag_api.core.errors import ApiError
from sag_api.core.logging import get_logger
from sag_api.core.principal_assertion import get_principal_assertion_verifier
from sag_api.mcp.server import build_source_mcp, use_scope
from sag_api.services.source_service import get_authorized_source, list_sources

log = get_logger("mcp.http")


async def _send_json(send, status: int, body: dict) -> None:
    import json

    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"content-length", str(len(raw)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": raw})


def _bearer(scope) -> str | None:
    for name, value in scope.get("headers") or []:
        if name == b"authorization":
            raw = value.decode("latin-1")
            return raw[7:].strip() if raw.lower().startswith("bearer ") else raw.strip()
    return None


class ScopedKnowledgeMCP:
    """ASGI 包装：鉴权并注入全库或单信源作用域，再委托给 MCP 应用。"""

    def __init__(self, parent_app: FastAPI, mcp_asgi, legacy_mcp_asgi=None) -> None:
        self._parent = parent_app
        self._mcp = mcp_asgi
        self._legacy_mcp = legacy_mcp_asgi

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            await self._mcp(scope, receive, send)
            return
        if scope["type"] != "http":
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return

        params = parse_qs(
            (scope.get("query_string") or b"").decode("utf-8", errors="replace"),
            keep_blank_values=True,
        )
        raw_source_entries = [
            item.strip()
            for key, vals in params.items()
            if key.lower() == "source_id"
            for item in vals
        ]
        raw_mode_entries = [
            item.strip().lower()
            for key, vals in params.items()
            if key.lower() == "mode"
            for item in vals
        ]
        has_bracketed_source = any(
            key.lower().startswith("source_id[") for key in params
        )
        has_bracketed_mode = any(
            key.lower().startswith("mode[") for key in params
        )
        has_conflicting_source = has_bracketed_source or len(raw_source_entries) > 1
        has_conflicting_mode = has_bracketed_mode or len(raw_mode_entries) > 1
        source_id = raw_source_entries[0] if len(raw_source_entries) == 1 else ""
        mode_param = raw_mode_entries[0] if len(raw_mode_entries) == 1 else ""

        token = _bearer(scope)
        if not token:
            await _send_json(send, 401, {"error": "缺少认证令牌"})
            return
        assertions = [
            value.decode("latin-1")
            for name, value in (scope.get("headers") or [])
            if name == b"x-sag-principal-assertion"
        ]
        if len(assertions) != 1 or not assertions[0]:
            await _send_json(send, 401, {"error": "缺少授权主体断言"})
            return
        try:
            principal = await get_principal_assertion_verifier().verify(assertions[0])
        except ApiError as error:
            await _send_json(send, error.status_code, {"error": error.code})
            return
        async with SessionLocal() as session:
            if await authenticate_user_token(session, token) is None:
                await _send_json(send, 401, {"error": "令牌无效或已过期"})
                return
            if has_conflicting_source:
                await _send_json(send, 400, {"error": "CONFLICTING_SOURCE_ID"})
                return
            if has_conflicting_mode or mode_param not in ("", "codemode", "legacy"):
                await _send_json(send, 400, {"error": "INVALID_MCP_MODE"})
                return
            try:
                if source_id:
                    source = await get_authorized_source(session, principal=principal, source_id=source_id)
                    sources = (source,) if source is not None else ()
                else:
                    sources = tuple(await list_sources(session, principal=principal))
            except ApiError as error:
                await _send_json(send, error.status_code, {"error": error.code})
                return
        if source_id and not sources:
            await _send_json(send, 404, {"error": "信源不存在或不可访问"})
            return

        if mode_param == "legacy":
            if not settings.mcp_legacy_mode_enabled or self._legacy_mcp is None:
                await _send_json(send, 400, {"error": "LEGACY_MCP_MODE_DISABLED"})
                return
            target_asgi = self._legacy_mcp
        elif mode_param == "codemode":
            if not settings.mcp_codemode_enabled:
                await _send_json(send, 400, {"error": "CODEMODE_MCP_DISABLED"})
                return
            target_asgi = self._mcp
        elif settings.mcp_codemode_enabled:
            target_asgi = self._mcp
        elif settings.mcp_legacy_mode_enabled and self._legacy_mcp is not None:
            target_asgi = self._legacy_mcp
        else:
            await _send_json(send, 503, {"error": "MCP_TRANSPORT_DISABLED"})
            return

        engine_manager = self._parent.state.engine_manager
        with use_scope(engine_manager, sources, principal):
            await target_asgi(scope, receive, send)


def attach_source_mcp(app: FastAPI) -> FastMCP:
    """构造 HTTP 版知识库 MCP（默认 CodeMode，可选受控 legacy）并挂到 `/mcp`。"""
    sec = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    mcp = build_source_mcp(
        stateless_http=True,
        transport_security=sec,
        mode="codemode",
    )
    mcp.settings.streamable_http_path = "/"
    mcp_asgi = mcp.streamable_http_app()

    legacy_mcp = build_source_mcp(
        stateless_http=True,
        transport_security=sec,
        mode="legacy",
    )
    legacy_mcp.settings.streamable_http_path = "/"
    legacy_mcp_asgi = legacy_mcp.streamable_http_app()

    app.state.source_mcp = mcp
    app.state.source_mcp_legacy = legacy_mcp
    app.mount("/mcp", ScopedKnowledgeMCP(app, mcp_asgi, legacy_mcp_asgi))
    return mcp


@contextlib.asynccontextmanager
async def mcp_lifespan(app: FastAPI):
    """Run FastMCP StreamableHTTPSessionManager task groups for attached MCP servers."""
    async with contextlib.AsyncExitStack() as stack:
        for attr in ("source_mcp", "source_mcp_legacy"):
            server = getattr(app.state, attr, None)
            if server is not None:
                await stack.enter_async_context(server.session_manager.run())
        yield
