"""sag-api 应用入口。"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from sag_api import __version__
from sag_api.api.v1 import api_router
from sag_api.api.v1.dm_assistant import DM_ASSISTANT_ANSWER_PATH, DmAssistantGuardMiddleware
from sag_api.branding import PRODUCT_NAME
from sag_api.core.config import _INSECURE_SECRETS, settings
from sag_api.core.db import SessionLocal, dispose_db, init_db
from sag_api.core.error_taxonomy import ErrorCode, ErrorLayer, ErrorStage
from sag_api.core.errors import ApiError
from sag_api.core.logging import RequestContextMiddleware, configure_logging, get_logger
from sag_api.core.principal_assertion import principal_assertion_lifespan
from sag_api.runtime import KnowledgeRuntime

log = get_logger("app")


async def _drain_warm_manifest_task(warm_task: asyncio.Task[Any]) -> None:
    try:
        await warm_task
    except asyncio.CancelledError:
        pass
    except Exception as exc:  # noqa: BLE001
        log.debug("Warm manifest cache task ended on shutdown: %s", type(exc).__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging("DEBUG" if settings.debug else "INFO")
    stripped_secret = (settings.secret_key or "").strip()
    if settings.environment == "prod" and (
        not stripped_secret or len(stripped_secret) < 32 or stripped_secret in _INSECURE_SECRETS
    ):
        raise RuntimeError(
            "生产环境禁止使用默认 SAG_SECRET_KEY。请设置强随机值（≥32 字节），例如：openssl rand -hex 32"
        )
    os.makedirs(settings.data_dir, exist_ok=True)
    os.makedirs(settings.upload_dir, exist_ok=True)

    await init_db()

    # 把 DB 里保存的模型配置覆盖到 settings 单例（在构建 LLM/引擎之前）
    from sag_api.services.settings_service import apply_startup_overrides

    await apply_startup_overrides(SessionLocal)

    try:
        from sag_api.services.dsh_integration_service import write_connection_file

        async with SessionLocal() as session:
            await write_connection_file(session)
    except OSError as error:
        log.warning("DSH 本机连接文件刷新失败：%s", error)

    runtime = KnowledgeRuntime(settings, SessionLocal, active_path=Path(settings.data_dir))
    from sag_api.jobs.knowledge import KnowledgeWorker
    from sag_api.tools.operational_catalog import (
        OperationalCatalogCache,
        set_operational_catalog_cache,
    )
    from sag_api.tools.operational_ipc import OperationalIpcClient, set_operational_ipc_client
    from sag_api.tools.sandbox import SandboxRunner, set_sandbox_runner

    knowledge_worker = KnowledgeWorker(SessionLocal, settings)
    sandbox_runner: SandboxRunner | None = None
    mcp_sandbox_runner: SandboxRunner | None = None
    operational_ipc: OperationalIpcClient | None = None

    if settings.operational_plane_enabled:
        sandbox_runner = SandboxRunner()
        operational_ipc = OperationalIpcClient()
        set_sandbox_runner(sandbox_runner)
        set_operational_ipc_client(operational_ipc)
        set_operational_catalog_cache(OperationalCatalogCache(operational_ipc))

    from sag_api.mcp.codemode import set_mcp_sandbox_runner
    from sag_api.mcp.mount import mcp_lifespan

    if settings.mcp_codemode_enabled:
        mcp_sandbox_runner = SandboxRunner(
            max_memory_mb=settings.mcp_codemode_max_memory_mb,
            max_output_bytes=settings.mcp_codemode_max_output_bytes,
            max_feed_seconds=min(float(settings.mcp_codemode_timeout_seconds), 5.0),
            request_timeout_seconds=settings.mcp_codemode_timeout_seconds,
        )
        set_mcp_sandbox_runner(mcp_sandbox_runner, loop=asyncio.get_running_loop())

    try:
        async with principal_assertion_lifespan(), mcp_lifespan(app):
            if sandbox_runner is not None:
                await sandbox_runner.start()
            if mcp_sandbox_runner is not None:
                await mcp_sandbox_runner.start()
            await runtime.start(app)
            knowledge_worker.job_queue = app.state.job_queue
            knowledge_worker.engine_manager = getattr(app.state, "engine_manager", None)
            app.state.knowledge_worker = knowledge_worker
            runtime.attach_knowledge_worker(knowledge_worker)
            if knowledge_worker.engine_manager is not None and knowledge_worker.embed is None:
                try:
                    await knowledge_worker.engine_manager.get_sag_embedding()
                except Exception as error:  # noqa: BLE001
                    log.warning("Failed to warm knowledge worker embedder: %s", error)
            if settings.knowledge_worker_enabled:
                await knowledge_worker.start()
            from sag_api.services.universe_knowledge_service import warm_active_tree_manifest_cache

            warm_task = asyncio.create_task(
                warm_active_tree_manifest_cache(SessionLocal),
                name="sag-warm-universe-manifest",
            )
            try:
                yield
            finally:
                if not warm_task.done():
                    warm_task.cancel()
                await _drain_warm_manifest_task(warm_task)
    finally:
        from sag_api.core.http_client import close_pooled_http_clients

        failures: list[BaseException] = []
        cleanups: list[Any] = [
            knowledge_worker.stop,
            runtime.stop,
            close_pooled_http_clients,
            dispose_db,
        ]
        if operational_ipc is not None:
            cleanups.append(operational_ipc.close)
        if sandbox_runner is not None:
            cleanups.append(sandbox_runner.close)
        if mcp_sandbox_runner is not None:
            cleanups.append(mcp_sandbox_runner.close)
        for cleanup in cleanups:
            try:
                await cleanup()
            except BaseException as error:
                failures.append(error)
        set_operational_catalog_cache(None)
        set_operational_ipc_client(None)
        set_sandbox_runner(None)
        set_mcp_sandbox_runner(None)
        if failures:
            raise BaseExceptionGroup("application shutdown failed", failures)


def create_app() -> FastAPI:
    app = FastAPI(
        title=f"{PRODUCT_NAME} API",
        version=__version__,
        summary="Open-source Knowledge Platform · From Sources to Knowledge Q&A",
        lifespan=lifespan,
    )

    cors_kwargs: dict = {
        "allow_origins": settings.cors_origins,
        "allow_credentials": True,
        "allow_methods": ["*"],
        "allow_headers": ["*"],
        "expose_headers": ["X-Request-Id"],
    }
    # 开发环境放行局域网前端（如 http://192.168.x.x:3000），避免本机 IP 访问时 CORS 拦截
    if settings.environment == "dev":
        cors_kwargs["allow_origin_regex"] = (
            r"https?://("
            r"localhost|"
            r"127\.0\.0\.1|"
            r"192\.168\.\d{1,3}\.\d{1,3}|"
            r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
            r"172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
            r")(:\d+)?"
        )
    app.add_middleware(DmAssistantGuardMiddleware)
    app.add_middleware(CORSMiddleware, **cors_kwargs)
    # 请求追踪（放在 CORS 之后添加 → 更外层执行，最先分配 request_id）
    app.add_middleware(RequestContextMiddleware)

    @app.exception_handler(ApiError)
    async def _handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_envelope(request_id=request_id),
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        if request.url.path.rstrip("/") != DM_ASSISTANT_ANSWER_PATH:
            return await request_validation_exception_handler(request, exc)

        request_id = getattr(request.state, "request_id", None)
        fields: list[dict[str, object]] = []
        for err in exc.errors()[:20]:
            raw_loc = err.get("loc", ())
            loc = [part if isinstance(part, (str, int)) else str(part) for part in raw_loc]
            err_type = str(err.get("type") or "validation_error")
            raw_msg = str(err.get("msg") or "Invalid request field")
            msg = raw_msg if len(raw_msg) <= 200 else raw_msg[:199].rstrip() + "…"
            fields.append({"loc": loc, "type": err_type, "msg": msg})
        error: dict[str, object] = {
            "code": ErrorCode.VALIDATION_ERROR,
            "message": "Request validation failed",
            "layer": ErrorLayer.API.value,
            "stage": ErrorStage.UNKNOWN.value,
            "retryable": False,
            "fields": fields,
        }
        if request_id:
            error["request_id"] = request_id
        return JSONResponse(
            status_code=422,
            content={"error": error},
            headers={"Cache-Control": "no-store"},
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.exception("未处理异常：%s", exc)
        request_id = getattr(request.state, "request_id", None)
        error: dict[str, object] = {
            "code": ErrorCode.INTERNAL_ERROR,
            "message": "服务器内部错误",
            "layer": ErrorLayer.API.value,
            "stage": ErrorStage.UNKNOWN.value,
            "retryable": False,
        }
        if request_id:
            error["request_id"] = request_id
        return JSONResponse(status_code=500, content={"error": error})

    app.include_router(api_router)

    # 信源即 MCP：挂载 Streamable-HTTP 端点（失败不阻断应用启动）
    try:
        from sag_api.mcp.mount import attach_source_mcp

        app.state.source_mcp = attach_source_mcp(app)
    except Exception as e:  # noqa: BLE001
        app.state.source_mcp = None
        log.warning("MCP 端点挂载失败：%s", e)

    @app.get("/", tags=["system"])
    async def root() -> dict:
        return {"name": PRODUCT_NAME, "version": __version__, "docs": "/docs"}

    return app


app = create_app()
