"""应用配置（pydantic-settings）。

所有配置项均可通过环境变量 `SAG_*` 或 `.env` 覆盖。设计上区分三类后端：

- **sag 元数据库**（用户 / 信源 / 文档 / 会话）：`database_url`
- **zleap-sag 存储**（分块 / 向量 / 事件图谱）：`sag_*` + `data_dir`
- **LLM / embedding**（抽取与答案生成）：`llm_*` / `embedding_*`
- **文档解析**（PDF / Office 等转 Markdown）：`document_parser` / `mineru_*`

默认配置：PostgreSQL 元数据 + Qdrant 向量存储。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AliasChoices, Field, PrivateAttr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from sag_api.core.model_providers import ModelProviderId, get_model_provider
from sag_api.enums import SearchStrategy, normalize_search_strategy

_DEFAULT_LLM_PROVIDER = get_model_provider("openai")
FIXED_SEARCH_TOP_K = 5
_INSECURE_SECRETS = frozenset(
    {
        "dev-insecure-secret-change-me-in-production-0123456789",
        "dev-secret-change-me-at-least-32-bytes",
        "please-change-this-in-production-0123456789",
        "dev-secret-change-me",
    }
)
_LEGACY_DECISION_PROVIDERS = frozenset({"laya", "openrouter"})
_LEGACY_DECISION_MODELS = frozenset({"typesafe/jev-1.14"})
_MIGRATED_DECISION_PROVIDER = "siliconflow"
_MIGRATED_DECISION_MODEL = "Kev-4b"


def migrate_legacy_decision_config(data: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize legacy laya/openrouter decision router fields in one canonical place."""
    migrated = dict(data)
    provider = migrated.get("decision_provider")
    normalized_provider = provider.strip().lower() if isinstance(provider, str) else provider
    if normalized_provider in _LEGACY_DECISION_PROVIDERS:
        migrated["decision_provider"] = _MIGRATED_DECISION_PROVIDER
    elif normalized_provider == "":
        migrated["decision_provider"] = "disabled"
    if normalized_provider in _LEGACY_DECISION_PROVIDERS or migrated.get("decision_model") in _LEGACY_DECISION_MODELS:
        migrated["decision_model"] = _MIGRATED_DECISION_MODEL
    return migrated


def _resolve_default_env_file() -> Path:
    """Resolve the repository dotenv without depending on the process cwd."""
    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        if (parent / "compose.yaml").is_file():
            return parent / ".env"
    # Installed/container builds receive configuration through process env.
    # Still allow a deployment-local dotenv in the working directory.
    return Path.cwd() / ".env"


_DEFAULT_ENV_FILE = _resolve_default_env_file()


class Settings(BaseSettings):
    _active_data_dir: str | None = PrivateAttr(default=None)

    model_config = SettingsConfigDict(
        env_prefix="SAG_",
        env_file=_DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── 应用 ────────────────────────────────────────────────────────────
    app_name: str = "sag"
    environment: Literal["dev", "prod"] = "dev"
    debug: bool = True
    rag_trace_log_enabled: bool = False
    secret_key: str = "dev-insecure-secret-change-me-in-production-0123456789"
    access_token_expire_minutes: int = 60 * 24 * 7  # 7 天
    continuum_session_expire_minutes: int = Field(default=5, ge=1, le=15)
    # Canonical shared Redis namespace for immediate principal revocation across BE + SAG (TB4).
    continuum_principal_revocation_prefix: str = "continuum:sag:principal_rev"
    # Fail-closed principal revocation enforcement (auto-enabled when SAG_REDIS_URL is set or environment == "prod").
    continuum_principal_revocation_required: bool = False
    # continuum delegates interactive sign-in to Continuum; local/password are standalone modes.
    auth_mode: Literal["local", "password", "continuum"] = "local"
    # Comma-separated SAG user IDs permitted to change deployment-wide model settings.
    model_config_operator_ids: str = ""
    # 业务展示时区；数据库与 API 时间戳始终使用 UTC。
    timezone: str = "Asia/Shanghai"
    # NoDecode 让逗号分隔值先进入下方 validator，避免 settings 源强制按 JSON 解码。
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["http://localhost:3002"])
    # 关闭后仅允许首个用户注册（部署引导），其余返回 403
    allow_registration: bool = True
    # Dify 外部知识库调用的专用服务密钥；未配置时兼容端点拒绝服务。
    dify_api_key: str | None = None
    # Continuum-signed assertion used only for evidence authorization. Missing
    # trust configuration keeps evidence APIs fail-closed instead of enabling
    # a local-user/global-search fallback.
    principal_assertion_issuer: str | None = None
    principal_assertion_audience: str = "sag-api"
    principal_assertion_jwks_url: str | None = None
    principal_assertion_max_lifetime_seconds: int = Field(default=120, ge=1, le=300)
    principal_assertion_clock_skew_seconds: int = Field(default=5, ge=0, le=30)
    principal_assertion_jwks_cache_ttl_seconds: int = Field(default=60, ge=1, le=60)
    principal_assertion_max_project_ids: int = Field(default=256, ge=1, le=4096)
    # Shared only between Continuum BE and this API for project-scoped BFF calls.
    bff_service_token: str | None = None
    # Optional dedicated internal service bearer key (must be explicit & non-empty).
    service_api_key: str | None = None
    # Optional JSON pricing override map for token_usage USD estimation.
    token_pricing_json: str | None = None
    # Optional stdio MCP source ID (legacy; stdio transport remains disabled).
    mcp_source_id: str | None = None
    # Operator opt-in for stdio MCP server bindings (default disabled for multi-tenant safety).
    allow_stdio_mcp: bool = False
    mcp_stdio_allowed_commands: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # External Knowledge MCP Server (Cloudflare CodeMode by default; ?mode=legacy opt-in only).
    mcp_codemode_enabled: bool = True
    mcp_legacy_mode_enabled: bool = False
    mcp_codemode_max_tool_calls: int = Field(default=30, ge=1, le=200)
    mcp_codemode_max_concurrent_global: int = Field(default=8, ge=1, le=64)
    mcp_codemode_max_concurrent_per_principal: int = Field(default=3, ge=1, le=16)
    mcp_codemode_max_output_bytes: int = Field(default=32_768, ge=1024, le=131_072)
    mcp_codemode_max_memory_mb: int = Field(default=32, ge=4, le=256)
    mcp_codemode_timeout_seconds: float = Field(default=20.0, ge=1.0, le=120.0)
    # Logging format: auto selects JSON in prod and human-readable text in dev.
    log_format: Literal["auto", "text", "json"] = "auto"
    # Desktop sidecar bind host/port.
    desktop_host: str = "127.0.0.1"
    desktop_port: int = Field(default=8000, ge=1, le=65535)
    # 供桌面端启动时写入本地 DSH 连接文件的公开地址与可选文件位置。
    dsh_public_url: str = "http://127.0.0.1:8000"
    dsh_connection_file: str | None = None
    dsh_local_discovery: bool = False
    dsh_local_discovery_bind_address: str = "127.0.0.1"
    # Dify 检索默认优先低延迟向量召回；可显式设为 multi 启用实体扩展与 LLM 精排。
    dify_search_strategy: SearchStrategy = "vector"

    # ── sag 元数据库 ───────────────────────────────────────────────────
    database_url: str = "postgresql+asyncpg://sag:sag@localhost:5432/sag"
    db_pool_size: int = Field(default=15, ge=1, le=100)
    db_max_overflow: int = Field(default=15, ge=0, le=100)
    db_pool_recycle_seconds: int = Field(default=1800, ge=60, le=86400)
    db_command_timeout_seconds: float = Field(default=30.0, ge=1.0, le=300.0)

    # ── 存储 ────────────────────────────────────────────────────────────
    data_dir: str = "./.data/engine"  # OCTX、上传文件和运行时状态
    upload_dir: str = "./.data/uploads"  # 上传原始文件落盘
    max_upload_mb: int = 25  # 单文件上传上限
    job_concurrency: int = 4  # 后台处理并发
    knowledge_worker_enabled: bool = True
    knowledge_graph_timeout_seconds: int = Field(default=300, ge=1)
    knowledge_foundation_timeout_seconds: float | None = Field(default=None, gt=0)
    knowledge_concurrency: int = Field(default=4, ge=1, le=16)
    knowledge_queue_capacity: int = Field(default=256, ge=1, le=10000)
    # Phase 5 runs FOUNDATION (deterministic E0/E1 + DenseGraph) exclusively; E2 LLM enrichment
    # was removed based on 81-file RetrievalCI A/B benchmark evidence (docs/adr-remove-e2-llm-enrichment.md).
    document_extract_concurrency: int = Field(default=6, ge=1, le=50)  # 单文档 chunk 抽取并发
    document_event_extraction_enabled: bool = False
    document_chunk_max_tokens: int = Field(default=1_000, ge=100, le=100_000)
    document_chunk_mode: Literal["standard", "heading_strict"] = "standard"
    document_extraction_profile: Literal["standard", "concise"] = "concise"
    document_concise_max_events_per_chunk: int = Field(default=3, ge=1, le=20)
    document_write_event_entity_vectors: bool = False
    document_event_entity_attempts: int = Field(default=2, ge=1, le=3)
    job_max_attempts: int = 3  # 可重试失败的最大尝试次数（含首次）
    engine_cache_size: int = 16  # 引擎槽 LRU 上限（超限逐出最久未用）
    engine_warmup_count: int = 4  # 启动时预热最近使用的信源引擎数
    # 允许上传的扩展名白名单（小写，含点）；空集合表示不限制
    allowed_upload_exts: set[str] = {
        ".md",
        ".markdown",
        ".txt",
        ".text",
        ".pdf",
        ".docx",
        ".doc",
        ".pptx",
        ".ppt",
        ".xls",
        ".xlsx",
        ".odt",
        ".ods",
        ".odp",
        ".rtf",
        ".csv",
        ".tsv",
        ".html",
        ".htm",
        ".json",
        ".yaml",
        ".yml",
        ".xml",
        ".drawio",
        ".sql",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".epub",
    }

    # ── OCTX 信源导入导出 ───────────────────────────────────────────────
    # 压缩包在一次性受限子进程中校验/打包；这些值是部署可调的硬上限，
    # 不能只依赖 OCTX SDK 默认值或请求层 Content-Length。
    octx_max_upload_mb: int = Field(default=2048, ge=1)
    octx_max_entries: int = Field(default=10_000, ge=1)
    octx_max_file_mb: int = Field(default=512, ge=1)
    octx_max_uncompressed_mb: int = Field(default=4096, ge=1)
    octx_max_compression_ratio: float = Field(default=100, gt=0)
    octx_max_jsonl_line_mb: int = Field(default=16, ge=1)
    octx_max_jsonl_records: int = Field(default=1_000_000, ge=1)
    octx_max_issues: int = Field(default=1000, ge=1)
    octx_worker_memory_mb: int = Field(default=2048, ge=128)
    octx_worker_timeout_seconds: int = Field(default=1800, ge=1)
    octx_transfer_ttl_hours: int = Field(default=24, ge=1)
    octx_rollback_retention_days: int = Field(default=7, ge=0)
    # OCTX 向量复用是可关闭的兼容加速层；关闭后沿用现有 Embedding 重建路径。
    octx_arrow_vector_reuse_enabled: bool = True
    octx_reused_vector_batch_size: int = Field(default=500, ge=50, le=2000)
    octx_vector_progress_interval_seconds: float = Field(default=1.0, ge=0.1, le=10.0)

    # ── zleap-sag 后端选择 ─────────────────────────────────────────────
    sag_vector_provider: Literal["es", "pgvector", "qdrant", "oceanbase"] = "qdrant"
    sag_relational_provider: Literal["sqlite", "postgres", "mysql", "oceanbase"] = "postgres"
    sag_language: Literal["en", "zh", "vi"] = "en"

    # PostgreSQL 元数据连接字段
    sag_pg_host: str = "localhost"
    sag_pg_port: int = 5432
    sag_pg_user: str = "sag"
    sag_pg_password: str = "sag"
    sag_pg_database: str = "sag"
    sag_qdrant_url: str = Field(
        default="http://localhost:6333",
        validation_alias=AliasChoices("sag_qdrant_url", "SAG_QDRANT_URL", "SAG_SAG_QDRANT_URL"),
    )
    sag_qdrant_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("sag_qdrant_api_key", "SAG_QDRANT_API_KEY", "SAG_SAG_QDRANT_API_KEY"),
    )
    qdrant_timeout: float = Field(default=30.0, ge=1.0, le=300.0)
    qdrant_max_connections: int = Field(default=64, ge=4, le=256)
    qdrant_max_keepalive_connections: int = Field(default=32, ge=2, le=128)

    # ── LLM（答案生成 + 抽取）─────────────────────────────────────────
    # 协议、路由规则和技术默认值统一由 model_providers 注册表维护。
    llm_provider: ModelProviderId = _DEFAULT_LLM_PROVIDER.id
    llm_base_url: str | None = _DEFAULT_LLM_PROVIDER.default_base_url
    llm_api_key: str | None = None
    llm_model: str = _DEFAULT_LLM_PROVIDER.default_model
    llm_temperature: float = _DEFAULT_LLM_PROVIDER.default_temperature
    llm_max_tokens: int = 20_000
    llm_context_window: int = _DEFAULT_LLM_PROVIDER.default_context_window
    llm_timeout_ms: int = Field(default=60_000, ge=1_000, le=600_000)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    # auto 首选 json_schema，仅在网关明确返回“不支持”时按接入能力缓存降级。
    llm_structured_output_mode: Literal[
        "auto", "json_schema", "json_object", "prompt_only"
    ] = "auto"
    # 部署方可显式锁定 LLM 接入配置；普通 SAG_LLM_* 仅作为首次启动默认值。
    lock_llm_config: bool = False
    # 透传给 chat/completions 的额外请求体（JSON），如 {"enable_thinking": false}；
    # 未显式指定时按 llm_default_thinking 配置决定是否开启思考（默认 False，供后台非对话调用低延迟）。
    llm_extra_body: dict | None = None
    llm_default_thinking: bool = False
    # ── Cognitive Brain (OODA + Hierarchical Tools + Surgical Repair) ───────
    cognitive_max_ooda_iterations: int = Field(default=2, ge=1, le=4)
    cognitive_gear2_max_turns: int = Field(default=8, ge=1, le=16)
    # Bounded interleaved thinking budget for non-Tier-0 grounded turns (0 disables thinking)
    cognitive_thinking_budget: int = Field(default=4096, ge=0, le=16384)
    cognitive_voice_thinking_budget_cap: int = Field(default=256, ge=0, le=4096)
    cognitive_stream_verified_mode: Literal[
        "buffered_with_progress", "progressive_then_verify"
    ] = "progressive_then_verify"
    cognitive_deterministic_audit_gate_enabled: bool = True
    # W35-06: Windowed sentence-aligned deterministic Fast-Pass parameters
    # (instant rollback via SAG_COGNITIVE_DETERMINISTIC_AUDIT_GATE_ENABLED=false).
    claim_fast_pass_max_citations_per_clause: int = Field(default=3, ge=1, le=5)
    claim_fast_pass_min_overlap: float = Field(default=0.48, ge=0.20, le=0.95)
    claim_fast_pass_min_predicate_tail_overlap: float = Field(default=0.35, ge=0.10, le=0.95)
    # W35-07: Search deterministic span-overlap citation attachment & prompt version rollback flags.
    search_citation_repair_enabled: bool = True
    search_synthesis_prompt_version: Literal["v1", "v2"] = "v2"

    # ── Cortex v2 Cognitive Architecture (feature-flagged, safe fallback) ──
    cortex_enabled: bool = False
    # Comma-separated channels opted into Cortex: chat, meeting_voice, meeting_private_text, deep_research, *
    cortex_channels: str = "chat,meeting_voice,meeting_private_text"
    cortex_extended_tools_enabled: bool = False
    # Optional fast model override for narrow operators (frame, assess); None = reuse llm_model
    cortex_fast_model: str | None = None
    cortex_chat_coverage_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    cortex_voice_coverage_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    cortex_private_coverage_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    cortex_deep_coverage_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    cortex_marginal_gain_epsilon: float = Field(default=0.05, ge=0.0, le=0.5)
    cortex_knowledge_map_ttl_seconds: int = Field(default=300, ge=5, le=3600)
    cortex_operator_timeout_seconds: float = Field(default=18.0, ge=1.0, le=120.0)
    cortex_probe_timeout_seconds: float = Field(default=18.0, ge=1.0, le=60.0)
    meeting_attention_timeout_seconds: float = Field(default=7.5, ge=0.5, le=20.0)

    # ── Reranker (SiliconFlow / OpenAI-compatible /rerank inside Cortex) ───
    reranker_enabled: bool = False
    reranker_provider: Literal["siliconflow", "openai_compatible", "disabled"] = "siliconflow"
    reranker_base_url: str | None = None
    reranker_api_key: str | None = None
    reranker_model: str = Field(default="Qwen/Qwen3-Reranker-0.6B", min_length=1, max_length=200)
    reranker_timeout_seconds: float = Field(default=8.0, ge=0.5, le=60.0)
    reranker_max_candidates: int = Field(default=30, ge=1, le=100)

    # ── Operational CodeMode Plane (pydantic-monty + local MsgPack IPC) ────
    operational_plane_enabled: bool = False
    operational_ipc_transport: Literal["uds", "tcp_loopback"] = "uds"
    operational_ipc_socket_path: str = "/run/continuum/ops.sock"
    operational_ipc_host: str = "127.0.0.1"
    operational_ipc_port: int = Field(default=18940, ge=1, le=65535)
    operational_ipc_timeout_seconds: float = Field(default=5.0, ge=0.5, le=60.0)
    operational_ipc_max_frame_bytes: int = Field(default=1_048_576, ge=4096, le=4_194_304)
    operational_ipc_batch_window_ms: float = Field(default=1.0, ge=0.0, le=50.0)
    codemode_max_memory_mb: int = Field(default=32, ge=4, le=256)
    codemode_max_feed_seconds: float = Field(default=2.0, ge=0.2, le=30.0)
    codemode_max_suspensions: int = Field(default=20, ge=1, le=100)
    codemode_max_recursion_depth: int = Field(default=64, ge=8, le=256)
    codemode_max_output_bytes: int = Field(default=16_384, ge=512, le=131_072)
    codemode_pool_min_processes: int = Field(default=1, ge=1, le=8)
    codemode_pool_max_processes: int = Field(default=4, ge=1, le=16)
    codemode_pool_pre_warm: int = Field(default=2, ge=0, le=8)
    codemode_pool_max_checkouts_per_worker: int = Field(default=1, ge=1, le=100)
    codemode_request_timeout_seconds: float = Field(default=30.0, ge=1.0, le=120.0)
    llm_effective_context_window: int | None = Field(default=None, ge=2048, le=2_000_000)
    # Optional role-specific model overrides (default None = reuse llm_model at zero extra cost)
    llm_reasoner_model: str | None = None
    llm_verifier_model: str | None = None

    # ── Embedding（OpenAI-compatible；仅 OpenAI provider 可复用生成配置）───────
    embedding_model: str = "bge-large-en-v1.5"
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_dimensions: int | None = None
    embedding_max_tokens: int | None = Field(default=None, ge=64, le=131_072)
    # Per-engine embedding HTTP concurrency. llama.cpp --parallel 1 cannot
    # absorb the zleap default of 8; queued batches hit the client timeout
    # and the indexer rolls the whole document back.
    embedding_concurrency: int = Field(default=6, ge=1, le=64)
    embedding_timeout: int = Field(default=60, ge=5, le=600)
    embedding_max_retries: int = Field(default=3, ge=0, le=10)
    # Cross-request singleflight + adaptive micro-batching coalescer (principal-agnostic).
    embedding_coalescer_enabled: bool = True
    embedding_microbatch_max_size: int = Field(default=10, ge=1, le=128)
    embedding_microbatch_window_ms: float = Field(default=25.0, ge=0.0, le=200.0)
    embedding_coalescer_max_inflight_batches: int = Field(default=1, ge=1, le=32)
    embedding_coalescer_max_queue_size: int = Field(default=512, ge=16, le=4096)
    embedding_coalescer_max_background_queue_size: int = Field(default=256, ge=16, le=4096)
    embedding_coalescer_max_total_waiters: int = Field(default=2048, ge=32, le=16384)

    # ── 文档解析（进入 zleap-sag 前统一转为 Markdown）─────────────────
    # auto：PDF 优先 MinerU，未配置或 MinerU 失败时回退本地 MarkItDown。
    document_parser: Literal["auto", "markitdown", "mineru"] = "auto"
    mineru_provider: Literal["official"] = "official"
    mineru_base_url: str | None = "https://mineru.net"
    mineru_official_api_token: str | None = None

    mineru_official_model: Literal["pipeline", "vlm"] = "vlm"
    mineru_parse_method: Literal["auto", "txt", "ocr"] = "auto"
    mineru_request_timeout: float = 60.0
    mineru_poll_interval: float = 2.0
    mineru_poll_timeout: float = 300.0
    mineru_result_max_mb: int = 100

    # ── Multi-Lane Parsing ─────────────────────────────────────────────
    local_parse_workers: int = Field(default=2, ge=1, le=16)
    local_parse_timeout_seconds: float = Field(default=90.0, ge=5.0, le=600.0)
    local_parse_max_tasks_per_child: int = Field(default=25, ge=1, le=500)
    mineru_io_concurrency: int = Field(default=16, ge=1, le=128)
    fast_parse_concurrency: int = Field(default=16, ge=1, le=128)
    per_project_heavy_parse_limit: int = Field(default=3, ge=1, le=32)
    excel_max_rows_per_sheet: int = Field(default=5000, ge=10, le=100_000)
    excel_max_cols_per_sheet: int = Field(default=64, ge=4, le=512)

    # ── 检索默认 ────────────────────────────────────────────────────────
    # multi：默认策略（canonical search 实际执行 canonical_hybrid dense + BM25；
    # legacy zleap-sag 引擎在 vector store 不支持 lexical 时自动降级为 vector）。
    search_strategy: SearchStrategy = "multi"
    search_top_k: int = Field(default=8, ge=1)  # Initial adaptive search breadth, not a final result cap.
    search_open_document_default_chunks: int = Field(default=6, ge=1, le=50)
    # Optional scope budget rejects oversized scopes instead of silently truncating sources.
    search_source_candidate_limit: int = Field(default=0, ge=0)  # 0 = all authorized sources.
    search_source_concurrency: int = Field(default=4, ge=1, le=32)
    # Hard cap for canonical SearchUnits hydrated and reranked across all scopes.
    search_unit_candidate_limit: int = Field(default=1024, ge=1)
    search_min_dense_score: float = Field(default=0.35, ge=0.0, le=1.0)
    search_rerank_min_remaining_seconds: float = Field(default=0.1, ge=0.0, le=2.0)
    search_tree_profile_limit: int = Field(default=8192, ge=256, le=16384)
    # Optional opt-in bypass for small corpora where direct Qdrant HNSW beats tree snapshot overhead (0 = always route).
    search_tree_route_min_docs: int = Field(default=0, ge=0)
    # Keep part of the routed query's deadline available to its ACL-scoped global escape.
    search_tree_escape_reserve_seconds: float = Field(default=1.5, ge=0.1, le=10.0)
    search_tree_snapshot_timeout: float = Field(default=3.0, ge=0.05, le=10.0)
    # Multi-Data Propagation Engine v2 (Soft-Bipartite CSR Local Push PPR + PathRAG Flow + BM25 Residual + Typed Links)
    search_propagation_v2_enabled: bool = True
    search_propagation_coverage_gap_threshold: float = Field(default=0.28, ge=0.0, le=1.0)
    search_propagation_ppr_alpha: float = Field(default=0.45, gt=0.05, lt=0.95)
    search_propagation_ppr_epsilon: float = Field(default=5e-4, gt=1e-6, le=1e-1)
    search_propagation_ood_min_score: float = Field(default=0.22, ge=0.0, le=1.0)
    # Optional explicit dense floor for propagation seeds; when None, falls back directly to search_propagation_ood_min_score.
    search_propagation_seed_dense_floor: float | None = Field(default=None, ge=0.0, le=1.0)
    search_propagation_artifact_hop1_max_df: int = Field(default=8, ge=1, le=200)
    search_propagation_artifact_hop2_max_df: int = Field(default=6, ge=1, le=200)
    search_propagation_max_new_bridges: int = Field(default=5, ge=1, le=20)
    search_propagation_hub_min_df: int = Field(default=8, ge=2, le=200)
    # W35-04 MDP v2 channel weights, authority damping, standalone soft_bipartite cap & adaptive fast-path toggle
    search_propagation_directed_typed_weight: float = Field(default=1.20, ge=0.0, le=5.0)
    search_propagation_soft_bipartite_weight: float = Field(default=0.40, ge=0.0, le=5.0)
    search_propagation_bm25_residual_weight: float = Field(default=0.85, ge=0.0, le=5.0)
    search_propagation_artifact_2hop_weight: float = Field(default=1.15, ge=0.0, le=5.0)
    search_propagation_soft_bipartite_tier3_damping: float = Field(default=0.90, ge=0.05, le=1.0)
    search_propagation_soft_bipartite_tier4_damping: float = Field(default=0.55, ge=0.05, le=1.0)
    search_propagation_soft_bipartite_strict_strong_bridge: bool = True
    search_propagation_soft_bipartite_strong_bridge_max_df: int = Field(default=4, ge=1, le=50)
    search_propagation_soft_bipartite_strong_bridge_min_distinct: int = Field(default=2, ge=1, le=10)
    search_propagation_soft_bipartite_anchor_cap: float = Field(default=0.76, ge=0.50, le=0.95)
    search_propagation_soft_bipartite_protect_top_n: int = Field(default=2, ge=1, le=5)
    search_propagation_soft_bipartite_min_gap_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    search_propagation_adaptive_fast_path_enabled: bool = False
    # Semantic DP chunking cosine cohesion floors (S06-014)
    search_dp_tau: float = Field(default=0.62, ge=0.0, le=1.0)
    search_dp_min_adj: float = Field(default=0.52, ge=0.0, le=1.0)
    # Exact, profile-content-addressed route decisions only.
    search_route_decision_cache_enabled: bool = True
    # Reject Qdrant points missing embedding_model_signature when enabled (mismatched signatures are always rejected).
    search_strict_embedding_signature: bool = False
    # Diversity knobs are retrieval quality parameters, not answerability/confidence thresholds.
    search_mmr_diversity_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    search_near_duplicate_similarity: float = Field(default=0.98, ge=0.9, le=1.0)
    search_doc_admission_ratio: float = Field(default=0.75, ge=0.0, le=1.0)
    search_multihop_admission_ratio: float = Field(default=0.72, ge=0.0, le=1.0)
    search_same_doc_penalty_weight: float = Field(default=0.06, ge=0.0, le=0.5)
    search_chinese_segmentation_enabled: bool = False
    # 精确模式（multi）含查询侧 LLM 往返；超时/失败/空结果自动回退快速模式（vector）。
    search_source_timeout: float = 25.0
    search_event_min_score: float = Field(default=0.30, ge=0.0, le=1.0)
    search_event_relative_floor_ratio: float = Field(default=0.55, ge=0.0, le=1.0)
    search_fallback_vector: bool = True
    search_reconcile_interval_seconds: int = Field(default=3600, ge=0, le=86400)

    # ── 时间线与冲突治理 (Temporal Authority & Conflict Resolution) ────────
    temporal_authority_rerank_enabled: bool = True
    authority_rerank_max_delta: float = Field(default=0.04, ge=0.0, le=0.04)

    conflict_resolution_job_enabled: bool = True
    conflict_vector_top_k: int = Field(default=5, ge=1, le=20)
    conflict_vector_min_cosine: float = Field(default=0.72, ge=0.0, le=0.99)
    conflict_vector_max_cosine: float = Field(default=0.995, ge=0.5, le=1.0)
    # Optional explicit cosine floor for SCOPED_EXCEPTION audit persistence;
    # when None, falls back directly to conflict_vector_min_cosine (default 0.72).
    conflict_scoped_exception_min_cosine: float | None = Field(default=None, ge=0.0, le=1.0)
    conflict_auto_supersede_min_confidence: float = Field(default=0.85, ge=0.5, le=1.0)
    conflict_max_pairs_per_version: int = Field(default=50, ge=1, le=500)
    # W35-05: Smaller prompt batches (3 pairs × 900 chars) + 45s timeout + single-pair split retry
    # eliminate live LLM classifier timeout floods without disabling conflict resolution.
    conflict_classifier_batch_size: int = Field(default=3, ge=1, le=20)
    conflict_classifier_timeout_seconds: float = Field(default=45.0, ge=2.0, le=180.0)
    conflict_classifier_max_text_chars: int = Field(default=900, ge=200, le=10_000)
    conflict_classifier_max_concurrency: int = Field(default=2, ge=1, le=8)
    conflict_classifier_split_retry_backoff_seconds: float = Field(default=0.25, ge=0.0, le=10.0)
    conflict_prescreen_min_lexical_overlap: float = Field(default=0.12, ge=0.0, le=1.0)
    conflict_prescreen_high_cosine_bypass: float = Field(default=0.86, ge=0.5, le=1.0)
    dedup_semantic_min_cosine: float = Field(default=0.90, ge=0.0, le=1.0)
    knowledge_gap_question_max_tokens: int = Field(default=320, ge=32, le=2048)

    # ── 检索评测 ────────────────────────────────────────────────────────
    # LLM-as-judge 在评测端点/CLI 里默认开启；线上或不想烧 token 时可临时关闭。
    eval_llm_judge_enabled: bool = True

    # ── 知识宇宙 ──────────────────────────────────────────────────────────
    # 服务端统一下发景深门与场景预算，前端不再散落硬编码阈值。
    universe_manifest_source_limit: int = Field(default=256, ge=16, le=2048)
    universe_timeline_event_page_size: int = Field(default=20, ge=10, le=50)
    # 时间线只返回事件的一屏事实投影；完整邻域由显式探索分页加载。
    universe_event_entity_limit: int = Field(default=8, ge=4, le=8)
    universe_lod_orbit_px: int = Field(default=72, ge=24, le=240)
    universe_lod_near_px: int = Field(default=180, ge=64, le=640)
    universe_lod_deep_px: int = Field(default=360, ge=120, le=1200)
    universe_lod_hysteresis_px: int = Field(default=24, ge=4, le=120)
    universe_lod_debounce_ms: int = Field(default=220, ge=50, le=2000)
    universe_proxy_budget_desktop: int = Field(default=15000, ge=256, le=16000)
    universe_proxy_budget_mobile: int = Field(default=4000, ge=128, le=4800)
    universe_node_budget_desktop: int = Field(default=700, ge=450, le=1200)
    universe_node_budget_mobile: int = Field(default=520, ge=450, le=800)
    universe_edge_budget_desktop: int = Field(default=1000, ge=600, le=1800)
    universe_edge_budget_mobile: int = Field(default=720, ge=600, le=1200)
    universe_planet_radius_min: float = Field(default=42.0, ge=12.0, le=160.0)
    universe_planet_radius_max: float = Field(default=132.0, ge=48.0, le=360.0)
    universe_planet_radius_scale: float = Field(default=22.0, ge=2.0, le=80.0)
    universe_tree_incremental_max_delta_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    universe_tree_incremental_min_delta: int = Field(default=24, ge=1, le=10_000)

    # ── Agent 循环 ──────────────────────────────────────────────────────
    agent_max_steps: int = 6  # 工具调用最大轮数（多轮检索的上界）
    history_keep_recent: int = 8  # 历史压缩时原文保留的最近消息数
    # 只装载最近有界窗口；更旧对话应进入滚动摘要，不做全表回放。
    history_load_limit: int = Field(default=200, ge=1, le=1000)
    history_budget_ratio: float = Field(default=0.4, gt=0.05, le=0.8)
    history_compress_max_chars: int = Field(default=12_000, ge=1_000, le=100_000)
    proposal_confirmation_llm_timeout_seconds: float = Field(default=8.0, ge=0.5, le=60.0)
    # ── Specialized AI Features (Mind Map, Handover Assist, Research Agent) ─
    mind_map_max_documents: int = Field(default=24, ge=1, le=200)
    mind_map_max_units_per_doc: int = Field(default=16, ge=1, le=200)
    mind_map_max_evidence_units: int = Field(default=60, ge=1, le=500)
    mind_map_max_tree_depth: int = Field(default=3, ge=1, le=6)
    mind_map_max_tree_nodes: int = Field(default=60, ge=4, le=300)
    mind_map_max_children_per_node: int = Field(default=8, ge=1, le=32)
    mind_map_llm_timeout_seconds: float | None = Field(default=None, ge=0.01, le=300.0)
    handover_max_evidence_units: int = Field(default=100, ge=1, le=1000)
    handover_max_indexed_units_per_source: int = Field(default=25, ge=1, le=200)
    handover_max_blocks_per_unit: int = Field(default=8, ge=1, le=64)
    handover_max_unit_chars: int = Field(default=1600, ge=200, le=20_000)
    handover_llm_timeout_seconds: float | None = Field(default=None, ge=0.01, le=300.0)
    research_default_min_priority: float = Field(default=0.20, ge=0.0, le=1.0)
    research_default_gap_limit: int = Field(default=10, ge=1, le=100)
    research_max_gap_candidates: int = Field(default=5, ge=1, le=50)
    research_max_fetches: int = Field(default=3, ge=1, le=100)
    research_timeout_seconds: float = Field(default=15.0, gt=0.0, le=60.0)
    research_max_retries: int = Field(default=2, ge=0, le=5)
    research_max_redirect_hops: int = Field(default=5, ge=0, le=20)
    # Opt-in ECCE session memory; production default is "off" (legacy bounded history).
    # Offline ECCE benchmark suites override this to "on" on a synthetic corpus.
    session_context_mode: Literal["off", "shadow", "on"] = "off"
    session_context_scope: Literal["thread", "project_owner"] = "thread"
    session_context_embedding_mode: Literal["zero_cost_local", "configured_http"] = "zero_cost_local"
    session_context_persistence_enabled: bool = True
    session_context_qdrant_sync_enabled: bool = True
    session_context_max_messages: int = Field(default=5000, ge=50, le=50000)
    session_context_full_audit_max_batches: int = Field(default=6, ge=1, le=20)
    session_context_recent_budget_ratio: float = Field(default=0.35, gt=0.05, le=0.80)
    session_context_submodular_lambda_red: float = Field(default=0.45, ge=0.0, le=2.0)
    session_context_submodular_mu_cov: float = Field(default=0.35, ge=0.0, le=2.0)
    session_context_submodular_red_sim_threshold: float = Field(default=0.86, ge=0.5, le=1.0)
    session_context_submodular_min_marginal_first: float = Field(default=0.08, ge=0.0, le=1.0)
    session_context_submodular_min_marginal_new_cov: float = Field(default=0.22, ge=0.0, le=1.0)
    session_context_submodular_min_marginal_no_new_cov: float = Field(default=0.28, ge=0.0, le=1.0)
    # Default disabled: A/B benchmarks prove Kev-4b adds +53.1% retrieval p50 and +31.4% tokens with 0% recall gain.
    decision_provider: Literal["siliconflow", "openai_compatible", "llm", "disabled"] = "disabled"
    decision_base_url: str | None = None
    decision_api_key: str | None = None
    decision_model: str = Field(default="Kev-4b", min_length=1, max_length=200)
    decision_timeout_ms: int = Field(default=10_000, ge=500, le=60_000)
    siliconflow_base_url: str = "https://api.siliconflow.com/v1"
    siliconflow_api_key: str | None = None
    # Post-generation entailment verifier timeout (defaults to derived from llm_timeout_ms when None).
    entailment_verifier_timeout_seconds: float | None = Field(default=None, ge=1.0, le=300.0)
    # W35-08 / DEC-W35-004: Safe default buffers protected answer text until full verification +
    # live authorization pass while emitting non-sensitive progress events immediately.
    # Opt-in streaming_progressive_enabled=True releases ONLY deterministically verified complete
    # sentences after pre-stream ACL + eligibility + version + live revocation checks.
    streaming_progressive_enabled: bool = False
    streaming_progress_events_enabled: bool = True
    # Preserves legacy frozen BFF SSE event set {result, summary.delta, completed, error} on
    # /search/stream by default; enable to also emit non-sensitive `event: progress` frames there.
    search_stream_progress_events_enabled: bool = False
    # ── Web Search (configurable gateway/provider; defaults preserve 302.AI compatibility) ─
    web_search_base_url: str | None = None
    web_search_allowed_hosts: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["api.302.ai", "api.302ai.cn"]
    )
    web_search_provider: str = Field(default="tavily", min_length=1, max_length=64)
    web_search_api_key: str | None = None

    @field_validator("web_search_base_url")
    @classmethod
    def _validate_web_search_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().rstrip("/")
        if not normalized:
            return None
        parsed = urlsplit(normalized)
        if (
            parsed.scheme.lower() not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("web_search_base_url must be an HTTP(S) URL without credentials")
        return normalized

    @field_validator("web_search_provider")
    @classmethod
    def _normalize_web_search_provider(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("web_search_provider must be non-empty")
        return normalized

    @field_validator("decision_base_url")
    @classmethod
    def _validate_decision_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().rstrip("/")
        if not normalized:
            return None
        parsed = urlsplit(normalized)
        if (
            parsed.scheme.lower() not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("decision_base_url must be an HTTP(S) base URL without credentials")
        return normalized

    @field_validator("decision_api_key", "reranker_api_key", "cortex_fast_model", mode="before")
    @classmethod
    def _blank_decision_api_key_as_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("reranker_base_url")
    @classmethod
    def _validate_reranker_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().rstrip("/")
        if not normalized:
            return None
        parsed = urlsplit(normalized)
        if (
            parsed.scheme.lower() not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("reranker_base_url must be an HTTP(S) base URL without credentials")
        return normalized

    @field_validator("siliconflow_base_url")
    @classmethod
    def _validate_siliconflow_base_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        parsed = urlsplit(normalized)
        if (
            parsed.scheme.lower() != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path != "/v1"
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("siliconflow_base_url must be an HTTPS /v1 base URL without credentials")
        return normalized

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_decision_config(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        return migrate_legacy_decision_config(value)

    @field_validator("cors_origins", "mcp_stdio_allowed_commands", "web_search_allowed_hosts", mode="before")
    @classmethod
    def _split_origins(cls, v: object) -> object:
        """允许用逗号分隔的字符串配置列表项。"""
        if isinstance(v, str):
            v = v.strip()
            if not v:
                return []
            if v.startswith("["):
                return json.loads(v)
            return [o.strip() for o in v.split(",") if o.strip()]
        return v

    @field_validator("mineru_provider", mode="before")
    @classmethod
    def _normalize_mineru_provider(cls, _value: object) -> str:
        """系统仅使用 MinerU Official API v4；旧配置值自动归一为 official。"""
        return "official"

    @field_validator("mineru_base_url", mode="before")
    @classmethod
    def _normalize_mineru_base_url(cls, value: object) -> object:
        """空串或遗留 302 端点自动迁移至 MinerU 官方地址 https://mineru.net。"""
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return "https://mineru.net"
            host = (urlsplit(stripped).hostname or "").lower()
            if host in {"api.302ai.cn", "api.302.ai"}:
                return "https://mineru.net"
            return stripped
        return value

    @field_validator("mineru_official_api_token", mode="before")
    @classmethod
    def _blank_mineru_token_as_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator(
        "embedding_dimensions",
        "embedding_max_tokens",
        "llm_effective_context_window",
        mode="before",
    )
    @classmethod
    def _blank_embedding_dimensions_as_none(cls, value: object) -> object:
        """compose 以 ${SAG_EMBEDDING_DIMENSIONS} 透传、变量未设置时注入空串，等价于未配置。"""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("search_strategy", mode="before")
    @classmethod
    def _normalize_legacy_search_strategy(cls, value: object) -> object:
        # 兼容升级前的环境变量；公开 API 已不再接受 atomic。
        return normalize_search_strategy(value) if isinstance(value, str) else value

    @field_validator("sag_language", mode="before")
    @classmethod
    def _normalize_sag_language(cls, value: object) -> object:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"en", "zh", "vi"}:
                return normalized
            raise ValueError("sag_language must be one of: en, zh, vi")
        return value

    @field_validator("timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        normalized = value.strip()
        try:
            ZoneInfo(normalized)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError("timezone must be a valid IANA timezone") from error
        return normalized

    @field_validator("principal_assertion_issuer")
    @classmethod
    def _validate_principal_assertion_issuer(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        normalized = value.strip()
        if normalized != value or len(normalized) > 512:
            raise ValueError("principal_assertion_issuer must be a non-empty exact identifier")
        return normalized

    @field_validator("principal_assertion_audience")
    @classmethod
    def _validate_principal_assertion_audience(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized or normalized != value or len(normalized) > 256:
            raise ValueError("principal_assertion_audience must be a non-empty exact identifier")
        return normalized

    @field_validator("principal_assertion_jwks_url")
    @classmethod
    def _validate_principal_assertion_jwks_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        normalized = value.strip()
        parsed = urlsplit(normalized)
        if (
            normalized != value
            or parsed.scheme.lower() != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("principal_assertion_jwks_url must be a fixed HTTPS URL without credentials")
        return normalized

    @field_validator(
        "service_api_key",
        "token_pricing_json",
        "mcp_source_id",
        "sag_qdrant_api_key",
        "llm_base_url",
        "embedding_base_url",
        "web_search_base_url",
        "web_search_api_key",
        mode="before",
    )
    @classmethod
    def _blank_optional_str_as_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("bff_service_token")
    @classmethod
    def _validate_bff_service_token(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            return None
        if not value or value != value.strip() or len(value) < 32:
            raise ValueError("bff_service_token must contain at least 32 non-padded characters")
        return value

    @field_validator("dsh_public_url")
    @classmethod
    def _validate_dsh_public_url(cls, value: str) -> str:
        """Normalize the trusted HTTP base used in the on-disk DSH descriptor."""
        raw = value.strip()
        parsed = urlsplit(raw)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise ValueError("dsh_public_url must be an absolute HTTP(S) URL")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("dsh_public_url must not contain credentials")
        if parsed.query or parsed.fragment:
            raise ValueError("dsh_public_url must not contain query or fragment")
        path = parsed.path.rstrip("/")
        if "//" in path:
            raise ValueError("dsh_public_url path must not contain consecutive slashes")
        try:
            port = parsed.port
        except ValueError as error:
            raise ValueError("dsh_public_url port is invalid") from error
        hostname = parsed.hostname.lower()
        host = f"[{hostname}]" if ":" in hostname else hostname
        authority = f"{host}:{port}" if port is not None else host
        return urlunsplit((parsed.scheme.lower(), authority, path, "", ""))

    @model_validator(mode="after")
    def _require_production_storage_backends(self) -> Settings:
        if self.environment == "prod":
            if "debug" in self.model_fields_set and self.debug:
                raise ValueError("SAG_DEBUG must be false when SAG_ENVIRONMENT=prod")
            if self.debug:
                object.__setattr__(self, "debug", False)
            stripped_secret = (self.secret_key or "").strip()
            if not stripped_secret or len(stripped_secret) < 32 or stripped_secret in _INSECURE_SECRETS:
                raise ValueError(
                    "SAG_SECRET_KEY must be a strong non-default secret (>= 32 chars) in prod"
                )
            if urlsplit(self.database_url).scheme != "postgresql+asyncpg":
                raise ValueError("SAG_DATABASE_URL must use PostgreSQL with asyncpg in prod")
            if self.sag_relational_provider != "postgres":
                raise ValueError("SAG_SAG_RELATIONAL_PROVIDER must be postgres in prod")
            if self.sag_vector_provider != "qdrant":
                raise ValueError("SAG_SAG_VECTOR_PROVIDER must be qdrant in prod")
            qdrant_url = urlsplit(self.sag_qdrant_url)
            if qdrant_url.scheme not in {"http", "https"} or not qdrant_url.hostname:
                raise ValueError("SAG_QDRANT_URL must be an absolute HTTP(S) URL in prod")
        return self

    @model_validator(mode="after")
    def _validate_conflict_thresholds(self) -> Settings:
        if self.conflict_vector_min_cosine >= self.conflict_vector_max_cosine:
            raise ValueError(
                "SAG_CONFLICT_VECTOR_MIN_COSINE must be strictly less than SAG_CONFLICT_VECTOR_MAX_COSINE"
            )
        return self

    @property
    def effective_data_dir(self) -> str:
        """当前进程实际使用的引擎目录；未切换时沿用配置值。"""
        return self._active_data_dir or self.data_dir

    def activate_data_dir(self, path: str | Path) -> None:
        """记录存储引导选定的有效引擎目录，不改写持久配置。"""
        self._active_data_dir = str(Path(path).expanduser().resolve())

    @property
    def llm_configured(self) -> bool:
        """LLM 是否已配置（决定抽取 / 问答能否真正运行）。"""
        return bool(self.llm_api_key)

    @property
    def routed_llm_model(self) -> str:
        """统一调用链使用的 LiteLLM 路由名。"""
        return get_model_provider(self.llm_provider).route_model(self.llm_model)

    @property
    def effective_llm_temperature(self) -> float:
        """应用当前 provider 的采样能力约束。"""
        return get_model_provider(self.llm_provider).resolve_temperature(self.llm_temperature)

    @property
    def effective_llm_context_window(self) -> int:
        """Runtime context window: honors explicit llm_effective_context_window override, else llm_context_window."""
        if self.llm_effective_context_window is not None:
            return int(self.llm_effective_context_window)
        return int(self.llm_context_window)

    @property
    def effective_embedding_api_key(self) -> str | None:
        provider = get_model_provider(self.llm_provider)
        return self.embedding_api_key or (self.llm_api_key if provider.can_reuse_embedding_credentials else None)

    @property
    def effective_embedding_base_url(self) -> str | None:
        provider = get_model_provider(self.llm_provider)
        return self.embedding_base_url or (self.llm_base_url if provider.can_reuse_embedding_credentials else None)

    @property
    def effective_decision_base_url(self) -> str | None:
        if self.decision_base_url:
            return self.decision_base_url
        if self.decision_provider == "siliconflow":
            return self.siliconflow_base_url
        if self.decision_provider == "llm":
            return self.llm_base_url
        return None

    @property
    def effective_decision_api_key(self) -> str | None:
        if self.decision_api_key:
            return self.decision_api_key
        if self.decision_provider == "siliconflow":
            return self.siliconflow_api_key
        if self.decision_provider == "llm":
            return self.llm_api_key
        return None

    @property
    def effective_reranker_base_url(self) -> str | None:
        if self.reranker_provider == "disabled":
            return None
        if self.reranker_base_url:
            return self.reranker_base_url
        if self.reranker_provider == "siliconflow":
            return self.siliconflow_base_url
        return None

    @property
    def effective_reranker_api_key(self) -> str | None:
        if self.reranker_provider == "disabled":
            return None
        if self.reranker_api_key:
            return self.reranker_api_key
        if self.reranker_provider == "siliconflow":
            return self.siliconflow_api_key
        return None

    def is_cortex_enabled_for_channel(self, channel_profile: str | None) -> bool:
        if not self.cortex_enabled:
            return False
        raw = (self.cortex_channels or "").strip()
        if not raw:
            return False
        allowed = {tok.strip().lower() for tok in raw.split(",") if tok.strip()}
        if "*" in allowed or "all" in allowed:
            return True
        norm_channel = (channel_profile or "chat").strip().lower() or "chat"
        return norm_channel in allowed

    @model_validator(mode="after")
    def _validate_operational_ipc_config(self) -> Settings:
        if not self.operational_plane_enabled:
            return self
        if self.operational_ipc_transport == "uds":
            if not (self.operational_ipc_socket_path or "").strip():
                raise ValueError("SAG_OPERATIONAL_IPC_SOCKET_PATH is required when transport=uds")
        elif self.operational_ipc_transport == "tcp_loopback":
            if self.environment == "prod":
                raise ValueError(
                    "SAG_OPERATIONAL_IPC_TRANSPORT=tcp_loopback is forbidden in prod; use uds"
                )
            host = (self.operational_ipc_host or "").strip()
            if host not in {"127.0.0.1", "localhost", "::1"}:
                raise ValueError(
                    f"SAG_OPERATIONAL_IPC_HOST must be a loopback address, got {host!r}"
                )
        return self

    @property
    def mineru_configured(self) -> bool:
        """MinerU 是否具备可调用的端点与密钥。"""
        return bool(self.mineru_base_url and self.mineru_official_api_token)

    @property
    def effective_document_parser(self) -> Literal["markitdown", "mineru"]:
        """当前自动解析偏好；具体文件仍由解析服务按格式路由。"""
        if self.document_parser == "markitdown":
            return "markitdown"
        return "mineru" if self.mineru_configured else "markitdown"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
