"""Wave 4A TDD Regression Suite: Models/Config Decoupling, Qdrant, OCTX SemVer, Redaction & OpenAI Sync.

Covers:
- CH-22 (S12A-003, S12A-011, V1-MISS-06): Context window no longer clamps *-8b models;
  llm_effective_context_window exposed in ModelConfigUpdate & settings_service (nullable + lockable).
- CH-20 (S12A-008, S11-009, S12A-010, DUP-13/18/29/31/32, V3-MISS-04, V3-MISS-08):
  Respect 512-token embedding models (no forced 8192); native qwen3-embedding-4b=2560 & shared
  Qwen3 query instruction prefix; preserve api.siliconflow.cn; vendor-neutral provider defaults
  & explicit named presets; shared legacy decision migration; configurable web_search hosts/provider/url.
- CH-19 (S11-007, S11-008, S11-011, DUP-27, DUP-34):
  Cosine clamp max(0.0, min(1.0, score)); configurable event relevance floor; recurring
  "Quarterly Review" event preservation in graph_for_sections; canonical build_qdrant_http_client.
- DUP-26: OCTX SemVer 2.0 unification across octx_transfer_service and octx_conflict_service.
- DUP-12 / DUP-19: Unified redact_secrets across generation/llm.py and tools/sandbox.py;
  prompt_only strips response_format before LiteLLM calls.
- CH-21 (12B-001, 12B-002, S12A-007, DUP-24, DUP-25):
  OpenAI compatibility streaming buffers/grounds for KNOWLEDGE_TOOL_NAMES | {"execute_code"};
  citation scanner handles [Rn], ignores items[1]/arr[0] and 4-digit years [2026];
  agent_service honors streaming_progressive_enabled=False without silent override.
"""

from __future__ import annotations

import inspect
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from sag_agent import (
    AgentRuntime,
    CancellationToken,
    EventType,
    ModelChunk,
    ModelRequest,
    ToolCall,
    Usage,
)
from sag_api.api.v1 import openai as openai_api
from sag_api.core.config import Settings, settings
from sag_api.core.model_providers import get_model_provider
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.db.base import Base
from sag_api.db.models import Document, OctxAsset, OctxRelease, OctxSourceBinding, Source
from sag_api.enums import (
    ConnectorKind,
    DocumentStatus,
    OctxAssetOwnership,
    OctxReleaseOrigin,
    SourceStatus,
    SourceType,
)
from sag_api.generation import llm as llm_module
from sag_api.generation.llm import LLMClient, sanitize_llm_error_message
from sag_api.sag.config_builder import build_engine_config
from sag_api.sag.dto import RetrievedSection, SearchOutcome
from sag_api.sag.engine_manager import EngineManager
from sag_api.sag.qdrant_store import QdrantVectorStore
from sag_api.schemas.system import ModelConfigUpdate
from sag_api.services import (
    agent_service,
    octx_conflict_service,
    octx_transfer_service,
    search_index_service,
    search_unit_retrieval_service,
    settings_service,
)
from sag_api.services.agent_domain import AskPlan
from sag_api.services.agent_service import AgentStreamEvent
from sag_api.services.session_context import substrate as session_substrate
from sag_api.tools import builtin as builtin_tools
from sag_api.tools import sandbox as sandbox_module
from sag_api.tools.base import ToolContext
from sag_api.tools.builtin import SearchContextTool, WebSearchTool
from sag_api.tools.registry import ToolRegistry


def _principal() -> VerifiedPrincipal:
    return VerifiedPrincipal(
        subject="user-w4a",
        organization_id="tenant-w4a",
        allowed_project_ids=frozenset({"proj-w4a"}),
        issuer="test-issuer",
        key_id="kid-w4a",
        token_id="tok-w4a",
        issued_at=1,
        expires_at=9999999999,
        tenant_id="tenant-w4a",
        allowed_partition_ids=frozenset({"part-w4a"}),
    )


@pytest_asyncio.fixture
async def wave4a_db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


# ---------------------------------------------------------------------------
# 1. CH-22: Context Window Clamp Removal & Settings API Exposure
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ch22_context_window_does_not_clamp_8b_models_and_exposes_override(
    wave4a_db, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Never blindly clamp *-8b or qwen3-8b models to 32_768
    llama_8b = Settings(
        _env_file=None,
        llm_model="meta-llama/Llama-3.1-8B",
        llm_context_window=128_000,
    )
    assert llama_8b.effective_llm_context_window == 128_000

    llama_8b_instruct = Settings(
        _env_file=None,
        llm_model="meta-llama/Llama-3.1-8B-Instruct",
        llm_context_window=128_000,
    )
    assert llama_8b_instruct.effective_llm_context_window == 128_000

    qwen_8b = Settings(
        _env_file=None,
        llm_model="Qwen/Qwen3-8B",
        llm_context_window=128_000,
    )
    assert qwen_8b.effective_llm_context_window == 128_000

    # Explicit llm_effective_context_window cap still applies when configured
    capped = Settings(
        _env_file=None,
        llm_model="meta-llama/Llama-3.1-8B-Instruct",
        llm_context_window=128_000,
        llm_effective_context_window=65_536,
    )
    assert capped.effective_llm_context_window == 65_536

    # 2) Exposed in ModelConfigUpdate & settings_service sets
    patch_model = ModelConfigUpdate(llm_effective_context_window=65_536)
    assert patch_model.llm_effective_context_window == 65_536
    assert "llm_effective_context_window" in settings_service._FIELDS
    assert "llm_effective_context_window" in settings_service._NULLABLE_FIELDS
    assert "llm_effective_context_window" in settings_service._LOCKABLE_LLM_FIELDS

    # 3) Persisted & cleared via settings_service.save_model_config and respected under lock_llm_config
    monkeypatch.setattr(settings_service._settings, "llm_effective_context_window", None)
    monkeypatch.setattr(settings_service._settings, "lock_llm_config", False)
    async with wave4a_db() as session:
        saved = await settings_service.save_model_config(
            session, {"llm_effective_context_window": 49_152}
        )
        assert saved["llm_effective_context_window"] == 49_152
        assert settings_service._settings.llm_effective_context_window == 49_152

        cleared = await settings_service.save_model_config(
            session, {"llm_effective_context_window": None}
        )
        assert cleared["llm_effective_context_window"] is None
        assert settings_service._settings.llm_effective_context_window is None

        # Lock prevents DB patch from overwriting llm_effective_context_window
        monkeypatch.setattr(settings_service._settings, "lock_llm_config", True)
        monkeypatch.setattr(settings_service._settings, "llm_effective_context_window", 32_768)
        locked_out = await settings_service.save_model_config(
            session, {"llm_effective_context_window": 65_536}
        )
        assert locked_out["llm_effective_context_window"] == 32_768
        assert "llm_effective_context_window" in locked_out["locked_fields"]


# ---------------------------------------------------------------------------
# 2. CH-20: Embedding Max-Tokens, Qwen3 Dim/Prefix, SiliconFlow CN, Presets
# ---------------------------------------------------------------------------


def test_ch20_embedding_max_tokens_respects_512_models_and_override() -> None:
    # bge-large-en-v1.5 is a 512-token model: MUST NOT be forced to 8192
    s_bge = Settings(_env_file=None, embedding_model="bge-large-en-v1.5")
    cfg_bge = build_engine_config(s_bge)
    assert cfg_bge.embedding.max_tokens == 512

    # bge-m3 supports 8192 tokens
    s_m3 = Settings(_env_file=None, embedding_model="BAAI/bge-m3")
    cfg_m3 = build_engine_config(s_m3)
    assert cfg_m3.embedding.max_tokens == 8192

    # Explicit Settings.embedding_max_tokens overrides the model default
    s_override = Settings(
        _env_file=None,
        embedding_model="bge-large-en-v1.5",
        embedding_max_tokens=256,
    )
    cfg_override = build_engine_config(s_override)
    assert cfg_override.embedding.max_tokens == 256

    # EngineManager._configure_embedding_client MUST NOT inflate 512 -> 8192 for bge-large-en-v1.5
    class FakeInnerEmb:
        model = "bge-large-en-v1.5"
        max_tokens = 512

    class FakeEmb:
        model = "bge-large-en-v1.5"
        base_url = "https://emb.example/v1"
        dimensions = 1024
        max_tokens = 512
        inner = FakeInnerEmb()

        async def generate(self, text: str):
            return [0.1] * 4

        async def batch_generate(self, texts: list[str]):
            return [[0.1] * 4 for _ in texts]

    emb = FakeEmb()
    EngineManager(s_bge)._configure_embedding_client(emb)
    assert emb.max_tokens == 512
    assert emb.inner.max_tokens == 512

    emb_override = FakeEmb()
    EngineManager(s_override)._configure_embedding_client(emb_override)
    assert emb_override.max_tokens == 256
    assert emb_override.inner.max_tokens == 256


@pytest.mark.asyncio
async def test_dup18_qwen3_native_dimensions_and_shared_query_instruction_prefix() -> None:
    # 1) Native dimension of Qwen3-Embedding-4B is 2560; explicit MRL override 1024 still honored
    assert search_index_service.resolve_embedding_dimensions("Qwen/Qwen3-Embedding-4B", None) == 2560
    assert search_index_service.resolve_embedding_dimensions("qwen3-embedding-4b", None) == 2560
    assert search_index_service.resolve_embedding_dimensions("Qwen/Qwen3-Embedding-4B", 1024) == 1024

    # 2) One shared helper across search_index_service, search_unit_retrieval_service, substrate
    assert hasattr(search_index_service, "format_query_for_embedding")
    assert session_substrate.format_query_for_embedding is search_index_service.format_query_for_embedding
    assert (
        search_unit_retrieval_service.format_query_for_embedding
        is search_index_service.format_query_for_embedding
    )

    # 3) EngineManager applies Qwen3 query instruction prefix at query embedding sites
    seen_queries: list[str] = []

    class FakeQwenEmbedder:
        model = "Qwen/Qwen3-Embedding-4B"

        async def generate(self, text: str) -> list[float]:
            seen_queries.append(text)
            return [1.0, 0.0]

    class FakeVectorStore:
        async def query(self, _collection: str, _request):
            return []

    fake_engine = SimpleNamespace(
        resources=SimpleNamespace(embedding=FakeQwenEmbedder(), vector=FakeVectorStore())
    )
    mgr = EngineManager(
        Settings(_env_file=None, embedding_model="Qwen/Qwen3-Embedding-4B")
    )
    mgr._ensure_read_runtime = AsyncMock()  # type: ignore[method-assign]
    mgr._slot = AsyncMock(return_value=SimpleNamespace(engine=fake_engine))  # type: ignore[method-assign]

    await mgr.search_event_scores("incident escalation policy", {"cfg-1": None}, limit=5)
    assert len(seen_queries) == 1
    assert seen_queries[0].startswith("Instruct:")
    assert seen_queries[0].endswith("Query: incident escalation policy")

    # Second query embedding site (_search_chunk_vectors) also applies Qwen3 prefix
    await mgr._search_chunk_vectors(
        [("cfg-1", None)],
        "database failover playbook",
        top_k=5,
        requested_sources=1,
    )
    assert len(seen_queries) == 2
    assert seen_queries[1].startswith("Instruct:")
    assert seen_queries[1].endswith("Query: database failover playbook")


def test_ch20_siliconflow_cn_not_rewritten_and_vendor_defaults_decoupled() -> None:
    # 1) DUP-29: China SiliconFlow (.cn) MUST NOT be rewritten to .com
    overrides = settings_service._normalize_overrides(
        {
            "llm_base_url": "https://api.siliconflow.cn/v1",
            "embedding_base_url": "https://api.siliconflow.cn/v1",
        }
    )
    assert overrides["llm_base_url"] == "https://api.siliconflow.cn/v1"
    assert overrides["embedding_base_url"] == "https://api.siliconflow.cn/v1"

    # Legacy 302.ai still migrates to api.302ai.cn
    legacy_302 = settings_service._normalize_overrides(
        {
            "llm_base_url": "https://api.302.ai/v1",
            "embedding_base_url": "https://api.302.ai/v1",
        }
    )
    assert legacy_302["llm_base_url"] == "https://api.302ai.cn/v1"
    assert legacy_302["embedding_base_url"] == "https://api.302ai.cn/v1"

    # 2) S12A-008: embedding_base_url defaults to None so effective_embedding_base_url reuses llm_base_url
    s_openai = Settings(_env_file=None, llm_base_url="https://api.openai.com/v1")
    assert s_openai.embedding_base_url is None
    assert s_openai.effective_embedding_base_url == "https://api.openai.com/v1"

    # 3) V3-MISS-04: model_providers uses valid vendor-neutral defaults while QUICK_SETUP_302 is explicit preset
    assert get_model_provider("openai").default_base_url is None
    assert get_model_provider("gemini").default_model != "gemini-3.5-flash"
    assert settings_service.QUICK_SETUP_302["llm_base_url"] == "https://api.302ai.cn/v1"
    assert settings_service.QUICK_SETUP_302["embedding_base_url"] == "https://api.302ai.cn/v1"
    assert settings_service.QUICK_SETUP_302["embedding_dimensions"] == 1024

    # 4) DUP-13 / DUP-32: shared legacy decision migration helper in core.config
    from sag_api.core.config import migrate_legacy_decision_config

    assert migrate_legacy_decision_config({"decision_provider": "laya"}) == {
        "decision_provider": "siliconflow",
        "decision_model": "Kev-4b",
    }


@pytest.mark.asyncio
async def test_v3_miss_08_web_search_honors_configurable_hosts_provider_and_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default Settings preserves 302.AI + tavily backward compatibility
    defaults = Settings(_env_file=None)
    assert set(defaults.web_search_allowed_hosts) == {"api.302.ai", "api.302ai.cn"}
    assert defaults.web_search_provider == "tavily"
    assert defaults.web_search_base_url is None

    # Configurable allowed_hosts allows non-302 gateway derived from llm_base_url
    monkeypatch.setattr(builtin_tools.settings, "web_search_base_url", None)
    monkeypatch.setattr(builtin_tools.settings, "web_search_allowed_hosts", ["search-gw.corp.example"])
    monkeypatch.setattr(builtin_tools.settings, "llm_base_url", "https://search-gw.corp.example/v1")
    assert builtin_tools._web_search_endpoint() == "https://search-gw.corp.example/302/general/search"

    # Unlisted llm_base_url host still returns None
    monkeypatch.setattr(builtin_tools.settings, "llm_base_url", "https://api.openai.com/v1")
    assert builtin_tools._web_search_endpoint() is None

    # Explicit web_search_base_url and web_search_provider are honored in HTTP request
    captured: list[tuple[str, dict]] = []

    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, url, **kwargs):
            captured.append((url, kwargs["json"]))
            return httpx.Response(
                200,
                request=httpx.Request("POST", url),
                json={
                    "search_results": [
                        {"title": "Result", "url": "https://docs.example.com/a", "content": "Details"}
                    ]
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(builtin_tools.settings, "web_search_base_url", "https://custom-search.example/v2/search")
    monkeypatch.setattr(builtin_tools.settings, "web_search_provider", "exa")
    monkeypatch.setattr(builtin_tools.settings, "llm_api_key", "key-custom")

    assert WebSearchTool.configured() is True
    ctx = ToolContext(engine_manager=SimpleNamespace())
    res = await WebSearchTool().invoke({"query": "python release notes"}, ctx)
    assert res.data["section_count"] == 1
    assert captured == [
        (
            "https://custom-search.example/v2/search",
            {"query": "python release notes", "provider": "exa", "max_results": 6},
        )
    ]


# ---------------------------------------------------------------------------
# 3. CH-19: Qdrant Cosine Normalization, Event Floor, Recurring Dedup & Factory
# ---------------------------------------------------------------------------


def test_ch19_qdrant_cosine_normalization_clamps_orthogonal_and_negative_to_zero() -> None:
    assert QdrantVectorStore._normalize_score(0.0, "cosine") == 0.0
    assert QdrantVectorStore._normalize_score(-0.05, "cosine") == 0.0
    assert QdrantVectorStore._normalize_score(-1.0, "cosine") == 0.0
    assert QdrantVectorStore._normalize_score(0.72, "cosine") == pytest.approx(0.72)
    assert QdrantVectorStore._normalize_score(1.25, "cosine") == 1.0


@pytest.mark.asyncio
async def test_ch19_event_relevance_floor_and_recurring_quarterly_review_preservation() -> None:
    # 1) recall_events honors configurable search_event_min_score (default 0.30)
    class FakeEmbedder:
        model = "bge-large-en-v1.5"

        async def generate(self, _text: str) -> list[float]:
            return [1.0, 0.0]

    class FakeVectorStore:
        async def query(self, _collection: str, _request):
            return [
                SimpleNamespace(id="ev-strong", score=0.70, payload={"data_source_id": "cfg-1"}),
                SimpleNamespace(id="ev-weak", score=0.25, payload={"data_source_id": "cfg-1"}),
                SimpleNamespace(id="ev-ortho", score=0.0, payload={"data_source_id": "cfg-1"}),
            ]

    s = Settings(_env_file=None)
    assert s.search_event_min_score == pytest.approx(0.30)
    assert s.search_event_relative_floor_ratio == pytest.approx(0.55)

    mgr = EngineManager(s)
    mgr._ensure_read_runtime = AsyncMock()  # type: ignore[method-assign]
    mgr._slot = AsyncMock(
        return_value=SimpleNamespace(
            engine=SimpleNamespace(
                resources=SimpleNamespace(embedding=FakeEmbedder(), vector=FakeVectorStore())
            )
        )
    )  # type: ignore[method-assign]

    scores = await mgr.search_event_scores("quarterly review", {"cfg-1": None}, limit=5)
    assert ("cfg-1", "ev-strong") in scores
    assert ("cfg-1", "ev-weak") not in scores
    assert ("cfg-1", "ev-ortho") not in scores

    # 2) graph_for_sections preserves distinct Q1 / Q2 / Q3 "Quarterly Review" events
    rows = [
        {
            "id": "ev-q1",
            "source_config_id": "cfg-1",
            "source_id": "doc-q1",
            "title": "Quarterly Review",
            "summary": "Q1 KPI results",
            "content": "Q1 content",
            "category": "meeting",
            "rank": 1,
            "parent_id": None,
            "chunk_id": "ch-q1",
            "start_time": datetime(2025, 3, 31, tzinfo=UTC),
            "chunk_rank": 1,
        },
        {
            "id": "ev-q2",
            "source_config_id": "cfg-1",
            "source_id": "doc-q2",
            "title": "Quarterly Review",
            "summary": "Q2 KPI results",
            "content": "Q2 content",
            "category": "meeting",
            "rank": 1,
            "parent_id": None,
            "chunk_id": "ch-q2",
            "start_time": datetime(2025, 6, 30, tzinfo=UTC),
            "chunk_rank": 1,
        },
        {
            "id": "ev-q3",
            "source_config_id": "cfg-1",
            "source_id": "doc-q3",
            "title": "Quarterly Review",
            "summary": "Q3 KPI results",
            "content": "Q3 content",
            "category": "meeting",
            "rank": 1,
            "parent_id": None,
            "chunk_id": "ch-q3",
            "start_time": datetime(2025, 9, 30, tzinfo=UTC),
            "chunk_rank": 1,
        },
    ]

    class FakeSession:
        def __init__(self) -> None:
            self._call = 0

        async def execute(self, _stmt):
            self._call += 1
            if self._call == 1:
                return SimpleNamespace(mappings=lambda: SimpleNamespace(all=lambda: list(rows)))
            return SimpleNamespace(all=lambda: [])

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    mgr._relational_session_factory = AsyncMock(return_value=lambda: FakeSession())  # type: ignore[method-assign]
    sections = [
        RetrievedSection(
            section_id=f"ch-q{i}",
            chunk_id=f"ch-q{i}",
            document_id=f"doc-q{i}",
            source_id="src-1",
            source_config_id="cfg-1",
            heading=f"Q{i}",
            content=f"Q{i} review",
            score=0.9 - i * 0.05,
        )
        for i in (1, 2, 3)
    ]
    graph = await mgr.graph_for_sections(sections, {"cfg-1": None})
    assert [e.id for e in graph.events] == ["ev-q1", "ev-q2", "ev-q3"]


@pytest.mark.asyncio
async def test_dup27_canonical_qdrant_http_client_factory() -> None:
    from sag_api.sag.qdrant_store import build_qdrant_http_client

    # Non-qdrant provider returns None
    es_settings = Settings(_env_file=None, sag_vector_provider="es")
    assert build_qdrant_http_client(es_settings) is None

    # Qdrant provider returns AsyncClient with configured URL, api-key, and qdrant_timeout
    q_settings = Settings(
        _env_file=None,
        sag_vector_provider="qdrant",
        sag_qdrant_url="http://qdrant.test:6333/",
        sag_qdrant_api_key="secret-qdrant-key",
        qdrant_timeout=42.0,
    )
    client = build_qdrant_http_client(q_settings)
    assert isinstance(client, httpx.AsyncClient)
    try:
        assert str(client.base_url).rstrip("/") == "http://qdrant.test:6333"
        assert client.headers.get("api-key") == "secret-qdrant-key"
        assert client.timeout.read == pytest.approx(42.0)
        assert client.timeout.connect == pytest.approx(10.0)
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# 4. DUP-26: OCTX SemVer 2.0 Unification
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dup26_octx_semver_2_prereleases_supported_and_unmutated(wave4a_db) -> None:
    # 1) Neither module imports packaging.version
    assert "packaging.version" not in inspect.getsource(octx_transfer_service)
    assert "packaging.version" not in inspect.getsource(octx_conflict_service)

    # 2) Conflict service accepts SemVer 2.0 prerelease "1.0.0-feature.1" & preserves precedence
    async with wave4a_db() as session:
        session.add(
            OctxAsset(id="asset-sv", name="SemVer Asset", ownership=OctxAssetOwnership.IMPORTED)
        )
        rel_alpha = OctxRelease(
            id="rel-alpha",
            asset_id="asset-sv",
            version="1.0.0-alpha.1",
            package_digest="sha256:aaa",
            manifest={"asset": {"id": "asset-sv"}, "release": {"version": "1.0.0-alpha.1", "package_digest": "sha256:aaa"}},
            artifact_key="rel/alpha.octx",
            created_by=OctxReleaseOrigin.IMPORT,
        )
        session.add(rel_alpha)
        src = Source(
            id="src-sv",
            name="SemVer Source",
            source_type=SourceType.DOCUMENT,
            connector_kind=ConnectorKind.FILE_UPLOAD,
            sag_source_config_id="cfg-sv",
            status=SourceStatus.ACTIVE,
        )
        session.add(src)
        await session.flush()
        session.add(
            OctxSourceBinding(
                source_id=src.id,
                asset_id="asset-sv",
                active_release_id=rel_alpha.id,
                content_revision=1,
                released_revision=1,
            )
        )
        session.add(
            Document(
                id="doc-sv",
                source_id=src.id,
                filename="guide.md",
                storage_path="guide.md",
                status=DocumentStatus.READY,
                sag_source_id="sag-doc-sv",
                is_active=True,
            )
        )
        await session.commit()

        # Conflict resolution accepts 1.0.0-feature.1 (> 1.0.0-alpha.1 in SemVer 2.0)
        validated = SimpleNamespace(
            manifest={
                "asset": {"id": "asset-sv"},
                "release": {"version": "1.0.0-feature.1", "package_digest": "sha256:bbb"},
            }
        )
        res = await octx_conflict_service.resolve_import_conflict(session, validated)
        assert res.kind == "decision_required"
        assert res.version == "1.0.0-feature.1"
        assert res.highest_version == "1.0.0-alpha.1"
        assert "update" in res.allowed_actions

        # Source export accepts 1.0.0-feature.1 AND preserves 1.0.0-beta.1 verbatim (never mutates to 1.0.0b1!)
        job_queue = SimpleNamespace(enqueue=AsyncMock())
        # Separate unbound source for testing exact alpha.1 preservation
        src2 = Source(
            id="src-sv-2",
            name="Unbound SemVer Source",
            source_type=SourceType.DOCUMENT,
            connector_kind=ConnectorKind.FILE_UPLOAD,
            sag_source_config_id="cfg-sv-2",
            status=SourceStatus.ACTIVE,
        )
        session.add(src2)
        await session.flush()
        session.add(
            Document(
                id="doc-sv-2",
                source_id=src2.id,
                filename="notes.md",
                storage_path="notes.md",
                status=DocumentStatus.READY,
                sag_source_id="sag-doc-sv-2",
                is_active=True,
            )
        )
        await session.commit()

        transfer_alpha = await octx_transfer_service.create_export_transfer(
            session,
            src2.id,
            version="1.0.0-alpha.1",
            job_queue=job_queue,
        )
        assert (transfer_alpha.checkpoint or {}).get("selected_version") == "1.0.0-alpha.1"

        # Mark bound source dirty so export creates a new release with version="1.0.0-feature.1"
        binding = await session.get(OctxSourceBinding, src.id)
        assert binding is not None
        binding.content_revision = 2
        await session.commit()

        transfer_feat = await octx_transfer_service.create_export_transfer(
            session,
            src.id,
            version="1.0.0-feature.1",
            job_queue=job_queue,
        )
        assert (transfer_feat.checkpoint or {}).get("selected_version") == "1.0.0-feature.1"


# ---------------------------------------------------------------------------
# 5. DUP-12 & DUP-19: Unified Secret Redaction & prompt_only Response Format
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dup12_and_dup19_unified_redaction_and_prompt_only_strips_response_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Single canonical redact_secrets shared between llm.py and sandbox.py
    assert hasattr(llm_module, "redact_secrets")
    assert sandbox_module.redact_secrets is llm_module.redact_secrets

    sample = (
        "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1MSJ9.sig987654 "
        "mcp=ctm_mcp_abcdef1234567890 "
        "pub=pk-live_1234567890abcdef "
        "priv=rk-live_1234567890abcdef "
        "password=SuperSecretPassword!99 "
        "url=https://admin:dbPass123@internal.db.local:5432/sag"
    )
    for redacted in (sandbox_module.redact_secrets(sample), sanitize_llm_error_message(sample)):
        assert "eyJhbGciOiJIUzI1NiJ9" not in redacted
        assert "ctm_mcp_abcdef1234567890" not in redacted
        assert "pk-live_1234567890abcdef" not in redacted
        assert "rk-live_1234567890abcdef" not in redacted
        assert "SuperSecretPassword!99" not in redacted
        assert "admin:dbPass123" not in redacted
        assert "[REDACTED]" in redacted

    # 2) DUP-19: prompt_only strips response_format before LiteLLM calls
    seen_kwargs: list[dict] = []

    async def fake_litellm(**kwargs):
        seen_kwargs.append(dict(kwargs))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
            usage=None,
        )

    monkeypatch.setattr(llm_module, "_litellm_completion", fake_litellm)
    client = LLMClient(
        Settings(
            _env_file=None,
            llm_provider="openai",
            llm_api_key="sk-test",
            llm_model="gpt-4o-mini",
            llm_structured_output_mode="prompt_only",
        )
    )
    out = await client.complete(
        [{"role": "user", "content": "return json"}],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "test", "schema": {"type": "object"}},
        },
    )
    assert out == '{"ok": true}'
    assert len(seen_kwargs) == 1
    assert "response_format" not in seen_kwargs[0]


# ---------------------------------------------------------------------------
# 6. CH-21: OpenAI Grounding Tool Set, [Rn]/Identifier/Year Sync, Progressive Flag
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["read_document_section", "expand_evidence", "list_documents", "execute_code"])
async def test_ch21_openai_buffers_and_grounds_all_knowledge_and_operational_tools(
    monkeypatch: pytest.MonkeyPatch, tool_name: str
) -> None:
    agent = SimpleNamespace(id="agent-w4a", name="Tester", persona={})
    monkeypatch.setattr(openai_api.svc, "get_agent", AsyncMock(return_value=agent))
    monkeypatch.setattr(openai_api.svc, "resolve_sources", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        openai_api.svc,
        "build_ask_context",
        lambda **_kwargs: AskPlan(
            query="q",
            user_message_id="u-1",
            messages=[{"role": "user", "content": "q"}],
            citations=[],
            session_citations=[],
            route_decision={"coarse_intent": "KNOWLEDGE", "degraded": False},
        ),
    )

    # Streaming: TOOL_STARTED for any knowledge/operational tool activates buffering so unverified text doesn't leak
    async def fake_stream(*_args, **_kwargs):
        yield AgentStreamEvent(
            type=EventType.RUN_STARTED.value,
            data={"payload": {"grounding_required": False}},
        )
        yield AgentStreamEvent(
            type=EventType.TOOL_STARTED.value,
            data={"payload": {"name": tool_name}},
        )
        yield AgentStreamEvent(
            type=EventType.MESSAGE_DELTA.value,
            data={"payload": {"delta": "Unverified draft claim [R99]."}},
        )
        yield AgentStreamEvent(
            type=EventType.RUN_COMPLETED.value,
            data={"payload": {"output": "Verified final answer [R1].", "citations": []}},
        )

    monkeypatch.setattr(openai_api.agent_service, "generate_stream", fake_stream)
    req = openai_api.ChatCompletionRequest(
        messages=[openai_api.ChatMessage(role="user", content="q")],
        stream=True,
    )
    resp = await openai_api.chat_completions(
        agent_id="agent-w4a",
        body=req,
        _user=SimpleNamespace(name="User"),
        owner_key="owner-1",
        principal=_principal(),
        session=SimpleNamespace(),
        engine_manager=SimpleNamespace(),
        llm=SimpleNamespace(configured=True),
        tool_registry=SimpleNamespace(),
        agent_runtime=SimpleNamespace(),
    )
    chunks = [chunk async for chunk in resp.body_iterator]
    body_text = "".join(c.decode() if isinstance(c, bytes) else c for c in chunks)
    assert "Unverified draft claim" not in body_text
    assert "[R99]" not in body_text
    assert "Verified final answer [R1]." in body_text

    # Non-streaming incomplete grounded run (no RUN_COMPLETED) must also fail-closed with empty content
    async def fake_incomplete(*_args, **_kwargs):
        yield AgentStreamEvent(
            type=EventType.RUN_STARTED.value,
            data={"payload": {"grounding_required": False}},
        )
        yield AgentStreamEvent(
            type=EventType.TOOL_STARTED.value,
            data={"payload": {"name": tool_name}},
        )
        yield AgentStreamEvent(
            type=EventType.MESSAGE_DELTA.value,
            data={"payload": {"delta": "Unverified partial leak"}},
        )

    monkeypatch.setattr(openai_api.agent_service, "generate_stream", fake_incomplete)
    non_stream_res = await openai_api.chat_completions(
        agent_id="agent-w4a",
        body=openai_api.ChatCompletionRequest(
            messages=[openai_api.ChatMessage(role="user", content="q")],
            stream=False,
        ),
        _user=SimpleNamespace(name="User"),
        owner_key="owner-1",
        principal=_principal(),
        session=SimpleNamespace(),
        engine_manager=SimpleNamespace(),
        llm=SimpleNamespace(configured=True),
        tool_registry=SimpleNamespace(),
        agent_runtime=SimpleNamespace(),
    )
    assert non_stream_res["choices"][0]["message"]["content"] == ""


def test_ch21_openai_citation_scanner_handles_rn_ignores_identifiers_and_years() -> None:
    # 1) Complete and incomplete [Rn] operational markers are held
    flushed_r, pending_r = openai_api._split_unbuffered_citation_tail("Tasks overdue: 2 [R1].")
    assert flushed_r == "Tasks overdue: 2"
    assert pending_r == " [R1]."

    flushed_r_inc, pending_r_inc = openai_api._split_unbuffered_citation_tail("Tasks overdue: 2 [R")
    assert flushed_r_inc == "Tasks overdue: 2"
    assert pending_r_inc == " [R"

    flushed_r_comp, pending_r_comp = openai_api._split_unbuffered_citation_tail("Hybrid [1, R2] end")
    assert flushed_r_comp == "Hybrid"
    assert pending_r_comp == " [1, R2] end"

    # EOF resolution strips unverified [R99] cleanly
    resolved_eof = openai_api._resolve_turn_eof_pending(
        " [R99].", at_line_start=False, code_fence=None, has_prior_turn_text=True
    )
    assert "[R99]" not in resolved_eof

    # 2) Identifier-attached indexing like items[1] and arr[0] stream immediately and survive EOF
    for sample in ("Use items[1] to get second element", "Set arr[0] = 42", "Check items[1"):
        flushed_id, pending_id = openai_api._split_unbuffered_citation_tail(sample)
        assert flushed_id == sample
        assert pending_id == ""

    # 3) 4-digit prose years like [2026] stream immediately without holding or stripping
    year_sample = "Annual report [2026] shows growth"
    flushed_yr, pending_yr = openai_api._split_unbuffered_citation_tail(year_sample)
    assert flushed_yr == year_sample
    assert pending_yr == ""

    # 4) Unspaced CJK / Vietnamese non-ASCII prose citations MUST still be recognized (parity with Web parser)
    from sag_api.services import claim_repair_service as crs

    flushed_zh, pending_zh = openai_api._split_unbuffered_citation_tail("根据报告[1]，收入增长。")
    assert flushed_zh == "根据报告"
    assert pending_zh == "[1]，收入增长。"
    flushed_zh_inc, pending_zh_inc = openai_api._split_unbuffered_citation_tail("根据报告[1")
    assert flushed_zh_inc == "根据报告"
    assert pending_zh_inc == "[1"
    assert crs._extract_document_citation_numbers("根据报告[1]，ngân sách 500 tỷ[2]。items[88] arr[0]") == [1, 2]


@pytest.mark.asyncio
async def test_s12a_007_streaming_progressive_disabled_is_not_overridden_by_default_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def _noop_session():
        yield SimpleNamespace()

    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-1"))

    sec = RetrievedSection(
        section_id="su-1",
        chunk_id="su-1",
        search_unit_id="su-1",
        document_id="doc-1",
        document_version_id="ver-1",
        document_name="policy.md",
        source_id="src-1",
        source_config_id="cfg-1",
        heading="Leave Policy",
        content="Employees receive 15 days of annual leave.",
        score=0.92,
        page_from=1,
        page_to=1,
        anchor="p1",
        canonical_evidence_verified=True,
    )

    async def fake_retrieve(*_args, **_kwargs) -> SearchOutcome:
        return SearchOutcome(query="annual leave", sections=[sec], stats={})

    monkeypatch.setattr(search_unit_retrieval_service, "retrieve_search_unit_sections", fake_retrieve)

    class TwoTurnLLM:
        configured = True
        complete = AsyncMock(return_value='{"answerability": "answered", "supported": true}')

        async def stream_turn(
            self, request: ModelRequest, cancellation: CancellationToken
        ):
            del cancellation
            if request.turn == 1:
                yield ModelChunk(
                    tool_calls=(
                        ToolCall(id="c1", name="search_context", arguments={"query": "annual leave"}),
                    ),
                    finish_reason="tool_calls",
                    usage=Usage(input_tokens=50, output_tokens=10),
                )
            else:
                yield ModelChunk(text_delta="Employees receive ")
                yield ModelChunk(
                    text_delta="15 days of annual leave [1].",
                    finish_reason="stop",
                    usage=Usage(input_tokens=100, output_tokens=20),
                )

    reg = ToolRegistry()
    reg.register(SearchContextTool())

    def _plan() -> AskPlan:
        return AskPlan(
            query="How many days of annual leave?",
            user_message_id="u-s12a",
            messages=[
                {"role": "system", "content": "Assistant"},
                {"role": "user", "content": "How many days of annual leave?"},
            ],
            citations=[],
            route_decision={
                "coarse_intent": "KNOWLEDGE",
                "question_scope": "project",
                "memory_scope": "project_documents",
                "confidence": 0.95,
                "intent_flags": {"needs_retrieval": True},
            },
        )

    agent = SimpleNamespace(id="a-1", name="Bot", persona={}, is_default=True)

    # 1) Explicit streaming_progressive_enabled=False MUST buffer deltas until after MESSAGE_COMPLETED / verification
    monkeypatch.setattr(settings, "streaming_progressive_enabled", False)
    monkeypatch.setattr(settings, "cognitive_stream_verified_mode", "progressive_then_verify")
    async with AgentRuntime() as rt:
        events_disabled = [
            ev
            async for ev in agent_service.generate_stream(
                _noop_session,
                plan=_plan(),
                agent=agent,
                thread_id="t-off",
                engine_manager=SimpleNamespace(),
                llm=TwoTurnLLM(),
                tool_registry=reg,
                runtime=rt,
                knowledge_only=True,
                principal=_principal(),
            )
        ]
    types_disabled = [ev.type for ev in events_disabled]
    last_msg_done_idx = max(
        i for i, t in enumerate(types_disabled) if t == EventType.MESSAGE_COMPLETED.value
    )
    delta_indices_disabled = [
        i for i, t in enumerate(types_disabled) if t == EventType.MESSAGE_DELTA.value
    ]
    assert delta_indices_disabled, "Verified final deltas should still be emitted right before RUN_COMPLETED"
    assert all(i > last_msg_done_idx for i in delta_indices_disabled), (
        f"Unverified MESSAGE_DELTA leaked before MESSAGE_COMPLETED while streaming_progressive_enabled=False: {types_disabled}"
    )

    # 2) When streaming_progressive_enabled=True, live deltas DO stream before final MESSAGE_COMPLETED
    monkeypatch.setattr(settings, "streaming_progressive_enabled", True)
    async with AgentRuntime() as rt:
        events_enabled = [
            ev
            async for ev in agent_service.generate_stream(
                _noop_session,
                plan=_plan(),
                agent=agent,
                thread_id="t-on",
                engine_manager=SimpleNamespace(),
                llm=TwoTurnLLM(),
                tool_registry=reg,
                runtime=rt,
                knowledge_only=True,
                principal=_principal(),
            )
        ]
    types_enabled = [ev.type for ev in events_enabled]
    last_msg_done_enabled = max(
        i for i, t in enumerate(types_enabled) if t == EventType.MESSAGE_COMPLETED.value
    )
    delta_indices_enabled = [
        i for i, t in enumerate(types_enabled) if t == EventType.MESSAGE_DELTA.value
    ]
    assert any(i < last_msg_done_enabled for i in delta_indices_enabled), (
        f"Expected live MESSAGE_DELTA before MESSAGE_COMPLETED when streaming_progressive_enabled=True: {types_enabled}"
    )
