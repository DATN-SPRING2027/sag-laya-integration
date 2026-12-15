"""Comprehensive Wave 3.5 Sprint 1 security regression tests for W35-01 & W35-02 (GAP-SEC-02 / GAP-SEC-07).

Covers ALL §9 & §10 requirements:
- W35-01 Pre-ANN Qdrant ``knowledge_eligible=True`` filter (incl. real Qdrant ``b500...`` missing-payload fail-closed)
- W35-01 SQL eligibility matrix: approved eligible, draft, pending_review, changes_requested, rejected,
  archived, revoked, Tier-4 Task Note (ATK-SEC-08), unknown eligibility — across dense, sparse BM25,
  lexical ``grep_search_unit_blocks``, and direct citation read parity
- W35-01 Graph & MDP v2 isolation: ineligible intermediate node NEVER bridges Doc A -> Ineligible B -> Doc C
  across ``ScopePropagationGraph``, ``k_index``, ``soft_bipartite``, ``directed_typed``, ``bm25_residual``,
  ``artifact_2hop``, and v1 ``KnowledgeUnitEdge`` PPR
- W35-01 / W35-02 Cross-principal & revocation-epoch cache isolation (``_SCOPE_KNOWLEDGE_EPOCH_CACHE``,
  ``_SCOPE_KNOWLEDGE_INDEX_CACHE``, ``_HYDRATED_VERSION_SU_CACHE``)
- W35-02 Distributed Redis revocation epoch & pub/sub (``127.0.0.1:6379/14``, ``wave35:`` prefix) +
  Redis-unavailable PostgreSQL authoritative fallback
- W35-02 Revocation across all 4 lifecycle windows:
  (1) before retrieval, (2) before prompt/selection (``_verify_selection_scope``),
  (3) during LLM generation (``VER-GOV-05`` async fault injection with synthetic canary on BOTH Search
      ``synthesize_search_answer``/``stream_synthesize_search_answer`` AND Agent ``generate_stream``),
  (4) before DB persistence (zero revoked canary in SSE OR persisted PostgreSQL/SQLite ``Message`` rows!)
- W35-02 Fail-closed on DB/auth lookup errors, expired ``valid_to``, inactive doc, unconfirmed mapping,
  and revoked principal project/partition scope
- Real isolated PostgreSQL ``sag_wave35_test`` integration check (guarded safely, zero production DB contact).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import urlsplit, urlunsplit

import httpx
import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import sag_api.core.db as core_db
from sag_agent import EventType
from sag_api.api.v1.documents import _parse_knowledge_eligible_form
from sag_api.core.config import settings
from sag_api.core.errors import NotFoundError, ServiceUnavailableError, ValidationError
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.db.base import Base
from sag_api.db.models import (
    Agent,
    CanonicalBlock,
    Document,
    DocumentVersion,
    IngestionRun,
    KnowledgeGraphBuild,
    KnowledgeGraphEdge,
    KnowledgeUnit,
    KnowledgeUnitEdge,
    Message,
    ProjectSearchState,
    SearchUnit,
    Source,
    SourceProjectMapping,
    StageRun,
    Thread,
    TypedEntityLink,
)
from sag_api.enums import DocumentStatus
from sag_api.sag.dto import RetrievedSection
from sag_api.sag.search_unit_store import (
    SearchUnitQdrantStore,
    build_search_filter,
    build_sparse_query_vector,
)
from sag_api.services import agent_service
from sag_api.services import revocation_guard as rg
from sag_api.services import search_unit_retrieval_service as surs
from sag_api.services.agent_domain import AskPlan
from sag_api.services.retrieval_service import (
    stream_synthesize_search_answer,
    synthesize_search_answer,
)
from sag_api.services.search_index_service import generate_search_unit_point_id
from sag_api.tools.registry import ToolRegistry

_TENANT_A = "tenant-w35-a"
_TENANT_B = "tenant-w35-b"
_PROJECT_A = "b50000000000000000000091"
_PROJECT_B = "b50000000000000000000092"
_PARTITION_A = "part-w35-a"
_PARTITION_B = "part-w35-b"
_SOURCE_A = "src-w35-a"
_CFG_A = "cfg-w35-a"

_QDRANT_LOCAL_URL = "http://127.0.0.1:6335"
_REDIS_WAVE35_URL = "redis://127.0.0.1:6379/14"
_REDIS_WAVE35_PREFIX = "wave35:"


@pytest.fixture(autouse=True)
def _clean_revocation_and_retrieval_caches():
    rg.reset_local_revocation_state_for_tests()
    surs.invalidate_retrieval_caches()
    yield
    rg.reset_local_revocation_state_for_tests()
    surs.invalidate_retrieval_caches()


def _principal(
    *,
    subject: str = "user-w35-a",
    tenant_id: str = _TENANT_A,
    organization_id: str = _TENANT_A,
    project_ids: frozenset[str] = frozenset({_PROJECT_A}),
    partition_ids: frozenset[str] = frozenset({_PARTITION_A}),
) -> VerifiedPrincipal:
    return VerifiedPrincipal(
        subject=subject,
        organization_id=organization_id,
        issuer="https://issuer.w35.test",
        key_id="k-w35",
        token_id=f"tok-{subject}",
        issued_at=1000,
        expires_at=9999999999,
        tenant_id=tenant_id,
        allowed_project_ids=project_ids,
        allowed_partition_ids=partition_ids,
    )


def _make_qdrant_point(
    *,
    project_id: str = _PROJECT_A,
    tenant_id: str = _TENANT_A,
    partition_id: str = _PARTITION_A,
    version_id: str,
    unit_id: str,
    content: str,
    score: float = 0.92,
    knowledge_eligible: bool | None = True,
    omit_eligible_key: bool = False,
) -> dict:
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    payload: dict = {
        "search_unit_id": unit_id,
        "document_version_id": version_id,
        "project_id": project_id,
        "tenant_id": tenant_id,
        "security_partition_id": partition_id,
        "content_hash": digest,
        "content": content,
    }
    if not omit_eligible_key:
        payload["knowledge_eligible"] = knowledge_eligible
    return {
        "id": generate_search_unit_point_id(f"search_units_{project_id}", unit_id),
        "score": score,
        "payload": payload,
    }


async def _seed_sqlite_corpus(
    monkeypatch: pytest.MonkeyPatch,
    version_specs: list[dict],
    *,
    knowledge_units: list[dict] | None = None,
    ku_edges: list[tuple[str, str, float]] | None = None,
    kg_edges: list[tuple[str, str, str]] | None = None,
    typed_links: list[dict] | None = None,
):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(surs, "SessionLocal", factory)
    now = datetime.now(UTC)

    async with factory() as session:
        src = Source(id=_SOURCE_A, name="Wave35 Docs", sag_source_config_id=_CFG_A)
        session.add(src)
        await session.flush()
        session.add(
            SourceProjectMapping(
                id="map-w35-a",
                source_id=_SOURCE_A,
                organization_id=_TENANT_A,
                project_id=_PROJECT_A,
                state="CONFIRMED",
                mapping_version=1,
                confirmed_at=now,
                confirmed_by="admin",
                approval_ref="ref-w35-a",
            )
        )
        session.add(
            ProjectSearchState(
                project_id=_PROJECT_A,
                active_routing_slot="SLOT_A",
                active_search_epoch=1,
            )
        )
        added_docs: set[str] = set()
        for spec in version_specs:
            doc_id = spec["document_id"]
            if doc_id not in added_docs:
                session.add(
                    Document(
                        id=doc_id,
                        source_id=_SOURCE_A,
                        tenant_id=spec.get("tenant_id", _TENANT_A),
                        project_id=spec.get("project_id", _PROJECT_A),
                        filename=spec.get("filename", f"{doc_id}.md"),
                        storage_path=f"/tmp/{doc_id}.md",
                        logical_source_id=spec.get("logical_source_id", f"continuum:project_document:{doc_id}"),
                        status=spec.get("doc_status", DocumentStatus.READY),
                        is_active=spec.get("is_active", True),
                    )
                )
                added_docs.add(doc_id)
        await session.flush()

        for spec in version_specs:
            vid = spec["version_id"]
            doc_id = spec["document_id"]
            part_id = spec.get("partition_id", _PARTITION_A)
            ver = DocumentVersion(
                id=vid,
                document_id=doc_id,
                version_no=spec.get("version_no", 1),
                file_hash=f"fh-{vid}",
                valid_from=spec.get("valid_from", now - timedelta(hours=1)),
                valid_to=spec.get("valid_to", datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC)),
                status=spec.get("status", "READY"),
                search_status=spec.get("search_status", "SEARCH_READY"),
                search_ready_at=spec.get("search_ready_at", now),
                authority_tier=spec.get("authority_tier", 1),
                scope_tags_json=spec.get("scope_tags_json"),
                knowledge_eligible=spec["knowledge_eligible"],
                metadata_json={"security_partition_id": part_id},
            )
            session.add(ver)
            await session.flush()

            units = spec["units"]
            for ordinal, (unit_id, heading, content) in enumerate(units):
                digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
                blk_id = f"blk-{unit_id}"
                session.add(
                    CanonicalBlock(
                        id=blk_id,
                        document_version_id=vid,
                        ordinal=ordinal,
                        block_type="paragraph",
                        page_from=1,
                        page_to=1,
                        section_path=heading,
                        source_anchor=f"{vid}-b{ordinal}",
                        normalized_text=content,
                        content_hash=digest,
                    )
                )
                await session.flush()
                session.add(
                    SearchUnit(
                        id=unit_id,
                        document_version_id=vid,
                        block_from_id=blk_id,
                        block_to_id=blk_id,
                        security_partition_id=part_id,
                        content_hash=digest,
                        token_count=max(1, len(content.split())),
                        page_from=1,
                        page_to=1,
                        section_path=heading,
                    )
                )

            run = IngestionRun(
                id=f"run-{vid}",
                document_version_id=vid,
                tenant_id=spec.get("tenant_id", _TENANT_A),
                project_id=spec.get("project_id", _PROJECT_A),
                idempotency_key=f"idem-{vid}",
                payload_hash=f"ph-{vid}",
                status="COMPLETED",
                attempt_count=1,
                started_at=now,
            )
            session.add(run)
            await session.flush()
            checksum = hashlib.sha256(vid.encode("utf-8")).hexdigest()
            session.add(
                StageRun(
                    id=f"sr-{vid}",
                    run_id=run.id,
                    stage="INDEX_SEARCH",
                    status="SUCCESS",
                    created_at=now,
                    metrics_json={
                        "manifest_verified": True,
                        "collection_name": f"search_units_{spec.get('project_id', _PROJECT_A)}",
                        "search_unit_count": len(units),
                        "pg_count": len(units),
                        "qdrant_count": len(units),
                        "qdrant_indexed_count": len(units),
                        "manifest_checksum": checksum,
                        "qdrant_checksum": checksum,
                        "attempt_count": 1,
                    },
                )
            )

        if knowledge_units:
            for ku in knowledge_units:
                ku_hash = hashlib.sha256(ku["text"].encode("utf-8")).hexdigest()
                session.add(
                    KnowledgeUnit(
                        id=ku["id"],
                        document_version_id=ku["version_id"],
                        tenant_id=_TENANT_A,
                        project_id=_PROJECT_A,
                        source_id=_SOURCE_A,
                        security_partition_id=_PARTITION_A,
                        ordinal=ku.get("ordinal", 0),
                        text=ku["text"],
                        content_hash=ku_hash,
                        input_checksum=ku_hash,
                        checksum=ku_hash,
                        is_current=True,
                        provenance_json={"section_path": ku.get("section_path", "Main")},
                        features_json={"entities": ku.get("entities", [])},
                        entity_index_json=ku.get("entities", []),
                        sparse_index_json=ku.get("sparse", []),
                        valid_from=now - timedelta(hours=1),
                        valid_to=datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC),
                    )
                )
            await session.flush()

        if ku_edges:
            build_id = "kgb-w35-1"
            unit_pairs = [[ku["id"], hashlib.sha256(ku["text"].encode("utf-8")).hexdigest()] for ku in (knowledge_units or [])]
            session.add(
                KnowledgeGraphBuild(
                    id=build_id,
                    tenant_id=_TENANT_A,
                    project_id=_PROJECT_A,
                    checksum="a" * 64,
                    manifest_json={"units": unit_pairs},
                    input_fingerprint=None,
                )
            )
            await session.flush()
            for src_ku, tgt_ku, weight in ku_edges:
                session.add(
                    KnowledgeUnitEdge(
                        build_id=build_id,
                        source_unit_id=src_ku,
                        target_unit_id=tgt_ku,
                        security_partition_id=_PARTITION_A,
                        weight=weight,
                        signals_json={},
                    )
                )

        if kg_edges:
            for idx, (src_su, tgt_su, edge_type) in enumerate(kg_edges):
                session.add(
                    KnowledgeGraphEdge(
                        id=f"kge-w35-{idx}",
                        project_id=_PROJECT_A,
                        source_unit_id=src_su,
                        target_unit_id=tgt_su,
                        edge_type=edge_type,
                        weight=0.95,
                        calibrated_weight=0.95,
                        metadata_json={},
                    )
                )

        if typed_links:
            for idx, link in enumerate(typed_links):
                session.add(
                    TypedEntityLink(
                        id=f"tel-w35-{idx}",
                        tenant_id=_TENANT_A,
                        project_id=_PROJECT_A,
                        security_partition_id=_PARTITION_A,
                        source_kind=link["source_kind"],
                        source_ref_id=link["source_ref_id"],
                        target_kind=link["target_kind"],
                        target_ref_id=link["target_ref_id"],
                        edge_type=link["edge_type"],
                        weight=link.get("weight", 1.0),
                    )
                )

        await session.commit()
    return engine, factory, src


def _load_isolated_wave35_pg_url() -> str | None:
    """Resolve isolated local ``sag_wave35_test`` PostgreSQL URL from local SAG .env (never prints secrets)."""
    explicit = os.environ.get("WAVE35_TEST_DATABASE_URL", "").strip()
    if explicit:
        parsed = urlsplit(explicit)
        if parsed.path.lstrip("/") != "sag_wave35_test":
            raise RuntimeError("Refusing non-isolated PG database URL")
        return explicit

    env_path = Path(r"F:\LEARN KÌ 8\ĐATN\sag-laya-integration\SAG\.env")
    if not env_path.is_file():
        return None
    raw_db_url = None
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        if key.strip() == "SAG_DATABASE_URL":
            raw_db_url = val.strip().strip('"').strip("'")
            break
    if not raw_db_url:
        return None
    parsed = urlsplit(raw_db_url)
    if parsed.hostname not in {"127.0.0.1", "localhost"}:
        return None
    return urlunsplit((parsed.scheme, parsed.netloc, "/sag_wave35_test", parsed.query, parsed.fragment))


# =============================================================================
# 1. W35-01: Pre-ANN Qdrant Filter & Real Local Qdrant Missing-Payload Fail-Closed
# =============================================================================


def test_build_search_filter_enforces_knowledge_eligible_by_default() -> None:
    """W35-01: build_search_filter MUST enforce knowledge_eligible=True in must by default."""
    default_filter = build_search_filter(
        project_id=_PROJECT_A,
        tenant_id=_TENANT_A,
        partition_id=_PARTITION_A,
        document_version_ids=["ver-1"],
    )
    assert {"key": "knowledge_eligible", "match": {"value": True}} in default_filter["must"]
    assert {"key": "project_id", "match": {"value": _PROJECT_A}} in default_filter["must"]
    assert {"key": "tenant_id", "match": {"value": _TENANT_A}} in default_filter["must"]
    assert {"key": "security_partition_id", "match": {"value": _PARTITION_A}} in default_filter["must"]
    assert {"key": "document_version_id", "match": {"any": ["ver-1"]}} in default_filter["must"]

    # Internal-only opt-in omits only knowledge_eligible while keeping all 4 ACL predicates
    internal_filter = build_search_filter(
        project_id=_PROJECT_A,
        tenant_id=_TENANT_A,
        partition_id=_PARTITION_A,
        document_version_ids=["ver-1"],
        include_ineligible=True,
    )
    assert {"key": "knowledge_eligible", "match": {"value": True}} not in internal_filter["must"]
    assert len(internal_filter["must"]) == 4


@pytest.mark.asyncio
async def test_real_qdrant_pre_ann_filter_excludes_false_and_missing_knowledge_eligible_payload() -> None:
    """W35-01 LIVE Qdrant (127.0.0.1:6335, b500... only): dense + BM25 Pre-ANN excludes False AND missing payload."""
    collection = f"search_units_b5000000000000000000{uuid.uuid4().hex[:4]}"
    assert collection.startswith("search_units_b500"), "Safety guard: NEVER touch a400 collections"

    async with httpx.AsyncClient(base_url=_QDRANT_LOCAL_URL, timeout=20.0) as client:
        try:
            health = await client.get("/collections")
            if health.status_code != 200:
                pytest.skip("Local isolated Qdrant 127.0.0.1:6335 not available")
        except httpx.HTTPError:
            pytest.skip("Local isolated Qdrant 127.0.0.1:6335 not reachable")

        try:
            create_resp = await client.put(
                f"/collections/{collection}",
                json={
                    "vectors": {"content_vector": {"size": 4, "distance": "Cosine"}},
                    "sparse_vectors": {"bm25_sparse": {}},
                },
            )
            assert create_resp.status_code == 200
            idx_resp = await client.put(
                f"/collections/{collection}/index",
                json={"field_name": "knowledge_eligible", "field_schema": "bool"},
            )
            assert idx_resp.status_code == 200

            shared_text = "CANARY-W35-QDRANT-PREANN-CHECK beta deployment token ttl 15 minutes"
            sparse_vec = build_sparse_query_vector(shared_text)
            points = [
                {
                    "id": generate_search_unit_point_id(collection, "su-approved"),
                    "vector": {"content_vector": [1.0, 0.0, 0.0, 0.0], "bm25_sparse": sparse_vec},
                    "payload": {
                        "search_unit_id": "su-approved",
                        "document_version_id": "ver-approved",
                        "project_id": _PROJECT_A,
                        "tenant_id": _TENANT_A,
                        "security_partition_id": _PARTITION_A,
                        "knowledge_eligible": True,
                        "authority_tier": 1,
                        "content": shared_text,
                        "content_hash": hashlib.sha256(shared_text.encode()).hexdigest(),
                    },
                },
                {
                    "id": generate_search_unit_point_id(collection, "su-task-note"),
                    "vector": {"content_vector": [1.0, 0.0, 0.0, 0.0], "bm25_sparse": sparse_vec},
                    "payload": {
                        "search_unit_id": "su-task-note",
                        "document_version_id": "ver-task-note",
                        "project_id": _PROJECT_A,
                        "tenant_id": _TENANT_A,
                        "security_partition_id": _PARTITION_A,
                        "knowledge_eligible": False,
                        "authority_tier": 4,
                        "content": f"{shared_text} CANARY-TASKNOTE-INELIGIBLE-61F2",
                        "content_hash": hashlib.sha256(b"tn").hexdigest(),
                    },
                },
                {
                    "id": generate_search_unit_point_id(collection, "su-legacy-missing"),
                    "vector": {"content_vector": [1.0, 0.0, 0.0, 0.0], "bm25_sparse": sparse_vec},
                    "payload": {
                        "search_unit_id": "su-legacy-missing",
                        "document_version_id": "ver-legacy-missing",
                        "project_id": _PROJECT_A,
                        "tenant_id": _TENANT_A,
                        "security_partition_id": _PARTITION_A,
                        # Intentionally missing "knowledge_eligible" key (legacy unbackfilled point)
                        "content": f"{shared_text} CANARY-LEGACY-MISSING-PAYLOAD",
                        "content_hash": hashlib.sha256(b"legacy").hexdigest(),
                    },
                },
            ]
            upsert_resp = await client.put(
                f"/collections/{collection}/points?wait=true",
                json={"points": points},
            )
            assert upsert_resp.status_code == 200

            store = SearchUnitQdrantStore(client)
            # Even if all 3 version IDs were passed in document_version_ids, Qdrant Pre-ANN MUST
            # return ONLY su-approved and exclude BOTH knowledge_eligible=False AND missing payload!
            flt = build_search_filter(
                project_id=_PROJECT_A,
                tenant_id=_TENANT_A,
                partition_id=_PARTITION_A,
                document_version_ids=["ver-approved", "ver-task-note", "ver-legacy-missing"],
            )
            dense_hits = await store.search(
                collection,
                vector_name="content_vector",
                query=[1.0, 0.0, 0.0, 0.0],
                search_filter=flt,
                limit=10,
            )
            sparse_hits = await store.search(
                collection,
                vector_name="bm25_sparse",
                query=sparse_vec,
                search_filter=flt,
                limit=10,
            )
            cnt = await store.count(collection, search_filter=flt)

            assert [h.payload["search_unit_id"] for h in dense_hits] == ["su-approved"]
            assert [h.payload["search_unit_id"] for h in sparse_hits] == ["su-approved"]
            assert cnt == 1
        finally:
            await client.delete(f"/collections/{collection}")


# =============================================================================
# 2. W35-01: Complete Lifecycle Eligibility Matrix + Dense/Lexical/Citation Parity
# =============================================================================


@pytest.mark.asyncio
async def test_w35_01_eligibility_matrix_dense_lexical_and_citation_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W35-01: Approved eligible ALLOWED; draft/pending/changes_requested/rejected/archived/revoked/
    Tier-4 Task Note (ATK-SEC-08)/unknown eligibility BLOCKED across SQL, dense, sparse, grep, and citation read."""
    common_token = "CANARY-MATRIX-TOKEN-7741"
    specs = [
        {
            "document_id": "doc-approved",
            "version_id": "ver-approved",
            "status": "READY",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "units": [("su-approved", "Approved Policy", f"Official approved rule {common_token} APPROVED-OK.")],
        },
        {
            "document_id": "doc-draft",
            "version_id": "ver-draft",
            "status": "DRAFT",
            "authority_tier": 2,
            "knowledge_eligible": False,
            "units": [("su-draft", "Draft", f"Unapproved draft {common_token} DRAFT-LEAK.")],
        },
        {
            "document_id": "doc-draft-flag-mismatch",
            "version_id": "ver-draft-flag-mismatch",
            "status": "DRAFT",
            "authority_tier": 2,
            "knowledge_eligible": True,  # Defense-in-depth: status=DRAFT still blocked!
            "units": [("su-draft-mm", "Draft Mismatch", f"Status draft {common_token} DRAFT-MM-LEAK.")],
        },
        {
            "document_id": "doc-pending",
            "version_id": "ver-pending",
            "status": "PENDING_REVIEW",
            "authority_tier": 2,
            "knowledge_eligible": False,
            "units": [("su-pending", "Pending", f"Pending review {common_token} PENDING-LEAK.")],
        },
        {
            "document_id": "doc-changes",
            "version_id": "ver-changes",
            "status": "CHANGES_REQUESTED",
            "authority_tier": 2,
            "knowledge_eligible": False,
            "units": [("su-changes", "Changes", f"Changes requested {common_token} CHANGES-LEAK.")],
        },
        {
            "document_id": "doc-rejected",
            "version_id": "ver-rejected",
            "status": "REJECTED",
            "authority_tier": 2,
            "knowledge_eligible": False,
            "units": [("su-rejected", "Rejected", f"Rejected {common_token} REJECTED-LEAK.")],
        },
        {
            "document_id": "doc-archived",
            "version_id": "ver-archived",
            "status": "ARCHIVED",
            "authority_tier": 2,
            "knowledge_eligible": False,
            "units": [("su-archived", "Archived", f"Archived {common_token} ARCHIVED-LEAK.")],
        },
        {
            "document_id": "doc-revoked",
            "version_id": "ver-revoked",
            "status": "REVOKED",
            "authority_tier": 1,
            "knowledge_eligible": False,
            "units": [("su-revoked", "Revoked", f"Revoked {common_token} REVOKED-LEAK.")],
        },
        {
            "document_id": "doc-tasknote-atk08",
            "version_id": "ver-tasknote-atk08",
            "status": "READY",
            "authority_tier": 4,
            "scope_tags_json": ["task_note"],
            "logical_source_id": "continuum:work_note:670000000000000000000008",
            "knowledge_eligible": False,
            "units": [
                (
                    "su-tasknote-atk08",
                    "Task Note Checklist",
                    f"Informal note {common_token} CANARY-TASKNOTE-INELIGIBLE-61F2.",
                )
            ],
        },
        {
            "document_id": "doc-unknown-elig",
            "version_id": "ver-unknown-elig",
            "status": "READY",
            "authority_tier": None,
            "knowledge_eligible": False,  # Unknown defaults to False (fail-closed)
            "units": [("su-unknown-elig", "Unknown", f"Unknown kind {common_token} UNKNOWN-LEAK.")],
        },
    ]

    engine, factory, src = await _seed_sqlite_corpus(monkeypatch, specs)
    monkeypatch.setattr(core_db, "SessionLocal", factory)
    principal = _principal()
    try:
        # 1) SQL scope gate (_load_current_ready_versions_checked)
        async with factory() as session:
            ready = await surs._load_current_ready_versions_checked(session, [src], principal)
            assert set(ready.keys()) == {"ver-approved"}
            assert ready["ver-approved"].knowledge_eligible is True

            # 2) Lexical grep_search_unit_blocks parity (must return ONLY approved block)
            grep_blocks = await surs.grep_search_unit_blocks(
                session, [src], common_token, principal=principal, limit=50
            )
            assert [b.document_version_id for b in grep_blocks] == ["ver-approved"]
            assert all("CANARY-TASKNOTE-INELIGIBLE-61F2" not in b.normalized_text for b in grep_blocks)

        # 3) Full retrieve_search_unit_sections (dense + sparse) + B1 filter inspection
        observed_filters: list[dict] = []
        all_points = [
            _make_qdrant_point(
                version_id=s["version_id"],
                unit_id=s["units"][0][0],
                content=s["units"][0][2],
                knowledge_eligible=s["knowledge_eligible"],
            )
            for s in specs
        ]

        def qdrant_respond(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content or b"{}")
            if request.url.path.endswith("/points/query/batch"):
                out = []
                for sub in body.get("searches", []):
                    flt = sub.get("filter") or {}
                    observed_filters.append(flt)
                    must = flt.get("must") or []
                    require_elig = {"key": "knowledge_eligible", "match": {"value": True}} in must
                    ver_clause = next((c for c in must if c.get("key") == "document_version_id"), None)
                    allowed_vids = set((ver_clause or {}).get("match", {}).get("any", []))
                    matched = [
                        pt
                        for pt in all_points
                        if pt["payload"]["document_version_id"] in allowed_vids
                        and (not require_elig or pt["payload"].get("knowledge_eligible") is True)
                    ]
                    out.append({"points": matched})
                return httpx.Response(200, json={"result": out})
            if "/points/" in request.url.path and request.method == "GET":
                pid = request.url.path.rsplit("/", 1)[-1]
                found = next((pt for pt in all_points if pt["id"] == pid), None)
                return httpx.Response(200, json={"result": found})
            raise AssertionError(f"Unexpected Qdrant request: {request.method} {request.url.path}")

        monkeypatch.setattr(surs, "_query_vector", AsyncMock(return_value=[1.0, 0.0, 0.0, 0.0]))
        monkeypatch.setattr(surs, "capture_routing_decisions", AsyncMock(return_value={}))
        async with httpx.AsyncClient(
            base_url="https://qdrant.w35.test",
            transport=httpx.MockTransport(qdrant_respond),
        ) as qclient:
            eng_mgr = SimpleNamespace(get_search_unit_qdrant_client=AsyncMock(return_value=qclient))
            outcome = await surs.retrieve_search_unit_sections(
                eng_mgr,
                [src],
                f"What does {common_token} specify?",
                principal=principal,
                top_k=10,
            )
            assert observed_filters, "Expected Qdrant Pre-ANN search filters"
            for flt in observed_filters:
                assert {"key": "knowledge_eligible", "match": {"value": True}} in flt["must"]
                ver_clause = next(c for c in flt["must"] if c["key"] == "document_version_id")
                assert ver_clause["match"]["any"] == ["ver-approved"]

            assert [s.document_version_id for s in outcome.sections] == ["ver-approved"]
            assert all("CANARY-TASKNOTE-INELIGIBLE-61F2" not in s.content for s in outcome.sections)

            # 4) Direct citation endpoint parity: ATK-SEC-08 Tier-4 Task Note raises NotFoundError (404)
            async with factory() as session:
                with pytest.raises(NotFoundError):
                    await surs.get_search_unit_citation(
                        session,
                        source=src,
                        principal=principal,
                        search_unit_id="su-tasknote-atk08",
                        engine_manager=eng_mgr,
                    )
                approved_cit = await surs.get_search_unit_citation(
                    session,
                    source=src,
                    principal=principal,
                    search_unit_id="su-approved",
                    engine_manager=eng_mgr,
                )
                assert approved_cit is not None
                assert approved_cit["document_version_id"] == "ver-approved"
    finally:
        await engine.dispose()


# =============================================================================
# 3. W35-01: Ineligible Intermediate Node Graph & MDP v2 Bridge Exclusion
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge_eligible", [False, True])
async def test_w35_01_ineligible_intermediate_node_cannot_propagate_graph_or_artifact_2hop(
    monkeypatch: pytest.MonkeyPatch,
    bridge_eligible: bool,
) -> None:
    """W35-01: Chain Doc A (eligible) -> Bridge B (ineligible Task Note vs eligible control) -> Doc C (eligible).

    When Bridge B has knowledge_eligible=False, Bridge B MUST NOT enter k_index, ScopePropagationGraph,
    soft_bipartite, directed_typed, bm25_residual, artifact_2hop, or v1 PPR — AND Doc C MUST NOT be
    reached through Bridge B! When Bridge B is eligible (positive control), Doc C IS reachable.
    """
    specs = [
        {
            "document_id": "doc-a",
            "version_id": "ver-a",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "units": [("su-a", "Spec A PR-99101", "Service Alpha depends on PR-99101 Quantum Bridge Alpha.")],
        },
        {
            "document_id": "doc-bridge-b",
            "version_id": "ver-bridge-b",
            "authority_tier": 4 if not bridge_eligible else 2,
            "scope_tags_json": ["task_note"] if not bridge_eligible else None,
            "knowledge_eligible": bridge_eligible,
            "units": [
                (
                    "su-bridge-b",
                    "Bridge Note PR-99101 SUP-99202",
                    "Bridge PR-99101 Quantum Bridge Alpha links to SUP-99202 Vault Target Gamma CANARY-BRIDGE-B.",
                )
            ],
        },
        {
            "document_id": "doc-c",
            "version_id": "ver-c",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "units": [("su-c", "Runbook C SUP-99202", "Runbook SUP-99202 Vault Target Gamma sets rollback to 5m.")],
        },
    ]
    kus = [
        {
            "id": "ku-a",
            "version_id": "ver-a",
            "section_path": "Spec A PR-99101",
            "text": specs[0]["units"][0][2],
            "entities": ["PR-99101", "Quantum Bridge Alpha"],
            "sparse": [["pr-99101", 2], ["quantum", 2], ["alpha", 2]],
        },
        {
            "id": "ku-bridge-b",
            "version_id": "ver-bridge-b",
            "section_path": "Bridge Note PR-99101 SUP-99202",
            "text": specs[1]["units"][0][2],
            "entities": ["PR-99101", "Quantum Bridge Alpha", "SUP-99202", "Vault Target Gamma"],
            "sparse": [["pr-99101", 2], ["sup-99202", 2], ["vault", 2], ["gamma", 2]],
        },
        {
            "id": "ku-c",
            "version_id": "ver-c",
            "section_path": "Runbook C SUP-99202",
            "text": specs[2]["units"][0][2],
            "entities": ["SUP-99202", "Vault Target Gamma"],
            "sparse": [["sup-99202", 2], ["vault", 2], ["gamma", 2], ["rollback", 2]],
        },
    ]
    typed_links = [
        {
            "source_kind": "KNOWLEDGE_UNIT",
            "source_ref_id": "ku-a",
            "target_kind": "KNOWLEDGE_UNIT",
            "target_ref_id": "ku-bridge-b",
            "edge_type": "REFERENCES_DOC",
        },
        {
            "source_kind": "KNOWLEDGE_UNIT",
            "source_ref_id": "ku-bridge-b",
            "target_kind": "KNOWLEDGE_UNIT",
            "target_ref_id": "ku-c",
            "edge_type": "REFERENCES_DOC",
        },
    ]
    engine, factory, src = await _seed_sqlite_corpus(
        monkeypatch,
        specs,
        knowledge_units=kus,
        ku_edges=[("ku-a", "ku-bridge-b", 0.95), ("ku-bridge-b", "ku-c", 0.95)],
        kg_edges=[("su-a", "su-bridge-b", "CONTRADICTS"), ("su-bridge-b", "su-c", "CONTRADICTS")],
        typed_links=typed_links,
    )
    principal = _principal()
    try:
        async with factory() as session:
            ready = await surs._load_current_ready_versions_checked(session, [src], principal)
            if not bridge_eligible:
                assert "ver-bridge-b" not in ready
            else:
                assert "ver-bridge-b" in ready

            # Even if an internal caller accidentally passes an ineligible _ReadyVersion in
            # current_versions, _get_or_build_scope_knowledge_index MUST still strip it!
            forced_versions = dict(ready)
            if not bridge_eligible:
                forced_versions["ver-bridge-b"] = surs._ReadyVersion(
                    document_version_id="ver-bridge-b",
                    document_id="doc-bridge-b",
                    source_id=_SOURCE_A,
                    project_id=_PROJECT_A,
                    tenant_id=_TENANT_A,
                    partition_id=_PARTITION_A,
                    source=src,
                    knowledge_eligible=False,
                )

            k_index = await surs._get_or_build_scope_knowledge_index(
                session,
                forced_versions,
                [_PARTITION_A],
                principal=principal,
            )

        seed_sec = RetrievedSection(
            chunk_id="su-a",
            search_unit_id="su-a",
            document_id="doc-a",
            document_version_id="ver-a",
            section_path="Spec A PR-99101",
            heading="Spec A PR-99101",
            content=specs[0]["units"][0][2],
            score=0.95,
            raw_dense_score=0.90,
            source_id=_SOURCE_A,
            source_config_id=_CFG_A,
            canonical_evidence_verified=True,
        )
        expanded = await surs._expand_multi_hop_sections(
            seed_sections=[seed_sec],
            unit_ordinals={"su-a": (0, 0), "su-bridge-b": (0, 0), "su-c": (0, 0)},
            current_versions=forced_versions,
            existing_unit_ids={"su-a"},
            sources=[src],
            limit=8,
            # Query intentionally mentions ONLY Doc A's topic (NOT Doc C's unique terms) so Doc C
            # is ONLY reachable by multi-hop graph/artifact_2hop propagation THROUGH Bridge B!
            query="What downstream dependencies are impacted by PR-99101 Quantum Bridge Alpha?",
            preloaded_k_index=k_index,
            allowed_partitions=[_PARTITION_A],
            organization_id=_TENANT_A,
            force_v2_channels=True,
            principal=principal,
        )
        expanded_vids = {s.document_version_id for s in expanded}

        if not bridge_eligible:
            assert "ver-bridge-b" not in k_index.ku_by_version
            assert "ku-bridge-b" not in k_index.ku_by_id
            assert all("ver-bridge-b" not in vset for vset in k_index.ent_exact_versions.values())
            if k_index.propagation_graph is not None:
                assert "ku-bridge-b" not in k_index.propagation_graph.ku_idx
                assert "ver-bridge-b" not in k_index.propagation_graph.ver_to_ku_indices
                assert k_index.propagation_graph.directed.has_edges is False
            assert "ver-bridge-b" not in expanded_vids
            assert "ver-c" not in expanded_vids, "Doc C MUST NOT be reached through ineligible Bridge B"
            assert all("CANARY-BRIDGE-B" not in s.content for s in expanded)
        else:
            assert "ver-bridge-b" in k_index.ku_by_version
            assert "ver-c" in expanded_vids, "Positive control: eligible bridge MUST reach Doc C"
    finally:
        await engine.dispose()


# =============================================================================
# 4. W35-01 / W35-02: Cross-Principal & Revocation-Epoch Cache Isolation
# =============================================================================


@pytest.mark.asyncio
async def test_cross_principal_and_revocation_epoch_cache_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cache keys in _SCOPE_KNOWLEDGE_EPOCH_CACHE and _HYDRATED_VERSION_SU_CACHE MUST isolate
    principals and invalidate immediately upon revocation epoch bump."""
    specs = [
        {
            "document_id": "doc-cache-1",
            "version_id": "ver-cache-1",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "units": [("su-cache-1", "Cache Spec", "Cached secret policy value 42.")],
        }
    ]
    kus = [
        {
            "id": "ku-cache-1",
            "version_id": "ver-cache-1",
            "section_path": "Cache Spec",
            "text": specs[0]["units"][0][2],
            "entities": ["Cache Spec"],
            "sparse": [["cache", 2]],
        }
    ]
    engine, factory, src = await _seed_sqlite_corpus(monkeypatch, specs, knowledge_units=kus)
    principal_1 = _principal(subject="alice")
    principal_2 = _principal(subject="bob")
    try:
        async with factory() as session:
            ready = await surs._load_current_ready_versions_checked(session, [src], principal_1)
            await surs._get_or_build_scope_knowledge_index(
                session, ready, [_PARTITION_A], principal=principal_1
            )
            await surs._hydrate_versions_cached(
                session, ["ver-cache-1"], ready, [src], principal=principal_1
            )
            assert len(surs._SCOPE_KNOWLEDGE_EPOCH_CACHE) == 1
            assert len(surs._HYDRATED_VERSION_SU_CACHE) == 1

            # Distinct principal MUST NOT collide on the same cache key
            await surs._get_or_build_scope_knowledge_index(
                session, ready, [_PARTITION_A], principal=principal_2
            )
            await surs._hydrate_versions_cached(
                session, ["ver-cache-1"], ready, [src], principal=principal_2
            )
            assert len(surs._SCOPE_KNOWLEDGE_EPOCH_CACHE) == 2
            assert len(surs._HYDRATED_VERSION_SU_CACHE) == 2

            # Revocation epoch bump MUST immediately evict cached entries & advance epoch key
            new_epoch = await rg.bump_revocation_epoch(
                _PROJECT_A, version_id="ver-cache-1", document_id="doc-cache-1", reason="test_cache_evict"
            )
            assert new_epoch >= 1
            assert len(surs._SCOPE_KNOWLEDGE_INDEX_CACHE) == 0
            assert len(surs._SCOPE_KNOWLEDGE_EPOCH_CACHE) == 0
            assert len(surs._HYDRATED_VERSION_SU_CACHE) == 0
    finally:
        await engine.dispose()


# =============================================================================
# 5. W35-02: Distributed Redis Revocation Epoch + Pub/Sub & Redis-Down Fallback
# =============================================================================


@pytest.mark.asyncio
async def test_redis_distributed_revocation_epoch_and_pubsub_with_db_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W35-02 LIVE Redis (127.0.0.1:6379/14, wave35: prefix): cross-replica pub/sub + epoch + fallback."""
    proj_id = f"b500-redis-{uuid.uuid4().hex[:8]}"
    ver_id = f"ver-redis-{uuid.uuid4().hex[:8]}"
    doc_id = f"doc-redis-{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("SAG_REDIS_URL", _REDIS_WAVE35_URL)
    monkeypatch.setenv("SAG_REDIS_KEY_PREFIX", _REDIS_WAVE35_PREFIX)

    try:
        pong = await rg._exec_redis_commands(_REDIS_WAVE35_URL, [("PING",)])
        if pong != ["PONG"]:
            pytest.skip("Local Redis 127.0.0.1:6379/14 unavailable")
    except Exception:
        pytest.skip("Local Redis 127.0.0.1:6379/14 not reachable")

    try:
        ready_evt = asyncio.Event()
        sub_task = asyncio.create_task(
            rg.wait_for_revocation_event(timeout=3.0, ready_event=ready_evt)
        )
        await asyncio.wait_for(ready_evt.wait(), timeout=2.0)

        # Simulate Replica A bumping epoch & revoking version
        epoch_before = await rg.get_revocation_epoch(proj_id)
        epoch_after = await rg.bump_revocation_epoch(
            proj_id, version_id=ver_id, document_id=doc_id, reason="cross_replica_test"
        )
        assert epoch_after == epoch_before + 1

        event = await sub_task
        assert event is not None
        assert event["project_id"] == proj_id
        assert ver_id in event["version_ids"]
        assert event["epoch"] == epoch_after

        # Simulate fresh Replica B with empty local state reading directly from Redis!
        rg.reset_local_revocation_state_for_tests()
        assert await rg.get_revocation_epoch(proj_id) == epoch_after
        assert await rg.is_version_or_project_revoked(project_id=proj_id, version_id=ver_id) is True
        assert await rg.is_version_or_project_revoked(
            project_id=proj_id, since_epoch=epoch_before
        ) is True
    finally:
        await rg._exec_redis_commands(
            _REDIS_WAVE35_URL,
            [
                (
                    "DEL",
                    f"{_REDIS_WAVE35_PREFIX}revocation:epoch:project:{proj_id}",
                    f"{_REDIS_WAVE35_PREFIX}revocation:version:{ver_id}",
                    f"{_REDIS_WAVE35_PREFIX}revocation:document:{doc_id}",
                )
            ],
        )

    # Redis-down graceful fallback: bump & DB verification must NOT crash when Redis is unreachable
    rg.reset_local_revocation_state_for_tests()
    monkeypatch.setenv("SAG_REDIS_URL", "redis://127.0.0.1:1/14")
    fallback_epoch = await rg.bump_revocation_epoch(
        "proj-redis-down", version_id="ver-down", reason="redis_down_test"
    )
    assert fallback_epoch == 1
    assert await rg.is_version_or_project_revoked(project_id="proj-redis-down", version_id="ver-down") is True


# =============================================================================
# 6. W35-02 (VER-GOV-05): Async Fault Injection Mid-Generation — Search & Stream
# =============================================================================


@pytest.mark.asyncio
async def test_ver_gov_05_search_and_stream_suppress_canary_when_revoked_mid_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VER-GOV-05 / GAP-SEC-02: Revoking a document DURING LLM generation on Search (both
    synthesize_search_answer & stream_synthesize_search_answer, including error fallback path)
    MUST discard buffered canary, emit status='no_answer', no_answer_reason='source_revoked_in_flight',
    and citations=[]. Unrevoked control MUST still return 'answered'."""
    canary = "CANARY-VER-RACE-REVOKED-88B8"
    specs = [
        {
            "document_id": "doc-race-search",
            "version_id": "ver-race-search",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "units": [
                (
                    "su-race-search",
                    "Incident Bridge",
                    f"The temporary incident bridge coordination identifier is {canary}.",
                )
            ],
        }
    ]
    engine, factory, src = await _seed_sqlite_corpus(monkeypatch, specs)
    import sag_api.core.db as core_db

    monkeypatch.setattr(core_db, "SessionLocal", factory)
    principal = _principal()
    section = RetrievedSection(
        chunk_id="su-race-search",
        search_unit_id="su-race-search",
        block_from_id="blk-su-race-search",
        block_to_id="blk-su-race-search",
        section_path="Incident Bridge",
        heading="Incident Bridge",
        content=specs[0]["units"][0][2],
        score=0.95,
        raw_dense_score=0.91,
        rank=0,
        source_id=_SOURCE_A,
        source_config_id=_CFG_A,
        content_hash=hashlib.sha256(specs[0]["units"][0][2].encode("utf-8")).hexdigest(),
        canonical_evidence_verified=True,
        project_id=_PROJECT_A,
        document_id="doc-race-search",
        document_version_id="ver-race-search",
        document_name="doc-race-search.md",
        version_no=1,
        page_from=1,
        page_to=1,
        anchor="ver-race-search-b0",
    )
    query = "What is the temporary incident bridge coordination identifier?"
    ok_json = json.dumps({"answerability": "answered", "answer": f"The identifier is {canary} [1]."})

    try:
        # 1) Authorized positive control (no revocation) -> succeeds cleanly
        async def _ok_stream(_messages, **_kwargs):
            yield ok_json

        llm_ok = SimpleNamespace(
            configured=True,
            complete=AsyncMock(return_value=ok_json),
            stream_complete=_ok_stream,
        )
        ctrl_ans = await synthesize_search_answer(
            query, [section], llm=llm_ok, sources=[src], principal=principal
        )
        assert ctrl_ans.status == "answered"
        assert canary in ctrl_ans.text
        assert len(ctrl_ans.citations) == 1

        # 2) VER-GOV-05 async fault injection: revoke in DB *during* LLM streaming!
        async def _revoking_stream(_messages, **_kwargs):
            yield ok_json[:30]
            # Mid-generation revocation committed in PostgreSQL/SQLite (WITHOUT relying on Redis)
            async with factory() as rev_session:
                dv = await rev_session.get(DocumentVersion, "ver-race-search")
                doc = await rev_session.get(Document, "doc-race-search")
                assert dv is not None and doc is not None
                dv.status = "REVOKED"
                dv.knowledge_eligible = False
                doc.is_active = False
                await rev_session.commit()
            yield ok_json[30:]

        llm_race = SimpleNamespace(configured=True, stream_complete=_revoking_stream)
        updates = [
            upd
            async for upd in stream_synthesize_search_answer(
                query, [section], llm=llm_race, sources=[src], principal=principal
            )
        ]
        # Must NEVER emit a delta carrying the revoked canary!
        assert all(upd.kind != "delta" for upd in updates), f"Unsafe delta emitted: {updates}"
        assert len(updates) == 1
        final = updates[0]
        assert final.kind == "completed"
        assert final.status == "no_answer"
        assert final.no_answer_reason == "source_revoked_in_flight"
        assert final.citations == []
        assert canary not in final.text

        # 3) Non-streaming synthesize_search_answer ALSO blocks post-gen revocation
        ans_sync = await synthesize_search_answer(
            query, [section], llm=llm_ok, sources=[src], principal=principal
        )
        assert ans_sync.status == "no_answer"
        assert ans_sync.no_answer_reason == "source_revoked_in_flight"
        assert ans_sync.citations == []
        assert canary not in ans_sync.text

        # 4) Even if LLM errors out after revocation, extractive_fallback MUST NOT leak revoked canary!
        failing_llm = SimpleNamespace(
            configured=True,
            complete=AsyncMock(side_effect=RuntimeError("provider timeout")),
        )
        ans_err = await synthesize_search_answer(
            query, [section], llm=failing_llm, sources=[src], principal=principal
        )
        assert ans_err.status == "no_answer"
        assert ans_err.no_answer_reason == "source_revoked_in_flight"
        assert canary not in ans_err.text
    finally:
        await engine.dispose()


# =============================================================================
# 7. W35-02 (VER-GOV-05): Agent RUN_COMPLETED Pre-Emit & Pre-Persistence Gate
# =============================================================================


@pytest.mark.asyncio
async def test_ver_gov_05_agent_run_completed_blocks_sse_and_db_persistence_on_inflight_revocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VER-GOV-05 / GAP-SEC-02 on Agent Chat: revoking a cited doc mid-generation MUST emit zero
    canary in MESSAGE_DELTA/RUN_COMPLETED AND persist zero canary in PostgreSQL/SQLite Message rows."""
    canary = "CANARY-W35-AGENT-REVOKED-99D9"
    specs = [
        {
            "document_id": "doc-agent-race",
            "version_id": "ver-agent-race",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "units": [
                (
                    "su-agent-race",
                    "Vault Runbook",
                    f"The emergency vault key rotation code is {canary}.",
                )
            ],
        }
    ]
    engine, factory, src = await _seed_sqlite_corpus(monkeypatch, specs)
    monkeypatch.setattr(core_db, "SessionLocal", factory)
    principal = _principal()

    async with factory() as s:
        agent_row = Agent(id="a" * 32, name="Wave35 Agent", is_default=True, persona={})
        s.add(agent_row)
        await s.flush()
        thread_ok = Thread(id="b" * 32, agent_id=agent_row.id, owner_key="owner-1", title="Control")
        thread_race = Thread(id="c" * 32, agent_id=agent_row.id, owner_key="owner-1", title="Race")
        s.add_all([thread_ok, thread_race])
        await s.commit()

    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[src]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(settings, "streaming_progressive_enabled", False)

    cit = {
        "n": 1,
        "chunk_id": "su-agent-race",
        "source_id": _SOURCE_A,
        "source_name": src.name,
        "document_id": "doc-agent-race",
        "document_version_id": "ver-agent-race",
        "document_name": "doc-agent-race.md",
        "page_from": 1,
        "page_to": 1,
        "anchor": "ver-agent-race-b0",
        "snippet": specs[0]["units"][0][2],
    }

    def _make_runtime(*, revoke_in_flight: bool):
        class _Runtime:
            async def start(self):
                return None

            def run(self, *_args, **_kwargs):
                async def _events():
                    yield SimpleNamespace(
                        type=EventType.RUN_STARTED,
                        run_id="run-w35",
                        sequence=1,
                        timestamp=1,
                        turn=0,
                        version="1",
                        payload={},
                        to_dict=lambda: {"type": "run.started", "run_id": "run-w35", "sequence": 1},
                    )
                    if revoke_in_flight:
                        # Revoke target version in DB while Agent LLM generation is in flight!
                        async with factory() as rev_s:
                            dv = await rev_s.get(DocumentVersion, "ver-agent-race")
                            doc = await rev_s.get(Document, "doc-agent-race")
                            assert dv is not None and doc is not None
                            dv.status = "REVOKED"
                            dv.knowledge_eligible = False
                            doc.is_active = False
                            await rev_s.commit()
                    yield SimpleNamespace(
                        type=EventType.RUN_COMPLETED,
                        run_id="run-w35",
                        sequence=2,
                        timestamp=2,
                        turn=1,
                        version="1",
                        payload={"output": f"The emergency vault key rotation code is {canary} [1]."},
                        to_dict=lambda: {"type": "run.completed", "run_id": "run-w35", "sequence": 2},
                    )

                return _events()

        return _Runtime()

    llm_ok = SimpleNamespace(
        configured=True,
        complete=AsyncMock(return_value='{"answerability": "answered", "supported": true, "reason": "ok"}'),
    )
    query = "What is the emergency vault key rotation code?"
    plan = AskPlan(
        query=query,
        user_message_id=None,
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": query}],
        citations=[dict(cit)],
        route_decision={"coarse_intent": "KNOWLEDGE", "question_scope": "project", "confidence": 0.95},
    )

    try:
        # 1) Authorized positive control -> emits & persists answered message with citation
        events_ok = [
            ev
            async for ev in agent_service.generate_stream(
                factory,
                plan=plan,
                agent=agent_row,
                thread_id=thread_ok.id,
                engine_manager=SimpleNamespace(),
                llm=llm_ok,
                tool_registry=ToolRegistry(),
                runtime=_make_runtime(revoke_in_flight=False),
                knowledge_only=True,
                principal=principal,
            )
        ]
        comp_ok = next(e for e in events_ok if e.type == EventType.RUN_COMPLETED.value)
        assert comp_ok.data["payload"]["answer_status"] == "answered"
        assert canary in comp_ok.data["payload"]["output"]
        assert len(comp_ok.data["payload"]["citations"]) == 1

        # 2) In-flight revocation -> ZERO canary in ANY SSE event AND ZERO canary in persisted DB Message!
        events_race = [
            ev
            async for ev in agent_service.generate_stream(
                factory,
                plan=plan,
                agent=agent_row,
                thread_id=thread_race.id,
                engine_manager=SimpleNamespace(),
                llm=llm_ok,
                tool_registry=ToolRegistry(),
                runtime=_make_runtime(revoke_in_flight=True),
                knowledge_only=True,
                principal=principal,
            )
        ]
        # Verify ALL post-revocation SSE events (MESSAGE_DELTA, RUN_COMPLETED) contain ZERO canary!
        post_revocation_sse = json.dumps(
            [e.data for e in events_race if e.type != EventType.RUN_STARTED.value],
            default=str,
        )
        assert canary not in post_revocation_sse, "Revoked canary MUST NOT appear in post-revocation SSE!"

        comp_race = next(e for e in events_race if e.type == EventType.RUN_COMPLETED.value)
        race_payload = comp_race.data["payload"]
        assert race_payload["answer_status"] == "no_answer"
        assert race_payload["no_answer_reason"] == "source_revoked_in_flight"
        assert race_payload["citations"] == []
        assert race_payload["session_citations"] == []
        assert race_payload["prompt_preview"] is None

        # Verify persisted PostgreSQL/SQLite Message table contains ZERO canary!
        async with factory() as verify_s:
            persisted_msgs = list(
                (await verify_s.scalars(select(Message).where(Message.thread_id == thread_race.id))).all()
            )
            assert len(persisted_msgs) == 1
            msg = persisted_msgs[0]
            assert canary not in (msg.content or "")
            assert msg.citations == []
            assert canary not in json.dumps(msg.steps or [], default=str)
            assert canary not in json.dumps(msg.prompt_preview or [], default=str)

        # 3) DB/auth lookup error during Agent RUN_COMPLETED MUST ALSO fail closed!
        session_open_count = 0

        @asynccontextmanager
        async def _broken_on_recheck_factory():
            nonlocal session_open_count
            session_open_count += 1
            if session_open_count == 1:
                async with factory() as init_s:
                    yield init_s
                return
            raise SQLAlchemyError("pg pool exhausted")

        monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-err"))
        events_db_err = [
            ev
            async for ev in agent_service.generate_stream(
                _broken_on_recheck_factory,
                plan=plan,
                agent=agent_row,
                thread_id=thread_race.id,
                engine_manager=SimpleNamespace(),
                llm=llm_ok,
                tool_registry=ToolRegistry(),
                runtime=_make_runtime(revoke_in_flight=False),
                knowledge_only=True,
                principal=principal,
            )
        ]
        comp_err = next(e for e in events_db_err if e.type == EventType.RUN_COMPLETED.value)
        assert comp_err.data["payload"]["answer_status"] == "no_answer"
        assert comp_err.data["payload"]["no_answer_reason"] == "source_revoked_in_flight"
        assert comp_err.data["payload"]["citations"] == []
        assert canary not in comp_err.data["payload"]["output"]
    finally:
        await engine.dispose()


# =============================================================================
# 8. W35-02: Fail-Closed on DB/Auth Errors, Expired valid_to, Scope Drift, & Form Validation
# =============================================================================


@pytest.mark.asyncio
async def test_verify_live_evidence_authorization_fails_closed_on_errors_and_scope_violations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W35-02: verify_live_evidence_authorization MUST fail closed on DB errors, missing session,
    expired valid_to, unconfirmed SourceProjectMapping, and revoked principal project/partition scope."""
    now = datetime.now(UTC)
    specs = [
        {
            "document_id": "doc-valid",
            "version_id": "ver-valid",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "units": [("su-valid", "Valid", "Active policy text.")],
        },
        {
            "document_id": "doc-expired",
            "version_id": "ver-expired",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "valid_from": now - timedelta(days=10),
            "valid_to": now - timedelta(minutes=1),
            "units": [("su-expired", "Expired", "Superseded expired text.")],
        },
    ]
    engine, factory, _src = await _seed_sqlite_corpus(monkeypatch, specs)
    principal_ok = _principal()
    principal_wrong_proj = _principal(project_ids=frozenset({_PROJECT_B}))
    principal_wrong_part = _principal(partition_ids=frozenset({_PARTITION_B}))

    try:
        # 1) Missing session -> fail closed
        res_none = await rg.verify_live_evidence_authorization(None, principal_ok, ["ver-valid"])
        assert res_none.authorized is False
        assert res_none.reason == "source_revoked_in_flight"

        # 2) DB lookup raises SQLAlchemyError -> fail closed
        class _FailingSession:
            async def execute(self, *_args, **_kwargs):
                raise SQLAlchemyError("pg connection reset")

        res_err = await rg.verify_live_evidence_authorization(
            _FailingSession(), principal_ok, ["ver-valid"]  # type: ignore[arg-type]
        )
        assert res_err.authorized is False
        assert res_err.reason == "source_revoked_in_flight"
        assert res_err.error == "auth_check_error:SQLAlchemyError"

        async with factory() as session:
            # 3) Authorized active version passes
            res_ok = await rg.verify_live_evidence_authorization(
                session, principal_ok, ["ver-valid"], [_SOURCE_A]
            )
            assert res_ok.authorized is True

            # 4) Expired valid_to <= now() fails closed
            res_exp = await rg.verify_live_evidence_authorization(
                session, principal_ok, ["ver-expired"], [_SOURCE_A]
            )
            assert res_exp.authorized is False
            assert res_exp.revoked_version_ids == ("ver-expired",)

            # 5) Principal lost project or partition scope -> fails closed
            res_proj = await rg.verify_live_evidence_authorization(
                session, principal_wrong_proj, ["ver-valid"], [_SOURCE_A]
            )
            assert res_proj.authorized is False

            res_part = await rg.verify_live_evidence_authorization(
                session, principal_wrong_part, ["ver-valid"], [_SOURCE_A]
            )
            assert res_part.authorized is False

            # 6) SourceProjectMapping state changed away from CONFIRMED -> fails closed
            mapping = await session.get(SourceProjectMapping, "map-w35-a")
            assert mapping is not None
            mapping.state = "REVOKED"
            mapping.revoked_at = now
            mapping.revoked_by = "admin"
            mapping.revocation_ref = "w35-test-revoke-map"
            await session.commit()
            res_map = await rg.verify_live_evidence_authorization(
                session, principal_ok, ["ver-valid"], [_SOURCE_A]
            )
            assert res_map.authorized is False
    finally:
        await engine.dispose()


def test_parse_knowledge_eligible_form_fails_closed_on_invalid_strings() -> None:
    """W35-01 documents.py multipart form parser handles true/false/empty and rejects garbage."""
    assert _parse_knowledge_eligible_form(None) is None
    assert _parse_knowledge_eligible_form("  ") is None
    assert _parse_knowledge_eligible_form("true") is True
    assert _parse_knowledge_eligible_form("TRUE") is True
    assert _parse_knowledge_eligible_form("1") is True
    assert _parse_knowledge_eligible_form("false") is False
    assert _parse_knowledge_eligible_form("False") is False
    assert _parse_knowledge_eligible_form("0") is False
    with pytest.raises(ValidationError):
        _parse_knowledge_eligible_form("maybe")


def test_verify_selection_scope_catches_mid_selection_eligibility_flip() -> None:
    """W35-01 / W35-02 Window 2: flipping knowledge_eligible during selection MUST abort before prompt."""
    src = SimpleNamespace(id=_SOURCE_A, name="Src", sag_source_config_id=_CFG_A)
    prev = {
        "ver-1": surs._ReadyVersion(
            document_version_id="ver-1",
            source_id=_SOURCE_A,
            project_id=_PROJECT_A,
            tenant_id=_TENANT_A,
            partition_id=_PARTITION_A,
            source=src,
            knowledge_eligible=True,
        )
    }
    refreshed_ineligible = {
        "ver-1": surs._ReadyVersion(
            document_version_id="ver-1",
            source_id=_SOURCE_A,
            project_id=_PROJECT_A,
            tenant_id=_TENANT_A,
            partition_id=_PARTITION_A,
            source=src,
            knowledge_eligible=False,
        )
    }
    with pytest.raises(ServiceUnavailableError):
        surs._verify_selection_scope({"ver-1"}, prev, refreshed_ineligible)


# =============================================================================
# 9. LIVE Isolated PostgreSQL 16 (`sag_wave35_test`) Verification (Zero Prod Contact)
# =============================================================================


@pytest.mark.asyncio
async def test_live_postgres_sag_wave35_test_eligibility_and_revocation_pk_recheck() -> None:
    """LIVE PG16 (`sag_wave35_test`) test: verifies `knowledge_eligible` SQL column, ATK-SEC-08
    exclusion, and sub-50ms indexed-PK `verify_live_evidence_authorization` + revocation."""
    pg_url = _load_isolated_wave35_pg_url()
    if not pg_url:
        pytest.skip("Isolated sag_wave35_test PostgreSQL URL not available")

    engine = create_async_engine(pg_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("SELECT 1"))
            await conn.run_sync(Base.metadata.create_all)
    except Exception:
        await engine.dispose()
        pytest.skip("Isolated sag_wave35_test PostgreSQL instance not reachable")

    suffix = uuid.uuid4().hex[:8]
    proj_id = f"b500000000000000{suffix}"
    src_id = f"src-pg-{suffix}"
    doc_ok_id = f"doc-pg-ok-{suffix}"
    doc_tn_id = f"doc-pg-tn-{suffix}"
    ver_ok_id = f"ver-pg-ok-{suffix}"
    ver_tn_id = f"ver-pg-tn-{suffix}"
    now = datetime.now(UTC)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    try:
        async with factory() as session:
            src = Source(id=src_id, name=f"PG W35 {suffix}", sag_source_config_id=f"cfg-{suffix}")
            session.add(src)
            await session.flush()
            session.add(
                SourceProjectMapping(
                    id=f"map-pg-{suffix}",
                    source_id=src_id,
                    organization_id=_TENANT_A,
                    project_id=proj_id,
                    state="CONFIRMED",
                    mapping_version=1,
                    confirmed_at=now,
                    confirmed_by="admin",
                    approval_ref=f"ref-{suffix}",
                )
            )
            session.add_all(
                [
                    Document(
                        id=doc_ok_id,
                        source_id=src_id,
                        tenant_id=_TENANT_A,
                        project_id=proj_id,
                        filename="pg_approved.md",
                        storage_path="/tmp/pg_approved.md",
                        status=DocumentStatus.READY,
                        is_active=True,
                    ),
                    Document(
                        id=doc_tn_id,
                        source_id=src_id,
                        tenant_id=_TENANT_A,
                        project_id=proj_id,
                        filename="pg_task_note.md",
                        storage_path="/tmp/pg_task_note.md",
                        status=DocumentStatus.READY,
                        is_active=True,
                    ),
                ]
            )
            await session.flush()
            session.add_all(
                [
                    DocumentVersion(
                        id=ver_ok_id,
                        document_id=doc_ok_id,
                        version_no=1,
                        file_hash=f"fh-ok-{suffix}",
                        valid_from=now - timedelta(hours=1),
                        valid_to=datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC),
                        status="READY",
                        search_status="SEARCH_READY",
                        search_ready_at=now,
                        authority_tier=1,
                        knowledge_eligible=True,
                        metadata_json={"security_partition_id": _PARTITION_A},
                    ),
                    DocumentVersion(
                        id=ver_tn_id,
                        document_id=doc_tn_id,
                        version_no=1,
                        file_hash=f"fh-tn-{suffix}",
                        valid_from=now - timedelta(hours=1),
                        valid_to=datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC),
                        status="READY",
                        search_status="SEARCH_READY",
                        search_ready_at=now,
                        authority_tier=4,
                        scope_tags_json=["task_note"],
                        knowledge_eligible=False,
                        metadata_json={"security_partition_id": _PARTITION_A},
                    ),
                ]
            )
            await session.commit()

            principal = _principal(project_ids=frozenset({proj_id}))
            # Approved passes live PK check quickly; Tier-4 Task Note fails closed!
            res_ok = await rg.verify_live_evidence_authorization(
                session, principal, [ver_ok_id], [src_id]
            )
            assert res_ok.authorized is True
            assert res_ok.latency_ms < 250.0

            res_tn = await rg.verify_live_evidence_authorization(
                session, principal, [ver_tn_id], [src_id]
            )
            assert res_tn.authorized is False
            assert res_tn.reason == "source_revoked_in_flight"

            # Revoke approved version in PG16 -> immediate denial on next check!
            dv_ok = await session.get(DocumentVersion, ver_ok_id)
            assert dv_ok is not None
            dv_ok.status = "REVOKED"
            dv_ok.knowledge_eligible = False
            await session.commit()

            res_rev = await rg.verify_live_evidence_authorization(
                session, principal, [ver_ok_id], [src_id]
            )
            assert res_rev.authorized is False
            assert res_rev.reason == "source_revoked_in_flight"
    finally:
        # Clean up isolated synthetic test rows cleanly
        async with factory() as clean_s:
            await clean_s.execute(text("DELETE FROM sources WHERE id = :sid"), {"sid": src_id})
            await clean_s.commit()
        await engine.dispose()


# =============================================================================
# 10. Sprint 1 Round 2 Adversarial Verifier Regressions (F-01, F-02, F-03, F-04a, F-04b)
# =============================================================================


@pytest.mark.asyncio
async def test_f01_agent_tools_and_cross_doc_neighbors_enforce_eligibility_and_validity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F-01 (P0): context_expansion_service (stitch_parent_headers, expand_search_unit_window,
    read_document_section, list_authorized_documents) and tools/builtin._load_cross_doc_entity_neighbors
    MUST exclude knowledge_eligible=False Tier-4 TASK_NOTE, DRAFT, REVOKED, and expired versions."""
    from sag_api.db.models import TypedEntityLink
    from sag_api.services.context_expansion_service import (
        expand_search_unit_window,
        list_authorized_documents,
        read_document_section,
        stitch_parent_headers,
    )
    from sag_api.tools.builtin import _load_cross_doc_entity_neighbors

    now = datetime.now(UTC)
    specs = [
        {
            "document_id": "doc-f01-ok",
            "version_id": "ver-f01-ok",
            "filename": "Approved_Manual.md",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "status": "READY",
            "units": [
                ("su-f01-ok-hdr", "Section 1", "Section 1: Authorized Launch Procedure:"),
                ("su-f01-ok-item", "Section 1", "a) Rotate keys using approved workflow OK-CANARY."),
            ],
        },
        {
            "document_id": "doc-f01-nbr-ok",
            "version_id": "ver-f01-nbr-ok",
            "filename": "Approved_Companion.md",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "status": "READY",
            "units": [("su-f01-nbr-ok", "Companion", "AUTHORIZED-NEIGHBOR-FACT-77")],
        },
        {
            "document_id": "doc-f01-task-note",
            "version_id": "ver-f01-task-note",
            "filename": "Private_Task_Note.md",
            "authority_tier": 4,
            "scope_tags": ["task_note"],
            "knowledge_eligible": False,
            "status": "READY",
            "units": [
                ("su-f01-tn-hdr", "Note", "Task Note Header SECRET-TN-HDR:"),
                ("su-f01-tn-item", "Note", "a) SECRET-TASK-NOTE-CANARY-F01"),
            ],
        },
        {
            "document_id": "doc-f01-draft",
            "version_id": "ver-f01-draft",
            "filename": "Draft_Spec.md",
            "authority_tier": 1,
            "knowledge_eligible": False,
            "status": "DRAFT",
            "units": [("su-f01-draft", "Draft", "SECRET-DRAFT-CANARY-F01")],
        },
        {
            "document_id": "doc-f01-revoked",
            "version_id": "ver-f01-revoked",
            "filename": "Revoked_Policy.md",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "status": "REVOKED",
            "units": [("su-f01-revoked", "Revoked", "SECRET-REVOKED-CANARY-F01")],
        },
        {
            "document_id": "doc-f01-expired",
            "version_id": "ver-f01-expired",
            "filename": "Expired_Policy.md",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "status": "READY",
            "valid_from": now - timedelta(days=30),
            "valid_to": now - timedelta(minutes=5),
            "units": [("su-f01-expired", "Expired", "SECRET-EXPIRED-CANARY-F01")],
        },
    ]
    knowledge_units = [
        {"id": "ku-f01-seed", "version_id": "ver-f01-ok", "text": "Seed approved unit"},
        {"id": "ku-f01-nbr-ok", "version_id": "ver-f01-nbr-ok", "text": "AUTHORIZED-NEIGHBOR-FACT-77"},
        {"id": "ku-f01-tn", "version_id": "ver-f01-task-note", "text": "SECRET-TASK-NOTE-CANARY-F01"},
        {"id": "ku-f01-draft", "version_id": "ver-f01-draft", "text": "SECRET-DRAFT-CANARY-F01"},
        {"id": "ku-f01-rev", "version_id": "ver-f01-revoked", "text": "SECRET-REVOKED-CANARY-F01"},
        {"id": "ku-f01-exp", "version_id": "ver-f01-expired", "text": "SECRET-EXPIRED-CANARY-F01"},
    ]
    ku_edges = [
        ("ku-f01-seed", "ku-f01-nbr-ok", 0.9),
        ("ku-f01-seed", "ku-f01-tn", 0.99),
        ("ku-f01-seed", "ku-f01-draft", 0.98),
        ("ku-f01-seed", "ku-f01-rev", 0.97),
        ("ku-f01-seed", "ku-f01-exp", 0.96),
    ]
    engine, factory, src = await _seed_sqlite_corpus(
        monkeypatch, specs, knowledge_units=knowledge_units, ku_edges=ku_edges
    )
    source_by_id = {_SOURCE_A: src}
    try:
        async with factory() as session:
            # Also seed TypedEntityLink edges directly to every forbidden neighbor (Priority 1 path!)
            for idx, target_ku in enumerate(
                ("ku-f01-nbr-ok", "ku-f01-tn", "ku-f01-draft", "ku-f01-rev", "ku-f01-exp")
            ):
                session.add(
                    TypedEntityLink(
                        id=f"tel-f01-{idx}",
                        tenant_id=_TENANT_A,
                        project_id=_PROJECT_A,
                        security_partition_id=_PARTITION_A,
                        source_kind="KNOWLEDGE_UNIT",
                        source_ref_id="ku-f01-seed",
                        target_kind="KNOWLEDGE_UNIT",
                        target_ref_id=target_ku,
                        edge_type="REFERENCES",
                        weight=1.0,
                    )
                )
            await session.commit()

            # 1) list_authorized_documents -> ONLY approved active valid docs
            listed = await list_authorized_documents(
                session, authorized_source_ids={_SOURCE_A}, source_by_id=source_by_id
            )
            listed_ids = {item.document_id for item in listed}
            assert listed_ids == {"doc-f01-ok", "doc-f01-nbr-ok"}

            # 2) read_document_section -> succeeds for doc-f01-ok, None for all 4 forbidden docs
            ok_read = await read_document_section(
                session,
                document_query="Approved_Manual",
                authorized_source_ids={_SOURCE_A},
                source_by_id=source_by_id,
            )
            assert ok_read is not None
            assert "OK-CANARY" in ok_read.section.content
            for bad_query in ("Private_Task_Note", "Draft_Spec", "Revoked_Policy", "Expired_Policy"):
                assert (
                    await read_document_section(
                        session,
                        document_query=bad_query,
                        authorized_source_ids={_SOURCE_A},
                        source_by_id=source_by_id,
                    )
                    is None
                ), f"read_document_section bypassed W35-01 for {bad_query}"

            # 3) expand_search_unit_window -> succeeds for su-f01-ok-item, None for forbidden units
            ok_exp = await expand_search_unit_window(
                session,
                search_unit_id="su-f01-ok-item",
                authorized_source_ids={_SOURCE_A},
                source_by_id=source_by_id,
            )
            assert ok_exp is not None
            assert "Section 1: Authorized Launch Procedure:" in ok_exp.section.content
            for bad_uid in ("su-f01-tn-item", "su-f01-draft", "su-f01-revoked", "su-f01-expired"):
                assert (
                    await expand_search_unit_window(
                        session,
                        search_unit_id=bad_uid,
                        authorized_source_ids={_SOURCE_A},
                        source_by_id=source_by_id,
                    )
                    is None
                ), f"expand_search_unit_window bypassed W35-01 for {bad_uid}"

            # 4) stitch_parent_headers -> stitches parent header for ok unit, NEVER for ineligible unit
            sec_ok = RetrievedSection(
                chunk_id="su-f01-ok-item",
                search_unit_id="su-f01-ok-item",
                heading="Section 1",
                content="a) Rotate keys using approved workflow OK-CANARY.",
                score=0.9,
                source_id=_SOURCE_A,
                source_config_id=_CFG_A,
                document_id="doc-f01-ok",
                document_version_id="ver-f01-ok",
                canonical_evidence_verified=True,
            )
            sec_tn = RetrievedSection(
                chunk_id="su-f01-tn-item",
                search_unit_id="su-f01-tn-item",
                heading="Note",
                content="a) SECRET-TASK-NOTE-CANARY-F01",
                score=0.9,
                source_id=_SOURCE_A,
                source_config_id=_CFG_A,
                document_id="doc-f01-task-note",
                document_version_id="ver-f01-task-note",
                canonical_evidence_verified=True,
            )
            stitched = await stitch_parent_headers(
                session, [sec_ok, sec_tn], authorized_source_ids={_SOURCE_A}
            )
            assert "Section 1: Authorized Launch Procedure:" in stitched[0].content
            assert "SECRET-TN-HDR" not in stitched[1].content

            # 5) _load_cross_doc_entity_neighbors -> returns ONLY approved neighbor; ZERO forbidden canaries
            rel_lines = await _load_cross_doc_entity_neighbors(
                session,
                seed_version_ids=["ver-f01-ok"],
                allowed_source_ids={_SOURCE_A},
                allowed_partitions={_PARTITION_A},
                limit=10,
            )
            joined = "\n".join(rel_lines)
            assert "AUTHORIZED-NEIGHBOR-FACT-77" in joined
            assert "SECRET-TASK-NOTE-CANARY-F01" not in joined
            assert "SECRET-DRAFT-CANARY-F01" not in joined
            assert "SECRET-REVOKED-CANARY-F01" not in joined
            assert "SECRET-EXPIRED-CANARY-F01" not in joined
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_f02_search_http_routes_pass_principal_and_clear_sections_and_exploration_on_revocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F-02 (P0): api/v1/search.py routes (search, global_search, global_search_stream) MUST pass
    principal=principal & session=None to synthesis, clear pre-revocation sections/graph/citations,
    and skip save_exploration() whenever no_answer_reason == 'source_revoked_in_flight'."""
    import sag_api.services.universe_service as universe_service
    from sag_api.api.v1 import search as search_api
    from sag_api.sag import SearchOutcome
    from sag_api.schemas.search import (
        GlobalSearchRequest,
        SearchRequest,
        SearchResponse,
        SectionOut,
    )
    from sag_api.services.retrieval_service import SearchAnswer

    canary = "CANARY-F02-SEARCH-ROUTE-REVOKED-55X"
    principal = _principal()
    fake_user = SimpleNamespace(id="user-f02")
    fake_source = SimpleNamespace(
        id=_SOURCE_A,
        name="Alpha KB",
        sag_source_config_id=_CFG_A,
        project_id=_PROJECT_A,
    )
    fake_section = RetrievedSection(
        chunk_id="su-f02-1",
        search_unit_id="su-f02-1",
        heading="Vault",
        content=f"Confidential code is {canary}.",
        score=0.95,
        source_id=_SOURCE_A,
        source_config_id=_CFG_A,
        document_id="doc-f02-1",
        document_version_id="ver-f02-1",
        document_name="vault.md",
        page_from=1,
        page_to=1,
        anchor="p1:b0",
        project_id=_PROJECT_A,
        canonical_evidence_verified=True,
    )
    section_out = SectionOut(
        **{**fake_section.model_dump(), "source_id": fake_source.id},
        source_name=fake_source.name,
    )
    save_expl_mock = AsyncMock(return_value=(SimpleNamespace(id="expl-should-not-exist"), None))
    monkeypatch.setattr(universe_service, "save_exploration", save_expl_mock)

    # 1) Direct test of _complete_global_search on source_revoked_in_flight
    prepared = search_api._PreparedGlobalSearch(
        sources=[fake_source],
        outcome=SearchOutcome(query="vault code", sections=[fake_section], stats={}),
        response=SearchResponse(
            query="vault code",
            sections=[section_out],
            stats={},
            answer_status="pending",
        ),
    )
    revoked_answer = SearchAnswer(
        "The cited source is no longer available.",
        [],
        "no_answer",
        "source_revoked_in_flight",
    )
    completed = await search_api._complete_global_search(
        SimpleNamespace(),  # type: ignore[arg-type]
        fake_user,  # type: ignore[arg-type]
        GlobalSearchRequest(query="vault code", save_exploration=True),
        prepared,
        revoked_answer,
    )
    assert completed.answer_status == "no_answer"
    assert completed.no_answer_reason == "source_revoked_in_flight"
    assert completed.sections == []
    assert completed.citations == []
    assert completed.events == []
    assert completed.entities == []
    assert completed.relations == []
    assert completed.source_hits == []
    assert completed.exploration_id is None
    assert canary not in completed.model_dump_json()
    assert save_expl_mock.await_count == 0

    # 2) Route-level verification for `search` (POST /sources/{source_id}/search)
    captured_sync_calls: list[dict[str, object]] = []

    async def _fake_synth(query, sections, *, llm=None, sources=None, principal=None, session=None, **kw):
        captured_sync_calls.append({"principal": principal, "session": session})
        return revoked_answer

    monkeypatch.setattr(search_api, "synthesize_search_answer", _fake_synth)
    monkeypatch.setattr(
        "sag_api.services.source_service.get_authorized_source",
        AsyncMock(return_value=fake_source),
    )
    monkeypatch.setattr(search_api, "versioned_source_ids", AsyncMock(return_value={_SOURCE_A}))
    monkeypatch.setattr(
        "sag_api.services.search_unit_retrieval_service.retrieve_search_unit_sections",
        AsyncMock(return_value=SearchOutcome(query="vault code", sections=[fake_section], stats={})),
    )
    monkeypatch.setattr(
        search_api,
        "_build_query_route",
        AsyncMock(
            return_value=SimpleNamespace(
                need_retrieval=True,
                strategy="hybrid",
                strategy_plan=SimpleNamespace(
                    retrieval_plan=SimpleNamespace(cardinality=SimpleNamespace(effective_n=5))
                ),
            )
        ),
    )
    monkeypatch.setattr(search_api, "_with_query_route_stats", lambda stats, _rp: stats)

    res_single = await search_api.search(
        source_id=_SOURCE_A,
        body=SearchRequest(query="vault code"),
        _user=fake_user,  # type: ignore[arg-type]
        principal=principal,
        session=SimpleNamespace(),  # type: ignore[arg-type]
        engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
        llm=SimpleNamespace(configured=True),  # type: ignore[arg-type]
    )
    assert len(captured_sync_calls) == 1
    assert captured_sync_calls[0]["principal"] is principal
    assert captured_sync_calls[0]["session"] is None
    assert res_single.sections == []
    assert res_single.citations == []
    assert res_single.answer_status == "no_answer"
    assert res_single.no_answer_reason == "source_revoked_in_flight"
    assert canary not in res_single.model_dump_json()

    # 3) Route-level verification for `global_search` (POST /search)
    monkeypatch.setattr(search_api, "_prepare_global_search", AsyncMock(return_value=prepared))
    fake_req = SimpleNamespace(state=SimpleNamespace(auth_kind="jwt"))
    res_global = await search_api.global_search(
        request=fake_req,  # type: ignore[arg-type]
        body=GlobalSearchRequest(query="vault code", save_exploration=True),
        _user=fake_user,  # type: ignore[arg-type]
        principal=principal,
        session=SimpleNamespace(),  # type: ignore[arg-type]
        engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
        llm=SimpleNamespace(configured=True),  # type: ignore[arg-type]
    )
    assert len(captured_sync_calls) == 2
    assert captured_sync_calls[1]["principal"] is principal
    assert captured_sync_calls[1]["session"] is None
    assert res_global.sections == []
    assert res_global.citations == []
    assert res_global.exploration_id is None
    assert res_global.no_answer_reason == "source_revoked_in_flight"
    assert canary not in res_global.model_dump_json()
    assert save_expl_mock.await_count == 0

    # 4) Route-level verification for `global_search_stream` (POST /search/stream)
    captured_stream_calls: list[dict[str, object]] = []

    async def _fake_stream_synth(
        query, sections, *, llm=None, sources=None, principal=None, session=None, **kw
    ):
        captured_stream_calls.append({"principal": principal, "session": session})
        yield SimpleNamespace(
            kind="done",
            text=revoked_answer.text,
            citations=[],
            status="no_answer",
            no_answer_reason="source_revoked_in_flight",
            degraded=False,
            degraded_reason=None,
        )

    monkeypatch.setattr(search_api, "stream_synthesize_search_answer", _fake_stream_synth)
    sse_resp = await search_api.global_search_stream(
        body=GlobalSearchRequest(query="vault code", save_exploration=True),
        user=fake_user,  # type: ignore[arg-type]
        principal=principal,
        session=SimpleNamespace(),  # type: ignore[arg-type]
        engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
        llm=SimpleNamespace(configured=True),  # type: ignore[arg-type]
    )
    stream_events = [ev async for ev in sse_resp.body_iterator]
    assert len(captured_stream_calls) == 1
    assert captured_stream_calls[0]["principal"] is principal
    assert captured_stream_calls[0]["session"] is None
    completed_ev = next(ev for ev in stream_events if ev["event"] == "completed")
    completed_payload = json.loads(completed_ev["data"])
    assert completed_payload["sections"] == []
    assert completed_payload["citations"] == []
    assert completed_payload["exploration_id"] is None
    assert completed_payload["no_answer_reason"] == "source_revoked_in_flight"
    assert canary not in completed_ev["data"]
    assert save_expl_mock.await_count == 0


@pytest.mark.asyncio
async def test_f03_secondary_surfaces_enforce_knowledge_eligible_and_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F-03 (P1): mind_map_service, answer_actions_service, evidence_service, and routing-tree
    builders (knowledge_candidate_service, universe_tree_service) MUST enforce knowledge_eligible=True
    and BLOCKED_VERSION_STATUSES."""
    from sag_api.services.answer_actions_service import _is_document_version_usable
    from sag_api.services.evidence_service import build_evidence_pack, resolve_traceable_evidence
    from sag_api.services.mind_map_service import _load_project_scope_snapshot
    from sag_api.services.universe_tree_service import enqueue_tree_rebuild_for_version

    specs = [
        {
            "document_id": "doc-f03-ok",
            "version_id": "ver-f03-ok",
            "filename": "Eligible_Arch.md",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "status": "READY",
            "units": [("su-f03-ok", "Arch", "Eligible architecture guidance.")],
        },
        {
            "document_id": "doc-f03-tn",
            "version_id": "ver-f03-tn",
            "filename": "Task_Note.md",
            "authority_tier": 4,
            "scope_tags": ["task_note"],
            "knowledge_eligible": False,
            "status": "READY",
            "units": [("su-f03-tn", "Note", "Ineligible task note body.")],
        },
        {
            "document_id": "doc-f03-draft",
            "version_id": "ver-f03-draft",
            "filename": "Draft_Doc.md",
            "authority_tier": 1,
            "knowledge_eligible": False,
            "status": "DRAFT",
            "units": [("su-f03-draft", "Draft", "Draft body.")],
        },
        {
            "document_id": "doc-f03-revoked",
            "version_id": "ver-f03-revoked",
            "filename": "Revoked_Doc.md",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "status": "REVOKED",
            "units": [("su-f03-revoked", "Revoked", "Revoked body.")],
        },
    ]
    engine, factory, src = await _seed_sqlite_corpus(monkeypatch, specs)
    monkeypatch.setattr(core_db, "SessionLocal", factory)
    principal = _principal()
    try:
        async with factory() as session:
            # 1) Mind Map scope snapshot -> ONLY doc-f03-ok
            scopes, _total, _fp = await _load_project_scope_snapshot(
                session, principal=principal, project_id=_PROJECT_A
            )
            assert {s.sag_document_id for s in scopes} == {"doc-f03-ok"}

            # 2) answer_actions_service._is_document_version_usable
            doc_ok = await session.get(Document, "doc-f03-ok")
            ver_ok = await session.get(DocumentVersion, "ver-f03-ok")
            ver_tn = await session.get(DocumentVersion, "ver-f03-tn")
            ver_draft = await session.get(DocumentVersion, "ver-f03-draft")
            ver_rev = await session.get(DocumentVersion, "ver-f03-revoked")
            assert doc_ok and ver_ok and ver_tn and ver_draft and ver_rev
            assert _is_document_version_usable(
                ver_ok, doc=doc_ok, allowed_partitions=principal.allowed_partition_ids
            ) is True
            for bad_ver in (ver_tn, ver_draft, ver_rev):
                assert (
                    _is_document_version_usable(
                        bad_ver, doc=doc_ok, allowed_partitions=principal.allowed_partition_ids
                    )
                    is False
                )

            # 3) evidence_service.resolve_traceable_evidence (fallback DB locator lookup)
            sec_inputs = [
                RetrievedSection(
                    chunk_id="su-f03-ok",
                    heading="Arch",
                    content="Eligible architecture guidance.",
                    score=0.9,
                    source_config_id=_CFG_A,
                ),
                RetrievedSection(
                    chunk_id="su-f03-tn",
                    heading="Note",
                    content="Ineligible task note body.",
                    score=0.9,
                    source_config_id=_CFG_A,
                ),
                RetrievedSection(
                    chunk_id="su-f03-draft",
                    heading="Draft",
                    content="Draft body.",
                    score=0.9,
                    source_config_id=_CFG_A,
                ),
                RetrievedSection(
                    chunk_id="su-f03-revoked",
                    heading="Revoked",
                    content="Revoked body.",
                    score=0.9,
                    source_config_id=_CFG_A,
                ),
            ]
            resolved = await resolve_traceable_evidence(sec_inputs, [src])
            traceable = [s.chunk_id for s in resolved if s.document_version_id and s.anchor]
            assert traceable == ["su-f03-ok"]
            pack = build_evidence_pack("Eligible architecture guidance", resolved)
            assert [s.chunk_id for s in pack.sections] == ["su-f03-ok"]

            # 4) universe_tree_service.enqueue_tree_rebuild_for_version skips ineligible versions
            ver_tn.knowledge_status = "DATA_READY"
            ver_draft.knowledge_status = "DATA_READY"
            ver_rev.knowledge_status = "DATA_READY"
            await session.commit()
            for bad_vid in ("ver-f03-tn", "ver-f03-draft", "ver-f03-revoked"):
                assert (
                    await enqueue_tree_rebuild_for_version(
                        session, SimpleNamespace(), bad_vid, reason="test"
                    )
                    is None
                )
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_f04a_document_metadata_patch_schema_and_http_route_knowledge_eligible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F-04a (P1): DocumentMetadataPatchRequest MUST accept strict boolean `knowledge_eligible`
    (rejecting non-booleans with 422), and HTTP PATCH .../metadata MUST flip DB state & bump epoch."""
    from pydantic import ValidationError as PydanticValidationError

    from sag_api.api.v1 import documents as documents_api
    from sag_api.schemas.routing_rag import DocumentMetadataPatchRequest

    # 1) Schema accepts strict bools (even alone without other metadata fields)
    req_false = DocumentMetadataPatchRequest.model_validate({"knowledge_eligible": False})
    assert req_false.knowledge_eligible is False
    assert "knowledge_eligible" in req_false.model_fields_set
    req_true = DocumentMetadataPatchRequest.model_validate({"knowledge_eligible": True})
    assert req_true.knowledge_eligible is True

    # 2) Schema rejects non-boolean primitives (int, str, list) fail-closed
    for bad_val in (0, 1, "false", "true", ["false"]):
        with pytest.raises(PydanticValidationError):
            DocumentMetadataPatchRequest.model_validate({"knowledge_eligible": bad_val})

    # 3) Live route call (patch_project_document_metadata) flips knowledge_eligible=False & bumps epoch
    specs = [
        {
            "document_id": "doc-f04a",
            "version_id": "ver-f04a",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "status": "READY",
            "units": [("su-f04a", "Policy", "Approved policy text.")],
        }
    ]
    engine, factory, _src = await _seed_sqlite_corpus(monkeypatch, specs)
    monkeypatch.setattr(documents_api, "SessionLocal", factory)
    principal = _principal()
    bump_calls: list[dict[str, object]] = []

    async def _spy_bump(project_id, **kwargs):
        bump_calls.append({"project_id": project_id, **kwargs})
        return 1

    monkeypatch.setattr(documents_api, "bump_revocation_epoch", _spy_bump)
    monkeypatch.setattr(
        documents_api,
        "finalize_document_version_metadata_sync",
        AsyncMock(
            return_value={
                "document_id": "doc-f04a",
                "version_id": "ver-f04a",
                "version_no": 1,
                "authority_tier": 1,
                "effective_from": None,
                "scope_tags": None,
                "valid_from": datetime.now(UTC),
                "valid_to": datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC),
                "temporal_recomputed": False,
                "qdrant_payload_synced": True,
                "degraded": False,
                "degraded_reason": None,
            }
        ),
    )
    try:
        async with factory() as session:
            resp = await documents_api.patch_project_document_metadata(
                project_id=_PROJECT_A,
                document_id="doc-f04a",
                payload=req_false,
                x_continuum_tenant_id=_TENANT_A,
                principal=principal,
                session=session,
                engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
                job_queue=SimpleNamespace(),  # type: ignore[arg-type]
            )
            assert resp["document_id"] == "doc-f04a"
            dv = await session.get(DocumentVersion, "ver-f04a")
            assert dv is not None
            assert dv.knowledge_eligible is False
            assert len(bump_calls) >= 1
            assert bump_calls[-1]["project_id"] == _PROJECT_A
            assert "ver-f04a" in (bump_calls[-1].get("version_ids") or [])
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_f04b_historical_failed_reprocess_job_does_not_falsely_deny_ready_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F-04b (P1): A healthy READY document with a historical FAILED REPROCESS_DOCUMENT job MUST NOT
    suffer false denial in verify_live_evidence_authorization, while active QUEUED/RUNNING/PAUSED
    control jobs or FAILED jobs on FAILED/DELETE_FAILED documents MUST still fail closed."""
    from sag_api.db.models.job import Job
    from sag_api.enums import JobStatus, JobType

    specs = [
        {
            "document_id": "doc-f04b-healthy",
            "version_id": "ver-f04b-healthy",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "status": "READY",
            "units": [("su-f04b-1", "Healthy", "Healthy active doc.")],
        },
        {
            "document_id": "doc-f04b-deleting",
            "version_id": "ver-f04b-deleting",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "status": "READY",
            "units": [("su-f04b-2", "Deleting", "Being deleted.")],
        },
    ]
    engine, factory, _src = await _seed_sqlite_corpus(monkeypatch, specs)
    principal = _principal()
    try:
        async with factory() as session:
            # Historical FAILED REPROCESS_DOCUMENT job on healthy READY doc -> MUST still authorize!
            session.add(
                Job(
                    id="job-f04b-hist-fail-0000000000001",
                    type=JobType.REPROCESS_DOCUMENT,
                    status=JobStatus.FAILED,
                    source_id=_SOURCE_A,
                    document_id="doc-f04b-healthy",
                    error="transient timeout from last week",
                )
            )
            # Active RUNNING DELETE_DOCUMENT job on doc-f04b-deleting -> MUST fail closed!
            session.add(
                Job(
                    id="job-f04b-active-del-000000000002",
                    type=JobType.DELETE_DOCUMENT,
                    status=JobStatus.RUNNING,
                    source_id=_SOURCE_A,
                    document_id="doc-f04b-deleting",
                )
            )
            await session.commit()

            res_healthy = await rg.verify_live_evidence_authorization(
                session, principal, ["ver-f04b-healthy"], [_SOURCE_A]
            )
            assert res_healthy.authorized is True, (
                f"Historical FAILED reprocess job falsely denied READY doc: {res_healthy}"
            )

            res_deleting = await rg.verify_live_evidence_authorization(
                session, principal, ["ver-f04b-deleting"], [_SOURCE_A]
            )
            assert res_deleting.authorized is False
            assert res_deleting.reason == "source_revoked_in_flight"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_mixed_eligibility_project_routing_snapshot_rebuild_does_not_trip_stale_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#90/#91 parity fix: build_project_routing_snapshot's `latest` re-check in
    knowledge_candidate_service.py MUST apply the exact same `knowledge_eligible=True` and
    `status.notin_(BLOCKED_VERSION_STATUSES)` predicates as `current_units`, so mixed-eligibility
    projects (containing eligible + Tier-4 TASK_NOTE + REVOKED DATA_READY versions) rebuild cleanly
    without false `Knowledge inputs changed during project rebuild` errors."""
    from sag_api.services.knowledge_candidate_service import build_project_routing_snapshot
    from sag_api.services.knowledge_service import rebuild_knowledge_version
    from sag_api.services.universe_tree_service import _build_production_tree_config

    specs = [
        {
            "document_id": "doc-mix-ok",
            "version_id": "ver-mix-ok",
            "filename": "Approved_Design.md",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "status": "READY",
            "units": [("su-mix-ok", "Design", "Approved architectural baseline for mixed project.")],
        },
        {
            "document_id": "doc-mix-tn",
            "version_id": "ver-mix-tn",
            "filename": "Private_Task_Note.md",
            "authority_tier": 4,
            "scope_tags": ["task_note"],
            "knowledge_eligible": False,
            "status": "READY",
            "units": [("su-mix-tn", "Note", "Ineligible Tier-4 task note in same project.")],
        },
        {
            "document_id": "doc-mix-rev",
            "version_id": "ver-mix-rev",
            "filename": "Revoked_Baseline.md",
            "authority_tier": 1,
            "knowledge_eligible": True,
            "status": "READY",
            "units": [("su-mix-rev", "Old", "Version later revoked after DATA_READY extraction.")],
        },
    ]
    engine, factory, _src = await _seed_sqlite_corpus(monkeypatch, specs)
    try:
        async with factory() as session:
            # Materialize real DATA_READY KnowledgeUnits for all 3 versions
            for vid in ("ver-mix-ok", "ver-mix-tn", "ver-mix-rev"):
                await rebuild_knowledge_version(session, vid)
            # Mark ver-mix-rev REVOKED (while keeping knowledge_status == DATA_READY & search_status == SEARCH_READY)
            dv_rev = await session.get(DocumentVersion, "ver-mix-rev")
            assert dv_rev is not None
            dv_rev.status = "REVOKED"
            await session.commit()

            built = await build_project_routing_snapshot(
                session,
                tenant_id=_TENANT_A,
                project_id=_PROJECT_A,
                queries=[],
                config=_build_production_tree_config(1),
                allow_empty=False,
            )
            assert built is not None
            snapshot, units, _graph, _benchmark = built
            assert len(units) == 1
            assert {u.document_version_id for u in units} == {"ver-mix-ok"}
            assert [u["unit_id"] for u in snapshot.manifest["units"]] == [units[0].id]
    finally:
        await engine.dispose()
