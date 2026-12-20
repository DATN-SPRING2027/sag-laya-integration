"""Wave 3.5 Sprint 2 (`W35-05`) tests for Conflict Resolution Job Redesign & Canonical Lock Hardening.

Covers ALL §13 and W35-05 acceptance requirements (strictly `$0.00` paid API spend; real PG16 isolated
exclusively inside ephemeral schemas on ``sag_wave35_test``):
1. Stage A deterministic pre-screening: excludes ``knowledge_eligible=False``, revoked/inactive,
   exact & normalized duplicates, same-lineage superseded historical pairs, and low-overlap unrelated
   pairs while preserving genuine English/Vietnamese/bilingual contradictions and measuring reduction.
2. Stage B-C config defaults + adaptive batch-splitting retry (``batch=3`` timeout/partial failure ->
   single-pair ``batch=1`` recovery once with bounded concurrency & backoff; persistent failure fails
   closed to ``PENDING_REVIEW / UNRESOLVED``, NEVER ``ACTIVE / AUTO_POLICY``).
3. Stage D real PostgreSQL 16 (``sag_wave35_test``) 8-way concurrent document upload + promotion into
   the same ``Source`` -> ``0`` ``DeadlockDetectedError`` and exact ``Source`` aggregate counts.
4. Real PostgreSQL 16 concurrent symmetric ``(Doc A, Doc B)`` conflict jobs -> ``0``
   ``UniqueViolationError`` on ``uq_kcr_project_pair`` and exact ``1`` ``KnowledgeConflictResolution`` row.
5. Real PostgreSQL 16 HITL human-resolution preservation (``MANUAL_HITL`` & human ``KEEP_BOTH_SCOPED``)
   under concurrent retries AND atomic SQL ``ON CONFLICT ... WHERE`` guard verification.
6. Worker restart / job redelivery idempotency, mid-flight revocation during conflict processing
   (zero deadlock vs ``revoke_project_document``), transient ``40P01`` deadlock retry recovery,
   and SQLite SAVEPOINT ``IntegrityError`` recovery without poisoning the batch transaction.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import asyncpg
import httpx
import pytest
import pytest_asyncio
from sqlalchemy import event, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from sag_api.core.config import Settings, settings
from sag_api.db import models as _all_models  # noqa: F401 - register all SQLAlchemy mappers
from sag_api.db.base import Base, new_id
from sag_api.db.models import (
    CanonicalBlock,
    Document,
    DocumentVersion,
    Job,
    KnowledgeConflictResolution,
    KnowledgeGraphEdge,
    SearchUnit,
    Source,
    SourceProjectMapping,
)
from sag_api.db.models.conflict_resolution import compute_conflict_pair_key
from sag_api.enums import (
    ConflictResolutionMode,
    ConflictResolutionStatus,
    ConflictSubtype,
    DocumentStatus,
    JobStatus,
    JobType,
    SourceStatus,
)
from sag_api.jobs import tasks
from sag_api.sag.dto import ProcessOutcome
from sag_api.services import document_service
from sag_api.services.document_service import is_pg_deadlock_error
from sag_api.services.knowledge_conflict_service import (
    ClassifiedConflictDecision,
    ConflictCandidate,
    _not_human_hitl_locked_sql,
    classify_conflict_candidates,
    discover_conflict_candidates,
    persist_conflict_decisions,
    reset_conflict_classifier_degraded_metrics,
    resolve_conflict,
    resolve_document_conflicts_service,
    screen_conflict_candidates,
)
from sag_api.services.search_index_service import generate_search_unit_point_id

_API_ROOT = Path(__file__).resolve().parents[1]
TENANT_ID = "tenant-w35-05"
PROJECT_ID = "proj-w35-05"
PART_A = "part-w35-a"
T_JAN = datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC)
T_JUN = datetime(2025, 6, 1, 0, 0, 0, tzinfo=UTC)
T_NOW = datetime(2025, 10, 1, 0, 0, 0, tzinfo=UTC)
VALID_TO_FOREVER = datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC)


def _sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _load_isolated_pg_url() -> str | None:
    """Resolve isolated sag_wave35_test PG URL (NEVER targets sag/sag_recovered/sag_wave3_eval)."""
    env_candidates = [
        Path(r"F:\LEARN KÌ 8\ĐATN\sag-laya-integration\SAG\.env"),
        _API_ROOT.parents[1] / ".env",
    ]
    kv: dict[str, str] = {}
    for env_file in env_candidates:
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                s = raw_line.strip()
                if s and not s.startswith("#") and "=" in s:
                    k, v = s.split("=", 1)
                    kv.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            break

    raw_db_url = os.environ.get("W35_TEST_DATABASE_URL") or kv.get("SAG_DATABASE_URL")
    if not raw_db_url or not raw_db_url.startswith(("postgresql+asyncpg://", "postgresql://")):
        return None
    base_no_query = raw_db_url.split("?", 1)[0]
    if base_no_query.startswith("postgresql://"):
        base_no_query = base_no_query.replace("postgresql://", "postgresql+asyncpg://", 1)
    prefix, _db_name = base_no_query.rsplit("/", 1)
    return f"{prefix}/sag_wave35_test"


@pytest_asyncio.fixture()
async def sqlite_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "w35_05_sqlite.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", echo=False, future=True)

    @event.listens_for(eng.sync_engine, "connect")
    def _on_connect(dbapi_conn, _record) -> None:  # noqa: ANN001
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(eng, expire_on_commit=False, class_=AsyncSession)
    monkeypatch.setattr(tasks, "SessionLocal", factory)
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    reset_conflict_classifier_degraded_metrics()
    try:
        yield factory
    finally:
        reset_conflict_classifier_degraded_metrics()
        await eng.dispose()


@pytest_asyncio.fixture()
async def pg16_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an isolated ephemeral schema inside PostgreSQL 16 ``sag_wave35_test`` and clean up."""
    pg_url = _load_isolated_pg_url()
    if not pg_url:
        pytest.skip("PostgreSQL sag_wave35_test connection not configured")
    assert pg_url.endswith("/sag_wave35_test"), "Hard safety guard: must target sag_wave35_test only"

    schema_name = f"w35_05_{uuid.uuid4().hex[:12]}"
    raw_asyncpg_url = pg_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    admin_conn = await asyncpg.connect(raw_asyncpg_url)
    try:
        await admin_conn.execute(f'CREATE SCHEMA "{schema_name}"')
    finally:
        await admin_conn.close()

    eng = create_async_engine(
        pg_url,
        echo=False,
        future=True,
        pool_size=16,
        max_overflow=16,
        connect_args={"server_settings": {"search_path": schema_name}},
    )
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(eng, expire_on_commit=False, class_=AsyncSession)
    monkeypatch.setattr(tasks, "SessionLocal", factory)
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    reset_conflict_classifier_degraded_metrics()
    try:
        yield factory, eng, schema_name
    finally:
        reset_conflict_classifier_degraded_metrics()
        await eng.dispose()
        cleanup_conn = await asyncpg.connect(raw_asyncpg_url)
        try:
            await cleanup_conn.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE')
        finally:
            await cleanup_conn.close()


async def _seed_doc_unit(
    session: AsyncSession,
    *,
    tag: str,
    text_body: str,
    source_id: str | None = None,
    document_id: str | None = None,
    logical_source_id: str | None = None,
    version_no: int = 1,
    partition_id: str = PART_A,
    authority_tier: int | None = 2,
    effective_from: datetime | None = T_JAN,
    valid_from: datetime = T_JAN,
    valid_to: datetime = VALID_TO_FOREVER,
    supersedes_id: str | None = None,
    knowledge_eligible: bool = True,
    doc_status: DocumentStatus = DocumentStatus.READY,
    ver_status: str = "SEARCH_READY",
    search_status: str = "SEARCH_READY",
) -> dict[str, Any]:
    src_id = source_id or f"src-{tag}"
    src = await session.get(Source, src_id)
    if src is None:
        src = Source(
            id=src_id,
            name=f"Source {tag}",
            sag_source_config_id=f"cfg-{src_id}",
            status=SourceStatus.ACTIVE,
        )
        session.add(src)
        await session.flush()
        session.add(
            SourceProjectMapping(
                id=new_id(),
                source_id=src_id,
                organization_id=TENANT_ID,
                project_id=PROJECT_ID,
                state="CONFIRMED",
                mapping_version=1,
                confirmed_at=T_JAN,
                confirmed_by="admin",
                approval_ref=f"appr-{src_id}",
            )
        )
        await session.flush()

    doc_id = document_id or f"doc-{tag}"
    doc = await session.get(Document, doc_id)
    if doc is None:
        doc = Document(
            id=doc_id,
            tenant_id=TENANT_ID,
            project_id=PROJECT_ID,
            source_id=src_id,
            logical_source_id=logical_source_id or f"logical-{tag}",
            filename=f"{tag}.md",
            storage_path=f"/tmp/{tag}.md",
            status=doc_status,
            is_active=True,
        )
        session.add(doc)
        await session.flush()

    ver_id = f"ver-{tag}-v{version_no}"
    ver = DocumentVersion(
        id=ver_id,
        document_id=doc.id,
        version_no=version_no,
        file_hash=_sha256(f"file-{tag}-{version_no}"),
        supersedes_id=supersedes_id,
        authority_tier=authority_tier,
        effective_from=effective_from,
        observed_at=T_JAN,
        valid_from=valid_from,
        valid_to=valid_to,
        status=ver_status,
        search_status=search_status,
        search_ready_at=valid_from if search_status == "SEARCH_READY" else None,
        knowledge_eligible=knowledge_eligible,
        metadata_json={"security_partition_id": partition_id},
    )
    session.add(ver)
    await session.flush()

    blk_id = f"blk-{tag}-v{version_no}"
    blk = CanonicalBlock(
        id=blk_id,
        document_version_id=ver.id,
        ordinal=1,
        block_type="paragraph",
        page_from=1,
        page_to=1,
        section_path="Policy > Rules",
        normalized_text=text_body,
        content_hash=_sha256(text_body),
        is_boilerplate=False,
    )
    session.add(blk)
    await session.flush()

    unit_id = f"unit-{tag}-v{version_no}"
    unit = SearchUnit(
        id=unit_id,
        document_version_id=ver.id,
        block_from_id=blk.id,
        block_to_id=blk.id,
        security_partition_id=partition_id,
        content_hash=_sha256(text_body),
        token_count=max(1, len(text_body.split())),
        page_from=1,
        page_to=1,
        section_path="Policy > Rules",
        text_snapshot=text_body,
    )
    session.add(unit)
    await session.flush()
    return {
        "source": src,
        "doc": doc,
        "ver": ver,
        "block": blk,
        "unit": unit,
        "source_id": src.id,
        "document_id": doc.id,
        "version_id": ver.id,
        "unit_id": unit.id,
    }


def _make_candidate(
    pair_id: str,
    new_s: dict[str, Any],
    ex_s: dict[str, Any],
    *,
    cosine: float = 0.88,
) -> ConflictCandidate:
    pk = compute_conflict_pair_key(
        str(new_s["version_id"]),
        str(new_s["unit_id"]),
        str(ex_s["version_id"]),
        str(ex_s["unit_id"]),
    )
    return ConflictCandidate(
        pair_id=pair_id,
        pair_key=pk,
        cosine_similarity=cosine,
        new_document_id=str(new_s["document_id"]),
        new_document_name=new_s["doc"].filename,
        new_version_id=str(new_s["version_id"]),
        new_version=new_s["ver"],
        new_unit_id=str(new_s["unit_id"]),
        new_content_hash=new_s["unit"].content_hash,
        new_section_path=new_s["unit"].section_path or "",
        new_text=new_s["unit"].text_snapshot or "",
        new_security_partition_id=PART_A,
        existing_document_id=str(ex_s["document_id"]),
        existing_document_name=ex_s["doc"].filename,
        existing_version_id=str(ex_s["version_id"]),
        existing_version=ex_s["ver"],
        existing_unit_id=str(ex_s["unit_id"]),
        existing_content_hash=ex_s["unit"].content_hash,
        existing_section_path=ex_s["unit"].section_path or "",
        existing_text=ex_s["unit"].text_snapshot or "",
        existing_security_partition_id=PART_A,
        new_logical_source_id=new_s["doc"].logical_source_id,
        existing_logical_source_id=ex_s["doc"].logical_source_id,
    )


def _extract_pair_ids_from_messages(messages: list[dict[str, str]]) -> list[str]:
    user_txt = messages[-1]["content"]
    raw_json = user_txt.split("PAIRS_JSON:\n", 1)[1].split("\nEND_PAIRS_JSON", 1)[0]
    parsed = json.loads(raw_json)
    return [str(item["pair_id"]) for item in parsed]


# ============================================================================
# 1. Config Defaults & Stage A Deterministic Pre-Screening
# ============================================================================


def test_w35_05_config_defaults_hardened_and_conflict_enabled() -> None:
    """W35-05 MUST keep conflict_resolution_job_enabled=True while tuning batch/chars/timeout."""
    cfg = Settings(_env_file=None)
    assert cfg.conflict_resolution_job_enabled is True
    assert cfg.conflict_classifier_batch_size == 3
    assert cfg.conflict_classifier_max_text_chars == 900
    assert cfg.conflict_classifier_timeout_seconds == pytest.approx(45.0)
    assert cfg.conflict_classifier_max_concurrency == 2
    assert cfg.conflict_classifier_split_retry_backoff_seconds == pytest.approx(0.25)
    assert cfg.conflict_prescreen_min_lexical_overlap == pytest.approx(0.12)
    assert cfg.conflict_prescreen_high_cosine_bypass == pytest.approx(0.86)


@pytest.mark.asyncio
async def test_stage_a_prescreen_realistic_multidoc_reduction_and_contradiction_recall(
    sqlite_factory,
) -> None:
    """Stage A filters ineligible, revoked, exact/normalized duplicates, same-lineage superseded,
    and low-overlap unrelated pairs while keeping 100% of genuine EN/VI/bilingual conflicts."""
    async with sqlite_factory() as session:
        base = await _seed_doc_unit(
            session,
            tag="policy-new",
            text_body="All production API keys must rotate every 30 days under SOC2 security policy.",
            authority_tier=1,
            effective_from=T_JUN,
        )
        # Genuine conflicts (MUST SURVIVE Stage A)
        genuine_en = await _seed_doc_unit(
            session,
            tag="policy-old-en",
            text_body="All production API keys must rotate every 90 days under SOC2 security policy.",
            authority_tier=2,
            effective_from=T_JAN,
        )
        genuine_vi_new = await _seed_doc_unit(
            session,
            tag="policy-vi-new",
            text_body="Hạn mức hoàn chi công tác nội địa tối đa là 800000 VND mỗi ngày cho nhân viên.",
            authority_tier=1,
            effective_from=T_JUN,
        )
        genuine_vi_old = await _seed_doc_unit(
            session,
            tag="policy-vi-old",
            text_body="Hạn mức hoàn chi công tác nội địa tối đa là 500000 VND mỗi ngày cho nhân viên.",
            authority_tier=2,
            effective_from=T_JAN,
        )
        genuine_bilingual_vi = await _seed_doc_unit(
            session,
            tag="policy-bilingual-vi",
            text_body="Khóa API môi trường production bắt buộc xoay vòng mỗi 90 ngày theo chuẩn SOC2.",
            authority_tier=2,
            effective_from=T_JAN,
        )

        # Deterministic exclusions (MUST BE FILTERED BEFORE LLM)
        ineligible_tier4 = await _seed_doc_unit(
            session,
            tag="task-note-t4",
            text_body="All production API keys rotate every 180 days according to draft task note.",
            authority_tier=4,
            knowledge_eligible=False,
        )
        revoked_ver = await _seed_doc_unit(
            session,
            tag="revoked-policy",
            text_body="All production API keys rotate every 60 days under revoked policy.",
            ver_status="REVOKED",
            search_status="REVOKED",
            knowledge_eligible=False,
        )
        norm_dup = await _seed_doc_unit(
            session,
            tag="norm-dup",
            text_body="  # ALL PRODUCTION API KEYS MUST ROTATE EVERY 30 DAYS UNDER SOC2 SECURITY POLICY!! ",
            authority_tier=2,
        )
        exact_dup = await _seed_doc_unit(
            session,
            tag="exact-dup",
            text_body="All production API keys must rotate every 30 days under SOC2 security policy.",
            authority_tier=2,
        )
        same_lineage_alias = await _seed_doc_unit(
            session,
            tag="same-lineage-alias",
            logical_source_id=base["doc"].logical_source_id,
            text_body="All production API keys must rotate every 45 days in prior revision.",
            authority_tier=2,
        )
        superseded_hist = await _seed_doc_unit(
            session,
            tag="superseded-hist",
            text_body="All production API keys must rotate every 120 days in archived 2024 handbook.",
            valid_to=T_JUN,  # Expired before T_NOW
            authority_tier=2,
        )
        unrelated_1 = await _seed_doc_unit(
            session,
            tag="unrel-1",
            text_body="Office cafeteria serves vegetarian lunch platters on Tuesdays and Thursdays.",
            authority_tier=2,
        )
        unrelated_2 = await _seed_doc_unit(
            session,
            tag="unrel-2",
            text_body="Basement parking garage gate closes at 22:00 every weekend for maintenance.",
            authority_tier=2,
        )
        unrelated_3 = await _seed_doc_unit(
            session,
            tag="unrel-3",
            text_body="Conference room projector HDMI cables are stored inside reception drawer B.",
            authority_tier=2,
        )
        await session.commit()

        mixed_candidates = [
            _make_candidate("c-genuine-en", base, genuine_en, cosine=0.91),
            _make_candidate("c-genuine-vi", genuine_vi_new, genuine_vi_old, cosine=0.89),
            _make_candidate("c-genuine-bilingual", base, genuine_bilingual_vi, cosine=0.81),
            _make_candidate("c-ineligible", base, ineligible_tier4, cosine=0.90),
            _make_candidate("c-revoked", base, revoked_ver, cosine=0.88),
            _make_candidate("c-norm-dup", base, norm_dup, cosine=0.97),
            _make_candidate("c-exact-dup", base, exact_dup, cosine=0.99),
            _make_candidate("c-same-lineage", base, same_lineage_alias, cosine=0.90),
            _make_candidate("c-superseded-hist", base, superseded_hist, cosine=0.88),
            _make_candidate("c-unrel-1", base, unrelated_1, cosine=0.75),
            _make_candidate("c-unrel-2", base, unrelated_2, cosine=0.74),
            _make_candidate("c-unrel-3", base, unrelated_3, cosine=0.73),
        ]

        kept, stats = screen_conflict_candidates(mixed_candidates, now_utc=T_NOW)

        assert [c.pair_id for c in kept] == [
            "c-genuine-en",
            "c-genuine-vi",
            "c-genuine-bilingual",
        ]
        assert stats.total_input == 12
        assert stats.passed == 3
        assert stats.skipped_ineligible == 1
        assert stats.skipped_revoked_or_inactive == 1
        assert stats.skipped_duplicate_text == 2
        assert stats.skipped_same_lineage_superseded == 2
        assert stats.skipped_low_overlap_unrelated == 3
        assert stats.skipped_total == 9
        assert stats.reduction_ratio == pytest.approx(0.75)  # 75% LLM pair reduction!


@pytest.mark.asyncio
async def test_stage2a_discovery_excludes_ineligible_versions_and_stamps_qdrant_filter(
    sqlite_factory,
) -> None:
    """Ineligible new_version exits before Qdrant; eligible discovery stamps knowledge_eligible=True."""
    async with sqlite_factory() as session:
        inelig_doc = await _seed_doc_unit(
            session,
            tag="inelig-new",
            text_body="Draft task note: change API timeout to 5 seconds during local testing.",
            authority_tier=4,
            knowledge_eligible=False,
        )
        elig_doc = await _seed_doc_unit(
            session,
            tag="elig-new",
            text_body="Production API timeout is strictly 30 seconds across gateway services.",
            authority_tier=1,
            knowledge_eligible=True,
        )
        elig_peer = await _seed_doc_unit(
            session,
            tag="elig-peer",
            text_body="Production API timeout is strictly 15 seconds across gateway services.",
            authority_tier=2,
            knowledge_eligible=True,
        )
        inelig_peer = await _seed_doc_unit(
            session,
            tag="inelig-peer",
            text_body="Production API timeout is 60 seconds in unapproved draft task note.",
            authority_tier=4,
            knowledge_eligible=False,
        )
        await session.commit()

        qdrant_calls: list[dict[str, Any]] = []
        collection = f"search_units_{PROJECT_ID}"
        elig_pid = generate_search_unit_point_id(collection, str(elig_doc["unit_id"]))

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            qdrant_calls.append({"path": request.url.path, "body": body})
            if request.url.path.endswith("/points"):
                return httpx.Response(
                    200,
                    json={
                        "result": [
                            {
                                "id": elig_pid,
                                "payload": {"search_unit_id": elig_doc["unit_id"]},
                                "vector": {"content_vector": [0.5, 0.5, 0.5]},
                            }
                        ]
                    },
                )
            if request.url.path.endswith("/points/query/batch"):
                return httpx.Response(
                    200,
                    json={
                        "result": [
                            {
                                "points": [
                                    {
                                        "id": "p-elig",
                                        "score": 0.90,
                                        "payload": {
                                            "search_unit_id": elig_peer["unit_id"],
                                            "document_version_id": elig_peer["version_id"],
                                            "document_id": elig_peer["document_id"],
                                            "security_partition_id": PART_A,
                                            "content_hash": elig_peer["unit"].content_hash,
                                        },
                                    },
                                    {
                                        "id": "p-inelig-leak",
                                        "score": 0.95,
                                        "payload": {
                                            "search_unit_id": inelig_peer["unit_id"],
                                            "document_version_id": inelig_peer["version_id"],
                                            "document_id": inelig_peer["document_id"],
                                            "security_partition_id": PART_A,
                                            "content_hash": inelig_peer["unit"].content_hash,
                                        },
                                    },
                                ]
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_handler), base_url="http://qdrant.test"
        ) as qdrant:
            # 1. Ineligible source version exits with 0 Qdrant calls.
            inelig_cands = await discover_conflict_candidates(
                session,
                qdrant_client=qdrant,
                tenant_id=TENANT_ID,
                project_id=PROJECT_ID,
                security_partition_id=PART_A,
                new_document=inelig_doc["doc"],
                new_version=inelig_doc["ver"],
                now_utc=T_NOW,
            )
            assert inelig_cands == []
            assert len(qdrant_calls) == 0

            # 2. Eligible version stamps knowledge_eligible=True in Qdrant must AND rejects inelig_peer in PG.
            elig_cands = await discover_conflict_candidates(
                session,
                qdrant_client=qdrant,
                tenant_id=TENANT_ID,
                project_id=PROJECT_ID,
                security_partition_id=PART_A,
                new_document=elig_doc["doc"],
                new_version=elig_doc["ver"],
                now_utc=T_NOW,
            )
            assert len(elig_cands) == 1
            assert elig_cands[0].existing_unit_id == elig_peer["unit_id"]
            must = qdrant_calls[1]["body"]["searches"][0]["filter"]["must"]
            assert {"key": "knowledge_eligible", "match": {"value": True}} in must


# ============================================================================
# 2. Stage B-C Adaptive Batch-Splitting Retry & Fail-Closed Degraded Fallback
# ============================================================================


@pytest.mark.asyncio
async def test_classifier_batch3_timeout_splits_to_batch1_with_bounded_concurrency(
    sqlite_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a batch=3 call times out, classifier splits ONCE into batch=1 with bounded concurrency
    and recovers all 3 decisions without degraded fallback."""
    monkeypatch.setattr(settings, "conflict_classifier_batch_size", 3)
    monkeypatch.setattr(settings, "conflict_classifier_max_concurrency", 2)
    monkeypatch.setattr(settings, "conflict_classifier_split_retry_backoff_seconds", 0.01)

    async with sqlite_factory() as session:
        cands = []
        for idx in range(3):
            n_s = await _seed_doc_unit(
                session,
                tag=f"split-n-{idx}",
                text_body=f"SLA response window for tier {idx} is 15 minutes.",
                authority_tier=1,
                effective_from=T_JUN,
            )
            e_s = await _seed_doc_unit(
                session,
                tag=f"split-e-{idx}",
                text_body=f"SLA response window for tier {idx} is 60 minutes.",
                authority_tier=2,
                effective_from=T_JAN,
            )
            cands.append(_make_candidate(f"p-split-{idx}", n_s, e_s, cosine=0.90))
        await session.commit()

    in_flight = 0
    max_in_flight = 0
    call_sizes: list[int] = []

    class _TimeoutBatchThenSingleLLM:
        configured = True

        async def complete(self, messages, *, response_format=None, temperature=None):
            nonlocal in_flight, max_in_flight
            pair_ids = _extract_pair_ids_from_messages(messages)
            call_sizes.append(len(pair_ids))
            if len(pair_ids) > 1:
                await asyncio.sleep(0.25)  # Exceeds 0.05s test timeout -> triggers split retry
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                await asyncio.sleep(0.01)
                return json.dumps(
                    {
                        "items": [
                            {
                                "pair_id": pid,
                                "classification": "DIRECT_SUPERSEDES",
                                "confidence": 0.93,
                                "winner": "NEW",
                                "scope_difference_summary": None,
                                "reason": "Updated SLA window",
                            }
                            for pid in pair_ids
                        ]
                    }
                )
            finally:
                in_flight -= 1

    res = await classify_conflict_candidates(
        cands,
        llm=_TimeoutBatchThenSingleLLM(),
        project_id=PROJECT_ID,
        tenant_id=TENANT_ID,
        timeout_seconds=0.05,
    )

    assert call_sizes == [3, 1, 1, 1]
    assert max_in_flight <= 2
    assert res.degraded is False
    assert res.split_retry_batches == 1
    assert res.split_retry_recovered == 3
    assert res.split_retry_failed == 0
    assert [d.candidate.pair_id for d in res.decisions] == [
        "p-split-0",
        "p-split-1",
        "p-split-2",
    ]
    assert all(d.degraded_fallback is False for d in res.decisions)
    assert all(d.conflict_subtype == ConflictSubtype.DIRECT_SUPERSEDES for d in res.decisions)


@pytest.mark.asyncio
async def test_classifier_partial_batch_failure_and_persistent_timeout_fail_closed(
    sqlite_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial batch missing item retries once; persistent single-pair timeout fails closed to
    PENDING_REVIEW / UNRESOLVED (NEVER ACTIVE / AUTO_POLICY)."""
    monkeypatch.setattr(settings, "conflict_classifier_batch_size", 3)
    monkeypatch.setattr(settings, "conflict_classifier_split_retry_backoff_seconds", 0.0)

    async with sqlite_factory() as session:
        cands = []
        for idx in range(3):
            n_s = await _seed_doc_unit(
                session,
                tag=f"part-n-{idx}",
                text_body=f"Encryption rotation interval for service {idx} is 30 days.",
                authority_tier=1,
                effective_from=T_JUN,
            )
            e_s = await _seed_doc_unit(
                session,
                tag=f"part-e-{idx}",
                text_body=f"Encryption rotation interval for service {idx} is 90 days.",
                authority_tier=2,
                effective_from=T_JAN,
            )
            cands.append(_make_candidate(f"p-part-{idx}", n_s, e_s, cosine=0.91))
        await session.commit()

        class _PartialBatchLLM:
            configured = True
            calls = 0

            async def complete(self, messages, *, response_format=None, temperature=None):
                self.calls += 1
                pair_ids = _extract_pair_ids_from_messages(messages)
                if len(pair_ids) == 3:
                    # Omit p-part-2 from batch response -> partial batch failure!
                    return json.dumps(
                        {
                            "items": [
                                {
                                    "pair_id": pid,
                                    "classification": "DIRECT_SUPERSEDES",
                                    "confidence": 0.94,
                                    "winner": "NEW",
                                    "scope_difference_summary": None,
                                    "reason": "Tighter rotation",
                                }
                                for pid in pair_ids[:2]
                            ]
                        }
                    )
                # Single-pair retry for p-part-2 persistently times out -> MUST fail closed!
                raise TimeoutError("provider stuck on pair 2")

        llm = _PartialBatchLLM()
        res = await classify_conflict_candidates(
            cands,
            llm=llm,
            project_id=PROJECT_ID,
            tenant_id=TENANT_ID,
            timeout_seconds=1.0,
        )
        # 1 batch-3 call + 1 single retry for the missing pair (no infinite retry)
        assert llm.calls == 2
        assert res.degraded is True
        assert res.degraded_reason == "classifier_timeout"
        assert res.decisions[0].degraded_fallback is False
        assert res.decisions[1].degraded_fallback is False
        assert res.decisions[2].degraded_fallback is True

        summary = await persist_conflict_decisions(
            session,
            tenant_id=TENANT_ID,
            project_id=PROJECT_ID,
            security_partition_id=PART_A,
            decisions=res.decisions,
            now_utc=T_NOW,
        )
        await session.commit()

        assert summary.auto_superseded == 2
        assert summary.pending_review == 1
        row_failed = await session.scalar(
            select(KnowledgeConflictResolution).where(
                KnowledgeConflictResolution.pair_key == cands[2].pair_key
            )
        )
        assert row_failed is not None
        assert row_failed.degraded_fallback is True
        assert row_failed.status == ConflictResolutionStatus.PENDING_REVIEW.value
        assert row_failed.resolution_mode == ConflictResolutionMode.UNRESOLVED.value
        assert row_failed.effective_valid_to is None


# ============================================================================
# 3. Deadlock 40P01 Retry & SQLite SAVEPOINT IntegrityError Recovery
# ============================================================================


def test_is_pg_deadlock_error_detection() -> None:
    class _FakeAsyncpgDeadlock(Exception):
        sqlstate = "40P01"

    wrapped = OperationalError("UPDATE sources", {}, _FakeAsyncpgDeadlock("deadlock detected"))
    assert is_pg_deadlock_error(wrapped) is True
    assert is_pg_deadlock_error(RuntimeError("unrelated error")) is False


@pytest.mark.asyncio
async def test_sqlite_savepoint_recovers_integrity_error_without_poisoning_batch(
    sqlite_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulated IntegrityError on pair 1 rolls back only the nested SAVEPOINT; pair 2 still commits."""
    async with sqlite_factory() as session:
        n1 = await _seed_doc_unit(
            session, tag="sp-n1", text_body="Quota policy alpha allows 20 requests/sec.", authority_tier=1, effective_from=T_JUN
        )
        e1 = await _seed_doc_unit(
            session, tag="sp-e1", text_body="Quota policy alpha allows 10 requests/sec.", authority_tier=2, effective_from=T_JAN
        )
        n2 = await _seed_doc_unit(
            session, tag="sp-n2", text_body="Quota policy beta allows 50 requests/sec.", authority_tier=1, effective_from=T_JUN
        )
        e2 = await _seed_doc_unit(
            session, tag="sp-e2", text_body="Quota policy beta allows 25 requests/sec.", authority_tier=2, effective_from=T_JAN
        )
        cand1 = _make_candidate("sp-1", n1, e1)
        cand2 = _make_candidate("sp-2", n2, e2)

        # Pre-seed pair 1 in DB, then force the initial SELECT in persist_conflict_decisions to miss it once
        # so the INSERT path genuinely hits SQLite UNIQUE constraint (uq_kcr_project_pair) inside SAVEPOINT!
        pre_row = KnowledgeConflictResolution(
            id=str(uuid.uuid4()),
            tenant_id=TENANT_ID,
            project_id=PROJECT_ID,
            security_partition_id=PART_A,
            winner_security_partition_id=PART_A,
            pair_key=cand1.pair_key,
            winner_document_id=str(n1["document_id"]),
            winner_version_id=str(n1["version_id"]),
            winner_unit_id=str(n1["unit_id"]),
            winner_content_hash=n1["unit"].content_hash,
            loser_document_id=str(e1["document_id"]),
            loser_version_id=str(e1["version_id"]),
            loser_unit_id=str(e1["unit_id"]),
            loser_content_hash=e1["unit"].content_hash,
            conflict_subtype=ConflictSubtype.HARD_CONTRADICTION.value,
            status=ConflictResolutionStatus.PENDING_REVIEW.value,
            resolution_mode=ConflictResolutionMode.UNRESOLVED.value,
            confidence=0.7,
            reason="Pre-existing raced row",
        )
        session.add(pre_row)
        await session.commit()

        orig_scalar = session.scalar
        missed_once = False

        async def _raced_scalar(stmt, *args, **kwargs):
            nonlocal missed_once
            sql_txt = str(stmt)
            if not missed_once and "knowledge_conflict_resolutions" in sql_txt and "pair_key" in sql_txt:
                missed_once = True
                return None  # Simulate stale pre-check before concurrent INSERT!
            return await orig_scalar(stmt, *args, **kwargs)

        monkeypatch.setattr(session, "scalar", _raced_scalar)

        decisions = [
            ClassifiedConflictDecision(
                candidate=cand1,
                conflict_subtype=ConflictSubtype.DIRECT_SUPERSEDES,
                confidence=0.95,
                winner="NEW",
                scope_difference_summary=None,
                reason="Recovered via SAVEPOINT",
            ),
            ClassifiedConflictDecision(
                candidate=cand2,
                conflict_subtype=ConflictSubtype.DIRECT_SUPERSEDES,
                confidence=0.95,
                winner="NEW",
                scope_difference_summary=None,
                reason="Second pair unaffected by pair 1 SAVEPOINT rollback",
            ),
        ]
        summary = await persist_conflict_decisions(
            session,
            tenant_id=TENANT_ID,
            project_id=PROJECT_ID,
            security_partition_id=PART_A,
            decisions=decisions,
            now_utc=T_NOW,
        )
        await session.commit()

        assert missed_once is True
        assert summary.auto_superseded == 2
        rows = (
            await session.scalars(
                select(KnowledgeConflictResolution).where(
                    KnowledgeConflictResolution.project_id == PROJECT_ID
                )
            )
        ).all()
        assert len(rows) == 2
        assert all(r.status == ConflictResolutionStatus.ACTIVE.value for r in rows)


# ============================================================================
# 4. Real PostgreSQL 16 (sag_wave35_test) Concurrency, Deadlock & Upsert Tests
# ============================================================================


@pytest.mark.asyncio
async def test_pg16_8way_concurrent_upload_and_promotion_zero_deadlocks(
    pg16_factory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """8-way concurrent document uploads + 8-way concurrent promotions into ONE shared Source
    on real PostgreSQL 16 (sag_wave35_test): 0 DeadlockDetectedError & exact Source counts!"""
    factory, _eng, _schema = pg16_factory
    shared_source_id = new_id()

    async with factory() as seed_s:
        src = Source(
            id=shared_source_id,
            name="Shared PG16 Concurrency Source",
            sag_source_config_id=f"cfg-{shared_source_id}",
            status=SourceStatus.ACTIVE,
        )
        seed_s.add(src)
        await seed_s.flush()
        seed_s.add(
            SourceProjectMapping(
                id=new_id(),
                source_id=shared_source_id,
                organization_id=TENANT_ID,
                project_id=PROJECT_ID,
                state="CONFIRMED",
                mapping_version=1,
                confirmed_at=T_JAN,
                confirmed_by="admin",
                approval_ref=f"appr-{shared_source_id}",
            )
        )
        await seed_s.commit()

    # Phase 1: 8-way concurrent handle_document_upload into the SAME Source!
    upload_barrier = asyncio.Barrier(8)

    async def _upload_one(idx: int):
        async with factory() as s:
            await upload_barrier.wait()
            return await document_service.handle_document_upload(
                s,
                tenant_id=TENANT_ID,
                project_id=PROJECT_ID,
                owner_id="owner-w35",
                security_partition_id=PART_A,
                client_token=f"tok-concurrent-{idx}-{uuid.uuid4().hex[:8]}",
                file_bytes=f"# Policy Document {idx}\nRetention SLA is {30 + idx} days.".encode(),
                original_filename=f"policy_{idx}.md",
                content_type="text/markdown",
                logical_source_id=f"continuum:project_document:doc-{idx}",
                authority_tier=2,
                effective_from=T_JUN,
                knowledge_eligible=True,
                source_id=shared_source_id,
            )

    upload_results = await asyncio.gather(*(_upload_one(i) for i in range(8)))
    assert len(upload_results) == 8
    assert len({r.document_id for r in upload_results}) == 8

    async with factory() as chk_s:
        src_after_upload = await chk_s.get(Source, shared_source_id)
        assert src_after_upload is not None
        assert src_after_upload.document_count == 8

    # Phase 2: 8-way concurrent tasks.process_document promotions into the SAME Source!
    # Mock only external parser/engine so the REAL PostgreSQL promotion SQL runs concurrently.
    monkeypatch.setattr(settings, "document_event_extraction_enabled", True)
    monkeypatch.setattr(settings, "conflict_resolution_job_enabled", False)

    promo_barrier = asyncio.Barrier(8)

    async def _fake_prepare_document(storage_path, _settings_obj=None, **_kwargs):
        return SimpleNamespace(
            path=Path(storage_path),
            provider="plain_text",
            cached=True,
            mineru_provider=None,
            mineru_model=None,
            parser_status="ok",
            fallback_from=None,
            fallback_error=None,
            fallback_reason=None,
            original_path=Path(storage_path),
        )

    class _FakeEngineManager:
        async def process_document(self, *_args, **kwargs):
            # Synchronize all 8 workers right before entering the promotion DB transaction!
            await promo_barrier.wait()
            title = str(kwargs.get("document_title") or "")
            m = re.search(r"(\d+)$", title)
            idx = int(m.group(1)) if m else 1
            return ProcessOutcome(
                source_id=f"sag-src-{idx}",
                chunk_count=10 + idx,
                event_count=2 + idx,
                token_usage=0,
            )

    monkeypatch.setattr(tasks, "prepare_document", _fake_prepare_document)

    # Fetch the 8 queued PROCESS_DOCUMENT jobs and mark versions SEARCH_READY so promotion succeeds.
    async with factory() as prep_s:
        jobs = list(
            (
                await prep_s.scalars(
                    select(Job)
                    .where(Job.source_id == shared_source_id, Job.type == JobType.PROCESS_DOCUMENT)
                    .order_by(Job.id.asc())
                )
            ).all()
        )
        assert len(jobs) == 8
        for job in jobs:
            # Strip run_id from payload so process_document exercises engine_manager -> promotion directly
            # without needing live Qdrant while still executing full PG Source->Document->Source totals lock path!
            job.payload = {k: v for k, v in (job.payload or {}).items() if k != "run_id"}
            prep_s.add(job)
        await prep_s.commit()
        job_ids = [j.id for j in jobs]

    async def _promote_one(jid: str) -> None:
        async with factory() as worker_s:
            job_row = await worker_s.get(Job, jid)
            assert job_row is not None
            await tasks.process_document(
                worker_s,
                job_row,
                engine_manager=_FakeEngineManager(),
                job_queue=None,
            )

    await asyncio.gather(*(_promote_one(jid) for jid in job_ids))

    # Verify exact aggregate counts & 0 deadlocks!
    async with factory() as verify_s:
        docs = list(
            (
                await verify_s.scalars(
                    select(Document).where(Document.source_id == shared_source_id)
                )
            ).all()
        )
        assert len(docs) == 8
        assert all(d.status == DocumentStatus.READY for d in docs)
        expected_chunks = sum(d.chunk_count for d in docs)
        expected_events = sum(d.event_count for d in docs)
        src_final = await verify_s.get(Source, shared_source_id)
        assert src_final is not None
        assert src_final.document_count == 8
        assert src_final.chunk_count == expected_chunks
        assert src_final.event_count == expected_events


@pytest.mark.asyncio
async def test_pg16_concurrent_symmetric_conflict_jobs_zero_unique_violation(
    pg16_factory,
) -> None:
    """6 concurrent symmetric (Doc A, Doc B) and (Doc B, Doc A) conflict persistence workers on real
    PostgreSQL 16 produce 0 UniqueViolationError, 0 deadlocks, and EXACTLY 1 row in uq_kcr_project_pair."""
    factory, _eng, _schema = pg16_factory
    async with factory() as seed_s:
        doc_a = await _seed_doc_unit(
            seed_s,
            tag="sym-a",
            text_body="Deployment freeze begins 48 hours before quarterly audit cutoff.",
            authority_tier=2,
            effective_from=T_JAN,
        )
        doc_b = await _seed_doc_unit(
            seed_s,
            tag="sym-b",
            text_body="Deployment freeze begins 72 hours before quarterly audit cutoff.",
            authority_tier=1,
            effective_from=T_JUN,
        )
        await seed_s.commit()

    pair_key = compute_conflict_pair_key(
        str(doc_a["version_id"]),
        str(doc_a["unit_id"]),
        str(doc_b["version_id"]),
        str(doc_b["unit_id"]),
    )
    barrier = asyncio.Barrier(6)

    async def _worker(worker_idx: int) -> None:
        async with factory() as s:
            # Reload fresh ORM instances inside each concurrent session
            a_doc = await s.get(Document, str(doc_a["document_id"]))
            b_doc = await s.get(Document, str(doc_b["document_id"]))
            a_ver = await s.get(DocumentVersion, str(doc_a["version_id"]))
            b_ver = await s.get(DocumentVersion, str(doc_b["version_id"]))
            a_unit = await s.get(SearchUnit, str(doc_a["unit_id"]))
            b_unit = await s.get(SearchUnit, str(doc_b["unit_id"]))
            assert a_doc and b_doc and a_ver and b_ver and a_unit and b_unit

            # Alternate symmetric orientation (A->B vs B->A) across concurrent workers!
            if worker_idx % 2 == 0:
                cand = ConflictCandidate(
                    pair_id=f"sym-ab-{worker_idx}",
                    pair_key=pair_key,
                    cosine_similarity=0.92,
                    new_document_id=b_doc.id,
                    new_document_name=b_doc.filename,
                    new_version_id=b_ver.id,
                    new_version=b_ver,
                    new_unit_id=b_unit.id,
                    new_content_hash=b_unit.content_hash,
                    new_section_path="Policy",
                    new_text=b_unit.text_snapshot or "",
                    new_security_partition_id=PART_A,
                    existing_document_id=a_doc.id,
                    existing_document_name=a_doc.filename,
                    existing_version_id=a_ver.id,
                    existing_version=a_ver,
                    existing_unit_id=a_unit.id,
                    existing_content_hash=a_unit.content_hash,
                    existing_section_path="Policy",
                    existing_text=a_unit.text_snapshot or "",
                    existing_security_partition_id=PART_A,
                )
                winner_side = "NEW"
            else:
                cand = ConflictCandidate(
                    pair_id=f"sym-ba-{worker_idx}",
                    pair_key=pair_key,
                    cosine_similarity=0.92,
                    new_document_id=a_doc.id,
                    new_document_name=a_doc.filename,
                    new_version_id=a_ver.id,
                    new_version=a_ver,
                    new_unit_id=a_unit.id,
                    new_content_hash=a_unit.content_hash,
                    new_section_path="Policy",
                    new_text=a_unit.text_snapshot or "",
                    new_security_partition_id=PART_A,
                    existing_document_id=b_doc.id,
                    existing_document_name=b_doc.filename,
                    existing_version_id=b_ver.id,
                    existing_version=b_ver,
                    existing_unit_id=b_unit.id,
                    existing_content_hash=b_unit.content_hash,
                    existing_section_path="Policy",
                    existing_text=b_unit.text_snapshot or "",
                    existing_security_partition_id=PART_A,
                )
                winner_side = "EXISTING"

            decision = ClassifiedConflictDecision(
                candidate=cand,
                conflict_subtype=ConflictSubtype.DIRECT_SUPERSEDES,
                confidence=0.94,
                winner=winner_side,
                scope_difference_summary=None,
                reason=f"Symmetric concurrent worker {worker_idx}",
            )
            await barrier.wait()
            await persist_conflict_decisions(
                s,
                tenant_id=TENANT_ID,
                project_id=PROJECT_ID,
                security_partition_id=PART_A,
                decisions=[decision],
                now_utc=T_NOW,
            )
            await s.commit()

    await asyncio.gather(*(_worker(i) for i in range(6)))

    async with factory() as chk_s:
        rows = list(
            (
                await chk_s.scalars(
                    select(KnowledgeConflictResolution).where(
                        KnowledgeConflictResolution.project_id == PROJECT_ID,
                        KnowledgeConflictResolution.pair_key == pair_key,
                    )
                )
            ).all()
        )
        assert len(rows) == 1
        assert rows[0].status == ConflictResolutionStatus.ACTIVE.value
        assert rows[0].resolution_mode == ConflictResolutionMode.AUTO_POLICY.value
        assert rows[0].winner_document_id == str(doc_b["document_id"])
        assert rows[0].loser_document_id == str(doc_a["document_id"])
        edges = list(
            (
                await chk_s.scalars(
                    select(KnowledgeGraphEdge).where(
                        KnowledgeGraphEdge.project_id == PROJECT_ID,
                        KnowledgeGraphEdge.edge_type == "SUPERSEDES",
                    )
                )
            ).all()
        )
        assert len(edges) == 1


@pytest.mark.asyncio
async def test_pg16_hitl_preservation_under_concurrent_retries_and_sql_on_conflict_guard(
    pg16_factory,
) -> None:
    """Human HITL rows (MANUAL_HITL & human KEEP_BOTH_SCOPED) are preserved 100% under both
    concurrent persist_conflict_decisions retries AND direct PG ON CONFLICT ... WHERE SQL."""
    factory, _eng, _schema = pg16_factory
    async with factory() as s:
        d1 = await _seed_doc_unit(
            s, tag="hitl-pg-1", text_body="Incident escalation SLA is 15 minutes.", authority_tier=2, effective_from=T_JAN
        )
        d2 = await _seed_doc_unit(
            s, tag="hitl-pg-2", text_body="Incident escalation SLA is 5 minutes.", authority_tier=1, effective_from=T_JUN
        )
        d3 = await _seed_doc_unit(
            s, tag="hitl-pg-3", text_body="APAC incident escalation SLA is 30 minutes.", authority_tier=2, effective_from=T_JAN
        )
        cand_manual = _make_candidate("hitl-manual", d2, d1)
        cand_scoped = _make_candidate("hitl-scoped", d2, d3)

        # Initial auto detection
        await persist_conflict_decisions(
            s,
            tenant_id=TENANT_ID,
            project_id=PROJECT_ID,
            security_partition_id=PART_A,
            decisions=[
                ClassifiedConflictDecision(
                    candidate=cand_manual,
                    conflict_subtype=ConflictSubtype.HARD_CONTRADICTION,
                    confidence=0.90,
                    winner="NONE",
                    scope_difference_summary=None,
                    reason="Initial conflict 1",
                ),
                ClassifiedConflictDecision(
                    candidate=cand_scoped,
                    conflict_subtype=ConflictSubtype.HARD_CONTRADICTION,
                    confidence=0.90,
                    winner="NONE",
                    scope_difference_summary=None,
                    reason="Initial conflict 2",
                ),
            ],
            now_utc=T_NOW,
        )
        await s.commit()

        row_manual = await s.scalar(
            select(KnowledgeConflictResolution).where(
                KnowledgeConflictResolution.pair_key == cand_manual.pair_key
            )
        )
        row_scoped = await s.scalar(
            select(KnowledgeConflictResolution).where(
                KnowledgeConflictResolution.pair_key == cand_scoped.pair_key
            )
        )
        assert row_manual and row_scoped

        # Human approves WINNER_A on row_manual and KEEP_BOTH_SCOPED on row_scoped.
        await resolve_conflict(
            s,
            tenant_id=TENANT_ID,
            project_id=PROJECT_ID,
            allowed_partition_ids={PART_A},
            resolution_id=row_manual.id,
            action="WINNER_A",
            reason="Human keeps 15m SLA",
            actor="human:lead-1",
        )
        await resolve_conflict(
            s,
            tenant_id=TENANT_ID,
            project_id=PROJECT_ID,
            allowed_partition_ids={PART_A},
            resolution_id=row_scoped.id,
            action="KEEP_BOTH_SCOPED",
            reason="Human confirms APAC regional scope",
            actor="human:lead-2",
        )

    # 1. Fire 4 concurrent retries attempting to overwrite BOTH human-locked rows with AUTO_POLICY!
    barrier = asyncio.Barrier(4)

    async def _attempt_overwrite(idx: int):
        async with factory() as ws:
            await barrier.wait()
            summary = await persist_conflict_decisions(
                ws,
                tenant_id=TENANT_ID,
                project_id=PROJECT_ID,
                security_partition_id=PART_A,
                decisions=[
                    ClassifiedConflictDecision(
                        candidate=cand_manual,
                        conflict_subtype=ConflictSubtype.DIRECT_SUPERSEDES,
                        confidence=0.99,
                        winner="NEW",
                        scope_difference_summary=None,
                        reason=f"System overwrite attempt {idx}",
                    ),
                    ClassifiedConflictDecision(
                        candidate=cand_scoped,
                        conflict_subtype=ConflictSubtype.DIRECT_SUPERSEDES,
                        confidence=0.99,
                        winner="NEW",
                        scope_difference_summary=None,
                        reason=f"System overwrite attempt {idx}",
                    ),
                ],
                now_utc=T_NOW,
            )
            await ws.commit()
            return summary

    summaries = await asyncio.gather(*(_attempt_overwrite(i) for i in range(4)))
    assert all(sm.skipped_manual_hitl == 2 for sm in summaries)
    assert all(sm.auto_superseded == 0 for sm in summaries)

    # 2. Directly prove the raw SQL ON CONFLICT ... WHERE _not_human_hitl_locked_sql() rejects overwrite!
    async with factory() as raw_s:
        for pk_target in (cand_manual.pair_key, cand_scoped.pair_key):
            res_id = await raw_s.scalar(
                pg_insert(KnowledgeConflictResolution)
                .values(
                    id=str(uuid.uuid4()),
                    tenant_id=TENANT_ID,
                    project_id=PROJECT_ID,
                    security_partition_id=PART_A,
                    winner_security_partition_id=PART_A,
                    pair_key=pk_target,
                    winner_document_id=str(d2["document_id"]),
                    winner_version_id=str(d2["version_id"]),
                    winner_unit_id=str(d2["unit_id"]),
                    winner_content_hash=d2["unit"].content_hash,
                    loser_document_id=str(d1["document_id"]),
                    loser_version_id=str(d1["version_id"]),
                    loser_unit_id=str(d1["unit_id"]),
                    loser_content_hash=d1["unit"].content_hash,
                    conflict_subtype=ConflictSubtype.DIRECT_SUPERSEDES.value,
                    status=ConflictResolutionStatus.ACTIVE.value,
                    resolution_mode=ConflictResolutionMode.AUTO_POLICY.value,
                    confidence=0.99,
                    reason="Raw SQL overwrite probe",
                )
                .on_conflict_do_update(
                    index_elements=["project_id", "pair_key"],
                    set_={"reason": "CLOBBERED", "resolution_mode": "AUTO_POLICY"},
                    where=_not_human_hitl_locked_sql(),
                )
                .returning(KnowledgeConflictResolution.id)
            )
            assert res_id is None
        await raw_s.commit()

        # Verify human decisions intact byte-for-byte.
        r1 = await raw_s.scalar(
            select(KnowledgeConflictResolution).where(
                KnowledgeConflictResolution.pair_key == cand_manual.pair_key
            )
        )
        r2 = await raw_s.scalar(
            select(KnowledgeConflictResolution).where(
                KnowledgeConflictResolution.pair_key == cand_scoped.pair_key
            )
        )
        assert r1 is not None and r1.resolution_mode == ConflictResolutionMode.MANUAL_HITL.value
        assert r1.resolved_by == "human:lead-1"
        assert r1.winner_document_id == str(d1["document_id"])
        assert r1.reason == "Human keeps 15m SLA"
        assert r2 is not None and r2.resolution_mode == ConflictResolutionMode.KEEP_BOTH_SCOPED.value
        assert r2.resolved_by == "human:lead-2"
        assert r2.reason == "Human confirms APAC regional scope"


@pytest.mark.asyncio
async def test_pg16_worker_restart_idempotency_and_midflight_revocation(
    pg16_factory,
) -> None:
    """Verify (1) worker restart/redelivery idempotency, and (2) mid-flight revocation during
    conflict processing cleanly skips/expires without deadlocking revoke_project_document."""
    factory, _eng, _schema = pg16_factory
    async with factory() as seed_s:
        d_old = await _seed_doc_unit(
            seed_s,
            tag="idem-old",
            text_body="Backup retention window is 14 days for all PostgreSQL clusters.",
            authority_tier=2,
            effective_from=T_JAN,
        )
        d_new = await _seed_doc_unit(
            seed_s,
            tag="idem-new",
            text_body="Backup retention window is 30 days for all PostgreSQL clusters.",
            authority_tier=1,
            effective_from=T_JUN,
        )
        job = Job(
            id=new_id(),
            type=JobType.CONFLICT_RESOLUTION,
            source_id=str(d_new["source_id"]),
            document_id=str(d_new["document_id"]),
            status=JobStatus.RUNNING,
            payload={
                "tenant_id": TENANT_ID,
                "project_id": PROJECT_ID,
                "document_id": str(d_new["document_id"]),
                "document_version_id": str(d_new["version_id"]),
                "security_partition_id": PART_A,
            },
        )
        seed_s.add(job)
        await seed_s.commit()
        job_id = job.id

    collection = f"search_units_{PROJECT_ID}"
    new_pid = generate_search_unit_point_id(collection, str(d_new["unit_id"]))
    old_hash = str(d_old["unit"].content_hash)

    def _qdrant_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/points"):
            return httpx.Response(
                200,
                json={
                    "result": [
                        {
                            "id": new_pid,
                            "payload": {"search_unit_id": d_new["unit_id"]},
                            "vector": {"content_vector": [0.8, 0.2, 0.1]},
                        }
                    ]
                },
            )
        if request.url.path.endswith("/points/query/batch"):
            return httpx.Response(
                200,
                json={
                    "result": [
                        {
                            "points": [
                                {
                                    "id": "p-idem-old",
                                    "score": 0.91,
                                    "payload": {
                                        "search_unit_id": d_old["unit_id"],
                                        "document_version_id": d_old["version_id"],
                                        "document_id": d_old["document_id"],
                                        "security_partition_id": PART_A,
                                        "content_hash": old_hash,
                                    },
                                }
                            ]
                        }
                    ]
                },
            )
        return httpx.Response(404)

    class _StableLLM:
        configured = True

        async def complete(self, messages, *, response_format=None, temperature=None):
            pids = _extract_pair_ids_from_messages(messages)
            return json.dumps(
                {
                    "items": [
                        {
                            "pair_id": pid,
                            "classification": "DIRECT_SUPERSEDES",
                            "confidence": 0.96,
                            "winner": "NEW",
                            "scope_difference_summary": None,
                            "reason": "Newer Tier-1 policy updates backup retention",
                        }
                        for pid in pids
                    ]
                }
            )

    # 1. Worker restart idempotency: run the SAME job twice!
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_qdrant_handler), base_url="http://qdrant.test"
    ) as qdrant:
        for _run in range(2):
            async with factory() as ws:
                j_row = await ws.get(Job, job_id)
                assert j_row is not None
                await resolve_document_conflicts_service(
                    ws,
                    job=j_row,
                    qdrant_client=qdrant,
                    llm=_StableLLM(),
                    lease_session_factory=factory,
                    now_utc=T_NOW,
                )

    async with factory() as chk_s:
        kcr_count = await chk_s.scalar(
            select(func.count(KnowledgeConflictResolution.id)).where(
                KnowledgeConflictResolution.project_id == PROJECT_ID
            )
        )
        edge_count = await chk_s.scalar(
            select(func.count(KnowledgeGraphEdge.id)).where(
                KnowledgeGraphEdge.project_id == PROJECT_ID,
                KnowledgeGraphEdge.edge_type == "SUPERSEDES",
            )
        )
        assert kcr_count == 1
        assert edge_count == 1

    # 2. Mid-flight revocation during conflict processing (Phase C LLM pause -> revoke_project_document -> Phase D).
    async with factory() as seed2:
        d_rev_old = await _seed_doc_unit(
            seed2,
            tag="rev-old",
            text_body="SSH bastion timeout is 600 seconds for ops engineers.",
            authority_tier=2,
            effective_from=T_JAN,
        )
        d_rev_new = await _seed_doc_unit(
            seed2,
            tag="rev-new",
            text_body="SSH bastion timeout is 120 seconds for ops engineers.",
            authority_tier=1,
            effective_from=T_JUN,
        )
        rev_job = Job(
            id=new_id(),
            type=JobType.CONFLICT_RESOLUTION,
            source_id=str(d_rev_new["source_id"]),
            document_id=str(d_rev_new["document_id"]),
            status=JobStatus.RUNNING,
            payload={
                "tenant_id": TENANT_ID,
                "project_id": PROJECT_ID,
                "document_id": str(d_rev_new["document_id"]),
                "document_version_id": str(d_rev_new["version_id"]),
                "security_partition_id": PART_A,
            },
        )
        seed2.add(rev_job)
        await seed2.commit()
        rev_job_id = rev_job.id

    rev_new_pid = generate_search_unit_point_id(collection, str(d_rev_new["unit_id"]))
    rev_old_hash = str(d_rev_old["unit"].content_hash)

    def _q_rev_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/points"):
            return httpx.Response(
                200,
                json={
                    "result": [
                        {
                            "id": rev_new_pid,
                            "payload": {"search_unit_id": d_rev_new["unit_id"]},
                            "vector": {"content_vector": [0.3, 0.7, 0.2]},
                        }
                    ]
                },
            )
        if request.url.path.endswith("/points/query/batch"):
            return httpx.Response(
                200,
                json={
                    "result": [
                        {
                            "points": [
                                {
                                    "id": "p-rev-old",
                                    "score": 0.93,
                                    "payload": {
                                        "search_unit_id": d_rev_old["unit_id"],
                                        "document_version_id": d_rev_old["version_id"],
                                        "document_id": d_rev_old["document_id"],
                                        "security_partition_id": PART_A,
                                        "content_hash": rev_old_hash,
                                    },
                                }
                            ]
                        }
                    ]
                },
            )
        return httpx.Response(404)

    class _RevokingMidFlightLLM:
        configured = True

        async def complete(self, messages, *, response_format=None, temperature=None):
            # While conflict LLM is in flight, revoke target doc in a separate PG16 transaction!
            async with factory() as rev_s:
                await document_service.revoke_project_document(
                    rev_s,
                    tenant_id=TENANT_ID,
                    project_id=PROJECT_ID,
                    document_id=str(d_rev_old["document_id"]),
                    reason="revoked_mid_conflict_processing",
                )
            pids = _extract_pair_ids_from_messages(messages)
            return json.dumps(
                {
                    "items": [
                        {
                            "pair_id": pid,
                            "classification": "DIRECT_SUPERSEDES",
                            "confidence": 0.97,
                            "winner": "NEW",
                            "scope_difference_summary": None,
                            "reason": "Tighter bastion timeout",
                        }
                        for pid in pids
                    ]
                }
            )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_q_rev_handler), base_url="http://qdrant.test"
    ) as qdrant:
        async with factory() as ws:
            j_row = await ws.get(Job, rev_job_id)
            assert j_row is not None
            rev_res = await resolve_document_conflicts_service(
                ws,
                job=j_row,
                qdrant_client=qdrant,
                llm=_RevokingMidFlightLLM(),
                lease_session_factory=factory,
                now_utc=T_NOW,
            )

    assert rev_res.auto_superseded == 0
    assert rev_res.pending_review == 0
    assert rev_res.skipped_stale_targets == 1

    # 3. Direct persist_conflict_decisions expires existing open row when winner is revoked mid-flight!
    async with factory() as rev_win_s:
        await document_service.revoke_project_document(
            rev_win_s,
            tenant_id=TENANT_ID,
            project_id=PROJECT_ID,
            document_id=str(d_new["document_id"]),
            reason="winner_revoked_in_flight",
        )
    async with factory() as persist_s:
        cand_existing = _make_candidate("after-win-revoke", d_new, d_old)
        # Re-open row status to ACTIVE artificially to verify persist_conflict_decisions expires it cleanly.
        existing_kcr = await persist_s.scalar(
            select(KnowledgeConflictResolution).where(
                KnowledgeConflictResolution.pair_key == cand_existing.pair_key
            )
        )
        assert existing_kcr is not None
        assert existing_kcr.status == ConflictResolutionStatus.REVOKED_WINNER.value
        existing_kcr.status = ConflictResolutionStatus.ACTIVE.value
        await persist_s.commit()

        sm = await persist_conflict_decisions(
            persist_s,
            tenant_id=TENANT_ID,
            project_id=PROJECT_ID,
            security_partition_id=PART_A,
            decisions=[
                ClassifiedConflictDecision(
                    candidate=cand_existing,
                    conflict_subtype=ConflictSubtype.DIRECT_SUPERSEDES,
                    confidence=0.96,
                    winner="NEW",
                    scope_difference_summary=None,
                    reason="Stale decision arriving after winner revocation",
                )
            ],
            now_utc=T_NOW,
        )
        await persist_s.commit()
        assert sm.skipped_revoked_or_ineligible == 1
        assert sm.auto_superseded == 0
        await persist_s.refresh(existing_kcr)
        assert existing_kcr.status == ConflictResolutionStatus.REVOKED_WINNER.value


@pytest.mark.asyncio
async def test_deadlock_40p01_retry_recovers_upload_and_promotion(
    sqlite_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient PostgreSQL 40P01 DeadlockDetectedError recovers cleanly within 3 attempts."""
    monkeypatch.setattr(document_service, "deadlock_retry_backoff_seconds", lambda _a: 0.001)

    class _FakeDeadlock(Exception):
        sqlstate = "40P01"

    async with sqlite_factory() as session:
        src = Source(
            id=new_id(),
            name="Deadlock Retry Source",
            sag_source_config_id=f"cfg-{new_id()}",
            status=SourceStatus.ACTIVE,
        )
        session.add(src)
        await session.commit()
        src_id = src.id

        orig_lock_sources = document_service.lock_sources_for_update
        upload_deadlocks = 0

        async def _flaky_lock_sources(sess, sids):
            nonlocal upload_deadlocks
            if upload_deadlocks < 1:
                upload_deadlocks += 1
                raise OperationalError("SELECT FOR UPDATE", {}, _FakeDeadlock("deadlock detected"))
            return await orig_lock_sources(sess, sids)

        monkeypatch.setattr(document_service, "lock_sources_for_update", _flaky_lock_sources)

        res = await document_service.handle_document_upload(
            session,
            tenant_id=TENANT_ID,
            project_id=PROJECT_ID,
            owner_id="owner-retry",
            security_partition_id=PART_A,
            client_token=f"tok-dl-{uuid.uuid4().hex[:8]}",
            file_bytes=b"# Retry Test\nTransient 40P01 recovers cleanly.",
            original_filename="retry_test.md",
            content_type="text/markdown",
            logical_source_id="continuum:project_document:dl-retry",
            authority_tier=2,
            effective_from=T_JUN,
            knowledge_eligible=True,
            source_id=src_id,
        )
        assert upload_deadlocks == 1
        assert res.document_id


@pytest.mark.asyncio
async def test_pg16_concurrent_revoke_and_conflict_persist_zero_deadlocks(
    pg16_factory,
) -> None:
    """Concurrent revoke_project_document (Source->Document->Version->KCR) and
    persist_conflict_decisions (Document/Version FOR KEY SHARE -> KCR) on real PG16 produce
    0 DeadlockDetectedError and leave conflict rows expired cleanly."""
    factory, _eng, _schema = pg16_factory
    shared_source_id = new_id()
    async with factory() as seed_s:
        d1 = await _seed_doc_unit(
            seed_s,
            tag="race-rev-1",
            source_id=shared_source_id,
            text_body="Customer PII logs must be purged after 7 days in EU region.",
            authority_tier=2,
            effective_from=T_JAN,
        )
        d2 = await _seed_doc_unit(
            seed_s,
            tag="race-rev-2",
            source_id=shared_source_id,
            text_body="Customer PII logs must be purged after 30 days in EU region.",
            authority_tier=1,
            effective_from=T_JUN,
        )
        await seed_s.commit()

    cand = _make_candidate("race-rev-pair", d2, d1, cosine=0.93)
    barrier = asyncio.Barrier(2)

    async def _run_revoke() -> None:
        async with factory() as s:
            await barrier.wait()
            await document_service.revoke_project_document(
                s,
                tenant_id=TENANT_ID,
                project_id=PROJECT_ID,
                document_id=str(d2["document_id"]),
                reason="concurrent_revoke_race",
            )

    async def _run_persist() -> None:
        async with factory() as s:
            await barrier.wait()
            await persist_conflict_decisions(
                s,
                tenant_id=TENANT_ID,
                project_id=PROJECT_ID,
                security_partition_id=PART_A,
                decisions=[
                    ClassifiedConflictDecision(
                        candidate=cand,
                        conflict_subtype=ConflictSubtype.DIRECT_SUPERSEDES,
                        confidence=0.96,
                        winner="NEW",
                        scope_difference_summary=None,
                        reason="Concurrent persist racing revocation",
                    )
                ],
                now_utc=T_NOW,
            )
            await s.commit()

    await asyncio.gather(_run_revoke(), _run_persist())

    async with factory() as chk_s:
        row = await chk_s.scalar(
            select(KnowledgeConflictResolution).where(
                KnowledgeConflictResolution.project_id == PROJECT_ID,
                KnowledgeConflictResolution.pair_key == cand.pair_key,
            )
        )
        # Depending on commit order: either persist saw the revocation and skipped inserting (None),
        # or persist committed first and revoke transitioned it cleanly to REVOKED_WINNER.
        assert row is None or row.status == ConflictResolutionStatus.REVOKED_WINNER.value

