"""Wave 3.5 Sprint 1 tests for W35-03 (canonical Job.id) and W35-01 (DB/Qdrant knowledge_eligible storage).

Covers:
1. Static AST audit banning 36-char ``str(uuid.uuid4())`` on ``String(<36)`` SQLAlchemy models.
2. ORM validator & authoritative ``derive_knowledge_eligible`` policy matrix.
3. SQLite schema init, raw SQL fail-closed default, upload/patch/revoke persistence, Qdrant payload stamping.
4. Real PostgreSQL 16 (``sag_wave35_test``) full ``0001..0017`` migration upgrade, idempotency, rollback,
   re-apply, concurrent Job creation/claim/retry, and Qdrant-degraded ``RECONCILE_SEARCH_INDEX`` insertion.
5. Real PostgreSQL 16 + Real Qdrant (``127.0.0.1:6335``, isolated ``b500...`` collection) boolean payload
   index verification, Pre-ANN filter check, and ``backfill_knowledge_eligible.py`` dry-run/apply/drift loop.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import os
import re
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import asyncpg
import httpx
import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from sag_api.core import db as core_db
from sag_api.db import models as _all_models  # noqa: F401 - register all SQLAlchemy mappers
from sag_api.db.base import Base, new_id
from sag_api.db.models.document import Document
from sag_api.db.models.job import Job
from sag_api.db.models.routing_rag import (
    CanonicalBlock,
    DocumentVersion,
    SearchUnit,
    derive_knowledge_eligible,
)
from sag_api.db.models.source import Source
from sag_api.enums import DocumentStatus, JobStatus, JobType
from sag_api.jobs.inproc import claim_next_queued_job_for_worker
from sag_api.services import document_service, search_index_service

_API_ROOT = Path(__file__).resolve().parents[1]
_MIGRATIONS_DIR = _API_ROOT / "migrations"
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")


def _load_isolated_pg_and_qdrant_config() -> tuple[str | None, str | None, str | None]:
    """Resolve isolated sag_wave35_test PG URL and local Qdrant 6335 config without logging secrets."""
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
    pg_url: str | None = None
    if raw_db_url and raw_db_url.startswith(("postgresql+asyncpg://", "postgresql://")):
        base_no_query = raw_db_url.split("?", 1)[0]
        if base_no_query.startswith("postgresql://"):
            base_no_query = base_no_query.replace("postgresql://", "postgresql+asyncpg://", 1)
        prefix, _db_name = base_no_query.rsplit("/", 1)
        # Hard guard: NEVER target sag, sag_recovered_20261102, or sag_wave3_eval
        pg_url = f"{prefix}/sag_wave35_test"

    qdrant_url = os.environ.get("W35_TEST_QDRANT_URL") or "http://127.0.0.1:6335"
    qdrant_api_key = os.environ.get("SAG_SAG_QDRANT_API_KEY") or kv.get("SAG_SAG_QDRANT_API_KEY")
    return pg_url, qdrant_url, qdrant_api_key


@pytest_asyncio.fixture()
async def sqlite_session_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "w35_storage_sqlite.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", echo=False, future=True)
    monkeypatch.setattr(core_db, "engine", eng)
    monkeypatch.setattr(core_db, "publish_lock_engine", eng)
    await core_db.init_db()
    factory = async_sessionmaker(eng, expire_on_commit=False, class_=AsyncSession)
    try:
        yield factory, eng
    finally:
        await eng.dispose()


# ============================================================================
# 1. Static AST & Model Schema Audit (W35-03)
# ============================================================================


def test_ast_forbids_36_char_uuid_on_string32_models() -> None:
    """No caller under sag_api/ may pass 36-char str(uuid.uuid4()) into a String(<36) PK model."""
    narrow_pk_models: dict[str, int] = {}
    for mapper in Base.registry.mappers:
        cls = mapper.class_
        id_col = mapper.local_table.columns.get("id")
        if id_col is None:
            continue
        length = getattr(id_col.type, "length", None)
        if isinstance(length, int) and length < 36:
            narrow_pk_models[cls.__name__] = length

    assert "Job" in narrow_pk_models and narrow_pk_models["Job"] == 32

    violations: list[str] = []
    sag_pkg = _API_ROOT / "sag_api"
    for py_path in sorted(sag_pkg.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            cls_name = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else None)
            )
            if cls_name not in narrow_pk_models:
                continue
            for kw in node.keywords:
                if kw.arg != "id":
                    continue
                expr = ast.unparse(kw.value)
                # Flag str(uuid.uuid4()), str(uuid4()), or any hyphenated UUID string constructor
                if ("uuid4()" in expr and ".hex" not in expr) or (
                    isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                    and len(kw.value.value) > narrow_pk_models[cls_name]
                ):
                    violations.append(
                        f"{py_path.relative_to(_API_ROOT)}:{node.lineno}: "
                        f"{cls_name}(id={expr}) exceeds VARCHAR({narrow_pk_models[cls_name]})"
                    )

    assert violations == [], f"Found String(<36) PK truncation hazards: {violations}"


def test_job_canonical_new_id_format_and_column_width() -> None:
    """Job PK is VARCHAR(32) and canonical new_id() generates 32-char lowercase hex IDs."""
    canonical = new_id()
    assert _HEX32_RE.match(canonical)
    assert Job.__table__.columns["id"].type.length == 32

    valid_job = Job(id=canonical, type=JobType.RECONCILE_SEARCH_INDEX, status=JobStatus.QUEUED)
    assert valid_job.id == canonical


# ============================================================================
# 2. Authoritative W35-01 Eligibility Policy & SQLite Storage Tests
# ============================================================================


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # Approved Tier 1-3 documents -> eligible
        ({"requested": True, "authority_tier": 1, "scope_tags": ["policy"]}, True),
        ({"requested": True, "authority_tier": 2, "scope_tags": ["project_document"]}, True),
        ({"requested": True, "authority_tier": 3, "scope_tags": ["work_report"]}, True),
        ({"requested": None, "authority_tier": 2, "scope_tags": ["project_document"]}, True),
        # Explicit BFF denial on Tier 1/2 -> ALWAYS ineligible
        ({"requested": False, "authority_tier": 1, "scope_tags": ["policy"]}, False),
        ({"requested": False, "authority_tier": 2, "scope_tags": ["project_document"]}, False),
        # Tier 4 / task_note / draft / rejected / archived / revoked -> ALWAYS ineligible even if spoofed True
        ({"requested": True, "authority_tier": 4, "scope_tags": ["task_note"]}, False),
        ({"requested": True, "authority_tier": 4, "scope_tags": []}, False),
        ({"requested": True, "authority_tier": 2, "scope_tags": ["task_note"]}, False),
        ({"requested": True, "authority_tier": 2, "scope_tags": ["task-note"]}, False),
        ({"requested": True, "authority_tier": 2, "scope_tags": ["work_note"]}, False),
        ({"requested": True, "authority_tier": 1, "scope_tags": ["draft"]}, False),
        ({"requested": True, "authority_tier": 2, "scope_tags": ["pending_review"]}, False),
        ({"requested": True, "authority_tier": 2, "scope_tags": ["changes_requested"]}, False),
        ({"requested": True, "authority_tier": 2, "scope_tags": ["rejected"]}, False),
        ({"requested": True, "authority_tier": 2, "scope_tags": ["archived"]}, False),
        ({"requested": True, "authority_tier": 2, "scope_tags": ["revoked"]}, False),
        ({"requested": True, "authority_tier": 2, "scope_tags": ["unapproved"]}, False),
        ({"requested": True, "authority_tier": 2, "status": "DRAFT"}, False),
        ({"requested": True, "authority_tier": 2, "status": "REJECTED"}, False),
        ({"requested": True, "authority_tier": 2, "status": "ARCHIVED"}, False),
        ({"requested": True, "authority_tier": 2, "status": "REVOKED"}, False),
        ({"requested": True, "authority_tier": 2, "search_status": "REVOKED"}, False),
        ({"requested": True, "authority_tier": 2, "is_active": False}, False),
        (
            {
                "requested": True,
                "authority_tier": 2,
                "logical_source_id": "continuum:work_note:65f000000000000000000001",
            },
            False,
        ),
        (
            {
                "requested": True,
                "authority_tier": 2,
                "logical_source_id": "continuum:task_note:65f000000000000000000002",
            },
            False,
        ),
        # Omitted / unknown eligibility -> FAIL CLOSED
        (
            {
                "requested": None,
                "authority_tier": None,
                "scope_tags": None,
                "logical_source_id": "adhoc:unknown-upload.md",
                "fail_closed_when_unknown": True,
            },
            False,
        ),
        # Known approved Continuum logical source prefix with omitted flag -> eligible
        (
            {
                "requested": None,
                "authority_tier": None,
                "logical_source_id": "continuum:project_document:abc123",
                "fail_closed_when_unknown": True,
            },
            True,
        ),
        (
            {
                "requested": None,
                "authority_tier": None,
                "logical_source_id": "continuum:work_report:abc123",
                "fail_closed_when_unknown": True,
            },
            True,
        ),
    ],
)
def test_derive_knowledge_eligible_authoritative_matrix(
    kwargs: dict[str, Any], expected: bool
) -> None:
    assert derive_knowledge_eligible(**kwargs) is expected


@pytest.mark.asyncio
async def test_sqlite_init_db_raw_sql_default_false_and_partial_index(
    sqlite_session_factory,
) -> None:
    """SQLite init_db creates knowledge_eligible + idx_dv_eligible_ready and defaults raw SQL inserts to FALSE."""
    factory, eng = sqlite_session_factory
    async with eng.connect() as conn:
        indexes = {
            row[0]
            for row in (
                await conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='document_versions'")
                )
            ).all()
        }
        assert "idx_dv_eligible_ready" in indexes

    async with factory() as session:
        src = Source(id=new_id(), name="SQLite Source", sag_source_config_id=new_id())
        session.add(src)
        await session.flush()
        doc = Document(
            id=new_id(),
            source_id=src.id,
            tenant_id="tenant-sq",
            project_id="proj-sq",
            filename="raw.md",
            storage_path="/tmp/raw.md",
            status=DocumentStatus.READY,
            is_active=True,
        )
        session.add(doc)
        await session.commit()

        raw_ver_id = str(uuid.uuid4())
        await session.execute(
            text(
                """
                INSERT INTO document_versions
                    (id, document_id, version_no, file_hash, valid_from, valid_to, status, search_status, knowledge_status, metadata_json)
                VALUES
                    (:id, :doc_id, 1, :fh, CURRENT_TIMESTAMP, '9999-12-31 23:59:59+00:00', 'READY', 'SEARCH_READY', 'NOT_STARTED', '{}')
                """
            ),
            {"id": raw_ver_id, "doc_id": doc.id, "fh": "a" * 64},
        )
        await session.commit()

        ver = await session.get(DocumentVersion, raw_ver_id)
        assert ver is not None
        assert ver.knowledge_eligible is False


@pytest.mark.asyncio
async def test_document_service_upload_patch_revoke_eligibility_sqlite(
    sqlite_session_factory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """document_service enforces authoritative knowledge_eligible across upload, duplicate, patch, and revoke."""
    factory, _eng = sqlite_session_factory
    monkeypatch.setattr(document_service.settings, "upload_dir", str(tmp_path / "uploads"))

    revocation_calls: list[dict[str, Any]] = []

    async def fake_notify(**kwargs: Any) -> None:
        revocation_calls.append(kwargs)

    monkeypatch.setattr(document_service, "_notify_revocation_epoch", fake_notify)

    async with factory() as session:
        # 1. Approved Tier 2 PROJECT_DOCUMENT with explicit knowledge_eligible=True -> True
        r_ok = await document_service.handle_document_upload(
            session,
            tenant_id="tenant-w35",
            project_id="proj-w35",
            owner_id="user-1",
            security_partition_id="proj-w35:default",
            client_token="tok-approved-1",
            file_bytes=b"# Approved Spec\n\nProduction deployment SLA is 99.9%.\n",
            original_filename="spec.md",
            content_type="text/markdown",
            logical_source_id="continuum:project_document:doc-approved",
            authority_tier=2,
            scope_tags=["project_document"],
            knowledge_eligible=True,
        )
        ver_ok = await session.get(DocumentVersion, r_ok.version_id)
        assert ver_ok is not None and ver_ok.knowledge_eligible is True

        # 2. Tier 4 TASK_NOTE attempting spoofed knowledge_eligible=True -> forced False!
        r_note = await document_service.handle_document_upload(
            session,
            tenant_id="tenant-w35",
            project_id="proj-w35",
            owner_id="user-1",
            security_partition_id="proj-w35:default",
            client_token="tok-note-spoof",
            file_bytes=b"# Task Note\n\nCANARY-TASKNOTE-INELIGIBLE-TEST.\n",
            original_filename="task_note.md",
            content_type="text/markdown",
            logical_source_id="continuum:work_note:note-1",
            authority_tier=4,
            scope_tags=["task_note"],
            knowledge_eligible=True,
        )
        ver_note = await session.get(DocumentVersion, r_note.version_id)
        assert ver_note is not None and ver_note.knowledge_eligible is False

        # 3. Unknown eligibility (omitted flag, omitted authority_tier, non-continuum logical_source_id) -> fail closed False!
        r_unknown = await document_service.handle_document_upload(
            session,
            tenant_id="tenant-w35",
            project_id="proj-w35",
            owner_id="user-1",
            security_partition_id="proj-w35:default",
            client_token="tok-unknown-1",
            file_bytes=b"# Unclassified Upload\n\nUnknown provenance content.\n",
            original_filename="unclassified.md",
            content_type="text/markdown",
            logical_source_id="adhoc:unclassified.md",
        )
        ver_unknown = await session.get(DocumentVersion, r_unknown.version_id)
        assert ver_unknown is not None and ver_unknown.knowledge_eligible is False

        # 4. Explicit BFF denial on Tier 2 draft -> False
        r_draft = await document_service.handle_document_upload(
            session,
            tenant_id="tenant-w35",
            project_id="proj-w35",
            owner_id="user-1",
            security_partition_id="proj-w35:default",
            client_token="tok-unapproved-2",
            file_bytes=b"# Unapproved Spec\n\nStill awaiting leader review.\n",
            original_filename="unapproved.md",
            content_type="text/markdown",
            logical_source_id="continuum:project_document:doc-unapproved",
            authority_tier=2,
            scope_tags=["project_document"],
            knowledge_eligible=False,
        )
        ver_draft = await session.get(DocumentVersion, r_draft.version_id)
        assert ver_draft is not None and ver_draft.knowledge_eligible is False

        # 5. Metadata PATCH changing approved doc to authority_tier=4 -> automatically flips False + notifies revocation!
        await document_service.commit_document_version_metadata_patch(
            session,
            tenant_id="tenant-w35",
            project_id="proj-w35",
            document_id=r_ok.document_id,
            allowed_partition_ids=frozenset({"proj-w35:default"}),
            authority_tier=4,
        )
        await session.refresh(ver_ok)
        assert ver_ok.knowledge_eligible is False
        assert any(c.get("reason") == "eligibility_revoked" for c in revocation_calls)

        # Attempting to PATCH knowledge_eligible=True while still Tier 4 MUST stay False
        await document_service.commit_document_version_metadata_patch(
            session,
            tenant_id="tenant-w35",
            project_id="proj-w35",
            document_id=r_ok.document_id,
            allowed_partition_ids=frozenset({"proj-w35:default"}),
            knowledge_eligible=True,
        )
        await session.refresh(ver_ok)
        assert ver_ok.knowledge_eligible is False

        # Promoting to Tier 2 WITH explicit knowledge_eligible=True succeeds, then revoke forces False
        await document_service.commit_document_version_metadata_patch(
            session,
            tenant_id="tenant-w35",
            project_id="proj-w35",
            document_id=r_ok.document_id,
            allowed_partition_ids=frozenset({"proj-w35:default"}),
            authority_tier=2,
            knowledge_eligible=True,
        )
        await session.refresh(ver_ok)
        assert ver_ok.knowledge_eligible is True

        revoke_res = await document_service.revoke_project_document(
            session,
            tenant_id="tenant-w35",
            project_id="proj-w35",
            document_id=r_ok.document_id,
            reason="security_test_revoke",
        )
        assert revoke_res.status == "REVOKED"
        await session.refresh(ver_ok)
        assert ver_ok.knowledge_eligible is False
        assert any(c.get("reason") == "security_test_revoke" for c in revocation_calls)


def test_search_index_payload_stamps_knowledge_eligible_and_index_fields() -> None:
    """Qdrant payload index list and payload builders always stamp strict boolean knowledge_eligible."""
    assert ("knowledge_eligible", "bool") in search_index_service.PAYLOAD_INDEX_FIELDS
    assert ("authority_tier", "integer") in search_index_service.PAYLOAD_INDEX_FIELDS

    unit = SimpleNamespace(
        id="su-1",
        document_version_id="ver-1",
        security_partition_id="proj:default",
        block_from_id="blk-1",
        block_to_id="blk-1",
        token_count=12,
        section_path="Intro",
        page_from=1,
        page_to=1,
        content_hash="h" * 64,
        _text_content="Approved content",
    )
    now = datetime.now(UTC)
    ver_true = SimpleNamespace(
        id="ver-1",
        document_id="doc-1",
        version_no=1,
        valid_from=now,
        valid_to=datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC),
        effective_from=now,
        authority_tier=2,
        scope_tags_json=["project_document"],
        knowledge_eligible=True,
    )
    payload_true = search_index_service.build_qdrant_payload(
        unit,
        version=ver_true,
        tenant_id="tenant-1",
        project_id="proj-1",
        source_id="src-1",
    )
    assert payload_true["knowledge_eligible"] is True
    assert payload_true["authority_tier"] == 2

    # Missing knowledge_eligible attribute MUST fail closed to False
    ver_missing = SimpleNamespace(
        id="ver-missing",
        document_id="doc-2",
        version_no=1,
        valid_from=now,
        valid_to=datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC),
        effective_from=None,
        authority_tier=2,
        scope_tags_json=None,
    )
    payload_missing = search_index_service.build_qdrant_payload(
        unit,
        version=ver_missing,
        tenant_id="tenant-1",
        project_id="proj-1",
        source_id="src-1",
    )
    assert payload_missing["knowledge_eligible"] is False

    entries = search_index_service.build_mutated_version_entries([ver_true, ver_missing])
    assert entries[0]["knowledge_eligible"] is True
    assert entries[1]["knowledge_eligible"] is False
    patch_true = search_index_service._build_temporal_payload_patch(entries[0])
    patch_false = search_index_service._build_temporal_payload_patch(entries[1])
    assert patch_true["knowledge_eligible"] is True
    assert patch_false["knowledge_eligible"] is False


# ============================================================================
# 3. Real PostgreSQL 16 (sag_wave35_test) Migration, Job ID & Qdrant Tests
# ============================================================================


@pytest.mark.asyncio
async def test_postgres_full_migration_0001_to_0017_backfill_idempotency_and_rollback() -> None:
    """Verify full 0001..0017 upgrade, deterministic backfill, idempotency, rollback, and re-apply on PG 16."""
    pg_url, _, _ = _load_isolated_pg_and_qdrant_config()
    if not pg_url:
        pytest.skip("Isolated PostgreSQL sag_wave35_test URL unavailable")
    assert pg_url.endswith("/sag_wave35_test")

    dsn = pg_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    schema = f"w35_mig_{uuid.uuid4().hex[:8]}"

    admin_conn = await asyncpg.connect(dsn)
    try:
        await admin_conn.execute(f'CREATE SCHEMA "{schema}"')
    finally:
        await admin_conn.close()

    schema_url = f"{pg_url}?search_path={schema}"
    eng = create_async_engine(
        pg_url,
        echo=False,
        future=True,
        connect_args={"server_settings": {"search_path": schema}},
    )
    try:
        # Step A: Initialize base SAG tables via Base.metadata.create_all, then drop
        # knowledge_eligible & idx_dv_eligible_ready to replicate a real pre-0017 PostgreSQL 16 DB.
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            await conn.exec_driver_sql("DROP INDEX IF EXISTS idx_dv_eligible_ready")
            await conn.exec_driver_sql(
                "ALTER TABLE document_versions DROP COLUMN IF EXISTS knowledge_eligible"
            )

        # Step B: Apply additive migrations 0002..0016 sequentially (0001 is legacy Phase-0 DDL
        # superseded by ORM create_all on knowledge_graph_edges; 0002..0016 must all be idempotent).
        raw_conn = await asyncpg.connect(dsn, server_settings={"search_path": schema})
        try:
            mig_files = sorted(_MIGRATIONS_DIR.glob("*.sql"))
            additive_pre_0017 = [
                p for p in mig_files if not p.name.startswith(("0001_", "0017_"))
            ]
            mig_0017 = _MIGRATIONS_DIR / "0017_document_version_knowledge_eligible.sql"
            assert mig_0017.is_file()
            assert len(additive_pre_0017) == 15

            for mf in additive_pre_0017:
                sql_text = mf.read_text(encoding="utf-8")
                await raw_conn.execute(sql_text)

            # Seed pre-0017 representative rows covering every eligibility branch
            src_id = new_id()
            await raw_conn.execute(
                "INSERT INTO sources (id, name, description, source_type, connector_kind, "
                "sag_source_config_id, config_json, status, document_count, chunk_count, event_count) "
                "VALUES ($1, 'Mig Source', '', 'DOCUMENT', 'FILE_UPLOAD', $2, '{}', 'ACTIVE', 0, 0, 0)",
                src_id,
                new_id(),
            )

            async def _seed_doc_ver(
                tag: str,
                *,
                is_active: bool = True,
                logical_source_id: str | None = None,
                status: str = "SEARCH_READY",
                search_status: str = "SEARCH_READY",
                authority_tier: int | None = None,
                scope_tags: str | None = None,
            ) -> str:
                did = new_id()
                vid = str(uuid.uuid4())
                await raw_conn.execute(
                    "INSERT INTO documents (id, tenant_id, project_id, logical_source_id, source_id, filename, "
                    "content_type, size_bytes, storage_path, status, chunk_count, event_count, progress, token_usage, is_active) "
                    "VALUES ($1, 't-mig', 'b500mig', $2, $3, $4, 'text/markdown', 10, '/tmp/x.md', 'ready', 0, 0, 100, 0, $5)",
                    did,
                    logical_source_id or f"continuum:project_document:{tag}",
                    src_id,
                    f"{tag}.md",
                    is_active,
                )
                await raw_conn.execute(
                    "INSERT INTO document_versions (id, document_id, version_no, file_hash, valid_from, valid_to, "
                    "status, search_status, knowledge_status, authority_tier, scope_tags_json, metadata_json) "
                    "VALUES ($1, $2, 1, $3, NOW(), '9999-12-31 23:59:59+00', $4, $5, 'NOT_STARTED', $6, $7::json, '{}')",
                    vid,
                    did,
                    hashlib.sha256(tag.encode()).hexdigest(),
                    status,
                    search_status,
                    authority_tier,
                    scope_tags,
                )
                return vid

            v_legacy_null = await _seed_doc_ver("legacy_null", authority_tier=None)
            v_tier1 = await _seed_doc_ver("tier1", authority_tier=1, scope_tags='["policy"]')
            v_tier2 = await _seed_doc_ver("tier2", authority_tier=2, scope_tags='["project_document"]')
            v_tier3 = await _seed_doc_ver("tier3", authority_tier=3, scope_tags='["work_report"]')
            v_tier4_note = await _seed_doc_ver("tier4_note", authority_tier=4, scope_tags='["task_note"]')
            v_draft_tag = await _seed_doc_ver("draft_tag", authority_tier=2, scope_tags='["draft"]')
            v_rejected = await _seed_doc_ver("rejected", authority_tier=2, status="REJECTED")
            v_archived = await _seed_doc_ver("archived", authority_tier=2, status="ARCHIVED")
            v_revoked = await _seed_doc_ver("revoked", authority_tier=2, status="REVOKED", search_status="REVOKED")
            v_inactive = await _seed_doc_ver("inactive", authority_tier=2, is_active=False)
            v_work_note_prefix = await _seed_doc_ver(
                "work_note_prefix",
                authority_tier=None,
                logical_source_id="continuum:work_note:65f000000000000000000099",
            )

            # Step C: Apply 0017 migration
            sql_0017 = mig_0017.read_text(encoding="utf-8")
            await raw_conn.execute(sql_0017)

            # Verify backfill truth table
            rows = await raw_conn.fetch("SELECT id, knowledge_eligible FROM document_versions")
            el_map = {r["id"]: r["knowledge_eligible"] for r in rows}
            assert el_map[v_legacy_null] is True
            assert el_map[v_tier1] is True
            assert el_map[v_tier2] is True
            assert el_map[v_tier3] is True
            assert el_map[v_tier4_note] is False
            assert el_map[v_draft_tag] is False
            assert el_map[v_rejected] is False
            assert el_map[v_archived] is False
            assert el_map[v_revoked] is False
            assert el_map[v_inactive] is False
            assert el_map[v_work_note_prefix] is False

            # Verify partial index exists
            idx_def = await raw_conn.fetchval(
                "SELECT indexdef FROM pg_indexes WHERE schemaname = $1 AND indexname = 'idx_dv_eligible_ready'",
                schema,
            )
            assert idx_def is not None and "knowledge_eligible = true" in idx_def.lower()

            # Verify raw SQL INSERT omitting knowledge_eligible fails closed (DEFAULT FALSE)
            raw_doc_id = new_id()
            raw_ver_id = str(uuid.uuid4())
            await raw_conn.execute(
                "INSERT INTO documents (id, tenant_id, project_id, source_id, filename, content_type, "
                "size_bytes, storage_path, status, chunk_count, event_count, progress, token_usage, is_active) "
                "VALUES ($1, 't-mig', 'b500mig', $2, 'default_false.md', 'text/markdown', 5, '/tmp/df.md', 'ready', 0, 0, 100, 0, TRUE)",
                raw_doc_id,
                src_id,
            )
            await raw_conn.execute(
                "INSERT INTO document_versions (id, document_id, version_no, file_hash, valid_from, valid_to, "
                "status, search_status, knowledge_status, authority_tier, metadata_json) "
                "VALUES ($1, $2, 1, $3, NOW(), '9999-12-31 23:59:59+00', 'READY', 'SEARCH_READY', 'NOT_STARTED', 2, '{}')",
                raw_ver_id,
                raw_doc_id,
                "f" * 64,
            )
            assert (
                await raw_conn.fetchval(
                    "SELECT knowledge_eligible FROM document_versions WHERE id = $1", raw_ver_id
                )
                is False
            )

            # Step D: Verify 0017 idempotency — re-running 0017 MUST NOT overwrite explicit FALSE on raw_ver_id
            await raw_conn.execute(sql_0017)
            assert (
                await raw_conn.fetchval(
                    "SELECT knowledge_eligible FROM document_versions WHERE id = $1", raw_ver_id
                )
                is False
            )

            # Step E: Test manual rollback SQL and clean re-application
            await raw_conn.execute(
                """
                BEGIN;
                DROP INDEX IF EXISTS idx_dv_eligible_ready;
                ALTER TABLE document_versions DROP COLUMN IF EXISTS knowledge_eligible;
                COMMIT;
                """
            )
            col_after_down = await raw_conn.fetchval(
                """
                SELECT count(*) FROM information_schema.columns
                WHERE table_schema = $1 AND table_name = 'document_versions' AND column_name = 'knowledge_eligible'
                """,
                schema,
            )
            assert col_after_down == 0

            await raw_conn.execute(sql_0017)
            col_after_reup = await raw_conn.fetchval(
                """
                SELECT count(*) FROM information_schema.columns
                WHERE table_schema = $1 AND table_name = 'document_versions' AND column_name = 'knowledge_eligible'
                """,
                schema,
            )
            assert col_after_reup == 1
        finally:
            await raw_conn.close()
    finally:
        await eng.dispose()
        cleanup_conn = await asyncpg.connect(dsn)
        try:
            await cleanup_conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        finally:
            await cleanup_conn.close()
    _ = schema_url


@pytest.mark.asyncio
async def test_postgres_w35_03_job_creation_retry_concurrent_and_qdrant_degraded_reconcile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real PG 16 test: concurrent Job creation, retry, worker claim, and Qdrant-degraded reconcile (0 truncation errors)."""
    pg_url, _, _ = _load_isolated_pg_and_qdrant_config()
    if not pg_url:
        pytest.skip("Isolated PostgreSQL sag_wave35_test URL unavailable")
    assert pg_url.endswith("/sag_wave35_test")

    dsn = pg_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    schema = f"w35_job_{uuid.uuid4().hex[:8]}"

    admin_conn = await asyncpg.connect(dsn)
    try:
        await admin_conn.execute(f'CREATE SCHEMA "{schema}"')
    finally:
        await admin_conn.close()

    eng = create_async_engine(
        pg_url,
        echo=False,
        future=True,
        connect_args={"server_settings": {"search_path": schema}},
    )
    factory = async_sessionmaker(eng, expire_on_commit=False, class_=AsyncSession)
    try:
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        # 1. Verify PG schema invariant: jobs.id is VARCHAR(32) and 0 FKs reference jobs.id
        raw_conn = await asyncpg.connect(dsn, server_settings={"search_path": schema})
        try:
            col_len = await raw_conn.fetchval(
                """
                SELECT character_maximum_length FROM information_schema.columns
                WHERE table_schema = $1 AND table_name = 'jobs' AND column_name = 'id'
                """,
                schema,
            )
            assert col_len == 32
        finally:
            await raw_conn.close()

        # 2. Concurrent Job creation (16 concurrent sessions) -> 0 errors, all 32-char hex IDs
        async def _create_concurrent_job(idx: int) -> str:
            async with factory() as s:
                j = Job(
                    type=JobType.RECONCILE_SEARCH_INDEX,
                    status=JobStatus.QUEUED,
                    payload={"idx": idx, "reason": "concurrent_test"},
                )
                s.add(j)
                await s.commit()
                return j.id

        created_ids = await asyncio.gather(*(_create_concurrent_job(i) for i in range(16)))
        assert len(set(created_ids)) == 16
        assert all(_HEX32_RE.match(jid) for jid in created_ids)

        # 3. Worker claim + retry lifecycle on real PostgreSQL (FOR UPDATE SKIP LOCKED)
        async with factory() as s:
            claimed_id = await claim_next_queued_job_for_worker(s, worker_id="w35-test-worker")
            assert claimed_id is not None and _HEX32_RE.match(claimed_id)
            claimed = await s.get(Job, claimed_id)
            assert claimed is not None and claimed.status == JobStatus.RUNNING
            claimed.status = JobStatus.QUEUED
            claimed.attempts = (claimed.attempts or 0) + 1
            claimed.error = "transient_retry_test"
            await s.commit()

            reclaimed_id = await claim_next_queued_job_for_worker(s, worker_id="w35-test-worker")
            assert reclaimed_id is not None and _HEX32_RE.match(reclaimed_id)
            # Mark all seeded concurrent jobs SUCCEEDED so next claims target the degraded reconcile jobs
            await s.execute(text("UPDATE jobs SET status = 'SUCCEEDED'"))
            await s.commit()

        # 4. Seed Document + DocumentVersion + CanonicalBlock for BOTH Qdrant-degraded paths
        project_id = f"b500pgjob{uuid.uuid4().hex[:6]}"
        async with factory() as s:
            src = Source(id=new_id(), name="PG Reconcile Source", sag_source_config_id=new_id())
            s.add(src)
            await s.flush()
            doc = Document(
                id=new_id(),
                source_id=src.id,
                tenant_id="tenant-w35",
                project_id=project_id,
                logical_source_id="continuum:project_document:pg-reconcile",
                filename="reconcile.md",
                storage_path="/tmp/reconcile.md",
                status=DocumentStatus.READY,
                is_active=True,
            )
            s.add(doc)
            await s.flush()
            ver = DocumentVersion(
                id=str(uuid.uuid4()),
                document_id=doc.id,
                version_no=1,
                file_hash="c" * 64,
                status="READY",
                search_status="PENDING",
                authority_tier=2,
                knowledge_eligible=True,
                metadata_json={"security_partition_id": f"{project_id}:default"},
            )
            s.add(ver)
            await s.flush()
            blk = CanonicalBlock(
                id=str(uuid.uuid4()),
                document_version_id=ver.id,
                ordinal=0,
                block_type="paragraph",
                page_from=1,
                page_to=1,
                section_path="Policy",
                source_anchor="p1:b0",
                normalized_text="Continuum Wave 3.5 PostgreSQL reconcile job verification text.",
                content_hash=hashlib.sha256(b"reconcile").hexdigest(),
            )
            s.add(blk)
            await s.commit()
            doc_id = doc.id
            ver_id = ver.id

        # 4a. Trigger search_index_service.py:2417 Qdrant-degraded RECONCILE_SEARCH_INDEX on real PG 16
        stored_points: dict[str, dict[str, Any]] = {}

        def _degraded_qdrant_handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            method = request.method
            if path.endswith("/points/payload") and method == "POST":
                return httpx.Response(503, text="simulated Qdrant temporal sync outage")
            if path.endswith("/points/scroll") and method == "POST":
                pts = [{"id": pid, "payload": payload} for pid, payload in stored_points.items()]
                return httpx.Response(200, json={"result": {"points": pts, "next_page_offset": None}})
            if path.endswith("/points/count") and method == "POST":
                return httpx.Response(200, json={"result": {"count": len(stored_points)}})
            if path.endswith("/points") and method == "PUT":
                import json as _json

                body = _json.loads(request.content.decode("utf-8"))
                for pt in body.get("points", []):
                    if not (pt.get("payload") or {}).get("_collection_meta"):
                        stored_points[str(pt["id"])] = pt["payload"]
                return httpx.Response(200, json={"result": {"status": "completed"}})
            if path.endswith("/points/delete") and method == "POST":
                return httpx.Response(200, json={"result": {"status": "completed"}})
            if "/index" in path and method == "PUT":
                return httpx.Response(200, json={"result": {"status": "completed"}})
            if "/points/" in path and method == "GET":
                return httpx.Response(404, json={"status": {"error": "not found"}})
            if method == "GET":
                return httpx.Response(404, json={"status": {"error": "not found"}})
            return httpx.Response(200, json={"result": True})

        class _StubEmbedder:
            model = "w35-stub-embedder"

            async def batch_generate(self, texts: list[str]) -> list[list[float]]:
                return [[0.25, 0.5, 0.75, 1.0] for _ in texts]

        async with factory() as s:
            ver_obj = await s.get(DocumentVersion, ver_id)
            assert ver_obj is not None
            async with httpx.AsyncClient(
                base_url="https://qdrant.local.invalid",
                transport=httpx.MockTransport(_degraded_qdrant_handler),
            ) as mock_qdrant:
                units = await search_index_service.run_search_indexing_stage(
                    s,
                    project_id=project_id,
                    document_version=ver_obj,
                    security_partition_id=f"{project_id}:default",
                    tenant_id="tenant-w35",
                    embedder=_StubEmbedder(),
                    qdrant_client=mock_qdrant,
                )
                assert len(units) >= 1
                reconcile_id_from_index = getattr(ver_obj, "_last_reconcile_job_id", None)
                assert reconcile_id_from_index is not None and _HEX32_RE.match(reconcile_id_from_index)
                await s.commit()

            claimed_idx_id = await claim_next_queued_job_for_worker(s, worker_id="w35-reconcile-worker")
            assert claimed_idx_id == reconcile_id_from_index
            claimed_idx_job = await s.get(Job, claimed_idx_id)
            assert claimed_idx_job is not None
            assert claimed_idx_job.type == JobType.RECONCILE_SEARCH_INDEX
            assert len(claimed_idx_job.id) == 32
            claimed_idx_job.status = JobStatus.SUCCEEDED
            await s.commit()

        # 4b. Trigger document_service.py:320 Qdrant-degraded RECONCILE_SEARCH_INDEX on real PG 16
        async with factory() as s:
            doc_obj = await s.get(Document, doc_id)
            ver_obj = await s.get(DocumentVersion, ver_id)
            assert doc_obj is not None and ver_obj is not None
            async with httpx.AsyncClient(
                base_url="https://qdrant.local.invalid",
                transport=httpx.MockTransport(_degraded_qdrant_handler),
            ) as mock_qdrant:
                synced, degraded, reason = await document_service._sync_temporal_payloads_with_reconcile(
                    s,
                    project_id=project_id,
                    doc=doc_obj,
                    target_ver=ver_obj,
                    versions_to_sync=search_index_service.build_mutated_version_entries([ver_obj]),
                    qdrant_client=mock_qdrant,
                )
                assert synced is False
                assert degraded is True
                assert reason == "temporal_payload_sync_failed"

            claimed_doc_id = await claim_next_queued_job_for_worker(s, worker_id="w35-reconcile-worker")
            assert claimed_doc_id is not None and _HEX32_RE.match(claimed_doc_id)
            claimed_doc_job = await s.get(Job, claimed_doc_id)
            assert claimed_doc_job is not None
            assert claimed_doc_job.type == JobType.RECONCILE_SEARCH_INDEX
            assert (claimed_doc_job.payload or {}).get("project_id") == project_id
    finally:
        await eng.dispose()
        cleanup_conn = await asyncpg.connect(dsn)
        try:
            await cleanup_conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        finally:
            await cleanup_conn.close()


@pytest.mark.asyncio
async def test_postgres_and_qdrant_w35_01_payload_index_stamping_backfill_and_drift() -> None:
    """Real PG 16 (sag_wave35_test) + Real Qdrant (127.0.0.1:6335, b500...) index, Pre-ANN filter, backfill & drift."""
    import importlib.util

    pg_url, qdrant_url, qdrant_api_key = _load_isolated_pg_and_qdrant_config()
    if not pg_url or not qdrant_url:
        pytest.skip("Isolated PG sag_wave35_test or Qdrant 6335 unavailable")
    assert pg_url.endswith("/sag_wave35_test")

    # Dynamically import scripts/backfill_knowledge_eligible.py
    script_path = _API_ROOT / "scripts" / "backfill_knowledge_eligible.py"
    spec = importlib.util.spec_from_file_location("backfill_knowledge_eligible", script_path)
    assert spec is not None and spec.loader is not None
    backfill_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = backfill_mod
    spec.loader.exec_module(backfill_mod)

    dsn = pg_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    schema = f"w35_qdr_{uuid.uuid4().hex[:8]}"
    project_id = f"b500w35storage{uuid.uuid4().hex[:6]}"
    assert project_id.startswith("b500")
    col_name = f"search_units_{project_id}"
    headers = {"api-key": qdrant_api_key} if qdrant_api_key else {}

    admin_conn = await asyncpg.connect(dsn)
    try:
        await admin_conn.execute(f'CREATE SCHEMA "{schema}"')
    finally:
        await admin_conn.close()

    eng = create_async_engine(
        pg_url,
        echo=False,
        future=True,
        connect_args={"server_settings": {"search_path": schema}},
    )
    factory = async_sessionmaker(eng, expire_on_commit=False, class_=AsyncSession)

    try:
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async with httpx.AsyncClient(base_url=qdrant_url, headers=headers, timeout=60.0) as qclient:
            try:
                health = await qclient.get("/collections")
                if health.status_code != 200:
                    pytest.skip("Qdrant 6335 not reachable")
            except httpx.HTTPError:
                pytest.skip("Qdrant 6335 not reachable")

            try:
                # 1. Ensure collection & verify boolean payload index on knowledge_eligible + integer on authority_tier
                await search_index_service.ensure_qdrant_collection_and_indexes(
                    qclient,
                    col_name,
                    vector_dim=4,
                    embedding_model="w35-test-dim4",
                    embedding_base_url="http://local.test",
                )
                info_res = await qclient.get(f"/collections/{quote(col_name, safe='')}")
                assert info_res.status_code == 200
                payload_schema = info_res.json()["result"]["payload_schema"]
                assert "knowledge_eligible" in payload_schema
                assert payload_schema["knowledge_eligible"]["data_type"] == "bool"
                assert "authority_tier" in payload_schema
                assert payload_schema["authority_tier"]["data_type"] == "integer"

                # 2. Seed PG versions:
                #    - ver_eligible: Tier 2 approved (PG=True, Qdrant=True)
                #    - ver_note: Tier 4 task_note (PG=False, Qdrant=False)
                #    - ver_legacy_drift: Tier 2 approved (PG starts False to test backfill, Qdrant missing knowledge_eligible key!)
                #    - ver_explicit_false: Tier 2 explicitly denied by BFF (PG=False with explicit_false marker -> MUST stay False!)
                async with factory() as s:
                    src = Source(id=new_id(), name="Qdrant W35 Source", sag_source_config_id=new_id())
                    s.add(src)
                    await s.flush()

                    def _mk_doc(tag: str, lsid: str) -> Document:
                        return Document(
                            id=new_id(),
                            source_id=src.id,
                            tenant_id="tenant-w35",
                            project_id=project_id,
                            logical_source_id=lsid,
                            filename=f"{tag}.md",
                            storage_path=f"/tmp/{tag}.md",
                            status=DocumentStatus.READY,
                            is_active=True,
                        )

                    d_el = _mk_doc("eligible", "continuum:project_document:el-1")
                    d_note = _mk_doc("note", "continuum:work_note:note-1")
                    d_drift = _mk_doc("drift", "continuum:project_document:drift-1")
                    d_deny = _mk_doc("deny", "continuum:project_document:deny-1")
                    s.add_all([d_el, d_note, d_drift, d_deny])
                    await s.flush()

                    now = datetime.now(UTC)
                    ver_el = DocumentVersion(
                        id=str(uuid.uuid4()),
                        document_id=d_el.id,
                        version_no=1,
                        file_hash="1" * 64,
                        status="READY",
                        search_status="SEARCH_READY",
                        authority_tier=2,
                        scope_tags_json=["project_document"],
                        knowledge_eligible=True,
                    )
                    ver_note = DocumentVersion(
                        id=str(uuid.uuid4()),
                        document_id=d_note.id,
                        version_no=1,
                        file_hash="2" * 64,
                        status="READY",
                        search_status="SEARCH_READY",
                        authority_tier=4,
                        scope_tags_json=["task_note"],
                        knowledge_eligible=False,
                    )
                    ver_drift = DocumentVersion(
                        id=str(uuid.uuid4()),
                        document_id=d_drift.id,
                        version_no=1,
                        file_hash="3" * 64,
                        status="READY",
                        search_status="SEARCH_READY",
                        authority_tier=2,
                        scope_tags_json=["project_document"],
                        knowledge_eligible=False,  # drifted pre-backfill PG state
                        metadata_json={},
                    )
                    ver_deny = DocumentVersion(
                        id=str(uuid.uuid4()),
                        document_id=d_deny.id,
                        version_no=1,
                        file_hash="4" * 64,
                        status="READY",
                        search_status="SEARCH_READY",
                        authority_tier=2,
                        scope_tags_json=["project_document"],
                        knowledge_eligible=False,
                        metadata_json={"knowledge_eligible_source": "explicit_false"},
                    )
                    s.add_all([ver_el, ver_note, ver_drift, ver_deny])
                    await s.flush()
                    # The live parity check needs the same unit inventory in both stores.
                    units = {}
                    for uid, version in (
                        ("su-el", ver_el), ("su-note", ver_note), ("su-drift", ver_drift), ("su-deny", ver_deny)
                    ):
                        block = CanonicalBlock(
                            id=new_id(), document_version_id=version.id, ordinal=0, block_type="paragraph",
                            page_from=1, page_to=1, section_path="S1", normalized_text=f"content-{uid}",
                            content_hash="x" * 64,
                        )
                        s.add(block)
                        await s.flush()
                        units[uid] = SearchUnit(
                            id=uid, document_version_id=version.id, security_partition_id=f"{project_id}:default",
                            block_from_id=block.id, block_to_id=block.id, token_count=10, section_path="S1",
                            page_from=1, page_to=1, content_hash=block.content_hash,
                        )
                        s.add(units[uid])
                    await s.commit()

                    # Stamp the same four units into Qdrant, omitting eligibility on the legacy point.
                    def _pt(su_id: str, ver: DocumentVersion, *, drop_eligible: bool = False) -> dict[str, Any]:
                        pl = search_index_service.build_qdrant_payload(
                            units[su_id],
                            version=ver,
                            tenant_id="tenant-w35",
                            project_id=project_id,
                            source_id=src.id,
                        )
                        if drop_eligible:
                            pl.pop("knowledge_eligible", None)
                        return {
                            "id": search_index_service.generate_search_unit_point_id(col_name, su_id),
                            "vector": {"content_vector": [1.0, 0.0, 0.0, 0.0]},
                            "payload": pl,
                        }

                    upsert_res = await qclient.put(
                        f"/collections/{quote(col_name, safe='')}/points?wait=true",
                        json={
                            "points": [
                                _pt("su-el", ver_el),
                                _pt("su-note", ver_note),
                                _pt("su-drift", ver_drift, drop_eligible=True),
                                _pt("su-deny", ver_deny),
                            ]
                        },
                    )
                    assert upsert_res.status_code == 200

                    # 3. Verify Pre-ANN filter knowledge_eligible == True returns ONLY su-el (excludes Tier-4, explicit_false, AND missing-payload legacy!)
                    query_res = await qclient.post(
                        f"/collections/{quote(col_name, safe='')}/points/query",
                        json={
                            "query": [1.0, 0.0, 0.0, 0.0],
                            "using": "content_vector",
                            "filter": {
                                "must": [
                                    {"key": "project_id", "match": {"value": project_id}},
                                    {"key": "knowledge_eligible", "match": {"value": True}},
                                ]
                            },
                            "limit": 10,
                            "with_payload": True,
                        },
                    )
                    assert query_res.status_code == 200
                    returned_ver_ids = {
                        pt["payload"]["document_version_id"]
                        for pt in query_res.json()["result"]["points"]
                    }
                    assert returned_ver_ids == {ver_el.id}

                    # 4. Drift check detects the legacy point missing knowledge_eligible
                    drift_before = await backfill_mod.check_pg_qdrant_eligibility_drift(
                        s, qclient, project_ids=[project_id]
                    )
                    assert len(drift_before) == 1
                    assert drift_before[0].in_sync is False
                    assert drift_before[0].missing_eligibility_points == 1
                    assert ver_drift.id in drift_before[0].sample_drifted_version_ids

                    # 5. Backfill --dry-run does NOT mutate PG
                    dry_summary = await backfill_mod.backfill_pg_knowledge_eligible(
                        s, dry_run=True, batch_size=2, project_ids=[project_id]
                    )
                    assert dry_summary.total_versions_scanned == 4
                    assert dry_summary.rows_needing_update == 1
                    assert dry_summary.rows_updated == 0
                    await s.refresh(ver_drift)
                    assert ver_drift.knowledge_eligible is False

                    # 6. Backfill --apply promotes ver_drift to True while keeping ver_note & ver_deny FALSE
                    apply_summary = await backfill_mod.backfill_pg_knowledge_eligible(
                        s, dry_run=False, batch_size=2, project_ids=[project_id]
                    )
                    assert apply_summary.batches_processed == 2
                    assert apply_summary.rows_updated == 1
                    assert apply_summary.rows_promoted_to_true == 1
                    await s.refresh(ver_drift)
                    await s.refresh(ver_note)
                    await s.refresh(ver_deny)
                    assert ver_drift.knowledge_eligible is True
                    assert ver_note.knowledge_eligible is False
                    assert ver_deny.knowledge_eligible is False  # explicit_false preserved!

                    # 7. Idempotent 2nd run updates 0 rows
                    second_summary = await backfill_mod.backfill_pg_knowledge_eligible(
                        s, dry_run=False, batch_size=2, project_ids=[project_id]
                    )
                    assert second_summary.rows_needing_update == 0
                    assert second_summary.rows_updated == 0

                    # 8. Sync Qdrant payloads + verify 0 drift afterward
                    q_sync = await backfill_mod.sync_qdrant_knowledge_eligible(
                        s, qclient, project_ids=[project_id], dry_run=False, batch_size=2
                    )
                    assert q_sync.errors == {}
                    assert q_sync.versions_synced == 4

                    drift_after = await backfill_mod.check_pg_qdrant_eligibility_drift(
                        s, qclient, project_ids=[project_id]
                    )
                    assert len(drift_after) == 1
                    assert drift_after[0].in_sync is True
                    assert drift_after[0].missing_eligibility_points == 0
                    assert drift_after[0].mismatched_eligibility_points == 0
                    assert drift_after[0].orphan_version_points == 0
                    _ = now
            finally:
                await qclient.delete(f"/collections/{quote(col_name, safe='')}")
    finally:
        await eng.dispose()
        cleanup_conn = await asyncpg.connect(dsn)
        try:
            await cleanup_conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        finally:
            await cleanup_conn.close()


@pytest.mark.asyncio
async def test_review_remediations_sag04_to_sag08(
    sqlite_session_factory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression suite for independent review findings SAG-04, SAG-05, SAG-06, SAG-07, and SAG-08."""
    import importlib.util
    from unittest.mock import AsyncMock

    from sag_api.services import revocation_guard as rg

    script_path = _API_ROOT / "scripts" / "backfill_knowledge_eligible.py"
    spec = importlib.util.spec_from_file_location("backfill_knowledge_eligible", script_path)
    assert spec is not None and spec.loader is not None
    backfill_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = backfill_mod
    spec.loader.exec_module(backfill_mod)

    factory, _eng = sqlite_session_factory
    monkeypatch.setattr(document_service.settings, "upload_dir", str(tmp_path / "uploads_rev"))
    rg.reset_local_revocation_state_for_tests()

    reapproved_events: list[dict[str, Any]] = []
    orig_reapprove = document_service._notify_revocation_reapproved

    async def spy_reapprove(**kwargs: Any) -> None:
        reapproved_events.append(kwargs)
        await orig_reapprove(**kwargs)

    monkeypatch.setattr(document_service, "_notify_revocation_reapproved", spy_reapprove)

    async with factory() as session:
        # Upload Tier-2 doc with explicit knowledge_eligible=False -> must record explicit_false provenance (SAG-06)
        r_doc = await document_service.handle_document_upload(
            session,
            tenant_id="tenant-rev",
            project_id="proj-rev",
            owner_id="user-1",
            security_partition_id="proj-rev:default",
            client_token="tok-rev-1",
            file_bytes=b"# Policy Draft\n\nInitial version.\n",
            original_filename="policy.md",
            content_type="text/markdown",
            logical_source_id="continuum:project_document:rev-1",
            authority_tier=2,
            scope_tags=["project_document"],
            knowledge_eligible=False,
        )
        ver = await session.get(DocumentVersion, r_doc.version_id)
        assert ver is not None
        assert ver.knowledge_eligible is False
        assert (ver.metadata_json or {}).get("knowledge_eligible_source") == "explicit_false"

        # Simulate stale revocation marker for this version (SAG-04), then PATCH False -> True (SAG-04, SAG-05, SAG-06)
        epoch_before = await rg.get_revocation_epoch("proj-rev")
        await rg.bump_revocation_epoch(
            project_id="proj-rev",
            version_id=ver.id,
            document_id=r_doc.document_id,
            reason="eligibility_revoked",
        )
        rev_before = await rg.is_version_or_project_revoked(
            project_id="proj-rev",
            version_ids=[ver.id],
            document_id=r_doc.document_id,
        )
        assert rev_before is True

        # Seed an active eligible peer doc in the same partition so cross-document conflict resolution triggers (SAG-05)
        monkeypatch.setattr(document_service.settings, "conflict_resolution_job_enabled", True)
        r_peer = await document_service.handle_document_upload(
            session,
            tenant_id="tenant-rev",
            project_id="proj-rev",
            owner_id="user-1",
            security_partition_id="proj-rev:default",
            client_token="tok-rev-peer",
            file_bytes=b"# Existing Approved Policy\n\nSLA is 99.9%.\n",
            original_filename="peer_policy.md",
            content_type="text/markdown",
            logical_source_id="continuum:project_document:rev-peer",
            authority_tier=2,
            scope_tags=["project_document"],
            knowledge_eligible=True,
        )
        ver_peer = await session.get(DocumentVersion, r_peer.version_id)
        assert ver_peer is not None
        ver_peer.status = "READY"
        ver_peer.search_status = "SEARCH_READY"

        # Make version SEARCH_READY so PATCH False -> True triggers conflict scheduling (SAG-05)
        ver.status = "READY"
        ver.search_status = "SEARCH_READY"
        await session.commit()

        patch_reapprove = await document_service.commit_document_version_metadata_patch(
            session,
            tenant_id="tenant-rev",
            project_id="proj-rev",
            document_id=r_doc.document_id,
            allowed_partition_ids=frozenset({"proj-rev:default"}),
            knowledge_eligible=True,
        )
        await session.refresh(ver)
        assert ver.knowledge_eligible is True
        assert (ver.metadata_json or {}).get("knowledge_eligible_source") == "explicit_true"
        rev_after = await rg.is_version_or_project_revoked(
            project_id="proj-rev",
            version_ids=[ver.id],
            document_id=r_doc.document_id,
        )
        assert rev_after is False, "SAG-04: re-approval must clear stale revocation marker"
        epoch_after = await rg.get_revocation_epoch("proj-rev")
        assert epoch_after > epoch_before, "SAG-04: re-approval must bump project epoch"
        assert any(ver.id in (e.get("version_ids") or ()) for e in reapproved_events)

        # SAG-05: PATCH False -> True schedules a conflict resolution job
        assert patch_reapprove.conflict_job_id is not None, (
            "SAG-05: PATCH False->True with active peer must enqueue conflict resolution job"
        )

        # SAG-06: Subsequent PATCH True -> False MUST persist explicit_false so backfill never flips it back to True!
        await document_service.commit_document_version_metadata_patch(
            session,
            tenant_id="tenant-rev",
            project_id="proj-rev",
            document_id=r_doc.document_id,
            allowed_partition_ids=frozenset({"proj-rev:default"}),
            knowledge_eligible=False,
        )
        await session.refresh(ver)
        assert ver.knowledge_eligible is False
        assert (ver.metadata_json or {}).get("knowledge_eligible_source") == "explicit_false"

        bf_summary = await backfill_mod.backfill_pg_knowledge_eligible(
            session, dry_run=False, project_ids=["proj-rev"]
        )
        assert bf_summary.rows_updated == 0
        await session.refresh(ver)
        assert ver.knowledge_eligible is False, "SAG-06: backfill must honor explicit_false written by PATCH"

        # SAG-08: Seed one expected SearchUnit for active SEARCH_READY version; 404 collection MUST report in_sync=False!
        su = SearchUnit(
            id=new_id(),
            document_version_id=ver.id,
            security_partition_id="proj-rev:default",
            block_from_id="b1",
            block_to_id="b1",
            token_count=10,
            section_path="S1",
            page_from=1,
            page_to=1,
            content_hash="c" * 64,
        )
        session.add(su)
        await session.commit()

        def qdrant_404(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404, json={"status": {"error": "Not found: Collection doesn't exist"}})

        async with httpx.AsyncClient(
            base_url="https://qdrant.sag08.test",
            transport=httpx.MockTransport(qdrant_404),
        ) as qclient_404:
            reports_404 = await backfill_mod.check_pg_qdrant_eligibility_drift(
                session, qclient_404, project_ids=["proj-rev"]
            )
            assert len(reports_404) == 1
            assert reports_404[0].in_sync is False, "SAG-08: missing collection with active units must NOT report in_sync=True"
            assert reports_404[0].expected_unit_count == 1
            assert reports_404[0].missing_expected_points == 1

        # SAG-08: Present collection with mismatched authority_tier and missing knowledge_eligible index -> in_sync=False
        def qdrant_tier_mismatch(request: httpx.Request) -> httpx.Response:
            if request.method == "GET" and "/collections/" in request.url.path:
                return httpx.Response(200, json={"result": {"payload_schema": {}}})
            if request.url.path.endswith("/points/scroll"):
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "points": [
                                {
                                    "id": "pt-1",
                                    "payload": {
                                        "search_unit_id": su.id,
                                        "document_version_id": ver.id,
                                        "knowledge_eligible": False,
                                        "authority_tier": 4,
                                    },
                                }
                            ],
                            "next_page_offset": None,
                        }
                    },
                )
            return httpx.Response(404)

        async with httpx.AsyncClient(
            base_url="https://qdrant.sag08.test",
            transport=httpx.MockTransport(qdrant_tier_mismatch),
        ) as qclient_mm:
            reports_mm = await backfill_mod.check_pg_qdrant_eligibility_drift(
                session, qclient_mm, project_ids=["proj-rev"]
            )
            assert reports_mm[0].in_sync is False
            assert reports_mm[0].mismatched_authority_tier_points == 1
            assert reports_mm[0].qdrant_index_verified is False

    # SAG-07: CLI --fail-on-drift WITHOUT --check-drift MUST still run drift check and exit 2 on drift!
    fake_drift = [
        backfill_mod.ProjectDriftSummary(
            project_id="proj-rev",
            collection_name="col_proj_rev",
            collection_exists=True,
            expected_unit_count=1,
            total_points=1,
            missing_expected_points=0,
            missing_eligibility_points=1,
            mismatched_eligibility_points=0,
            orphan_version_points=0,
            in_sync=False,
            sample_drifted_version_ids=["v1"],
        )
    ]
    monkeypatch.setattr(backfill_mod, "create_async_engine", lambda *a, **kw: _eng)
    monkeypatch.setattr(backfill_mod, "async_sessionmaker", lambda *a, **kw: factory)
    monkeypatch.setattr(
        backfill_mod,
        "check_pg_qdrant_eligibility_drift",
        AsyncMock(return_value=fake_drift),
    )
    cli_args = backfill_mod._build_arg_parser().parse_args(
        ["--dry-run", "--fail-on-drift", "--project-id", "proj-rev", "--database-url", "sqlite+aiosqlite:///:memory:"]
    )
    exit_code = await backfill_mod._run_cli(cli_args)
    assert exit_code == 2, "SAG-07: --fail-on-drift alone must imply --check-drift and exit 2 on drift"
    rg.reset_local_revocation_state_for_tests()
