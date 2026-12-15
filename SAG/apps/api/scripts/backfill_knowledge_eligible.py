"""Wave 3.5 (W35-01) idempotent backfill & PG-vs-Qdrant drift checker for DocumentVersion.knowledge_eligible.

Safe by default: runs in READ-ONLY ``--dry-run`` mode unless ``--apply`` is explicitly passed.

Examples:
    # Read-only audit + PG/Qdrant drift check for one project
    python scripts/backfill_knowledge_eligible.py --dry-run --project-id b500-demo --check-drift

    # Apply idempotent batched PG backfill + Qdrant boolean index + Qdrant payload sync + drift check
    python scripts/backfill_knowledge_eligible.py --apply --sync-qdrant --check-drift --batch-size 200
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

# Allow direct invocation as `python scripts/backfill_knowledge_eligible.py`
_API_ROOT = Path(__file__).resolve().parents[1]
if str(_API_ROOT) not in sys.path:
    sys.path.insert(0, str(_API_ROOT))

from sag_api.db.models.document import Document  # noqa: E402
from sag_api.db.models.routing_rag import (  # noqa: E402
    DocumentVersion,
    SearchUnit,
    derive_knowledge_eligible,
)
from sag_api.services.search_index_service import (  # noqa: E402
    build_mutated_version_entries,
    sync_version_temporal_payloads_to_qdrant,
)


@dataclass
class PgBackfillSummary:
    dry_run: bool
    batches_processed: int = 0
    total_versions_scanned: int = 0
    eligible_true_target: int = 0
    eligible_false_target: int = 0
    rows_needing_update: int = 0
    rows_promoted_to_true: int = 0
    rows_demoted_to_false: int = 0
    rows_updated: int = 0
    project_ids: list[str] = field(default_factory=list)


@dataclass
class QdrantSyncSummary:
    dry_run: bool
    projects_checked: int = 0
    collections_found: int = 0
    collections_missing: int = 0
    indexes_ensured: int = 0
    versions_synced: int = 0
    errors: dict[str, str] = field(default_factory=dict)


@dataclass
class ProjectDriftSummary:
    project_id: str
    collection_name: str
    collection_exists: bool
    expected_unit_count: int = 0
    total_points: int = 0
    missing_expected_points: int = 0
    unexpected_unit_points: int = 0
    duplicate_unit_points: int = 0
    mismatched_unit_version_points: int = 0
    missing_eligibility_points: int = 0
    mismatched_eligibility_points: int = 0
    orphan_version_points: int = 0
    mismatched_authority_tier_points: int = 0
    qdrant_index_verified: bool = True
    in_sync: bool = True
    sample_drifted_version_ids: list[str] = field(default_factory=list)


def compute_backfill_target_eligibility(
    version: DocumentVersion,
    document: Document,
    *,
    preserve_explicit_false: bool = True,
) -> bool:
    """Compute canonical backfill eligibility while preserving latest explicit decisions (SAG-06)."""
    meta = version.metadata_json if isinstance(version.metadata_json, dict) else {}
    explicit_source = str(meta.get("knowledge_eligible_source") or "").strip().lower()
    if preserve_explicit_false and explicit_source == "explicit_false":
        return False
    if explicit_source == "explicit_true":
        return derive_knowledge_eligible(
            requested=True,
            authority_tier=version.authority_tier,
            scope_tags=version.scope_tags_json,
            status=version.status,
            search_status=version.search_status,
            is_active=bool(document.is_active),
            logical_source_id=document.logical_source_id,
            fail_closed_when_unknown=True,
        )

    return derive_knowledge_eligible(
        requested=None,
        authority_tier=version.authority_tier,
        scope_tags=version.scope_tags_json,
        status=version.status,
        search_status=version.search_status,
        is_active=bool(document.is_active),
        logical_source_id=document.logical_source_id,
        fail_closed_when_unknown=False,
    )


async def backfill_pg_knowledge_eligible(
    session: AsyncSession,
    *,
    dry_run: bool = True,
    batch_size: int = 200,
    project_ids: Sequence[str] | None = None,
    tenant_id: str | None = None,
    preserve_explicit_false: bool = True,
) -> PgBackfillSummary:
    """Idempotently scan and optionally update DocumentVersion.knowledge_eligible in keyset batches."""
    batch_size = max(1, min(int(batch_size), 5000))
    summary = PgBackfillSummary(dry_run=dry_run)
    discovered_projects: set[str] = set()
    last_id: str | None = None

    while True:
        stmt = (
            select(DocumentVersion, Document)
            .join(Document, Document.id == DocumentVersion.document_id)
            .order_by(DocumentVersion.id.asc())
            .limit(batch_size)
        )
        if last_id is not None:
            stmt = stmt.where(DocumentVersion.id > last_id)
        if project_ids:
            stmt = stmt.where(Document.project_id.in_(list(project_ids)))
        if tenant_id:
            stmt = stmt.where(Document.tenant_id == tenant_id)
        if not dry_run:
            dialect = session.bind.dialect.name if session.bind is not None else ""
            if dialect == "postgresql":
                stmt = stmt.with_for_update(of=DocumentVersion)

        rows = (await session.execute(stmt)).all()
        if not rows:
            break

        summary.batches_processed += 1
        for ver, doc in rows:
            last_id = str(ver.id)
            summary.total_versions_scanned += 1
            if doc.project_id:
                discovered_projects.add(str(doc.project_id))

            target = compute_backfill_target_eligibility(
                ver,
                doc,
                preserve_explicit_false=preserve_explicit_false,
            )
            if target:
                summary.eligible_true_target += 1
            else:
                summary.eligible_false_target += 1

            current = bool(ver.knowledge_eligible)
            if current != target:
                summary.rows_needing_update += 1
                if target:
                    summary.rows_promoted_to_true += 1
                else:
                    summary.rows_demoted_to_false += 1
                if not dry_run:
                    ver.knowledge_eligible = target
                    session.add(ver)
                    summary.rows_updated += 1

        # FOR UPDATE locks even unchanged rows. Release each page before scanning the next.
        if not dry_run:
            await session.commit()

    summary.project_ids = sorted(discovered_projects)
    return summary


async def _ensure_qdrant_eligibility_indexes(
    qdrant_client: httpx.AsyncClient,
    collection_name: str,
) -> int:
    encoded = quote(collection_name, safe="")
    created = 0
    for field_name, field_schema in (
        ("knowledge_eligible", "bool"),
        ("authority_tier", "integer"),
    ):
        res = await qdrant_client.put(
            f"/collections/{encoded}/index?wait=true",
            json={"field_name": field_name, "field_schema": field_schema},
        )
        if res.status_code >= 400 and res.status_code != 409:
            if "already exists" not in res.text.lower():
                raise RuntimeError(
                    f"Failed to create Qdrant index {field_name} on {collection_name}: HTTP {res.status_code}"
                )
        created += 1
    return created


async def sync_qdrant_knowledge_eligible(
    session: AsyncSession,
    qdrant_client: httpx.AsyncClient,
    *,
    project_ids: Sequence[str],
    dry_run: bool = True,
    batch_size: int = 200,
    request_timeout: float = 30.0,
) -> QdrantSyncSummary:
    """Ensure Qdrant boolean index and sync DocumentVersion.knowledge_eligible + authority_tier payloads."""
    batch_size = max(1, min(int(batch_size), 5000))
    summary = QdrantSyncSummary(dry_run=dry_run)

    for project_id in sorted(set(str(p) for p in project_ids if p)):
        summary.projects_checked += 1
        col_name = f"search_units_{project_id}"
        encoded = quote(col_name, safe="")
        try:
            col_res = await qdrant_client.get(f"/collections/{encoded}")
        except Exception as exc:  # noqa: BLE001
            summary.errors[project_id] = type(exc).__name__
            continue

        if col_res.status_code == 404:
            summary.collections_missing += 1
            continue
        if col_res.status_code >= 400:
            summary.errors[project_id] = f"HTTP {col_res.status_code}"
            continue

        summary.collections_found += 1
        if not dry_run:
            try:
                summary.indexes_ensured += await _ensure_qdrant_eligibility_indexes(
                    qdrant_client, col_name
                )
            except Exception as exc:  # noqa: BLE001
                summary.errors[project_id] = str(exc)
                continue

        last_id: str | None = None
        while True:
            stmt = (
                select(DocumentVersion)
                .join(Document, Document.id == DocumentVersion.document_id)
                .where(Document.project_id == project_id)
                .order_by(DocumentVersion.id.asc())
                .limit(batch_size)
            )
            if last_id is not None:
                stmt = stmt.where(DocumentVersion.id > last_id)
            versions = list((await session.scalars(stmt)).all())
            if not versions:
                break
            last_id = str(versions[-1].id)

            if dry_run:
                summary.versions_synced += len(versions)
                continue

            entries = build_mutated_version_entries(versions)
            try:
                synced = await sync_version_temporal_payloads_to_qdrant(
                    qdrant_client,
                    project_id=project_id,
                    mutated_versions=entries,
                    request_timeout=request_timeout,
                    allow_missing_collection=True,
                )
                summary.versions_synced += len(synced)
            except Exception as exc:  # noqa: BLE001
                summary.errors[project_id] = str(exc)
                break

    return summary


async def check_pg_qdrant_eligibility_drift(
    session: AsyncSession,
    qdrant_client: httpx.AsyncClient,
    *,
    project_ids: Sequence[str],
    scroll_limit: int = 256,
) -> list[ProjectDriftSummary]:
    """Two-way PG-vs-Qdrant eligibility, authority_tier, payload-index, and expected-unit parity check (SAG-08)."""
    reports: list[ProjectDriftSummary] = []

    for project_id in sorted(set(str(p) for p in project_ids if p)):
        col_name = f"search_units_{project_id}"
        encoded = quote(col_name, safe="")

        pg_rows = (
            await session.execute(
                select(
                    DocumentVersion.id,
                    DocumentVersion.knowledge_eligible,
                    DocumentVersion.authority_tier,
                    DocumentVersion.search_status,
                    Document.is_active,
                )
                .join(Document, Document.id == DocumentVersion.document_id)
                .where(Document.project_id == project_id)
            )
        ).all()
        pg_by_ver: dict[str, tuple[bool, int | None]] = {
            str(vid): (bool(eligible), tier) for vid, eligible, tier, _ss, _act in pg_rows
        }
        ready_ver_ids = [
            str(vid)
            for vid, _eligible, _tier, ss, act in pg_rows
            if bool(act) and str(ss or "").upper() in {"SEARCH_READY", "READY"}
        ]
        expected_versions: dict[str, str] = {}
        if ready_ver_ids:
            unit_rows = (
                await session.execute(
                    select(SearchUnit.id, SearchUnit.document_version_id).where(
                        SearchUnit.document_version_id.in_(ready_ver_ids)
                    )
                )
            ).all()
            expected_versions = {str(uid): str(vid) for uid, vid in unit_rows}
        expected_unit_ids = expected_versions.keys()

        col_res = await qdrant_client.get(f"/collections/{encoded}")
        if col_res.status_code == 404:
            reports.append(
                ProjectDriftSummary(
                    project_id=project_id,
                    collection_name=col_name,
                    collection_exists=False,
                    expected_unit_count=len(expected_unit_ids),
                    missing_expected_points=len(expected_unit_ids),
                    qdrant_index_verified=(len(expected_unit_ids) == 0),
                    in_sync=(len(expected_unit_ids) == 0),
                )
            )
            continue
        col_res.raise_for_status()

        col_payload = col_res.json() if hasattr(col_res, "json") else {}
        payload_schema = (
            (col_payload.get("result") or {}).get("payload_schema")
            if isinstance(col_payload, dict)
            else None
        )
        ke_schema = payload_schema.get("knowledge_eligible") if isinstance(payload_schema, dict) else None
        index_ok = not expected_unit_ids or (
            isinstance(ke_schema, dict) and str(ke_schema.get("data_type") or "").lower() == "bool"
        )

        proj_report = ProjectDriftSummary(
            project_id=project_id,
            collection_name=col_name,
            collection_exists=True,
            expected_unit_count=len(expected_unit_ids),
            qdrant_index_verified=index_ok,
        )
        drifted_ver_ids: set[str] = set()
        seen_unit_ids: set[str] = set()
        next_offset: Any = None

        while True:
            body: dict[str, Any] = {
                "limit": max(1, min(int(scroll_limit), 1000)),
                "with_payload": [
                    "_collection_meta",
                    "search_unit_id",
                    "document_version_id",
                    "knowledge_eligible",
                    "authority_tier",
                ],
                "with_vector": False,
            }
            if next_offset is not None:
                body["offset"] = next_offset
            scroll_res = await qdrant_client.post(f"/collections/{encoded}/points/scroll", json=body)
            scroll_res.raise_for_status()
            result = scroll_res.json().get("result") or {}
            points = result.get("points") or []

            for pt in points:
                payload = pt.get("payload") if isinstance(pt, dict) else None
                if isinstance(payload, dict) and payload.get("_collection_meta") is True:
                    continue
                proj_report.total_points += 1
                if not isinstance(payload, dict):
                    proj_report.unexpected_unit_points += 1
                    continue
                su_id = str(payload.get("search_unit_id") or "").strip()
                vid = str(payload.get("document_version_id") or "").strip()
                if su_id not in expected_versions:
                    proj_report.unexpected_unit_points += 1
                else:
                    if su_id in seen_unit_ids:
                        proj_report.duplicate_unit_points += 1
                    seen_unit_ids.add(su_id)
                    if expected_versions[su_id] != vid:
                        proj_report.mismatched_unit_version_points += 1
                        drifted_ver_ids.add(expected_versions[su_id])
                if not vid or vid not in pg_by_ver:
                    proj_report.orphan_version_points += 1
                    if vid:
                        drifted_ver_ids.add(vid)
                    continue

                pg_eligible, pg_tier = pg_by_ver[vid]
                raw_q_eligible = payload.get("knowledge_eligible")
                if not isinstance(raw_q_eligible, bool):
                    proj_report.missing_eligibility_points += 1
                    drifted_ver_ids.add(vid)
                elif raw_q_eligible != pg_eligible:
                    proj_report.mismatched_eligibility_points += 1
                    drifted_ver_ids.add(vid)

                raw_q_tier = payload.get("authority_tier")
                if raw_q_tier != pg_tier:
                    proj_report.mismatched_authority_tier_points += 1
                    drifted_ver_ids.add(vid)

            next_offset = result.get("next_page_offset")
            if next_offset is None or not points:
                break

        proj_report.missing_expected_points = len(expected_unit_ids - seen_unit_ids)
        proj_report.in_sync = (
            proj_report.missing_expected_points == 0
            and proj_report.unexpected_unit_points == 0
            and proj_report.duplicate_unit_points == 0
            and proj_report.mismatched_unit_version_points == 0
            and proj_report.missing_eligibility_points == 0
            and proj_report.mismatched_eligibility_points == 0
            and proj_report.mismatched_authority_tier_points == 0
            and proj_report.orphan_version_points == 0
            and proj_report.qdrant_index_verified
        )
        proj_report.sample_drifted_version_ids = sorted(drifted_ver_ids)[:25]
        reports.append(proj_report)

    return reports


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Idempotent W35-01 DocumentVersion.knowledge_eligible PG backfill & Qdrant drift verifier."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Read-only preview without mutating PostgreSQL or Qdrant (default).",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Apply idempotent batched updates to PostgreSQL (and Qdrant if --sync-qdrant is set).",
    )
    parser.add_argument("--batch-size", type=int, default=200, help="Keyset batch size (default: 200).")
    parser.add_argument(
        "--project-id",
        action="append",
        dest="project_ids",
        default=None,
        help="Restrict to specific project_id(s); repeatable.",
    )
    parser.add_argument("--tenant-id", type=str, default=None, help="Restrict to a single tenant_id.")
    parser.add_argument(
        "--database-url",
        type=str,
        default=None,
        help="Override SQLAlchemy async DATABASE_URL (defaults to SAG_DATABASE_URL / config).",
    )
    parser.add_argument(
        "--qdrant-url",
        type=str,
        default=None,
        help="Override Qdrant HTTP URL (defaults to SAG_SAG_QDRANT_URL / config).",
    )
    parser.add_argument(
        "--sync-qdrant",
        action="store_true",
        help="Ensure Qdrant boolean index and sync knowledge_eligible payloads for affected projects.",
    )
    parser.add_argument(
        "--check-drift",
        action="store_true",
        help="Verify PG-vs-Qdrant knowledge_eligible payload agreement.",
    )
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit with code 2 when --check-drift detects any missing/mismatched/orphan Qdrant points.",
    )
    return parser


async def _run_cli(args: argparse.Namespace) -> int:
    from sag_api.core.config import settings

    dry_run = not bool(args.apply)
    db_url = args.database_url or os.environ.get("SAG_DATABASE_URL") or settings.database_url
    qdrant_url = (
        args.qdrant_url
        or os.environ.get("SAG_SAG_QDRANT_URL")
        or getattr(settings, "sag_qdrant_url", None)
        or "http://127.0.0.1:6333"
    )
    qdrant_api_key = os.environ.get("SAG_SAG_QDRANT_API_KEY") or getattr(
        settings, "sag_qdrant_api_key", None
    )

    engine = create_async_engine(db_url, echo=False, future=True)
    session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    output: dict[str, Any] = {"mode": "dry-run" if dry_run else "apply"}
    exit_code = 0

    try:
        async with session_factory() as session:
            pg_summary = await backfill_pg_knowledge_eligible(
                session,
                dry_run=dry_run,
                batch_size=args.batch_size,
                project_ids=args.project_ids,
                tenant_id=args.tenant_id,
            )
            output["pg_backfill"] = asdict(pg_summary)
            target_projects = args.project_ids or pg_summary.project_ids

            effective_check_drift = bool(args.check_drift or args.fail_on_drift)
            if args.sync_qdrant or effective_check_drift:
                headers = {"api-key": qdrant_api_key} if qdrant_api_key else {}
                async with httpx.AsyncClient(
                    base_url=qdrant_url.rstrip("/"),
                    headers=headers,
                    timeout=30.0,
                ) as qdrant_client:
                    q_sync_errors: dict[str, str] = {}
                    if args.sync_qdrant:
                        q_summary = await sync_qdrant_knowledge_eligible(
                            session,
                            qdrant_client,
                            project_ids=target_projects,
                            dry_run=dry_run,
                            batch_size=args.batch_size,
                        )
                        q_sync_errors = dict(q_summary.errors)
                        output["qdrant_sync"] = asdict(q_summary)
                    if effective_check_drift:
                        drift_reports = await check_pg_qdrant_eligibility_drift(
                            session,
                            qdrant_client,
                            project_ids=target_projects,
                        )
                        output["drift_check"] = [asdict(r) for r in drift_reports]
                        if args.fail_on_drift and (
                            bool(q_sync_errors) or any(not r.in_sync for r in drift_reports)
                        ):
                            exit_code = 2
    finally:
        await engine.dispose()

    print(json.dumps(output, indent=2, sort_keys=True))
    return exit_code


def main() -> int:
    parser = _build_arg_parser()
    args = parser.parse_args()
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
