"""Document domain logic: upload persistence -> registration -> enqueue processing."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import os
import random
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import case, func, select, tuple_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from sag_api.core.config import settings
from sag_api.core.error_taxonomy import ErrorLayer, ErrorStage
from sag_api.core.errors import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    ServiceUnavailableError,
    ValidationError,
)
from sag_api.core.identity import (
    VerifiedPrincipal,
    compute_payload_hash,
    generate_doc_id,
    generate_version_id,
    normalize_idempotency_key,
)
from sag_api.core.logging import get_logger
from sag_api.core.principal_assertion import VerifiedPrincipal as AssertionVerifiedPrincipal
from sag_api.core.sanitizer import sanitize_error_message
from sag_api.core.text_utils import estimate_tokens
from sag_api.db.base import new_id
from sag_api.db.models import Document, Job, Source, SourceProjectMapping
from sag_api.db.models.routing_rag import (
    CanonicalBlock,
    DocumentVersion,
    IngestionRun,
    SearchUnit,
    SourceSnapshot,
    StageRun,
    UploadIdempotencyKey,
    derive_knowledge_eligible,
)
from sag_api.enums import (
    ConnectorKind,
    DocumentStatus,
    JobStatus,
    JobType,
    SourceType,
    normalize_authority_tier,
    normalize_scope_tags,
)
from sag_api.jobs import JobQueue
from sag_api.jobs.scheduling import DELETE_PRIORITY, RESUME_PRIORITY, set_scheduler
from sag_api.schemas.routing_rag import (
    DocumentExtractedChunkItem,
    DocumentMetadataPatchResponse,
    DocumentRevokeResponse,
    DocumentUploadResponse,
    DocumentVersionChunksResponse,
    DocumentVersionStatusResponse,
    ProjectDocumentReadinessBatchResponse,
    ProjectDocumentReadinessItem,
    ProjectDocumentVersionRef,
    StageProgressItem,
)
from sag_api.services.source_operation_service import touch_source_revision

log = get_logger("services.document")

_SENTINEL_EFFECTIVE_CUTOFF = datetime(9999, 1, 1, 0, 0, 0, tzinfo=UTC)
_MAX_VALID_TO = datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC)
_UNSET: Any = object()


def _as_utc_dt(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


_DEADLOCK_MAX_RETRIES = 3


def is_pg_deadlock_error(exc: BaseException) -> bool:
    """Return True iff *exc* (or its wrapped DBAPI/asyncpg cause) is PostgreSQL SQLSTATE 40P01."""
    visited: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in visited:
            continue
        visited.add(id(cur))
        sqlstate = getattr(cur, "sqlstate", None) or getattr(cur, "pgcode", None)
        if sqlstate == "40P01":
            return True
        if "DeadlockDetected" in type(cur).__name__:
            return True
        msg = str(cur).lower()
        if "deadlock detected" in msg:
            return True
        orig = getattr(cur, "orig", None)
        if isinstance(orig, BaseException):
            stack.append(orig)
        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
        if cur.__context__ is not None:
            stack.append(cur.__context__)
    return False


def deadlock_retry_backoff_seconds(attempt: int) -> float:
    """Bounded jittered retry delay (50-200ms base, scaled by attempt) for transient 40P01."""
    step = max(1, int(attempt) + 1)
    return min(0.5, random.uniform(0.05, 0.20) * step)


async def lock_sources_for_update(
    session: AsyncSession,
    source_ids: Sequence[str | None],
) -> None:
    """Acquire canonical Stage-1 PostgreSQL row locks on Source rows sorted ascending by id.

    Enforces the global lock hierarchy ``Source -> Document -> DocumentVersion ->
    KnowledgeConflictResolution`` so concurrent document uploads, promotions, revocations,
    and deletions never upgrade ``FOR KEY SHARE`` -> ``FOR UPDATE`` in conflicting orders.
    """
    unique_ids = sorted(
        {sid.strip() for sid in source_ids if isinstance(sid, str) and sid.strip()}
    )
    if not unique_ids:
        return
    await session.execute(
        select(Source.id)
        .where(Source.id.in_(unique_ids))
        .order_by(Source.id.asc())
        .with_for_update()
    )


async def lock_documents_for_update(
    session: AsyncSession,
    document_ids: Sequence[str | None],
    *,
    key_share: bool = False,
) -> None:
    """Acquire canonical Stage-2 row locks on Document rows sorted ascending by id."""
    unique_ids = sorted(
        {did.strip() for did in document_ids if isinstance(did, str) and did.strip()}
    )
    if not unique_ids:
        return
    stmt = (
        select(Document.id)
        .where(Document.id.in_(unique_ids))
        .order_by(Document.id.asc())
    )
    stmt = stmt.with_for_update(key_share=True) if key_share else stmt.with_for_update()
    await session.execute(stmt)


async def lock_document_versions_for_update(
    session: AsyncSession,
    version_ids: Sequence[str | None],
    *,
    key_share: bool = False,
) -> None:
    """Acquire canonical Stage-3 row locks on DocumentVersion rows sorted ascending by id."""
    unique_ids = sorted(
        {vid.strip() for vid in version_ids if isinstance(vid, str) and vid.strip()}
    )
    if not unique_ids:
        return
    stmt = (
        select(DocumentVersion.id)
        .where(DocumentVersion.id.in_(unique_ids))
        .order_by(DocumentVersion.id.asc())
    )
    stmt = stmt.with_for_update(key_share=True) if key_share else stmt.with_for_update()
    await session.execute(stmt)


def _validate_knowledge_eligible_input(
    value: bool | None,
    *,
    allow_none: bool = True,
) -> bool | None:
    if value is None:
        if allow_none:
            return None
        raise ValidationError(
            "knowledge_eligible must be a boolean",
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        )
    if not isinstance(value, bool):
        raise ValidationError(
            "knowledge_eligible must be a boolean",
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        )
    return value


async def _notify_revocation_reapproved(
    *,
    project_id: str | None,
    version_ids: Sequence[str] = (),
    document_id: str | None = None,
    reason: str = "eligibility_reapproved",
) -> None:
    """Clear stale version revocation markers on explicit re-approval (SAG-04) while bumping epoch."""
    if not project_id:
        return
    try:
        from sag_api.services import revocation_guard
    except ImportError:
        return
    clear_fn = getattr(revocation_guard, "clear_version_revocation_marker", None)
    if not callable(clear_fn):
        return
    try:
        result = clear_fn(
            project_id=project_id,
            version_ids=[str(v) for v in version_ids if v],
            document_id=document_id,
            reason=reason,
        )
        if inspect.isawaitable(result):
            await result
    except Exception as exc:  # noqa: BLE001 - DB commit already succeeded
        log.warning(
            "Revocation reapproval notification degraded project=%s doc=%s reason=%s: %s",
            project_id,
            document_id,
            reason,
            exc,
        )


async def _notify_revocation_epoch(
    *,
    project_id: str | None,
    version_ids: Sequence[str] = (),
    document_id: str | None = None,
    reason: str = "revoked",
) -> None:
    """Notify distributed revocation-epoch guard (W35-02) when available."""
    if not project_id:
        return
    try:
        from sag_api.services import revocation_guard
    except ImportError:
        return
    bump = getattr(revocation_guard, "bump_revocation_epoch", None)
    if not callable(bump):
        return
    try:
        result = bump(
            project_id=project_id,
            version_ids=[str(v) for v in version_ids if v],
            document_id=document_id,
            reason=reason,
        )
        if inspect.isawaitable(result):
            await result
    except Exception as exc:  # noqa: BLE001 - revocation DB commit already succeeded
        log.warning(
            "Revocation epoch notification degraded project=%s doc=%s reason=%s: %s",
            project_id,
            document_id,
            reason,
            sanitize_error_message(exc),
        )


def _normalize_timestamp_input(
    value: datetime | None,
    *,
    field_name: str,
    reject_sentinel: bool = False,
) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, datetime):
        raise ValidationError(
            f"Invalid {field_name} timestamp",
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        )
    dt = _as_utc_dt(value)
    assert dt is not None
    if reject_sentinel and dt >= _SENTINEL_EFFECTIVE_CUTOFF:
        raise ValidationError(
            f"{field_name} must be earlier than 9999-01-01T00:00:00Z",
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        )
    return dt


def _validate_version_metadata(
    *,
    authority_tier: int | str | None = None,
    effective_from: datetime | None = None,
    scope_tags: list[str] | tuple[str, ...] | set[str] | None = None,
    source_published_at: datetime | None = None,
) -> tuple[int | None, datetime | None, list[str] | None, datetime | None]:
    try:
        norm_tier = normalize_authority_tier(authority_tier)
    except ValueError as exc:
        raise ValidationError(
            str(exc),
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        ) from exc

    norm_eff = _normalize_timestamp_input(
        effective_from,
        field_name="effective_from",
        reject_sentinel=True,
    )
    norm_pub = _normalize_timestamp_input(
        source_published_at,
        field_name="source_published_at",
        reject_sentinel=False,
    )

    if scope_tags is None:
        norm_tags: list[str] | None = None
    else:
        if isinstance(scope_tags, (list, tuple, set, frozenset)) and len(scope_tags) > 16:
            raise ValidationError(
                "scope_tags cannot exceed 16 tags",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
        try:
            cleaned = normalize_scope_tags(scope_tags)
        except ValueError as exc:
            raise ValidationError(
                str(exc),
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            ) from exc
        norm_tags = cleaned or None

    return norm_tier, norm_eff, norm_tags, norm_pub


async def _recompute_document_temporal_intervals(
    session: AsyncSession,
    *,
    target_ver: DocumentVersion,
    document_id: str,
    old_valid_from: datetime | None,
    old_valid_to: datetime | None,
    old_supersedes_id: str | None,
) -> list[dict[str, Any]]:
    """Re-position target_ver along document timeline and return Qdrant sync entries."""
    from sag_api.services.dedup_and_temporal_service import resolve_temporal_supersedes
    from sag_api.services.search_index_service import build_mutated_version_entries

    ready_versions = list(
        (
            await session.scalars(
                select(DocumentVersion)
                .where(
                    DocumentVersion.document_id == document_id,
                    DocumentVersion.search_status.in_(("SEARCH_READY", "READY")),
                    DocumentVersion.status.notin_(("REVOKED", "FAILED")),
                )
                .order_by(DocumentVersion.id.asc())
                .with_for_update()
            )
        ).all()
    )
    ready_versions.sort(key=lambda v: v.version_no)
    if all(v.id != target_ver.id for v in ready_versions):
        ready_versions.append(target_ver)

    before_state: dict[str, tuple[datetime | None, datetime | None, str | None]] = {}
    for ver in ready_versions:
        if ver.id == target_ver.id:
            before_state[ver.id] = (old_valid_from, old_valid_to, old_supersedes_id)
        else:
            before_state[ver.id] = (
                _as_utc_dt(ver.valid_from),
                _as_utc_dt(ver.valid_to),
                ver.supersedes_id,
            )

    # Heal target_ver's previous slot before re-inserting it at its new effective_from
    # so resolve_temporal_supersedes never leaves a gap or clips target_ver to its old boundary.
    healed_any = False
    for ver in ready_versions:
        if ver.id == target_ver.id:
            continue
        if old_valid_from is not None and _as_utc_dt(ver.valid_to) == old_valid_from:
            ver.valid_to = old_valid_to or _MAX_VALID_TO
            session.add(ver)
            healed_any = True
        if ver.supersedes_id == target_ver.id:
            ver.supersedes_id = old_supersedes_id
            session.add(ver)
            healed_any = True
    if healed_any:
        await session.flush()

    await resolve_temporal_supersedes(
        session,
        current_version=target_ver,
        document_id=document_id,
    )

    sync_versions: list[DocumentVersion] = [target_ver]
    seen_ids: set[str] = {str(target_ver.id)}
    for ver in ready_versions:
        after = (_as_utc_dt(ver.valid_from), _as_utc_dt(ver.valid_to), ver.supersedes_id)
        if after != before_state[ver.id]:
            ver.knowledge_status = "NOT_STARTED"
            session.add(ver)
            if str(ver.id) not in seen_ids:
                sync_versions.append(ver)
                seen_ids.add(str(ver.id))

    return build_mutated_version_entries(sync_versions)


async def _sync_temporal_payloads_with_reconcile(
    session: AsyncSession,
    *,
    project_id: str,
    doc: Document,
    target_ver: DocumentVersion,
    versions_to_sync: list[dict[str, Any]],
    qdrant_client: Any | None = None,
    engine_manager: Any | None = None,
    job_queue: JobQueue | None = None,
) -> tuple[bool, bool, str | None]:
    """Sync mutated temporal/authority payloads to Qdrant outside DB locks with degraded reconcile fallback."""
    if not versions_to_sync:
        return (False, False, None)

    from sag_api.services.search_index_service import (
        TemporalPayloadSyncError,
        sync_version_temporal_payloads_to_qdrant,
    )

    resolved_client = qdrant_client
    should_close = False
    try:
        if resolved_client is None:
            if engine_manager is not None and hasattr(engine_manager, "get_search_unit_qdrant_client"):
                resolved_client = await engine_manager.get_search_unit_qdrant_client()
            else:
                from sag_api.sag.qdrant_store import build_qdrant_http_client

                resolved_client = build_qdrant_http_client(settings, timeout=15.0)
                if resolved_client is None:
                    return (False, False, None)
                should_close = True

        await sync_version_temporal_payloads_to_qdrant(
            resolved_client,
            project_id=project_id,
            mutated_versions=versions_to_sync,
            request_timeout=15.0,
        )

        existing_meta = dict(target_ver.metadata_json or {})
        if existing_meta.get("qdrant_temporal_sync_degraded") is True:
            existing_meta["qdrant_temporal_sync_degraded"] = False
            existing_meta.pop("qdrant_temporal_sync_degraded_reason", None)
            existing_meta.pop("qdrant_temporal_sync_error", None)
            existing_meta.pop("qdrant_temporal_sync_failed_version_ids", None)
            target_ver.metadata_json = existing_meta
            session.add(target_ver)
            await session.commit()
        return (True, False, None)
    except Exception as exc:  # noqa: BLE001 - explicit degraded fallback + reconcile job
        failed_ids = (
            list(exc.failed_version_ids)
            if isinstance(exc, TemporalPayloadSyncError)
            else [
                str(entry["version_id"])
                for entry in versions_to_sync
                if entry.get("version_id")
            ]
        )
        err_safe = sanitize_error_message(exc)
        log.warning(
            "Failed to sync temporal payloads in Qdrant project=%s doc=%s versions=%s degraded=True: %s",
            project_id,
            doc.id,
            failed_ids,
            err_safe,
        )
        target_ver.metadata_json = {
            **(target_ver.metadata_json or {}),
            "qdrant_temporal_sync_degraded": True,
            "qdrant_temporal_sync_degraded_reason": "temporal_payload_sync_failed",
            "qdrant_temporal_sync_error": err_safe,
            "qdrant_temporal_sync_failed_version_ids": failed_ids,
        }
        session.add(target_ver)
        reconcile_job = Job(
            id=new_id(),
            type=JobType.RECONCILE_SEARCH_INDEX,
            status=JobStatus.QUEUED,
            source_id=doc.source_id,
            document_id=doc.id,
            payload={
                "project_id": project_id,
                "reason": "temporal_payload_sync_failed",
                "sync_version_ids": failed_ids,
            },
        )
        session.add(reconcile_job)
        await session.commit()
        if job_queue is not None:
            try:
                await _enqueue_persisted_job(job_queue, reconcile_job.id)
            except Exception as queue_exc:  # noqa: BLE001
                log.warning(
                    "Failed to enqueue temporal payload reconcile job %s: %s",
                    reconcile_job.id,
                    sanitize_error_message(queue_exc),
                )
        return (False, True, "temporal_payload_sync_failed")
    finally:
        if should_close and resolved_client is not None:
            await resolved_client.aclose()


async def _enqueue_persisted_job(job_queue: JobQueue, job_id: str) -> None:
    """Dispatch a committed job with queue-level retry supervision when available."""
    durable = getattr(job_queue, "enqueue_durably", None)
    if callable(durable):
        await durable(job_id)
        return
    await job_queue.enqueue(job_id)


async def _find_upload_run(
    session: AsyncSession, *, tenant_id: str, project_id: str, idempotency_key: str
) -> IngestionRun | None:
    run = await session.scalar(
        select(IngestionRun).where(
            IngestionRun.tenant_id == tenant_id,
            IngestionRun.project_id == project_id,
            IngestionRun.idempotency_key == idempotency_key,
        )
    )
    if run is not None:
        return run
    key = await session.get(UploadIdempotencyKey, (tenant_id, project_id, idempotency_key))
    return await session.get(IngestionRun, key.run_id) if key is not None else None


async def list_documents(session: AsyncSession, source_id: str) -> list[Document]:
    rows = await session.execute(
        select(Document)
        .where(
            Document.source_id == source_id,
            Document.is_active.is_(True),
            Document.status.not_in([DocumentStatus.DELETING, DocumentStatus.DELETE_FAILED]),
        )
        .order_by(Document.created_at.desc())
    )
    return list(rows.scalars().all())


async def get_document(session: AsyncSession, source: Source, document_id: str) -> Document:
    doc = await session.get(Document, document_id)
    if doc is None or doc.source_id != source.id or not doc.is_active:
        raise NotFoundError("Document not found")
    return doc


async def get_public_document(
    session: AsyncSession,
    source: Source,
    document_id: str,
    *,
    principal: AssertionVerifiedPrincipal,
) -> Document:
    """Resolve a document for public reads after the logical-delete barrier."""
    from sag_api.services.source_service import get_authorized_document

    document = await get_authorized_document(
        session,
        principal=principal,
        source_ids=[source.id],
        document_id=document_id,
    )
    if document is None:
        raise NotFoundError("Document not found")
    if document.status in {
        DocumentStatus.DELETING,
        DocumentStatus.DELETE_FAILED,
    }:
        raise NotFoundError("Document not found")
    return document


async def create_document_from_upload(
    session: AsyncSession,
    source: Source,
    *,
    filename: str,
    content_type: str,
    data: bytes,
    upload_dir: str,
    job_queue: JobQueue,
) -> tuple[Document, Job]:
    doc_id = new_id()
    safe_name = os.path.basename(filename) or "upload"

    dest_dir = os.path.join(upload_dir, source.id)
    storage_path = os.path.join(dest_dir, f"{doc_id}_{safe_name}")

    def _write_upload_file(directory: str, path: str, payload: bytes) -> None:
        os.makedirs(directory, exist_ok=True)
        with open(path, "wb") as f:
            f.write(payload)

    await asyncio.to_thread(_write_upload_file, dest_dir, storage_path, data)

    # Canonical lock order (W35-05): Source (id ASC) before inserting Document & updating Source.
    await lock_sources_for_update(session, [source.id])

    document = Document(
        id=doc_id,
        source_id=source.id,
        filename=safe_name,
        content_type=content_type or "application/octet-stream",
        size_bytes=len(data),
        storage_path=storage_path,
        status=DocumentStatus.PENDING,
    )
    session.add(document)
    await session.execute(update(Source).where(Source.id == source.id).values(document_count=Source.document_count + 1))
    job = Job(
        type=JobType.PROCESS_DOCUMENT,
        source_id=source.id,
        document_id=doc_id,
        status=JobStatus.QUEUED,
    )
    session.add(job)
    await touch_source_revision(session, source.id)
    await session.commit()
    await session.refresh(document)
    await session.refresh(job)

    await _enqueue_persisted_job(job_queue, job.id)
    return document, job


def _format_messages(messages: list[dict]) -> str:
    lines = ["# Messages", ""]
    for m in messages:
        who = m.get("author") or m.get("role") or "Message"
        ts = f" ({m['ts']})" if m.get("ts") else ""
        lines.append(f"**{who}**{ts}: {m.get('text') or ''}")
    return "\n\n".join(lines)


async def ingest_content(
    session: AsyncSession,
    source: Source,
    *,
    tenant_id: str,
    project_id: str,
    owner_id: str,
    security_partition_id: str,
    client_token: str,
    text: str | None = None,
    title: str | None = None,
    messages: list[dict] | None = None,
    logical_source_id: str | None = None,
    source_published_at: datetime | None = None,
    authority_tier: int | str | None = None,
    effective_from: datetime | None = None,
    scope_tags: list[str] | None = None,
    knowledge_eligible: bool | None = None,
    job_queue: JobQueue | None = None,
    engine_manager: Any | None = None,
    qdrant_client: Any | None = None,
) -> Document:
    """Normalize text or messages and send them through canonical partitioned ingestion."""
    from sag_api.core.errors import ValidationError

    if messages:
        content = _format_messages(messages)
        filename = f"{title or f'messages-{len(messages)}'}.md"
    elif text:
        content = (f"# {title}\n\n" if title else "") + text
        filename = f"{title or 'text'}.md"
    else:
        raise ValidationError("Please provide text or messages")

    result = await handle_document_upload(
        session,
        tenant_id=tenant_id,
        project_id=project_id,
        owner_id=owner_id,
        security_partition_id=security_partition_id,
        client_token=client_token,
        file_bytes=content.encode("utf-8"),
        original_filename=filename,
        content_type="text/markdown",
        logical_source_id=compact_logical_source_id(
            logical_source_id or f"source:{source.id}:{filename}"
        ),
        source_published_at=source_published_at,
        authority_tier=authority_tier,
        effective_from=effective_from,
        scope_tags=scope_tags,
        knowledge_eligible=knowledge_eligible,
        job_queue=job_queue,
        source_id=source.id,
        engine_manager=engine_manager,
        qdrant_client=qdrant_client,
    )
    document = await session.get(Document, result.document_id)
    if document is None:
        raise NotFoundError("Document not found after ingestion")
    return document


async def reprocess_document(
    session: AsyncSession,
    source: Source,
    document_id: str,
    *,
    job_queue: JobQueue,
) -> Job:
    document = await get_document(session, source, document_id)
    if document.status in {DocumentStatus.DELETING, DocumentStatus.DELETE_FAILED}:
        raise ConflictError("Document is deleting or deletion failed, cannot reprocess")
    lifecycle_types = [
        JobType.PROCESS_DOCUMENT,
        JobType.REPROCESS_DOCUMENT,
        JobType.DELETE_DOCUMENT,
    ]
    active_job = await session.scalar(
        select(Job)
        .where(
            Job.document_id == document.id,
            Job.type.in_(lifecycle_types),
            Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.PAUSED]),
        )
        .order_by(Job.created_at.desc(), Job.id.desc())
        .limit(1)
    )
    if active_job is not None:
        if document.status == DocumentStatus.FAILED and active_job.type == JobType.PROCESS_DOCUMENT:
            # A recovered worker can retain an active process job after its document
            # failed. Repair both rows atomically so completion is not stuck in progress.
            running = active_job.status == JobStatus.RUNNING
            job_values: dict = {"error": None, "finished_at": None}
            if not running:
                payload = dict(active_job.payload or {})
                payload.pop("pause_requested", None)
                payload.pop("resume_requested", None)
                job_values.update(status=JobStatus.QUEUED, payload=payload)
            claimed = await _commit_document_job_transition(
                session,
                document,
                active_job,
                expected_document_status=DocumentStatus.FAILED,
                document_values={
                    "status": DocumentStatus.PENDING,
                    "error": None,
                    "error_layer": None,
                    "error_stage": None,
                },
                expected_job_status=active_job.status,
                job_values=job_values,
            )
            if not claimed:
                await _raise_document_control_conflict(
                    session,
                    document_id,
                    action="reprocess",
                    fallback="Document or processing job state has changed, please refresh and retry",
                )
            await touch_source_revision(session, source.id)
            await session.commit()
            if not running:
                await _enqueue_persisted_job(job_queue, active_job.id)
        return active_job
    latest = await session.scalar(
        select(Job)
        .where(
            Job.document_id == document.id,
            Job.type.in_(lifecycle_types),
        )
        .order_by(Job.created_at.desc(), Job.id.desc())
        .limit(1)
    )
    restart_from_scratch = document.status == DocumentStatus.READY
    retrying_cleanup = bool(
        latest is not None and latest.type == JobType.REPROCESS_DOCUMENT and latest.status == JobStatus.FAILED
    )
    requires_maintenance = restart_from_scratch or retrying_cleanup
    original_status = document.status
    derived_source_ids: set[str] = set()
    if restart_from_scratch:
        derived_source_ids = {
            value
            for value in [
                document.sag_source_id,
                *[
                    _checkpoint_source_id(candidate.payload)
                    for candidate in (await session.scalars(select(Job).where(Job.document_id == document.id))).all()
                ],
            ]
            if value
        }

    has_legacy_checkpoint = bool(
        latest is not None and isinstance(latest.payload, dict) and latest.payload.get("process_checkpoint")
    )
    values: dict = {
        "status": DocumentStatus.PENDING,
        "is_active": True,
        "error": None,
        "error_layer": None,
        "error_stage": None,
        **({} if restart_from_scratch or has_legacy_checkpoint else {"progress": 0}),
    }
    if restart_from_scratch:
        values.update(
            progress=0,
            chunk_count=0,
            event_count=0,
            token_usage=0,
            sag_source_id=None,
            parser_provider=None,
            mineru_provider=None,
            mineru_model=None,
            parser_status=None,
            fallback_from=None,
            fallback_reason=None,
        )
    if restart_from_scratch:
        # Canonical lock order (W35-05): Source (id ASC) before Document UPDATE + Source count refresh.
        await lock_sources_for_update(session, [source.id])
    claimed = await session.execute(
        update(Document)
        .where(Document.id == document.id, Document.status == original_status)
        .values(**values)
        .execution_options(synchronize_session=False)
    )
    if claimed.rowcount != 1:
        await session.rollback()
        existing = await session.scalar(
            select(Job)
            .where(
                Job.document_id == document_id,
                Job.type.in_([JobType.PROCESS_DOCUMENT, JobType.REPROCESS_DOCUMENT]),
                Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.PAUSED]),
            )
            .order_by(Job.created_at.desc(), Job.id.desc())
            .limit(1)
        )
        if existing is not None:
            return existing
        raise ConflictError("Document state has changed, please refresh and retry")
    await session.refresh(document)
    if restart_from_scratch:
        await _refresh_source_counts(session, source)
    payload = dict(latest.payload or {}) if latest is not None and not restart_from_scratch else {}
    payload.pop("pause_requested", None)
    payload.pop("resume_requested", None)
    payload.pop("canonical_checkpoint_stage", None)
    if restart_from_scratch:
        payload = set_scheduler(
            {
                "target_document_id": document.id,
                "derived_source_ids": sorted(derived_source_ids),
                "ignore_fallback_cache": True,
            },
            priority=DELETE_PRIORITY,
        )
    elif retrying_cleanup:
        payload["ignore_fallback_cache"] = True
        payload = set_scheduler(
            payload,
            priority=DELETE_PRIORITY,
            blocked_reason=None,
        )
    else:
        payload["ignore_fallback_cache"] = True
    job = Job(
        type=(JobType.REPROCESS_DOCUMENT if requires_maintenance else JobType.PROCESS_DOCUMENT),
        source_id=source.id,
        document_id=document.id,
        status=JobStatus.QUEUED,
        # Reuse a previous MinerU task instead of charging again after a failed job.
        payload=payload,
    )
    session.add(job)
    latest_ver = await session.scalar(
        select(DocumentVersion)
        .where(DocumentVersion.document_id == document.id)
        .order_by(DocumentVersion.version_no.desc())
        .limit(1)
    )
    if latest_ver is not None and not requires_maintenance:
        latest_ver.status = "RECEIVED"
        if latest_ver.search_status in ("FAILED", "INDEX_FAILED"):
            latest_ver.search_status = "PENDING"
        if latest_ver.knowledge_status == "FAILED":
            latest_ver.knowledge_status = "NOT_STARTED"
        run_id = (payload or {}).get("run_id")
        if isinstance(run_id, str) and run_id:
            ing_run = await session.get(IngestionRun, run_id)
            if ing_run is not None:
                ing_run.status = "QUEUED"
                ing_run.current_stage = "RECEIVE"
                ing_run.error_layer = None
                ing_run.error_stage = None
                ing_run.error_code = None
                ing_run.error_message = None
    await touch_source_revision(session, source.id)
    await session.commit()
    await session.refresh(job)
    if requires_maintenance:
        job_queue.begin_source_maintenance(source.id, job.id)
    await _enqueue_persisted_job(job_queue, job.id)
    return job


def _checkpoint_source_id(payload: dict | None) -> str | None:
    checkpoint = (payload or {}).get("process_checkpoint")
    value = checkpoint.get("source_id") if isinstance(checkpoint, dict) else None
    return value.strip() if isinstance(value, str) and value.strip() else None


async def _document_derived_source_ids(
    session: AsyncSession,
    document: Document,
) -> set[str]:
    """Collect every engine article id ever associated with one document."""
    values = {document.sag_source_id} if document.sag_source_id else set()
    jobs = (await session.scalars(select(Job).where(Job.document_id == document.id))).all()
    for candidate in jobs:
        payload = candidate.payload or {}
        checkpoint_id = _checkpoint_source_id(payload)
        if checkpoint_id:
            values.add(checkpoint_id)
        values.update(
            value.strip() for value in payload.get("derived_source_ids", []) if isinstance(value, str) and value.strip()
        )
    return values


def _source_document_filter(source_id: str):
    return (
        Document.source_id == source_id,
        Document.is_active.is_(True),
        Document.status.not_in([DocumentStatus.DELETING, DocumentStatus.DELETE_FAILED]),
    )


def _source_sum_clause(source_id: str, column):
    """Sum chunk and event counts only for READY documents."""
    return (
        select(
            func.coalesce(
                func.sum(
                    case(
                        (Document.status == DocumentStatus.READY, column),
                        else_=0,
                    )
                ),
                0,
            )
        )
        .where(*_source_document_filter(source_id))
        .scalar_subquery()
    )


async def _refresh_source_counts(session: AsyncSession, source: Source) -> None:
    """Atomically recalculate source aggregate counts.

    Deletion tasks and document-level changes can commit concurrently. A single
    database UPDATE avoids lost counts from interleaved SELECT-then-assign.
    """
    document_count = (
        select(func.count(Document.id))
        .where(*_source_document_filter(source.id))
        .scalar_subquery()
    )
    await session.execute(
        update(Source)
        .where(Source.id == source.id)
        .values(
            document_count=document_count,
            chunk_count=_source_sum_clause(source.id, Document.chunk_count),
            event_count=_source_sum_clause(source.id, Document.event_count),
        )
        .execution_options(synchronize_session=False)
    )
    await session.refresh(
        source,
        attribute_names=["document_count", "chunk_count", "event_count"],
    )


async def _commit_document_job_transition(
    session: AsyncSession,
    document: Document,
    job: Job,
    *,
    expected_document_status: DocumentStatus,
    document_values: dict,
    expected_job_status: JobStatus,
    job_values: dict,
) -> bool:
    """Atomically claim one document control transition and its process job."""
    claimed_document = await session.execute(
        update(Document)
        .where(
            Document.id == document.id,
            Document.status == expected_document_status,
        )
        .values(**document_values)
        .execution_options(synchronize_session=False)
    )
    if claimed_document.rowcount != 1:
        await session.rollback()
        return False

    claimed_job = await session.execute(
        update(Job)
        .where(
            Job.id == job.id,
            Job.document_id == document.id,
            Job.type == JobType.PROCESS_DOCUMENT,
            Job.status == expected_job_status,
        )
        .values(**job_values)
        .execution_options(synchronize_session=False)
    )
    if claimed_job.rowcount != 1:
        await session.rollback()
        return False

    await session.commit()
    await session.refresh(document)
    await session.refresh(job)
    return True


async def _raise_document_control_conflict(
    session: AsyncSession,
    document_id: str,
    *,
    action: str,
    fallback: str,
) -> None:
    """Report the winning concurrent transition after a failed control CAS."""
    await session.rollback()
    current = await session.get(Document, document_id, populate_existing=True)
    if current is None:
        raise ConflictError("Document has been deleted, please refresh and retry")
    if current.status in {DocumentStatus.DELETING, DocumentStatus.DELETE_FAILED}:
        raise ConflictError(f"Document is deleting or deletion failed, cannot {action}")
    raise ConflictError(fallback)


async def pause_document(session: AsyncSession, source: Source, document_id: str) -> Job:
    """Cooperative pause: complete and save checkpoint for in-flight chunks, then stop picking up new chunks."""
    document = await get_document(session, source, document_id)
    if document.status in {DocumentStatus.DELETING, DocumentStatus.DELETE_FAILED}:
        raise ConflictError("Document is deleting or deletion failed, cannot stop extraction")
    if document.status not in {
        DocumentStatus.PENDING,
        DocumentStatus.LOADING,
        DocumentStatus.EXTRACTING,
    }:
        raise ConflictError("Extraction task has completed or state has changed, cannot stop")
    document_record_id = document.id
    expected_document_status = document.status
    job = await session.scalar(
        select(Job)
        .where(
            Job.document_id == document_record_id,
            Job.type == JobType.PROCESS_DOCUMENT,
            Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]),
        )
        .order_by(Job.created_at.desc())
        .limit(1)
    )
    if job is None:
        await _raise_document_control_conflict(
            session,
            document_record_id,
            action="stop extraction",
            fallback="The current document has no stoppable extraction task",
        )

    if job.status == JobStatus.QUEUED:
        if await _commit_document_job_transition(
            session,
            document,
            job,
            expected_document_status=expected_document_status,
            document_values={"status": DocumentStatus.PAUSED},
            expected_job_status=JobStatus.QUEUED,
            job_values={"status": JobStatus.PAUSED},
        ):
            await _notify_revocation_epoch(
                project_id=document.project_id,
                document_id=document.id,
                reason="document_paused",
            )
            return job
        await _raise_document_control_conflict(
            session,
            document_record_id,
            action="stop extraction",
            fallback="Document or extraction task state has changed, please refresh and retry",
        )

    if job.status != JobStatus.RUNNING:
        raise ConflictError("Extraction task has ended, cannot stop")
    if await _commit_document_job_transition(
        session,
        document,
        job,
        expected_document_status=expected_document_status,
        document_values={"status": DocumentStatus.PAUSING},
        expected_job_status=JobStatus.RUNNING,
        job_values={"status": JobStatus.PAUSED},
    ):
        await _notify_revocation_epoch(
            project_id=document.project_id,
            document_id=document.id,
            reason="document_paused",
        )
        return job
    await _raise_document_control_conflict(
        session,
        document_record_id,
        action="stop extraction",
        fallback="Document or extraction task state has changed, please refresh and retry",
    )


async def resume_document(
    session: AsyncSession,
    source: Source,
    document_id: str,
    *,
    job_queue: JobQueue,
) -> Job:
    """Re-enqueue paused task as-is; processor will skip chunks already completed in checkpoint."""
    document = await get_document(session, source, document_id)
    if document.status in {DocumentStatus.DELETING, DocumentStatus.DELETE_FAILED}:
        raise ConflictError("Document is deleting or deletion failed, cannot resume")
    if document.status != DocumentStatus.PAUSED:
        raise ConflictError("The current document is not paused, cannot resume")
    document_record_id = document.id
    job = await session.scalar(
        select(Job)
        .where(
            Job.document_id == document_record_id,
            Job.type == JobType.PROCESS_DOCUMENT,
            Job.status == JobStatus.PAUSED,
        )
        .order_by(Job.created_at.desc())
        .limit(1)
    )
    if job is None:
        await _raise_document_control_conflict(
            session,
            document_record_id,
            action="resume",
            fallback="The current document has no resumable paused task",
        )

    payload = dict(job.payload or {})
    checkpoint = payload.get("process_checkpoint")
    is_legacy_checkpoint = (
        isinstance(checkpoint, dict)
        and bool(checkpoint.get("chunk_ids"))
        and not checkpoint.get("chunk_version")
    )
    if is_legacy_checkpoint:
        if not os.path.isfile(document.storage_path):
            raise ConflictError(
                "Legacy extraction checkpoint cannot be restored and original file no longer "
                "exists; please re-upload original file"
            )
        payload.pop("process_checkpoint", None)
    payload.pop("pause_requested", None)
    payload["resume_requested"] = True
    resumed_payload = set_scheduler(
        payload,
        priority=RESUME_PRIORITY,
        blocked_reason=None,
    )
    has_resumable_checkpoint = bool(
        payload.get("process_checkpoint") or payload.get("canonical_checkpoint_stage")
    )
    resumed_status = DocumentStatus.EXTRACTING if has_resumable_checkpoint else DocumentStatus.PENDING
    if not await _commit_document_job_transition(
        session,
        document,
        job,
        expected_document_status=DocumentStatus.PAUSED,
        document_values={
            "status": resumed_status,
            "error": None,
            "error_layer": None,
            "error_stage": None,
        },
        expected_job_status=JobStatus.PAUSED,
        job_values={
            "payload": resumed_payload,
            "status": JobStatus.QUEUED,
            "started_at": None,
            "finished_at": None,
            "error": None,
        },
    ):
        await _raise_document_control_conflict(
            session,
            document_record_id,
            action="resume",
            fallback="Document or extraction task state has changed, please refresh and retry",
        )
    await _enqueue_persisted_job(job_queue, job.id)
    return job


async def delete_document(
    session: AsyncSession,
    source: Source,
    document_id: str,
    *,
    job_queue: JobQueue | None = None,
) -> Job:
    try:
        document = await get_document(session, source, document_id)
    except NotFoundError:
        completed_jobs = await session.scalars(
            select(Job)
            .where(
                Job.source_id == source.id,
                Job.type == JobType.DELETE_DOCUMENT,
                Job.status == JobStatus.SUCCEEDED,
                Job.payload["target_document_id"].as_string() == document_id,
            )
            .order_by(Job.created_at.desc(), Job.id.desc())
            .limit(1)
        )
        completed = completed_jobs.first()
        if completed is None:
            raise
        return completed
    source_record_id = source.id
    derived_source_ids = await _document_derived_source_ids(session, document)
    existing = await session.scalar(
        select(Job)
        .where(
            Job.document_id == document.id,
            Job.type == JobType.DELETE_DOCUMENT,
            Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]),
        )
        .order_by(Job.created_at.desc())
        .limit(1)
    )
    active_jobs = list(
        (
            await session.scalars(
                select(Job).where(
                    Job.document_id == document.id,
                    Job.type == JobType.PROCESS_DOCUMENT,
                    Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]),
                )
            )
        ).all()
    )
    active_reprocess_jobs = list(
        (
            await session.scalars(
                select(Job).where(
                    Job.document_id == document.id,
                    Job.type == JobType.REPROCESS_DOCUMENT,
                    Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]),
                )
            )
        ).all()
    )
    active_conflict_jobs = list(
        (
            await session.scalars(
                select(Job).where(
                    Job.document_id == document.id,
                    Job.type == JobType.CONFLICT_RESOLUTION,
                    Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]),
                )
            )
        ).all()
    )

    # A document whose processor has never started cannot have written any
    # engine-side records. Delete it inside this request so it is never held up
    # by unrelated long-running ingestion or cleanup work.
    metadata_only = (
        document.status == DocumentStatus.PENDING
        and not document.sag_source_id
        and not active_reprocess_jobs
        and all(
            active_job.status == JobStatus.QUEUED
            and active_job.started_at is None
            and active_job.attempts == 0
            and not _checkpoint_source_id(active_job.payload)
            for active_job in active_jobs
        )
    )
    if metadata_only:
        path = document.storage_path
        target_document_id = document.id
        candidate_job_ids = [candidate.id for candidate in active_jobs]
        if candidate_job_ids:
            fenced_jobs = await session.execute(
                update(Job)
                .where(
                    Job.id.in_(candidate_job_ids),
                    Job.document_id == target_document_id,
                    Job.type == JobType.PROCESS_DOCUMENT,
                    Job.status == JobStatus.QUEUED,
                    Job.started_at.is_(None),
                    Job.attempts == 0,
                )
                .values(status=JobStatus.PAUSED)
                .execution_options(synchronize_session=False)
            )
            if fenced_jobs.rowcount != len(candidate_job_ids):
                # A worker claimed the processor after the optimistic read.
                # Roll back any partial fence and use cooperative deletion.
                await session.rollback()
                completed = await session.scalar(
                    select(Job)
                    .where(
                        Job.source_id == source_record_id,
                        Job.type == JobType.DELETE_DOCUMENT,
                        Job.status == JobStatus.SUCCEEDED,
                        Job.payload["target_document_id"].as_string() == target_document_id,
                    )
                    .order_by(Job.created_at.desc(), Job.id.desc())
                    .limit(1)
                )
                if completed is not None:
                    return completed
                current_source = await session.get(
                    Source,
                    source_record_id,
                    populate_existing=True,
                )
                if current_source is None:
                    raise NotFoundError("Source not found")
                return await delete_document(
                    session,
                    current_source,
                    target_document_id,
                    job_queue=job_queue,
                )
        # Canonical lock order (W35-05): Source (id ASC) before Document/KCR mutations & count refresh.
        await lock_sources_for_update(session, [source.id])
        claimed = await session.execute(
            update(Document)
            .where(
                Document.id == target_document_id,
                Document.status == DocumentStatus.PENDING,
                Document.sag_source_id.is_(None),
            )
            .values(status=DocumentStatus.DELETING, error=None)
            .execution_options(synchronize_session=False)
        )
        if claimed.rowcount != 1:
            await session.rollback()
            completed = await session.scalar(
                select(Job)
                .where(
                    Job.source_id == source_record_id,
                    Job.type == JobType.DELETE_DOCUMENT,
                    Job.status == JobStatus.SUCCEEDED,
                    Job.payload["target_document_id"].as_string() == target_document_id,
                )
                .order_by(Job.created_at.desc(), Job.id.desc())
                .limit(1)
            )
            if completed is not None:
                return completed
            raise ConflictError("Document state has changed, please refresh and retry")
        completed_at = datetime.now(UTC)
        completed = Job(
            type=JobType.DELETE_DOCUMENT,
            source_id=source.id,
            document_id=None,
            status=JobStatus.SUCCEEDED,
            progress=1.0,
            attempts=1,
            payload=set_scheduler(
                {"target_document_id": target_document_id, "cleanup_mode": "metadata_only"},
                priority=DELETE_PRIORITY,
            ),
            started_at=completed_at,
            finished_at=completed_at,
        )
        session.add(completed)
        for cjob in active_conflict_jobs:
            cjob.payload = {**(cjob.payload or {}), "pause_requested": True}
            if cjob.status == JobStatus.QUEUED:
                cjob.status = JobStatus.PAUSED
        from sqlalchemy import delete as sa_delete
        from sqlalchemy import or_ as sa_or

        from sag_api.db.models.conflict_resolution import KnowledgeConflictResolution

        await session.execute(
            sa_delete(KnowledgeConflictResolution).where(
                sa_or(
                    KnowledgeConflictResolution.winner_document_id == target_document_id,
                    KnowledgeConflictResolution.loser_document_id == target_document_id,
                )
            )
        )
        await session.delete(document)
        await session.flush()
        remaining_path_refs = 0
        if path:
            doc_refs = int(
                await session.scalar(
                    select(func.count()).select_from(Document).where(Document.storage_path == path)
                )
                or 0
            )
            snap_refs = int(
                await session.scalar(
                    select(func.count())
                    .select_from(SourceSnapshot)
                    .where(SourceSnapshot.storage_uri == path)
                )
                or 0
            )
            remaining_path_refs = doc_refs + snap_refs
        await _refresh_source_counts(session, source)
        await touch_source_revision(session, source.id)
        await session.commit()
        await session.refresh(completed)
        if path and remaining_path_refs == 0:
            from sag_api.parsing.service import parsed_sidecar_paths

            for candidate in [path, *parsed_sidecar_paths(path)]:
                try:
                    if os.path.exists(candidate):
                        os.remove(candidate)
                except OSError:
                    pass
        return completed

    if existing is None:
        original_status = document.status
        claimed = await session.execute(
            update(Document)
            .where(Document.id == document.id, Document.status == original_status)
            .values(status=DocumentStatus.DELETING, error=None)
            .execution_options(synchronize_session=False)
        )
        if claimed.rowcount != 1:
            await session.rollback()
            existing = await session.scalar(
                select(Job)
                .where(
                    Job.document_id == document_id,
                    Job.type == JobType.DELETE_DOCUMENT,
                    Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]),
                )
                .order_by(Job.created_at.desc(), Job.id.desc())
                .limit(1)
            )
            if existing is None:
                raise ConflictError("Document state has changed, please refresh and retry")
            if job_queue is not None:
                job_queue.begin_source_maintenance(source_record_id, existing.id)
                await _enqueue_persisted_job(job_queue, existing.id)
            return existing
        await session.refresh(document)

    for job in [*active_jobs, *active_conflict_jobs]:
        job.payload = {**(job.payload or {}), "pause_requested": True}
        if job.status == JobStatus.QUEUED:
            job.status = JobStatus.PAUSED
    document.status = DocumentStatus.DELETING
    document.error = None
    if existing is not None:
        await _refresh_source_counts(session, source)
        await session.commit()
        await session.refresh(existing)
        await _notify_revocation_epoch(
            project_id=document.project_id,
            document_id=document.id,
            reason="document_deleting",
        )
        if job_queue is not None:
            job_queue.begin_source_maintenance(source.id, existing.id)
            await _enqueue_persisted_job(job_queue, existing.id)
        return existing

    delete_job = Job(
        type=JobType.DELETE_DOCUMENT,
        source_id=source.id,
        document_id=document.id,
        status=JobStatus.QUEUED,
        payload=set_scheduler(
            {
                "target_document_id": document.id,
                "derived_source_ids": sorted(derived_source_ids),
            },
            priority=DELETE_PRIORITY,
        ),
    )
    session.add(delete_job)
    await _refresh_source_counts(session, source)
    await touch_source_revision(session, source.id)
    await session.commit()
    await session.refresh(delete_job)
    await _notify_revocation_epoch(
        project_id=document.project_id,
        document_id=document.id,
        reason="document_deleting",
    )
    if job_queue is not None:
        job_queue.begin_source_maintenance(source.id, delete_job.id)
        await _enqueue_persisted_job(job_queue, delete_job.id)
    return delete_job


# ============================================================================
# Knowledge Routing RAG: Multi-Tenant Project Document Upload & Versioning
# ============================================================================


_ZIP_OOXML_EXTS = frozenset({".docx", ".pptx", ".xlsx", ".odt", ".ods", ".odp", ".epub"})


def _validate_upload_magic_bytes(ext: str, file_bytes: bytes) -> None:
    """Verify binary file signatures match declared extensions to reject spoofed payloads."""
    head = file_bytes[:32]
    if ext == ".pdf":
        stripped = head.lstrip(b"\xef\xbb\xbf \t\r\n")
        if not stripped.startswith(b"%PDF-"):
            raise ValidationError(
                "Uploaded PDF file header does not match %PDF- signature",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
    elif ext in _ZIP_OOXML_EXTS:
        if not (head.startswith(b"PK\x03\x04") or head.startswith(b"PK\x05\x06")):
            raise ValidationError(
                f"Uploaded {ext} archive header does not match ZIP/OOXML signature",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
    elif ext == ".png":
        if not head.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValidationError(
                "Uploaded PNG file header is invalid",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
    elif ext in {".jpg", ".jpeg"}:
        if not head.startswith(b"\xff\xd8\xff"):
            raise ValidationError(
                "Uploaded JPEG file header is invalid",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
    elif ext == ".webp":
        if len(head) < 12 or not (head.startswith(b"RIFF") and head[8:12] == b"WEBP"):
            raise ValidationError(
                "Uploaded WebP file header is invalid",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )


def _check_upload_file(filename: str, file_bytes: bytes) -> None:
    """Validate file content, size, allowed extensions, and magic-byte signatures."""
    if not file_bytes:
        raise ValidationError("Uploaded file cannot be empty")
    max_size = getattr(settings, "max_upload_size_bytes", 50 * 1024 * 1024)
    if len(file_bytes) > max_size:
        raise ValidationError(f"File size exceeds maximum allowed ({max_size} bytes)")
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    allowed = settings.allowed_upload_exts
    if allowed:
        if ext not in allowed:
            pretty = ", ".join(sorted(e.lstrip(".") for e in allowed))
            raise ValidationError(
                f"Unsupported file extension. Allowed: {pretty}",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
    if ext:
        _validate_upload_magic_bytes(ext, file_bytes)


def _safe_snapshot_extension(original_filename: str) -> str:
    base = os.path.basename(original_filename or "")
    _, ext = os.path.splitext(base)
    cleaned = ext.lower()
    if cleaned and re.fullmatch(r"\.[a-z0-9]{1,16}", cleaned):
        return cleaned
    return ".bin"


def _save_snapshot_file(payload_hash: str, original_filename: str, file_bytes: bytes) -> str:
    """Persist raw file bytes to immutable, content-addressed snapshot storage.

    Storage path format: snapshots/{hash[:2]}/{hash}/{hash[:16]}{ext}
    Uses deterministic hash-derived filenames on disk (never untrusted client basenames)
    to prevent Windows reserved-name/character/path-length failures while preserving immutability.
    """
    safe_ext = _safe_snapshot_extension(original_filename)
    safe_name = f"{payload_hash[:16]}{safe_ext}"
    base_dir = Path(settings.effective_data_dir) / "snapshots" / payload_hash[:2] / payload_hash
    base_dir.mkdir(parents=True, exist_ok=True)
    target_path = base_dir / safe_name

    if target_path.exists() and target_path.stat().st_size == len(file_bytes):
        return str(target_path.resolve())

    tmp_path = base_dir / f".tmp_{uuid.uuid4().hex}"
    tmp_path.write_bytes(file_bytes)
    tmp_path.replace(target_path)
    return str(target_path.resolve())


async def _ensure_project_source_mapping(
    session: AsyncSession,
    *,
    source_id: str,
    tenant_id: str,
    project_id: str,
) -> None:
    if not tenant_id or not tenant_id.strip() or not project_id or not project_id.strip():
        return
    mapping_stmt = (
        select(SourceProjectMapping)
        .where(
            SourceProjectMapping.source_id == source_id,
            SourceProjectMapping.state.in_(("PENDING", "CONFIRMED")),
        )
        .limit(1)
    )
    mapping = (await session.execute(mapping_stmt)).scalar_one_or_none()
    now_utc = datetime.now(UTC)
    if mapping is None:
        try:
            async with session.begin_nested():
                session.add(
                    SourceProjectMapping(
                        source_id=source_id,
                        organization_id=tenant_id,
                        project_id=project_id,
                        state="CONFIRMED",
                        mapping_version=1,
                        confirmed_at=now_utc,
                        confirmed_by="system_project_auto_provision",
                        approval_ref=f"auto_project_{project_id}",
                    )
                )
                await session.flush()
        except IntegrityError:
            pass
    elif mapping.state == "PENDING":
        mapping.state = "CONFIRMED"
        mapping.confirmed_at = mapping.confirmed_at or now_utc
        mapping.confirmed_by = mapping.confirmed_by or "system_project_auto_provision"
        mapping.approval_ref = mapping.approval_ref or f"auto_project_{project_id}"
        await session.flush()


async def get_or_create_project_source(
    session: AsyncSession,
    tenant_id: str,
    project_id: str,
) -> Source:
    """Ánh xạ (tenant_id, project_id) thành Source để ingestion worker sử dụng."""
    hash_digest = hashlib.sha256(f"{tenant_id}:{project_id}".encode()).hexdigest()[:32]
    config_id = f"tp_{hash_digest}"
    stmt = select(Source).where(Source.sag_source_config_id == config_id).limit(1)
    source = (await session.execute(stmt)).scalar_one_or_none()
    if source is not None:
        await _ensure_project_source_mapping(
            session, source_id=source.id, tenant_id=tenant_id, project_id=project_id
        )
        return source

    source = Source(
        name=f"Project {project_id}",
        description=f"Auto-provisioned source for project {project_id} (tenant {tenant_id})",
        source_type=SourceType.DOCUMENT,
        connector_kind=ConnectorKind.FILE_UPLOAD,
        sag_source_config_id=config_id,
        config={
            "is_project_source": True,
            "tenant_id": tenant_id,
            "project_id": project_id,
        },
    )
    try:
        async with session.begin_nested():
            session.add(source)
            await session.flush()
    except IntegrityError:
        source = (await session.execute(stmt)).scalar_one_or_none()
        if source is None:
            raise
    await _ensure_project_source_mapping(
        session, source_id=source.id, tenant_id=tenant_id, project_id=project_id
    )
    return source


_LOGICAL_SOURCE_ID_MAX_LEN = 512


def compact_logical_source_id(value: str, *, max_length: int = _LOGICAL_SOURCE_ID_MAX_LEN) -> str:
    """Bound logical_source_id deterministically within VARCHAR(512) without losing uniqueness."""
    cleaned = (value or "").strip()
    if len(cleaned) <= max_length:
        return cleaned
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
    prefix_len = max(1, max_length - len(digest) - 1)
    return f"{cleaned[:prefix_len]}:{digest}"


async def sync_typed_entity_links_for_source(
    session: AsyncSession,
    *,
    tenant_id: str,
    project_id: str,
    security_partition_id: str,
    source_kind: str,
    source_ref_id: str,
    links: Sequence[Mapping[str, Any]],
) -> int:
    """Idempotently replace outgoing TypedEntityLink rows for one scoped source."""
    from sqlalchemy import delete as sa_delete

    from sag_api.db.models.knowledge import TypedEntityLink

    src_kind = str(source_kind or "").strip().upper()
    src_ref = str(source_ref_id or "").strip()
    if not src_kind or not src_ref or len(src_ref) > 128:
        return 0

    await session.execute(
        sa_delete(TypedEntityLink).where(
            TypedEntityLink.tenant_id == tenant_id,
            TypedEntityLink.project_id == project_id,
            TypedEntityLink.security_partition_id == security_partition_id,
            TypedEntityLink.source_kind == src_kind,
            TypedEntityLink.source_ref_id == src_ref,
        )
    )

    now_utc = datetime.now(UTC)
    dedup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for raw in links:
        t_kind = str(raw.get("target_kind") or "").strip().upper()
        t_ref = str(raw.get("target_ref_id") or "").strip()
        e_type = str(raw.get("edge_type") or "").strip().upper()
        if not t_kind or not t_ref or not e_type or len(t_ref) > 128:
            continue
        if t_kind == src_kind and t_ref == src_ref:
            continue
        raw_w = raw.get("weight")
        w_val = float(raw_w) if raw_w is not None and not isinstance(raw_w, bool) else 1.0
        if not (0.0 < w_val <= 10.0):
            w_val = 1.0
        occ = raw.get("occurred_at")
        occ_dt: datetime | None = None
        if isinstance(occ, datetime):
            occ_dt = _as_utc_dt(occ)
        elif isinstance(occ, str) and occ.strip():
            raw_iso = occ.strip()
            iso = f"{raw_iso[:-1]}+00:00" if raw_iso.endswith(("Z", "z")) else raw_iso
            try:
                occ_dt = _as_utc_dt(datetime.fromisoformat(iso))
            except ValueError:
                occ_dt = None
        dedup[(t_kind, t_ref, e_type)] = {
            "weight": w_val,
            "occurred_at": occ_dt,
        }

    inserted = 0
    for (t_kind, t_ref, e_type), meta in sorted(dedup.items()):
        session.add(
            TypedEntityLink(
                id=str(uuid.uuid4()),
                tenant_id=tenant_id,
                project_id=project_id,
                security_partition_id=security_partition_id,
                source_kind=src_kind,
                source_ref_id=src_ref,
                target_kind=t_kind,
                target_ref_id=t_ref,
                edge_type=e_type,
                weight=meta["weight"],
                occurred_at=meta["occurred_at"],
                valid_from=now_utc,
                valid_to=_MAX_VALID_TO,
                metadata_json={},
                created_at=now_utc,
            )
        )
        inserted += 1
    await session.flush()
    return inserted


async def handle_document_upload(
    session: AsyncSession,
    *,
    tenant_id: str,
    project_id: str,
    owner_id: str,
    security_partition_id: str,
    client_token: str,
    file_bytes: bytes,
    original_filename: str,
    content_type: str = "application/octet-stream",
    content_hash: str | None = None,
    logical_source_id: str | None = None,
    source_published_at: datetime | None = None,
    authority_tier: int | str | None = None,
    effective_from: datetime | None = None,
    scope_tags: list[str] | None = None,
    knowledge_eligible: bool | None = None,
    typed_links: Sequence[Mapping[str, Any]] | None = None,
    research_task_id: str | None = None,
    job_queue: JobQueue | None = None,
    source_id: str | None = None,
    engine_manager: Any | None = None,
    qdrant_client: Any | None = None,
) -> DocumentUploadResponse:
    """Process an upload request with strict ACL partition, idempotency, and versioning.

    Handles concurrent retries with race-condition recovery.
    """
    if not security_partition_id or not security_partition_id.strip():
        raise ValidationError(
            "X-Continuum-Security-Partition header is required to enforce data isolation"
        )
    if not client_token or not client_token.strip():
        raise ValidationError("Idempotency-Key header is required for upload")

    _check_upload_file(original_filename, file_bytes)
    norm_knowledge_eligible = _validate_knowledge_eligible_input(
        knowledge_eligible, allow_none=True
    )
    norm_authority_tier, norm_effective_from, norm_scope_tags, norm_source_published_at = (
        _validate_version_metadata(
            authority_tier=authority_tier,
            effective_from=effective_from,
            scope_tags=scope_tags,
            source_published_at=source_published_at,
        )
    )

    payload_hash = compute_payload_hash(file_bytes)
    idempotency_key = normalize_idempotency_key(client_token)
    logical_id = compact_logical_source_id(logical_source_id or original_filename)
    resolved_knowledge_eligible = derive_knowledge_eligible(
        requested=norm_knowledge_eligible,
        authority_tier=norm_authority_tier,
        scope_tags=norm_scope_tags,
        status="RECEIVED",
        search_status="PENDING",
        is_active=True,
        logical_source_id=logical_id,
        fail_closed_when_unknown=True,
    )

    # Step 1: Pre-allocation lookup by (tenant_id, project_id, idempotency_key)
    existing_run = await _find_upload_run(
        session, tenant_id=tenant_id, project_id=project_id, idempotency_key=idempotency_key
    )

    if existing_run:
        # Check payload match
        if existing_run.payload_hash != payload_hash:
            raise ConflictError(
                f"Idempotency key is already bound to a different file payload hash. "
                f"Reusing an idempotency key across different file contents is forbidden. "
                f"(incoming={payload_hash}, existing={existing_run.payload_hash})",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
                code="IDEMPOTENCY_PAYLOAD_MISMATCH",
                retryable=False,
            )
        doc_ver = await session.get(DocumentVersion, existing_run.document_version_id)
        if doc_ver:
            bound_partition = (doc_ver.metadata_json or {}).get("security_partition_id")
            if bound_partition != security_partition_id:
                raise ConflictError(
                    "Idempotency key is already bound to a different security partition",
                    layer=ErrorLayer.CLIENT,
                    stage=ErrorStage.UPLOAD,
                    code="IDEMPOTENCY_PARTITION_MISMATCH",
                    retryable=False,
                )
            bound_doc = await session.get(Document, doc_ver.document_id)
            if bound_doc and bound_doc.logical_source_id != logical_id:
                raise ConflictError(
                    f"Idempotency key is already bound to logical source '{bound_doc.logical_source_id}'. "
                    f"Reusing an idempotency key across different logical sources is forbidden "
                    f"(incoming='{logical_id}', existing='{bound_doc.logical_source_id}')",
                    layer=ErrorLayer.CLIENT,
                    stage=ErrorStage.UPLOAD,
                    code="IDEMPOTENCY_IDENTITY_MISMATCH",
                    retryable=False,
                )
            is_revoked_replay = (
                doc_ver.status == "REVOKED"
                or doc_ver.search_status == "REVOKED"
                or (bound_doc is not None and not bound_doc.is_active)
            )
        else:
            is_revoked_replay = False
        if is_revoked_replay:
            idempotency_key = normalize_idempotency_key(
                f"{client_token}:revoked_resync:{uuid.uuid4().hex}"
            )
        else:
            return DocumentUploadResponse(
                document_id=doc_ver.document_id if doc_ver else "",
                version_no=doc_ver.version_no if doc_ver else 1,
                version_id=existing_run.document_version_id,
                run_id=existing_run.id,
                file_hash=payload_hash,
                status=doc_ver.status if doc_ver else "RECEIVED",
                search_status=doc_ver.search_status if doc_ver else "PENDING",
                knowledge_status=doc_ver.knowledge_status if doc_ver else "NOT_STARTED",
                is_duplicate=True,
            )

    explicit_source_id = source_id
    if not source_id:
        proj_source = await get_or_create_project_source(session, tenant_id, project_id)
        source_id = proj_source.id

    # Step 3: Attempt creation in transaction with canonical lock order (Source -> Document -> Version)
    # and bounded jittered retry on race conditions / transient PostgreSQL 40P01 deadlocks.
    max_retries = _DEADLOCK_MAX_RETRIES
    duplicate_response: DocumentUploadResponse | None = None
    duplicate_metadata_updated = False
    duplicate_eligibility_revoked = False
    duplicate_eligibility_reapproved = False
    duplicate_sync_doc: Document | None = None
    duplicate_sync_ver: DocumentVersion | None = None
    duplicate_versions_to_sync: list[dict[str, Any]] = []
    duplicate_conflict_job_id: str | None = None
    for attempt in range(max_retries):
        try:
            if not source_id:
                proj_source = await get_or_create_project_source(session, tenant_id, project_id)
                source_id = proj_source.id
            async with session.begin_nested():
                # Canonical Stage-1 lock: Source (id ASC) BEFORE locking/inserting Document or updating Source.
                if source_id:
                    await lock_sources_for_update(session, [source_id])
                # Canonical Stage-2 lock: Check or create logical document with row lock ordered by id.
                doc_stmt = (
                    select(Document)
                    .where(
                        Document.tenant_id == tenant_id,
                        Document.project_id == project_id,
                        Document.logical_source_id == logical_id,
                    )
                    .order_by(Document.id.asc())
                    .with_for_update()
                )
                doc = (await session.execute(doc_stmt)).scalar_one_or_none()

                now_utc = datetime.now(UTC)
                is_new_doc = False
                if not doc:
                    is_new_doc = True
                    storage_path = _save_snapshot_file(payload_hash, original_filename, file_bytes)
                    doc_id = generate_doc_id(tenant_id, project_id, logical_id)
                    doc = Document(
                        id=doc_id,
                        tenant_id=tenant_id,
                        project_id=project_id,
                        owner_id=owner_id,
                        logical_source_id=logical_id,
                        source_id=source_id,
                        filename=original_filename,
                        content_type=content_type,
                        size_bytes=len(file_bytes),
                        storage_path=storage_path,
                        status=DocumentStatus.PENDING,
                    )
                    session.add(doc)
                    await session.flush()
                    version_no = 1
                    supersedes_id = None
                else:
                    # Find latest version for this document under row lock
                    v_stmt = (
                        select(DocumentVersion)
                        .where(DocumentVersion.document_id == doc.id)
                        .order_by(DocumentVersion.version_no.desc())
                        .limit(1)
                        .with_for_update()
                    )
                    latest_ver = (await session.execute(v_stmt)).scalar_one_or_none()
                    if latest_ver is None or (
                        (latest_ver.metadata_json or {}).get("security_partition_id") != security_partition_id
                    ):
                        raise ConflictError(
                            "Logical document already belongs to a different security partition",
                            layer=ErrorLayer.CLIENT,
                            stage=ErrorStage.UPLOAD,
                            code="DOCUMENT_PARTITION_MISMATCH",
                            retryable=False,
                        )
                    is_latest_failed = (
                        latest_ver.status == "FAILED"
                        or latest_ver.search_status in ("FAILED", "INDEX_FAILED")
                        or doc.status == DocumentStatus.FAILED
                    )
                    if (
                        latest_ver
                        and latest_ver.file_hash == payload_hash
                        and latest_ver.status != "REVOKED"
                        and not is_latest_failed
                        and doc.is_active
                    ):
                        # Exact duplicate: Cùng hash + cùng source identity
                        # Duplicate policy: Do NOT parse again or schedule pipeline!
                        # Apply explicitly supplied metadata changes cleanly if any differ.
                        tier_changed = (
                            norm_authority_tier is not None
                            and latest_ver.authority_tier != norm_authority_tier
                        )
                        eff_changed = (
                            norm_effective_from is not None
                            and _as_utc_dt(latest_ver.effective_from) != norm_effective_from
                        )
                        pub_changed = (
                            norm_source_published_at is not None
                            and _as_utc_dt(latest_ver.source_published_at) != norm_source_published_at
                        )
                        existing_tags = (
                            list(latest_ver.scope_tags_json)
                            if latest_ver.scope_tags_json is not None
                            else None
                        )
                        tags_changed = norm_scope_tags is not None and existing_tags != norm_scope_tags
                        dup_authority_tier = (
                            norm_authority_tier if tier_changed else latest_ver.authority_tier
                        )
                        dup_scope_tags = norm_scope_tags if tags_changed else existing_tags
                        dup_requested_eligible = (
                            norm_knowledge_eligible
                            if norm_knowledge_eligible is not None
                            else bool(latest_ver.knowledge_eligible)
                        )
                        dup_knowledge_eligible = derive_knowledge_eligible(
                            requested=dup_requested_eligible,
                            authority_tier=dup_authority_tier,
                            scope_tags=dup_scope_tags,
                            status=latest_ver.status,
                            search_status=latest_ver.search_status,
                            is_active=doc.is_active,
                            logical_source_id=doc.logical_source_id,
                            fail_closed_when_unknown=True,
                        )
                        eligible_changed = dup_knowledge_eligible != bool(
                            latest_ver.knowledge_eligible
                        )
                        desired_dup_provenance = (
                            ("explicit_true" if dup_knowledge_eligible else "explicit_false")
                            if norm_knowledge_eligible is not None
                            else None
                        )
                        current_dup_provenance = str(
                            (latest_ver.metadata_json or {}).get("knowledge_eligible_source") or ""
                        ).strip().lower()
                        provenance_changed = (
                            desired_dup_provenance is not None
                            and desired_dup_provenance != current_dup_provenance
                        )

                        if (
                            tier_changed
                            or eff_changed
                            or pub_changed
                            or tags_changed
                            or eligible_changed
                            or provenance_changed
                        ):
                            old_valid_from = _as_utc_dt(latest_ver.valid_from)
                            old_valid_to = _as_utc_dt(latest_ver.valid_to)
                            old_supersedes_id = latest_ver.supersedes_id
                            old_eligible = bool(latest_ver.knowledge_eligible)
                            if tier_changed:
                                latest_ver.authority_tier = norm_authority_tier
                            if eff_changed:
                                latest_ver.effective_from = norm_effective_from
                            if pub_changed:
                                latest_ver.source_published_at = norm_source_published_at
                            if tags_changed:
                                latest_ver.scope_tags_json = norm_scope_tags
                            if eligible_changed:
                                latest_ver.knowledge_eligible = dup_knowledge_eligible
                                if old_eligible and not dup_knowledge_eligible:
                                    duplicate_eligibility_revoked = True
                                elif not old_eligible and dup_knowledge_eligible:
                                    duplicate_eligibility_reapproved = True
                            if desired_dup_provenance is not None:
                                latest_ver.metadata_json = {
                                    **(latest_ver.metadata_json or {}),
                                    "knowledge_eligible_source": desired_dup_provenance,
                                }
                            session.add(latest_ver)

                            is_ready = latest_ver.search_status in ("SEARCH_READY", "READY")
                            if (eff_changed or pub_changed) and is_ready:
                                duplicate_versions_to_sync = (
                                    await _recompute_document_temporal_intervals(
                                        session,
                                        target_ver=latest_ver,
                                        document_id=doc.id,
                                        old_valid_from=old_valid_from,
                                        old_valid_to=old_valid_to,
                                        old_supersedes_id=old_supersedes_id,
                                    )
                                )
                            elif is_ready:
                                from sag_api.services.search_index_service import (
                                    build_mutated_version_entries,
                                )

                                duplicate_versions_to_sync = build_mutated_version_entries(
                                    [latest_ver]
                                )

                            if doc.source_id:
                                await touch_source_revision(session, doc.source_id)
                            if is_ready:
                                from sag_api.services.knowledge_conflict_service import (
                                    enqueue_conflict_resolution_job,
                                    has_active_cross_document_peer,
                                    reevaluate_resolutions_after_metadata_update,
                                )

                                dup_reeval = await reevaluate_resolutions_after_metadata_update(
                                    session,
                                    updated_version=latest_ver,
                                    temporal_changed=(eff_changed or pub_changed),
                                    authority_changed=tier_changed,
                                )
                                if (
                                    settings.conflict_resolution_job_enabled
                                    and bool(latest_ver.knowledge_eligible)
                                    and (
                                        dup_reeval["needs_revalidation"] > 0
                                        or await has_active_cross_document_peer(
                                            session,
                                            tenant_id=tenant_id,
                                            project_id=project_id,
                                            security_partition_id=security_partition_id,
                                            exclude_document_id=doc.id,
                                        )
                                    )
                                ):
                                    dup_cjob = await enqueue_conflict_resolution_job(
                                        session,
                                        tenant_id=tenant_id,
                                        project_id=project_id,
                                        source_id=doc.source_id,
                                        document_id=doc.id,
                                        document_version_id=latest_ver.id,
                                        security_partition_id=security_partition_id,
                                        reason="metadata_updated",
                                    )
                                    duplicate_conflict_job_id = dup_cjob.id if dup_cjob is not None else None
                            duplicate_metadata_updated = True
                            duplicate_sync_doc = doc
                            duplicate_sync_ver = latest_ver

                        run_stmt = (
                            select(IngestionRun)
                            .where(IngestionRun.document_version_id == latest_ver.id)
                            .order_by(IngestionRun.created_at.desc())
                            .limit(1)
                        )
                        existing_run = (await session.execute(run_stmt)).scalar_one_or_none()
                        if existing_run is None:
                            existing_run = IngestionRun(
                                id=str(uuid.uuid4()),
                                tenant_id=tenant_id,
                                project_id=project_id,
                                document_version_id=latest_ver.id,
                                idempotency_key=idempotency_key,
                                payload_hash=payload_hash,
                                content_hash=content_hash or payload_hash,
                                current_stage="DUPLICATE",
                                status="SUCCEEDED",
                                completed_at=now_utc,
                            )
                            session.add(existing_run)
                        else:
                            session.add(
                                UploadIdempotencyKey(
                                    tenant_id=tenant_id,
                                    project_id=project_id,
                                    idempotency_key=idempotency_key,
                                    run_id=existing_run.id,
                                )
                            )
                        if typed_links is not None:
                            link_src_kind = "LOGICAL_SOURCE" if len(logical_id) <= 128 else "DOCUMENT_VERSION"
                            link_src_ref = logical_id if len(logical_id) <= 128 else latest_ver.id
                            await sync_typed_entity_links_for_source(
                                session,
                                tenant_id=tenant_id,
                                project_id=project_id,
                                security_partition_id=security_partition_id,
                                source_kind=link_src_kind,
                                source_ref_id=link_src_ref,
                                links=typed_links,
                            )
                        await session.flush()
                        duplicate_response = DocumentUploadResponse(
                            document_id=doc.id,
                            version_no=latest_ver.version_no,
                            version_id=latest_ver.id,
                            run_id=existing_run.id,
                            file_hash=payload_hash,
                            status=latest_ver.status,
                            search_status=latest_ver.search_status,
                            knowledge_status=latest_ver.knowledge_status,
                            is_duplicate=True,
                        )
                        break
                    elif latest_ver:
                        # Keep latest_ver.valid_to open until replacement version commits SEARCH_READY
                        # via resolve_temporal_supersedes; failed retries must not hide active predecessors.
                        version_no = latest_ver.version_no + 1
                        supersedes_id = latest_ver.id if not is_latest_failed else latest_ver.supersedes_id
                    else:
                        version_no = 1
                        supersedes_id = None
                    storage_path = await asyncio.to_thread(
                        _save_snapshot_file, payload_hash, original_filename, file_bytes
                    )
                    is_live_replacement = (
                        latest_ver is not None
                        and doc.status == DocumentStatus.READY
                        and doc.is_active is True
                    )
                    if not is_live_replacement:
                        # Only initialize live Document metadata when no READY predecessor is serving traffic.
                        # For v2+ replacements over READY v1, keep Document pointing at v1 until INDEX_SEARCH commits.
                        doc.storage_path = storage_path
                        doc.is_active = True
                        doc.status = DocumentStatus.PENDING
                        doc.progress = 0
                        doc.filename = original_filename
                        doc.content_type = content_type
                        doc.size_bytes = len(file_bytes)
                        doc.error = None
                        doc.error_layer = None
                        doc.error_stage = None
                    if source_id and not doc.source_id:
                        doc.source_id = source_id

                version_id = generate_version_id(doc.id, version_no)

                existing_ver = await session.get(DocumentVersion, version_id)
                if not existing_ver:
                    version_meta: dict[str, Any] = {
                        "security_partition_id": security_partition_id,
                        "knowledge_eligible_source": (
                            "explicit_true"
                            if norm_knowledge_eligible is True
                            else "explicit_false"
                            if norm_knowledge_eligible is False
                            else "derived"
                        ),
                        "staged_document": {
                            "storage_path": storage_path,
                            "filename": original_filename,
                            "content_type": content_type,
                            "size_bytes": len(file_bytes),
                        },
                    }
                    doc_version = DocumentVersion(
                        id=version_id,
                        document_id=doc.id,
                        version_no=version_no,
                        file_hash=payload_hash,
                        supersedes_id=supersedes_id,
                        source_published_at=norm_source_published_at,
                        valid_from=now_utc,
                        valid_to=_MAX_VALID_TO,
                        status="RECEIVED",
                        search_status="PENDING",
                        knowledge_status="NOT_STARTED",
                        authority_tier=norm_authority_tier,
                        effective_from=norm_effective_from,
                        scope_tags_json=norm_scope_tags,
                        knowledge_eligible=resolved_knowledge_eligible,
                        metadata_json=version_meta,
                    )
                    session.add(doc_version)
                    await session.flush()

                    snapshot = SourceSnapshot(
                        id=str(uuid.uuid4()),
                        document_version_id=version_id,
                        storage_uri=storage_path,
                        original_filename=original_filename,
                        mime_type=content_type,
                        byte_size=len(file_bytes),
                        checksum_sha256=payload_hash,
                    )
                    session.add(snapshot)
                else:
                    if existing_ver.file_hash != payload_hash:
                        raise ConflictError(
                            "Document version already exists with a different content hash",
                            layer=ErrorLayer.CLIENT,
                            stage=ErrorStage.UPLOAD,
                            code="VERSION_HASH_MISMATCH",
                            retryable=False,
                        )
                    if (existing_ver.metadata_json or {}).get("security_partition_id") != security_partition_id:
                        raise ConflictError(
                            "Document version already belongs to a different security partition",
                            layer=ErrorLayer.CLIENT,
                            stage=ErrorStage.UPLOAD,
                            code="DOCUMENT_PARTITION_MISMATCH",
                            retryable=False,
                        )
                    doc_version = existing_ver

                run_id = str(uuid.uuid4())
                initial_status = "QUEUED" if job_queue is not None else "PENDING_DISPATCH"
                run = IngestionRun(
                    id=run_id,
                    tenant_id=tenant_id,
                    project_id=project_id,
                    document_version_id=doc_version.id,
                    idempotency_key=idempotency_key,
                    payload_hash=payload_hash,
                    content_hash=content_hash or payload_hash,
                    research_task_id=research_task_id,
                    current_stage="RECEIVE",
                    status=initial_status,
                )
                session.add(run)

                stage_run = StageRun(
                    id=str(uuid.uuid4()),
                    run_id=run_id,
                    stage="receive",
                    status="SUCCESS",
                    duration_ms=10.0,
                    metrics_json={"byte_size": len(file_bytes)},
                )
                session.add(stage_run)

                # Create durable Job record for background processing with immutable snapshot storage_path
                job = Job(
                    type=JobType.PROCESS_DOCUMENT,
                    source_id=doc.source_id,
                    document_id=doc.id,
                    status=JobStatus.QUEUED,
                    payload={
                        "run_id": run_id,
                        "document_version_id": doc_version.id,
                        "project_id": project_id,
                        "tenant_id": tenant_id,
                        "storage_path": storage_path,
                    },
                )
                session.add(job)

                if source_id and is_new_doc:
                    await session.execute(
                        update(Source)
                        .where(Source.id == source_id)
                        .values(document_count=Source.document_count + 1)
                    )
                    await touch_source_revision(session, source_id)

                if typed_links is not None:
                    link_src_kind = "LOGICAL_SOURCE" if len(logical_id) <= 128 else "DOCUMENT_VERSION"
                    link_src_ref = logical_id if len(logical_id) <= 128 else doc_version.id
                    await sync_typed_entity_links_for_source(
                        session,
                        tenant_id=tenant_id,
                        project_id=project_id,
                        security_partition_id=security_partition_id,
                        source_kind=link_src_kind,
                        source_ref_id=link_src_ref,
                        links=typed_links,
                    )

                await session.flush()
                break
        except IntegrityError:
            # Race condition recovery: concurrent insert with same (tenant_id, project_id, idempotency_key)
            existing = await _find_upload_run(
                session, tenant_id=tenant_id, project_id=project_id, idempotency_key=idempotency_key
            )
            if existing:
                if existing.payload_hash != payload_hash:
                    raise ConflictError(
                        f"Idempotency key is already bound to a different file payload hash. "
                        f"Reusing an idempotency key across different file contents is forbidden. "
                        f"(incoming={payload_hash}, existing={existing.payload_hash})",
                        layer=ErrorLayer.CLIENT,
                        stage=ErrorStage.UPLOAD,
                        code="IDEMPOTENCY_PAYLOAD_MISMATCH",
                        retryable=False,
                    ) from None
                doc_ver = await session.get(DocumentVersion, existing.document_version_id)
                if doc_ver:
                    if (doc_ver.metadata_json or {}).get("security_partition_id") != security_partition_id:
                        raise ConflictError(
                            "Idempotency key is already bound to a different security partition",
                            layer=ErrorLayer.CLIENT,
                            stage=ErrorStage.UPLOAD,
                            code="IDEMPOTENCY_PARTITION_MISMATCH",
                            retryable=False,
                        ) from None
                    bound_doc = await session.get(Document, doc_ver.document_id)
                    if bound_doc and bound_doc.logical_source_id != logical_id:
                        raise ConflictError(
                            f"Idempotency key is already bound to logical source '{bound_doc.logical_source_id}'. "
                            f"Reusing an idempotency key across different logical sources is forbidden "
                            f"(incoming='{logical_id}', existing='{bound_doc.logical_source_id}')",
                            layer=ErrorLayer.CLIENT,
                            stage=ErrorStage.UPLOAD,
                            code="IDEMPOTENCY_IDENTITY_MISMATCH",
                            retryable=False,
                        ) from None
                return DocumentUploadResponse(
                    document_id=doc_ver.document_id if doc_ver else "",
                    version_no=doc_ver.version_no if doc_ver else 1,
                    version_id=existing.document_version_id,
                    run_id=existing.id,
                    file_hash=payload_hash,
                    status=doc_ver.status if doc_ver else "RECEIVED",
                    search_status=doc_ver.search_status if doc_ver else "PENDING",
                    knowledge_status=doc_ver.knowledge_status if doc_ver else "NOT_STARTED",
                    is_duplicate=True,
                )
            if attempt == max_retries - 1:
                raise
        except Exception as exc:
            if not is_pg_deadlock_error(exc) or attempt == max_retries - 1:
                raise
            await session.rollback()
            if not explicit_source_id:
                source_id = None
            backoff_s = deadlock_retry_backoff_seconds(attempt)
            log.warning(
                "PostgreSQL deadlock (40P01) during handle_document_upload logical_id=%s source=%s "
                "attempt=%d/%d; retrying in %.3fs",
                logical_id,
                source_id or explicit_source_id,
                attempt + 1,
                max_retries,
                backoff_s,
            )
            await asyncio.sleep(backoff_s)

    await session.commit()

    if duplicate_response is not None:
        if duplicate_metadata_updated:
            from sag_api.api.v1.universe import clear_universe_caches

            clear_universe_caches(project_id)
            if duplicate_eligibility_revoked and duplicate_sync_doc and duplicate_sync_ver:
                await _notify_revocation_epoch(
                    project_id=project_id,
                    version_ids=[str(duplicate_sync_ver.id)],
                    document_id=duplicate_sync_doc.id,
                    reason="eligibility_revoked",
                )
            elif duplicate_eligibility_reapproved and duplicate_sync_doc and duplicate_sync_ver:
                await _notify_revocation_reapproved(
                    project_id=project_id,
                    version_ids=[str(duplicate_sync_ver.id)],
                    document_id=duplicate_sync_doc.id,
                    reason="eligibility_reapproved",
                )
            if duplicate_versions_to_sync and duplicate_sync_doc and duplicate_sync_ver:
                await _sync_temporal_payloads_with_reconcile(
                    session,
                    project_id=project_id,
                    doc=duplicate_sync_doc,
                    target_ver=duplicate_sync_ver,
                    versions_to_sync=duplicate_versions_to_sync,
                    qdrant_client=qdrant_client,
                    engine_manager=engine_manager,
                    job_queue=job_queue,
                )
            if duplicate_conflict_job_id and job_queue is not None:
                try:
                    await _enqueue_persisted_job(job_queue, duplicate_conflict_job_id)
                except Exception as exc:  # noqa: BLE001
                    log.warning(
                        "Failed to enqueue conflict job %s after duplicate upload metadata update: %s",
                        duplicate_conflict_job_id,
                        sanitize_error_message(exc),
                    )
        return duplicate_response

    # Durable enqueue after transaction commit
    if job_queue is not None:
        try:
            await _enqueue_persisted_job(job_queue, job.id)
        except Exception as exc:
            log.warning("Failed to enqueue job %s to queue: %s", job.id, exc)

    return DocumentUploadResponse(
        document_id=doc.id,
        version_no=doc_version.version_no,
        version_id=doc_version.id,
        run_id=run.id,
        file_hash=payload_hash,
        status=doc_version.status,
        search_status=doc_version.search_status,
        knowledge_status=doc_version.knowledge_status,
        is_duplicate=False,
    )


async def get_document_version_status(
    session: AsyncSession,
    *,
    project_id: str,
    document_id: str,
    version_no: int,
    principal: VerifiedPrincipal | None = None,
) -> DocumentVersionStatusResponse:
    """Retrieve fine-grained readiness and stage execution progress for a document version."""
    stmt = (
        select(DocumentVersion, Document)
        .join(Document, Document.id == DocumentVersion.document_id)
        .where(
            Document.project_id == project_id,
            DocumentVersion.document_id == document_id,
            DocumentVersion.version_no == version_no,
        )
    )
    result = (await session.execute(stmt)).first()
    if not result:
        raise NotFoundError(
            f"Document version {document_id}/v{version_no} not found in project {project_id}"
        )
    doc_ver, doc = result

    # Kiểm tra ủy quyền tenant và security partition (Fail-closed)
    if principal is not None:
        if not principal.is_service:
            if doc.tenant_id != principal.tenant_id:
                raise ForbiddenError(
                    f"Principal '{principal.user_id}' belongs to tenant '{principal.tenant_id}' "
                    f"but document belongs to tenant '{doc.tenant_id}'"
                )
            partition = (doc_ver.metadata_json or {}).get("security_partition_id")
            if not partition or not principal.has_partition_access(partition):
                raise ForbiddenError(
                    f"Principal '{principal.user_id}' is not authorized to access security partition "
                    f"'{partition or 'NONE'}'"
                )

    run_stmt = (
        select(IngestionRun)
        .where(IngestionRun.document_version_id == doc_ver.id)
        .order_by(IngestionRun.created_at.desc())
        .limit(1)
    )
    latest_run = (await session.execute(run_stmt)).scalar_one_or_none()

    stage_progress: dict[str, StageProgressItem] = {}
    err_info = None
    current_stage = "UNKNOWN"

    if latest_run:
        current_stage = latest_run.current_stage
        sr_stmt = (
            select(StageRun)
            .where(StageRun.run_id == latest_run.id)
            .order_by(StageRun.created_at.asc())
        )
        stages = (await session.execute(sr_stmt)).scalars().all()
        for s in stages:
            stage_progress[s.stage] = StageProgressItem(
                status=s.status, duration_ms=s.duration_ms
            )
        if latest_run.error_code or latest_run.error_message:
            code = latest_run.error_code or (
                f"{latest_run.error_layer or 'API'}_{latest_run.error_stage or 'INGEST'}_FAILED"
            )
            err_info = {
                "layer": latest_run.error_layer or "API",
                "stage": latest_run.error_stage or "INGEST",
                "code": code,
                "message": latest_run.error_message,
            }

    doc_status_str = doc.status.value if hasattr(doc.status, "value") else str(doc.status)
    is_reprocessing = (
        doc.status in (DocumentStatus.PENDING, DocumentStatus.LOADING, DocumentStatus.EXTRACTING)
        and latest_run is not None
        and latest_run.status == "SUCCEEDED"
    )
    raw_progress = int(doc.progress or 0)
    if doc.status == DocumentStatus.READY:
        computed_progress = 100
    elif (
        raw_progress == 0
        and doc.status in (DocumentStatus.PENDING, DocumentStatus.LOADING)
        and not is_reprocessing
        and latest_run is not None
        and latest_run.status in ("QUEUED", "PENDING_DISPATCH", "RUNNING")
    ):
        computed_progress = 5
    else:
        computed_progress = raw_progress
    if err_info is None and doc.error:
        err_info = {
            "layer": doc.error_layer or "API",
            "stage": doc.error_stage or "INGEST",
            "code": f"{doc.error_layer or 'API'}_{doc.error_stage or 'INGEST'}_FAILED",
            "message": doc.error,
        }
    effective_status = doc_ver.status
    effective_search_status = doc_ver.search_status
    effective_knowledge_status = doc_ver.knowledge_status
    effective_search_ready = (
        doc_ver.search_status == "SEARCH_READY" and doc_ver.search_ready_at is not None
    )
    if is_reprocessing:
        current_stage = "RECEIVE"
        effective_status = "RECEIVED"
        effective_search_status = "PENDING"
        effective_knowledge_status = "NOT_STARTED"
        effective_search_ready = False
        stage_progress = {}
    if doc.status in (DocumentStatus.PAUSED, DocumentStatus.PAUSING) and current_stage not in (
        "PAUSED",
        "PAUSING",
    ):
        current_stage = "PAUSED" if doc.status == DocumentStatus.PAUSED else "PAUSING"

    version_unit_count = int(
        (
            await session.scalar(
                select(func.count(SearchUnit.id)).where(
                    SearchUnit.document_version_id == doc_ver.id
                )
            )
        )
        or 0
    )
    resolved_chunk_count = (
        version_unit_count
        if (
            version_unit_count > 0
            or (
                not doc.sag_source_id
                and (doc_ver.version_no > 1 or doc_ver.search_status == "SEARCH_READY")
            )
        )
        else int(doc.chunk_count or 0)
    )

    return DocumentVersionStatusResponse(
        document_id=doc_ver.document_id,
        version_no=doc_ver.version_no,
        status=effective_status,
        search_status=effective_search_status,
        knowledge_status=effective_knowledge_status,
        search_ready=effective_search_ready,
        knowledge_ready=(
            not is_reprocessing
            and effective_knowledge_status in ("DATA_READY", "KNOWLEDGE_READY", "READY")
        ),
        current_stage=current_stage,
        stage_progress=stage_progress,
        error=err_info,
        progress=computed_progress,
        document_status=doc_status_str,
        parser_provider=doc.parser_provider,
        parser_status=doc.parser_status,
        chunk_count=resolved_chunk_count,
        event_count=int(doc.event_count or 0),
        token_usage=int(doc.token_usage or 0),
    )


async def resolve_document_canonical_outline(
    session: AsyncSession,
    *,
    document: Document,
    principal: object,
) -> list[dict[str, object]]:
    """Build outline rows from active, partition-authorized CanonicalBlocks."""
    now = datetime.now(UTC)
    is_service = bool(getattr(principal, "is_service", False))
    allowed_partitions = getattr(principal, "allowed_partition_ids", None) or getattr(
        principal, "allowed_partitions", None
    )
    if not is_service and not allowed_partitions:
        return []

    stmt = (
        select(DocumentVersion.id)
        .where(
            DocumentVersion.document_id == document.id,
            DocumentVersion.search_status.in_(("READY", "SEARCH_READY")),
            DocumentVersion.search_ready_at.is_not(None),
            DocumentVersion.valid_from <= now,
            DocumentVersion.valid_to > now,
        )
        .order_by(DocumentVersion.version_no.desc())
        .limit(1)
    )
    if not is_service and allowed_partitions:
        partition_expr = DocumentVersion.metadata_json["security_partition_id"].as_string()
        stmt = stmt.where(partition_expr.in_(sorted(allowed_partitions)))

    version_id = (await session.execute(stmt)).scalar_one_or_none()
    if not version_id:
        return []

    blocks = (
        await session.scalars(
            select(CanonicalBlock)
            .where(CanonicalBlock.document_version_id == version_id)
            .order_by(CanonicalBlock.ordinal.asc())
        )
    ).all()
    heading_blocks = [b for b in blocks if b.block_type == "heading"]
    outline_rows: list[dict[str, object]] = []
    if heading_blocks:
        for rank, blk in enumerate(heading_blocks):
            heading_text = (blk.normalized_text or blk.section_path or "").strip()
            if heading_text:
                outline_rows.append(
                    {"rank": rank, "heading": heading_text, "chunk_id": blk.id}
                )
    else:
        seen_paths: set[str] = set()
        for blk in blocks:
            sp = (blk.section_path or "").strip()
            if sp and sp not in seen_paths:
                seen_paths.add(sp)
                outline_rows.append(
                    {"rank": len(outline_rows), "heading": sp, "chunk_id": blk.id}
                )
    return outline_rows


async def resolve_document_parsed_markdown(
    session: AsyncSession,
    *,
    document: Document,
    source: Source,
    principal: object | None = None,
    engine_manager: object | None = None,
) -> str | None:
    """Resolve full parsed Markdown for a Document via sidecar -> CanonicalBlock -> legacy engine."""
    from sag_api.parsing.service import _signature, parsed_sidecar_paths

    # Enforce partition authorization before reading any disk sidecar when DocumentVersion rows exist.
    now = datetime.now(UTC)
    is_service = bool(getattr(principal, "is_service", False)) if principal is not None else True
    allowed_partitions = (
        getattr(principal, "allowed_partition_ids", None)
        or getattr(principal, "allowed_partitions", None)
        if principal is not None
        else None
    )
    authorized_version_id: str | None = None
    if is_service or allowed_partitions:
        ver_stmt = (
            select(DocumentVersion.id)
            .where(
                DocumentVersion.document_id == document.id,
                DocumentVersion.status != "REVOKED",
                DocumentVersion.valid_to > now,
            )
            .order_by(
                case((DocumentVersion.search_status == "SEARCH_READY", 0), else_=1),
                DocumentVersion.version_no.desc(),
            )
            .limit(1)
        )
        if not is_service and allowed_partitions:
            partition_expr = DocumentVersion.metadata_json["security_partition_id"].as_string()
            ver_stmt = ver_stmt.where(partition_expr.in_(sorted(allowed_partitions)))
        authorized_version_id = (await session.execute(ver_stmt)).scalar_one_or_none()

    if principal is not None and not is_service and authorized_version_id is None:
        has_any_version = (
            await session.execute(
                select(DocumentVersion.id)
                .where(DocumentVersion.document_id == document.id)
                .limit(1)
            )
        ).scalar_one_or_none()
        if has_any_version is not None:
            return None

    def _read_text_if_file(path: str) -> str | None:
        if not os.path.isfile(path):
            return None
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
            return text if text.strip() else None
        except OSError:
            return None

    # Step 1: Resolve on-disk markdown or parsed sidecar
    storage_path = document.storage_path or ""
    if storage_path:
        suffix = os.path.splitext(storage_path)[1].lower()
        if suffix in {".md", ".markdown"}:
            text = await asyncio.to_thread(_read_text_if_file, storage_path)
            if text:
                return text

        candidate_paths: list[str] = []
        if document.parser_provider in {"mineru", "markitdown"}:
            sig = _signature(document.parser_provider, settings)
            candidate_paths.append(f"{storage_path}.parsed.{sig}.md")
        for prov in ("mineru", "markitdown"):
            sig = _signature(prov, settings)
            p = f"{storage_path}.parsed.{sig}.md"
            if p not in candidate_paths:
                candidate_paths.append(p)
        for p in parsed_sidecar_paths(storage_path):
            if ".fallback-" not in os.path.basename(p) and p not in candidate_paths:
                candidate_paths.append(p)

        for candidate in candidate_paths:
            text = await asyncio.to_thread(_read_text_if_file, candidate)
            if text:
                return text

    # Step 2: Reconstruct from latest active, partition-authorized DocumentVersion + CanonicalBlocks
    if authorized_version_id:
        blocks = (
            await session.scalars(
                select(CanonicalBlock)
                .where(CanonicalBlock.document_version_id == authorized_version_id)
                .order_by(CanonicalBlock.ordinal.asc())
            )
        ).all()
        if blocks:
            parts: list[str] = []
            last_page: int | None = None
            for blk in blocks:
                page_no = int(blk.page_from or 1)
                if page_no >= 1 and page_no != last_page:
                    parts.append(f"<!-- PAGE {page_no} -->")
                    last_page = page_no
                txt = (blk.normalized_text or "").strip()
                if not txt:
                    continue
                if blk.block_type == "heading":
                    level = min(6, max(1, (blk.section_path or "").count(" > ") + 1))
                    parts.append(f"{'#' * level} {txt}")
                else:
                    parts.append(txt)
            if parts:
                return "\n\n".join(parts) + "\n"

    # Step 3: Legacy sag_source_id fallback
    if document.sag_source_id and engine_manager is not None:
        return await engine_manager.get_document_markdown(
            source.sag_source_config_id,
            document.sag_source_id,
            source=source,
        )
    return None


async def get_project_document_readiness_batch(
    session: AsyncSession,
    *,
    project_id: str,
    documents: list[ProjectDocumentVersionRef],
    principal: VerifiedPrincipal,
) -> ProjectDocumentReadinessBatchResponse:
    """Read search readiness for exact Project versions within confirmed SAG scope."""
    if (
        not principal.tenant_id
        or not principal.has_project_access(project_id)
        or not principal.allowed_partitions
    ):
        raise ForbiddenError("A signed tenant, Project, and partition scope are required")

    refs = [(item.document_id, item.version_no) for item in documents]
    if not refs or len(refs) > 100 or len(refs) != len(set(refs)):
        raise ValidationError("Provide 1 to 100 distinct document version references")

    now = datetime.now(UTC)
    partition = DocumentVersion.metadata_json["security_partition_id"].as_string()
    rows = await session.execute(
        select(DocumentVersion, Document)
        .join(Document, Document.id == DocumentVersion.document_id)
        .join(SourceProjectMapping, SourceProjectMapping.source_id == Document.source_id)
        .where(
            tuple_(DocumentVersion.document_id, DocumentVersion.version_no).in_(refs),
            Document.tenant_id == principal.tenant_id,
            Document.project_id == project_id,
            Document.is_active.is_(True),
            Document.status.not_in([DocumentStatus.DELETING, DocumentStatus.DELETE_FAILED]),
            SourceProjectMapping.organization_id == principal.tenant_id,
            SourceProjectMapping.project_id == project_id,
            SourceProjectMapping.state == "CONFIRMED",
            partition.in_(principal.allowed_partitions),
            DocumentVersion.valid_to > now,
        )
    )
    visible_by_key: dict[tuple[str, int], tuple[DocumentVersion, Document]] = {
        (version.document_id, version.version_no): (version, document)
        for version, document in rows.all()
    }
    version_ids = [version.id for version, _doc in visible_by_key.values()]
    unit_counts_by_version: dict[str, int] = {}
    if version_ids:
        count_rows = await session.execute(
            select(SearchUnit.document_version_id, func.count(SearchUnit.id))
            .where(SearchUnit.document_version_id.in_(version_ids))
            .group_by(SearchUnit.document_version_id)
        )
        unit_counts_by_version = {
            str(ver_id): int(cnt or 0) for ver_id, cnt in count_rows.all()
        }

    items: list[ProjectDocumentReadinessItem] = []
    for document_id, version_no in refs:
        match = visible_by_key.get((document_id, version_no))
        if match is None:
            items.append(
                ProjectDocumentReadinessItem(
                    document_id=document_id,
                    version_no=version_no,
                    found=False,
                    status="NOT_FOUND",
                    search_status="NOT_FOUND",
                    search_ready=False,
                    document_status=None,
                    chunk_count=0,
                )
            )
            continue

        version, document = match
        status_value = getattr(version.status, "value", version.status)
        search_status_value = getattr(version.search_status, "value", version.search_status)
        document_status_value = getattr(document.status, "value", document.status)
        version_unit_count = unit_counts_by_version.get(version.id, 0)
        is_ready = (
            document.status == DocumentStatus.READY
            and version.search_status == "SEARCH_READY"
            and version.search_ready_at is not None
        )
        items.append(
            ProjectDocumentReadinessItem(
                document_id=document_id,
                version_no=version_no,
                found=True,
                status=str(status_value),
                search_status=str(search_status_value),
                search_ready=is_ready,
                document_status=str(document_status_value),
                chunk_count=(
                    version_unit_count
                    if (version_unit_count > 0 or not document.sag_source_id)
                    else int(document.chunk_count or 0)
                ),
            )
        )

    return ProjectDocumentReadinessBatchResponse(verified_at=now, items=items)


def _dominant_block_type(block_types: list[str]) -> str:
    if not block_types:
        return "paragraph"
    if "table" in block_types:
        return "table"
    if "code" in block_types:
        return "code"
    if all(t == "heading" for t in block_types):
        return "heading"
    for t in block_types:
        if t and t != "heading":
            return t
    return block_types[0] or "paragraph"


async def get_document_version_chunks(
    session: AsyncSession,
    *,
    project_id: str,
    document_id: str,
    version_no: int,
    principal: VerifiedPrincipal | None = None,
    limit: int = 50,
    offset: int = 0,
) -> DocumentVersionChunksResponse:
    """Retrieve ordered extracted chunks (SearchUnits or CanonicalBlocks) for a document version."""
    stmt = (
        select(DocumentVersion, Document)
        .join(Document, Document.id == DocumentVersion.document_id)
        .where(
            Document.project_id == project_id,
            DocumentVersion.document_id == document_id,
            DocumentVersion.version_no == version_no,
        )
    )
    result = (await session.execute(stmt)).first()
    if not result:
        raise NotFoundError(
            f"Document version {document_id}/v{version_no} not found in project {project_id}"
        )
    doc_ver, doc = result

    if principal is not None:
        if not principal.is_service:
            if doc.tenant_id != principal.tenant_id:
                raise ForbiddenError(
                    f"Principal '{principal.user_id}' belongs to tenant '{principal.tenant_id}' "
                    f"but document belongs to tenant '{doc.tenant_id}'"
                )
            partition = (doc_ver.metadata_json or {}).get("security_partition_id")
            if not partition or not principal.has_partition_access(partition):
                raise ForbiddenError(
                    f"Principal '{principal.user_id}' is not authorized to access security partition "
                    f"'{partition or 'NONE'}'"
                )

    if doc_ver.status == "REVOKED" or doc.status == DocumentStatus.DELETING:
        return DocumentVersionChunksResponse(
            document_id=doc_ver.document_id,
            version_no=doc_ver.version_no,
            source_stage="EMPTY",
            total_chunks=0,
            total_tokens=0,
            items=[],
        )

    blocks = list(
        (
            await session.scalars(
                select(CanonicalBlock)
                .where(CanonicalBlock.document_version_id == doc_ver.id)
                .order_by(CanonicalBlock.ordinal.asc())
            )
        ).all()
    )
    if not blocks:
        return DocumentVersionChunksResponse(
            document_id=doc_ver.document_id,
            version_no=doc_ver.version_no,
            source_stage="EMPTY",
            total_chunks=0,
            total_tokens=0,
            items=[],
        )

    units = list(
        (
            await session.scalars(
                select(SearchUnit).where(SearchUnit.document_version_id == doc_ver.id)
            )
        ).all()
    )

    safe_offset = max(0, int(offset))
    safe_limit = max(1, min(200, int(limit)))

    if units:
        from sag_api.services.search_index_service import resolve_search_unit_text

        block_index_by_id = {b.id: idx for idx, b in enumerate(blocks)}
        units.sort(
            key=lambda u: (
                block_index_by_id.get(u.block_from_id, 0),
                u.char_start if u.char_start is not None else 0,
                int(u.page_from or 0),
                str(u.id),
            )
        )
        extracted_items: list[DocumentExtractedChunkItem] = []
        total_tokens = 0
        for unit in units:
            start_idx = block_index_by_id.get(unit.block_from_id, 0)
            end_idx = block_index_by_id.get(unit.block_to_id, start_idx)
            if end_idx < start_idx:
                start_idx, end_idx = end_idx, start_idx
            unit_blocks = blocks[start_idx : end_idx + 1]
            combined_text = resolve_search_unit_text(unit, unit_blocks).strip()
            if not combined_text:
                continue
            tok = int(unit.token_count or 0)
            total_tokens += tok
            ordinal = len(extracted_items) + 1
            extracted_items.append(
                DocumentExtractedChunkItem(
                    chunk_id=str(unit.id),
                    ordinal=ordinal,
                    section_path=(unit.section_path or "").strip(),
                    block_type=_dominant_block_type([b.block_type for b in unit_blocks]),
                    page_from=int(unit.page_from or 1),
                    page_to=int(unit.page_to or unit.page_from or 1),
                    token_count=tok,
                    content=combined_text,
                )
            )
        return DocumentVersionChunksResponse(
            document_id=doc_ver.document_id,
            version_no=doc_ver.version_no,
            source_stage="SEARCH_UNITS" if extracted_items else "EMPTY",
            total_chunks=len(extracted_items),
            total_tokens=total_tokens,
            items=extracted_items[safe_offset : safe_offset + safe_limit],
        )

    block_items: list[DocumentExtractedChunkItem] = []
    total_tokens = 0
    for block in blocks:
        content = (block.normalized_text or "").strip()
        if not content:
            continue
        est_tokens = estimate_tokens(content)
        total_tokens += est_tokens
        ordinal = len(block_items) + 1
        block_items.append(
            DocumentExtractedChunkItem(
                chunk_id=str(block.id),
                ordinal=ordinal,
                section_path=(block.section_path or "").strip(),
                block_type=(block.block_type or "paragraph").strip(),
                page_from=int(block.page_from or 1),
                page_to=int(block.page_to or block.page_from or 1),
                token_count=est_tokens,
                content=content,
            )
        )
    return DocumentVersionChunksResponse(
        document_id=doc_ver.document_id,
        version_no=doc_ver.version_no,
        source_stage="CANONICAL_BLOCKS" if block_items else "EMPTY",
        total_chunks=len(block_items),
        total_tokens=total_tokens,
        items=block_items[safe_offset : safe_offset + safe_limit],
    )


async def resolve_project_document(
    session: AsyncSession,
    *,
    tenant_id: str,
    project_id: str,
    document_id_or_logical_id: str,
) -> Document:
    """Resolve a project-scoped Document by SAG document_id or external logical_source_id."""
    target = (document_id_or_logical_id or "").strip()
    if not target:
        raise NotFoundError(f"Document not found in project {project_id}")

    doc = (
        await session.execute(
            select(Document)
            .where(
                Document.tenant_id == tenant_id,
                Document.project_id == project_id,
                Document.id == target,
            )
            .limit(1)
        )
    ).scalar_one_or_none()
    if doc is None:
        doc = (
            await session.execute(
                select(Document)
                .where(
                    Document.tenant_id == tenant_id,
                    Document.project_id == project_id,
                    Document.logical_source_id == target,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
    if doc is None:
        raise NotFoundError(f"Document '{target}' not found in project '{project_id}'")
    return doc


async def _purge_revoked_project_versions(
    *,
    project_id: str,
    versions: list[DocumentVersion],
    engine_manager: Any,
    qdrant_client: Any,
) -> None:
    if not versions:
        return

    from sag_api.services.search_index_service import delete_document_points_from_qdrant

    try:
        if qdrant_client is None and engine_manager is not None:
            qdrant_client = await engine_manager.get_search_unit_qdrant_client()
        if qdrant_client is not None:
            # A retry can overlap later ingestion. Purge only the revoked versions.
            await delete_document_points_from_qdrant(
                qdrant_client,
                project_id=project_id,
                document_version_ids=[str(version.id) for version in versions],
            )
    except (httpx.HTTPError, RuntimeError, AttributeError, ServiceUnavailableError) as exc:
        raise ServiceUnavailableError("Revoked vectors could not be removed. Retry the revocation.") from exc


async def revoke_project_document(
    session: AsyncSession,
    *,
    tenant_id: str,
    project_id: str,
    logical_source_id: str | None = None,
    document_id: str | None = None,
    reason: str | None = None,
    engine_manager: Any = None,
    job_queue: Any = None,
    qdrant_client: Any = None,
) -> DocumentRevokeResponse:
    """Revoke a project document from retrieval and knowledge indexing."""
    logical_id = (logical_source_id or "").strip()
    doc_id = (document_id or "").strip()
    if not logical_id and not doc_id:
        raise ValidationError("Either logical_source_id or document_id is required to revoke a document")

    # Unlocked lookup first to discover (doc.id, doc.source_id) so we can acquire locks in
    # strict canonical order: Source (id ASC) -> Document (id ASC) -> DocumentVersion (id ASC) -> KCR (pair_key ASC).
    lookup_row: tuple[str, str | None] | None = None
    if doc_id:
        lookup_row = (
            await session.execute(
                select(Document.id, Document.source_id)
                .where(
                    Document.tenant_id == tenant_id,
                    Document.project_id == project_id,
                    Document.id == doc_id,
                )
                .limit(1)
            )
        ).first()
    if lookup_row is None and logical_id:
        lookup_row = (
            await session.execute(
                select(Document.id, Document.source_id)
                .where(
                    Document.tenant_id == tenant_id,
                    Document.project_id == project_id,
                    Document.logical_source_id == logical_id,
                )
                .limit(1)
            )
        ).first()

    if lookup_row is None:
        return DocumentRevokeResponse(status="NOT_FOUND", document_id=None)

    target_doc_id, target_source_id = str(lookup_row[0]), lookup_row[1]
    doc: Document | None = None
    versions: list[DocumentVersion] = []
    already_revoked = False

    for revoke_attempt in range(_DEADLOCK_MAX_RETRIES):
        try:
            if target_source_id:
                await lock_sources_for_update(session, [target_source_id])

            doc = (
                await session.execute(
                    select(Document)
                    .where(
                        Document.tenant_id == tenant_id,
                        Document.project_id == project_id,
                        Document.id == target_doc_id,
                    )
                    .order_by(Document.id.asc())
                    .with_for_update()
                    .limit(1)
                )
            ).scalar_one_or_none()
            if doc is None:
                return DocumentRevokeResponse(status="NOT_FOUND", document_id=None)

            versions = list(
                (
                    await session.scalars(
                        select(DocumentVersion)
                        .where(DocumentVersion.document_id == doc.id)
                        .order_by(DocumentVersion.id.asc())
                        .with_for_update()
                    )
                ).all()
            )
            versions.sort(key=lambda v: v.version_no)

            if not doc.is_active and all(v.status == "REVOKED" for v in versions):
                if any(bool(v.knowledge_eligible) for v in versions):
                    for ver in versions:
                        ver.knowledge_eligible = False
                    await session.commit()
                already_revoked = True
                break

            now_utc = datetime.now(UTC)
            doc.is_active = False

            active_jobs = list(
                (
                    await session.scalars(
                        select(Job).where(
                            Job.document_id == doc.id,
                            Job.type.in_(
                                [
                                    JobType.PROCESS_DOCUMENT,
                                    JobType.REPROCESS_DOCUMENT,
                                    JobType.CONFLICT_RESOLUTION,
                                ]
                            ),
                            Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]),
                        )
                    )
                ).all()
            )
            for active_job in active_jobs:
                active_job.payload = {**(active_job.payload or {}), "pause_requested": True}
                if active_job.status == JobStatus.QUEUED:
                    active_job.status = JobStatus.PAUSED

            if doc.status in {
                DocumentStatus.PENDING,
                DocumentStatus.LOADING,
                DocumentStatus.EXTRACTING,
            }:
                doc.status = DocumentStatus.PAUSED

            for ver in versions:
                ver.status = "REVOKED"
                ver.search_status = "REVOKED"
                ver.knowledge_status = "REVOKED"
                ver.knowledge_eligible = False
                ver.search_ready_at = None
                ver.knowledge_ready_at = None
                if ver.valid_to is None or ver.valid_to > now_utc:
                    ver.valid_to = now_utc
                meta = dict(ver.metadata_json or {})
                meta["revoked_at"] = now_utc.isoformat()
                if reason:
                    meta["revoke_reason"] = reason
                ver.metadata_json = meta

            from sag_api.services.knowledge_conflict_service import handle_document_revoked_conflicts

            await handle_document_revoked_conflicts(
                session,
                document_id=doc.id,
                reason=reason,
            )

            if doc.source_id:
                source = await session.get(Source, doc.source_id)
                if source is not None:
                    await _refresh_source_counts(session, source)
                await touch_source_revision(session, doc.source_id)

            await session.commit()
            already_revoked = False
            break
        except Exception as exc:
            if not is_pg_deadlock_error(exc) or revoke_attempt == _DEADLOCK_MAX_RETRIES - 1:
                raise
            await session.rollback()
            backoff_s = deadlock_retry_backoff_seconds(revoke_attempt)
            log.warning(
                "PostgreSQL deadlock (40P01) during revoke_project_document doc=%s source=%s "
                "attempt=%d/%d; retrying in %.3fs",
                target_doc_id,
                target_source_id,
                revoke_attempt + 1,
                _DEADLOCK_MAX_RETRIES,
                backoff_s,
            )
            await asyncio.sleep(backoff_s)

    if already_revoked and doc is not None:
        from sag_api.api.v1.universe import clear_universe_caches

        clear_universe_caches(project_id)
        await _notify_revocation_epoch(
            project_id=project_id,
            version_ids=[str(v.id) for v in versions],
            document_id=doc.id,
            reason=reason or "document_revoked",
        )
        await _purge_revoked_project_versions(
            project_id=project_id, versions=versions,
            engine_manager=engine_manager, qdrant_client=qdrant_client,
        )
        return DocumentRevokeResponse(status="ALREADY_REVOKED", document_id=doc.id)

    assert doc is not None
    from sag_api.api.v1.universe import clear_universe_caches
    from sag_api.services.session_context.runtime import bump_project_session_revocation_epoch

    clear_universe_caches(project_id)
    bump_project_session_revocation_epoch(project_id)
    await _notify_revocation_epoch(
        project_id=project_id,
        version_ids=[str(v.id) for v in versions],
        document_id=doc.id,
        reason=reason or "document_revoked",
    )

    await _purge_revoked_project_versions(
        project_id=project_id, versions=versions,
        engine_manager=engine_manager, qdrant_client=qdrant_client,
    )

    if job_queue is not None:
        from sag_api.services.universe_tree_service import enqueue_project_tree_rebuild

        try:
            await enqueue_project_tree_rebuild(
                session,
                job_queue,
                tenant_id=tenant_id,
                project_ids=[project_id],
                reason=f"document_revoked:{(reason or 'revoked').strip().lower()}",
            )
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Failed to enqueue REBUILD_UNIVERSE_TREE after document revocation doc=%s project=%s (%s)",
                doc.id,
                project_id,
                type(exc).__name__,
            )

    return DocumentRevokeResponse(status="REVOKED", document_id=doc.id)


@dataclass(slots=True)
class PreparedMetadataPatchSync:
    """Committed PostgreSQL metadata patch state awaiting post-lease Qdrant payload sync."""

    project_id: str
    doc: Document
    target_ver: DocumentVersion
    versions_to_sync: list[dict[str, Any]]
    temporal_recomputed: bool
    conflict_job_id: str | None = None


async def commit_document_version_metadata_patch(
    session: AsyncSession,
    *,
    tenant_id: str,
    project_id: str,
    document_id: str,
    allowed_partition_ids: frozenset[str] | set[str],
    version_no: int | None = None,
    authority_tier: int | str | None = _UNSET,
    effective_from: datetime | None = _UNSET,
    scope_tags: list[str] | None = _UNSET,
    knowledge_eligible: bool | None = _UNSET,
) -> PreparedMetadataPatchSync:
    """Apply and commit a tri-state metadata PATCH in PostgreSQL with fail-closed partition ACL."""
    fields_to_update = {
        field_name
        for field_name, field_value in (
            ("authority_tier", authority_tier),
            ("effective_from", effective_from),
            ("scope_tags", scope_tags),
            ("knowledge_eligible", knowledge_eligible),
        )
        if field_value is not _UNSET
    }
    if not fields_to_update:
        raise ValidationError(
            "At least one metadata field (authority_tier, effective_from, scope_tags, knowledge_eligible) must be provided",
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        )

    norm_tier: int | None = None
    norm_eff: datetime | None = None
    norm_tags: list[str] | None = None
    norm_eligible: bool | None = None
    if "authority_tier" in fields_to_update:
        norm_tier, _, _, _ = _validate_version_metadata(authority_tier=authority_tier)
    if "effective_from" in fields_to_update:
        _, norm_eff, _, _ = _validate_version_metadata(effective_from=effective_from)
    if "scope_tags" in fields_to_update:
        _, _, norm_tags, _ = _validate_version_metadata(scope_tags=scope_tags)
    if "knowledge_eligible" in fields_to_update:
        norm_eligible = _validate_knowledge_eligible_input(
            knowledge_eligible, allow_none=False
        )

    doc = (
        await session.execute(
            select(Document)
            .where(
                Document.tenant_id == tenant_id,
                Document.project_id == project_id,
                Document.id == document_id,
            )
            .with_for_update()
            .limit(1)
        )
    ).scalar_one_or_none()
    if doc is None:
        raise NotFoundError(f"Document '{document_id}' not found in project '{project_id}'")
    if doc.status in {DocumentStatus.DELETING, DocumentStatus.DELETE_FAILED}:
        raise ConflictError("Document is deleting or deletion failed, cannot update metadata")

    if version_no is not None:
        target_ver = (
            await session.execute(
                select(DocumentVersion)
                .where(
                    DocumentVersion.document_id == doc.id,
                    DocumentVersion.version_no == version_no,
                )
                .with_for_update()
                .limit(1)
            )
        ).scalar_one_or_none()
    else:
        target_ver = (
            await session.execute(
                select(DocumentVersion)
                .where(
                    DocumentVersion.document_id == doc.id,
                    DocumentVersion.status != "REVOKED",
                )
                .order_by(DocumentVersion.version_no.desc())
                .with_for_update()
                .limit(1)
            )
        ).scalar_one_or_none()
        if target_ver is None:
            target_ver = (
                await session.execute(
                    select(DocumentVersion)
                    .where(DocumentVersion.document_id == doc.id)
                    .order_by(DocumentVersion.version_no.desc())
                    .with_for_update()
                    .limit(1)
                )
            ).scalar_one_or_none()

    if target_ver is None:
        raise NotFoundError(
            f"Document version not found for document '{doc.id}' in project '{project_id}'"
        )

    # Explicit fail-closed security partition authorization (closes _resolve_project_document_with_source gap).
    sec_partition = (target_ver.metadata_json or {}).get("security_partition_id")
    if (
        not isinstance(sec_partition, str)
        or not sec_partition.strip()
        or sec_partition not in allowed_partition_ids
    ):
        raise ForbiddenError(
            "Principal is not authorized to update metadata for this security partition"
        )

    if target_ver.status == "REVOKED" or target_ver.search_status == "REVOKED":
        raise ConflictError("Cannot update metadata of a revoked document version")
    if not doc.is_active:
        raise NotFoundError(f"Document '{document_id}' not found in project '{project_id}'")

    old_authority_tier = target_ver.authority_tier
    old_knowledge_eligible = bool(target_ver.knowledge_eligible)
    old_scope_tags = (
        list(target_ver.scope_tags_json) if target_ver.scope_tags_json is not None else None
    )
    old_effective_from = _as_utc_dt(target_ver.effective_from)
    old_valid_from = _as_utc_dt(target_ver.valid_from)
    old_valid_to = _as_utc_dt(target_ver.valid_to)
    old_supersedes_id = target_ver.supersedes_id

    if "authority_tier" in fields_to_update:
        target_ver.authority_tier = norm_tier
    if "effective_from" in fields_to_update:
        target_ver.effective_from = norm_eff
    if "scope_tags" in fields_to_update:
        target_ver.scope_tags_json = norm_tags
    target_ver.knowledge_eligible = derive_knowledge_eligible(
        requested=(
            norm_eligible
            if "knowledge_eligible" in fields_to_update
            else old_knowledge_eligible
        ),
        authority_tier=target_ver.authority_tier,
        scope_tags=target_ver.scope_tags_json,
        status=target_ver.status,
        search_status=target_ver.search_status,
        is_active=doc.is_active,
        logical_source_id=doc.logical_source_id,
        fail_closed_when_unknown=True,
    )
    if "knowledge_eligible" in fields_to_update:
        # Synchronize authoritative provenance in the same DB transaction (SAG-06)
        # even for explicit no-op requests so catch-up backfill preserves latest decision.
        target_ver.metadata_json = {
            **(target_ver.metadata_json or {}),
            "knowledge_eligible_source": (
                "explicit_true" if bool(target_ver.knowledge_eligible) else "explicit_false"
            ),
        }
    session.add(target_ver)

    is_search_ready = target_ver.search_status in ("SEARCH_READY", "READY")
    authority_changed = (
        "authority_tier" in fields_to_update and target_ver.authority_tier != old_authority_tier
    )
    effective_from_changed = (
        "effective_from" in fields_to_update
        and _as_utc_dt(target_ver.effective_from) != old_effective_from
    )
    new_scope_tags = (
        list(target_ver.scope_tags_json) if target_ver.scope_tags_json is not None else None
    )
    scope_tags_changed = "scope_tags" in fields_to_update and new_scope_tags != old_scope_tags
    eligibility_turned_true = (
        not old_knowledge_eligible and bool(target_ver.knowledge_eligible)
    )

    temporal_recomputed = False
    versions_to_sync: list[dict[str, Any]] = []
    if effective_from_changed and is_search_ready:
        versions_to_sync = await _recompute_document_temporal_intervals(
            session,
            target_ver=target_ver,
            document_id=doc.id,
            old_valid_from=old_valid_from,
            old_valid_to=old_valid_to,
            old_supersedes_id=old_supersedes_id,
        )
        temporal_recomputed = True
    elif is_search_ready:
        from sag_api.services.search_index_service import build_mutated_version_entries

        versions_to_sync = build_mutated_version_entries([target_ver])

    conflict_job_id: str | None = None
    if is_search_ready and (
        authority_changed
        or effective_from_changed
        or scope_tags_changed
        or eligibility_turned_true
    ):
        from sag_api.services.knowledge_conflict_service import (
            enqueue_conflict_resolution_job,
            has_active_cross_document_peer,
            reevaluate_resolutions_after_metadata_update,
        )

        reeval = await reevaluate_resolutions_after_metadata_update(
            session,
            updated_version=target_ver,
            temporal_changed=effective_from_changed,
            authority_changed=authority_changed,
        )
        if (
            settings.conflict_resolution_job_enabled
            and bool(target_ver.knowledge_eligible)
            and (
                reeval["needs_revalidation"] > 0
                or await has_active_cross_document_peer(
                    session,
                    tenant_id=tenant_id,
                    project_id=project_id,
                    security_partition_id=sec_partition,
                    exclude_document_id=doc.id,
                )
            )
        ):
            conflict_job = await enqueue_conflict_resolution_job(
                session,
                tenant_id=tenant_id,
                project_id=project_id,
                source_id=doc.source_id,
                document_id=doc.id,
                document_version_id=target_ver.id,
                security_partition_id=sec_partition,
                reason="metadata_updated",
            )
            conflict_job_id = conflict_job.id if conflict_job is not None else None

    if doc.source_id:
        await touch_source_revision(session, doc.source_id)

    await session.commit()
    from sag_api.api.v1.universe import clear_universe_caches

    clear_universe_caches(project_id)
    if old_knowledge_eligible and not bool(target_ver.knowledge_eligible):
        await _notify_revocation_epoch(
            project_id=project_id,
            version_ids=[str(target_ver.id)],
            document_id=doc.id,
            reason="eligibility_revoked",
        )
    elif not old_knowledge_eligible and bool(target_ver.knowledge_eligible):
        await _notify_revocation_reapproved(
            project_id=project_id,
            version_ids=[str(target_ver.id)],
            document_id=doc.id,
            reason="eligibility_reapproved",
        )
    return PreparedMetadataPatchSync(
        project_id=project_id,
        doc=doc,
        target_ver=target_ver,
        versions_to_sync=versions_to_sync,
        temporal_recomputed=temporal_recomputed,
        conflict_job_id=conflict_job_id,
    )


async def finalize_document_version_metadata_sync(
    session: AsyncSession,
    prepared: PreparedMetadataPatchSync,
    *,
    qdrant_client: Any | None = None,
    engine_manager: Any | None = None,
    job_queue: JobQueue | None = None,
) -> DocumentMetadataPatchResponse:
    """Sync committed metadata changes to Qdrant outside mutation leases and format response."""
    doc = prepared.doc
    target_ver = prepared.target_ver
    qdrant_payload_synced, degraded, degraded_reason = (
        await _sync_temporal_payloads_with_reconcile(
            session,
            project_id=prepared.project_id,
            doc=doc,
            target_ver=target_ver,
            versions_to_sync=prepared.versions_to_sync,
            qdrant_client=qdrant_client,
            engine_manager=engine_manager,
            job_queue=job_queue,
        )
    )
    if prepared.conflict_job_id and job_queue is not None:
        try:
            await _enqueue_persisted_job(job_queue, prepared.conflict_job_id)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Failed to enqueue conflict resolution job %s after metadata patch: %s",
                prepared.conflict_job_id,
                sanitize_error_message(exc),
            )

    return DocumentMetadataPatchResponse(
        document_id=doc.id,
        version_id=target_ver.id,
        version_no=target_ver.version_no,
        authority_tier=target_ver.authority_tier,
        effective_from=_as_utc_dt(target_ver.effective_from),
        scope_tags=(
            list(target_ver.scope_tags_json)
            if target_ver.scope_tags_json is not None
            else None
        ),
        valid_from=_as_utc_dt(target_ver.valid_from) or datetime.now(UTC),
        valid_to=_as_utc_dt(target_ver.valid_to) or _MAX_VALID_TO,
        temporal_recomputed=prepared.temporal_recomputed,
        qdrant_payload_synced=qdrant_payload_synced,
        degraded=degraded,
        degraded_reason=degraded_reason,
    )


async def update_document_version_metadata(
    session: AsyncSession,
    *,
    tenant_id: str,
    project_id: str,
    document_id: str,
    allowed_partition_ids: frozenset[str] | set[str],
    version_no: int | None = None,
    authority_tier: int | str | None = _UNSET,
    effective_from: datetime | None = _UNSET,
    scope_tags: list[str] | None = _UNSET,
    knowledge_eligible: bool | None = _UNSET,
    qdrant_client: Any | None = None,
    engine_manager: Any | None = None,
    job_queue: JobQueue | None = None,
) -> DocumentMetadataPatchResponse:
    """Apply a tri-state metadata PATCH to a DocumentVersion with fail-closed partition ACL."""
    prepared = await commit_document_version_metadata_patch(
        session,
        tenant_id=tenant_id,
        project_id=project_id,
        document_id=document_id,
        allowed_partition_ids=allowed_partition_ids,
        version_no=version_no,
        authority_tier=authority_tier,
        effective_from=effective_from,
        scope_tags=scope_tags,
        knowledge_eligible=knowledge_eligible,
    )
    return await finalize_document_version_metadata_sync(
        session,
        prepared,
        qdrant_client=qdrant_client,
        engine_manager=engine_manager,
        job_queue=job_queue,
    )
