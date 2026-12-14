from __future__ import annotations

import asyncio
import json
import math
import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from sag_api.core.config import settings
from sag_api.core.db import SessionLocal, get_session
from sag_api.core.deps import (
    get_current_user,
    get_current_user_or_connector,
    get_engine_manager,
    get_job_queue,
    require_path_source_access,
)
from sag_api.core.error_taxonomy import ErrorLayer, ErrorStage
from sag_api.core.errors import ApiError, ConflictError, ForbiddenError, NotFoundError, ValidationError
from sag_api.core.identity import VerifiedPrincipal as LocalVerifiedPrincipal
from sag_api.core.logging import get_logger
from sag_api.core.principal_assertion import (
    VerifiedPrincipal,
    require_principal_assertion,
    require_project_bff_principal,
    require_project_read_principal,
)
from sag_api.core.text_utils import normalize_text
from sag_api.db.models import Document, DocumentVersion, User
from sag_api.enums import DocumentStatus, normalize_authority_tier, normalize_scope_tags
from sag_api.jobs import JobQueue
from sag_api.parsing.text import (
    TextDecodingError,
    is_text_preview,
    read_text_file,
)
from sag_api.sag import EngineManager
from sag_api.schemas.common import Ok
from sag_api.schemas.document import DocumentOut, IngestRequest
from sag_api.schemas.job import JobOut
from sag_api.schemas.routing_rag import (
    DocumentMetadataPatchRequest,
    DocumentMetadataPatchResponse,
    DocumentRevokeRequest,
    DocumentRevokeResponse,
    DocumentUploadResponse,
    DocumentVersionChunksResponse,
    DocumentVersionStatusResponse,
    ProjectDocumentReadinessBatchRequest,
    ProjectDocumentReadinessBatchResponse,
)
from sag_api.services.document_service import (
    commit_document_version_metadata_patch,
    compact_logical_source_id,
    delete_document,
    finalize_document_version_metadata_sync,
    get_document_version_chunks,
    get_document_version_status,
    get_or_create_project_source,
    get_project_document_readiness_batch,
    get_public_document,
    handle_document_upload,
    ingest_content,
    pause_document,
    reprocess_document,
    resolve_document_parsed_markdown,
    resolve_project_document,
    resume_document,
    revoke_project_document,
)
from sag_api.services.revocation_guard import bump_revocation_epoch
from sag_api.services.source_operation_service import source_document_mutation
from sag_api.services.source_service import (
    get_authorized_source,
    get_authorized_source_project,
    get_source,
    list_authorized_documents,
)

router = APIRouter(
    prefix="/sources/{source_id}/documents",
    tags=["documents"],
    dependencies=[Depends(require_path_source_access)],
)
project_router = APIRouter(prefix="/projects/{project_id}/documents", tags=["documents"])
log = get_logger("documents")

_SENTINEL_EFFECTIVE_CUTOFF = datetime(9999, 1, 1, 0, 0, 0, tzinfo=UTC)
_TYPED_LINK_ALLOWED_TARGET_KINDS: frozenset[str] = frozenset(
    {"LOGICAL_SOURCE", "TASK", "KNOWLEDGE_UNIT", "DOCUMENT_VERSION"}
)
_TYPED_LINK_ALLOWED_EDGE_TYPES: frozenset[str] = frozenset(
    {"REFERENCES_DOC", "ATTACHED_TO_TASK", "REPORTED_IN", "SUPERSEDES", "MODIFIES_DOC"}
)
_TYPED_LINK_MAX_ITEMS = 64
_TYPED_LINK_MAX_REF_LEN = 128


def _parse_typed_links_form(raw: str | None) -> list[dict[str, Any]]:
    """Strict fail-closed parser for optional upload `typed_links` JSON form field."""
    if raw is None:
        return []
    stripped = raw.strip()
    if not stripped:
        return []
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValidationError(
            "typed_links must be a valid JSON array",
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        ) from exc
    if not isinstance(parsed, list):
        raise ValidationError(
            "typed_links must be a JSON array of objects",
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        )
    if len(parsed) > _TYPED_LINK_MAX_ITEMS:
        raise ValidationError(
            f"typed_links cannot exceed {_TYPED_LINK_MAX_ITEMS} items",
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        )
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise ValidationError(
                f"typed_links[{idx}] must be an object",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
        target_kind = str(item.get("target_kind") or "").strip().upper()
        if target_kind not in _TYPED_LINK_ALLOWED_TARGET_KINDS:
            raise ValidationError(
                f"typed_links[{idx}].target_kind '{target_kind}' is not allowed",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
        edge_type = str(item.get("edge_type") or "").strip().upper()
        if edge_type not in _TYPED_LINK_ALLOWED_EDGE_TYPES:
            raise ValidationError(
                f"typed_links[{idx}].edge_type '{edge_type}' is not allowed",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
        raw_ref = item.get("target_ref_id")
        if not isinstance(raw_ref, str):
            raise ValidationError(
                f"typed_links[{idx}].target_ref_id must be a non-empty string",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
        ref = raw_ref.strip()
        if not ref or len(ref) > _TYPED_LINK_MAX_REF_LEN or any(ord(ch) < 32 or ord(ch) == 127 for ch in ref):
            raise ValidationError(
                f"typed_links[{idx}].target_ref_id is invalid or exceeds {_TYPED_LINK_MAX_REF_LEN} chars",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
        raw_weight = item.get("weight", 1.0)
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise ValidationError(
                f"typed_links[{idx}].weight must be a number in (0, 10]",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
        w_val = float(raw_weight)
        if not math.isfinite(w_val) or not (0.0 < w_val <= 10.0):
            raise ValidationError(
                f"typed_links[{idx}].weight must be in (0, 10]",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
        entry: dict[str, Any] = {
            "target_kind": target_kind,
            "target_ref_id": ref,
            "edge_type": edge_type,
            "weight": w_val,
        }
        raw_occ = item.get("occurred_at")
        if raw_occ is not None:
            if not isinstance(raw_occ, str):
                raise ValidationError(
                    f"typed_links[{idx}].occurred_at must be an ISO-8601 string",
                    layer=ErrorLayer.CLIENT,
                    stage=ErrorStage.UPLOAD,
                )
            occ_dt = _parse_effective_from_form(raw_occ)
            if occ_dt is not None:
                entry["occurred_at"] = occ_dt
        normalized.append(entry)
    return normalized


def get_optional_engine_manager(request: Request) -> EngineManager | None:
    return getattr(request.app.state, "engine_manager", None)


def _parse_authority_tier_form(raw: str | None) -> int | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    if stripped.casefold() in {"true", "false"}:
        raise ValidationError(
            "authority_tier cannot be a boolean",
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        )
    try:
        return normalize_authority_tier(stripped)
    except ValueError as exc:
        raise ValidationError(
            str(exc),
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        ) from exc


def _parse_effective_from_form(raw: str | None) -> datetime | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    iso = f"{stripped[:-1]}+00:00" if stripped.endswith(("Z", "z")) else stripped
    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError as exc:
        raise ValidationError(
            "effective_from must be a valid ISO-8601 date or datetime",
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        ) from exc
    dt = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    if dt >= _SENTINEL_EFFECTIVE_CUTOFF:
        raise ValidationError(
            "effective_from must be earlier than 9999-01-01T00:00:00Z",
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        )
    return dt


def _parse_scope_tags_form(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValidationError(
                "scope_tags JSON must be a valid array of strings",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            ) from exc
        if not isinstance(parsed, list):
            raise ValidationError(
                "scope_tags JSON must be a list of strings",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
        if len(parsed) > 16:
            raise ValidationError(
                "scope_tags cannot exceed 16 tags",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
        tokens: list[object] = parsed
    else:
        tokens = [part.strip() for part in stripped.split(",") if part.strip()]
        if not tokens:
            return None
        if len(tokens) > 16:
            raise ValidationError(
                "scope_tags cannot exceed 16 tags",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
    try:
        normalized = normalize_scope_tags(tokens)
    except ValueError as exc:
        raise ValidationError(
            str(exc),
            layer=ErrorLayer.CLIENT,
            stage=ErrorStage.UPLOAD,
        ) from exc
    return normalized or None


def _parse_knowledge_eligible_form(raw: str | None) -> bool | None:
    """Strict fail-closed parser for optional multipart ``knowledge_eligible`` flag."""
    if raw is None:
        return None
    stripped = raw.strip().casefold()
    if not stripped:
        return None
    if stripped in {"true", "1", "yes"}:
        return True
    if stripped in {"false", "0", "no"}:
        return False
    raise ValidationError(
        "knowledge_eligible must be a boolean ('true' or 'false')",
        layer=ErrorLayer.CLIENT,
        stage=ErrorStage.UPLOAD,
    )


async def _load_doc_revocation_scope(
    session: AsyncSession,
    *,
    document_id: str | None,
    fallback_project_id: str | None = None,
) -> tuple[str | None, list[str]]:
    """Best-effort lookup of (project_id, version_ids) for distributed revocation epoch bumps."""
    doc_id = (document_id or "").strip()
    project_id = (fallback_project_id or "").strip() or None
    if not doc_id:
        return project_id, []
    try:
        if not project_id:
            doc_proj = await session.scalar(
                select(Document.project_id).where(Document.id == doc_id).limit(1)
            )
            project_id = str(doc_proj).strip() if doc_proj else None
        ver_rows = (
            await session.scalars(
                select(DocumentVersion.id).where(DocumentVersion.document_id == doc_id)
            )
        ).all()
        version_ids = [str(v) for v in ver_rows if v]
        return project_id, version_ids
    except Exception:  # noqa: BLE001 - never block mutation response on lookup helper
        return project_id, []


def _patch_metadata_kwargs(payload: DocumentMetadataPatchRequest) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if "authority_tier" in payload.model_fields_set:
        kwargs["authority_tier"] = payload.authority_tier
    if "effective_from" in payload.model_fields_set:
        kwargs["effective_from"] = payload.effective_from
    if "scope_tags" in payload.model_fields_set:
        kwargs["scope_tags"] = payload.scope_tags
    if "knowledge_eligible" in payload.model_fields_set:
        kwargs["knowledge_eligible"] = payload.knowledge_eligible
    return kwargs


def _check_extension(filename: str | None) -> None:
    """Validate upload extension against whitelist (empty whitelist = no limit)."""
    allowed = settings.allowed_upload_exts
    if not allowed:
        return
    name = (filename or "").lower()
    if "." not in name or ("." + name.rsplit(".", 1)[1]) not in allowed:
        pretty = ", ".join(sorted(e.lstrip(".") for e in allowed))
        raise ValidationError(f"Unsupported file type. Allowed extensions: {pretty}")


def _upload_filename(filename: str | None) -> str:
    """Strip client paths from multipart filenames on POSIX and Windows and normalize to NFC."""
    base = (filename or "upload").replace("\\", "/").rsplit("/", maxsplit=1)[-1] or "upload"
    return normalize_text(base, preserve_code=True) or "upload"


async def _source_upload_scope(
    session: AsyncSession,
    *,
    principal: VerifiedPrincipal,
    source_id: str,
    project_id: str | None,
    partition_id: str | None,
) -> tuple[str, str, str]:
    project_id = await get_authorized_source_project(
        session,
        principal=principal,
        source_id=source_id,
        project_id=project_id,
    )
    if not partition_id or not partition_id.strip():
        if len(principal.allowed_partition_ids) == 1:
            partition_id = next(iter(principal.allowed_partition_ids))
        else:
            raise ValidationError("X-Continuum-Security-Partition is required for this principal")
    if partition_id not in principal.allowed_partition_ids:
        raise ForbiddenError("The requested security partition is outside the principal scope")
    return principal.tenant_id, project_id, partition_id


async def _read_upload_file_bounded(file: UploadFile, max_bytes: int) -> bytes:
    """Read upload stream in chunks, aborting immediately if limit is exceeded."""
    chunk_size = 64 * 1024  # 64 KB
    chunks: list[bytes] = []
    total_bytes = 0

    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise ValidationError(
                f"File size exceeds maximum allowed ({max_bytes} bytes / {settings.max_upload_mb}MB)",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
        chunks.append(chunk)

    if total_bytes == 0:
        raise ValidationError("Uploaded file cannot be empty", layer=ErrorLayer.CLIENT, stage=ErrorStage.UPLOAD)

    return b"".join(chunks)


def _verify_mime_signature(filename: str, file_bytes: bytes) -> None:
    """Xác thực chữ ký nhị phân (magic bytes) đối chiếu với phần mở rộng tệp.

    Ngăn chặn việc giả mạo phần mở rộng file (extension deception) hoặc chèn mã độc.
    """
    if not file_bytes:
        return
    name = filename.lower()
    ext = ("." + name.rsplit(".", 1)[1]) if "." in name else ""

    if ext == ".pdf":
        if not file_bytes.startswith(b"%PDF-"):
            raise ValidationError(
                f"Định dạng nội dung không khớp phần mở rộng: tệp '{filename}' thiếu chữ ký PDF hợp lệ (%PDF-)",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
    elif ext in {".docx", ".pptx", ".xlsx", ".epub", ".odt", ".ods", ".odp"}:
        if not (
            file_bytes.startswith(b"PK\x03\x04")
            or file_bytes.startswith(b"PK\x05\x06")
            or file_bytes.startswith(b"PK\x07\x08")
        ):
            raise ValidationError(
                f"Định dạng nội dung không khớp phần mở rộng: tệp '{filename}' ({ext}) "
                "thiếu chữ ký ZIP container hợp lệ (PK)",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
    elif ext in {".xls", ".doc", ".ppt"}:
        is_ole2 = file_bytes.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")
        is_rtf_doc = ext == ".doc" and file_bytes.lstrip().startswith(b"{\\rtf")
        if not (is_ole2 or is_rtf_doc):
            raise ValidationError(
                f"Định dạng nội dung không khớp phần mở rộng: tệp '{filename}' thiếu chữ ký OLE2 container hợp lệ",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
    elif ext == ".rtf":
        if not file_bytes.lstrip().startswith(b"{\\rtf"):
            raise ValidationError(
                f"Định dạng nội dung không khớp phần mở rộng: tệp '{filename}' thiếu chữ ký RTF hợp lệ ({{\\rtf)",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
    elif ext == ".png":
        if not file_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValidationError(
                f"Định dạng nội dung không khớp phần mở rộng: tệp '{filename}' thiếu chữ ký PNG hợp lệ",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
    elif ext in {".jpg", ".jpeg"}:
        if not file_bytes.startswith(b"\xff\xd8\xff"):
            raise ValidationError(
                f"Định dạng nội dung không khớp phần mở rộng: tệp '{filename}' thiếu chữ ký JPEG hợp lệ",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
    elif ext == ".webp":
        if not (len(file_bytes) >= 12 and file_bytes.startswith(b"RIFF") and file_bytes[8:12] == b"WEBP"):
            raise ValidationError(
                f"Định dạng nội dung không khớp phần mở rộng: tệp '{filename}' thiếu chữ ký WEBP hợp lệ",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )
    elif ext in {
        ".txt",
        ".md",
        ".markdown",
        ".text",
        ".csv",
        ".tsv",
        ".json",
        ".html",
        ".htm",
        ".yaml",
        ".yml",
        ".xml",
        ".drawio",
        ".sql",
    }:
        if (
            file_bytes.startswith(b"MZ")
            or file_bytes.startswith(b"\x7fELF")
            or file_bytes.startswith(b"\x89PNG\r\n\x1a\n")
            or file_bytes.startswith(b"\xff\xd8\xff")
            or (b"\x00" in file_bytes)
        ):
            raise ValidationError(
                f"Tệp nhị phân hoặc hình ảnh trá hình dưới phần mở rộng văn bản '{ext}' "
                f"không được phép cho '{filename}'",
                layer=ErrorLayer.CLIENT,
                stage=ErrorStage.UPLOAD,
            )


@router.get("", response_model=list[DocumentOut])
async def list_(
    source_id: str,
    _user: User = Depends(get_current_user_or_connector),
    principal: VerifiedPrincipal = Depends(require_project_read_principal),
    session: AsyncSession = Depends(get_session),
) -> list[DocumentOut]:
    source = await get_source(session, source_id)
    documents = await list_authorized_documents(session, principal=principal, source_ids=[source.id])
    return [DocumentOut.model_validate(d) for d in documents]


@router.post("", response_model=DocumentOut, status_code=201)
async def upload(
    source_id: str,
    response: Response,
    request: Request,
    file: UploadFile = File(...),
    project_id: str | None = Form(None),
    logical_source_id: str | None = Form(None),
    source_published_at: datetime | None = Form(None),
    authority_tier: str | None = Form(None),
    effective_from: str | None = Form(None),
    scope_tags: str | None = Form(None),
    knowledge_eligible: str | None = Form(None),
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    x_continuum_security_partition: str | None = Header(None, alias="X-Continuum-Security-Partition"),
    _user: User = Depends(get_current_user_or_connector),
    principal: VerifiedPrincipal = Depends(require_principal_assertion),
    session: AsyncSession = Depends(get_session),
    job_queue: JobQueue | None = Depends(get_job_queue),
    engine_manager: EngineManager | None = Depends(get_optional_engine_manager),
) -> DocumentOut:
    parsed_authority_tier = _parse_authority_tier_form(authority_tier)
    parsed_effective_from = _parse_effective_from_form(effective_from)
    parsed_scope_tags = _parse_scope_tags_form(scope_tags)
    parsed_knowledge_eligible = _parse_knowledge_eligible_form(knowledge_eligible)
    folder_import_header = request.headers.get("X-SAG-Folder-Import-Id") if request else None
    filename = _upload_filename(file.filename)
    request_id = getattr(request.state, "request_id", None) if request else None
    folder_import_id: str | None = None
    if folder_import_header is not None:
        try:
            folder_import_id = str(uuid.UUID(folder_import_header))
        except ValueError:
            log.warning(
                "folder_import_upload operation=upload outcome=rejected reason=invalid_batch_id "
                "batch_id=invalid source_id=%s filename=%r byte_count=unknown request_id=%s",
                source_id,
                filename,
                request_id,
            )
            raise ValidationError("Invalid folder import batch identifier") from None

    data: bytes | None = None
    try:
        _check_extension(filename)
        max_upload_bytes = settings.max_upload_mb * 1024 * 1024
        data = await _read_upload_file_bounded(file, max_upload_bytes)
        _verify_mime_signature(filename, data)
        if folder_import_id is not None:
            log.info(
                "folder_import_upload operation=upload outcome=started batch_id=%s source_id=%s "
                "filename=%r byte_count=%s request_id=%s",
                folder_import_id,
                source_id,
                filename,
                len(data),
                request_id,
            )
        async with source_document_mutation(SessionLocal, source_id, "document-upload"):
            source = await get_source(session, source_id)
            tenant_id, authorized_project_id, partition_id = await _source_upload_scope(
                session,
                principal=principal,
                source_id=source.id,
                project_id=project_id,
                partition_id=x_continuum_security_partition,
            )
            norm_logical_source_id = (
                compact_logical_source_id(normalize_text(logical_source_id, preserve_code=True))
                if logical_source_id
                else None
            )
            result = await handle_document_upload(
                session,
                tenant_id=tenant_id,
                project_id=authorized_project_id,
                owner_id=principal.subject,
                security_partition_id=partition_id,
                client_token=idempotency_key or f"source-upload-{uuid.uuid4().hex}",
                file_bytes=data,
                original_filename=filename,
                content_type=file.content_type or "application/octet-stream",
                logical_source_id=norm_logical_source_id
                or compact_logical_source_id(f"source:{source.id}:{filename}"),
                source_published_at=source_published_at,
                authority_tier=parsed_authority_tier,
                effective_from=parsed_effective_from,
                scope_tags=parsed_scope_tags,
                knowledge_eligible=parsed_knowledge_eligible,
                job_queue=job_queue,
                source_id=source.id,
                engine_manager=engine_manager,
            )
            document = await session.get(Document, result.document_id)
            if document is None:
                raise NotFoundError("Document not found after ingestion")
            if response is not None and result.is_duplicate:
                response.status_code = status.HTTP_200_OK
    except ApiError as exc:
        if folder_import_id is not None:
            log.warning(
                "folder_import_upload operation=upload outcome=rejected batch_id=%s source_id=%s "
                "filename=%r byte_count=%s request_id=%s error_class=%s",
                folder_import_id,
                source_id,
                filename,
                len(data) if data is not None else "unknown",
                request_id,
                type(exc).__name__,
            )
        raise

    if folder_import_id is not None:
        log.info(
            "folder_import_upload operation=upload outcome=accepted batch_id=%s source_id=%s "
            "filename=%r byte_count=%s document_id=%s request_id=%s",
            folder_import_id,
            source_id,
            filename,
            len(data),
            document.id,
            request_id,
        )
    return DocumentOut.model_validate(document)


@router.post("/ingest", response_model=DocumentOut, status_code=201)
async def ingest(
    source_id: str,
    body: IngestRequest,
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    x_continuum_security_partition: str | None = Header(None, alias="X-Continuum-Security-Partition"),
    _user: User = Depends(get_current_user_or_connector),
    principal: VerifiedPrincipal = Depends(require_principal_assertion),
    session: AsyncSession = Depends(get_session),
    job_queue: JobQueue | None = Depends(get_job_queue),
    engine_manager: EngineManager | None = Depends(get_optional_engine_manager),
) -> DocumentOut:
    """Unified ingestion endpoint: external systems continuously push text or messages into source."""
    async with source_document_mutation(SessionLocal, source_id, "document-ingest"):
        source = await get_source(session, source_id)
        tenant_id, project_id, partition_id = await _source_upload_scope(
            session,
            principal=principal,
            source_id=source.id,
            project_id=body.project_id,
            partition_id=x_continuum_security_partition,
        )
        norm_messages = None
        if body.messages:
            norm_messages = []
            for m in body.messages:
                d = m.model_dump()
                if isinstance(d.get("text"), str):
                    d["text"] = normalize_text(d["text"], preserve_code=True)
                if isinstance(d.get("author"), str):
                    d["author"] = normalize_text(d["author"])
                norm_messages.append(d)
        document = await ingest_content(
            session,
            source,
            tenant_id=tenant_id,
            project_id=project_id,
            owner_id=principal.subject,
            security_partition_id=partition_id,
            client_token=idempotency_key or f"source-ingest-{uuid.uuid4().hex}",
            text=normalize_text(body.text, preserve_code=True) if body.text else None,
            title=normalize_text(body.title) if body.title else None,
            messages=norm_messages,
            logical_source_id=(
                normalize_text(body.logical_source_id, preserve_code=True) if body.logical_source_id else None
            ),
            source_published_at=body.source_published_at,
            authority_tier=body.authority_tier,
            effective_from=body.effective_from,
            scope_tags=body.scope_tags,
            job_queue=job_queue,
            engine_manager=engine_manager,
        )
    return DocumentOut.model_validate(document)


@router.patch("/{document_id}/metadata", response_model=DocumentMetadataPatchResponse)
async def patch_source_document_metadata(
    source_id: str,
    document_id: str,
    payload: DocumentMetadataPatchRequest,
    _user: User = Depends(get_current_user_or_connector),
    principal: VerifiedPrincipal = Depends(require_principal_assertion),
    session: AsyncSession = Depends(get_session),
    job_queue: JobQueue | None = Depends(get_job_queue),
    engine_manager: EngineManager | None = Depends(get_optional_engine_manager),
) -> DocumentMetadataPatchResponse:
    """Source-scoped tri-state partial update for document version authority/temporal metadata."""
    source = await get_source(session, source_id)
    doc = await get_public_document(session, source, document_id, principal=principal)
    project_id = doc.project_id or await get_authorized_source_project(
        session,
        principal=principal,
        source_id=source.id,
        project_id=None,
    )
    if not principal.tenant_id or project_id not in principal.allowed_project_ids:
        raise ForbiddenError(
            f"Principal '{principal.subject}' is not authorized to access project '{project_id}'"
        )
    async with source_document_mutation(SessionLocal, source.id, "document-metadata-patch"):
        prepared = await commit_document_version_metadata_patch(
            session,
            tenant_id=principal.tenant_id,
            project_id=project_id,
            document_id=doc.id,
            allowed_partition_ids=principal.allowed_partition_ids,
            version_no=payload.version_no,
            **_patch_metadata_kwargs(payload),
        )
    result = await finalize_document_version_metadata_sync(
        session,
        prepared,
        engine_manager=engine_manager,
        job_queue=job_queue,
    )
    if getattr(prepared.target_ver, "knowledge_eligible", True) is False:
        await bump_revocation_epoch(
            project_id,
            version_ids=[str(prepared.target_ver.id)],
            document_id=doc.id,
            reason="document_metadata_ineligible",
        )
    return result


@router.get("/{document_id}", response_model=DocumentOut)
async def get_(
    source_id: str,
    document_id: str,
    _user: User = Depends(get_current_user_or_connector),
    principal: VerifiedPrincipal = Depends(require_project_read_principal),
    session: AsyncSession = Depends(get_session),
) -> DocumentOut:
    source = await get_source(session, source_id)
    return DocumentOut.model_validate(
        await get_public_document(session, source, document_id, principal=principal)
    )


_ACTIVE_CONTENT_TYPES = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
        "image/svg+xml",
        "application/xml",
        "text/xml",
    }
)
_SAFE_DOWNLOAD_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "sandbox; default-src 'none'",
}


def _safe_media_type(content_type: str | None) -> tuple[str, bool]:
    raw = (content_type or "application/octet-stream").split(";")[0].strip().lower()
    if not raw or raw in _ACTIVE_CONTENT_TYPES:
        return "application/octet-stream", True
    return raw, False


@router.get("/{document_id}/file")
async def get_file(
    source_id: str,
    document_id: str,
    _user: User = Depends(get_current_user),
    principal: VerifiedPrincipal = Depends(require_project_read_principal),
    session: AsyncSession = Depends(get_session),
):
    """Original file download. Always forces attachment + safe MIME for active content."""
    import os

    from fastapi.responses import FileResponse

    from sag_api.core.errors import NotFoundError

    source = await get_source(session, source_id)
    document = await get_public_document(session, source, document_id, principal=principal)
    if document.octx_installation_id:
        raise NotFoundError("OCTX bundle does not contain the original file; inspect parsed content instead")
    if not document.storage_path or not os.path.isfile(document.storage_path):
        raise NotFoundError("Original file does not exist or has been cleaned up")
    media_type, _ = _safe_media_type(document.content_type)
    return FileResponse(
        document.storage_path,
        media_type=media_type,
        filename=document.filename,
        content_disposition_type="attachment",
        headers=dict(_SAFE_DOWNLOAD_HEADERS),
    )


@router.get("/{document_id}/preview")
async def get_preview(
    source_id: str,
    document_id: str,
    _user: User = Depends(get_current_user),
    principal: VerifiedPrincipal = Depends(require_project_read_principal),
    session: AsyncSession = Depends(get_session),
):
    """Return preview directly consumable by browser; text is normalized to UTF-8 while active content is forced to safe attachment."""
    import os

    from fastapi.responses import FileResponse, Response

    source = await get_source(session, source_id)
    document = await get_public_document(session, source, document_id, principal=principal)
    if document.octx_installation_id:
        raise NotFoundError("OCTX bundle does not contain the original file; inspect parsed content instead")
    if not document.storage_path or not os.path.isfile(document.storage_path):
        raise NotFoundError("Original file does not exist or has been cleaned up")
    if is_text_preview(document.filename, document.content_type):
        try:
            decoded = await asyncio.to_thread(read_text_file, document.storage_path)
        except TextDecodingError as error:
            raise ValidationError(f"Failed to identify text preview encoding: {error}") from error
        return Response(
            content=decoded.text,
            media_type="text/plain; charset=utf-8",
            headers={
                "X-Muse-Source-Encoding": decoded.encoding,
                "X-Content-Type-Options": "nosniff",
            },
        )
    media_type, is_active = _safe_media_type(document.content_type)
    return FileResponse(
        document.storage_path,
        media_type=media_type,
        filename=document.filename,
        content_disposition_type="attachment" if is_active else "inline",
        headers=dict(_SAFE_DOWNLOAD_HEADERS) if is_active else {"X-Content-Type-Options": "nosniff"},
    )


@router.get("/{document_id}/parsed")
async def get_parsed(
    source_id: str,
    document_id: str,
    _user: User = Depends(get_current_user),
    principal: VerifiedPrincipal = Depends(require_project_read_principal),
    session: AsyncSession = Depends(get_session),
    engine_manager: EngineManager = Depends(get_engine_manager),
):
    """Return full Markdown saved upon successful ingestion without triggering re-parse on read."""
    from fastapi.responses import Response

    source = await get_source(session, source_id)
    document = await get_public_document(session, source, document_id, principal=principal)
    if document.status != DocumentStatus.READY:
        if document.status == DocumentStatus.FAILED:
            raise ConflictError(document.error or "Document parsing failed, no parsed content available")
        raise ConflictError("Document parsing is still in progress")

    markdown = await resolve_document_parsed_markdown(
        session,
        document=document,
        source=source,
        principal=principal,
        engine_manager=engine_manager,
    )
    if not markdown:
        raise NotFoundError("Parsed content not found, please reprocess the document")
    return Response(content=markdown, media_type="text/markdown")


@router.post("/{document_id}/reprocess", response_model=JobOut)
async def reprocess(
    source_id: str,
    document_id: str,
    _user: User = Depends(get_current_user_or_connector),
    session: AsyncSession = Depends(get_session),
    job_queue: JobQueue = Depends(get_job_queue),
) -> JobOut:
    async with source_document_mutation(SessionLocal, source_id, "document-reprocess"):
        source = await get_source(session, source_id)
        job = await reprocess_document(
            session,
            source,
            document_id,
            job_queue=job_queue,
        )
    return JobOut.model_validate(job)


@router.post("/{document_id}/pause", response_model=JobOut)
async def pause(
    source_id: str,
    document_id: str,
    _user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> JobOut:
    # Pause is a control-plane signal to the worker that currently owns the
    # source lease. Requiring a second lease here would make cooperative pause
    # impossible; the worker observes this flag before its next chunk.
    source = await get_source(session, source_id)
    doc_project_id, doc_version_ids = await _load_doc_revocation_scope(
        session, document_id=document_id
    )
    job = await pause_document(session, source, document_id)
    if doc_project_id:
        await bump_revocation_epoch(
            doc_project_id,
            version_ids=doc_version_ids,
            document_id=document_id,
            reason="document_paused",
        )
    return JobOut.model_validate(job)


@router.post("/{document_id}/resume", response_model=JobOut)
async def resume(
    source_id: str,
    document_id: str,
    _user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    job_queue: JobQueue = Depends(get_job_queue),
) -> JobOut:
    async with source_document_mutation(SessionLocal, source_id, "document-resume"):
        source = await get_source(session, source_id)
        job = await resume_document(session, source, document_id, job_queue=job_queue)
    return JobOut.model_validate(job)


@router.delete("/{document_id}", response_model=Ok)
async def delete_(
    source_id: str,
    document_id: str,
    _user: User = Depends(get_current_user_or_connector),
    session: AsyncSession = Depends(get_session),
    job_queue: JobQueue = Depends(get_job_queue),
) -> Ok:
    async with source_document_mutation(SessionLocal, source_id, "document-delete"):
        source = await get_source(session, source_id)
        doc_project_id, doc_version_ids = await _load_doc_revocation_scope(
            session, document_id=document_id
        )
        await delete_document(
            session,
            source,
            document_id,
            job_queue=job_queue,
        )
    if doc_project_id:
        await bump_revocation_epoch(
            doc_project_id,
            version_ids=doc_version_ids,
            document_id=document_id,
            reason="document_deleted",
        )
    return Ok(detail="Document deleted")


# ============================================================================
# Knowledge Routing RAG: Project-Scoped Document Upload & Status Endpoints
# ============================================================================


@project_router.get(
    "/token-usage",
    summary="Aggregate per-file, per-component, and per-token-type usage and cost for a project",
)
async def get_project_token_usage_endpoint(
    project_id: str,
    principal: VerifiedPrincipal = Depends(require_project_read_principal),
    session: AsyncSession = Depends(get_session),
) -> dict:
    if project_id not in principal.allowed_project_ids or not principal.tenant_id:
        raise ForbiddenError(
            f"Principal '{principal.subject}' is not authorized to access project '{project_id}'"
        )
    from sag_api.core.token_usage import build_project_token_usage_report

    return await build_project_token_usage_report(
        session,
        tenant_id=principal.tenant_id,
        project_id=project_id,
    )
# ============================================================================


@project_router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    summary="Upload a document version with strict idempotency and ACL partition",
)
async def upload_document_version(
    project_id: str,
    response: Response,
    file: UploadFile = File(...),
    source_published_at: datetime | None = Form(None),
    logical_source_id: str | None = Form(None),
    authority_tier: str | None = Form(None),
    effective_from: str | None = Form(None),
    scope_tags: str | None = Form(None),
    knowledge_eligible: str | None = Form(None),
    typed_links: str | None = Form(None),
    idempotency_key: str = Header(..., alias="Idempotency-Key"),
    x_continuum_user_id: str | None = Header(None, alias="X-Continuum-User-Id"),
    x_continuum_security_partition: str | None = Header(None, alias="X-Continuum-Security-Partition"),
    x_continuum_tenant_id: str | None = Header(None, alias="X-Continuum-Tenant-Id"),
    principal: VerifiedPrincipal = Depends(require_project_bff_principal),
    session: AsyncSession = Depends(get_session),
    job_queue: JobQueue | None = Depends(get_job_queue),
    engine_manager: EngineManager | None = Depends(get_optional_engine_manager),
) -> DocumentUploadResponse:
    # Scope check 1: Project membership boundary
    if project_id not in principal.allowed_project_ids:
        raise ForbiddenError(
            f"Principal '{principal.subject}' is not authorized to access project '{project_id}'"
        )

    # The signed assertion is authoritative; compatibility headers may only echo it.
    if x_continuum_user_id and x_continuum_user_id != principal.subject:
        raise ForbiddenError("X-Continuum-User-Id does not match the signed principal")
    if not principal.tenant_id:
        raise ForbiddenError("The signed principal assertion has no tenant scope")
    if x_continuum_tenant_id and x_continuum_tenant_id != principal.tenant_id:
        raise ForbiddenError("X-Continuum-Tenant-Id does not match the signed principal")
    owner_id = principal.subject
    tenant_id = principal.tenant_id

    # Scope check 2: Security partition authorization
    partition = x_continuum_security_partition
    if not partition or not partition.strip():
        if len(principal.allowed_partition_ids) == 1:
            partition = next(iter(principal.allowed_partition_ids))
        else:
            raise ValidationError(
                "X-Continuum-Security-Partition header is required to enforce data isolation"
            )

    if partition not in principal.allowed_partition_ids:
        raise ForbiddenError(
            f"Principal '{principal.subject}' is not authorized for security partition '{partition}'"
        )

    parsed_authority_tier = _parse_authority_tier_form(authority_tier)
    parsed_effective_from = _parse_effective_from_form(effective_from)
    parsed_scope_tags = _parse_scope_tags_form(scope_tags)
    parsed_knowledge_eligible = _parse_knowledge_eligible_form(knowledge_eligible)
    parsed_typed_links = (
        _parse_typed_links_form(typed_links)
        if typed_links is not None and typed_links.strip()
        else None
    )

    filename = _upload_filename(file.filename)
    _check_extension(filename)

    max_upload_bytes = getattr(settings, "max_upload_size_bytes", None) or (settings.max_upload_mb * 1024 * 1024)
    file_bytes = await _read_upload_file_bounded(file, max_upload_bytes)
    _verify_mime_signature(filename, file_bytes)

    result = await handle_document_upload(
        session,
        tenant_id=tenant_id,
        project_id=project_id,
        owner_id=owner_id,
        security_partition_id=partition,
        client_token=idempotency_key,
        file_bytes=file_bytes,
        original_filename=filename,
        content_type=file.content_type or "application/octet-stream",
        logical_source_id=(
            compact_logical_source_id(normalize_text(logical_source_id, preserve_code=True))
            if logical_source_id
            else None
        ),
        source_published_at=source_published_at,
        authority_tier=parsed_authority_tier,
        effective_from=parsed_effective_from,
        scope_tags=parsed_scope_tags,
        knowledge_eligible=parsed_knowledge_eligible,
        typed_links=parsed_typed_links,
        job_queue=job_queue,
        engine_manager=engine_manager,
    )

    if result.is_duplicate:
        response.status_code = status.HTTP_200_OK
    else:
        response.status_code = status.HTTP_201_CREATED

    return result


@project_router.get(
    "/{document_id}/versions/{version_no}/status",
    response_model=DocumentVersionStatusResponse,
    summary="Query fine-grained readiness and stage execution progress for a document version",
)
async def query_document_version_status(
    project_id: str,
    document_id: str,
    version_no: int,
    principal: VerifiedPrincipal = Depends(require_project_bff_principal),
    session: AsyncSession = Depends(get_session),
) -> DocumentVersionStatusResponse:
    if project_id not in principal.allowed_project_ids or not principal.tenant_id:
        raise ForbiddenError(
            f"Principal '{principal.subject}' is not authorized to access project '{project_id}'"
        )
    return await get_document_version_status(
        session,
        project_id=project_id,
        document_id=document_id,
        version_no=version_no,
        principal=LocalVerifiedPrincipal(
            user_id=principal.subject,
            tenant_id=principal.tenant_id,
            allowed_projects=principal.allowed_project_ids,
            allowed_partitions=principal.allowed_partition_ids,
        ),
    )


@project_router.post(
    "/readiness",
    response_model=ProjectDocumentReadinessBatchResponse,
    summary="Read live search readiness for a bounded batch of Project document versions",
)
async def project_document_readiness_batch_endpoint(
    project_id: str,
    payload: ProjectDocumentReadinessBatchRequest,
    principal: VerifiedPrincipal = Depends(require_project_bff_principal),
    session: AsyncSession = Depends(get_session),
) -> ProjectDocumentReadinessBatchResponse:
    if project_id not in principal.allowed_project_ids or not principal.tenant_id:
        raise ForbiddenError("The requested Project is outside the service scope")
    local_principal = LocalVerifiedPrincipal(
        user_id=principal.subject,
        tenant_id=principal.tenant_id,
        allowed_projects=principal.allowed_project_ids,
        allowed_partitions=principal.allowed_partition_ids,
    )
    return await get_project_document_readiness_batch(
        session,
        project_id=project_id,
        documents=payload.documents,
        principal=local_principal,
    )


@project_router.post(
    "/revoke",
    response_model=DocumentRevokeResponse,
    summary="Revoke a project document from search and knowledge indexing",
)
async def revoke_project_document_endpoint(
    project_id: str,
    payload: DocumentRevokeRequest,
    principal: VerifiedPrincipal = Depends(require_project_bff_principal),
    session: AsyncSession = Depends(get_session),
    job_queue: JobQueue | None = Depends(get_job_queue),
    engine_manager: EngineManager | None = Depends(get_engine_manager),
) -> DocumentRevokeResponse:
    if project_id not in principal.allowed_project_ids or not principal.tenant_id:
        raise ForbiddenError(
            f"Principal '{principal.subject}' is not authorized to access project '{project_id}'"
        )
    revoke_result = await revoke_project_document(
        session,
        tenant_id=principal.tenant_id,
        project_id=project_id,
        logical_source_id=payload.logical_source_id,
        document_id=payload.document_id,
        reason=payload.reason,
        engine_manager=engine_manager,
        job_queue=job_queue,
    )
    if (
        (payload.reason or "").strip().upper() == "DOCUMENT_DELETED"
        and revoke_result.document_id
    ):
        try:
            doc, source = await _resolve_project_document_with_source(
                session,
                principal=principal,
                project_id=project_id,
                document_id=revoke_result.document_id,
            )
            async with source_document_mutation(SessionLocal, source.id, "document-delete"):
                await delete_document(
                    session,
                    source,
                    doc.id,
                    job_queue=job_queue,
                )
        except NotFoundError:
            pass
    _, revoked_version_ids = await _load_doc_revocation_scope(
        session,
        document_id=revoke_result.document_id or payload.document_id,
        fallback_project_id=project_id,
    )
    await bump_revocation_epoch(
        project_id,
        version_ids=revoked_version_ids,
        document_id=revoke_result.document_id or payload.document_id,
        reason=payload.reason or "document_revoked",
    )
    return revoke_result


async def _resolve_project_document_with_source(
    session: AsyncSession,
    *,
    principal: VerifiedPrincipal,
    project_id: str,
    document_id: str,
):
    if project_id not in principal.allowed_project_ids or not principal.tenant_id:
        raise ForbiddenError(
            f"Principal '{principal.subject}' is not authorized to access project '{project_id}'"
        )
    doc = await resolve_project_document(
        session,
        tenant_id=principal.tenant_id,
        project_id=project_id,
        document_id_or_logical_id=document_id,
    )
    if not doc.source_id:
        source = await get_or_create_project_source(session, principal.tenant_id, project_id)
        doc.source_id = source.id
        await session.flush()
    else:
        source = await get_authorized_source(
            session, principal=principal, source_id=doc.source_id
        )
        if source is None:
            source = await get_or_create_project_source(
                session, principal.tenant_id, project_id
            )
            if doc.source_id != source.id:
                doc.source_id = source.id
                await session.flush()
    return doc, source


@project_router.post(
    "/{document_id}/pause",
    response_model=JobOut,
    summary="Pause an in-flight ingestion job for a project document",
)
async def pause_project_document_endpoint(
    project_id: str,
    document_id: str,
    principal: VerifiedPrincipal = Depends(require_project_bff_principal),
    session: AsyncSession = Depends(get_session),
) -> JobOut:
    doc, source = await _resolve_project_document_with_source(
        session, principal=principal, project_id=project_id, document_id=document_id
    )
    _, doc_version_ids = await _load_doc_revocation_scope(
        session, document_id=doc.id, fallback_project_id=project_id
    )
    job = await pause_document(session, source, doc.id)
    await bump_revocation_epoch(
        project_id,
        version_ids=doc_version_ids,
        document_id=doc.id,
        reason="document_paused",
    )
    return JobOut.model_validate(job)


@project_router.post(
    "/{document_id}/resume",
    response_model=JobOut,
    summary="Resume a paused ingestion job for a project document",
)
async def resume_project_document_endpoint(
    project_id: str,
    document_id: str,
    principal: VerifiedPrincipal = Depends(require_project_bff_principal),
    session: AsyncSession = Depends(get_session),
    job_queue: JobQueue = Depends(get_job_queue),
) -> JobOut:
    doc, source = await _resolve_project_document_with_source(
        session, principal=principal, project_id=project_id, document_id=document_id
    )
    async with source_document_mutation(SessionLocal, source.id, "document-resume"):
        job = await resume_document(session, source, doc.id, job_queue=job_queue)
    return JobOut.model_validate(job)


@project_router.post(
    "/{document_id}/reprocess",
    response_model=JobOut,
    summary="Reprocess a project document from failed or ready state",
)
async def reprocess_project_document_endpoint(
    project_id: str,
    document_id: str,
    principal: VerifiedPrincipal = Depends(require_project_bff_principal),
    session: AsyncSession = Depends(get_session),
    job_queue: JobQueue = Depends(get_job_queue),
) -> JobOut:
    doc, source = await _resolve_project_document_with_source(
        session, principal=principal, project_id=project_id, document_id=document_id
    )
    async with source_document_mutation(SessionLocal, source.id, "document-reprocess"):
        job = await reprocess_document(
            session,
            source,
            doc.id,
            job_queue=job_queue,
        )
    return JobOut.model_validate(job)



@project_router.get(
    "/{document_id}/versions/{version_no}/chunks",
    response_model=DocumentVersionChunksResponse,
    summary="List extracted canonical chunks for an indexed project document version",
)
async def query_document_version_chunks(
    project_id: str,
    document_id: str,
    version_no: int,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    principal: VerifiedPrincipal = Depends(require_project_bff_principal),
    session: AsyncSession = Depends(get_session),
) -> DocumentVersionChunksResponse:
    if project_id not in principal.allowed_project_ids or not principal.tenant_id:
        raise ForbiddenError(
            f"Principal '{principal.subject}' is not authorized to access project '{project_id}'"
        )
    return await get_document_version_chunks(
        session,
        project_id=project_id,
        document_id=document_id,
        version_no=version_no,
        limit=limit,
        offset=offset,
        principal=LocalVerifiedPrincipal(
            user_id=principal.subject,
            tenant_id=principal.tenant_id,
            allowed_projects=principal.allowed_project_ids,
            allowed_partitions=principal.allowed_partition_ids,
        ),
    )


@project_router.patch(
    "/{document_id}/metadata",
    response_model=DocumentMetadataPatchResponse,
    summary="Update authority_tier, effective_from, or scope_tags on a project document version",
)
async def patch_project_document_metadata(
    project_id: str,
    document_id: str,
    payload: DocumentMetadataPatchRequest,
    x_continuum_tenant_id: str | None = Header(None, alias="X-Continuum-Tenant-Id"),
    principal: VerifiedPrincipal = Depends(require_project_bff_principal),
    session: AsyncSession = Depends(get_session),
    job_queue: JobQueue | None = Depends(get_job_queue),
    engine_manager: EngineManager | None = Depends(get_optional_engine_manager),
) -> DocumentMetadataPatchResponse:
    if project_id not in principal.allowed_project_ids or not principal.tenant_id:
        raise ForbiddenError(
            f"Principal '{principal.subject}' is not authorized to access project '{project_id}'"
        )
    if x_continuum_tenant_id and x_continuum_tenant_id != principal.tenant_id:
        raise ForbiddenError("X-Continuum-Tenant-Id does not match the signed principal")

    doc, source = await _resolve_project_document_with_source(
        session,
        principal=principal,
        project_id=project_id,
        document_id=document_id,
    )
    async with source_document_mutation(SessionLocal, source.id, "document-metadata-patch"):
        prepared = await commit_document_version_metadata_patch(
            session,
            tenant_id=principal.tenant_id,
            project_id=project_id,
            document_id=doc.id,
            allowed_partition_ids=principal.allowed_partition_ids,
            version_no=payload.version_no,
            **_patch_metadata_kwargs(payload),
        )
    result = await finalize_document_version_metadata_sync(
        session,
        prepared,
        engine_manager=engine_manager,
        job_queue=job_queue,
    )
    if getattr(prepared.target_ver, "knowledge_eligible", True) is False:
        await bump_revocation_epoch(
            project_id,
            version_ids=[str(prepared.target_ver.id)],
            document_id=doc.id,
            reason="document_metadata_ineligible",
        )
    return result
