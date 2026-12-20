"""Database models for SAG Knowledge Routing RAG (Phase 0/1+ Foundations).

Defined in accordance with PostgreSQL 16 DDL specification in
phase-0-contracts-and-foundations.md (Pillar 2).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    event,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from sag_api.db.base import Base, UTCDateTime

INELIGIBLE_VERSION_STATUSES: frozenset[str] = frozenset(
    {
        "DRAFT",
        "PENDING_REVIEW",
        "CHANGES_REQUESTED",
        "REJECTED",
        "ARCHIVED",
        "REVOKED",
        "FAILED",
    }
)

INELIGIBLE_SEARCH_STATUSES: frozenset[str] = frozenset(
    {
        "REVOKED",
        "FAILED",
        "INDEX_FAILED",
    }
)

INELIGIBLE_SCOPE_TAG_MARKERS: tuple[str, ...] = (
    "task_note",
    "work_note",
    "draft",
    "pending_review",
    "changes_requested",
    "rejected",
    "archived",
    "revoked",
    "unapproved",
    "ineligible",
)

ELIGIBLE_LOGICAL_SOURCE_PREFIXES: tuple[str, ...] = (
    "continuum:project_document:",
    "continuum:work_report:",
)

INELIGIBLE_LOGICAL_SOURCE_PREFIXES: tuple[str, ...] = (
    "continuum:work_note:",
    "continuum:task_note:",
)


def has_ineligible_scope_tag(scope_tags: Sequence[str] | None) -> bool:
    """Return True if any scope tag carries a draft/task_note/revoked/unapproved marker."""
    if not scope_tags:
        return False
    for raw_tag in scope_tags:
        if not isinstance(raw_tag, str):
            continue
        norm = raw_tag.strip().lower().replace("-", "_").replace(" ", "_")
        if not norm:
            continue
        if any(marker in norm for marker in INELIGIBLE_SCOPE_TAG_MARKERS):
            return True
    return False


def derive_knowledge_eligible(
    *,
    requested: bool | None = None,
    authority_tier: int | None = None,
    scope_tags: Sequence[str] | None = None,
    status: str | None = None,
    search_status: str | None = None,
    is_active: bool = True,
    logical_source_id: str | None = None,
    fail_closed_when_unknown: bool = True,
) -> bool:
    """Authoritatively derive DocumentVersion.knowledge_eligible.

    Hard ineligible guards (inactive doc, Tier >= 4, ineligible scope_tags, ineligible
    lifecycle/search status, or work_note/task_note logical_source_id) ALWAYS fail closed
    to False even if a caller passes ``requested=True``.
    """
    if not is_active:
        return False
    if requested is False:
        return False

    norm_status = str(status or "").strip().upper()
    if norm_status in INELIGIBLE_VERSION_STATUSES:
        return False

    norm_search_status = str(search_status or "").strip().upper()
    if norm_search_status in INELIGIBLE_SEARCH_STATUSES:
        return False

    if (
        authority_tier is not None
        and not isinstance(authority_tier, bool)
        and int(authority_tier) >= 4
    ):
        return False

    if has_ineligible_scope_tag(scope_tags):
        return False

    norm_logical = str(logical_source_id or "").strip().lower()
    if norm_logical and norm_logical.startswith(INELIGIBLE_LOGICAL_SOURCE_PREFIXES):
        return False

    if requested is True:
        return True

    if (
        authority_tier is not None
        and not isinstance(authority_tier, bool)
        and int(authority_tier) in (1, 2, 3)
    ):
        return True

    if norm_logical and norm_logical.startswith(ELIGIBLE_LOGICAL_SOURCE_PREFIXES):
        return True

    return not fail_closed_when_unknown


def _default_document_version_knowledge_eligible(context: Any) -> bool:
    """ORM insert-time fallback for direct DocumentVersion fixtures (DB default remains FALSE)."""
    params = context.get_current_parameters() if context is not None else {}
    return derive_knowledge_eligible(
        requested=None,
        authority_tier=params.get("authority_tier"),
        scope_tags=params.get("scope_tags_json"),
        status=params.get("status"),
        search_status=params.get("search_status"),
        is_active=True,
        fail_closed_when_unknown=False,
    )


class DocumentVersion(Base):
    __tablename__ = "document_versions"
    __table_args__ = (
        UniqueConstraint("document_id", "version_no", name="uq_document_versions_doc_ver"),
        CheckConstraint(
            "authority_tier IS NULL OR (authority_tier >= 1 AND authority_tier <= 4)",
            name="ck_document_versions_authority_tier",
        ),
        Index("idx_document_versions_hash", "file_hash"),
        Index("idx_document_versions_temporal", "valid_from", "valid_to"),
        Index("idx_document_versions_search_status", "search_status"),
        Index("idx_document_versions_knowledge_status", "knowledge_status"),
        Index(
            "idx_document_versions_effective_authority",
            "document_id",
            "effective_from",
            "authority_tier",
        ),
        Index(
            "idx_dv_eligible_ready",
            "document_id",
            "search_status",
            "valid_to",
            postgresql_where=text("knowledge_eligible = TRUE AND status != 'REVOKED'"),
            sqlite_where=text("knowledge_eligible = 1 AND status != 'REVOKED'"),
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True, nullable=False
    )
    version_no: Mapped[int] = mapped_column(Integer, nullable=False)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    supersedes_id: Mapped[str | None] = mapped_column(
        ForeignKey("document_versions.id", ondelete="SET NULL"), nullable=True
    )
    source_published_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    observed_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=lambda: datetime.now(UTC), server_default=func.now(), nullable=False
    )
    ingested_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    valid_from: Mapped[datetime] = mapped_column(
        UTCDateTime(), server_default=func.now(), nullable=False
    )
    valid_to: Mapped[datetime] = mapped_column(
        UTCDateTime(),
        default=lambda: datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(String(32), default="RECEIVED", nullable=False)
    search_status: Mapped[str] = mapped_column(String(32), default="PENDING", nullable=False)
    knowledge_status: Mapped[str] = mapped_column(String(32), default="NOT_STARTED", nullable=False)
    search_ready_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    knowledge_ready_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    authority_tier: Mapped[int | None] = mapped_column(Integer, nullable=True)
    effective_from: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    scope_tags_json: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    knowledge_eligible: Mapped[bool] = mapped_column(
        Boolean,
        default=_default_document_version_knowledge_eligible,
        server_default=text("FALSE"),
        nullable=False,
    )
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), server_default=func.now(), nullable=False
    )


@event.listens_for(DocumentVersion, "init")
def _init_document_version_knowledge_eligible(
    target: DocumentVersion, _args: Any, kwargs: dict[str, Any]
) -> None:
    """Populate knowledge_eligible immediately on ORM instantiation when omitted."""
    if "knowledge_eligible" in kwargs and kwargs["knowledge_eligible"] is not None:
        return
    kwargs["knowledge_eligible"] = derive_knowledge_eligible(
        requested=None,
        authority_tier=kwargs.get("authority_tier"),
        scope_tags=kwargs.get("scope_tags_json"),
        status=kwargs.get("status"),
        search_status=kwargs.get("search_status"),
        is_active=True,
        fail_closed_when_unknown=False,
    )


class SourceSnapshot(Base):
    __tablename__ = "source_snapshots"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_version_id: Mapped[str] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    storage_uri: Mapped[str] = mapped_column(String(1024), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(512), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False)
    byte_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    checksum_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), server_default=func.now(), nullable=False
    )


class IngestionRun(Base):
    __tablename__ = "ingestion_runs"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id", "project_id", "idempotency_key",
            name="uq_ingestion_runs_tenant_project_idempotency"
        ),
        Index("idx_ingestion_runs_tenant_project", "tenant_id", "project_id"),
        Index("idx_ingestion_runs_content_hash", "tenant_id", "project_id", "content_hash"),
        Index("idx_ingestion_runs_research_task", "research_task_id"),
        Index("idx_ingestion_runs_status", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    document_version_id: Mapped[str] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    idempotency_key: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    content_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    research_task_id: Mapped[str | None] = mapped_column(
        ForeignKey("research_tasks.id", ondelete="SET NULL"), nullable=True
    )
    current_stage: Mapped[str] = mapped_column(String(32), default="RECEIVE", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="QUEUED", nullable=False)
    attempt_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    error_layer: Mapped[str | None] = mapped_column(String(32), nullable=True)
    error_stage: Mapped[str | None] = mapped_column(String(32), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), server_default=func.now(), nullable=False
    )


class UploadIdempotencyKey(Base):
    """Bind retry keys to the original run, including content-duplicate uploads."""

    __tablename__ = "upload_idempotency_keys"

    tenant_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    idempotency_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        ForeignKey("ingestion_runs.id", ondelete="CASCADE"), nullable=False
    )


class StageRun(Base):
    __tablename__ = "stage_runs"
    __table_args__ = (
        Index("idx_stage_runs_run_stage", "run_id", "stage"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        ForeignKey("ingestion_runs.id", ondelete="CASCADE"), index=True, nullable=False
    )
    stage: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(),
        default=lambda: datetime.now(UTC),
        server_default=func.now(),
        nullable=False,
    )


class CanonicalBlock(Base):
    __tablename__ = "canonical_blocks"
    __table_args__ = (
        UniqueConstraint("document_version_id", "ordinal", name="uq_canonical_blocks_ordinal"),
        Index("idx_canonical_blocks_hash", "content_hash"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_version_id: Mapped[str] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    block_type: Mapped[str] = mapped_column(String(32), nullable=False)  # paragraph, heading, table, code
    page_from: Mapped[int] = mapped_column(Integer, nullable=False)
    page_to: Mapped[int] = mapped_column(Integer, nullable=False)
    section_path: Mapped[str] = mapped_column(String(512), nullable=False)
    source_anchor: Mapped[str | None] = mapped_column(String(256), nullable=True)
    normalized_text: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    is_boilerplate: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="0", nullable=False
    )
    dedup_signature_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), server_default=func.now(), nullable=False
    )


class SearchUnit(Base):
    __tablename__ = "search_units"
    __table_args__ = (
        Index("idx_search_units_version", "document_version_id"),
        Index("idx_search_units_security", "security_partition_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_version_id: Mapped[str] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"), nullable=False
    )
    block_from_id: Mapped[str] = mapped_column(
        ForeignKey("canonical_blocks.id", ondelete="CASCADE"), nullable=False
    )
    block_to_id: Mapped[str] = mapped_column(
        ForeignKey("canonical_blocks.id", ondelete="CASCADE"), nullable=False
    )
    security_partition_id: Mapped[str] = mapped_column(String(64), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    page_from: Mapped[int] = mapped_column(Integer, nullable=False)
    page_to: Mapped[int] = mapped_column(Integer, nullable=False)
    section_path: Mapped[str] = mapped_column(String(512), nullable=False)
    char_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    char_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    text_snapshot: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), server_default=func.now(), nullable=False
    )


class KnowledgeGraphEdge(Base):
    __tablename__ = "knowledge_graph_edges"
    __table_args__ = (
        UniqueConstraint("source_unit_id", "target_unit_id", "edge_type", name="uq_knowledge_graph_edges_pair_type"),
        Index("idx_knowledge_graph_edges_project", "project_id"),
        Index("idx_knowledge_graph_edges_source", "source_unit_id"),
        Index("idx_knowledge_graph_edges_target", "target_unit_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    source_unit_id: Mapped[str] = mapped_column(ForeignKey("search_units.id", ondelete="CASCADE"), nullable=False)
    target_unit_id: Mapped[str] = mapped_column(ForeignKey("search_units.id", ondelete="CASCADE"), nullable=False)
    edge_type: Mapped[str] = mapped_column(String(32), nullable=False)
    weight: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    calibrated_weight: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), server_default=func.now(), nullable=False
    )


class ProjectSearchState(Base):
    __tablename__ = "project_search_state"

    project_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    slot_a_tree_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    slot_b_tree_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    active_routing_slot: Mapped[str] = mapped_column(String(16), default="SLOT_A", nullable=False)
    active_tree_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    previous_tree_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    active_search_epoch: Mapped[int] = mapped_column(BigInteger, default=1, nullable=False)
    last_switched_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), server_default=func.now(), nullable=False
    )


class TreeManifest(Base):
    __tablename__ = "tree_manifests"
    __table_args__ = (
        Index("idx_tree_manifests_project", "project_id", "status"),
    )

    tree_version: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    config_version: Mapped[str] = mapped_column(String(32), nullable=False)
    node_count: Mapped[int] = mapped_column(Integer, nullable=False)
    leaf_count: Mapped[int] = mapped_column(Integer, nullable=False)
    max_leaf_size: Mapped[int] = mapped_column(Integer, nullable=False)
    giant_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    routing_recall_at_k: Mapped[float] = mapped_column(Float, nullable=False)
    escape_win_rate: Mapped[float] = mapped_column(Float, nullable=False)
    acl_blackhole_rate: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="INACTIVE", nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    manifest_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), server_default=func.now(), nullable=False
    )


class TreeSnapshotLease(Base):
    __tablename__ = "tree_snapshot_leases"
    __table_args__ = (
        Index("idx_tree_snapshot_leases_slot_expiry", "project_id", "routing_slot", "expires_at"),
    )

    request_snapshot_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    routing_slot: Mapped[str] = mapped_column(String(16), nullable=False)
    tree_version: Mapped[str] = mapped_column(String(64), nullable=False)
    search_epoch: Mapped[int] = mapped_column(BigInteger, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), server_default=func.now(), nullable=False
    )


class TreeRoutingProfile(Base):
    __tablename__ = "tree_routing_profiles"
    __table_args__ = (
        Index(
            "idx_tree_routing_profiles_version_scope",
            "project_id",
            "tree_version",
            "source_id",
            "document_version_id",
            "partition_id",
        ),
    )

    project_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tree_version: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    document_version_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    partition_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    node_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    parent_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    is_leaf: Mapped[bool] = mapped_column(Boolean, nullable=False)
    accessible_unit_count: Mapped[int] = mapped_column(Integer, nullable=False)
    sparse_json: Mapped[list] = mapped_column(JSON, nullable=False)
    entities_json: Mapped[list] = mapped_column(JSON, nullable=False)
    profile_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
