"""Global retrieval over ACL-scoped, manifest-verified Phase 2C SearchUnits."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import threading
import time
import unicodedata
from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, Protocol
from weakref import WeakKeyDictionary

import httpx
import regex
from sqlalchemy import func, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from sag_api.core.config import settings
from sag_api.core.db import SessionLocal
from sag_api.core.errors import ServiceUnavailableError
from sag_api.core.logging import get_logger
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.core.text_utils import normalize_text
from sag_api.db.models import (
    CanonicalBlock,
    Document,
    DocumentVersion,
    IngestionRun,
    Job,
    KnowledgeGraphBuild,
    KnowledgeGraphEdge,
    KnowledgeUnit,
    KnowledgeUnitEdge,
    ProjectSearchState,
    SearchUnit,
    SourceProjectMapping,
    StageRun,
    TreeManifest,
    TypedEntityLink,
)
from sag_api.enums import DocumentStatus, JobStatus, JobType, normalize_scope_tags
from sag_api.sag import RetrievedSection, SearchOutcome
from sag_api.sag.search_unit_store import (
    SearchIndexUnavailable,
    SearchUnitHit,
    SearchUnitQdrantStore,
    build_search_filter,
    build_sparse_query_vector,
)
from sag_api.services.knowledge_quality_persistence import record_query_demand
from sag_api.services.propagation_engine import (
    PropagatedCandidate,
    PropagationKU,
    ScopePropagationGraph,
    TypedEdgeRecord,
    _get_setting_float,
    _get_setting_int,
    assess_coverage_gap,
    build_scope_propagation_graph,
    fuse_propagated_channels,
    resolve_channel_weights,
    resolve_negative_authority_propagation,
    run_bm25_residual_propagation,
    run_directed_typed_propagation,
    run_soft_bipartite_propagation,
)
from sag_api.services.query_routing_service import (
    RouteDecision,
    capture_routing_decisions,
    routing_scope_for_group,
    scope_fingerprint,
)
from sag_api.services.query_strategy_planner import QueryStrategyPlan, plan_query, promote_multi_hop
from sag_api.services.revocation_guard import (
    capture_revocation_epoch_snapshot,
)
from sag_api.services.search_index_service import (
    QWEN3_QUERY_INSTRUCT,
    format_query_for_embedding,
)
from sag_api.services.unit_supersession_overlay import (
    SupersededUnitInfo,
    compute_scope_supersession_digest,
    load_active_conflict_unit_ids_for_scope,
    load_superseded_unit_ids_for_scope,
)

log = get_logger("search_units")
_routed_query_demand_tasks: set[asyncio.Task[None]] = set()
_selection_slots = WeakKeyDictionary()


async def _select_diverse_sections(
    query,
    candidates,
    *,
    limit,
    deadline,
    per_document_limit: int | None = None,
    multi_hop: bool | None = None,
    entities: tuple[str, ...] | list[str] = (),
    temporal_mode: str | None = None,
):
    """Keep evidence scoring off the API loop and stop it when its request ends."""
    from sag_api.services.retrieval_service import select_diverse_sections

    loop = asyncio.get_running_loop()
    slot = _selection_slots.setdefault(loop, asyncio.Semaphore(max(1, settings.search_source_concurrency)))
    async with asyncio.timeout_at(deadline):
        await slot.acquire()
        try:
            cancelled = threading.Event()
            task = asyncio.create_task(asyncio.to_thread(
                select_diverse_sections,
                query,
                candidates,
                limit=limit,
                per_document_limit=per_document_limit,
                multi_hop=multi_hop,
                entities=entities,
                temporal_mode=temporal_mode,
                _cancelled=cancelled,
            ))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled.set()
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                if not task.cancelled():
                    task.exception()
                raise
        finally:
            slot.release()


_CONTINUUM_PUBLIC_DOC_ID_RE = re.compile(
    r"^(?:continuum:(project_document|work_report|work_note):|(project-document):)?([0-9a-fA-F]{24})\Z"
)


def _resolve_public_source_ref(logical_source_id: object) -> tuple[str | None, str | None]:
    """Extract (source_kind, public_source_id) for Continuum documents, work reports, and task notes (E2E-INT-011)."""
    if isinstance(logical_source_id, str) and logical_source_id.strip():
        matched = _CONTINUUM_PUBLIC_DOC_ID_RE.fullmatch(logical_source_id.strip())
        if matched:
            raw_kind = matched.group(1) or ("project_document" if matched.group(2) else None)
            return raw_kind, matched.group(3).lower()
    return None, None


def _resolve_public_document_id(logical_source_id: object) -> str | None:
    _kind, public_id = _resolve_public_source_ref(logical_source_id)
    return public_id


_INELIGIBLE_VERSION_STATUSES = (
    "REVOKED",
    "DRAFT",
    "PENDING_REVIEW",
    "CHANGES_REQUESTED",
    "REJECTED",
    "ARCHIVED",
)


def _principal_cache_scope(principal: VerifiedPrincipal | None) -> tuple[Any, ...] | None:
    if principal is None:
        return None
    return (
        str(principal.tenant_id or ""),
        str(principal.organization_id or ""),
        str(principal.subject or ""),
        tuple(sorted(principal.allowed_project_ids)),
        tuple(sorted(principal.allowed_partition_ids)),
    )


def _verify_selection_scope(
    version_ids,
    previous,
    refreshed,
    *,
    selected_unit_ids: set[str] | frozenset[str] | list[str] | tuple[str, ...] = (),
    superseded_unit_ids: set[str] | frozenset[str] | Mapping[str, Any] | None = None,
):
    fields = ("source_id", "project_id", "tenant_id", "partition_id", "acl_mapping_version",
              "ingestion_run_id", "index_stage_run_id", "search_manifest_checksum")
    if any(
        vid not in previous
        or vid not in refreshed
        or any(getattr(previous[vid], key) != getattr(refreshed[vid], key) for key in fields)
        or getattr(previous[vid], "knowledge_eligible", True)
        != getattr(refreshed[vid], "knowledge_eligible", True)
        or getattr(refreshed[vid], "knowledge_eligible", True) is not True
        for vid in version_ids
    ):
        raise ServiceUnavailableError("Search scope changed during evidence selection")
    if superseded_unit_ids and any(uid in superseded_unit_ids for uid in selected_unit_ids):
        raise ServiceUnavailableError("Search scope changed during evidence selection")


class SearchableSource(Protocol):
    id: str
    name: str
    sag_source_config_id: str


@dataclass(frozen=True, slots=True)
class _ReadyVersion:
    document_version_id: str
    source_id: str
    project_id: str
    tenant_id: str
    partition_id: str
    source: SearchableSource
    acl_mapping_version: int = 0
    ingestion_run_id: str = ""
    index_stage_run_id: str = ""
    search_manifest_checksum: str = ""
    valid_to: datetime | None = None
    is_superseded: bool = False
    document_id: str = ""
    authority_tier: int | None = None
    effective_from: datetime | None = None
    scope_tags: tuple[str, ...] = ()
    logical_source_id: str | None = None
    supersedes_id: str | None = None
    filename: str = ""
    knowledge_eligible: bool = True


@dataclass(frozen=True, slots=True)
class _SearchGroup:
    project_id: str
    tenant_id: str
    partition_id: str
    source: SearchableSource
    versions: tuple[str, ...]
    acl_mapping_version: int = 0
    search_index_versions: tuple[tuple[str, str, str, str], ...] = ()

    @property
    def scope_key(self) -> tuple[str, str, str, str]:
        return (self.project_id, self.source.id, self.tenant_id, self.partition_id)


async def _record_routed_query_demand(
    groups: list[_SearchGroup],
    decisions: dict[tuple[str, str, str, str], RouteDecision],
) -> None:
    """Persist selected node counts without retaining query text or mismatched scopes."""
    by_scope: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    for group in groups:
        route = decisions.get(group.scope_key)
        if (
            route is None
            or not route.routed
            or not route.selected_nodes
            or route.project_id != group.project_id
            or not route.tree_version
            or route.acl_scope_fingerprint != scope_fingerprint(routing_scope_for_group(group))
        ):
            continue
        scope = (
            group.tenant_id,
            group.project_id,
            group.partition_id,
            route.tree_version,
        )
        by_scope[scope].update(node_id for node_id in route.selected_nodes if node_id)
    if not by_scope:
        return
    try:
        async with asyncio.timeout(settings.search_source_timeout):
            async with SessionLocal() as session:
                occurred_at = datetime.now(UTC)
                for (tenant_id, project_id, partition_id, tree_version), node_ids in sorted(by_scope.items()):
                    await record_query_demand(
                        session,
                        tenant_id=tenant_id,
                        project_id=project_id,
                        security_partition_id=partition_id,
                        tree_version=tree_version,
                        node_ids=tuple(sorted(node_ids)),
                        occurred_at=occurred_at,
                    )
                await session.commit()
    except Exception as error:  # noqa: BLE001 - demand recording must never break retrieval
        log.warning("knowledge query demand write failed error_type=%s", type(error).__name__)


def _finish_routed_query_demand(task: asyncio.Task[None]) -> None:
    _routed_query_demand_tasks.discard(task)
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        log.warning("knowledge query demand task failed error_type=%s", type(error).__name__)


def _schedule_routed_query_demand(
    groups: list[_SearchGroup],
    decisions: dict[tuple[str, str, str, str], RouteDecision],
) -> None:
    """Write approximate demand off the search response path."""
    task = asyncio.create_task(
        _record_routed_query_demand(groups, decisions),
        name="sag-routed-query-demand",
    )
    _routed_query_demand_tasks.add(task)
    task.add_done_callback(_finish_routed_query_demand)


def _verified_manifest(metrics: Any, *, project_id: str) -> bool:
    if not isinstance(metrics, dict) or metrics.get("manifest_verified") is not True:
        return False
    expected_collection = f"search_units_{project_id}"
    if metrics.get("collection_name") != expected_collection:
        return False
    count_names = (
        "search_unit_count",
        "pg_count",
        "qdrant_count",
        "qdrant_indexed_count",
    )
    counts = [metrics.get(name) for name in count_names]
    if any(type(value) is not int or value < 0 for value in counts):
        return False
    unit_count, pg_count, qdrant_count, indexed_count = counts
    checksum = metrics.get("manifest_checksum")
    qdrant_checksum = metrics.get("qdrant_checksum")
    checksums_are_sha256 = all(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
        for value in (checksum, qdrant_checksum)
    )
    return (
        unit_count > 0
        and unit_count == pg_count == qdrant_count == indexed_count
        and checksums_are_sha256
        and checksum == qdrant_checksum
    )


_STAGE_CLOCK_SKEW_TOLERANCE = timedelta(seconds=1)


def _as_utc(value: datetime | None) -> datetime | None:
    if not isinstance(value, datetime):
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _min_utc(a: datetime | None, b: datetime | None) -> datetime | None:
    a_utc = _as_utc(a)
    b_utc = _as_utc(b)
    if a_utc is None:
        return b_utc
    if b_utc is None:
        return a_utc
    return a_utc if a_utc <= b_utc else b_utc


def _overlay_fingerprint_from_state(
    superseded_units: Mapping[str, SupersededUnitInfo],
    active_conflict_unit_ids: frozenset[str] | set[str],
) -> str:
    """Compute a deterministic 16-char hex digest matching compute_scope_supersession_digest."""
    if not superseded_units and not active_conflict_unit_ids:
        return "none"
    canonical_payload = {
        "superseded": [
            [
                info.loser_unit_id,
                info.winner_unit_id,
                info.winner_version_id,
                info.winner_document_id,
                info.effective_valid_to.isoformat() if info.effective_valid_to is not None else "",
                info.resolution_id,
            ]
            for info in sorted(
                superseded_units.values(),
                key=lambda item: (item.loser_unit_id, item.resolution_id, item.winner_unit_id),
            )
        ],
        "conflicts": sorted(active_conflict_unit_ids),
    }
    raw = json.dumps(canonical_payload, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _apply_unit_overlay_to_section(
    sec_template: RetrievedSection,
    *,
    superseded_units: Mapping[str, SupersededUnitInfo],
    active_conflict_unit_ids: frozenset[str] | set[str],
    include_unit_superseded: bool,
    extra_updates: dict[str, Any] | None = None,
) -> RetrievedSection | None:
    """Return a stamped model_copy or None if suppressed. Never mutates sec_template."""
    u_id = str(sec_template.search_unit_id or sec_template.chunk_id or "")
    sup_info = superseded_units.get(u_id) if u_id else None
    if sup_info is not None and not include_unit_superseded:
        return None
    updates: dict[str, Any] = dict(extra_updates or {})
    if sup_info is not None:
        updates["is_superseded"] = True
        updates["conflict_status"] = "SUPERSEDED_BY_UNIT"
        updates["valid_to"] = _min_utc(sec_template.valid_to, sup_info.effective_valid_to)
    elif u_id and u_id in active_conflict_unit_ids:
        updates["conflict_status"] = "ACTIVE_CONFLICT"
    return sec_template.model_copy(update=updates) if updates else sec_template.model_copy()


def _stage_belongs_to_current_attempt(
    attempt_started_at: datetime | None,
    stage: StageRun,
    *,
    attempt_count: int | None = None,
) -> bool:
    """A retry invalidates older SUCCESS manifests while absorbing <=1s DB/SQLite clock skew."""
    if attempt_started_at is None or stage.created_at is None:
        return False
    if attempt_count is not None and isinstance(stage.metrics_json, dict):
        stage_attempt = stage.metrics_json.get("attempt_count")
        if (
            isinstance(stage_attempt, int)
            and not isinstance(stage_attempt, bool)
            and stage_attempt != attempt_count
        ):
            return False
    attempt_utc = _as_utc(attempt_started_at)
    stage_utc = _as_utc(stage.created_at)
    if attempt_utc is None or stage_utc is None:
        return False
    return (stage_utc + _STAGE_CLOCK_SKEW_TOLERANCE) >= attempt_utc


async def _load_current_ready_versions(
    session: AsyncSession,
    sources: list[SearchableSource],
    principal: VerifiedPrincipal,
    *,
    version_ids: set[str] | list[str] | tuple[str, ...] | None = None,
    include_superseded: bool = False,
    reference_time: datetime | None = None,
    include_ineligible: bool = False,
) -> dict[str, _ReadyVersion]:
    try:
        return await _load_current_ready_versions_checked(
            session,
            sources,
            principal,
            version_ids=version_ids,
            include_superseded=include_superseded,
            reference_time=reference_time,
            include_ineligible=include_ineligible,
        )
    except SQLAlchemyError as error:
        log.warning("canonical scope lookup unavailable error_type=%s", type(error).__name__)
        raise ServiceUnavailableError("Canonical search authorization is unavailable") from error


async def grep_search_unit_blocks(
    session: AsyncSession,
    sources: list[SearchableSource],
    pattern: str,
    *,
    principal: VerifiedPrincipal,
    limit: int,
) -> list[CanonicalBlock]:
    """Find literal text in every currently searchable, ACL-scoped canonical block."""
    reference_time = datetime.now(UTC)
    versions = await _load_current_ready_versions(
        session,
        sources,
        principal,
        reference_time=reference_time,
    )
    if not versions:
        return []

    scoped_source_ids = sorted({source.id for source in sources})
    scoped_tenants = sorted({v.tenant_id for v in versions.values() if v.tenant_id})
    scoped_projects = sorted({v.project_id for v in versions.values() if v.project_id})
    principal_partitions = sorted(principal.allowed_partition_ids)
    try:
        hidden_document_ids = await _hidden_reprocess_document_ids(session, scoped_source_ids)
    except SQLAlchemyError as error:
        log.warning("canonical literal search unavailable error_type=%s", type(error).__name__)
        raise ServiceUnavailableError("Canonical literal search is unavailable") from error

    superseded_units = await load_superseded_unit_ids_for_scope(
        session,
        loser_version_ids=sorted(versions),
        tenant_ids=scoped_tenants,
        project_ids=scoped_projects,
        allowed_partitions=principal_partitions,
        reference_time=reference_time,
        organization_id=principal.organization_id,
        allowed_source_ids=scoped_source_ids,
        hidden_document_ids=hidden_document_ids,
    )

    escaped = pattern.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    try:
        predicates: list[Any] = [
            CanonicalBlock.document_version_id.in_(sorted(versions)),
            CanonicalBlock.normalized_text.ilike(f"%{escaped}%", escape="\\"),
        ]
        if superseded_units:
            superseded_unit_ids = sorted(superseded_units)
            loser_vid_rows = (
                await session.scalars(
                    select(SearchUnit.document_version_id)
                    .where(
                        SearchUnit.id.in_(superseded_unit_ids),
                        SearchUnit.document_version_id.in_(sorted(versions)),
                    )
                    .distinct()
                )
            ).all()
            superseded_loser_vids = sorted({str(vid) for vid in loser_vid_rows if vid})
            if superseded_loser_vids:
                active_su = aliased(SearchUnit)
                b_from = aliased(CanonicalBlock)
                b_to = aliased(CanonicalBlock)
                active_unit_covers_block = (
                    select(active_su.id)
                    .join(b_from, b_from.id == active_su.block_from_id)
                    .join(b_to, b_to.id == active_su.block_to_id)
                    .where(
                        active_su.document_version_id == CanonicalBlock.document_version_id,
                        active_su.security_partition_id.in_(principal_partitions),
                        active_su.id.notin_(superseded_unit_ids),
                        b_from.document_version_id == active_su.document_version_id,
                        b_to.document_version_id == active_su.document_version_id,
                        b_from.ordinal <= CanonicalBlock.ordinal,
                        b_to.ordinal >= CanonicalBlock.ordinal,
                    )
                    .exists()
                )
                predicates.append(
                    or_(
                        CanonicalBlock.document_version_id.notin_(superseded_loser_vids),
                        active_unit_covers_block,
                    )
                )
        rows = await session.scalars(
            select(CanonicalBlock)
            .where(*predicates)
            .order_by(CanonicalBlock.document_version_id, CanonicalBlock.ordinal)
            .limit(limit)
        )
        return list(rows.all())
    except SQLAlchemyError as error:
        log.warning("canonical literal search unavailable error_type=%s", type(error).__name__)
        raise ServiceUnavailableError("Canonical literal search is unavailable") from error


async def grep_search_unit_sections(
    session: AsyncSession,
    sources: list[SearchableSource],
    pattern: str,
    *,
    principal: VerifiedPrincipal,
    limit: int = 12,
    document_filters: Sequence[str] = (),
    max_chars_per_section: int = 2400,
) -> list[RetrievedSection]:
    """Literal ACL- and supersession-safe grep hydrated into verified, citable RetrievedSections."""
    cleaned_pattern = (pattern or "").strip()
    if not cleaned_pattern or not sources:
        return []
    cap = max(1, min(30, int(limit)))
    raw_blocks = await grep_search_unit_blocks(
        session,
        sources,
        cleaned_pattern,
        principal=principal,
        limit=max(cap * 4, 32),
    )
    if not raw_blocks:
        return []

    from sag_api.services.context_expansion_service import _build_section_from_blocks

    source_by_id = {str(s.id): s for s in sources}
    ver_ids = sorted({str(b.document_version_id) for b in raw_blocks if b.document_version_id})
    doc_rows = (
        await session.execute(
            select(DocumentVersion, Document)
            .join(Document, Document.id == DocumentVersion.document_id)
            .where(DocumentVersion.id.in_(ver_ids))
        )
    ).all()
    ver_doc_map: dict[str, tuple[DocumentVersion, Document]] = {
        str(ver.id): (ver, doc) for ver, doc in doc_rows
    }

    norm_doc_filters = tuple(
        unicodedata.normalize("NFC", str(f)).strip().casefold()
        for f in (document_filters or ())
        if str(f or "").strip()
    )

    # Group contiguous/nearby matching blocks per version so table rows or multi-line clauses stay readable.
    blocks_by_ver: dict[str, list[CanonicalBlock]] = defaultdict(list)
    for blk in raw_blocks:
        vid = str(blk.document_version_id)
        pair = ver_doc_map.get(vid)
        if pair is None:
            continue
        _ver, doc = pair
        if norm_doc_filters:
            fname = unicodedata.normalize("NFC", str(doc.filename or "")).casefold()
            if not any(flt in fname for flt in norm_doc_filters):
                continue
        blocks_by_ver[vid].append(blk)

    if not blocks_by_ver:
        return []

    # Resolve covering SearchUnit ids where available so follow-up expand_evidence works on grep hits.
    matched_vids = sorted(blocks_by_ver)
    principal_partitions = sorted(principal.allowed_partition_ids)
    su_from = aliased(CanonicalBlock)
    su_to = aliased(CanonicalBlock)
    su_rows = (
        await session.execute(
            select(SearchUnit.id, SearchUnit.document_version_id, su_from.ordinal, su_to.ordinal)
            .join(su_from, su_from.id == SearchUnit.block_from_id)
            .join(su_to, su_to.id == SearchUnit.block_to_id)
            .where(
                SearchUnit.document_version_id.in_(matched_vids),
                SearchUnit.security_partition_id.in_(principal_partitions),
            )
        )
    ).all()
    su_ranges_by_ver: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for su_id, su_vid, lo_ord, hi_ord in su_rows:
        su_ranges_by_ver[str(su_vid)].append((int(lo_ord), int(hi_ord), str(su_id)))

    sections: list[RetrievedSection] = []
    for vid in matched_vids:
        ver, doc = ver_doc_map[vid]
        source = source_by_id.get(str(doc.source_id or ""))
        if source is None:
            continue
        ordered = sorted(blocks_by_ver[vid], key=lambda b: int(b.ordinal))
        clusters: list[list[CanonicalBlock]] = []
        for blk in ordered:
            if clusters and int(blk.ordinal) - int(clusters[-1][-1].ordinal) <= 2:
                clusters[-1].append(blk)
            else:
                clusters.append([blk])

        ver_su_ranges = su_ranges_by_ver.get(vid, ())
        for cluster in clusters:
            lo = int(cluster[0].ordinal)
            hi = int(cluster[-1].ordinal)
            covering_su_id: str | None = None
            for su_lo, su_hi, su_id in ver_su_ranges:
                if su_lo <= lo and hi <= su_hi:
                    covering_su_id = su_id
                    break
                if su_lo <= hi and lo <= su_hi and covering_su_id is None:
                    covering_su_id = su_id
            section, _ = _build_section_from_blocks(
                cluster,
                doc=doc,
                ver=ver,
                source=source,
                unit_id=covering_su_id or f"grep:{vid}:{lo}-{hi}",
                max_chars=max_chars_per_section,
            )
            sections.append(
                section.model_copy(
                    update={
                        "score": 1.0,
                        "rank": len(sections) + 1,
                        "evidence_role": "EXACT_MATCH",
                    }
                )
            )
            if len(sections) >= cap:
                return sections
    return sections


async def query_unit_lineage(
    session: AsyncSession,
    sources: list[SearchableSource],
    *,
    principal: VerifiedPrincipal,
    unit_ids: Sequence[str] = (),
    version_ids: Sequence[str] = (),
    limit: int = 12,
) -> tuple[list[dict[str, Any]], list[RetrievedSection]]:
    """Query ACL-scoped SUPERSEDES / CONTRADICTS edges and hydrate counterpart sections."""
    clean_unit_ids = sorted({str(u).strip() for u in (unit_ids or ()) if str(u).strip()})
    clean_version_ids = sorted({str(v).strip() for v in (version_ids or ()) if str(v).strip()})
    if not sources or (not clean_unit_ids and not clean_version_ids):
        return [], []
    if not principal.tenant_id or not principal.allowed_partition_ids:
        return [], []

    current_versions = await _load_current_ready_versions(
        session,
        sources,
        principal,
        include_superseded=True,
    )
    if not current_versions:
        return [], []

    allowed_vids = sorted(current_versions)
    allowed_partitions = sorted(principal.allowed_partition_ids)
    src_su = aliased(SearchUnit)
    tgt_su = aliased(SearchUnit)
    src_b_from = aliased(CanonicalBlock)
    src_b_to = aliased(CanonicalBlock)
    tgt_b_from = aliased(CanonicalBlock)
    tgt_b_to = aliased(CanonicalBlock)

    match_clauses: list[Any] = []
    if clean_unit_ids:
        match_clauses.append(KnowledgeGraphEdge.source_unit_id.in_(clean_unit_ids))
        match_clauses.append(KnowledgeGraphEdge.target_unit_id.in_(clean_unit_ids))
    if clean_version_ids:
        match_clauses.append(src_su.document_version_id.in_(clean_version_ids))
        match_clauses.append(tgt_su.document_version_id.in_(clean_version_ids))

    try:
        rows = (
            await session.execute(
                select(
                    KnowledgeGraphEdge.id,
                    KnowledgeGraphEdge.edge_type,
                    KnowledgeGraphEdge.source_unit_id,
                    KnowledgeGraphEdge.target_unit_id,
                    src_su.document_version_id,
                    src_su.security_partition_id,
                    src_b_from.ordinal,
                    src_b_to.ordinal,
                    tgt_su.document_version_id,
                    tgt_su.security_partition_id,
                    tgt_b_from.ordinal,
                    tgt_b_to.ordinal,
                )
                .join(src_su, src_su.id == KnowledgeGraphEdge.source_unit_id)
                .join(tgt_su, tgt_su.id == KnowledgeGraphEdge.target_unit_id)
                .join(src_b_from, src_b_from.id == src_su.block_from_id)
                .join(src_b_to, src_b_to.id == src_su.block_to_id)
                .join(tgt_b_from, tgt_b_from.id == tgt_su.block_from_id)
                .join(tgt_b_to, tgt_b_to.id == tgt_su.block_to_id)
                .where(
                    KnowledgeGraphEdge.edge_type.in_(("SUPERSEDES", "CONTRADICTS")),
                    src_su.document_version_id.in_(allowed_vids),
                    tgt_su.document_version_id.in_(allowed_vids),
                    src_su.security_partition_id.in_(allowed_partitions),
                    tgt_su.security_partition_id.in_(allowed_partitions),
                    or_(*match_clauses),
                )
                .limit(max(1, min(40, int(limit) * 2)))
            )
        ).all()
    except SQLAlchemyError as error:
        log.warning("lineage query unavailable error_type=%s", type(error).__name__)
        raise ServiceUnavailableError("Knowledge lineage query is unavailable") from error

    if not rows:
        return [], []

    from sag_api.services.context_expansion_service import _build_section_from_blocks

    source_by_id = {str(s.id): s for s in sources}
    involved_vids = sorted({str(r[4]) for r in rows} | {str(r[8]) for r in rows})
    ver_doc_rows = (
        await session.execute(
            select(DocumentVersion, Document)
            .join(Document, Document.id == DocumentVersion.document_id)
            .where(DocumentVersion.id.in_(involved_vids))
        )
    ).all()
    ver_doc_map: dict[str, tuple[DocumentVersion, Document]] = {
        str(v.id): (v, d) for v, d in ver_doc_rows
    }

    edges: list[dict[str, Any]] = []
    hydrated_sections: list[RetrievedSection] = []
    seen_counterparts: set[tuple[str, str]] = set()
    query_unit_set = set(clean_unit_ids)
    query_ver_set = set(clean_version_ids)

    for (
        edge_id,
        edge_type,
        src_uid,
        tgt_uid,
        sv_raw,
        s_part,
        s_from_ord,
        s_to_ord,
        tv_raw,
        t_part,
        t_from_ord,
        t_to_ord,
    ) in rows:
        sv_id, tv_id = str(sv_raw), str(tv_raw)
        if (
            sv_id not in current_versions
            or tv_id not in current_versions
            or current_versions[sv_id].partition_id != str(s_part)
            or current_versions[tv_id].partition_id != str(t_part)
            or current_versions[sv_id].tenant_id != current_versions[tv_id].tenant_id
            or current_versions[sv_id].project_id != current_versions[tv_id].project_id
        ):
            continue
        src_pair = ver_doc_map.get(sv_id)
        tgt_pair = ver_doc_map.get(tv_id)
        if src_pair is None or tgt_pair is None:
            continue
        e_type = str(edge_type)
        edges.append(
            {
                "edge_id": str(edge_id),
                "edge_type": e_type,
                "source_unit_id": str(src_uid),
                "target_unit_id": str(tgt_uid),
                "source_version_id": sv_id,
                "target_version_id": tv_id,
                "source_document": str(src_pair[1].filename),
                "target_document": str(tgt_pair[1].filename),
            }
        )

        # Prioritize non-seed counterparts first so caller gets the superseding/conflicting peer.
        endpoints = [
            (
                str(src_uid),
                sv_id,
                min(int(s_from_ord), int(s_to_ord)),
                max(int(s_from_ord), int(s_to_ord)),
                "AUTHORITY_OVERRIDE" if e_type == "SUPERSEDES" else "LINEAGE_SUPERSEDED",
                False,
                "ACTIVE_CONFLICT" if e_type == "CONTRADICTS" else None,
            ),
            (
                str(tgt_uid),
                tv_id,
                min(int(t_from_ord), int(t_to_ord)),
                max(int(t_from_ord), int(t_to_ord)),
                "LINEAGE_SUPERSEDED",
                e_type == "SUPERSEDES",
                "SUPERSEDED_BY_UNIT" if e_type == "SUPERSEDES" else "ACTIVE_CONFLICT",
            ),
        ]
        endpoints.sort(
            key=lambda ep: (
                ep[0] in query_unit_set or (bool(query_ver_set) and ep[1] in query_ver_set)
            )
        )
        for ep_uid, ep_vid, lo, hi, ep_role, ep_superseded, ep_conflict in endpoints:
            key = (ep_vid, ep_uid)
            if key in seen_counterparts or len(hydrated_sections) >= max(1, int(limit)):
                continue
            seen_counterparts.add(key)
            ver, doc = ver_doc_map[ep_vid]
            source = source_by_id.get(str(doc.source_id or ""))
            if source is None:
                continue
            blks = list(
                (
                    await session.scalars(
                        select(CanonicalBlock)
                        .where(
                            CanonicalBlock.document_version_id == ep_vid,
                            CanonicalBlock.ordinal >= lo,
                            CanonicalBlock.ordinal <= hi,
                        )
                        .order_by(CanonicalBlock.ordinal.asc())
                    )
                ).all()
            )
            if not blks:
                continue
            sec, _ = _build_section_from_blocks(
                blks,
                doc=doc,
                ver=ver,
                source=source,
                unit_id=ep_uid,
            )
            hydrated_sections.append(
                sec.model_copy(
                    update={
                        "score": 0.95 if ep_role == "AUTHORITY_OVERRIDE" else 0.85,
                        "rank": len(hydrated_sections) + 1,
                        "is_superseded": bool(ep_superseded),
                        "conflict_status": ep_conflict,
                        "evidence_role": ep_role,
                        "propagation_trace": (
                            f"{e_type}: {src_pair[1].filename} -> {tgt_pair[1].filename}",
                        ),
                    }
                )
            )
    return edges, hydrated_sections


async def _load_current_ready_versions_checked(
    session: AsyncSession,
    sources: list[SearchableSource],
    principal: VerifiedPrincipal,
    *,
    version_ids: set[str] | list[str] | tuple[str, ...] | None = None,
    include_superseded: bool = False,
    reference_time: datetime | None = None,
    include_ineligible: bool = False,
) -> dict[str, _ReadyVersion]:
    """Recheck mappings and collect only eligible versions from each version's latest verified attempt."""
    if not sources or not principal.tenant_id or not principal.allowed_partition_ids:
        return {}
    if version_ids is not None and not version_ids:
        return {}

    source_by_id = {source.id: source for source in sources}
    source_ids = sorted(source_by_id)
    partition_ids = sorted(principal.allowed_partition_ids)
    partition_expression = DocumentVersion.metadata_json["security_partition_id"].as_string()
    eligible_col = getattr(DocumentVersion, "knowledge_eligible", None)
    eval_time = _as_utc(reference_time) if reference_time is not None else datetime.now(UTC)
    assert eval_time is not None
    wall_now = datetime.now(UTC)
    hidden_document_ids = await _hidden_reprocess_document_ids(session, source_ids)

    unit_exists_clause = (
        select(SearchUnit.id)
        .where(
            SearchUnit.document_version_id == DocumentVersion.id,
            SearchUnit.security_partition_id.in_(partition_ids),
            SearchUnit.security_partition_id == partition_expression,
        )
        .exists()
    )
    select_columns: list[Any] = [
        DocumentVersion.id.label("document_version_id"),
        DocumentVersion.document_id.label("document_id"),
        DocumentVersion.valid_to.label("valid_to"),
        DocumentVersion.authority_tier.label("authority_tier"),
        DocumentVersion.effective_from.label("effective_from"),
        DocumentVersion.scope_tags_json.label("scope_tags_json"),
        DocumentVersion.supersedes_id.label("supersedes_id"),
        Document.logical_source_id.label("logical_source_id"),
        Document.filename.label("filename"),
        Document.source_id,
        Document.project_id,
        Document.tenant_id,
        partition_expression.label("security_partition_id"),
        SourceProjectMapping.mapping_version,
    ]
    if eligible_col is not None:
        select_columns.append(eligible_col.label("knowledge_eligible"))

    where_predicates: list[Any] = [
        DocumentVersion.id.in_(sorted(version_ids)) if version_ids is not None else True,
        Document.source_id.in_(source_ids),
        Document.project_id.in_(principal.allowed_project_ids),
        Document.project_id == SourceProjectMapping.project_id,
        Document.tenant_id == principal.tenant_id,
        SourceProjectMapping.organization_id == principal.organization_id,
        SourceProjectMapping.state == "CONFIRMED",
        Document.is_active.is_(True),
        Document.status.notin_(
            [
                DocumentStatus.DELETING,
                DocumentStatus.DELETE_FAILED,
                DocumentStatus.PAUSING,
                DocumentStatus.PAUSED,
                DocumentStatus.FAILED,
            ]
        ),
        Document.id.notin_(hidden_document_ids) if hidden_document_ids else True,
        DocumentVersion.status != "REVOKED",
        DocumentVersion.search_status.in_(("READY", "SEARCH_READY")),
        DocumentVersion.valid_from <= eval_time,
        DocumentVersion.search_ready_at.is_not(None),
        True if include_superseded else (DocumentVersion.valid_to > eval_time),
        partition_expression.in_(partition_ids),
        unit_exists_clause,
    ]
    if not include_ineligible:
        where_predicates.append(DocumentVersion.status.notin_(_INELIGIBLE_VERSION_STATUSES))
        if eligible_col is not None:
            where_predicates.append(eligible_col.is_(True))

    scoped_rows = (
        await session.execute(
            select(*select_columns)
            .join(Document, Document.id == DocumentVersion.document_id)
            .join(SourceProjectMapping, SourceProjectMapping.source_id == Document.source_id)
            .where(*where_predicates)
        )
    ).all()
    if not scoped_rows:
        return {}

    matched_version_ids = sorted({str(row.document_version_id) for row in scoped_rows})
    ranked_runs = (
        select(
            IngestionRun.id.label("run_id"),
            IngestionRun.document_version_id.label("document_version_id"),
            IngestionRun.project_id.label("project_id"),
            IngestionRun.tenant_id.label("tenant_id"),
            IngestionRun.started_at.label("started_at"),
            IngestionRun.attempt_count.label("attempt_count"),
            func.row_number()
            .over(
                partition_by=IngestionRun.document_version_id,
                order_by=(IngestionRun.created_at.desc(), IngestionRun.id.desc()),
            )
            .label("attempt_rank"),
        )
        .where(IngestionRun.document_version_id.in_(matched_version_ids))
        .subquery()
    )
    latest_runs = (
        await session.execute(
            select(
                ranked_runs.c.run_id,
                ranked_runs.c.document_version_id,
                ranked_runs.c.project_id,
                ranked_runs.c.tenant_id,
                ranked_runs.c.started_at,
                ranked_runs.c.attempt_count,
            ).where(ranked_runs.c.attempt_rank == 1)
        )
    ).all()
    run_by_version = {str(row.document_version_id): row for row in latest_runs}
    run_ids = [row.run_id for row in latest_runs]
    if not run_ids:
        return {}

    stage_rows = (
        await session.execute(
            select(StageRun)
            .where(StageRun.run_id.in_(run_ids), StageRun.stage == "INDEX_SEARCH")
            .order_by(StageRun.created_at.desc(), StageRun.id.desc())
        )
    ).scalars().all()
    stage_by_run: dict[str, StageRun] = {}
    for stage in stage_rows:
        stage_by_run.setdefault(stage.run_id, stage)

    versions: dict[str, _ReadyVersion] = {}
    superseded_cutoff = max(eval_time, wall_now)
    for row in scoped_rows:
        version_id = str(row.document_version_id)
        run = run_by_version.get(version_id)
        source = source_by_id.get(str(row.source_id))
        if run is None or source is None:
            continue
        if str(run.project_id) != str(row.project_id) or str(run.tenant_id) != str(row.tenant_id):
            continue
        stage = stage_by_run.get(run.run_id)
        if (
            stage is None
            or stage.status != "SUCCESS"
            or not _stage_belongs_to_current_attempt(
                run.started_at,
                stage,
                attempt_count=getattr(run, "attempt_count", None),
            )
            or not _verified_manifest(stage.metrics_json, project_id=str(row.project_id))
        ):
            continue
        row_valid_to = getattr(row, "valid_to", None)
        is_sup = False
        if isinstance(row_valid_to, datetime):
            vt_utc = _as_utc(row_valid_to)
            assert vt_utc is not None
            is_sup = vt_utc <= superseded_cutoff
        raw_tier = getattr(row, "authority_tier", None)
        norm_tier = (
            int(raw_tier)
            if isinstance(raw_tier, int) and not isinstance(raw_tier, bool) and 1 <= raw_tier <= 4
            else None
        )
        raw_eff = getattr(row, "effective_from", None)
        norm_eff = _as_utc(raw_eff) if isinstance(raw_eff, datetime) else None
        raw_tags = getattr(row, "scope_tags_json", None)
        norm_tags: tuple[str, ...] = ()
        if raw_tags is not None:
            try:
                norm_tags = tuple(normalize_scope_tags(raw_tags))
            except ValueError:
                log.warning(
                    "Ignoring malformed scope_tags_json on document_version=%s",
                    version_id,
                )
                norm_tags = ()
        raw_eligible = getattr(row, "knowledge_eligible", True if eligible_col is None else False)
        is_eligible = raw_eligible is True
        if not include_ineligible and not is_eligible:
            continue
        versions[version_id] = _ReadyVersion(
            document_version_id=version_id,
            document_id=str(getattr(row, "document_id", "") or ""),
            source_id=str(row.source_id),
            project_id=str(row.project_id),
            tenant_id=str(row.tenant_id),
            partition_id=str(row.security_partition_id),
            acl_mapping_version=int(row.mapping_version),
            ingestion_run_id=str(run.run_id),
            index_stage_run_id=str(stage.id),
            search_manifest_checksum=str(stage.metrics_json["manifest_checksum"]),
            source=source,
            valid_to=row_valid_to,
            is_superseded=is_sup,
            authority_tier=norm_tier,
            effective_from=norm_eff,
            scope_tags=norm_tags,
            logical_source_id=(str(getattr(row, "logical_source_id", "") or "").strip() or None),
            supersedes_id=(str(getattr(row, "supersedes_id", "") or "").strip() or None),
            filename=str(getattr(row, "filename", "") or ""),
            knowledge_eligible=is_eligible,
        )
    return versions


async def _hidden_reprocess_document_ids(session: AsyncSession, source_ids: list[str]) -> set[str]:
    """Honor the delete/reprocess visibility barrier used by legacy retrieval in 1 query."""
    if not source_ids:
        return set()
    control_types = [JobType.DELETE_DOCUMENT, JobType.REPROCESS_DOCUMENT]
    rows = (
        await session.scalars(
            select(Job.document_id)
            .outerjoin(Document, Document.id == Job.document_id)
            .where(
                Job.source_id.in_(source_ids),
                Job.type.in_(control_types),
                Job.document_id.is_not(None),
                (
                    Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING])
                    | (
                        (Job.status == JobStatus.FAILED)
                        & Document.status.in_([DocumentStatus.FAILED, DocumentStatus.DELETE_FAILED])
                    )
                ),
            )
        )
    ).all()
    return {str(doc_id) for doc_id in rows if doc_id}


def _groups(versions: dict[str, _ReadyVersion]) -> list[_SearchGroup]:
    grouped: dict[tuple[str, str, str, str], list[_ReadyVersion]] = defaultdict(list)
    for version in versions.values():
        key = (version.project_id, version.source_id, version.tenant_id, version.partition_id)
        grouped[key].append(version)
    return [
        _SearchGroup(
            project_id=key[0],
            tenant_id=key[2],
            partition_id=key[3],
            source=group_versions[0].source,
            versions=tuple(sorted({version.document_version_id for version in group_versions})),
            acl_mapping_version=group_versions[0].acl_mapping_version,
            search_index_versions=tuple(
                sorted(
                    (
                        version.document_version_id,
                        version.ingestion_run_id,
                        version.index_stage_run_id,
                        version.search_manifest_checksum,
                    )
                    for version in group_versions
                )
            ),
        )
        for key, group_versions in sorted(grouped.items())
        if len({version.acl_mapping_version for version in group_versions}) == 1
    ]


def _interleave_hit_lists(hit_lists: list[list[SearchUnitHit]], *, limit: int) -> list[SearchUnitHit]:
    non_empty = [lst for lst in hit_lists if lst]
    if not non_empty:
        return []
    if len(non_empty) == 1:
        return [
            SearchUnitHit(
                point_id=h.point_id,
                score=h.score,
                payload=h.payload,
                raw_score=h.raw_score if h.raw_score is not None else float(h.score),
            )
            for h in non_empty[0][:limit]
        ]
    list_maxes = [max((max(0.0, float(h.score)) for h in lst), default=0.0) for lst in non_empty]
    base_scale = max(list_maxes, default=1.0) or 1.0
    by_point: dict[str, tuple[int, float, float, SearchUnitHit]] = {}
    max_len = max(len(lst) for lst in non_empty)
    out_order = 0
    for rank_idx in range(max_len):
        for lst_idx, lst in enumerate(non_empty):
            if rank_idx >= len(lst):
                continue
            hit = lst[rank_idx]
            orig_raw = float(hit.raw_score) if hit.raw_score is not None else float(hit.score)
            l_max = list_maxes[lst_idx]
            scaled_score = (max(0.0, float(hit.score)) / l_max) * base_scale if l_max > 0.0 else 0.0
            prev = by_point.get(hit.point_id)
            if prev is None:
                scaled_hit = SearchUnitHit(
                    point_id=hit.point_id,
                    score=scaled_score,
                    payload=hit.payload,
                    raw_score=orig_raw,
                )
                by_point[hit.point_id] = (out_order, scaled_score, orig_raw, scaled_hit)
                out_order += 1
            else:
                best_raw = max(prev[2], orig_raw)
                if scaled_score > prev[1]:
                    scaled_hit = SearchUnitHit(
                        point_id=hit.point_id,
                        score=scaled_score,
                        payload=hit.payload,
                        raw_score=best_raw,
                    )
                    by_point[hit.point_id] = (prev[0], scaled_score, best_raw, scaled_hit)
                elif best_raw > prev[2]:
                    updated_prev = SearchUnitHit(
                        point_id=prev[3].point_id,
                        score=prev[3].score,
                        payload=prev[3].payload,
                        raw_score=best_raw,
                    )
                    by_point[hit.point_id] = (prev[0], prev[1], best_raw, updated_prev)
    merged = [item[3] for item in sorted(by_point.values(), key=lambda entry: (entry[0], -entry[1]))]
    return merged[: max(limit, min(limit * 2, len(merged)))]


async def _query_group(
    group: _SearchGroup,
    *,
    query: str,
    limit: int,
    store: SearchUnitQdrantStore,
    query_vector: list[float],
    route: RouteDecision | None = None,
    sub_sparse_queries: tuple[dict[str, list[int] | list[float]], ...] = (),
    sub_dense_queries: tuple[list[float], ...] = (),
) -> tuple[_SearchGroup, list[SearchUnitHit], list[SearchUnitHit]]:
    collection = f"search_units_{group.project_id}"
    use_tree_route = bool(
        route
        and route.routed
        and route.acl_scope_fingerprint
        == scope_fingerprint(routing_scope_for_group(group))
    )
    search_filter = build_search_filter(
        project_id=group.project_id,
        tenant_id=group.tenant_id,
        partition_id=group.partition_id,
        document_version_ids=list(group.versions),
        tree_version=route.tree_version if use_tree_route and route else None,
        routing_slot=route.routing_slot if use_tree_route and route else None,
        membership_node_ids=list(route.membership_node_ids) if use_tree_route and route else None,
    )
    try:
        vector = [float(value) for value in query_vector]
        if not vector or any(not math.isfinite(value) for value in vector):
            raise ValueError("invalid embedding vector")
        sparse_query = build_sparse_query_vector(query)
        if hasattr(store, "search_batch"):
            sub_limit = max(8, limit // 2)
            searches: list[dict[str, Any]] = [
                {
                    "vector_name": "content_vector",
                    "query": vector,
                    "search_filter": search_filter,
                    "limit": limit,
                },
                {
                    "vector_name": "bm25_sparse",
                    "query": sparse_query,
                    "search_filter": search_filter,
                    "limit": limit,
                },
            ]
            sub_dense_count = 0
            for sub_vec in sub_dense_queries:
                if sub_vec and all(math.isfinite(v) for v in sub_vec):
                    searches.append(
                        {
                            "vector_name": "content_vector",
                            "query": [float(v) for v in sub_vec],
                            "search_filter": search_filter,
                            "limit": sub_limit,
                        }
                    )
                    sub_dense_count += 1
            for sub_sparse in sub_sparse_queries:
                searches.append(
                    {
                        "vector_name": "bm25_sparse",
                        "query": sub_sparse,
                        "search_filter": search_filter,
                        "limit": sub_limit,
                    }
                )
            batch_res = await store.search_batch(collection, searches=searches)
            dense_lists = [batch_res[0], *batch_res[2 : 2 + sub_dense_count]]
            sparse_lists = [batch_res[1], *batch_res[2 + sub_dense_count :]]
            semantic = _interleave_hit_lists(dense_lists, limit=limit) if sub_dense_count else batch_res[0]
            lexical = _interleave_hit_lists(sparse_lists, limit=limit) if sub_sparse_queries else batch_res[1]
        else:
            semantic_task = asyncio.create_task(
                store.search(
                    collection,
                    vector_name="content_vector",
                    query=vector,
                    search_filter=search_filter,
                    limit=limit,
                ),
            )
            lexical_task = asyncio.create_task(
                store.search(
                    collection,
                    vector_name="bm25_sparse",
                    query=sparse_query,
                    search_filter=search_filter,
                    limit=limit,
                ),
            )
            try:
                semantic, lexical = await asyncio.gather(semantic_task, lexical_task)
            except BaseException:
                semantic_task.cancel()
                lexical_task.cancel()
                await asyncio.gather(semantic_task, lexical_task, return_exceptions=True)
                raise
    except asyncio.CancelledError:
        raise
    except SearchIndexUnavailable:
        raise
    except Exception as error:  # noqa: BLE001 - upstream details may contain private URLs or credentials
        log.warning("canonical hybrid query failed error_type=%s", type(error).__name__)
        raise ServiceUnavailableError("Canonical search query failed") from error
    return group, semantic, lexical


async def _query_routed_group_batch(
    group: _SearchGroup,
    *,
    query: str,
    limit: int,
    store: SearchUnitQdrantStore,
    query_vector: list[float],
    route: RouteDecision,
    escape_limit: int | None = None,
    sub_sparse_queries: tuple[dict[str, list[int] | list[float]], ...] = (),
    sub_dense_queries: tuple[list[float], ...] = (),
) -> tuple[list[SearchUnitHit], list[SearchUnitHit], list[SearchUnitHit], list[SearchUnitHit]]:
    """Execute branch_local + global_escape hybrid queries in 1 Qdrant batch round-trip."""
    collection = f"search_units_{group.project_id}"
    local_filter = build_search_filter(
        project_id=group.project_id,
        tenant_id=group.tenant_id,
        partition_id=group.partition_id,
        document_version_ids=list(group.versions),
        tree_version=route.tree_version,
        routing_slot=route.routing_slot,
        membership_node_ids=list(route.membership_node_ids),
    )
    escape_filter = build_search_filter(
        project_id=group.project_id,
        tenant_id=group.tenant_id,
        partition_id=group.partition_id,
        document_version_ids=list(group.versions),
    )
    vector = [float(value) for value in query_vector]
    if not vector or any(not math.isfinite(value) for value in vector):
        raise ValueError("invalid embedding vector")
    sparse_query = build_sparse_query_vector(query)
    eff_escape_limit = escape_limit if escape_limit is not None else limit
    searches: list[dict[str, Any]] = [
        {"vector_name": "content_vector", "query": vector, "search_filter": local_filter, "limit": limit},
        {"vector_name": "bm25_sparse", "query": sparse_query, "search_filter": local_filter, "limit": limit},
        {"vector_name": "content_vector", "query": vector, "search_filter": escape_filter, "limit": eff_escape_limit},
        {"vector_name": "bm25_sparse", "query": sparse_query, "search_filter": escape_filter, "limit": eff_escape_limit},
    ]
    valid_sub_dense = [
        [float(v) for v in sub_vec]
        for sub_vec in sub_dense_queries
        if sub_vec and all(math.isfinite(v) for v in sub_vec)
    ]
    sub_local_lim = max(8, limit // 2)
    sub_esc_lim = max(8, eff_escape_limit // 2)
    local_dense_cnt = 0
    esc_dense_cnt = 0
    for sub_vec in valid_sub_dense:
        searches.append(
            {"vector_name": "content_vector", "query": sub_vec, "search_filter": local_filter, "limit": sub_local_lim}
        )
        local_dense_cnt += 1
    for sub_vec in valid_sub_dense:
        searches.append(
            {"vector_name": "content_vector", "query": sub_vec, "search_filter": escape_filter, "limit": sub_esc_lim}
        )
        esc_dense_cnt += 1
    local_sparse_cnt = 0
    if sub_sparse_queries:
        for sub_sparse in sub_sparse_queries:
            searches.append(
                {"vector_name": "bm25_sparse", "query": sub_sparse, "search_filter": local_filter, "limit": sub_local_lim}
            )
            local_sparse_cnt += 1
        for sub_sparse in sub_sparse_queries:
            searches.append(
                {"vector_name": "bm25_sparse", "query": sub_sparse, "search_filter": escape_filter, "limit": sub_esc_lim}
            )
    batch = await store.search_batch(collection, searches=searches)
    if not valid_sub_dense and not sub_sparse_queries:
        return batch[0], batch[1], batch[2], batch[3]
    cursor = 4
    local_sub_dense = batch[cursor : cursor + local_dense_cnt]
    cursor += local_dense_cnt
    esc_sub_dense = batch[cursor : cursor + esc_dense_cnt]
    cursor += esc_dense_cnt
    local_sub_sparse = batch[cursor : cursor + local_sparse_cnt]
    cursor += local_sparse_cnt
    esc_sub_sparse = batch[cursor:]
    return (
        _interleave_hit_lists([batch[0], *local_sub_dense], limit=limit) if local_sub_dense else batch[0],
        _interleave_hit_lists([batch[1], *local_sub_sparse], limit=limit) if local_sub_sparse else batch[1],
        _interleave_hit_lists([batch[2], *esc_sub_dense], limit=eff_escape_limit) if esc_sub_dense else batch[2],
        _interleave_hit_lists([batch[3], *esc_sub_sparse], limit=eff_escape_limit) if esc_sub_sparse else batch[3],
    )


_QWEN3_QUERY_INSTRUCT = QWEN3_QUERY_INSTRUCT


async def _batch_subquery_vectors(
    engine_manager: Any,
    group: _SearchGroup,
    subqueries: tuple[str, ...],
) -> tuple[list[float], ...]:
    """Batch-embed decomposed sub-queries in a single embedding request so multi-hop runs dense+sparse hybrid (SAG-RET-003)."""
    if not subqueries:
        return ()
    from sag_api.core.token_usage import (
        extract_embedding_usage,
        record_embedding_cache_hit,
        record_embedding_usage,
        token_usage_scope,
    )
    from sag_api.services.search_index_service import (
        build_embedding_model_signature,
        get_cached_text_embedding,
        put_cached_text_embedding,
    )

    settings_obj = getattr(engine_manager, "_settings", None) or settings
    try:
        embedding = await engine_manager.get_sag_embedding(group.source.sag_source_config_id, group.source)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - best-effort dense sub-query enrichment; primary query still runs
        return ()

    emb_model = getattr(embedding, "model", None) or getattr(settings_obj, "embedding_model", "") or ""
    prepared = [
        format_query_for_embedding(sq, embedding, model_name=str(emb_model))
        for sq in subqueries
    ]
    emb_sig = build_embedding_model_signature(embedding, settings_obj=settings_obj)
    vectors_by_idx: dict[int, list[float]] = {}
    missing_indices: list[int] = []
    missing_texts: list[str] = []
    for idx, text in enumerate(prepared):
        cached = get_cached_text_embedding(text, model_signature=emb_sig)
        if cached is not None:
            vectors_by_idx[idx] = cached
        else:
            missing_indices.append(idx)
            missing_texts.append(text)
    if vectors_by_idx:
        record_embedding_cache_hit(
            model=emb_model or None,
            count=len(vectors_by_idx),
            component="query_embedding",
            project_id=group.project_id,
        )
    if missing_texts:
        try:
            with token_usage_scope(
                component="query_embedding",
                project_id=group.project_id,
                tenant_id=group.tenant_id,
            ):
                if hasattr(embedding, "batch_generate"):
                    raw_vecs = await embedding.batch_generate(missing_texts)
                else:
                    raw_vecs = [await embedding.generate(text) for text in missing_texts]
                if not getattr(embedding, "_sag_token_metered_cache_wrapped", False):
                    for text in missing_texts:
                        record_embedding_usage(
                            model=emb_model or None,
                            usage=extract_embedding_usage(None, text),
                        )
            for idx, text, raw_vec in zip(missing_indices, missing_texts, raw_vecs, strict=False):
                vec = [float(v) for v in raw_vec]
                if vec and all(math.isfinite(v) for v in vec):
                    put_cached_text_embedding(text, vec, model_signature=emb_sig)
                    vectors_by_idx[idx] = vec
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - degrade cleanly to sparse sub-queries
            log.debug("sub-query dense batch embedding skipped (%s)", type(exc).__name__)
    return tuple(vectors_by_idx[i] for i in range(len(prepared)) if i in vectors_by_idx)


async def _query_vector(engine_manager: Any, group: _SearchGroup, query: str) -> list[float]:
    from sag_api.core.token_usage import (
        extract_embedding_usage,
        record_embedding_cache_hit,
        record_embedding_usage,
        token_usage_scope,
    )
    from sag_api.services.search_index_service import (
        build_embedding_model_signature,
        get_cached_text_embedding,
        put_cached_text_embedding,
    )

    settings_obj = getattr(engine_manager, "_settings", None) or settings
    embedding = None
    emb_exc: Exception | None = None
    try:
        embedding = await engine_manager.get_sag_embedding(group.source.sag_source_config_id, group.source)
    except asyncio.CancelledError:
        raise
    except Exception as error:  # noqa: BLE001 - upstream details may contain private URLs or credentials
        emb_exc = error

    emb_model = getattr(embedding, "model", None) or getattr(settings_obj, "embedding_model", "") or ""
    embed_query = format_query_for_embedding(query, embedding, model_name=str(emb_model))

    emb_sig = build_embedding_model_signature(embedding, settings_obj=settings_obj)
    cached = get_cached_text_embedding(embed_query, model_signature=emb_sig)
    if cached is not None:
        record_embedding_cache_hit(
            model=emb_model or None,
            count=1,
            component="query_embedding",
            project_id=group.project_id,
        )
        return cached
    try:
        if emb_exc is not None:
            raise emb_exc
        with token_usage_scope(
            component="query_embedding",
            project_id=group.project_id,
            tenant_id=group.tenant_id,
        ):
            vector = [float(value) for value in await embedding.generate(embed_query)]
            if not getattr(embedding, "_sag_token_metered_cache_wrapped", False):
                record_embedding_usage(
                    model=emb_model or None,
                    usage=extract_embedding_usage(None, embed_query),
                )
        if not vector or any(not math.isfinite(value) for value in vector):
            raise ValueError("invalid embedding vector")
        put_cached_text_embedding(embed_query, vector, model_signature=emb_sig)
        return vector
    except asyncio.CancelledError:
        raise
    except Exception as error:  # noqa: BLE001 - upstream details may contain private URLs or credentials
        log.warning("canonical query embedding unavailable error_type=%s", type(error).__name__)
        raise ServiceUnavailableError("Search embedding is unavailable") from error


def _fair_rank_merge(lists: list[list[RetrievedSection]]) -> list[RetrievedSection]:
    """Merge incomparable per-scope scores by deterministic rank interleaving."""
    result: list[RetrievedSection] = []
    seen: set[tuple[str, str]] = set()
    max_length = max((len(items) for items in lists), default=0)
    for rank in range(max_length):
        for items in lists:
            if rank >= len(items):
                continue
            section = items[rank]
            key = (section.source_config_id or "", section.chunk_id or "")
            if key in seen:
                continue
            seen.add(key)
            result.append(section)
    return result


def _bounded_candidate_unit_ids(
    hits: dict[
        tuple[str, str, str, str, str, str],
        tuple[_SearchGroup, SearchUnitHit, float, int, str],
    ],
    *,
    limit: int,
) -> list[str]:
    """Apply a stable RRF/rank candidate budget with round-robin scope coverage.

    This only bounds canonical hydration and reranking work; its preliminary RRF
    ordering is not an answerability or confidence signal.
    """
    if limit <= 0 or not hits:
        return []
    by_scope: dict[tuple[str, str, str, str], dict[str, float]] = defaultdict(dict)
    for key, (_group, _hit, _score, rank, _origin) in hits.items():
        _channel, project_id, source_id, tenant_id, partition_id, unit_id = key
        scope = (project_id, source_id, tenant_id, partition_id)
        rrf = 1.0 / (60 + rank + 1)
        by_scope[scope][unit_id] = by_scope[scope].get(unit_id, 0.0) + rrf

    ranked_by_scope = {
        scope: sorted(units.items(), key=lambda item: (-item[1], item[0]))
        for scope, units in sorted(by_scope.items())
    }
    selected: list[str] = []
    selected_ids: set[str] = set()
    cursors = {scope: 0 for scope in ranked_by_scope}
    while len(selected) < limit:
        advanced = False
        for scope, candidates in ranked_by_scope.items():
            cursor = cursors[scope]
            if cursor >= len(candidates):
                continue
            unit_id = candidates[cursor][0]
            cursors[scope] = cursor + 1
            advanced = True
            if unit_id not in selected_ids:
                selected.append(unit_id)
                selected_ids.add(unit_id)
                if len(selected) >= limit:
                    break
        if not advanced:
            break
    return selected


def _failure_code(error: BaseException) -> str:
    return "QUERY_TIMEOUT" if isinstance(error, TimeoutError) else "QUERY_PATH_FAILED"


def _structural_coverage_status(
    selected_count: int,
    diversity_stats: dict[str, Any],
) -> str:
    if selected_count <= 0:
        return "empty_evidence"
    if not diversity_stats.get("required_anchor_count"):
        return "unknown"
    if diversity_stats.get("anchor_coverage") == "missing_required_anchor":
        return "weak"
    return "structurally_sufficient"


def _routing_trace(
    groups: list[_SearchGroup],
    decisions: dict[tuple[str, str, str, str], RouteDecision],
    verified_origins: dict[tuple[str, str, str, str], dict[str, set[str]]],
    *,
    strategy_plan: QueryStrategyPlan,
    local_failures: dict[tuple[str, str, str, str], str],
    escape_failures: dict[tuple[str, str, str, str], str],
    coverage: dict[str, Any],
    graph_skip_reason: str | None,
    selection_fallback_reason: str | None = None,
    graph_expansion_attempted: bool = False,
    graph_expanded_candidates: int = 0,
    temporal_bypass: bool = False,
    tree_route_bypass_reason: str | None = None,
    propagation_v2: dict[str, Any] | None = None,
) -> dict[str, Any]:
    routed_groups: list[dict[str, Any]] = []
    request_snapshot_ids: set[str] = set()
    fallback_used = selection_fallback_reason is not None
    for group in groups:
        route = decisions.get(group.scope_key)
        origins = verified_origins.get(group.scope_key, {})
        local_ids = origins.get("branch_local", set())
        escape_ids = origins.get("global_escape", set())
        global_ids = escape_ids | origins.get("global_only", set())
        fallback_used = fallback_used or (
            not (route and route.routed)
            or group.scope_key in local_failures
            or bool(escape_ids - local_ids)
            or group.scope_key in escape_failures
        )
        if route and route.request_snapshot_id:
            request_snapshot_ids.add(route.request_snapshot_id)
        selected_nodes = list(route.selected_nodes) if route else []
        is_temporal_bypass = temporal_bypass and route is None
        routed_groups.append(
            {
                "project_id": group.project_id,
                "source_id": group.source.id,
                "partition_id": group.partition_id,
                "snapshot_id": route.snapshot_id if route else None,
                "request_snapshot_id": route.request_snapshot_id if route else None,
                "acl_scope_fingerprint": route.acl_scope_fingerprint if route else None,
                "tree_version": route.tree_version if route else None,
                "routing_slot": route.routing_slot if route else None,
                "search_epoch": route.search_epoch if route else None,
                "selected_nodes": selected_nodes,
                "membership_count": len(route.membership_node_ids) if route else 0,
                "entropy": route.entropy if route else None,
                "margin": route.margin if route else None,
                "broad_route": route.broad_route if route else False,
                "reason_code": (
                    route.reason_code
                    if route
                    else (
                        "TEMPORAL_HISTORY_BYPASS_TREE"
                        if is_temporal_bypass
                        else (
                            "CORPUS_BELOW_TREE_ROUTE_MIN_DOCS"
                            if tree_route_bypass_reason == "corpus_below_tree_route_min_docs"
                            else "TREE_SNAPSHOT_UNAVAILABLE"
                        )
                    )
                ),
                "fallback_reason": (
                    route.fallback_reason
                    if route
                    else (
                        "temporal_superseded_scope"
                        if is_temporal_bypass
                        else (tree_route_bypass_reason or "routing_snapshot_unavailable")
                    )
                ),
                "branch_local_candidates": len(local_ids),
                "global_candidates": len(global_ids),
                "escape_recovered_candidates": len(escape_ids - local_ids),
                "escape_attempted": True,
                "escape_trigger": (
                    "temporal_history_global_only"
                    if is_temporal_bypass
                    else "tree_route_unavailable"
                    if not route or not route.routed
                    else "local_path_failed"
                    if group.scope_key in local_failures
                    else "local_path_empty"
                    if not local_ids
                    else "reserved_parallel_global_escape"
                ),
                "local_failure": local_failures.get(group.scope_key),
                "escape_failure": escape_failures.get(group.scope_key),
                # This is a retrieval-path event, not a corpus-level recall metric.
                "blackhole_detected": bool(
                    route and route.routed and group.scope_key not in local_failures and not local_ids and global_ids
                ),
            }
        )
    return {
        "planner": strategy_plan.as_trace(),
        "request_snapshot_id": next(iter(request_snapshot_ids)) if len(request_snapshot_ids) == 1 else None,
        "groups": routed_groups,
        "coverage": coverage,
        "selection_fallback_reason": selection_fallback_reason,
        "multi_hop": {
            "eligible": strategy_plan.multi_hop_eligible,
            "effective": strategy_plan.primary_strategy.value,
            "graph_expansion_attempted": graph_expansion_attempted,
            "graph_expanded_candidates": graph_expanded_candidates,
            "graph_expansion_skip_reason": graph_skip_reason,
        },
        **({"propagation_v2": propagation_v2} if propagation_v2 is not None else {}),
        "fallback_used": fallback_used,
    }


_ARTIFACT_CODE_RE = regex.compile(
    r"(?<!\w)(\p{L}{2,8})[\s_#-]+(\d{2,6}[\p{L}\d]*)(?!\w)",
    regex.IGNORECASE,
)
_NON_ARTIFACT_PREFIXES = frozenset(
    {
        "in", "on", "at", "to", "by", "of", "or", "as", "is", "be", "do", "no",
        "up", "if", "so", "an", "we", "he", "it", "us", "vs",
        "the", "and", "for", "from", "with", "into", "over", "after", "under", "between",
        "year", "years", "month", "months", "week", "weeks", "day", "days", "hour", "hours",
        "page", "pages", "step", "steps", "tier", "tiers", "part", "parts", "item", "items",
        "line", "lines", "table", "tables", "figure", "figures", "note", "notes", "top", "max", "min",
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
        "ngay", "ngày", "thang", "tháng", "nam", "năm", "tuan", "tuần", "gio", "giờ",
        "phut", "phút", "giay", "giây", "trang", "buoc", "bước", "lan", "lần",
        "phan", "phần", "muc", "mục", "dieu", "điều", "khoan", "khoản", "chuong", "chương",
    }
)
_INTERNAL_URI_SLUG_RE = re.compile(
    r"(?:[a-z][a-z0-9+.-]*:\/\/|(?<!https:)(?<!http:)\/\/)[^\s<>\]\)`\"']+\/([a-z0-9][a-z0-9_-]{5,120})",
    re.IGNORECASE,
)


def _extract_artifact_codes(text: str) -> set[str]:
    if not text:
        return set()
    codes: set[str] = set()
    for match in _ARTIFACT_CODE_RE.finditer(unicodedata.normalize("NFC", text)):
        prefix = match.group(1).lower()
        if prefix in _NON_ARTIFACT_PREFIXES:
            continue
        num = match.group(2).lower()
        codes.add(f"{prefix} {num}")
    return codes


def _extract_uri_slugs(text: str) -> set[str]:
    if not text:
        return set()
    slugs: set[str] = set()
    for match in _INTERNAL_URI_SLUG_RE.finditer(text):
        slug_norm = re.sub(r"[\s_-]+", " ", match.group(1).lower()).strip()
        if " " in slug_norm and len(slug_norm) >= 8:
            slugs.add(slug_norm)
    return slugs


@dataclass(frozen=True, slots=True)
class _CompactKU:
    id: str
    document_version_id: str
    ordinal: int
    sec_path_norm: str
    entities_raw: tuple[str, ...]
    entities_norm: frozenset[str]


@dataclass(slots=True)
class _ScopeKnowledgeIndex:
    ku_by_version: dict[str, list[_CompactKU]]
    ku_by_id: dict[str, _CompactKU]
    edges_by_ku: dict[str, list[tuple[str, float]]]
    ent_exact_versions: dict[str, set[str]]
    hydrated_su_by_version: dict[str, list[tuple[RetrievedSection, int, int]]]
    # Maps (seed_version_id, seed_ordinal) -> [(target_version_id, target_s_ord, target_e_ord, weight, relation)]
    lineage_by_version_ordinal: dict[tuple[str, int], list[tuple[str, int, int, float, str]]] = None  # type: ignore[assignment]
    propagation_graph: ScopePropagationGraph | None = None
    is_hydration_only: bool = False

    def __post_init__(self) -> None:
        if self.lineage_by_version_ordinal is None:
            self.lineage_by_version_ordinal = {}


_SCOPE_KNOWLEDGE_INDEX_CACHE: dict[str, _ScopeKnowledgeIndex] = {}
_SCOPE_KNOWLEDGE_INDEX_CACHE_MAX = 16
_SCOPE_KNOWLEDGE_EPOCH_CACHE: OrderedDict[tuple[Any, ...], tuple[str, _ScopeKnowledgeIndex]] = OrderedDict()
_SCOPE_KNOWLEDGE_EPOCH_CACHE_MAX = 32
_HYDRATED_VERSION_SU_CACHE: OrderedDict[tuple[Any, ...], tuple[tuple[RetrievedSection, int, int], ...]] = OrderedDict()
_HYDRATED_VERSION_SU_CACHE_MAX = 256


def invalidate_retrieval_caches(*, project_id: str | None = None) -> None:
    """Evict process-local retrieval, graph, and hydrated SearchUnit caches on revocation."""
    proj = (project_id or "").strip()
    if not proj:
        _SCOPE_KNOWLEDGE_INDEX_CACHE.clear()
        _SCOPE_KNOWLEDGE_EPOCH_CACHE.clear()
        _HYDRATED_VERSION_SU_CACHE.clear()
        return
    # Bounded small caches (16 / 32 / 256): evict affected project entries and index cache.
    _SCOPE_KNOWLEDGE_INDEX_CACHE.clear()
    stale_epoch_keys = [
        key
        for key in list(_SCOPE_KNOWLEDGE_EPOCH_CACHE)
        if not key or proj in repr(key)
    ]
    for key in stale_epoch_keys:
        _SCOPE_KNOWLEDGE_EPOCH_CACHE.pop(key, None)
    stale_su_keys = [
        key
        for key in list(_HYDRATED_VERSION_SU_CACHE)
        if len(key) < 5 or key[4] == proj
    ]
    for key in stale_su_keys:
        _HYDRATED_VERSION_SU_CACHE.pop(key, None)


def _scope_knowledge_digest(current_versions: dict[str, _ReadyVersion]) -> str:
    payload = [
        (
            v.document_version_id,
            v.search_manifest_checksum,
            v.partition_id,
            v.tenant_id,
            v.project_id,
            v.source_id,
            v.is_superseded,
            v.authority_tier,
            v.effective_from.isoformat() if isinstance(v.effective_from, datetime) else None,
            v.scope_tags,
            v.logical_source_id,
            v.supersedes_id,
            bool(v.knowledge_eligible),
        )
        for v in sorted(current_versions.values(), key=lambda item: item.document_version_id)
    ]
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


async def _get_or_build_scope_knowledge_index(
    session: AsyncSession,
    current_versions: dict[str, _ReadyVersion],
    allowed_partitions: list[str],
    *,
    overlay_fingerprint: str = "",
    reference_time: datetime | None = None,
    organization_id: str | None = None,
    principal: VerifiedPrincipal | None = None,
    include_ineligible: bool = False,
) -> _ScopeKnowledgeIndex:
    if not include_ineligible:
        current_versions = {
            vid: ver
            for vid, ver in current_versions.items()
            if ver.knowledge_eligible is True
        }
    version_ids = sorted(current_versions)
    norm_partitions = sorted(set(allowed_partitions))
    if not version_ids or not norm_partitions:
        return _ScopeKnowledgeIndex(
            ku_by_version={},
            ku_by_id={},
            edges_by_ku={},
            ent_exact_versions={},
            hydrated_su_by_version={},
            lineage_by_version_ordinal={},
            propagation_graph=None,
            is_hydration_only=False,
        )
    eligible_col = getattr(DocumentVersion, "knowledge_eligible", None)
    effective_overlay_fp = overlay_fingerprint
    if not effective_overlay_fp and current_versions and norm_partitions:
        scoped_tenants = sorted({v.tenant_id for v in current_versions.values() if v.tenant_id})
        scoped_projects = sorted({v.project_id for v in current_versions.values() if v.project_id})
        scoped_sources = sorted({v.source_id for v in current_versions.values() if v.source_id})
        hidden_doc_ids = (
            await _hidden_reprocess_document_ids(session, scoped_sources)
            if scoped_sources
            else set()
        )
        effective_overlay_fp = await compute_scope_supersession_digest(
            session,
            version_ids=version_ids,
            tenant_ids=scoped_tenants,
            project_ids=scoped_projects,
            allowed_partitions=norm_partitions,
            reference_time=reference_time or datetime.now(UTC),
            organization_id=organization_id,
            allowed_source_ids=scoped_sources or None,
            hidden_document_ids=hidden_doc_ids,
        )
    projects = sorted({v.project_id for v in current_versions.values() if v.project_id})
    scope_versions_digest = _scope_knowledge_digest(current_versions)
    prop_v2_enabled = bool(settings.search_propagation_v2_enabled)
    principal_scope = _principal_cache_scope(principal)
    revocation_epochs = tuple(sorted((await capture_revocation_epoch_snapshot(projects)).items()))
    # O(1) warm epoch cache key using ProjectSearchState + indexed count/max scalars (zero TOAST or 3-way edge joins).
    fast_cache_key: tuple[Any, ...] | None = None
    if version_ids and norm_partitions and projects:
        ku_count_preds: list[Any] = [
            KnowledgeUnit.document_version_id.in_(version_ids),
            KnowledgeUnit.is_current.is_(True),
            KnowledgeUnit.security_partition_id.in_(norm_partitions),
            DocumentVersion.status != "REVOKED",
        ]
        if not include_ineligible:
            ku_count_preds.append(DocumentVersion.status.notin_(_INELIGIBLE_VERSION_STATUSES))
            if eligible_col is not None:
                ku_count_preds.append(eligible_col.is_(True))
        ku_count_sq = (
            select(func.count(KnowledgeUnit.id))
            .join(DocumentVersion, DocumentVersion.id == KnowledgeUnit.document_version_id)
            .where(*ku_count_preds)
            .scalar_subquery()
        )
        gb_count_sq = (
            select(func.count(KnowledgeGraphBuild.id))
            .where(KnowledgeGraphBuild.project_id.in_(projects))
            .scalar_subquery()
        )
        gb_max_sq = (
            select(func.max(KnowledgeGraphBuild.id))
            .where(KnowledgeGraphBuild.project_id.in_(projects))
            .scalar_subquery()
        )
        edge_count_sq = (
            select(func.count(KnowledgeGraphEdge.id))
            .where(
                KnowledgeGraphEdge.project_id.in_(projects),
                KnowledgeGraphEdge.edge_type.in_(("CONTRADICTS", "SUPERSEDES")),
            )
            .scalar_subquery()
        )
        edge_max_sq = (
            select(func.max(KnowledgeGraphEdge.id))
            .where(
                KnowledgeGraphEdge.project_id.in_(projects),
                KnowledgeGraphEdge.edge_type.in_(("CONTRADICTS", "SUPERSEDES")),
            )
            .scalar_subquery()
        )
        typed_count_sq = (
            select(func.count(TypedEntityLink.id))
            .where(
                TypedEntityLink.project_id.in_(projects),
                TypedEntityLink.security_partition_id.in_(norm_partitions),
            )
            .scalar_subquery()
        )
        typed_max_sq = (
            select(func.max(TypedEntityLink.id))
            .where(
                TypedEntityLink.project_id.in_(projects),
                TypedEntityLink.security_partition_id.in_(norm_partitions),
            )
            .scalar_subquery()
        )
        typed_max_created_sq = (
            select(func.max(TypedEntityLink.created_at))
            .where(
                TypedEntityLink.project_id.in_(projects),
                TypedEntityLink.security_partition_id.in_(norm_partitions),
            )
            .scalar_subquery()
        )
        fp_rows = (
            await session.execute(
                select(
                    ProjectSearchState.project_id,
                    ProjectSearchState.active_search_epoch,
                    ProjectSearchState.active_tree_version,
                    ku_count_sq,
                    gb_count_sq,
                    gb_max_sq,
                    edge_count_sq,
                    edge_max_sq,
                    typed_count_sq,
                    typed_max_sq,
                    typed_max_created_sq,
                ).where(ProjectSearchState.project_id.in_(projects))
            )
        ).all()
        if fp_rows:
            state_sig = tuple(sorted((str(r[0]), int(r[1] or 0), str(r[2] or "")) for r in fp_rows))
            agg_sig = (
                fp_rows[0][3],
                fp_rows[0][4],
                fp_rows[0][5],
                fp_rows[0][6],
                fp_rows[0][7],
                fp_rows[0][8],
                fp_rows[0][9],
                fp_rows[0][10],
            )
            fast_cache_key = (
                scope_versions_digest,
                tuple(norm_partitions),
                state_sig,
                agg_sig,
                effective_overlay_fp,
                prop_v2_enabled,
                principal_scope,
                bool(include_ineligible),
                revocation_epochs,
            )
            epoch_hit = _SCOPE_KNOWLEDGE_EPOCH_CACHE.get(fast_cache_key)
            if epoch_hit is not None:
                hit_digest, hit_index = epoch_hit
                if hit_digest in _SCOPE_KNOWLEDGE_INDEX_CACHE:
                    _SCOPE_KNOWLEDGE_EPOCH_CACHE.move_to_end(fast_cache_key)
                    return hit_index
                _SCOPE_KNOWLEDGE_EPOCH_CACHE.pop(fast_cache_key, None)

    ku_scope_preds: list[Any] = [
        KnowledgeUnit.document_version_id.in_(version_ids),
        KnowledgeUnit.is_current.is_(True),
        KnowledgeUnit.security_partition_id.in_(norm_partitions),
        DocumentVersion.status != "REVOKED",
    ]
    if not include_ineligible:
        ku_scope_preds.append(DocumentVersion.status.notin_(_INELIGIBLE_VERSION_STATUSES))
        if eligible_col is not None:
            ku_scope_preds.append(eligible_col.is_(True))
    checksum_rows = (
        await session.execute(
            select(KnowledgeUnit.id, KnowledgeUnit.checksum, KnowledgeUnit.project_id)
            .join(DocumentVersion, DocumentVersion.id == KnowledgeUnit.document_version_id)
            .where(*ku_scope_preds)
        )
    ).all()
    checksums = {uid: value for uid, value, _project in checksum_rows}
    projects_set = set(projects)
    active_rows = (await session.execute(select(
        TreeManifest.project_id, TreeManifest.manifest_json["knowledge_graph_build_id"].as_string(),
    ).join(ProjectSearchState, ProjectSearchState.active_tree_version == TreeManifest.tree_version)
        .where(TreeManifest.project_id.in_(projects_set), TreeManifest.status == "ACTIVE"))).all()
    pinned = {project: build for project, build in active_rows if build}
    active_graphs = set(pinned.values())
    graph_rows = (await session.execute(select(
        KnowledgeGraphBuild.id, KnowledgeGraphBuild.project_id, KnowledgeGraphBuild.manifest_json["units"],
    ).where(KnowledgeGraphBuild.project_id.in_(projects_set),
            (KnowledgeGraphBuild.id.in_(active_graphs)) | KnowledgeGraphBuild.input_fingerprint.is_(None)))).all()
    graph_ids = []
    for project in projects_set:
        wanted = {uid: value for uid, value, scope_project in checksum_rows if scope_project == project}
        candidates = []
        for build_id, build_project, pairs in graph_rows:
            if build_project != project:
                continue
            if project in pinned and build_id != pinned[project]:
                continue
            inventory = dict(pairs or [])
            relevant = {uid: value for uid, value in wanted.items() if uid in inventory}
            if wanted and relevant == wanted and all(inventory[uid] == value for uid, value in wanted.items()):
                candidates.append((build_id in active_graphs, len(relevant), build_id))
        if candidates:
            graph_ids.append(max(candidates)[2])
    kg_edge_ids: list[str] = []
    if projects_set and norm_partitions and version_ids:
        edge_src_su = aliased(SearchUnit)
        edge_tgt_su = aliased(SearchUnit)
        edge_src_dv = aliased(DocumentVersion)
        edge_tgt_dv = aliased(DocumentVersion)
        kg_edge_preds: list[Any] = [
            KnowledgeGraphEdge.project_id.in_(projects_set),
            KnowledgeGraphEdge.edge_type.in_(("CONTRADICTS", "SUPERSEDES")),
            edge_src_su.document_version_id.in_(version_ids),
            edge_tgt_su.document_version_id.in_(version_ids),
            edge_src_su.security_partition_id.in_(norm_partitions),
            edge_tgt_su.security_partition_id.in_(norm_partitions),
            edge_src_dv.status != "REVOKED",
            edge_tgt_dv.status != "REVOKED",
        ]
        if not include_ineligible:
            kg_edge_preds.extend(
                [
                    edge_src_dv.status.notin_(_INELIGIBLE_VERSION_STATUSES),
                    edge_tgt_dv.status.notin_(_INELIGIBLE_VERSION_STATUSES),
                ]
            )
            if eligible_col is not None:
                kg_edge_preds.extend(
                    [
                        edge_src_dv.knowledge_eligible.is_(True),
                        edge_tgt_dv.knowledge_eligible.is_(True),
                    ]
                )
        kg_edge_ids = sorted(
            str(eid)
            for (eid,) in (
                await session.execute(
                    select(KnowledgeGraphEdge.id)
                    .join(edge_src_su, edge_src_su.id == KnowledgeGraphEdge.source_unit_id)
                    .join(edge_tgt_su, edge_tgt_su.id == KnowledgeGraphEdge.target_unit_id)
                    .join(edge_src_dv, edge_src_dv.id == edge_src_su.document_version_id)
                    .join(edge_tgt_dv, edge_tgt_dv.id == edge_tgt_su.document_version_id)
                    .where(*kg_edge_preds)
                )
            ).all()
        )
    typed_link_rows: list[Any] = []
    typed_link_ids: list[str] = []
    if prop_v2_enabled and projects_set and norm_partitions:
        typed_link_rows = list(
            (
                await session.scalars(
                    select(TypedEntityLink).where(
                        TypedEntityLink.project_id.in_(projects_set),
                        TypedEntityLink.security_partition_id.in_(norm_partitions),
                    )
                )
            ).all()
        )
        typed_link_ids = sorted(str(link.id) for link in typed_link_rows)
    digest = hashlib.sha256(repr((
        scope_versions_digest,
        norm_partitions,
        sorted(checksums.items()),
        sorted(graph_ids),
        kg_edge_ids,
        typed_link_ids,
        effective_overlay_fp,
        prop_v2_enabled,
        principal_scope,
        bool(include_ineligible),
        revocation_epochs,
    )).encode()).hexdigest()
    cached = _SCOPE_KNOWLEDGE_INDEX_CACHE.get(digest)
    if cached is not None:
        if fast_cache_key is not None:
            _SCOPE_KNOWLEDGE_EPOCH_CACHE[fast_cache_key] = (digest, cached)
            _SCOPE_KNOWLEDGE_EPOCH_CACHE.move_to_end(fast_cache_key)
            while len(_SCOPE_KNOWLEDGE_EPOCH_CACHE) > _SCOPE_KNOWLEDGE_EPOCH_CACHE_MAX:
                _SCOPE_KNOWLEDGE_EPOCH_CACHE.popitem(last=False)
        return cached

    # Lean non-TOAST scan: read entity_index_json & sparse_index_json without touching TOASTed dense vectors.
    ku_rows = (
        await session.execute(
            select(
                KnowledgeUnit.id,
                KnowledgeUnit.document_version_id,
                KnowledgeUnit.ordinal,
                KnowledgeUnit.tenant_id,
                KnowledgeUnit.project_id,
                KnowledgeUnit.security_partition_id,
                KnowledgeUnit.provenance_json,
                KnowledgeUnit.entity_index_json,
                KnowledgeUnit.sparse_index_json,
                KnowledgeUnit.text,
            )
            .join(DocumentVersion, DocumentVersion.id == KnowledgeUnit.document_version_id)
            .where(*ku_scope_preds)
        )
    ).all()

    # Fallback to features_json ONLY for legacy rows where lean columns have not been backfilled yet.
    fallback_ids = [
        str(row[0])
        for row in ku_rows
        if row[7] is None
    ]
    fallback_features_by_id: dict[str, dict[str, Any]] = {}
    if fallback_ids:
        for offset in range(0, len(fallback_ids), 500):
            fb_rows = (
                await session.execute(
                    select(KnowledgeUnit.id, KnowledgeUnit.features_json).where(
                        KnowledgeUnit.id.in_(fallback_ids[offset : offset + 500])
                    )
                )
            ).all()
            for fb_id, fb_feat in fb_rows:
                if isinstance(fb_feat, dict):
                    fallback_features_by_id[str(fb_id)] = fb_feat

    ku_by_version: dict[str, list[_CompactKU]] = defaultdict(list)
    ku_by_id: dict[str, _CompactKU] = {}
    ent_exact_versions: dict[str, set[str]] = defaultdict(set)
    prop_kus: list[PropagationKU] = []
    ku_id_by_ver_ord: dict[tuple[str, int], str] = {}

    for (
        ku_id,
        ver_id,
        ordinal,
        tenant_id,
        project_id,
        partition_id,
        prov_val,
        ents_col_val,
        sparse_col_val,
        ku_text,
    ) in ku_rows:
        ver_id_str = str(ver_id)
        ver = current_versions.get(ver_id_str)
        if (
            ver is None
            or tenant_id != ver.tenant_id
            or project_id != ver.project_id
            or partition_id != ver.partition_id
        ):
            continue
        sec_path_raw = (
            prov_val.get("section_path")
            if isinstance(prov_val, dict)
            else prov_val
        )
        sec_path_str = str(sec_path_raw or "")
        sec_path_norm = re.sub(
            r"[\s_-]+",
            " ",
            sec_path_str.lower(),
        )
        fb_feat = fallback_features_by_id.get(str(ku_id))
        ents_source = ents_col_val if ents_col_val is not None else (fb_feat.get("entities") if fb_feat else [])
        ents_iter = (
            ents_source.get("entities", [])
            if isinstance(ents_source, dict)
            else (ents_source if isinstance(ents_source, (list, tuple)) else [])
        )
        sparse_source = (
            sparse_col_val if sparse_col_val is not None else (fb_feat.get("sparse") if fb_feat else [])
        )
        sparse_pairs: list[tuple[str, int]] = []
        if isinstance(sparse_source, (list, tuple)):
            for item in sparse_source:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    t_str = str(item[0] or "").strip()
                    if t_str:
                        try:
                            sparse_pairs.append((t_str, int(item[1])))
                        except (TypeError, ValueError):
                            pass
        artifact_codes = _extract_artifact_codes(f"{sec_path_str}\n{ku_text or ''}")
        uri_slugs = _extract_uri_slugs(ku_text or "")
        for raw_e in ents_iter:
            artifact_codes.update(_extract_artifact_codes(str(raw_e)))
            uri_slugs.update(_extract_uri_slugs(str(raw_e)))
        raw_ents = tuple(
            dict.fromkeys(
                [
                    *(str(e).strip() for e in ents_iter if str(e).strip()),
                    *sorted(artifact_codes),
                    *sorted(uri_slugs),
                ]
            )
        )
        norm_ents = frozenset(
            {
                *(re.sub(r"[\s_-]+", " ", e.lower()) for e in raw_ents),
                *artifact_codes,
                *uri_slugs,
            }
        )
        compact = _CompactKU(
            id=str(ku_id),
            document_version_id=ver_id_str,
            ordinal=int(ordinal),
            sec_path_norm=sec_path_norm,
            entities_raw=raw_ents,
            entities_norm=norm_ents,
        )
        ku_by_version[ver_id_str].append(compact)
        ku_by_id[compact.id] = compact
        ku_id_by_ver_ord[(ver_id_str, int(ordinal))] = compact.id
        for e_norm in norm_ents:
            ent_exact_versions[e_norm].add(ver_id_str)
        if prop_v2_enabled:
            resolved_auth_tier = (
                int(ver.authority_tier)
                if isinstance(ver.authority_tier, int) and not isinstance(ver.authority_tier, bool)
                else 2
            )
            prop_kus.append(
                PropagationKU(
                    id=compact.id,
                    document_version_id=ver_id_str,
                    document_id=ver.document_id,
                    ordinal=int(ordinal),
                    security_partition_id=str(partition_id),
                    section_path=sec_path_str,
                    entities=raw_ents,
                    sparse_terms=tuple(sparse_pairs),
                    text_for_sparse=(str(ku_text or "") if not sparse_pairs else ""),
                    authority_tier=resolved_auth_tier,
                    logical_source_id=str(ver.logical_source_id or ""),
                )
            )

    edges_by_ku: dict[str, list[tuple[str, float]]] = defaultdict(list)
    if (not prop_v2_enabled) and ku_by_id and graph_ids:
        edge_rows = (
            await session.execute(
                select(
                    KnowledgeUnitEdge.source_unit_id,
                    KnowledgeUnitEdge.target_unit_id,
                    KnowledgeUnitEdge.weight,
                ).where(
                    KnowledgeUnitEdge.weight >= 0.55,
                    KnowledgeUnitEdge.build_id.in_(graph_ids),
                    KnowledgeUnitEdge.security_partition_id.in_(allowed_partitions),
                )
            )
        ).all()
        best_pair_weights: dict[tuple[str, str], float] = {}
        for src_id, tgt_id, weight in edge_rows:
            s_str, t_str = str(src_id), str(tgt_id)
            if s_str == t_str or s_str not in ku_by_id or t_str not in ku_by_id:
                continue
            w_val = float(weight or 0.0)
            pair = (s_str, t_str) if s_str < t_str else (t_str, s_str)
            if w_val > best_pair_weights.get(pair, 0.0):
                best_pair_weights[pair] = w_val
        for (s_str, t_str), w_val in best_pair_weights.items():
            edges_by_ku[s_str].append((t_str, w_val))
            edges_by_ku[t_str].append((s_str, w_val))
        for k_id in edges_by_ku:
            edges_by_ku[k_id].sort(key=lambda item: (-item[1], item[0]))

    lineage_by_version_ordinal: dict[tuple[str, int], list[tuple[str, int, int, float, str]]] = defaultdict(list)
    ver_meta_preds: list[Any] = [
        DocumentVersion.id.in_(version_ids),
        DocumentVersion.status != "REVOKED",
    ]
    if not include_ineligible:
        ver_meta_preds.append(DocumentVersion.status.notin_(_INELIGIBLE_VERSION_STATUSES))
        if eligible_col is not None:
            ver_meta_preds.append(eligible_col.is_(True))
    ver_meta_rows = (
        await session.execute(
            select(DocumentVersion.id, DocumentVersion.metadata_json).where(*ver_meta_preds)
        )
    ).all()
    raw_block_cands: list[tuple[str, str, str, str, str]] = []
    cand_block_ids: set[str] = set()
    for v_id_raw, meta_json in ver_meta_rows:
        if not isinstance(meta_json, dict):
            continue
        dedup_cands = meta_json.get("dedup_candidates")
        if not isinstance(dedup_cands, list):
            continue
        for cand in dedup_cands:
            if not isinstance(cand, dict):
                continue
            rel_type = str(cand.get("relation_type") or cand.get("relation") or "")
            if rel_type not in {"CONTRADICTS", "SUPERSEDES"}:
                continue
            sb_id = str(cand.get("source_block_id") or "")
            tb_id = str(cand.get("target_block_id") or "")
            sv_id = str(cand.get("source_version_id") or v_id_raw or "")
            tv_id = str(cand.get("target_version_id") or "")
            if (
                not sb_id
                or not tb_id
                or sv_id not in current_versions
                or tv_id not in current_versions
                or current_versions[sv_id].tenant_id != current_versions[tv_id].tenant_id
                or current_versions[sv_id].project_id != current_versions[tv_id].project_id
            ):
                continue
            cand_block_ids.add(sb_id)
            cand_block_ids.add(tb_id)
            raw_block_cands.append((sb_id, tb_id, sv_id, tv_id, rel_type))

    if cand_block_ids:
        blk_ord_rows = (
            await session.execute(
                select(
                    CanonicalBlock.id,
                    CanonicalBlock.document_version_id,
                    CanonicalBlock.ordinal,
                ).where(CanonicalBlock.id.in_(sorted(cand_block_ids)))
            )
        ).all()
        ord_by_block = {
            (str(b_id), str(b_ver)): int(b_ord)
            for b_id, b_ver, b_ord in blk_ord_rows
        }
        for sb_id, tb_id, sv_id, tv_id, rel_type in raw_block_cands:
            s_ord_val = ord_by_block.get((sb_id, sv_id))
            t_ord_val = ord_by_block.get((tb_id, tv_id))
            if s_ord_val is None or t_ord_val is None:
                continue
            if rel_type == "CONTRADICTS":
                lineage_by_version_ordinal[(sv_id, s_ord_val)].append(
                    (tv_id, t_ord_val, t_ord_val, 0.92, "CONTRADICTS")
                )
                lineage_by_version_ordinal[(tv_id, t_ord_val)].append(
                    (sv_id, s_ord_val, s_ord_val, 0.92, "CONTRADICTS")
                )
            elif rel_type == "SUPERSEDES":
                lineage_by_version_ordinal[(tv_id, t_ord_val)].append(
                    (sv_id, s_ord_val, s_ord_val, 0.94, "SUPERSEDED_BY")
                )
                lineage_by_version_ordinal[(sv_id, s_ord_val)].append(
                    (tv_id, t_ord_val, t_ord_val, 0.88, "SUPERSEDES")
                )

    if kg_edge_ids:
        src_su = aliased(SearchUnit)
        tgt_su = aliased(SearchUnit)
        src_b_from = aliased(CanonicalBlock)
        src_b_to = aliased(CanonicalBlock)
        tgt_b_from = aliased(CanonicalBlock)
        tgt_b_to = aliased(CanonicalBlock)
        kg_rows = (
            await session.execute(
                select(
                    KnowledgeGraphEdge.edge_type,
                    src_su.document_version_id,
                    src_su.security_partition_id,
                    src_b_from.ordinal,
                    src_b_to.ordinal,
                    tgt_su.document_version_id,
                    tgt_su.security_partition_id,
                    tgt_b_from.ordinal,
                    tgt_b_to.ordinal,
                )
                .join(src_su, src_su.id == KnowledgeGraphEdge.source_unit_id)
                .join(tgt_su, tgt_su.id == KnowledgeGraphEdge.target_unit_id)
                .join(src_b_from, src_b_from.id == src_su.block_from_id)
                .join(src_b_to, src_b_to.id == src_su.block_to_id)
                .join(tgt_b_from, tgt_b_from.id == tgt_su.block_from_id)
                .join(tgt_b_to, tgt_b_to.id == tgt_su.block_to_id)
                .where(
                    KnowledgeGraphEdge.id.in_(kg_edge_ids),
                    src_su.document_version_id.in_(version_ids),
                    tgt_su.document_version_id.in_(version_ids),
                    src_su.security_partition_id.in_(allowed_partitions),
                    tgt_su.security_partition_id.in_(allowed_partitions),
                )
            )
        ).all()
        for (
            edge_type_val,
            sv_raw,
            s_part,
            s_from_ord,
            s_to_ord,
            tv_raw,
            t_part,
            t_from_ord,
            t_to_ord,
        ) in kg_rows:
            sv_id, tv_id = str(sv_raw), str(tv_raw)
            if (
                sv_id not in current_versions
                or tv_id not in current_versions
                or current_versions[sv_id].partition_id != str(s_part)
                or current_versions[tv_id].partition_id != str(t_part)
                or current_versions[sv_id].tenant_id != current_versions[tv_id].tenant_id
                or current_versions[sv_id].project_id != current_versions[tv_id].project_id
            ):
                continue
            ss_lo, ss_hi = min(int(s_from_ord), int(s_to_ord)), max(int(s_from_ord), int(s_to_ord))
            tt_lo, tt_hi = min(int(t_from_ord), int(t_to_ord)), max(int(t_from_ord), int(t_to_ord))
            e_type = str(edge_type_val)
            if e_type == "CONTRADICTS":
                for o_val in range(ss_lo, ss_hi + 1):
                    lineage_by_version_ordinal[(sv_id, o_val)].append(
                        (tv_id, tt_lo, tt_hi, 0.92, "CONTRADICTS")
                    )
                for o_val in range(tt_lo, tt_hi + 1):
                    lineage_by_version_ordinal[(tv_id, o_val)].append(
                        (sv_id, ss_lo, ss_hi, 0.92, "CONTRADICTS")
                    )
            elif e_type == "SUPERSEDES":
                for o_val in range(tt_lo, tt_hi + 1):
                    lineage_by_version_ordinal[(tv_id, o_val)].append(
                        (sv_id, ss_lo, ss_hi, 0.94, "SUPERSEDED_BY")
                    )
                for o_val in range(ss_lo, ss_hi + 1):
                    lineage_by_version_ordinal[(sv_id, o_val)].append(
                        (tv_id, tt_lo, tt_hi, 0.88, "SUPERSEDES")
                    )

    propagation_graph: ScopePropagationGraph | None = None
    if prop_v2_enabled and prop_kus:
        typed_records: list[TypedEdgeRecord] = []
        seen_typed_keys: set[tuple[str, str, str]] = set()

        def _append_typed_edge(rec: TypedEdgeRecord) -> None:
            key = (rec.source_ku_id, rec.target_ku_id, rec.edge_type)
            if rec.source_ku_id == rec.target_ku_id or key in seen_typed_keys:
                return
            seen_typed_keys.add(key)
            typed_records.append(rec)

        # Map explicit TypedEntityLink rows into KU-level directed edges (respecting partition ACL).
        first_ku_by_ver = {
            v_id: min(ku_list, key=lambda item: item.ordinal).id
            for v_id, ku_list in ku_by_version.items()
            if ku_list
        }
        # Dynamically resolve LOGICAL_SOURCE from ACL-verified ready versions (active preferred over superseded).
        first_ku_by_logical_source: dict[str, str] = {}
        for v_id, ver in sorted(
            current_versions.items(),
            key=lambda item: (bool(item[1].is_superseded), item[0]),
        ):
            lsid = str(ver.logical_source_id or "").strip()
            if lsid and v_id in first_ku_by_ver and lsid not in first_ku_by_logical_source:
                first_ku_by_logical_source[lsid] = first_ku_by_ver[v_id]

        def _resolve_link_ku(kind: str, ref_id: str) -> str | None:
            ref = str(ref_id or "").strip()
            if not ref:
                return None
            if kind == "KNOWLEDGE_UNIT":
                return ref if ref in ku_by_id else None
            if kind == "DOCUMENT_VERSION":
                return first_ku_by_ver.get(ref)
            if kind == "LOGICAL_SOURCE":
                return first_ku_by_logical_source.get(ref)
            return None

        # Group TASK-attached artifacts by (security_partition_id, task_ref_id) for SAME_TASK pairing.
        task_attached_kus: dict[tuple[str, str], dict[str, tuple[datetime | None, datetime | None]]] = defaultdict(dict)
        for link in typed_link_rows:
            s_ku = _resolve_link_ku(str(link.source_kind), str(link.source_ref_id))
            if s_ku is None:
                continue
            target_kind = str(link.target_kind)
            target_ref = str(link.target_ref_id or "").strip()
            if target_kind == "TASK":
                if target_ref:
                    task_attached_kus[(str(link.security_partition_id), target_ref)][s_ku] = (
                        link.valid_from,
                        link.valid_to,
                    )
                continue
            t_ku = _resolve_link_ku(target_kind, target_ref)
            if t_ku and s_ku != t_ku:
                _append_typed_edge(
                    TypedEdgeRecord(
                        source_ku_id=s_ku,
                        target_ku_id=t_ku,
                        edge_type=str(link.edge_type),
                        weight=float(link.weight or 1.0),
                        valid_from=link.valid_from,
                        valid_to=link.valid_to,
                        occurred_at=link.occurred_at,
                    )
                )

        # Pair distinct artifacts sharing the same TASK within the same partition (cap <= 16 to avoid O(N^2) hub noise).
        for (_part_id, _task_ref), ku_bounds in task_attached_kus.items():
            if not (2 <= len(ku_bounds) <= 16):
                continue
            ordered_kus = sorted(ku_bounds.items(), key=lambda item: item[0])
            for idx_a in range(len(ordered_kus)):
                ku_a, (vf_a, vt_a) = ordered_kus[idx_a]
                for idx_b in range(idx_a + 1, len(ordered_kus)):
                    ku_b, (vf_b, vt_b) = ordered_kus[idx_b]
                    vf_pair = max(vf_a, vf_b) if (vf_a is not None and vf_b is not None) else (vf_a or vf_b)
                    vt_pair = min(vt_a, vt_b) if (vt_a is not None and vt_b is not None) else (vt_a or vt_b)
                    _append_typed_edge(
                        TypedEdgeRecord(
                            source_ku_id=ku_a,
                            target_ku_id=ku_b,
                            edge_type="SAME_TASK",
                            weight=0.85,
                            valid_from=vf_pair,
                            valid_to=vt_pair,
                        )
                    )
                    _append_typed_edge(
                        TypedEdgeRecord(
                            source_ku_id=ku_b,
                            target_ku_id=ku_a,
                            edge_type="SAME_TASK",
                            weight=0.85,
                            valid_from=vf_pair,
                            valid_to=vt_pair,
                        )
                    )

        # Project DocumentVersion.supersedes_id in-memory into DirectedTypedGraph (zero extra DB writes).
        for v_id, ver in current_versions.items():
            sup_id = str(ver.supersedes_id or "").strip()
            if not sup_id:
                continue
            new_ku = first_ku_by_ver.get(v_id)
            old_ku = first_ku_by_ver.get(sup_id)
            if new_ku and old_ku and new_ku != old_ku:
                _append_typed_edge(
                    TypedEdgeRecord(
                        source_ku_id=new_ku,
                        target_ku_id=old_ku,
                        edge_type="SUPERSEDES",
                        weight=0.92,
                    )
                )
                _append_typed_edge(
                    TypedEdgeRecord(
                        source_ku_id=old_ku,
                        target_ku_id=new_ku,
                        edge_type="SUPERSEDED_BY",
                        weight=0.92,
                    )
                )

        # Also project lineage_by_version_ordinal (CONTRADICTS / SUPERSEDES / SUPERSEDED_BY) into DirectedTypedGraph.
        for (sv_id, s_ord), targets in lineage_by_version_ordinal.items():
            s_ku_id = ku_id_by_ver_ord.get((sv_id, s_ord))
            if not s_ku_id:
                continue
            for tv_id, t_lo, t_hi, rel_w, rel_kind in targets:
                for t_ord in range(t_lo, t_hi + 1):
                    t_ku_id = ku_id_by_ver_ord.get((tv_id, t_ord))
                    if t_ku_id and t_ku_id != s_ku_id:
                        _append_typed_edge(
                            TypedEdgeRecord(
                                source_ku_id=s_ku_id,
                                target_ku_id=t_ku_id,
                                edge_type=rel_kind,
                                weight=float(rel_w),
                            )
                        )
        propagation_graph = build_scope_propagation_graph(prop_kus, typed_edges=typed_records)

    index = _ScopeKnowledgeIndex(
        ku_by_version=dict(ku_by_version),
        ku_by_id=ku_by_id,
        edges_by_ku=dict(edges_by_ku),
        ent_exact_versions=dict(ent_exact_versions),
        hydrated_su_by_version={},
        lineage_by_version_ordinal=dict(lineage_by_version_ordinal),
        propagation_graph=propagation_graph,
        is_hydration_only=False,
    )
    if len(_SCOPE_KNOWLEDGE_INDEX_CACHE) >= _SCOPE_KNOWLEDGE_INDEX_CACHE_MAX:
        _SCOPE_KNOWLEDGE_INDEX_CACHE.pop(next(iter(_SCOPE_KNOWLEDGE_INDEX_CACHE)))
    _SCOPE_KNOWLEDGE_INDEX_CACHE[digest] = index
    if fast_cache_key is not None:
        _SCOPE_KNOWLEDGE_EPOCH_CACHE[fast_cache_key] = (digest, index)
        _SCOPE_KNOWLEDGE_EPOCH_CACHE.move_to_end(fast_cache_key)
        while len(_SCOPE_KNOWLEDGE_EPOCH_CACHE) > _SCOPE_KNOWLEDGE_EPOCH_CACHE_MAX:
            _SCOPE_KNOWLEDGE_EPOCH_CACHE.popitem(last=False)
    return index


async def _hydrate_versions_cached(
    session: AsyncSession,
    version_ids: Sequence[str],
    current_versions: dict[str, _ReadyVersion],
    sources: list[SearchableSource],
    *,
    principal: VerifiedPrincipal | None = None,
    include_ineligible: bool = False,
) -> dict[str, list[tuple[RetrievedSection, int, int]]]:
    """Hydrate SearchUnits for specific versions using bounded LRU cache — NEVER loads full scope graph."""
    bind_key = id(session.bind) if getattr(session, "bind", None) is not None else 0
    allowed_source_ids = tuple(sorted({str(source.id) for source in sources if getattr(source, "id", None)}))
    principal_scope = _principal_cache_scope(principal)
    project_ids = {
        v.project_id
        for v_id in version_ids
        if (v := current_versions.get(v_id)) is not None and v.project_id
    }
    revocation_epochs = await capture_revocation_epoch_snapshot(project_ids)
    result: dict[str, list[tuple[RetrievedSection, int, int]]] = {}
    cache_miss_ids: list[str] = []
    cache_keys_by_vid: dict[str, tuple[Any, ...]] = {}

    for v_id in dict.fromkeys(version_ids):
        ver = current_versions.get(v_id)
        if ver is None or (not include_ineligible and ver.knowledge_eligible is not True):
            continue
        c_key = (
            bind_key,
            v_id,
            str(ver.search_manifest_checksum or ""),
            ver.tenant_id,
            ver.project_id,
            ver.source_id,
            ver.partition_id,
            bool(ver.knowledge_eligible),
            bool(include_ineligible),
            revocation_epochs.get(ver.project_id, 0),
            principal_scope,
            allowed_source_ids,
        )
        cache_keys_by_vid[v_id] = c_key
        cached_items = _HYDRATED_VERSION_SU_CACHE.get(c_key)
        if cached_items is not None:
            _HYDRATED_VERSION_SU_CACHE.move_to_end(c_key)
            result[v_id] = list(cached_items)
        else:
            cache_miss_ids.append(v_id)

    if not cache_miss_ids:
        return result

    eligible_col = getattr(DocumentVersion, "knowledge_eligible", None)
    start_block = aliased(CanonicalBlock)
    end_block = aliased(CanonicalBlock)
    su_where_preds: list[Any] = [
        SearchUnit.document_version_id.in_(cache_miss_ids),
        start_block.document_version_id == SearchUnit.document_version_id,
        end_block.document_version_id == SearchUnit.document_version_id,
        Document.source_id.in_(list(allowed_source_ids)),
        Document.is_active.is_(True),
        DocumentVersion.status != "REVOKED",
    ]
    if not include_ineligible:
        su_where_preds.append(DocumentVersion.status.notin_(_INELIGIBLE_VERSION_STATUSES))
        if eligible_col is not None:
            su_where_preds.append(eligible_col.is_(True))
    su_rows = (
        await session.execute(
            select(
                SearchUnit,
                Document.id,
                Document.filename,
                Document.source_id,
                DocumentVersion.version_no,
                start_block.source_anchor,
                start_block.ordinal,
                end_block.ordinal,
                Document.logical_source_id,
            )
            .join(DocumentVersion, DocumentVersion.id == SearchUnit.document_version_id)
            .join(Document, Document.id == DocumentVersion.document_id)
            .join(start_block, start_block.id == SearchUnit.block_from_id)
            .join(end_block, end_block.id == SearchUnit.block_to_id)
            .where(*su_where_preds)
            .order_by(start_block.ordinal.asc(), end_block.ordinal.asc(), SearchUnit.id.asc())
        )
    ).all()
    blocks_by_version: dict[str, list[tuple[int, str]]] = defaultdict(list)
    if su_rows:
        blk_rows = (
            await session.execute(
                select(
                    CanonicalBlock.document_version_id,
                    CanonicalBlock.ordinal,
                    CanonicalBlock.normalized_text,
                )
                .where(
                    CanonicalBlock.document_version_id.in_(cache_miss_ids),
                    CanonicalBlock.is_boilerplate.is_(False),
                )
                .order_by(CanonicalBlock.document_version_id, CanonicalBlock.ordinal)
            )
        ).all()
        for b_ver_id, b_ord, b_text in blk_rows:
            blocks_by_version[str(b_ver_id)].append((int(b_ord), str(b_text or "")))

    fresh_by_vid: dict[str, list[tuple[RetrievedSection, int, int]]] = {v_id: [] for v_id in cache_miss_ids}
    for raw_su_row in su_rows:
        row_tuple = tuple(raw_su_row)
        unit, doc_id, filename, source_id, version_no, anchor, s_ord, e_ord = row_tuple[:8]
        logical_source_id = row_tuple[8] if len(row_tuple) > 8 else None
        v_id_str = str(unit.document_version_id)
        ver = current_versions.get(v_id_str)
        if (
            ver is None
            or ver.source_id != str(source_id)
            or ver.partition_id != str(unit.security_partition_id)
            or s_ord > e_ord
            or int(unit.page_from or 0) < 1
            or int(unit.page_to or 0) < int(unit.page_from or 0)
            or not isinstance(anchor, str)
            or not anchor.strip()
        ):
            continue
        from sag_api.services.search_index_service import resolve_search_unit_text

        unit_blocks = [
            SimpleNamespace(normalized_text=b_text)
            for b_ord, b_text in blocks_by_version.get(v_id_str, ())
            if int(s_ord) <= b_ord <= int(e_ord)
        ]
        combined_text = resolve_search_unit_text(unit, unit_blocks)
        if (
            not combined_text.strip()
            or hashlib.sha256(combined_text.encode("utf-8")).hexdigest() != unit.content_hash
        ):
            continue
        source_kind, public_source_id = _resolve_public_source_ref(logical_source_id)
        sec_template = RetrievedSection(
            chunk_id=unit.id,
            search_unit_id=unit.id,
            block_from_id=unit.block_from_id,
            block_to_id=unit.block_to_id,
            section_path=unit.section_path,
            heading=unit.section_path or str(filename or ""),
            content=combined_text,
            score=0.0,
            rank=0,
            source_id=ver.source.id,
            source_config_id=ver.source.sag_source_config_id,
            content_hash=unit.content_hash,
            canonical_evidence_verified=True,
            project_id=ver.project_id,
            document_id=str(doc_id),
            public_document_id=public_source_id,
            public_source_id=public_source_id,
            source_kind=source_kind,
            document_version_id=v_id_str,
            document_name=str(filename or ""),
            version_no=int(version_no),
            page_from=int(unit.page_from),
            page_to=int(unit.page_to),
            anchor=anchor.strip(),
            valid_to=ver.valid_to,
            is_superseded=ver.is_superseded,
            authority_tier=ver.authority_tier,
            effective_from=ver.effective_from,
            scope_tags=ver.scope_tags,
        )
        fresh_by_vid[v_id_str].append((sec_template, int(s_ord), int(e_ord)))

    for v_id, items in fresh_by_vid.items():
        c_key = cache_keys_by_vid[v_id]
        _HYDRATED_VERSION_SU_CACHE[c_key] = tuple(items)
        _HYDRATED_VERSION_SU_CACHE.move_to_end(c_key)
        while len(_HYDRATED_VERSION_SU_CACHE) > _HYDRATED_VERSION_SU_CACHE_MAX:
            _HYDRATED_VERSION_SU_CACHE.popitem(last=False)
        result[v_id] = list(items)
    return result


async def _ensure_versions_hydrated(
    session: AsyncSession,
    k_index: _ScopeKnowledgeIndex,
    version_ids: list[str],
    current_versions: dict[str, _ReadyVersion],
    sources: list[SearchableSource],
    *,
    principal: VerifiedPrincipal | None = None,
) -> None:
    unhydrated_version_ids = [
        v_id
        for v_id in version_ids
        if v_id in current_versions
        and current_versions[v_id].knowledge_eligible is True
        and v_id not in k_index.hydrated_su_by_version
    ]
    if not unhydrated_version_ids:
        return
    hydrated = await _hydrate_versions_cached(
        session,
        unhydrated_version_ids,
        current_versions,
        sources,
        principal=principal,
    )
    for v_id in unhydrated_version_ids:
        k_index.hydrated_su_by_version[v_id] = hydrated.get(v_id, [])


async def _hydrate_sibling_sections_for_top_versions(
    *,
    sections: list[RetrievedSection],
    current_versions: dict[str, _ReadyVersion],
    sources: list[SearchableSource],
    limit: int,
    index_holder: list[_ScopeKnowledgeIndex] | None = None,
    superseded_units: Mapping[str, SupersededUnitInfo] | None = None,
    active_conflict_unit_ids: frozenset[str] | set[str] | None = None,
    include_unit_superseded: bool = False,
    overlay_fingerprint: str = "",
    allowed_partitions: list[str] | None = None,
    reference_time: datetime | None = None,
    organization_id: str | None = None,
    principal: VerifiedPrincipal | None = None,
) -> list[RetrievedSection]:
    """Hydrate sibling SearchUnits of top admitted documents directly without loading full scope graph."""
    if not sections or not current_versions:
        return []
    top_version_scores: dict[str, float] = {}
    for sec in sections:
        v_id = str(sec.document_version_id or "")
        ver = current_versions.get(v_id)
        if not v_id or ver is None or ver.knowledge_eligible is not True:
            continue
        if v_id not in top_version_scores:
            if len(top_version_scores) >= limit:
                continue
            top_version_scores[v_id] = float(sec.score or 0.0)
    if not top_version_scores:
        return []

    existing_ids = {str(s.search_unit_id or s.chunk_id or "") for s in sections}
    sup_map = superseded_units or {}
    conflict_ids = active_conflict_unit_ids or frozenset()
    try:
        async with SessionLocal() as session:
            hydrated_map = await _hydrate_versions_cached(
                session,
                list(top_version_scores),
                current_versions,
                sources,
                principal=principal,
            )
            if index_holder is not None:
                index_holder.append(
                    _ScopeKnowledgeIndex(
                        ku_by_version={},
                        ku_by_id={},
                        edges_by_ku={},
                        ent_exact_versions={},
                        hydrated_su_by_version=hydrated_map,
                        lineage_by_version_ordinal={},
                        propagation_graph=None,
                        is_hydration_only=True,
                    )
                )
            siblings: list[RetrievedSection] = []
            for v_id, parent_score in top_version_scores.items():
                for idx_su, (sec_template, _s_ord, _e_ord) in enumerate(
                    hydrated_map.get(v_id, ())
                ):
                    if len(siblings) >= limit:
                        return siblings
                    u_id = str(sec_template.search_unit_id or sec_template.chunk_id or "")
                    if not u_id or u_id in existing_ids:
                        continue
                    decay = max(0.55, 0.72 - 0.03 * idx_su)
                    stamped = _apply_unit_overlay_to_section(
                        sec_template,
                        superseded_units=sup_map,
                        active_conflict_unit_ids=conflict_ids,
                        include_unit_superseded=include_unit_superseded,
                        extra_updates={
                            "score": round(parent_score * decay, 6),
                            "rank": len(sections) + len(siblings),
                        },
                    )
                    if stamped is None:
                        continue
                    existing_ids.add(u_id)
                    siblings.append(stamped)
            return siblings
    except (SQLAlchemyError, TimeoutError, AttributeError, ValueError) as exc:
        log.debug("Skipping sibling SearchUnit hydration: %s", type(exc).__name__)
        return []


_CONTINUOUS_ENTITY_CHAR_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0eff\u1780-\u17ff\u1000-\u109f]"
)


def _is_cjk_or_continuous_entity(text: str) -> bool:
    return bool(_CONTINUOUS_ENTITY_CHAR_RE.search(text))


def _propagation_seed_dense_floor() -> float:
    """Resolve configurable dense floor for propagation seeds without hardcoded 0.45/0.48 clamps (S05a-001)."""
    if settings.search_propagation_seed_dense_floor is not None:
        return float(settings.search_propagation_seed_dense_floor)
    return float(settings.search_propagation_ood_min_score)


async def _expand_multi_hop_sections(
    *,
    seed_sections: list[RetrievedSection],
    unit_ordinals: dict[str, tuple[int, int]],
    current_versions: dict[str, _ReadyVersion],
    existing_unit_ids: set[str],
    sources: list[SearchableSource],
    existing_pool_scores: dict[str, float] | None = None,
    limit: int,
    lineage_only: bool = False,
    query: str = "",
    allow_contradiction_lineage: bool = True,
    preloaded_k_index: _ScopeKnowledgeIndex | None = None,
    allows_superseded: bool = False,
    reference_time: datetime | None = None,
    superseded_units: Mapping[str, SupersededUnitInfo] | None = None,
    active_conflict_unit_ids: frozenset[str] | set[str] | None = None,
    include_unit_superseded: bool | None = None,
    overlay_fingerprint: str = "",
    allowed_partitions: list[str] | None = None,
    organization_id: str | None = None,
    temporal_mode: str = "current_effective",
    suppressed_stage1_losers: Sequence[Any] = (),
    force_v2_channels: bool = False,
    explicit_multi_hop: bool | None = None,
    query_entity_count: int = 0,
    propagation_trace_out: dict[str, Any] | None = None,
    principal: VerifiedPrincipal | None = None,
) -> list[RetrievedSection]:
    """Multi-Data Propagation Engine v2 (or v1 fallback) over ACL-scoped eligible graphs, BM25 residual, and active supersessions."""
    current_versions = {
        vid: ver
        for vid, ver in current_versions.items()
        if ver.knowledge_eligible is True
    }
    if (not seed_sections and not suppressed_stage1_losers) or not current_versions:
        return []
    if (
        lineage_only
        and not suppressed_stage1_losers
        and preloaded_k_index is not None
        and not preloaded_k_index.is_hydration_only
        and not preloaded_k_index.lineage_by_version_ordinal
    ):
        return []
    pool_scores = existing_pool_scores or {}
    seed_ranges: list[tuple[str, int, int, float]] = []
    ordered_seeds = sorted(seed_sections, key=lambda s: -float(s.score or 0.0))
    top_anchor_score = max((float(s.score or 0.5) for s in ordered_seeds[:1]), default=0.5)
    seed_dense_floor = _propagation_seed_dense_floor()
    for idx_s, section in enumerate(ordered_seeds[:limit]):
        s_val = max(0.05, float(section.score or 0.5))
        if idx_s == 1 and s_val < 0.82 * top_anchor_score:
            continue
        if idx_s >= 2 and s_val < 0.90 * top_anchor_score:
            continue
        if (
            idx_s >= 1
            and settings.search_propagation_v2_enabled
            and not lineage_only
            and section.raw_dense_score is not None
            and float(section.raw_dense_score) < seed_dense_floor
        ):
            continue
        unit_id = str(section.search_unit_id or section.chunk_id or "")
        version_id = str(section.document_version_id or "")
        ordinals = unit_ordinals.get(unit_id)
        if not unit_id or not version_id or ordinals is None or version_id not in current_versions:
            continue
        seed_ranges.append((version_id, ordinals[0], ordinals[1], s_val))

    seed_version_ids = {str(item[0]) for item in seed_ranges}
    eff_partitions = (
        sorted(set(allowed_partitions))
        if allowed_partitions is not None
        else sorted({v.partition_id for v in current_versions.values()})
    )
    eff_include_unit_superseded = (
        allows_superseded if include_unit_superseded is None else include_unit_superseded
    )
    sup_map = superseded_units or {}
    conflict_ids = active_conflict_unit_ids or frozenset()

    # Mode 3: Active Negative / Authority Propagation — resolve transitive winners for any superseded seeds/hits.
    promoted_winner_specs: dict[str, dict[str, tuple[float, tuple[str, ...]]]] = defaultdict(dict)
    winner_promotions_count = 0
    if sup_map:
        auth_res = resolve_negative_authority_propagation(
            [*seed_sections, *suppressed_stage1_losers],
            superseded_units=sup_map,
            temporal_mode=temporal_mode,
        )
        for win_uid in auth_res.promote_winner_unit_ids:
            if win_uid in existing_unit_ids or win_uid in sup_map:
                continue
            win_info = auth_res.winner_info_by_unit_id.get(win_uid)
            if win_info is None or win_info.winner_version_id not in current_versions:
                continue
            win_score = max(0.5, top_anchor_score * 0.98)
            promoted_winner_specs[win_info.winner_version_id][win_uid] = (
                win_score,
                auth_res.trace_by_winner_unit_id.get(win_uid, ()),
            )
            winner_promotions_count += 1

    if not seed_ranges and not promoted_winner_specs:
        return []

    query_folded = re.sub(r"[\s_-]+", " ", normalize_text(query or "").lower()).strip()
    query_single_words = set(re.findall(r"[^\W_]+", query_folded, flags=re.UNICODE))
    allowed_lineage_kinds: set[str] = {"SUPERSEDED_BY"}
    if not lineage_only or allow_contradiction_lineage:
        allowed_lineage_kinds.add("CONTRADICTS")
    if allows_superseded:
        allowed_lineage_kinds.add("SUPERSEDES")
    try:
        k_index = preloaded_k_index
        if seed_ranges and (k_index is None or k_index.is_hydration_only):
            prior_hydrated = dict(k_index.hydrated_su_by_version) if k_index is not None else {}
            async with SessionLocal() as session:
                k_index = await _get_or_build_scope_knowledge_index(
                    session,
                    current_versions,
                    eff_partitions,
                    overlay_fingerprint=overlay_fingerprint,
                    reference_time=reference_time,
                    organization_id=organization_id,
                    principal=principal,
                )
            for v_id, items in prior_hydrated.items():
                if v_id not in k_index.hydrated_su_by_version:
                    k_index.hydrated_su_by_version[v_id] = items
        if k_index is None:
            k_index = _ScopeKnowledgeIndex(
                ku_by_version={},
                ku_by_id={},
                edges_by_ku={},
                ent_exact_versions={},
                hydrated_su_by_version={},
                lineage_by_version_ordinal={},
                propagation_graph=None,
                is_hydration_only=True,
            )

        valid_neighbors: dict[str, list[tuple[int, float]]] = defaultdict(list)
        meta_by_ver_ord: dict[tuple[str, int], tuple[str, tuple[str, ...]]] = {}

        # 1. Stage 2B / KnowledgeGraphEdge Lineage Expansion (CONTRADICTS & SUPERSEDES)
        if seed_ranges and k_index.lineage_by_version_ordinal:
            for v_id, s_ord, e_ord, s_score in seed_ranges:
                for ord_cursor in range(s_ord, e_ord + 1):
                    for tgt_ver, t_lo, t_hi, rel_weight, rel_kind in k_index.lineage_by_version_ordinal.get(
                        (v_id, ord_cursor), ()
                    ):
                        if rel_kind not in allowed_lineage_kinds:
                            continue
                        if tgt_ver not in current_versions:
                            continue
                        if tgt_ver == v_id and not (t_hi < s_ord or t_lo > e_ord):
                            continue
                        lin_score = s_score * rel_weight
                        for t_ord in range(t_lo, t_hi + 1):
                            valid_neighbors[tgt_ver].append((t_ord, lin_score))
                            meta_by_ver_ord.setdefault(
                                (tgt_ver, t_ord),
                                ("LINEAGE_SUPERSEDED", (f"{rel_kind}: {v_id} -> {tgt_ver}",)),
                            )

        use_v2_engine = bool(
            settings.search_propagation_v2_enabled
            and not lineage_only
            and seed_ranges
            and k_index.propagation_graph is not None
        )
        if use_v2_engine:
            t_prop_v2 = time.perf_counter()
            prop_graph = k_index.propagation_graph
            assert prop_graph is not None
            seed_ku_scores: dict[str, float] = {}
            seed_artifact_codes: dict[str, float] = {}
            for idx_r, (v_id, s_ord, e_ord, s_score) in enumerate(seed_ranges):
                for ku in k_index.ku_by_version.get(v_id, ()):
                    if s_ord <= ku.ordinal <= e_ord:
                        seed_ku_scores[ku.id] = max(seed_ku_scores.get(ku.id, 0.0), s_score)
                    if idx_r == 0 or (s_ord <= ku.ordinal <= e_ord):
                        for ent_norm in ku.entities_norm:
                            if _ARTIFACT_CODE_RE.fullmatch(ent_norm):
                                seed_artifact_codes[ent_norm] = max(
                                    seed_artifact_codes.get(ent_norm, 0.0),
                                    s_score * (0.88 if not (s_ord <= ku.ordinal <= e_ord) else 1.0),
                                )
            seed_ku_ids = sorted(seed_ku_scores, key=lambda uid: (-seed_ku_scores[uid], uid))
            distinct_seed_docs = len({current_versions[v].document_id for v in seed_version_ids if v in current_versions})
            eff_explicit_multi_hop = force_v2_channels if explicit_multi_hop is None else bool(explicit_multi_hop)
            gap = assess_coverage_gap(
                query=query,
                seed_texts=[s.content for s in ordered_seeds[:3]],
                distinct_seed_docs=distinct_seed_docs,
                requested_limit=limit,
                bm25_index=prop_graph.bm25_index,
                explicit_multi_hop=eff_explicit_multi_hop,
                coverage_gap_threshold=float(settings.search_propagation_coverage_gap_threshold),
                temporal_mode=temporal_mode,
                query_entity_count=query_entity_count,
            )
            eff_part_set = set(eff_partitions)
            channel_results: dict[str, list[PropagatedCandidate]] = {}
            resolved_channel_weights = resolve_channel_weights()
            soft_bipartite_min_gap = max(
                0.0,
                min(1.0, _get_setting_float("search_propagation_soft_bipartite_min_gap_ratio", 0.0)),
            )
            soft_bipartite_skipped_by_gap = False

            if seed_ku_ids and (gap.should_propagate or force_v2_channels):
                # Channel 1 & 2: Directed Typed Graph (TypedEntityLink + Lineage)
                if prop_graph.directed.has_edges:
                    dir_mode = (
                        "in"
                        if "CAUSAL" in gap.propagation_intents and "IMPACT" not in gap.propagation_intents
                        else ("out" if "IMPACT" in gap.propagation_intents and "CAUSAL" not in gap.propagation_intents else "both")
                    )
                    blocked_types: set[str] = set()
                    if not allows_superseded:
                        blocked_types.add("SUPERSEDES")
                    if not allow_contradiction_lineage:
                        blocked_types.add("CONTRADICTS")
                    typed_cands = run_directed_typed_propagation(
                        prop_graph,
                        seed_ku_ids=seed_ku_ids,
                        seed_version_ids=seed_version_ids,
                        blocked_edge_types=blocked_types or None,
                        allowed_partitions=eff_part_set,
                        as_of=reference_time,
                        direction=dir_mode,
                        max_hops=3,
                        limit=max(limit, 8),
                        seed_scores=seed_ku_scores,
                    )
                    if typed_cands:
                        channel_results["directed_typed"] = typed_cands

                # Channel 5: Soft-Linked Bipartite CSR Forward Local Push PPR + PathRAG 2-Hop Flow
                should_run_soft_bipartite = (
                    resolved_channel_weights.get("soft_bipartite", 0.0) > 0.0
                    and (
                        soft_bipartite_min_gap <= 0.0
                        or gap.uncovered_idf_ratio >= soft_bipartite_min_gap
                        or bool(gap.propagation_intents)
                    )
                )
                if should_run_soft_bipartite:
                    bp_cands = run_soft_bipartite_propagation(
                        prop_graph,
                        seed_ku_ids=seed_ku_ids,
                        seed_version_ids=seed_version_ids,
                        query=query,
                        allowed_partitions=eff_part_set,
                        alpha=float(settings.search_propagation_ppr_alpha),
                        epsilon=float(settings.search_propagation_ppr_epsilon),
                        limit=max(limit, 10),
                        seed_scores=seed_ku_scores,
                    )
                    if bp_cands:
                        channel_results["soft_bipartite"] = bp_cands
                elif resolved_channel_weights.get("soft_bipartite", 0.0) > 0.0:
                    soft_bipartite_skipped_by_gap = True

                # Channel 6A: Zero-API In-Memory BM25 Residual Bridge (with strict OOD / Abstention floor)
                bm25_cands = run_bm25_residual_propagation(
                    prop_graph,
                    seed_ku_ids=seed_ku_ids,
                    seed_version_ids=seed_version_ids,
                    query=query,
                    uncovered_terms=gap.uncovered_terms,
                    allowed_partitions=eff_part_set,
                    ood_min_score=float(settings.search_propagation_ood_min_score),
                    limit=max(limit, 8),
                )
                if bm25_cands:
                    channel_results["bm25_residual"] = bm25_cands

                # Channel Artifact 2-Hop (explicit cross-reference chains like PR-19422 -> SUP-18510)
                art_cands: list[PropagatedCandidate] = []
                hop1_art_versions: set[str] = set()
                hop1_max_df = max(1, int(settings.search_propagation_artifact_hop1_max_df))
                hop2_max_df = max(1, int(settings.search_propagation_artifact_hop2_max_df))
                for art_code, a_score in seed_artifact_codes.items():
                    target_vers = {
                        vid
                        for vid in (k_index.ent_exact_versions.get(art_code, set()) - seed_version_ids)
                        if vid in current_versions and current_versions[vid].knowledge_eligible is True
                    }
                    if 1 <= len(target_vers) <= hop1_max_df:
                        hop1_art_versions.update(target_vers)
                        for v_id in target_vers:
                            ver_meta = current_versions.get(v_id)
                            if ver_meta is None or ver_meta.knowledge_eligible is not True:
                                continue
                            for ku in k_index.ku_by_version.get(v_id, ()):
                                if art_code in ku.entities_norm or art_code in ku.sec_path_norm:
                                    art_cands.append(
                                        PropagatedCandidate(
                                            ku_id=ku.id,
                                            document_version_id=v_id,
                                            document_id=(ver_meta.document_id if ver_meta else v_id),
                                            ordinal=ku.ordinal,
                                            score=round(a_score * 0.92, 6),
                                            channel="artifact_2hop",
                                            evidence_role="ENTITY_BRIDGE",
                                            propagation_trace=(f"artifact_code: {art_code}",),
                                            is_strong_bridge=True,
                                        )
                                    )
                # 2nd hop from hop-1 artifact docs
                if hop1_art_versions:
                    for v_id in hop1_art_versions:
                        if v_id not in current_versions or current_versions[v_id].knowledge_eligible is not True:
                            continue
                        for ku in k_index.ku_by_version.get(v_id, ()):
                            for ent_norm in ku.entities_norm:
                                if _ARTIFACT_CODE_RE.fullmatch(ent_norm) and ent_norm not in seed_artifact_codes:
                                    t2_vers = {
                                        vid
                                        for vid in (
                                            k_index.ent_exact_versions.get(ent_norm, set())
                                            - seed_version_ids
                                            - {v_id}
                                        )
                                        if vid in current_versions
                                        and current_versions[vid].knowledge_eligible is True
                                    }
                                    if 1 <= len(t2_vers) <= hop2_max_df:
                                        for v2 in t2_vers:
                                            ver2 = current_versions.get(v2)
                                            if ver2 is None or ver2.knowledge_eligible is not True:
                                                continue
                                            for ku2 in k_index.ku_by_version.get(v2, ()):
                                                if ent_norm in ku2.entities_norm or ent_norm in ku2.sec_path_norm:
                                                    art_cands.append(
                                                        PropagatedCandidate(
                                                            ku_id=ku2.id,
                                                            document_version_id=v2,
                                                            document_id=(ver2.document_id if ver2 else v2),
                                                            ordinal=ku2.ordinal,
                                                            score=round(top_anchor_score * 0.86, 6),
                                                            channel="artifact_2hop",
                                                            evidence_role="ENTITY_BRIDGE",
                                                            propagation_trace=(f"artifact_2hop: {ent_norm}",),
                                                            is_strong_bridge=True,
                                                        )
                                                    )
                if art_cands:
                    channel_results["artifact_2hop"] = art_cands

            fused_v2 = fuse_propagated_channels(
                channel_results,
                seed_version_ids=seed_version_ids,
                channel_weights=resolved_channel_weights,
                limit=max(limit * 2, 12),
            )
            anchor_cap = max(
                0.50,
                min(0.95, _get_setting_float("search_propagation_soft_bipartite_anchor_cap", 0.76)),
            )
            soft_floor = min(anchor_cap, max(0.50, float(settings.search_multihop_admission_ratio)))
            standalone_soft_capped_count = 0
            for cand in fused_v2:
                is_standalone_soft = cand.channel == "soft_bipartite" and not cand.is_strong_bridge
                if is_standalone_soft:
                    calibrated = top_anchor_score * (soft_floor + (anchor_cap - soft_floor) * cand.score)
                    standalone_soft_capped_count += 1
                elif cand.is_strong_bridge or cand.score >= 0.70:
                    calibrated = top_anchor_score * (0.82 + 0.12 * cand.score)
                else:
                    calibrated = top_anchor_score * (0.74 + 0.08 * cand.score)
                valid_neighbors[cand.document_version_id].append((cand.ordinal, calibrated))
                meta_by_ver_ord[(cand.document_version_id, cand.ordinal)] = (
                    cand.evidence_role,
                    cand.propagation_trace,
                )

            if propagation_trace_out is not None:
                propagation_trace_out.update(
                    {
                        "engine": "v2",
                        "retrieval_path": gap.retrieval_path,
                        "triggered_reason": gap.trigger_reason,
                        "coverage_gap_ratio": gap.uncovered_idf_ratio,
                        "coverage_ratio": gap.coverage_ratio,
                        "complexity_signals": list(gap.complexity_signals),
                        "intents": sorted(gap.propagation_intents),
                        "channel_weights": resolved_channel_weights,
                        "soft_bipartite_anchor_cap": anchor_cap,
                        "soft_bipartite_skipped_by_gap": soft_bipartite_skipped_by_gap,
                        "standalone_soft_capped_count": standalone_soft_capped_count,
                        "channels_used": sorted(channel_results),
                        "candidates_by_channel": {k: len(v) for k, v in channel_results.items()},
                        "fused_candidates": len(fused_v2),
                        "winner_promotions": winner_promotions_count,
                        "propagation_ms": round((time.perf_counter() - t_prop_v2) * 1000, 3),
                    }
                )
        elif not lineage_only and seed_ranges:
            seed_ku_scores: dict[str, float] = {}
            top_seed_entities: dict[str, float] = {}
            max_seed_score = max((item[3] for item in seed_ranges), default=0.5)
            for idx_r, (v_id, s_ord, e_ord, s_score) in enumerate(seed_ranges):
                for ku in k_index.ku_by_version.get(v_id, ()):
                    if s_ord <= ku.ordinal <= e_ord:
                        seed_ku_scores[ku.id] = max(seed_ku_scores.get(ku.id, 0.0), s_score)
                        if idx_r < 2 or s_score >= 0.85 * max_seed_score:
                            for ent in ku.entities_raw:
                                ent_clean = re.sub(r"[\s_-]+", " ", normalize_text(ent or "").lower()).strip()
                                is_cont = _is_cjk_or_continuous_entity(ent_clean)
                                ent_stripped = (ent or "").strip()
                                is_upper_acronym = (
                                    2 <= len(ent_stripped) <= 12
                                    and ent_stripped.isalpha()
                                    and ent_stripped.isupper()
                                )
                                if not is_upper_acronym and len(ent_clean) < (2 if is_cont else 3):
                                    continue
                                if re.fullmatch(r"\d+(?:\.\d+)?%?(?:\s*[a-z]{1,6})?", ent_clean):
                                    continue
                                # Single non-digit words already in the user query are direct lexical terms, not Hop-1->Hop-2 bridges
                                if (
                                    not is_cont
                                    and not is_upper_acronym
                                    and " " not in ent_clean
                                    and not any(c.isdigit() for c in ent_clean)
                                    and ent_clean in query_single_words
                                ):
                                    continue
                                if (
                                    not is_cont
                                    and not is_upper_acronym
                                    and " " not in ent_clean
                                    and not any(c.isdigit() for c in ent_clean)
                                    and not any(c.isupper() for c in ent[1:])
                                    and len(ent_clean) < 4
                                ):
                                    continue
                                top_seed_entities[ent_clean] = max(
                                    top_seed_entities.get(ent_clean, 0.0), s_score
                                )
                    elif idx_r == 0:
                        # Harvest explicit cross-reference codes and URI slugs from sibling sections of the #1 seed doc
                        doc_ref_score = s_score * 0.88
                        for ent_norm in ku.entities_norm:
                            if _ARTIFACT_CODE_RE.fullmatch(ent_norm) or (
                                ent_norm.count(" ") >= 2 and len(ent_norm) >= 12
                            ):
                                top_seed_entities[ent_norm] = max(
                                    top_seed_entities.get(ent_norm, 0.0), doc_ref_score
                                )
            if seed_ku_scores:
                neighbor_scores: dict[str, float] = {}
                seed_edges = sorted(
                    (
                        (s_score, tgt_id, w)
                        for s_ku_id, s_score in seed_ku_scores.items()
                        for tgt_id, w in k_index.edges_by_ku.get(s_ku_id, ())
                        if tgt_id not in seed_ku_scores
                    ),
                    key=lambda item: -item[2],
                )[:limit]
                for s_score, tgt_id, w in seed_edges:
                    tgt_ku = k_index.ku_by_id.get(tgt_id)
                    if tgt_ku is None or tgt_ku.document_version_id in seed_version_ids:
                        continue
                    neighbor_scores[tgt_id] = max(neighbor_scores.get(tgt_id, 0.0), s_score * w)

                # HippoRAG 2 damped Personalized PageRank over ACL-scoped KnowledgeUnitEdge graph (SAG-RET-003)
                if k_index.edges_by_ku:
                    try:
                        import igraph as ig

                        ppr_nodes: list[str] = []
                        ppr_idx: dict[str, int] = {}
                        ppr_edges: list[tuple[int, int]] = []
                        ppr_weights: list[float] = []
                        seen_pairs: set[tuple[int, int]] = set()
                        for src_id, adj in k_index.edges_by_ku.items():
                            if src_id not in k_index.ku_by_id:
                                continue
                            u_idx = ppr_idx.get(src_id)
                            if u_idx is None:
                                u_idx = len(ppr_nodes)
                                ppr_idx[src_id] = u_idx
                                ppr_nodes.append(src_id)
                            for tgt_id, weight in adj:
                                if tgt_id not in k_index.ku_by_id or weight <= 0.0:
                                    continue
                                v_idx = ppr_idx.get(tgt_id)
                                if v_idx is None:
                                    v_idx = len(ppr_nodes)
                                    ppr_idx[tgt_id] = v_idx
                                    ppr_nodes.append(tgt_id)
                                pair = (u_idx, v_idx) if u_idx <= v_idx else (v_idx, u_idx)
                                if pair not in seen_pairs:
                                    seen_pairs.add(pair)
                                    ppr_edges.append(pair)
                                    ppr_weights.append(float(weight))
                        if ppr_edges and any(sid in ppr_idx for sid in seed_ku_scores):
                            reset = [float(seed_ku_scores.get(nid, 0.0)) for nid in ppr_nodes]
                            reset_total = sum(reset)
                            if reset_total > 0.0:
                                reset = [val / reset_total for val in reset]
                                graph = ig.Graph(n=len(ppr_nodes), edges=ppr_edges, directed=False)
                                scores_ppr = graph.personalized_pagerank(
                                    damping=0.85,
                                    reset=reset,
                                    weights=ppr_weights,
                                    directed=False,
                                )
                                non_seed_ppr = sorted(
                                    (
                                        (ppr_nodes[i], float(scores_ppr[i]))
                                        for i in range(len(ppr_nodes))
                                        if ppr_nodes[i] not in seed_ku_scores and scores_ppr[i] > 0.0
                                    ),
                                    key=lambda item: -item[1],
                                )[: max(limit, 8)]
                                if non_seed_ppr:
                                    max_ppr = max(val for _nid, val in non_seed_ppr)
                                    if max_ppr > 0.0:
                                        for nid, ppr_val in non_seed_ppr:
                                            tgt_ku = k_index.ku_by_id.get(nid)
                                            if tgt_ku is None or tgt_ku.document_version_id in seed_version_ids:
                                                continue
                                            scaled_ppr = top_anchor_score * 0.85 * (ppr_val / max_ppr)
                                            neighbor_scores[nid] = max(neighbor_scores.get(nid, 0.0), scaled_ppr)
                    except Exception:  # noqa: BLE001 - fall back cleanly to 1-hop + bridge entities
                        pass

                # HippoRAG 2 Bridge Entity Activation using pre-indexed scope knowledge units
                if top_seed_entities:
                    ent_doc_versions: dict[str, set[str]] = defaultdict(set)
                    cont_entities = {
                        b_ent for b_ent in top_seed_entities if _is_cjk_or_continuous_entity(b_ent)
                    }
                    path_patterns: dict[str, re.Pattern[str]] = {
                        b_ent: re.compile(rf"(?<!\w){re.escape(b_ent)}(?!\w)")
                        for b_ent in top_seed_entities
                        if b_ent not in cont_entities and len(b_ent) >= 5
                    }
                    for v_id, ku_list in k_index.ku_by_version.items():
                        if v_id in seed_version_ids:
                            continue
                        for ku in ku_list:
                            for b_ent in top_seed_entities:
                                is_cont = b_ent in cont_entities
                                if (
                                    is_cont or " " in b_ent or any(c.isdigit() for c in b_ent) or len(b_ent) >= 6
                                ) and b_ent in ku.entities_norm:
                                    ent_doc_versions[b_ent].add(v_id)
                                elif is_cont and len(b_ent) >= 2 and b_ent in ku.sec_path_norm:
                                    ent_doc_versions[b_ent].add(v_id)
                                else:
                                    pat = path_patterns.get(b_ent)
                                    if (
                                        pat is not None
                                        and b_ent in ku.sec_path_norm
                                        and pat.search(ku.sec_path_norm)
                                    ):
                                        ent_doc_versions[b_ent].add(v_id)

                    max_bridge_df = max(3, min(10, math.ceil(0.08 * max(1, len(current_versions)))))
                    specific_seed_entities = {
                        b_ent: b_score
                        for b_ent, b_score in top_seed_entities.items()
                        if 1
                        <= len(ent_doc_versions.get(b_ent, ()))
                        <= (
                            max_bridge_df
                            if (b_ent in cont_entities or " " in b_ent or any(c.isdigit() for c in b_ent))
                            else 1
                        )
                    }
                    if specific_seed_entities:
                        candidate_ver_ids = {
                            v_id
                            for b_ent in specific_seed_entities
                            for v_id in ent_doc_versions.get(b_ent, ())
                            if v_id not in seed_version_ids
                        }
                        for v_id in candidate_ver_ids:
                            for ku in k_index.ku_by_version.get(v_id, ()):
                                if ku.id in seed_ku_scores:
                                    continue
                                matched_scores: list[float] = []
                                path_matched = False
                                for b_ent, b_score in specific_seed_entities.items():
                                    is_cont = b_ent in cont_entities
                                    is_code = _ARTIFACT_CODE_RE.fullmatch(b_ent) is not None
                                    ent_hit = (
                                        (is_cont or " " in b_ent or any(c.isdigit() for c in b_ent) or len(b_ent) >= 6)
                                        and b_ent in ku.entities_norm
                                    )
                                    if is_cont:
                                        path_hit = len(b_ent) >= 2 and b_ent in ku.sec_path_norm
                                    else:
                                        pat = path_patterns.get(b_ent)
                                        path_hit = (
                                            pat is not None
                                            and b_ent in ku.sec_path_norm
                                            and bool(pat.search(ku.sec_path_norm))
                                        )
                                    if is_code and (ent_hit or path_hit):
                                        path_matched = True
                                    elif (
                                        path_hit
                                        and (is_cont or " " in b_ent or any(c.isdigit() for c in b_ent))
                                        and (not query_folded or b_ent not in query_folded)
                                    ):
                                        path_matched = True
                                    if ent_hit or path_hit:
                                        matched_scores.append(b_score)
                                if matched_scores:
                                    best_b = max(matched_scores)
                                    mult = (
                                        0.88
                                        if path_matched
                                        else min(0.85, 0.72 + 0.04 * (len(matched_scores) - 1))
                                    )
                                    neighbor_scores[ku.id] = max(neighbor_scores.get(ku.id, 0.0), best_b * mult)

                # Bounded 2-hop propagation over canonical artifact codes (e.g. Confluence -> PR-19422 -> SUP-18510)
                if neighbor_scores:
                    hop2_artifact_entities: dict[str, float] = {}
                    for ku_id, n_score in list(neighbor_scores.items()):
                        if n_score < 0.65 * max_seed_score:
                            continue
                        ku = k_index.ku_by_id.get(ku_id)
                        if ku is None:
                            continue
                        for ent_norm in ku.entities_norm:
                            if _ARTIFACT_CODE_RE.fullmatch(ent_norm) and ent_norm not in top_seed_entities:
                                hop2_artifact_entities[ent_norm] = max(
                                    hop2_artifact_entities.get(ent_norm, 0.0), n_score
                                )
                    hop2_max_df_v1 = max(1, int(settings.search_propagation_artifact_hop2_max_df))
                    for art_code, h1_score in hop2_artifact_entities.items():
                        target_vers = k_index.ent_exact_versions.get(art_code, set()) - seed_version_ids
                        if 1 <= len(target_vers) <= hop2_max_df_v1:
                            for v_id in target_vers:
                                for ku in k_index.ku_by_version.get(v_id, ()):
                                    if art_code in ku.entities_norm or art_code in ku.sec_path_norm:
                                        neighbor_scores[ku.id] = max(
                                            neighbor_scores.get(ku.id, 0.0),
                                            h1_score * 0.92,
                                        )

                for ku_id, n_score in neighbor_scores.items():
                    ku = k_index.ku_by_id.get(ku_id)
                    if ku is None or ku.document_version_id in seed_version_ids:
                        continue
                    valid_neighbors[ku.document_version_id].append((ku.ordinal, n_score))

        if not valid_neighbors and not promoted_winner_specs:
            return []

        neighbor_version_ids = sorted(
            vid
            for vid in (set(valid_neighbors) | set(promoted_winner_specs))
            if vid in current_versions and current_versions[vid].knowledge_eligible is True
        )
        if any(v not in k_index.hydrated_su_by_version for v in neighbor_version_ids):
            async with SessionLocal() as session:
                await _ensure_versions_hydrated(
                    session,
                    k_index,
                    neighbor_version_ids,
                    current_versions,
                    sources,
                    principal=principal,
                )

        from sag_api.services.retrieval_service import _is_superseded_section

        per_version_cap = max(2, limit // 4)
        expanded: list[RetrievedSection] = []
        for v_id_str in neighbor_version_ids:
            ord_scores = valid_neighbors.get(v_id_str, ())
            promoted_for_ver = promoted_winner_specs.get(v_id_str, {})
            ver_candidates: list[RetrievedSection] = []
            for sec_template, s_ord, e_ord in k_index.hydrated_su_by_version.get(v_id_str, ()):
                u_id_str = str(sec_template.search_unit_id or sec_template.chunk_id or "")
                if u_id_str in existing_unit_ids:
                    continue
                if not allows_superseded and _is_superseded_section(
                    sec_template,
                    reference_time=reference_time,
                ):
                    continue
                promo_spec = promoted_for_ver.get(u_id_str)
                if promo_spec is not None:
                    best_score, prop_trace = promo_spec
                    ev_role: str | None = "AUTHORITY_OVERRIDE"
                else:
                    best_score = 0.0
                    best_ord: int | None = None
                    for ku_ord, score in ord_scores:
                        if s_ord <= ku_ord <= e_ord and score > best_score:
                            best_score = score
                            best_ord = ku_ord
                    if best_score <= 0.0:
                        continue
                    meta_entry = meta_by_ver_ord.get((v_id_str, best_ord)) if best_ord is not None else None
                    ev_role = meta_entry[0] if meta_entry is not None else None
                    prop_trace = meta_entry[1] if meta_entry is not None else ()
                extra_upd: dict[str, Any] = {
                    "score": round(best_score, 4),
                    "rank": len(seed_sections) + len(expanded),
                }
                if ev_role is not None:
                    extra_upd["evidence_role"] = ev_role
                if prop_trace:
                    extra_upd["propagation_trace"] = prop_trace
                stamped = _apply_unit_overlay_to_section(
                    sec_template,
                    superseded_units=sup_map,
                    active_conflict_unit_ids=conflict_ids,
                    include_unit_superseded=eff_include_unit_superseded,
                    extra_updates=extra_upd,
                )
                if stamped is None:
                    continue
                ver_candidates.append(stamped)
            ver_candidates.sort(
                key=lambda s: (
                    -s.score,
                    -pool_scores.get(str(s.search_unit_id or s.chunk_id or ""), 0.0),
                    s.chunk_id or "",
                )
            )
            expanded.extend(ver_candidates[:per_version_cap])
        expanded.sort(
            key=lambda s: (
                -s.score,
                -pool_scores.get(str(s.search_unit_id or s.chunk_id or ""), 0.0),
                s.chunk_id or "",
            )
        )
        return expanded[:limit]
    except Exception as error:  # noqa: BLE001 - associative expansion is best-effort within ACL bounds
        log.warning("multi-hop knowledge graph expansion skipped error_type=%s", type(error).__name__)
        return []


def _empty_routing_trace(strategy_plan: QueryStrategyPlan, reason: str) -> dict[str, Any]:
    return {
        "planner": strategy_plan.as_trace(),
        "request_snapshot_id": None,
        "groups": [],
        "coverage": {"status": "unknown", "reason": reason},
        "multi_hop": {
            "eligible": strategy_plan.multi_hop_eligible,
            "effective": strategy_plan.primary_strategy.value,
            "graph_expansion_attempted": False,
            "graph_expansion_skip_reason": "phase5_adapter_unavailable" if strategy_plan.multi_hop_eligible else None,
        },
        "fallback_used": True,
    }


async def retrieve_search_unit_sections(
    engine_manager: Any,
    sources: list[SearchableSource],
    query: str,
    *,
    principal: VerifiedPrincipal | None,
    top_k: int | None = None,
    query_strategy_plan: QueryStrategyPlan | None = None,
) -> SearchOutcome:
    """Return verified sections according to the 7-axis RetrievalPlan, with a bounded candidate pool."""
    import unicodedata

    query = unicodedata.normalize("NFC", query or "")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive")
    plan = query_strategy_plan or plan_query(query, requested_top_k=top_k)
    if top_k is not None and plan.retrieval_plan.cardinality.requested_n != top_k:
        from dataclasses import replace

        from sag_api.services.retrieval_plan import rebuild_retrieval_plan_with_top_k

        plan = replace(
            plan,
            retrieval_plan=rebuild_retrieval_plan_with_top_k(
                plan.retrieval_plan,
                top_k,
            ),
        )
    effective_top_k = plan.retrieval_plan.cardinality.effective_n
    budget = max(1, settings.search_unit_candidate_limit)
    seed = max(settings.search_top_k, effective_top_k)
    candidate_limit = min(budget, max(seed * 4, seed + 1))
    started = time.perf_counter()
    deadline = asyncio.get_running_loop().time() + settings.search_source_timeout
    timings: dict[str, float] = defaultdict(float)
    waves = 0
    from sag_api.services.query_embedding_coalescer import (
        embedding_coalescer_telemetry_scope,
        summarize_coalescer_telemetry,
    )

    with embedding_coalescer_telemetry_scope() as emb_events:
        while True:
            wave_start = time.perf_counter()
            outcome = await _retrieve_search_unit_sections(
                engine_manager, sources, query, principal=principal, top_k=effective_top_k,
                query_strategy_plan=plan, candidate_limit=candidate_limit, deadline=deadline,
            )
            waves += 1
            for key, value in outcome.stats.get("stage_latencies_ms", {}).items():
                timings[key] += value
            saturated = bool(outcome.stats.get("candidate_pool_saturated"))
            hydration_truncated = bool(outcome.stats.get("candidate_units_truncated"))
            coverage = outcome.stats.get("coverage") or {}
            unique_candidates = (
                int(coverage.get("candidate_count", 0)) - int(coverage.get("deduplicated_count", 0))
                if isinstance(coverage, dict) and "candidate_count" in coverage and "deduplicated_count" in coverage
                else len(outcome.sections)
            )
            anchor_cov = coverage.get("anchor_coverage") if isinstance(coverage, dict) else None
            precision_pruned = (
                bool(outcome.sections)
                and unique_candidates >= effective_top_k
                and anchor_cov in ("complete", "not_required")
            )
            needs_more = len(outcome.sections) < effective_top_k and not precision_pruned
            remaining = deadline - asyncio.get_running_loop().time()
            stop = (
                "deadline" if remaining <= 0 else
                "candidate_budget" if hydration_truncated else
                "candidate_pool_exhausted" if not saturated else
                "requested_top_k_reached" if not needs_more else
                "candidate_budget" if candidate_limit >= budget else
                "deadline" if remaining <= 2 * (time.perf_counter() - wave_start) else None
            )
            if stop:
                elapsed = round((time.perf_counter() - started) * 1000, 2)
                timings["total_retrieval"] = elapsed
                emb_summary = summarize_coalescer_telemetry(emb_events)
                timings["embedding_queue_wait"] = emb_summary["queue_wait_ms"]
                timings["embedding_upstream"] = emb_summary["upstream_ms"]
                pool_after_filter_count = int(
                    outcome.stats.get(
                        "pool_after_filter_count",
                        outcome.stats.get("relevant", len(outcome.sections)),
                    )
                    or 0
                )
                has_more = bool(
                    pool_after_filter_count > len(outcome.sections)
                    or stop in {"candidate_budget", "deadline"}
                )
                return SearchOutcome(query=outcome.query, sections=outcome.sections, stats={
                    **outcome.stats,
                    "automatic_top_k": top_k is None and plan.retrieval_plan.cardinality.count_source.value != "DEFAULT",
                    "requested_top_k": effective_top_k,
                    "effective_top_k": len(outcome.sections),
                    "retrieval_plan": plan.retrieval_plan.as_trace(),
                    "adaptive_waves": waves,
                    "retrieval_stop_reason": stop, "budget_exhausted": stop in {"candidate_budget", "deadline"},
                    "has_more": has_more,
                    "embedding_coalescer": emb_summary,
                    "stage_latencies_ms": dict(timings), "latency_total_ms": elapsed,
                })
            candidate_limit = min(budget, candidate_limit * 2)


async def _retrieve_search_unit_sections(
    engine_manager: Any,
    sources: list[SearchableSource],
    query: str,
    *,
    principal: VerifiedPrincipal | None,
    top_k: int | None = None,
    query_strategy_plan: QueryStrategyPlan | None = None,
    candidate_limit: int,
    deadline: float,
) -> SearchOutcome:
    """Query only currently authorized versions with a verified Phase 2C manifest."""
    from sag_api.services.retrieval_service import _is_superseded_section, rerank_sections

    query = normalize_text(query or "")
    requested_limit = min(top_k, settings.search_unit_candidate_limit) if top_k is not None else candidate_limit
    selection_limit = requested_limit if top_k is not None else None
    strategy_plan = query_strategy_plan or plan_query(query, requested_top_k=top_k)
    temporal_mode = strategy_plan.retrieval_plan.temporal_mode
    as_of = strategy_plan.retrieval_plan.as_of
    effective_temporal_mode = (
        "past_point"
        if as_of is not None and temporal_mode != "change_lineage"
        else temporal_mode
    )
    pinned_now = datetime.now(UTC)
    if as_of is not None and temporal_mode != "change_lineage":
        reference_time = _as_utc(as_of) or pinned_now
        load_include_superseded = False
        allows_superseded = True
    elif effective_temporal_mode == "past_point":
        reference_time = pinned_now
        load_include_superseded = True
        allows_superseded = True
    elif effective_temporal_mode == "change_lineage":
        reference_time = pinned_now
        load_include_superseded = True
        allows_superseded = True
    else:
        reference_time = pinned_now
        load_include_superseded = False
        allows_superseded = False
    include_unit_superseded = load_include_superseded
    per_doc_limit = strategy_plan.retrieval_plan.per_document_limit
    retrieval_stats = {
        "effective_strategy": "canonical_hybrid",
        "requested_top_k": requested_limit,
        "candidate_top_k": candidate_limit,
        "candidate_unit_pool_limit": settings.search_unit_candidate_limit,
    }
    t_start = time.perf_counter()
    t_auth_start = time.perf_counter()
    if principal is None or not sources or not principal.tenant_id or not principal.allowed_partition_ids:
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return SearchOutcome(
            query=query,
            sections=[],
            stats={
                "canonical_index": True,
                "ready_versions": 0,
                "ready_documents": 0,
                **retrieval_stats,
                "routing": _empty_routing_trace(strategy_plan, "no_authorized_scope"),
                "stage_latencies_ms": {
                    "auth_scope": total_ms,
                    "tree_route": 0.0,
                    "candidate_retrieval": 0.0,
                    "rank_fusion": 0.0,
                    "diversity_selection": 0.0,
                    "total_retrieval": total_ms,
                },
                "latency_total_ms": total_ms,
            },
        )

    loop = asyncio.get_running_loop()
    try:
        async with asyncio.timeout_at(deadline):
            async with SessionLocal() as session:
                ready_versions = await _load_current_ready_versions(
                    session,
                    sources,
                    principal,
                    include_superseded=load_include_superseded,
                    reference_time=reference_time,
                )
                if (
                    not ready_versions
                    and as_of is not None
                    and "EXPLICIT_AS_OF" not in strategy_plan.reason_codes
                ):
                    fallback_versions = await _load_current_ready_versions(
                        session,
                        sources,
                        principal,
                        include_superseded=False,
                        reference_time=pinned_now,
                    )
                    if fallback_versions and not any(
                        v.effective_from is not None for v in fallback_versions.values()
                    ):
                        ready_versions = fallback_versions
                        reference_time = pinned_now
                        allows_superseded = False
                        include_unit_superseded = False
                        retrieval_stats["temporal_as_of_fallback"] = "unversioned_corpus_upload_ts"
                        log.info(
                            "Implicit past_point as_of=%s matched 0 versions on unversioned corpus; "
                            "falling back to current active versions",
                            as_of.isoformat(),
                        )
    except TimeoutError as error:
        log.warning("canonical search authorization exceeded query budget")
        raise ServiceUnavailableError("Canonical search exceeded the query budget") from error
    t_auth_ms = round((time.perf_counter() - t_auth_start) * 1000, 2)
    ready_documents_count = len(
        {(v.document_id or v.document_version_id) for v in ready_versions.values()}
    )
    groups = _groups(ready_versions)
    if not groups:
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return SearchOutcome(
            query=query,
            sections=[],
            stats={
                "canonical_index": True,
                "ready_versions": 0,
                "ready_documents": 0,
                **retrieval_stats,
                "routing": _empty_routing_trace(strategy_plan, "no_verified_search_ready_group"),
                "stage_latencies_ms": {
                    "auth_scope": t_auth_ms,
                    "tree_route": 0.0,
                    "candidate_retrieval": 0.0,
                    "rank_fusion": 0.0,
                    "diversity_selection": 0.0,
                    "total_retrieval": total_ms,
                },
                "latency_total_ms": total_ms,
            },
        )

    t_route_ms = 0.0
    t_retrieval_ms = 0.0

    decisions: dict[tuple[str, str, str, str], RouteDecision] = {}
    tree_route_bypass_reason: str | None = None
    local_failures: dict[tuple[str, str, str, str], str] = {}
    escape_failures: dict[tuple[str, str, str, str], str] = {}
    vector_tasks: dict[str, asyncio.Task[list[float]]] = {}
    try:
        async with asyncio.timeout_at(deadline):
            client = await engine_manager.get_search_unit_qdrant_client()
            store = SearchUnitQdrantStore(client)
            semaphore = asyncio.Semaphore(max(1, settings.search_source_concurrency))
            from sag_api.services.tree_query_snapshot_service import _MANIFEST_NODE_FEATURES_CACHE

            base_snapshot_timeout = float(settings.search_tree_snapshot_timeout)
            if not _MANIFEST_NODE_FEATURES_CACHE:
                base_snapshot_timeout = max(base_snapshot_timeout, 4.5)
            snapshot_budget = min(
                base_snapshot_timeout,
                max(
                    0.05,
                    deadline - loop.time() - float(settings.search_tree_escape_reserve_seconds),
                ),
            )
            t_route_start = time.perf_counter()
            scope_vector_tasks: dict[str, asyncio.Task[list[float]]] = {}
            for group in groups:
                config_key = group.source.sag_source_config_id or group.source.id
                if config_key not in vector_tasks:
                    vector_tasks[config_key] = asyncio.create_task(
                        _query_vector(engine_manager, group, query)
                    )
                scope_vector_tasks[scope_fingerprint(routing_scope_for_group(group))] = vector_tasks[
                    config_key
                ]
            raw_subqueries = strategy_plan.retrieval_plan.decomposition.subqueries
            cleaned_subqueries: tuple[str, ...] = (
                tuple(
                    sq.strip()
                    for sq in raw_subqueries[:3]
                    if sq.strip() and sq.strip() != query.strip()
                )
                if len(raw_subqueries) >= 2
                else ()
            )
            sub_sparse_queries: tuple[dict[str, list[int] | list[float]], ...] = tuple(
                sq_vec
                for sq in cleaned_subqueries
                if (sq_vec := build_sparse_query_vector(sq))["indices"]
            )
            sub_dense_tasks: dict[str, asyncio.Task[tuple[list[float], ...]]] = {}
            if cleaned_subqueries:
                for group in groups:
                    config_key = group.source.sag_source_config_id or group.source.id
                    if config_key not in sub_dense_tasks:
                        sub_dense_tasks[config_key] = asyncio.create_task(
                            _batch_subquery_vectors(engine_manager, group, cleaned_subqueries)
                        )
            if allows_superseded:
                decisions = {}
                t_route_ms = 0.0
            elif settings.search_tree_route_min_docs > 0 and ready_documents_count < settings.search_tree_route_min_docs:
                decisions = {}
                t_route_ms = 0.0
                tree_route_bypass_reason = "corpus_below_tree_route_min_docs"
            else:
                decisions = await capture_routing_decisions(
                    engine_manager,
                    groups,
                    query=query,
                    planner_trace=strategy_plan.as_trace(),
                    principal=principal,
                    timeout_seconds=snapshot_budget,
                    query_vector_tasks_by_scope=scope_vector_tasks,
                )
                t_route_ms = round((time.perf_counter() - t_route_start) * 1000, 2)

            async def bounded(group: _SearchGroup):
                async with semaphore:
                    route = decisions.get(group.scope_key)
                    if (
                        route is not None
                        and route.routed
                        and route.acl_scope_fingerprint
                        != scope_fingerprint(routing_scope_for_group(group))
                    ):
                        route = route.model_copy(
                            update={
                                "selected_nodes": (),
                                "membership_node_ids": (),
                                "fallback_reason": "acl_scope_snapshot_mismatch",
                                "reason_code": "ROUTING_ACL_SCOPE_MISMATCH",
                            }
                        )
                    config_key = group.source.sag_source_config_id or group.source.id
                    vector = await vector_tasks[config_key]
                    sub_dense_queries = (
                        await sub_dense_tasks[config_key]
                        if config_key in sub_dense_tasks
                        else ()
                    )
                    if route is None or not route.routed:
                        extra_sub = {"sub_dense_queries": sub_dense_queries} if sub_dense_queries else {}
                        result = await _query_group(
                            group,
                            query=query,
                            limit=candidate_limit,
                            store=store,
                            query_vector=vector,
                            sub_sparse_queries=sub_sparse_queries,
                            **extra_sub,
                        )
                        return [(group, route, "global_only", result[1], result[2])], None, None

                    # Each bounded path gets the same candidate cap. The tree path has a
                    # shorter deadline so it cannot consume the reserved global-escape time.
                    now = loop.time()
                    remaining = max(0.1, deadline - now)
                    local_reserve = min(
                        float(settings.search_tree_escape_reserve_seconds),
                        remaining / 2,
                    )
                    local_deadline = deadline - local_reserve
                    escape_deadline = deadline - 0.05
                    confident_local = (
                        not allows_superseded
                        and not route.broad_route
                        and route.reason_code == "ROUTE_DESCENDED"
                        and float(route.margin or 0.0) >= 0.22
                        and not strategy_plan.multi_hop_eligible
                        and strategy_plan.primary_strategy.value not in {"MULTI_HOP", "GLOBAL_TOPIC"}
                        and strategy_plan.retrieval_plan.target.value != "DOCUMENT"
                    )
                    eff_escape_limit = max(8, candidate_limit // 2) if confident_local else candidate_limit

                    if hasattr(store, "search_batch"):
                        extra_sub = {"sub_dense_queries": sub_dense_queries} if sub_dense_queries else {}
                        try:
                            async with asyncio.timeout_at(local_deadline):
                                local_sem, local_lex, esc_sem, esc_lex = await _query_routed_group_batch(
                                    group,
                                    query=query,
                                    limit=candidate_limit,
                                    store=store,
                                    query_vector=vector,
                                    route=route,
                                    escape_limit=eff_escape_limit,
                                    sub_sparse_queries=sub_sparse_queries,
                                    **extra_sub,
                                )
                            return (
                                [
                                    (group, route, "branch_local", local_sem, local_lex),
                                    (group, route, "global_escape", esc_sem, esc_lex),
                                ],
                                None,
                                None,
                            )
                        except asyncio.CancelledError:
                            raise
                        except BaseException as batch_error:
                            local_failure = _failure_code(batch_error)
                            async with asyncio.timeout_at(escape_deadline):
                                esc_res = await _query_group(
                                    group,
                                    query=query,
                                    limit=candidate_limit,
                                    store=store,
                                    query_vector=vector,
                                    sub_sparse_queries=sub_sparse_queries,
                                    **extra_sub,
                                )
                            return [(group, route, "global_escape", esc_res[1], esc_res[2])], local_failure, None

                    async def query_local():
                        async with asyncio.timeout_at(local_deadline):
                            return await _query_group(
                                group,
                                query=query,
                                limit=candidate_limit,
                                store=store,
                                query_vector=vector,
                                route=route,
                            )

                    async def query_escape():
                        async with asyncio.timeout_at(escape_deadline):
                            return await _query_group(
                                group,
                                query=query,
                                limit=candidate_limit,
                                store=store,
                                query_vector=vector,
                            )

                    escape_task = asyncio.create_task(query_escape())
                    local_task = asyncio.create_task(query_local())
                    local_result, escape_result = await asyncio.gather(local_task, escape_task, return_exceptions=True)
                    local_failure = _failure_code(local_result) if isinstance(local_result, BaseException) else None
                    escape_failure = _failure_code(escape_result) if isinstance(escape_result, BaseException) else None
                    if isinstance(local_result, asyncio.CancelledError):
                        raise local_result
                    if isinstance(escape_result, asyncio.CancelledError):
                        raise escape_result
                    if isinstance(local_result, BaseException) and isinstance(escape_result, BaseException):
                        raise escape_result
                    path_results = []
                    if isinstance(local_result, BaseException):
                        local_result = None
                    else:
                        path_results.append((group, route, "branch_local", local_result[1], local_result[2]))
                    if isinstance(escape_result, BaseException):
                        escape_result = None
                    else:
                        path_results.append((group, route, "global_escape", escape_result[1], escape_result[2]))
                    return path_results, local_failure, escape_failure

            t_retrieval_start = time.perf_counter()
            group_tasks = [asyncio.create_task(bounded(group)) for group in groups]
            try:
                path_groups = await asyncio.gather(*group_tasks)
            except BaseException:
                for task in group_tasks:
                    task.cancel()
                await asyncio.gather(*group_tasks, return_exceptions=True)
                raise
            channel_results = [item for paths, _local_error, _escape_error in path_groups for item in paths]
            if not any(item[3] or item[4] for item in channel_results):
                # A restored metadata database may reference versions absent from
                # its vector accelerator. Do not report that outage as no evidence.
                for group in groups:
                    available = await store.count(
                        f"search_units_{group.project_id}",
                        search_filter=build_search_filter(
                            project_id=group.project_id,
                            tenant_id=group.tenant_id,
                            partition_id=group.partition_id,
                            document_version_ids=list(group.versions),
                        ),
                    )
                    if available == 0:
                        raise SearchIndexUnavailable("Search index is missing current document versions")
            t_retrieval_ms = round((time.perf_counter() - t_retrieval_start) * 1000, 2)
        retrieval_stats["candidate_pool_saturated"] = any(
            len(item[3]) >= candidate_limit or len(item[4]) >= candidate_limit for item in channel_results
        )
        local_failures = {
            group.scope_key: local_failure
            for group, (_paths, local_failure, _escape_failure) in zip(groups, path_groups, strict=True)
            if local_failure is not None
        }
        escape_failures = {
            group.scope_key: escape_failure
            for group, (_paths, _local_failure, escape_failure) in zip(groups, path_groups, strict=True)
            if escape_failure is not None
        }
    except asyncio.CancelledError:
        raise
    except TimeoutError as error:
        log.warning("canonical routed retrieval exhausted request budget")
        raise ServiceUnavailableError("Canonical search exceeded the query budget") from error
    except SearchIndexUnavailable as error:
        log.warning("canonical search index unavailable error_type=%s", type(error).__name__)
        raise ServiceUnavailableError("Canonical search index is unavailable") from error
    except httpx.HTTPError as error:
        log.warning("canonical search client unavailable error_type=%s", type(error).__name__)
        raise ServiceUnavailableError("Canonical search index is unavailable") from error
    finally:
        for v_task in vector_tasks.values():
            if not v_task.done():
                v_task.cancel()
        if vector_tasks:
            await asyncio.gather(*vector_tasks.values(), return_exceptions=True)
        request_snapshot_ids = {
            route.request_snapshot_id
            for route in decisions.values()
            if route.request_snapshot_id
        }
        release = getattr(engine_manager, "release_routing_snapshot", None)
        if callable(release):
            for request_snapshot_id in request_snapshot_ids:
                try:
                    await release(request_snapshot_id)
                except Exception as error:  # noqa: BLE001 - lease expiry remains the recovery path
                    log.warning(
                        "could not release request tree snapshot error_type=%s",
                        type(error).__name__,
                    )

    hits: dict[
        tuple[str, str, str, str, str, str],
        tuple[_SearchGroup, SearchUnitHit, float, int, str],
    ] = {}
    hit_variants: dict[
        tuple[str, str, str, str, str, str],
        list[tuple[str, SearchUnitHit]],
    ] = defaultdict(list)
    from sag_api.services.search_index_service import build_embedding_model_signature

    active_settings = getattr(engine_manager, "_settings", None) or settings
    configured_dim = getattr(active_settings, "embedding_dimensions", None)
    default_active_emb_sig = build_embedding_model_signature(
        settings_obj=active_settings
    )
    max_dense_raw_score = 0.0
    max_sparse_raw_score = 0.0
    for group, _route, origin, semantic_hits, lexical_hits in channel_results:
        config_key = group.source.sag_source_config_id or group.source.id
        v_task = vector_tasks.get(config_key)
        query_vector = (
            v_task.result()
            if v_task is not None and v_task.done() and not v_task.cancelled() and v_task.exception() is None
            else None
        )
        if configured_dim is None and isinstance(query_vector, (list, tuple)) and len(query_vector) > 0:
            active_emb_sig = build_embedding_model_signature(
                settings_obj=active_settings,
                dimensions=len(query_vector),
            )
        else:
            active_emb_sig = default_active_emb_sig
        for channel_hits, channel in ((semantic_hits, "dense"), (lexical_hits, "sparse")):
            max_score = max((max(0.0, hit.score) for hit in channel_hits), default=0.0)
            if channel == "dense":
                max_dense_raw_score = max(
                    max_dense_raw_score,
                    max(
                        (
                            max(0.0, float(hit.raw_score if hit.raw_score is not None else hit.score))
                            for hit in channel_hits
                        ),
                        default=0.0,
                    ),
                )
            else:
                max_sparse_raw_score = max(max_sparse_raw_score, max_score)
            for rank, hit in enumerate(channel_hits):
                hit_emb_sig = hit.payload.get("embedding_model_signature")
                if not isinstance(hit_emb_sig, str) or not hit_emb_sig.strip():
                    if getattr(active_settings, "search_strict_embedding_signature", True):
                        log.warning(
                            "Skipping Qdrant hit missing embedding_model_signature (unit=%r active=%r)",
                            hit.payload.get("search_unit_id"),
                            active_emb_sig,
                        )
                        continue
                elif hit_emb_sig.strip() != active_emb_sig:
                    log.warning(
                        "Qdrant hit embedding_model_signature mismatch: index=%r active=%r",
                        hit_emb_sig,
                        active_emb_sig,
                    )
                    raise ServiceUnavailableError("Canonical search index embedding model mismatch")
                unit_id = str(hit.payload.get("search_unit_id") or "")
                if (
                    not unit_id
                    or hit.payload.get("project_id") != group.project_id
                    or hit.payload.get("tenant_id") != group.tenant_id
                    or hit.payload.get("security_partition_id") != group.partition_id
                    or hit.payload.get("document_version_id") not in group.versions
                    or (
                        "knowledge_eligible" in hit.payload
                        and hit.payload.get("knowledge_eligible") is not True
                    )
                ):
                    continue
                key = (group.project_id, group.source.id, group.tenant_id, group.partition_id, unit_id)
                normalized_score = max(0.0, hit.score) / max_score if max_score > 0.0 else 0.0
                hit_key = (channel, *key)
                hit_variants[hit_key].append((origin, hit))
                candidate = (group, hit, normalized_score, rank, origin)
                previous = hits.get(hit_key)
                if previous is None or (rank, -normalized_score, origin) < (
                    previous[3],
                    -previous[2],
                    previous[4],
                ):
                    # A unit seen by both paths retains the best rank in this channel;
                    # it does not receive a second RRF vote.
                    hits[hit_key] = candidate

    candidate_units_before_cap = len({key[-1] for key in hits})
    candidate_unit_ids = _bounded_candidate_unit_ids(
        hits,
        limit=int(settings.search_unit_candidate_limit),
    )
    selected_candidate_ids = set(candidate_unit_ids)
    hits = {key: value for key, value in hits.items() if key[-1] in selected_candidate_ids}
    retrieval_stats.update(
        {
            "candidate_units_before_cap": candidate_units_before_cap,
            "candidate_units_after_cap": len(candidate_unit_ids),
            "candidate_units_truncated": candidate_units_before_cap - len(candidate_unit_ids),
        }
    )
    if not candidate_unit_ids:
        effective_plan = promote_multi_hop(
            strategy_plan,
            coverage_reason="NO_BRANCH_EVIDENCE" if strategy_plan.multi_hop_eligible else None,
        )
        routing = _routing_trace(
            groups,
            decisions,
            {},
            strategy_plan=effective_plan,
            local_failures=local_failures,
            escape_failures=escape_failures,
            coverage={"status": "unknown", "reason": "no_retrieval_candidates"},
            graph_skip_reason="phase5_adapter_unavailable"
            if effective_plan.primary_strategy.value == "MULTI_HOP"
            else None,
            temporal_bypass=allows_superseded,
        )
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return SearchOutcome(
            query=query,
            sections=[],
            stats={
                "canonical_index": True,
                "ready_versions": len(ready_versions),
                "ready_documents": ready_documents_count,
                **retrieval_stats,
                "routing": routing,
                "stage_latencies_ms": {
                    "auth_scope": t_auth_ms,
                    "tree_route": t_route_ms,
                    "candidate_retrieval": t_retrieval_ms,
                    "rank_fusion": 0.0,
                    "diversity_selection": 0.0,
                    "total_retrieval": total_ms,
                },
                "latency_total_ms": total_ms,
            },
        )

    # Recheck Source mappings, active documents, partitions, and latest attempts after Qdrant returns.
    t_hydration_start = time.perf_counter()
    candidate_version_ids = {
        str(hit.payload.get("document_version_id") or "")
        for (_g, hit, _s, _r, _o) in hits.values()
        if hit.payload.get("document_version_id")
    }
    scoped_source_ids = sorted({source.id for source in sources})
    principal_partitions = sorted(principal.allowed_partition_ids)
    try:
        async with asyncio.timeout_at(deadline):
            async with SessionLocal() as session:
                verified_candidate_versions = await _load_current_ready_versions(
                    session,
                    sources,
                    principal,
                    version_ids=candidate_version_ids,
                    include_superseded=load_include_superseded,
                    reference_time=reference_time,
                )
                current_versions = {
                    vid: ver
                    for vid, ver in ready_versions.items()
                    if vid not in candidate_version_ids
                } | verified_candidate_versions
                scoped_tenants = sorted({v.tenant_id for v in current_versions.values() if v.tenant_id})
                scoped_projects = sorted({v.project_id for v in current_versions.values() if v.project_id})
                hidden_document_ids = (
                    await _hidden_reprocess_document_ids(session, scoped_source_ids)
                    if current_versions
                    else set()
                )
                superseded_units = await load_superseded_unit_ids_for_scope(
                    session,
                    loser_version_ids=sorted(current_versions),
                    tenant_ids=scoped_tenants,
                    project_ids=scoped_projects,
                    allowed_partitions=principal_partitions,
                    reference_time=reference_time,
                    organization_id=principal.organization_id,
                    allowed_source_ids=scoped_source_ids,
                    hidden_document_ids=hidden_document_ids,
                )
                active_conflict_unit_ids = await load_active_conflict_unit_ids_for_scope(
                    session,
                    version_ids=sorted(current_versions),
                    tenant_ids=scoped_tenants,
                    project_ids=scoped_projects,
                    allowed_partitions=principal_partitions,
                    reference_time=reference_time,
                    organization_id=principal.organization_id,
                    allowed_source_ids=scoped_source_ids,
                    hidden_document_ids=hidden_document_ids,
                )
                start_block = aliased(CanonicalBlock)
                end_block = aliased(CanonicalBlock)
                eligible_col = getattr(DocumentVersion, "knowledge_eligible", None)
                hydrate_preds: list[Any] = [
                    SearchUnit.id.in_(candidate_unit_ids),
                    start_block.document_version_id == SearchUnit.document_version_id,
                    end_block.document_version_id == SearchUnit.document_version_id,
                    Document.source_id.in_([source.id for source in sources]),
                    Document.is_active.is_(True),
                    DocumentVersion.status.notin_(_INELIGIBLE_VERSION_STATUSES),
                ]
                if eligible_col is not None:
                    hydrate_preds.append(eligible_col.is_(True))
                rows = (
                    await session.execute(
                        select(
                            SearchUnit,
                            Document.id,
                            Document.filename,
                            Document.source_id,
                            DocumentVersion.version_no,
                            start_block.source_anchor,
                            start_block.ordinal,
                            end_block.ordinal,
                            Document.logical_source_id,
                        )
                        .join(DocumentVersion, DocumentVersion.id == SearchUnit.document_version_id)
                        .join(Document, Document.id == DocumentVersion.document_id)
                        .join(start_block, start_block.id == SearchUnit.block_from_id)
                        .join(end_block, end_block.id == SearchUnit.block_to_id)
                        .where(*hydrate_preds)
                    )
                ).all()
    except SQLAlchemyError as error:
        log.warning("canonical evidence lookup unavailable error_type=%s", type(error).__name__)
        raise ServiceUnavailableError("Canonical search evidence is unavailable") from error
    except TimeoutError as error:
        log.warning("canonical evidence hydration exceeded query budget")
        raise ServiceUnavailableError("Canonical search exceeded the query budget") from error
    t_hydration_ms = round((time.perf_counter() - t_hydration_start) * 1000, 2)
    overlay_fingerprint = _overlay_fingerprint_from_state(superseded_units, active_conflict_unit_ids)

    unit_by_id: dict[str, tuple[SearchUnit, dict[str, Any]]] = {}
    unit_ordinals: dict[str, tuple[int, int]] = {}
    suppressed_stage1_losers: list[Any] = []
    for raw_row in rows:
        row_tuple = tuple(raw_row)
        unit, document_id, filename, source_id, version_no, anchor, start_ordinal, end_ordinal = row_tuple[:8]
        logical_source_id = row_tuple[8] if len(row_tuple) > 8 else None
        version = current_versions.get(str(unit.document_version_id))
        if (
            version is None
            or version.source_id != str(source_id)
            or version.partition_id != str(unit.security_partition_id)
            or start_ordinal > end_ordinal
            or int(unit.page_from or 0) < 1
            or int(unit.page_to or 0) < int(unit.page_from or 0)
            or not isinstance(anchor, str)
            or not anchor.strip()
        ):
            continue
        unit_id_str = str(unit.id)
        sup_info = superseded_units.get(unit_id_str)
        if sup_info is not None and not include_unit_superseded:
            suppressed_stage1_losers.append(
                SimpleNamespace(
                    search_unit_id=unit_id_str,
                    chunk_id=unit_id_str,
                    heading=unit.section_path or str(filename or ""),
                )
            )
            continue
        base_is_superseded = (
            bool(version.is_superseded)
            if allows_superseded
            else bool(
                isinstance(version.valid_to, datetime)
                and (_as_utc(version.valid_to) or reference_time) <= reference_time
            )
        )
        effective_valid_to = (
            _min_utc(version.valid_to, sup_info.effective_valid_to)
            if sup_info is not None
            else version.valid_to
        )
        is_unit_superseded = base_is_superseded or (sup_info is not None)
        conflict_status: str | None = (
            "SUPERSEDED_BY_UNIT"
            if sup_info is not None
            else ("ACTIVE_CONFLICT" if unit_id_str in active_conflict_unit_ids else None)
        )
        unit_ordinals[unit_id_str] = (int(start_ordinal), int(end_ordinal))
        ref_source_kind, ref_public_id = _resolve_public_source_ref(logical_source_id)
        unit_by_id[unit_id_str] = (
            unit,
            {
                "document_id": str(document_id),
                "public_document_id": ref_public_id,
                "public_source_id": ref_public_id,
                "source_kind": ref_source_kind,
                "document_version_id": str(unit.document_version_id),
                "document_name": str(filename or ""),
                "version_no": int(version_no),
                "source_id": str(source_id),
                "source_name": version.source.name,
                "page_from": int(unit.page_from),
                "page_to": int(unit.page_to),
                "anchor": anchor.strip(),
                "section_path": unit.section_path,
                "block_from_id": unit.block_from_id,
                "block_to_id": unit.block_to_id,
                "search_unit_id": unit.id,
                "content_hash": unit.content_hash,
                "project_id": version.project_id,
                "tenant_id": version.tenant_id,
                "security_partition_id": version.partition_id,
                "valid_to": effective_valid_to,
                "is_superseded": is_unit_superseded,
                "authority_tier": version.authority_tier,
                "effective_from": version.effective_from,
                "scope_tags": version.scope_tags,
                "conflict_status": conflict_status,
            },
        )

    sections_by_key: dict[tuple[str, str, str, str, str], RetrievedSection] = {}
    verified_origins: dict[tuple[str, str, str, str], dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    ranked_by_channel_and_scope: dict[
        tuple[str, tuple[str, str, str, str]], list[RetrievedSection]
    ] = defaultdict(list)
    semantic_candidate_count = 0
    lexical_candidate_count = 0
    for channel, project_id, source_id, tenant_id, partition_id, unit_id in sorted(hits):
        hit_key = (channel, project_id, source_id, tenant_id, partition_id, unit_id)
        group, hit, score, rank, origin = hits[hit_key]
        resolved = unit_by_id.get(unit_id)
        if resolved is None:
            continue
        unit, locator = resolved
        payload = hit.payload
        if (
            payload.get("search_unit_id") != unit.id
            or payload.get("document_version_id") != unit.document_version_id
            or payload.get("project_id") != locator["project_id"]
            or payload.get("tenant_id") != locator["tenant_id"]
            or payload.get("security_partition_id") != locator["security_partition_id"]
            or payload.get("content_hash") != unit.content_hash
            or (
                "knowledge_eligible" in payload
                and payload.get("knowledge_eligible") is not True
            )
        ):
            continue
        content = payload.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        if hashlib.sha256(content.encode("utf-8")).hexdigest() != unit.content_hash:
            continue
        from sag_api.services.search_index_service import generate_search_unit_point_id

        if hit.point_id != generate_search_unit_point_id(f"search_units_{project_id}", unit.id):
            continue
        section_key = (project_id, source_id, tenant_id, partition_id, unit_id)
        scope_key = (project_id, source_id, tenant_id, partition_id)
        for variant_origin, variant in hit_variants.get(hit_key, []):
            variant_payload = variant.payload
            variant_content = variant_payload.get("content")
            if (
                variant.point_id == generate_search_unit_point_id(f"search_units_{project_id}", unit.id)
                and variant_payload.get("search_unit_id") == unit.id
                and variant_payload.get("document_version_id") == unit.document_version_id
                and variant_payload.get("project_id") == locator["project_id"]
                and variant_payload.get("tenant_id") == locator["tenant_id"]
                and variant_payload.get("security_partition_id") == locator["security_partition_id"]
                and variant_payload.get("content_hash") == unit.content_hash
                and not (
                    "knowledge_eligible" in variant_payload
                    and variant_payload.get("knowledge_eligible") is not True
                )
                and isinstance(variant_content, str)
                and hashlib.sha256(variant_content.encode("utf-8")).hexdigest() == unit.content_hash
            ):
                verified_origins[scope_key][variant_origin].add(unit_id)
        section = sections_by_key.get(section_key)
        if section is None:
            scope_source = group.source
            section = RetrievedSection(
                chunk_id=unit.id,
                search_unit_id=unit.id,
                block_from_id=unit.block_from_id,
                block_to_id=unit.block_to_id,
                section_path=unit.section_path,
                heading=unit.section_path or locator["document_name"],
                content=content,
                score=0.0,
                rank=0,
                source_id=scope_source.id,
                source_config_id=scope_source.sag_source_config_id,
                content_hash=unit.content_hash,
                canonical_evidence_verified=True,
                **{
                    name: value
                    for name, value in locator.items()
                    if name
                    not in {
                        "source_id",
                        "source_name",
                        "tenant_id",
                        "security_partition_id",
                        "search_unit_id",
                        "content_hash",
                        "block_from_id",
                        "block_to_id",
                        "section_path",
                    }
                },
            )
            sections_by_key[section_key] = section
        if channel == "dense":
            orig_hit_score = hit.raw_score if hit.raw_score is not None else hit.score
            raw_dense_val = float(orig_hit_score) if math.isfinite(float(orig_hit_score)) else None
            if raw_dense_val is not None and section.raw_dense_score != raw_dense_val:
                section = section.model_copy(update={"raw_dense_score": raw_dense_val})
                sections_by_key[section_key] = section
        interleaved_rank = rank if origin == "global_only" else rank * 2 + int(origin != "branch_local")
        ranked_by_channel_and_scope[(channel, scope_key)].append(
            section.model_copy(update={"score": score, "rank": interleaved_rank})
        )
        if channel == "dense":
            semantic_candidate_count += 1
        else:
            lexical_candidate_count += 1

    semantic_lists = [
        sorted(
            ranked_by_channel_and_scope.get(("dense", group.scope_key), []),
            key=lambda section: (section.rank, section.chunk_id or ""),
        )
        for group in groups
    ]
    lexical_lists = [
        sorted(
            ranked_by_channel_and_scope.get(("sparse", group.scope_key), []),
            key=lambda section: (section.rank, section.chunk_id or ""),
        )
        for group in groups
    ]
    semantic = _fair_rank_merge(semantic_lists)
    lexical = _fair_rank_merge(lexical_lists)
    selection_fallback_reason = None
    selection_deadline = deadline - max(
        settings.search_rerank_min_remaining_seconds, min(1.0, settings.search_source_timeout * 0.1),
    )
    rerank_remaining = deadline - loop.time()
    t_rerank_start = time.perf_counter()
    scope_k_index_holder: list[_ScopeKnowledgeIndex] = []
    diversity_stats: dict[str, Any] = {}
    initial_pool: list[RetrievedSection] = []
    constrained_pool: list[RetrievedSection] = []
    pool_after_filter_count = 0
    pre_plan_execution: dict[str, Any] | None = None
    catalog_backfill_degraded = False
    from sag_api.services.retrieval_plan import (
        OrderMode,
        apply_plan_constraints_and_order,
        group_sections_by_document,
    )

    plan_for_filter = strategy_plan.retrieval_plan
    has_non_relevance_order = plan_for_filter.order != OrderMode.RELEVANCE

    def _cap_per_doc(items: list[RetrievedSection], cap: int | None) -> list[RetrievedSection]:
        if cap is None:
            return items
        if cap == 1:
            grouped = group_sections_by_document(
                items,
                limit=len(items),
                temporal_mode=effective_temporal_mode,
            )
            if plan_for_filter.order != OrderMode.RELEVANCE:
                grouped, _ = apply_plan_constraints_and_order(grouped, plan_for_filter)
            return grouped
        out_capped: list[RetrievedSection] = []
        counts_by_doc: dict[str, int] = {}
        for item in items:
            d_key = str(
                item.document_id
                or item.document_version_id
                or item.document_name
                or item.chunk_id
                or ""
            )
            if d_key and counts_by_doc.get(d_key, 0) >= cap:
                continue
            if d_key:
                counts_by_doc[d_key] = counts_by_doc.get(d_key, 0) + 1
            out_capped.append(item)
        return out_capped

    if rerank_remaining <= settings.search_rerank_min_remaining_seconds:
        from sag_api.services.query_analysis import analyze_query
        from sag_api.services.retrieval_service import (
            _is_boilerplate,
            _passes_lexical_floor_bypass,
            _section_key,
        )

        selection_fallback_reason = "rerank_budget_exhausted"
        raw_fallback_pool = _fair_rank_merge([semantic, lexical])
        lexical_keys = {_section_key(sec) for sec in lexical}
        min_dense = float(settings.search_min_dense_score)
        fallback_analysis = analyze_query(
            query,
            segmentation_enabled=settings.search_chinese_segmentation_enabled,
            subqueries=strategy_plan.retrieval_plan.decomposition.subqueries,
        )
        fallback_pool: list[RetrievedSection] = []
        for sec in raw_fallback_pool:
            sec_key = _section_key(sec)
            sec_uid = str(sec.search_unit_id or sec.chunk_id or "")
            in_lexical = sec_key in lexical_keys
            if _is_boilerplate(sec):
                continue
            if not include_unit_superseded and sec_uid in superseded_units:
                continue
            if not allows_superseded and _is_superseded_section(sec, reference_time=reference_time):
                continue
            # S05a-011: Never fabricate eff_dense from normalized BM25 score for sparse-only hits;
            # sparse-only candidates (raw_dense_score is None) MUST pass _passes_lexical_floor_bypass.
            eff_dense = float(sec.raw_dense_score) if sec.raw_dense_score is not None else 0.0
            if eff_dense < min_dense and not (
                in_lexical
                and _passes_lexical_floor_bypass(query, sec, analysis=fallback_analysis)
            ):
                continue
            fallback_pool.append(sec)
        initial_pool = fallback_pool
        constrained_pool, pre_plan_execution = apply_plan_constraints_and_order(
            fallback_pool,
            plan_for_filter,
        )
        ordered_fallback = _cap_per_doc(constrained_pool, per_doc_limit)
        pool_after_filter_count = len(ordered_fallback)
        selected = ordered_fallback[:selection_limit] if selection_limit is not None else ordered_fallback
        rerank_stats = {
            "candidates": len(raw_fallback_pool),
            "relevant": len(fallback_pool),
            "filtered_irrelevant": len(raw_fallback_pool) - len(fallback_pool),
        }
        coverage = {
            "status": "unknown",
            "reason": selection_fallback_reason,
            "canonical_locator_verified": bool(selected)
            and all(
                section.canonical_evidence_verified
                and section.document_id
                and section.document_version_id
                and section.page_from is not None
                and section.anchor
                for section in selected
            ),
            "semantic_answerability": "unknown",
        }
        selection_method = "latency_fallback_rank_interleave"
        t_fusion_ms = 0.0
        t_diversity_ms = round((time.perf_counter() - t_rerank_start) * 1000, 2)
    else:
        t_fusion_start = time.perf_counter()
        fused = await asyncio.to_thread(
            rerank_sections,
            query,
            semantic,
            lexical=lexical,
            limit=None,
            subqueries=strategy_plan.retrieval_plan.decomposition.subqueries,
            entities=strategy_plan.retrieval_plan.entities,
            temporal_mode=effective_temporal_mode,
            reference_time=reference_time,
        )
        t_fusion_ms = round((time.perf_counter() - t_fusion_start) * 1000, 2)
        rerank_stats = {
            "candidates": fused.candidate_count,
            "relevant": fused.relevant_count,
            "filtered_irrelevant": fused.filtered_count,
        }
        t_div_start = time.perf_counter()
        is_multi_hop_query = (
            strategy_plan.primary_strategy.value == "MULTI_HOP"
            or strategy_plan.multi_hop_eligible
            or "MULTI_HOP_CANDIDATE" in strategy_plan.reason_codes
        )
        sibling_sections = (
            await _hydrate_sibling_sections_for_top_versions(
                sections=fused.sections,
                current_versions=current_versions,
                sources=sources,
                limit=requested_limit,
                index_holder=scope_k_index_holder,
                superseded_units=superseded_units,
                active_conflict_unit_ids=active_conflict_unit_ids,
                include_unit_superseded=include_unit_superseded,
                overlay_fingerprint=overlay_fingerprint,
                allowed_partitions=principal_partitions,
                reference_time=reference_time,
                organization_id=principal.organization_id,
                principal=principal,
            )
            if not is_multi_hop_query and requested_limit > 1 and fused.sections and per_doc_limit != 1
            else []
        )
        initial_pool = fused.sections + sibling_sections
        # V2-MISS-01: Apply plan constraints & ordering BEFORE diversity selection / truncation!
        constrained_pool, pre_plan_execution = apply_plan_constraints_and_order(
            initial_pool,
            plan_for_filter,
        )
        if not constrained_pool:
            selected = []
            diversity_stats = {
                "candidate_count": 0,
                "deduplicated_count": 0,
                "anchor_coverage": "not_required",
            }
            pool_after_filter_count = 0
        elif has_non_relevance_order:
            ordered_pool = _cap_per_doc(constrained_pool, per_doc_limit)
            pool_after_filter_count = len(ordered_pool)
            selected = ordered_pool[:selection_limit] if selection_limit is not None else ordered_pool
            diversity_stats = {
                "candidate_count": len(constrained_pool),
                "deduplicated_count": max(0, len(constrained_pool) - len(ordered_pool)),
                "anchor_coverage": "not_required",
            }
        else:
            try:
                selected, diversity_stats = await _select_diverse_sections(
                    query,
                    constrained_pool,
                    limit=selection_limit,
                    deadline=selection_deadline,
                    per_document_limit=per_doc_limit,
                    multi_hop=is_multi_hop_query,
                    entities=strategy_plan.retrieval_plan.entities,
                    temporal_mode=effective_temporal_mode,
                )
            except TimeoutError:
                selection_fallback_reason = "diversity_budget_exhausted"
                ordered_fb = _cap_per_doc(constrained_pool, per_doc_limit)
                selected = ordered_fb[:selection_limit] if selection_limit is not None else ordered_fb
                diversity_stats = {"candidate_count": len(constrained_pool), "deduplicated_count": 0,
                                   "anchor_coverage": "unknown", "reason": selection_fallback_reason}
            if per_doc_limit == 1:
                pool_after_filter_count = len(_cap_per_doc(constrained_pool, 1))
            else:
                pool_after_filter_count = max(
                    len(selected),
                    len(constrained_pool) - int(diversity_stats.get("deduplicated_count", 0) or 0),
                )
        t_diversity_ms = round((time.perf_counter() - t_div_start) * 1000, 2)
        coverage = {
            **diversity_stats,
            "status": _structural_coverage_status(len(selected), diversity_stats),
            "canonical_locator_verified": bool(selected)
            and all(
                section.canonical_evidence_verified
                and section.document_id
                and section.document_version_id
                and section.page_from is not None
                and section.anchor
                for section in selected
            ),
            "semantic_answerability": "unknown",
        }
        selection_method = "latency_fallback_rrf" if selection_fallback_reason else "authorized_content_dedup_mmr"
    coverage_reason = (
        "NO_BRANCH_EVIDENCE"
        if coverage["status"] == "empty_evidence"
        else "MISSING_REQUIRED_QUERY_ANCHOR"
        if coverage["status"] == "weak"
        else None
    )
    effective_plan = promote_multi_hop(strategy_plan, coverage_reason=coverage_reason)
    graph_expansion_attempted = False
    graph_expanded_candidates = 0
    graph_skip_reason: str | None = None
    propagation_v2_trace: dict[str, Any] | None = None
    t_graph_expansion_ms = 0.0
    is_multi_hop_mode = (
        effective_plan.primary_strategy.value == "MULTI_HOP" or effective_plan.multi_hop_eligible
    )
    seed_pool_preview = selected if selected else (constrained_pool if selection_fallback_reason is None else [])
    adaptive_v2_trigger = False
    has_mode3_trigger = bool(suppressed_stage1_losers) or (
        bool(superseded_units)
        and any(str(s.search_unit_id or s.chunk_id or "") in superseded_units for s in seed_pool_preview)
    )
    has_active_conflict_seed = any(
        str(s.search_unit_id or s.chunk_id or "") in active_conflict_unit_ids
        or getattr(s, "conflict_status", None) == "ACTIVE_CONFLICT"
        for s in seed_pool_preview
    )
    seed_dense_floor = _propagation_seed_dense_floor()
    if (
        settings.search_propagation_v2_enabled
        and not strategy_plan.retrieval_plan.is_unfiltered_catalog
        and selection_fallback_reason is None
    ):
        if is_multi_hop_mode:
            adaptive_v2_trigger = True
        elif selected and requested_limit > 1:
            # S05a-001: Honor configurable seed_dense_floor directly (no hardcoded 0.45 / 0.48 cliff).
            raw_dense_vals = [float(s.raw_dense_score) for s in selected if s.raw_dense_score is not None]
            max_seed_raw_dense = max(raw_dense_vals) if raw_dense_vals else None
            passes_ood_floor = max_seed_raw_dense is None or max_seed_raw_dense >= seed_dense_floor
            if passes_ood_floor:
                # Assess coverage gap on high-confidence Stage-1 seeds only so weak distractors never mask Hop-1 gaps.
                high_conf_seeds = [
                    s
                    for s in selected[:3]
                    if s.raw_dense_score is None or float(s.raw_dense_score) >= seed_dense_floor
                ] or selected[:1]
                distinct_preview_docs = len({str(s.document_id or "") for s in high_conf_seeds if s.document_id})
                quick_gap = assess_coverage_gap(
                    query=query,
                    seed_texts=[s.content for s in high_conf_seeds],
                    distinct_seed_docs=distinct_preview_docs,
                    requested_limit=requested_limit,
                    explicit_multi_hop=False,
                    coverage_gap_threshold=float(settings.search_propagation_coverage_gap_threshold),
                    temporal_mode=effective_temporal_mode,
                    query_entity_count=len(strategy_plan.retrieval_plan.entities),
                )
                adaptive_v2_trigger = quick_gap.should_propagate
                if not adaptive_v2_trigger:
                    propagation_v2_trace = {
                        "engine": "v2",
                        "retrieval_path": quick_gap.retrieval_path,
                        "triggered_reason": quick_gap.trigger_reason if quick_gap.trigger_reason != "none" else "coverage_sufficient",
                        "coverage_gap_ratio": quick_gap.uncovered_idf_ratio,
                        "coverage_ratio": quick_gap.coverage_ratio,
                        "complexity_signals": list(quick_gap.complexity_signals),
                        "winner_promotions": 0,
                    }
            else:
                graph_skip_reason = "seed_below_ood_floor"
                propagation_v2_trace = {
                    "engine": "v2",
                    "triggered_reason": "seed_below_ood_floor",
                    "max_seed_raw_dense": round(max_seed_raw_dense, 4),
                    "winner_promotions": 0,
                }

    should_run_expansion = (
        is_multi_hop_mode
        or adaptive_v2_trigger
        or has_mode3_trigger
        or has_active_conflict_seed
        or (requested_limit > 1 and not strategy_plan.retrieval_plan.is_unfiltered_catalog)
    )
    if should_run_expansion and not (pre_plan_execution and pre_plan_execution.get("constraint_miss")):
        if selection_fallback_reason is not None or (deadline - loop.time()) <= 0.08:
            if is_multi_hop_mode or adaptive_v2_trigger:
                graph_skip_reason = "budget_exhausted"
        else:
            if is_multi_hop_mode or adaptive_v2_trigger:
                graph_expansion_attempted = True
            seed_pool = seed_pool_preview
            # Keep unselected candidates available for bridge re-scoring within the current breadth.
            existing_ids = {
                str(s.search_unit_id or s.chunk_id or "")
                for s in list(seed_pool)[:requested_limit]
                if (s.search_unit_id or s.chunk_id)
            }
            existing_pool_scores = {
                str(s.search_unit_id or s.chunk_id or ""): float(s.score or 0.0)
                for s in constrained_pool
                if (s.search_unit_id or s.chunk_id)
            }
            from sag_api.services.retrieval_plan import AnswerShape

            has_required_anchors = int((diversity_stats or {}).get("required_anchor_count", 0) or 0) > 0
            # S05a-012: Always allow CONTRADICTS edges when ANY retrieved seed has active conflicts
            # (never require regex exact anchors to surface policy conflicts).
            allow_contradiction = bool(
                has_required_anchors
                or has_active_conflict_seed
                or effective_temporal_mode == "change_lineage"
                or effective_plan.retrieval_plan.answer_shape == AnswerShape.MULTI_FACET_COMPARE
                or effective_plan.primary_strategy.value in {"ENTITY_RELATIONAL", "MULTI_HOP"}
            )
            run_v2_full = bool(is_multi_hop_mode or adaptive_v2_trigger)
            if settings.search_propagation_v2_enabled and propagation_v2_trace is None:
                propagation_v2_trace = {}
            t_graph_start = time.perf_counter()
            expanded_sections = await _expand_multi_hop_sections(
                seed_sections=list(seed_pool),
                unit_ordinals=unit_ordinals,
                current_versions=current_versions,
                existing_unit_ids=existing_ids,
                sources=sources,
                existing_pool_scores=existing_pool_scores,
                limit=min(settings.search_unit_candidate_limit, max(8, requested_limit * 2)),
                lineage_only=not run_v2_full,
                query=query,
                allow_contradiction_lineage=allow_contradiction,
                preloaded_k_index=(scope_k_index_holder[0] if scope_k_index_holder else None),
                allows_superseded=allows_superseded,
                reference_time=reference_time,
                superseded_units=superseded_units,
                active_conflict_unit_ids=active_conflict_unit_ids,
                include_unit_superseded=include_unit_superseded,
                overlay_fingerprint=overlay_fingerprint,
                allowed_partitions=principal_partitions,
                organization_id=principal.organization_id,
                temporal_mode=effective_temporal_mode,
                suppressed_stage1_losers=suppressed_stage1_losers if not include_unit_superseded else (),
                force_v2_channels=run_v2_full,
                explicit_multi_hop=is_multi_hop_mode,
                query_entity_count=len(effective_plan.retrieval_plan.entities),
                propagation_trace_out=propagation_v2_trace,
                principal=principal,
            )
            t_graph_expansion_ms = round((time.perf_counter() - t_graph_start) * 1000, 2)
            if expanded_sections:
                if not allows_superseded:
                    expanded_sections = [
                        s
                        for s in expanded_sections
                        if not _is_superseded_section(s, reference_time=reference_time)
                    ]
                if not include_unit_superseded and superseded_units:
                    expanded_sections = [
                        s
                        for s in expanded_sections
                        if str(s.search_unit_id or s.chunk_id or "") not in superseded_units
                    ]
            graph_expanded_candidates = len(expanded_sections)
            if expanded_sections:
                graph_expansion_attempted = True
                t_div_start = time.perf_counter()
                top_seed_score = max((float(s.score or 0.0) for s in list(seed_pool)[:1]), default=1.0)
                seed_doc_ids = {str(s.document_id or "") for s in list(seed_pool) if s.document_id}
                hop2_cap = (
                    max(0.05, top_seed_score - 0.005)
                    if (is_multi_hop_query or has_required_anchors or not is_multi_hop_mode)
                    else max(0.05, top_seed_score * 0.88)
                )
                expanded_by_id = {str(s.search_unit_id or s.chunk_id or ""): s for s in expanded_sections}
                boosted_fused: list[RetrievedSection] = []
                seen_exp_ids: set[str] = set()
                for f_sec in constrained_pool:
                    f_id = str(f_sec.search_unit_id or f_sec.chunk_id or "")
                    exp_match = expanded_by_id.get(f_id)
                    if exp_match is not None:
                        seen_exp_ids.add(f_id)
                        exp_score = float(exp_match.score or 0.0)
                        is_cross_doc_multi_hop = bool(seed_doc_ids) and str(f_sec.document_id or "") not in seed_doc_ids
                        is_strong_bridge = (
                            exp_match.evidence_role == "AUTHORITY_OVERRIDE"
                            or exp_score >= 0.82 * top_seed_score
                        )
                        bonus = 0.08 if (is_cross_doc_multi_hop and is_strong_bridge) else 0.0
                        raw_boost = max(float(f_sec.score or 0.0), exp_score + bonus)
                        cap_val = max(hop2_cap, top_seed_score) if exp_match.evidence_role == "AUTHORITY_OVERRIDE" else hop2_cap
                        boosted_score = max(float(f_sec.score or 0.0), min(cap_val, raw_boost))
                        upd: dict[str, Any] = {"score": round(boosted_score, 6)}
                        if exp_match.evidence_role:
                            upd["evidence_role"] = exp_match.evidence_role
                        if exp_match.propagation_trace:
                            upd["propagation_trace"] = exp_match.propagation_trace
                        boosted_fused.append(f_sec.model_copy(update=upd))
                    else:
                        boosted_fused.append(f_sec)
                strong_stage1_scores = [
                    float(s.score or 0.0)
                    for s in selected
                    if s.raw_dense_score is None or float(s.raw_dense_score) >= seed_dense_floor
                ]
                unconfirmed_cap = min(
                    hop2_cap,
                    max(0.05, top_seed_score * (0.92 if settings.search_propagation_v2_enabled else (0.90 if not is_multi_hop_mode else 0.85))),
                )
                # Protect strong Stage-1 verified docs (>= seed_dense_floor) from eviction by speculative bridges.
                if settings.search_propagation_v2_enabled and len(strong_stage1_scores) >= 2:
                    unconfirmed_cap = min(unconfirmed_cap, max(0.05, strong_stage1_scores[1] - 0.005))
                soft_anchor_cap_cfg = max(
                    0.50,
                    min(0.95, _get_setting_float("search_propagation_soft_bipartite_anchor_cap", 0.76)),
                )
                soft_protect_top_n = max(
                    1,
                    min(5, _get_setting_int("search_propagation_soft_bipartite_protect_top_n", 2)),
                )
                soft_unconfirmed_cap = unconfirmed_cap
                if settings.search_propagation_v2_enabled and len(strong_stage1_scores) >= soft_protect_top_n:
                    soft_unconfirmed_cap = min(
                        soft_unconfirmed_cap,
                        max(0.05, strong_stage1_scores[soft_protect_top_n - 1] - 0.005),
                    )
                min_admit_ratio = (
                    float(settings.search_multihop_admission_ratio)
                    if settings.search_propagation_v2_enabled
                    else 0.78
                )
                authority_expanded: list[RetrievedSection] = []
                bridge_expanded: list[RetrievedSection] = []
                for s in expanded_sections:
                    s_id = str(s.search_unit_id or s.chunk_id or "")
                    if s_id in seen_exp_ids:
                        continue
                    s_score = float(s.score or 0.0)
                    if s.evidence_role == "AUTHORITY_OVERRIDE":
                        authority_expanded.append(
                            s.model_copy(update={"score": round(max(unconfirmed_cap, s_score), 6)})
                        )
                    elif s_score >= min_admit_ratio * top_seed_score:
                        # Apply tighter top-N anchor protection to standalone capped soft_bipartite bridges
                        # without demoting high-precision artifact_2hop/directed_typed bridges.
                        is_capped_soft = (
                            settings.search_propagation_v2_enabled
                            and s.evidence_role == "ENTITY_BRIDGE"
                            and s_score <= (soft_anchor_cap_cfg + 1e-4) * top_seed_score
                            and not any(
                                str(tr).startswith(("artifact_code:", "artifact_2hop:"))
                                for tr in (s.propagation_trace or ())
                            )
                        )
                        eff_cap = (
                            max(min_admit_ratio * top_seed_score, min(soft_unconfirmed_cap, soft_anchor_cap_cfg * top_seed_score))
                            if is_capped_soft
                            else unconfirmed_cap
                        )
                        bridge_expanded.append(
                            s.model_copy(update={"score": round(min(eff_cap, s_score), 6)})
                        )
                if settings.search_propagation_v2_enabled:
                    max_bridges_cfg = max(1, int(settings.search_propagation_max_new_bridges))
                    max_new_bridges = min(
                        max_bridges_cfg,
                        max(2, requested_limit - min(len(strong_stage1_scores), 2)),
                    )
                    bridge_expanded = bridge_expanded[:max_new_bridges]
                new_expanded = authority_expanded + bridge_expanded
                combined_pool = boosted_fused + new_expanded
                constrained_combined, _ = apply_plan_constraints_and_order(
                    combined_pool,
                    effective_plan.retrieval_plan,
                )
                if not constrained_combined:
                    selected = []
                    pool_after_filter_count = 0
                elif has_non_relevance_order:
                    ordered_combined = _cap_per_doc(constrained_combined, per_doc_limit)
                    pool_after_filter_count = len(ordered_combined)
                    selected = (
                        ordered_combined[:selection_limit]
                        if selection_limit is not None
                        else ordered_combined
                    )
                else:
                    try:
                        selected, diversity_stats = await _select_diverse_sections(
                            query,
                            constrained_combined,
                            limit=selection_limit,
                            deadline=selection_deadline,
                            per_document_limit=per_doc_limit,
                            multi_hop=(is_multi_hop_mode or adaptive_v2_trigger),
                            entities=effective_plan.retrieval_plan.entities,
                            temporal_mode=effective_temporal_mode,
                        )
                    except TimeoutError:
                        diversity_stats = {**diversity_stats, "reason": "diversity_budget_exhausted"}
                        selection_fallback_reason = "diversity_budget_exhausted"
                    if per_doc_limit == 1:
                        pool_after_filter_count = len(_cap_per_doc(constrained_combined, 1))
                    else:
                        pool_after_filter_count = max(
                            len(selected),
                            len(constrained_combined) - int(diversity_stats.get("deduplicated_count", 0) or 0),
                        )
                t_diversity_ms = round(t_diversity_ms + (time.perf_counter() - t_div_start) * 1000, 2)
                coverage = {
                    **diversity_stats,
                    "status": _structural_coverage_status(len(selected), diversity_stats),
                    "canonical_locator_verified": bool(selected)
                    and all(
                        section.canonical_evidence_verified
                        and section.document_id
                        and section.document_version_id
                        and section.page_from is not None
                        and section.anchor
                        for section in selected
                    ),
                    "semantic_answerability": "unknown",
                }
    if effective_temporal_mode == "change_lineage" and superseded_units and selected:
        selected = [
            (
                sec.model_copy(update={"evidence_role": "NON_AUTHORITATIVE_CONTEXT"})
                if str(sec.search_unit_id or sec.chunk_id or "") in superseded_units and not sec.evidence_role
                else sec
            )
            for sec in selected
        ]
    routing = _routing_trace(
        groups,
        decisions,
        verified_origins,
        strategy_plan=effective_plan,
        local_failures=local_failures,
        escape_failures=escape_failures,
        coverage=coverage,
        graph_skip_reason=graph_skip_reason,
        selection_fallback_reason=selection_fallback_reason,
        graph_expansion_attempted=graph_expansion_attempted,
        graph_expanded_candidates=graph_expanded_candidates,
        temporal_bypass=allows_superseded,
        tree_route_bypass_reason=tree_route_bypass_reason,
        propagation_v2=propagation_v2_trace,
    )
    from sag_api.services.retrieval_plan import OutputMode

    max_catalog_slots = selection_limit if selection_limit is not None else requested_limit
    if (
        per_doc_limit == 1
        and strategy_plan.retrieval_plan.output in {OutputMode.LIST, OutputMode.COUNT}
        and strategy_plan.retrieval_plan.is_unfiltered_catalog
        and len(selected) < max_catalog_slots
    ):
        represented_vids = {str(section.document_version_id or "") for section in selected}
        backfill_slots = max(0, max_catalog_slots - len(selected))
        superseded_buffer = len(superseded_units) if not include_unit_superseded else 0
        # S05a-013: Sort using real attributes on _ReadyVersion (filename, document_id, version_id)
        missing_vids = [
            vid
            for vid in sorted(
                current_versions,
                key=lambda v: (
                    (current_versions[v].filename or current_versions[v].document_id).casefold(),
                    current_versions[v].document_id,
                    v,
                ),
            )
            if vid not in represented_vids
        ][: backfill_slots + superseded_buffer]
        if missing_vids and (deadline - loop.time()) > 0.15:
            try:
                from sag_api.services.search_index_service import generate_search_unit_point_id

                async with asyncio.timeout_at(deadline):
                    async with SessionLocal() as session:
                        hydrated_catalog = await _hydrate_versions_cached(
                            session,
                            missing_vids,
                            current_versions,
                            sources,
                            principal=principal,
                        )
                    qdrant_client = await engine_manager.get_search_unit_qdrant_client()
                    verify_store = SearchUnitQdrantStore(qdrant_client)
                    min_existing_score = min((float(s.score or 0.35) for s in selected), default=0.35)
                    for vid in missing_vids:
                        if len(selected) >= max_catalog_slots:
                            break
                        hydrated_items = hydrated_catalog.get(vid, ())
                        if not hydrated_items:
                            continue
                        ver = current_versions[vid]
                        chosen_section: RetrievedSection | None = None
                        for sec_template, _s_ord, _e_ord in hydrated_items:
                            candidate_section = _apply_unit_overlay_to_section(
                                sec_template,
                                superseded_units=superseded_units,
                                active_conflict_unit_ids=active_conflict_unit_ids,
                                include_unit_superseded=include_unit_superseded,
                                extra_updates={
                                    "score": round(max(0.25, min_existing_score - 0.001), 6),
                                    "rank": len(selected),
                                },
                            )
                            if candidate_section is None:
                                continue
                            expected_point_id = generate_search_unit_point_id(
                                f"search_units_{ver.project_id}",
                                str(candidate_section.search_unit_id or candidate_section.chunk_id or ""),
                            )
                            point = await verify_store.get_point(
                                f"search_units_{ver.project_id}",
                                expected_point_id,
                            )
                            if point is None:
                                continue
                            p_load = point.payload
                            if (
                                point.point_id != expected_point_id
                                or p_load.get("search_unit_id") != candidate_section.search_unit_id
                                or p_load.get("document_version_id") != vid
                                or p_load.get("project_id") != ver.project_id
                                or p_load.get("tenant_id") != ver.tenant_id
                                or p_load.get("security_partition_id") != ver.partition_id
                                or p_load.get("content_hash") != candidate_section.content_hash
                                or (
                                    "knowledge_eligible" in p_load
                                    and p_load.get("knowledge_eligible") is not True
                                )
                            ):
                                continue
                            chosen_section = candidate_section
                            break
                        if chosen_section is not None:
                            selected.append(chosen_section)
            except (TimeoutError, SQLAlchemyError, SearchIndexUnavailable) as exc:
                catalog_backfill_degraded = True
                log.warning(
                    "Canonical catalog backfill degraded (%s) for %d missing versions",
                    type(exc).__name__,
                    len(missing_vids),
                )
        pool_after_filter_count = max(pool_after_filter_count, len(selected))

    selected, final_plan_execution = apply_plan_constraints_and_order(
        selected, effective_plan.retrieval_plan
    )
    if pre_plan_execution is not None:
        plan_execution = {
            **final_plan_execution,
            "constraints_applied": bool(
                pre_plan_execution.get("constraints_applied") or final_plan_execution.get("constraints_applied")
            ),
            "constraints_fallback": bool(
                pre_plan_execution.get("constraints_fallback") or final_plan_execution.get("constraints_fallback")
            ),
            "constraint_miss": bool(
                pre_plan_execution.get("constraint_miss") or final_plan_execution.get("constraint_miss")
            ),
            "degraded": bool(
                pre_plan_execution.get("degraded") or final_plan_execution.get("degraded")
            ),
            "filtered_out": max(
                int(pre_plan_execution.get("filtered_out", 0) or 0),
                int(final_plan_execution.get("filtered_out", 0) or 0),
            ),
        }
    else:
        plan_execution = final_plan_execution
    selected_version_ids = {str(section.document_version_id or "") for section in selected}
    selected_unit_ids = {
        str(section.search_unit_id or section.chunk_id or "")
        for section in selected
        if (section.search_unit_id or section.chunk_id)
    }
    if selected_version_ids:
        try:
            async with asyncio.timeout_at(deadline):
                async with SessionLocal() as session:
                    refreshed = await _load_current_ready_versions(
                        session,
                        sources,
                        principal,
                        version_ids=selected_version_ids,
                        include_superseded=load_include_superseded,
                        reference_time=reference_time,
                    )
                    refreshed_superseded_units: dict[str, SupersededUnitInfo] = {}
                    if not include_unit_superseded and refreshed and selected_unit_ids:
                        refreshed_tenants = sorted({v.tenant_id for v in refreshed.values() if v.tenant_id})
                        refreshed_projects = sorted({v.project_id for v in refreshed.values() if v.project_id})
                        refreshed_hidden = await _hidden_reprocess_document_ids(session, scoped_source_ids)
                        refreshed_superseded_units = await load_superseded_unit_ids_for_scope(
                            session,
                            loser_version_ids=sorted(refreshed),
                            tenant_ids=refreshed_tenants,
                            project_ids=refreshed_projects,
                            allowed_partitions=principal_partitions,
                            reference_time=reference_time,
                            organization_id=principal.organization_id,
                            allowed_source_ids=scoped_source_ids,
                            hidden_document_ids=refreshed_hidden,
                        )
            _verify_selection_scope(
                selected_version_ids,
                current_versions,
                refreshed,
                selected_unit_ids=selected_unit_ids,
                superseded_unit_ids=refreshed_superseded_units,
            )
        except (TimeoutError, SQLAlchemyError) as error:
            raise ServiceUnavailableError("Search scope could not be revalidated") from error
    _schedule_routed_query_demand(groups, decisions)
    total_retrieval_ms = round((time.perf_counter() - t_start) * 1000, 2)
    degraded_reason = (
        selection_fallback_reason
        or ("catalog_backfill_degraded" if catalog_backfill_degraded else None)
    )
    return SearchOutcome(
        query=query,
        sections=selected,
        stats={
            "canonical_index": True,
            "ready_versions": len(ready_versions),
            "ready_documents": ready_documents_count,
            **retrieval_stats,
            "semantic_candidates": semantic_candidate_count,
            "lexical_candidates": lexical_candidate_count,
            "pool_after_filter_count": pool_after_filter_count,
            **rerank_stats,
            "fusion_method": (
                "rank_interleave_fallback" if selection_fallback_reason == "rerank_budget_exhausted" else "rrf"
            ),
            "selection_method": selection_method,
            "cross_scope_merge": "rank_interleave",
            "coverage": coverage,
            "routing": routing,
            "plan_execution": plan_execution,
            "selection_fallback_reason": selection_fallback_reason,
            "catalog_backfill_degraded": catalog_backfill_degraded,
            "degraded": bool(degraded_reason),
            "degraded_reason": degraded_reason,
            "stage_latencies_ms": {
                "auth_scope": t_auth_ms,
                "tree_route": t_route_ms,
                "candidate_retrieval": t_retrieval_ms,
                "evidence_hydration": t_hydration_ms,
                "rank_fusion": t_fusion_ms,
                "graph_expansion": t_graph_expansion_ms,
                "diversity_selection": t_diversity_ms,
                "total_retrieval": total_retrieval_ms,
            },
            "latency_total_ms": total_retrieval_ms,
        },
    )


async def get_search_unit_citation(
    session: AsyncSession,
    *,
    source: SearchableSource,
    principal: VerifiedPrincipal,
    search_unit_id: str,
    engine_manager: Any,
) -> dict[str, Any] | None:
    try:
        return await _get_search_unit_citation_checked(
            session,
            source=source,
            principal=principal,
            search_unit_id=search_unit_id,
            engine_manager=engine_manager,
        )
    except SQLAlchemyError as error:
        log.warning("canonical citation authorization unavailable error_type=%s", type(error).__name__)
        raise ServiceUnavailableError("Canonical citation authorization is unavailable") from error


async def _get_search_unit_citation_checked(
    session: AsyncSession,
    *,
    source: SearchableSource,
    principal: VerifiedPrincipal,
    search_unit_id: str,
    engine_manager: Any,
) -> dict[str, Any] | None:
    """Read an exact canonical citation target, rechecking ACL and index provenance.

    ``None`` means the identifier is not a SearchUnit and may be handled by the
    existing legacy chunk reader. A known SearchUnit outside this caller's
    scope raises a generic 404 so it can never fall through to legacy lookup.
    Historical versions remain readable while retained and authorized; their
    immutable version and latest verified search manifest are checked here.
    """
    from sag_api.core.errors import NotFoundError

    exists = await session.scalar(select(SearchUnit.id).where(SearchUnit.id == search_unit_id).limit(1))
    if exists is None:
        return None
    if not principal.tenant_id or not principal.allowed_partition_ids or not principal.allowed_project_ids:
        raise NotFoundError("原文分块不存在")

    start_block = aliased(CanonicalBlock)
    end_block = aliased(CanonicalBlock)
    partition_expression = DocumentVersion.metadata_json["security_partition_id"].as_string()
    eligible_col = getattr(DocumentVersion, "knowledge_eligible", None)
    citation_preds: list[Any] = [
        SearchUnit.id == search_unit_id,
        Document.source_id == source.id,
        Document.project_id.in_(principal.allowed_project_ids),
        Document.tenant_id == principal.tenant_id,
        SourceProjectMapping.project_id == Document.project_id,
        SourceProjectMapping.organization_id == principal.organization_id,
        SourceProjectMapping.state == "CONFIRMED",
        Document.is_active.is_(True),
        Document.status.notin_([DocumentStatus.DELETING, DocumentStatus.DELETE_FAILED]),
        DocumentVersion.status.notin_(_INELIGIBLE_VERSION_STATUSES),
        DocumentVersion.search_status.in_(("READY", "SEARCH_READY")),
        DocumentVersion.search_ready_at.is_not(None),
        SearchUnit.security_partition_id.in_(principal.allowed_partition_ids),
        SearchUnit.security_partition_id == partition_expression,
        start_block.document_version_id == SearchUnit.document_version_id,
        end_block.document_version_id == SearchUnit.document_version_id,
    ]
    if eligible_col is not None:
        citation_preds.append(eligible_col.is_(True))
    row = (
        await session.execute(
            select(
                SearchUnit,
                Document.id,
                Document.filename,
                Document.source_id,
                Document.project_id,
                Document.tenant_id,
                DocumentVersion.version_no,
                DocumentVersion.valid_to,
                DocumentVersion.authority_tier,
                DocumentVersion.effective_from,
                start_block.source_anchor,
                start_block.ordinal,
                end_block.ordinal,
            )
            .join(DocumentVersion, DocumentVersion.id == SearchUnit.document_version_id)
            .join(Document, Document.id == DocumentVersion.document_id)
            .join(start_block, start_block.id == SearchUnit.block_from_id)
            .join(end_block, end_block.id == SearchUnit.block_to_id)
            .join(SourceProjectMapping, SourceProjectMapping.source_id == Document.source_id)
            .where(*citation_preds)
            .limit(1)
        )
    ).first()
    if row is None:
        raise NotFoundError("原文分块不存在")

    (
        unit,
        document_id,
        filename,
        source_id,
        project_id,
        tenant_id,
        version_no,
        ver_valid_to,
        ver_authority_tier,
        ver_effective_from,
        anchor,
        start_ordinal,
        end_ordinal,
    ) = row
    if document_id in await _hidden_reprocess_document_ids(session, [source.id]):
        raise NotFoundError("原文分块不存在")
    if (
        start_ordinal > end_ordinal
        or int(unit.page_from or 0) < 1
        or int(unit.page_to or 0) < int(unit.page_from or 0)
        or not isinstance(anchor, str)
        or not anchor.strip()
    ):
        raise NotFoundError("原文分块不存在")

    latest_run = (
        await session.execute(
            select(IngestionRun)
            .where(IngestionRun.document_version_id == unit.document_version_id)
            .order_by(IngestionRun.created_at.desc(), IngestionRun.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if latest_run is None or latest_run.project_id != project_id or latest_run.tenant_id != tenant_id:
        raise NotFoundError("原文分块不存在")
    latest_index_stage = (
        await session.execute(
            select(StageRun)
            .where(StageRun.run_id == latest_run.id, StageRun.stage == "INDEX_SEARCH")
            .order_by(StageRun.created_at.desc(), StageRun.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if (
        latest_index_stage is None
        or latest_index_stage.status != "SUCCESS"
        or not _stage_belongs_to_current_attempt(
            latest_run.started_at,
            latest_index_stage,
            attempt_count=latest_run.attempt_count,
        )
        or not _verified_manifest(latest_index_stage.metrics_json, project_id=project_id)
    ):
        raise NotFoundError("原文分块不存在")

    collection = f"search_units_{project_id}"
    try:
        client = await engine_manager.get_search_unit_qdrant_client()
        point = await SearchUnitQdrantStore(client).get_point(
            collection,
            _point_id(collection, unit.id),
        )
    except SearchIndexUnavailable as error:
        log.warning("canonical citation index unavailable error_type=%s", type(error).__name__)
        raise ServiceUnavailableError("Canonical citation index is unavailable") from error
    if point is None:
        raise NotFoundError("原文分块不存在")

    payload = point.payload
    content = payload.get("content")
    if (
        point.point_id != _point_id(collection, unit.id)
        or payload.get("search_unit_id") != unit.id
        or payload.get("document_version_id") != unit.document_version_id
        or payload.get("project_id") != project_id
        or payload.get("tenant_id") != tenant_id
        or payload.get("security_partition_id") != unit.security_partition_id
        or payload.get("content_hash") != unit.content_hash
        or (
            "knowledge_eligible" in payload
            and payload.get("knowledge_eligible") is not True
        )
        or not isinstance(content, str)
        or not content.strip()
        or hashlib.sha256(content.encode("utf-8")).hexdigest() != unit.content_hash
    ):
        raise NotFoundError("原文分块不存在")

    citation_now = datetime.now(UTC)
    project_source_ids = sorted(
        {
            str(sid)
            for sid in (
                await session.scalars(
                    select(SourceProjectMapping.source_id).where(
                        SourceProjectMapping.project_id == project_id,
                        SourceProjectMapping.organization_id == principal.organization_id,
                        SourceProjectMapping.state == "CONFIRMED",
                    )
                )
            ).all()
            if sid
        }
        | {str(source.id)}
    )
    hidden_project_doc_ids = await _hidden_reprocess_document_ids(session, project_source_ids)
    superseded_units = await load_superseded_unit_ids_for_scope(
        session,
        loser_version_ids=[str(unit.document_version_id)],
        tenant_ids=[str(tenant_id)],
        project_ids=[str(project_id)],
        allowed_partitions=principal.allowed_partition_ids,
        reference_time=citation_now,
        organization_id=principal.organization_id,
        allowed_source_ids=project_source_ids,
        hidden_document_ids=hidden_project_doc_ids,
    )
    active_conflict_unit_ids = await load_active_conflict_unit_ids_for_scope(
        session,
        version_ids=[str(unit.document_version_id)],
        tenant_ids=[str(tenant_id)],
        project_ids=[str(project_id)],
        allowed_partitions=principal.allowed_partition_ids,
        reference_time=citation_now,
        organization_id=principal.organization_id,
        allowed_source_ids=project_source_ids,
        hidden_document_ids=hidden_project_doc_ids,
    )
    sup_info = superseded_units.get(str(unit.id))
    ver_valid_to_utc = _as_utc(ver_valid_to)
    ver_eff_utc = _as_utc(ver_effective_from)
    norm_tier = (
        int(ver_authority_tier)
        if isinstance(ver_authority_tier, int)
        and not isinstance(ver_authority_tier, bool)
        and 1 <= ver_authority_tier <= 4
        else None
    )
    ver_is_superseded = bool(ver_valid_to_utc is not None and ver_valid_to_utc <= citation_now)
    effective_valid_to = (
        _min_utc(ver_valid_to_utc, sup_info.effective_valid_to)
        if sup_info is not None
        else ver_valid_to_utc
    )
    conflict_status: str | None = (
        "SUPERSEDED_BY_UNIT"
        if sup_info is not None
        else ("ACTIVE_CONFLICT" if str(unit.id) in active_conflict_unit_ids else None)
    )

    result: dict[str, Any] = {
        "chunk_id": unit.id,
        "search_unit_id": unit.id,
        "block_from_id": unit.block_from_id,
        "block_to_id": unit.block_to_id,
        "document_id": str(document_id),
        "document_version_id": str(unit.document_version_id),
        "document_name": str(filename or ""),
        "version_no": int(version_no),
        "page_from": int(unit.page_from),
        "page_to": int(unit.page_to),
        "anchor": anchor.strip(),
        "section_path": unit.section_path,
        "heading": unit.section_path or str(filename or ""),
        "content": content,
        "rank": 0,
        "source_id": source_id,
        "source_name": source.name,
        "is_superseded": ver_is_superseded or (sup_info is not None),
        "valid_to": effective_valid_to.isoformat() if effective_valid_to is not None else None,
        "authority_tier": norm_tier,
        "effective_from": ver_eff_utc.isoformat() if ver_eff_utc is not None else None,
        "conflict_status": conflict_status,
    }
    if sup_info is not None:
        result["superseded_by_unit_id"] = sup_info.winner_unit_id
    return result


def _point_id(collection: str, unit_id: str) -> str:
    from sag_api.services.search_index_service import generate_search_unit_point_id

    return generate_search_unit_point_id(collection, unit_id)
