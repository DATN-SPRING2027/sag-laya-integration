"""sag 侧的引擎结果 DTO —— 与 zleap-sag 的返回结构解耦。"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class RetrievedSection(BaseModel):
    """一个检索到的段落（用于问答上下文与引用）。"""

    chunk_id: str | None = None
    heading: str = ""
    content: str = ""
    score: float = 0.0
    raw_dense_score: float | None = None
    rank: int = 0
    source_id: str | None = None
    source_config_id: str | None = None
    search_unit_id: str | None = None
    block_from_id: str | None = None
    block_to_id: str | None = None
    section_path: str | None = None
    content_hash: str | None = None
    canonical_evidence_verified: bool = False
    # Filled only by the API's exact, ACL-scoped SearchUnit lineage resolver.
    # Legacy engine hits do not carry these fields and remain non-citable.
    project_id: str | None = None
    document_id: str | None = None
    public_document_id: str | None = None
    public_source_id: str | None = None
    source_kind: str | None = None
    document_version_id: str | None = None
    document_name: str | None = None
    version_no: int | None = None
    page_from: int | None = None
    page_to: int | None = None
    anchor: str | None = None
    valid_to: datetime | None = None
    is_superseded: bool = False
    authority_tier: int | None = None
    effective_from: datetime | None = None
    scope_tags: tuple[str, ...] = ()
    conflict_status: str | None = None
    evidence_role: str | None = None
    propagation_trace: tuple[str, ...] = ()

    @classmethod
    def from_section(cls, s: Any) -> RetrievedSection:
        if not isinstance(s, dict):
            model_dump = getattr(s, "model_dump", None)
            if not callable(model_dump):
                raise TypeError(f"unsupported search section: {type(s).__name__}")
            s = model_dump()
        metadata = s.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        raw_dense = s.get("raw_dense_score")
        if raw_dense is None:
            raw_dense = s.get("raw_semantic_score")
        if raw_dense is None:
            raw_dense = metadata.get("raw_dense_score")
        raw_authority_tier = s.get("authority_tier")
        if raw_authority_tier is None:
            raw_authority_tier = metadata.get("authority_tier")
        raw_effective_from = s.get("effective_from")
        if raw_effective_from is None:
            raw_effective_from = metadata.get("effective_from")
        raw_scope_tags = s.get("scope_tags")
        if raw_scope_tags is None:
            raw_scope_tags = metadata.get("scope_tags")
        if isinstance(raw_scope_tags, (list, tuple)):
            scope_tags = tuple(str(tag) for tag in raw_scope_tags)
        elif isinstance(raw_scope_tags, (set, frozenset)):
            scope_tags = tuple(sorted(str(tag) for tag in raw_scope_tags))
        else:
            scope_tags = ()
        raw_conflict_status = s.get("conflict_status")
        if raw_conflict_status is None:
            raw_conflict_status = metadata.get("conflict_status")
        raw_evidence_role = s.get("evidence_role")
        if raw_evidence_role is None:
            raw_evidence_role = metadata.get("evidence_role")
        raw_prop_trace = s.get("propagation_trace")
        if raw_prop_trace is None:
            raw_prop_trace = metadata.get("propagation_trace")
        if isinstance(raw_prop_trace, (list, tuple)):
            propagation_trace = tuple(str(step) for step in raw_prop_trace if str(step).strip())
        elif isinstance(raw_prop_trace, str) and raw_prop_trace.strip():
            propagation_trace = (raw_prop_trace.strip(),)
        else:
            propagation_trace = ()
        return cls(
            chunk_id=s.get("chunk_id") or s.get("id"),
            heading=(s.get("heading") or s.get("title") or metadata.get("heading") or "").strip(),
            content=(s.get("content") or "").strip(),
            score=float(s.get("score") or 0.0),
            raw_dense_score=(float(raw_dense) if raw_dense is not None else None),
            rank=int(s.get("rank") or metadata.get("rank") or 0),
            source_id=s.get("source_id"),
            source_config_id=s.get("source_config_id") or s.get("data_source_id"),
            search_unit_id=s.get("search_unit_id"),
            block_from_id=s.get("block_from_id"),
            block_to_id=s.get("block_to_id"),
            section_path=s.get("section_path"),
            content_hash=s.get("content_hash"),
            canonical_evidence_verified=bool(s.get("canonical_evidence_verified")),
            authority_tier=(
                int(raw_authority_tier)
                if isinstance(raw_authority_tier, int)
                and not isinstance(raw_authority_tier, bool)
                else None
            ),
            effective_from=raw_effective_from,
            scope_tags=scope_tags,
            conflict_status=(str(raw_conflict_status) if raw_conflict_status is not None else None),
            evidence_role=(str(raw_evidence_role) if raw_evidence_role is not None else None),
            propagation_trace=propagation_trace,
        )


class SearchOutcome(BaseModel):
    """检索结果聚合。"""

    query: str
    sections: list[RetrievedSection]
    stats: dict[str, Any] = {}

    @classmethod
    def from_result(cls, result: Any) -> SearchOutcome:
        raw_sections = (
            getattr(result, "sections", None)
            or getattr(result, "chunks", None)
            or []
        )
        query = getattr(result, "query", "") or ""
        if not isinstance(query, str):
            query = str(query)
        return cls(
            query=query,
            sections=[RetrievedSection.from_section(s) for s in raw_sections],
            stats=getattr(result, "stats", None) or {},
        )


class ChunkInfo(BaseModel):
    """一个分块的原文（引用溯源用）。"""

    chunk_id: str
    heading: str = ""
    content: str = ""
    rank: int = 0


class EntityInfo(BaseModel):
    """从事件—实体图谱聚合出的一个实体（用于洞察 / 书→人物）。"""

    id: str
    name: str
    type: str
    description: str = ""
    heat: int = 0  # 关联事件数（频次 × 中心度的代理指标）


class GraphEventInfo(BaseModel):
    """信息源图谱中的事件节点。"""

    id: str
    source_id: str
    title: str
    source_config_id: str = ""
    summary: str = ""
    content: str = ""
    category: str = ""
    rank: int = 0
    parent_id: str | None = None
    chunk_id: str | None = None
    start_time: datetime | None = None
    score: float = 0.0


class GraphAssociationInfo(BaseModel):
    """事件与实体之间的真实抽取关系。"""

    event_id: str
    entity_id: str
    weight: float = 1.0
    description: str = ""


class SourceGraphInfo(BaseModel):
    """引擎侧图谱切片；Web 文档映射由 API 层补齐。"""

    events: list[GraphEventInfo] = []
    entities: list[EntityInfo] = []
    associations: list[GraphAssociationInfo] = []
    total_entities: int = 0


class UniverseTimeBucketInfo(BaseModel):
    """One bounded bucket in the aggregate universe timeline."""

    start: datetime
    end: datetime
    count: int = 0


class UniverseSourceStatsInfo(BaseModel):
    """Aggregate-only source statistics used to draw a virtual partition."""

    event_count: int = 0
    entity_count: int = 0
    relation_count: int = 0
    category_counts: dict[str, int] = Field(default_factory=dict)
    time_buckets: list[UniverseTimeBucketInfo] = Field(default_factory=list)


class UniverseExpansionInfo(BaseModel):
    """A bounded expansion page whose event nodes carry their factual bundles."""

    anchor: dict[str, Any]
    neighbors: list[dict[str, Any]] = Field(default_factory=list)
    relations: list[dict[str, Any]] = Field(default_factory=list)
    returned: int = Field(ge=0)
    has_more: bool = False
    next_cursor: str | None = Field(default=None, max_length=2048)
    snapshot_id: str = Field(min_length=1, max_length=2048)
    as_of: datetime


class UniverseTimelineBundleInfo(BaseModel):
    """One event and its bounded first-screen factual neighborhood."""

    bundle_id: str = Field(min_length=1)
    # Position in the source's canonical exploration order within this
    # snapshot: 0 is the newest end, total_events - 1 the oldest.
    ordinal: int = Field(ge=0)
    event: dict[str, Any]
    nodes: list[dict[str, Any]] = Field(default_factory=list)
    relations: list[dict[str, Any]] = Field(default_factory=list)
    neighbor_total: int = Field(default=0, ge=0)
    neighbor_returned: int = Field(default=0, ge=0)
    complete: bool = False
    neighbor_next_cursor: str | None = Field(default=None, max_length=2048)
    cursor_before: str | None = Field(default=None, max_length=2048)
    cursor_after: str | None = Field(default=None, max_length=2048)


class UniverseTimelineInfo(BaseModel):
    """A bounded event-time page plus a small factual entity neighborhood."""

    bundles: list[UniverseTimelineBundleInfo] = Field(default_factory=list)
    # Snapshot-stable count of the source's live events; the denominator that
    # gives every ordinal (and the client's counting axis) its length.
    total_events: int = Field(default=0, ge=0)
    snapshot_id: str = Field(min_length=1, max_length=2048)
    direction: Literal["older", "newer"] = "older"
    has_newer: bool = False
    newer_cursor: str | None = Field(default=None, max_length=2048)
    has_older: bool = False
    older_cursor: str | None = Field(default=None, max_length=2048)
    has_more: bool = False
    next_cursor: str | None = Field(default=None, max_length=2048)
    as_of: datetime


class ProcessOutcome(BaseModel):
    """文档处理（ingest + extract）结果。"""

    source_id: str | None = None
    chunk_count: int = 0
    event_count: int = 0
    chunk_ids: list[str] = []
    event_ids: list[str] = []
    processed_chunk_ids: list[str] = []
    eventless_chunk_ids: list[str] = []
    token_usage: int = 0
    paused: bool = False

    @classmethod
    def from_results(cls, ingest: Any, extract: Any) -> ProcessOutcome:
        return cls(
            source_id=getattr(ingest, "source_id", None),
            chunk_count=int(getattr(ingest, "chunk_count", 0) or 0),
            event_count=int(getattr(extract, "event_count", 0) or 0),
            chunk_ids=list(getattr(ingest, "chunk_ids", []) or []),
            event_ids=list(getattr(extract, "event_ids", []) or []),
            eventless_chunk_ids=list(
                getattr(extract, "eventless_chunk_ids", []) or []
            ),
        )


class EventEntityQuality(BaseModel):
    rejected_attempts: int = 0
    eventless_after_contract: list[str] = Field(default_factory=list)
    reason_counts: dict[str, int] = Field(default_factory=dict)


class ProcessCheckpoint(BaseModel):
    """可持久化到 Job.payload 的文档处理断点。"""

    source_id: str | None = None
    chunk_ids: list[str] = []
    processed_chunk_ids: list[str] = []
    event_count: int = 0
    event_ids: list[str] = []
    eventless_chunk_ids: list[str] = []
    token_usage: int = 0
    # 管线定位信息：chunk_version 为恢复必需；普通 ingest 的 generation_id 可为空。
    generation_id: str | None = None
    chunk_version: str | None = None
    source_version: str | None = None
    event_entity_quality: EventEntityQuality = Field(
        default_factory=EventEntityQuality
    )

    @classmethod
    def from_payload(cls, payload: dict | None) -> ProcessCheckpoint:
        value = (payload or {}).get("process_checkpoint")
        return cls.model_validate(value) if isinstance(value, dict) else cls()

    def merge_payload(self, payload: dict | None) -> dict:
        return {
            **(payload or {}),
            "process_checkpoint": self.model_dump(),
        }
