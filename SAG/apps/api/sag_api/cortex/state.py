"""Typed Blackboard models for Cortex v2 Cognitive Architecture.

All cognitive phases read from and write to a single typed CognitiveState
so investigation state is inspectable, serializable, replayable, and testable.
"""

from __future__ import annotations

import time
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Plane(StrEnum):
    DOCS = "docs"
    OPS = "ops"
    SESSION = "session"
    WEB = "web"


class RiskLevel(StrEnum):
    LOW = "low"
    POLICY = "policy"
    WRITE = "write"


class CardinalityKind(StrEnum):
    ONE = "one"
    N = "n"
    EXHAUSTIVE = "exhaustive"


class SlotStatus(StrEnum):
    OPEN = "open"
    COVERED = "covered"
    CONFLICTED = "conflicted"
    UNANSWERABLE = "unanswerable"


class ProbeKind(StrEnum):
    # 7 core v1 probes (I6)
    SEMANTIC = "semantic"
    EXACT_GREP = "exact_grep"
    EXPAND = "expand"
    READ_SECTION = "read_section"
    CATALOG = "catalog"
    LINEAGE_CHECK = "lineage_check"
    DELEGATE_REACT = "delegate_react"
    # Lazy orient / extensible probes
    OUTLINE = "outline"
    ENTITY_HOP = "entity_hop"
    TOPIC_ROUTE = "topic_route"
    KNOWN_CONFLICTS = "known_conflicts"
    OPS_READ = "ops_read"
    SESSION_RECALL = "session_recall"
    WEB = "web"


# Canonical legacy SSE tool names so FE / DATN-BE / Javis never break (R5)
PROBE_KIND_TO_LEGACY_TOOL_NAME: dict[ProbeKind, str] = {
    ProbeKind.SEMANTIC: "search_context",
    ProbeKind.EXACT_GREP: "find_exact",
    ProbeKind.EXPAND: "expand_evidence",
    ProbeKind.READ_SECTION: "read_document_section",
    ProbeKind.CATALOG: "list_documents",
    ProbeKind.LINEAGE_CHECK: "search_context",
    ProbeKind.DELEGATE_REACT: "execute_code",
    ProbeKind.OUTLINE: "outline_document",
    ProbeKind.ENTITY_HOP: "get_entity",
    ProbeKind.TOPIC_ROUTE: "search_context",
    ProbeKind.KNOWN_CONFLICTS: "search_context",
    ProbeKind.OPS_READ: "execute_code",
    ProbeKind.SESSION_RECALL: "search_context",
    ProbeKind.WEB: "web_search",
}


class ProbeStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class GapType(StrEnum):
    EMPTY = "EMPTY"
    WEAK = "WEAK"
    TRUNCATED = "TRUNCATED"
    BRIDGE_NEEDED = "BRIDGE_NEEDED"
    CONFLICT = "CONFLICT"
    SUPERSEDED_TOP = "SUPERSEDED_TOP"
    COVERAGE_GAP = "COVERAGE_GAP"
    CARDINALITY = "CARDINALITY"
    OPS_MISSING = "OPS_MISSING"
    PROBE_FAILED = "PROBE_FAILED"
    UNVERIFIED_CLAIM = "UNVERIFIED_CLAIM"


class ResolutionKind(StrEnum):
    UNCONTESTED = "uncontested"
    EXPLICIT_LINEAGE = "explicit_lineage"
    SUPERSEDED_LOSES = "superseded_loses"
    SCOPED_EXCEPTION = "scoped_exception"
    AUTHORITY_TIER = "authority_tier"
    VERSION_PRECEDENCE = "version_precedence"
    EFFECTIVE_DATE = "effective_date"
    UNRESOLVED_CONFLICT = "unresolved_conflict"


class CortexPhase(StrEnum):
    FRAMING = "framing"
    FAST_PATH = "fast_path"
    ORIENTING = "orienting"
    PLANNING = "planning"
    GATHERING = "gathering"
    ASSESSING = "assessing"
    PIVOTING = "pivoting"
    REASONING = "reasoning"
    COMPOSING = "composing"
    VERIFYING = "verifying"
    DONE = "done"
    PARTIAL_DONE = "partial_done"


class TimeAnchor(BaseModel):
    mode: str = "atemporal"
    as_of: datetime | None = None
    raw_expression: str | None = None


class AnswerSlot(BaseModel):
    id: str
    question: str
    required: bool = True
    coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    # Deterministic upper bound on coverage (I7: LLM assess may lower coverage, never raise above ceiling)
    deterministic_ceiling: float = Field(default=0.0, ge=0.0, le=1.0)
    status: SlotStatus = SlotStatus.OPEN
    plane: Plane = Plane.DOCS
    depends_on_slot: str | None = None
    bridge_entities: list[str] = Field(default_factory=list)
    expected_cardinality: CardinalityKind = CardinalityKind.ONE
    missing_detail: str = ""
    findings: str = ""


class AnswerContract(BaseModel):
    shape: str = "fact_answer"
    slots: list[AnswerSlot] = Field(default_factory=list)
    cardinality: CardinalityKind = CardinalityKind.ONE
    target_count: int | None = None


class QuestionFrame(BaseModel):
    original_query: str
    standalone_query: str
    intent: str = "KNOWLEDGE"
    planes: list[Plane] = Field(default_factory=lambda: [Plane.DOCS])
    entities: list[str] = Field(default_factory=list)
    exact_identifiers: list[str] = Field(default_factory=list)
    time_anchor: TimeAnchor = Field(default_factory=TimeAnchor)
    risk: RiskLevel = RiskLevel.LOW
    contract: AnswerContract = Field(default_factory=AnswerContract)
    # User-selected @source scope is immutable across pivot relaxations (R2)
    user_scoped_source_ids: tuple[str, ...] = ()
    degraded: bool = False
    degraded_reason: str | None = None


class KnowledgeMap(BaseModel):
    project_id: str | None = None
    partition_fingerprint: str = ""
    manifest_version: str = ""
    documents: list[dict[str, Any]] = Field(default_factory=list)
    topic_nodes: list[dict[str, Any]] = Field(default_factory=list)
    known_conflicts: list[dict[str, Any]] = Field(default_factory=list)
    entity_neighbors: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    populated_parts: list[str] = Field(default_factory=list)
    cached_at: float = 0.0


class ProbeSpec(BaseModel):
    id: str
    kind: ProbeKind
    args: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    target_slots: list[str] = Field(default_factory=list)
    cost_estimate: float = Field(default=1.0, ge=0.0)
    status: ProbeStatus = ProbeStatus.PENDING
    # True when document filters in args were inferred by the planner/map (safe to relax on EMPTY, R2)
    system_inferred_filters: bool = False
    round_index: int = 0
    error: str | None = None
    latency_ms: int = 0
    result_count: int = 0


class EvidenceItem(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    ref: str  # "1", "2", "R1", "S1"
    alias: str = ""  # "u1", "u2"...
    cite_n: int | None = None
    namespace: str = "doc"  # "doc" | "ops" | "session" | "web"
    unit_id: str = ""
    document_id: str | None = None
    document_version_id: str | None = None
    document_name: str = ""
    version_no: int | None = None
    section_path: str | None = None
    page_from: int | None = None
    page_to: int | None = None
    content: str = ""
    raw_retrieval_score: float = 0.0
    rerank_score: float | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    authority_tier: int | None = None
    effective_from: datetime | None = None
    is_superseded: bool = False
    conflict_status: str | None = None
    scope_tags: tuple[str, ...] = ()
    evidence_role: str | None = None
    propagation_trace: tuple[str, ...] = ()
    slot_ids: set[str] = Field(default_factory=set)
    probe_ids: set[str] = Field(default_factory=set)
    expanded: bool = False
    truncated: bool = False
    raw_section: Any = Field(default=None, exclude=True)


class LineageEdge(BaseModel):
    edge_type: str  # SUPERSEDES | CONTRADICTS
    source_unit_id: str
    target_unit_id: str
    source_version_id: str = ""
    target_version_id: str = ""
    source_document: str = ""
    target_document: str = ""


class Gap(BaseModel):
    slot_id: str
    type: GapType
    detail: str = ""
    related_refs: list[str] = Field(default_factory=list)
    missing_terms: list[str] = Field(default_factory=list)
    resolved: bool = False


class Claim(BaseModel):
    id: str
    text: str
    slot_id: str
    support: list[str] = Field(default_factory=list)  # evidence refs like "1", "R1", "S1"
    contradict: list[str] = Field(default_factory=list)
    resolution: ResolutionKind = ResolutionKind.UNCONTESTED
    resolution_detail: str = ""
    verified: bool = False


class BudgetState(BaseModel):
    channel: str = "chat"
    deadline_total_s: float = 25.0
    deadline_first_claim_s: float | None = None
    max_pivot_rounds: int = 3
    max_parallel_probes: int = 6
    max_total_probe_cost: float = 18.0
    coverage_threshold: float = 0.70
    marginal_gain_epsilon: float = 0.05
    started_monotonic: float = Field(default_factory=time.monotonic)
    pivot_rounds_used: int = 0
    probes_executed: int = 0
    probe_cost_used: float = 0.0
    llm_calls: int = 0
    degraded: bool = False
    degraded_reasons: list[str] = Field(default_factory=list)

    def mark_degraded(self, reason: str) -> None:
        self.degraded = True
        if reason and reason not in self.degraded_reasons:
            self.degraded_reasons.append(reason)


class TraceEvent(BaseModel):
    phase: CortexPhase
    name: str
    ms: int = 0
    details: dict[str, Any] = Field(default_factory=dict)


class CognitiveState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    run_id: str = ""
    channel_profile: str = "chat"
    speech_mode: str = "brief"
    needs_clarification: bool = False
    spoken_script: str = ""
    phase: CortexPhase = CortexPhase.FRAMING
    frame: QuestionFrame
    knowledge_map: KnowledgeMap = Field(default_factory=KnowledgeMap)
    probes: list[ProbeSpec] = Field(default_factory=list)
    lineage_edges: list[LineageEdge] = Field(default_factory=list)
    gaps: list[Gap] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    budget: BudgetState = Field(default_factory=BudgetState)
    coverage_history: list[float] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    used_fast_path: bool = False
    answer_markdown: str = ""
    answer_status: str = "answered"
    no_answer_reason: str | None = None
    partial: bool = False
    verification_meta: dict[str, Any] = Field(default_factory=dict)

    def mean_required_coverage(self) -> float:
        req = [s for s in self.frame.contract.slots if s.required]
        if not req:
            return 0.0
        return sum(s.coverage for s in req) / len(req)

    def record_trace(
        self,
        phase: CortexPhase,
        name: str,
        *,
        ms: int = 0,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.trace.append(TraceEvent(phase=phase, name=name, ms=ms, details=dict(details or {})))
