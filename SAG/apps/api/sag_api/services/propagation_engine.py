"""Multi-Data Propagation Engine v2 — pure, ACL-safe, sub-millisecond graph & residual propagation.

Separates cross-document evidence propagation cleanly from Leiden clustering (`KnowledgeUnitEdge`):
  - Tầng 0 (Inline Guards): Partition ACL & temporal `as_of` checks enforced BEFORE traversing edges
    so forbidden intermediate nodes never leak indirect side-channel connectivity.
  - Mode 1 & 2 (Directed Typed Graph): Constrained BFS over `typed_entity_links` + lineage/conflict
    edges with explicit `propagation_trace` and `evidence_role`.
  - Mode 3 (Active Negative / Authority Propagation): Transitive winner resolution (`v1 <- v2 <- v3`)
    with cycle guard, active winner promotion, and lineage preservation.
  - Mode 5 (Soft-Linked Bipartite CSR): `Entity <-> Passage` + deterministic Soft-Alias links
    executed via Andersen–Chung–Lang Forward Local Push PPR + PathRAG 2-Hop Resource-Allocation Flow.
  - Mode 6A (Adaptive Coverage-Gap + In-Memory BM25 Residual): Zero-API lexical residual bridge
    with strict OOD / Abstention floor to prevent false-positive expansion on unanswerable queries.
"""

from __future__ import annotations

import math
import os
import re
import unicodedata
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import regex

from sag_api.core.config import settings
from sag_api.services.unit_supersession_overlay import (
    SupersededUnitInfo,
    resolve_transitive_winner,
)

# Functional stopwords (Vietnamese + English) filtered from coverage-gap / BM25 residual matching.
_PROPAGATION_STOPWORDS: frozenset[str] = frozenset(
    {
        # Vietnamese functional words
        "là", "của", "và", "các", "những", "một", "trong", "cho", "với", "được", "đã", "đang",
        "sẽ", "có", "không", "tại", "từ", "vào", "ra", "về", "đến", "như", "khi", "này", "đó",
        "kia", "nào", "ai", "gì", "sao", "mấy", "bao", "nhiêu", "cũng", "hay", "hoặc", "nhưng",
        "mà", "thì", "bởi", "vì", "nên", "theo", "trên", "dưới", "giữa", "sau", "trước", "qua",
        "lại", "bị", "do", "còn", "rất", "đều", "chỉ", "hơn", "nhất", "cùng", "để", "nếu",
        "tuy", "dù", "rằng", "thế", "đây", "ấy", "họ", "chúng", "tôi", "bạn", "mình",
        "người", "việc", "sự", "cách", "loại", "dành", "bằng", "làm", "dùng",
        # English functional words
        "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "with", "by", "as", "is",
        "are", "was", "were", "be", "been", "being", "am", "and", "or", "but", "if", "then",
        "that", "this", "these", "those", "it", "its", "they", "them", "their", "we", "our",
        "you", "your", "he", "him", "his", "she", "her", "who", "whom", "whose", "what", "which",
        "when", "where", "why", "how", "does", "did", "have", "has", "had", "can", "could",
        "will", "would", "shall", "should", "may", "might", "must", "not", "no", "nor", "so",
        "than", "too", "very", "just", "also", "into", "over", "under", "about", "between",
        "through", "during", "before", "after", "above", "below", "up", "down", "out", "off",
        "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "only",
        "own", "same",
    }
)

_GENERIC_SINGLE_WORD_ENTITIES: frozenset[str] = frozenset(
    {
        # Vietnamese generic single-word nouns that act as false legal/encyclopedic bridges
        "giấy", "nhà", "nước", "tỉnh", "thành", "phố", "luật", "nghị", "định", "thông",
        "khoản", "điều", "chương", "phần", "cơ", "quan", "đơn", "quốc", "chính", "phủ",
        "công", "tổ", "chức", "thống", "trường", "bệnh", "viện", "phim", "sách", "tài",
        "liệu", "báo", "cáo", "quyết", "hợp", "đồng", "nhân", "viên", "khách", "hàng",
        # English generic single-word nouns
        "document", "section", "table", "chapter", "policy", "system", "report",
        "project", "summary", "overview", "service", "status", "version", "notes",
        "general", "default", "config", "state", "group", "paper", "movie", "music",
    }
)

_TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_COMPOSITE_CODE_RE = re.compile(
    r"(?<![^\W_])[a-z0-9]{2,16}(?:-[a-z0-9]{1,16}){1,5}(?![^\W_])",
    re.IGNORECASE,
)
_OPAQUE_ID_RE = re.compile(
    r"^(?:[0-9a-f]{24}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})$",
    re.IGNORECASE,
)
_NUMERIC_QUANTIFIER_RE = re.compile(
    r"^(?:hơn|trên|dưới|khoảng|gần|tới|đến|từ|ít nhất|tối đa|tối thiểu|over|under|about|around|up to|at least|more than|less than)\s+\d+(?:[.,]\d+)?%?$",
    re.IGNORECASE,
)
_PAREN_STRIP_RE = re.compile(r"\s*\([^)]{1,48}\)\s*")
_GENERIC_STRUCTURAL_HEADING_RE = re.compile(
    r"^(?:section|chapter|part|appendix|table|figure|item|step|phần|chương|mục|điều|khoản|bảng|hình)(?:\s+[a-z0-9ivxlcdm._-]+)?$"
    r"|^(?:introduction|overview|summary|background|conclusion|references|notes|abstract|general|misc|"
    r"tổng quan|giới thiệu|kết luận|ghi chú|tài liệu tham khảo)$",
    re.IGNORECASE,
)
_ARTIFACT_LIKE_RE = regex.compile(
    r"^[\p{L}]{2,8}(?:[\s_#/-]+\d{1,6}[\p{L}\d]*)+$",
    regex.IGNORECASE,
)
_CONTINUOUS_SCRIPT_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0eff\u1780-\u17ff\u1000-\u109f]"
)

_CAUSAL_INTENT_RE = re.compile(
    r"\b(?:tại sao|vì sao|nguyên nhân|do đâu|root cause|why did|caused by|bị chặn|blocked by|blocker)\b",
    re.IGNORECASE,
)
_IMPACT_INTENT_RE = re.compile(
    r"\b(?:ảnh hưởng|tác động|liên đới|kéo theo|impact|affect|downstream|blocks|dependent)\b",
    re.IGNORECASE,
)
_LINEAGE_INTENT_RE = re.compile(
    r"\b(?:lịch sử|thay đổi|phiên bản cũ|trước đây|superseded|changelog|history|evolution|so với bản cũ)\b",
    re.IGNORECASE,
)
_AUTHORITY_INTENT_RE = re.compile(
    r"\b(?:hiện hành|hiệu lực|quy định mới|chính thức|effective|authoritative|latest policy|approved)\b",
    re.IGNORECASE,
)
_CROSS_DOC_RELATIONAL_RE = re.compile(
    r"\b(?:so sánh|đối chiếu|khác nhau|khác biệt|mâu thuẫn|xung đột|đồng thời|cả hai|liên quan đến|phụ thuộc|kết hợp|"
    r"compare|comparison|contrast|conflict|contradict|both|across|simultaneously|depend(?:s|ency|encies))\b"
    r"|\b(?:giữa|between)\s+\S.{1,48}\s+(?:và|and)\s+\S",
    re.IGNORECASE,
)

_MIN_TS = -62135596800.0  # 0001-01-01 UTC
_MAX_TS = 253402300799.0  # 9999-12-31 23:59:59 UTC

_DEFAULT_CHANNEL_WEIGHTS: dict[str, float] = {
    "directed_typed": 1.20,
    "soft_bipartite": 0.40,
    "bm25_residual": 0.85,
    "artifact_2hop": 1.15,
}


def _get_setting_float(name: str, default: float) -> float:
    val = getattr(settings, name, None)
    if val is not None:
        return float(val)
    raw = os.environ.get(f"SAG_{name.upper()}")
    if raw is not None and raw.strip():
        try:
            return float(raw.strip())
        except ValueError:
            pass
    return float(default)


def _get_setting_int(name: str, default: int) -> int:
    val = getattr(settings, name, None)
    if val is not None:
        return int(val)
    raw = os.environ.get(f"SAG_{name.upper()}")
    if raw is not None and raw.strip():
        try:
            return int(raw.strip())
        except ValueError:
            pass
    return int(default)


def _get_setting_bool(name: str, default: bool) -> bool:
    val = getattr(settings, name, None)
    if val is not None:
        return bool(val)
    raw = os.environ.get(f"SAG_{name.upper()}")
    if raw is not None and raw.strip():
        norm = raw.strip().lower()
        if norm in {"1", "true", "yes", "on"}:
            return True
        if norm in {"0", "false", "no", "off"}:
            return False
    return bool(default)


def resolve_channel_weights(
    overrides: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Resolve MDP v2 channel fusion weights from config/env defaults with optional overrides."""
    resolved = {
        "directed_typed": max(
            0.0,
            _get_setting_float(
                "search_propagation_directed_typed_weight",
                _DEFAULT_CHANNEL_WEIGHTS["directed_typed"],
            ),
        ),
        "soft_bipartite": max(
            0.0,
            _get_setting_float(
                "search_propagation_soft_bipartite_weight",
                _DEFAULT_CHANNEL_WEIGHTS["soft_bipartite"],
            ),
        ),
        "bm25_residual": max(
            0.0,
            _get_setting_float(
                "search_propagation_bm25_residual_weight",
                _DEFAULT_CHANNEL_WEIGHTS["bm25_residual"],
            ),
        ),
        "artifact_2hop": max(
            0.0,
            _get_setting_float(
                "search_propagation_artifact_2hop_weight",
                _DEFAULT_CHANNEL_WEIGHTS["artifact_2hop"],
            ),
        ),
    }
    if overrides:
        for key, weight in overrides.items():
            resolved[str(key)] = max(0.0, float(weight))
    return resolved


def authority_tier_damping(
    authority_tier: int | None,
    *,
    tier3_damping: float | None = None,
    tier4_damping: float | None = None,
) -> float:
    """Authority-aware multiplier for soft_bipartite target passages (Tier 1-2: 1.0x, Tier 3: 0.90x, Tier 4+: 0.55x)."""
    if authority_tier is None or authority_tier <= 2:
        return 1.0
    if authority_tier == 3:
        t3 = (
            _get_setting_float("search_propagation_soft_bipartite_tier3_damping", 0.90)
            if tier3_damping is None
            else float(tier3_damping)
        )
        return max(0.05, min(1.0, t3))
    t4 = (
        _get_setting_float("search_propagation_soft_bipartite_tier4_damping", 0.55)
        if tier4_damping is None
        else float(tier4_damping)
    )
    return max(0.05, min(1.0, t4))

_ROLE_PRIORITY: dict[str, int] = {
    "AUTHORITY_OVERRIDE": 6,
    "CAUSAL_UPSTREAM": 5,
    "IMPACT_DOWNSTREAM": 5,
    "LINEAGE_SUPERSEDED": 4,
    "ENTITY_BRIDGE": 3,
    "RESIDUAL_BRIDGE": 2,
    "NON_AUTHORITATIVE_CONTEXT": 1,
}


@dataclass(frozen=True, slots=True)
class PropagationKU:
    """Lean, TOAST-free KnowledgeUnit representation used to build ScopePropagationGraph."""

    id: str
    document_version_id: str
    document_id: str
    ordinal: int
    security_partition_id: str
    section_path: str = ""
    entities: tuple[str, ...] = ()
    sparse_terms: tuple[tuple[str, int], ...] = ()
    text_for_sparse: str = ""
    authority_tier: int = 4
    logical_source_id: str = ""


@dataclass(frozen=True, slots=True)
class TypedEdgeRecord:
    """Directed, temporally scoped structural/business edge between two KnowledgeUnits."""

    source_ku_id: str
    target_ku_id: str
    edge_type: str
    weight: float = 1.0
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    occurred_at: datetime | None = None
    label: str = ""


@dataclass(frozen=True, slots=True)
class CoverageGapAssessment:
    """Query vs Hop-1 seed lexical coverage diagnostic controlling adaptive propagation."""

    uncovered_terms: tuple[str, ...]
    uncovered_idf_ratio: float
    distinct_seed_docs: int
    should_propagate: bool
    propagation_intents: frozenset[str]
    trigger_reason: str = "none"
    coverage_ratio: float = 1.0
    retrieval_path: str = "fast"
    complexity_signals: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PropagatedCandidate:
    """Cross-document candidate surfaced by any Propagation Engine v2 channel."""

    ku_id: str
    document_version_id: str
    document_id: str
    ordinal: int
    score: float
    channel: str
    evidence_role: str
    propagation_trace: tuple[str, ...] = ()
    is_strong_bridge: bool = False


@dataclass(frozen=True, slots=True)
class AuthorityResolutionResult:
    """Mode 3 active negative / authority propagation decisions for a candidate set."""

    promote_winner_unit_ids: tuple[str, ...]
    winner_info_by_unit_id: dict[str, SupersededUnitInfo]
    suppressed_unit_ids: set[str]
    non_authoritative_unit_ids: set[str]
    trace_by_winner_unit_id: dict[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class CSRWeightedGraph:
    """Compact CSR representation of the Soft-Linked Entity <-> Passage bipartite graph."""

    num_nodes: int
    num_passages: int
    num_entities: int
    entity_names: tuple[str, ...]
    entity_norms: tuple[str, ...]
    entity_norm_to_id: dict[str, int]
    entity_doc_df: np.ndarray
    entity_idf: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    deg_sum: np.ndarray
    alias_pairs: dict[int, tuple[tuple[int, float], ...]]


@dataclass(frozen=True, slots=True)
class DirectedTypedGraph:
    """Directed adjacency lists carrying inline temporal validity bounds."""

    # Each edge entry: (target_idx, edge_type, weight, valid_from_ts, valid_to_ts, occurred_at_ts, label)
    out_adj: tuple[tuple[tuple[int, str, float, float, float, float, str], ...], ...]
    in_adj: tuple[tuple[tuple[int, str, float, float, float, float, str], ...], ...]
    has_edges: bool


@dataclass(frozen=True, slots=True)
class InMemoryBM25Index:
    """Compact in-memory inverted postings index for sub-millisecond BM25 residual scoring."""

    num_docs: int
    postings: dict[str, tuple[tuple[int, int], ...]]
    idf: dict[str, float]
    doc_lens: np.ndarray
    avg_len: float


@dataclass(frozen=True, slots=True)
class ScopePropagationGraph:
    """Immutable, epoch-cacheable multi-channel propagation structure for one ACL scope."""

    ku_ids: tuple[str, ...]
    ku_idx: dict[str, int]
    ku_ver: tuple[str, ...]
    ku_doc: tuple[str, ...]
    ku_ord: tuple[int, ...]
    ku_part: tuple[str, ...]
    ku_authority: tuple[int, ...]
    ku_section_path: tuple[str, ...]
    ku_entities_norm: tuple[frozenset[str], ...]
    ku_sparse_terms: tuple[tuple[tuple[str, int], ...], ...]
    ver_to_ku_indices: dict[str, tuple[int, ...]]
    bipartite: CSRWeightedGraph
    directed: DirectedTypedGraph
    bm25_index: InMemoryBM25Index


def _to_utc_ts(dt: datetime | None, *, default: float) -> float:
    if dt is None:
        return default
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC).timestamp()
    return dt.astimezone(UTC).timestamp()


def normalize_entity_label(raw: str) -> str:
    """Normalize an entity label while preserving Unicode diacritics and internal apostrophes."""
    text = unicodedata.normalize("NFC", str(raw or "")).strip().lower()
    text = text.replace("’", "'")
    text = re.sub(r"[\s_]+", " ", text)
    return text.strip(" \t\r\n.,;:!?\"'()[]{}")


def extract_unconditional_heading_anchors(section_path: str | None) -> list[str]:
    """Extract heading/title anchors from `section_path`, including parenthetical-stripped variants."""
    if not section_path:
        return []
    anchors: list[str] = []
    seen: set[str] = set()
    for raw_seg in unicodedata.normalize("NFC", str(section_path)).split(">"):
        seg = re.sub(r"\s+", " ", raw_seg).strip()
        if not (2 <= len(seg) <= 100):
            continue
        if re.fullmatch(r"[\d\W_]+", seg) or _GENERIC_STRUCTURAL_HEADING_RE.fullmatch(seg):
            continue
        seg_key = seg.lower()
        if seg_key not in seen:
            seen.add(seg_key)
            anchors.append(seg)
        stripped = re.sub(r"\s+", " ", _PAREN_STRIP_RE.sub(" ", seg)).strip()
        if (
            stripped
            and stripped.lower() != seg_key
            and 2 <= len(stripped) <= 100
            and not re.fullmatch(r"[\d\W_]+", stripped)
            and not _GENERIC_STRUCTURAL_HEADING_RE.fullmatch(stripped)
        ):
            stripped_key = stripped.lower()
            if stripped_key not in seen:
                seen.add(stripped_key)
                anchors.append(stripped)
    return anchors


def tokenize_content_terms(text: str, *, filter_stopwords: bool = True) -> list[str]:
    """Tokenize Vietnamese/English text into lowercase NFC content tokens, preserving composite codes."""
    if not text:
        return []
    norm = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(norm):
        if len(tok) < 2 and not _CONTINUOUS_SCRIPT_RE.search(tok):
            continue
        if filter_stopwords and tok in _PROPAGATION_STOPWORDS:
            continue
        tokens.append(tok)
    for code in _COMPOSITE_CODE_RE.findall(norm):
        # Require at least one ASCII letter so pure ISO dates (e.g. 2026-10-12) stay excluded.
        if any("a" <= ch <= "z" for ch in code):
            tokens.append(code)
            parts = code.split("-")
            if (
                len(parts) >= 3
                and len(parts[-2]) >= 2
                and any("a" <= ch <= "z" for ch in parts[-2])
                and any(ch.isdigit() for ch in parts[-1])
            ):
                tokens.append(f"{parts[-2]}-{parts[-1]}")
    return tokens


def _extract_logical_source_anchor(logical_source_id: str) -> str | None:
    """Extract a human-meaningful document/artifact code from logical_source_id (skipping opaque IDs)."""
    raw = str(logical_source_id or "").strip()
    if not raw:
        return None
    tail = raw.rsplit(":", 1)[-1].strip() if ":" in raw else raw
    if len(tail) < 3 or _OPAQUE_ID_RE.fullmatch(tail):
        return None
    return tail


def _entity_word_tokens(ent_norm: str) -> tuple[str, ...]:
    toks = [
        t
        for t in _TOKEN_RE.findall(ent_norm)
        if (len(t) >= 2 or _CONTINUOUS_SCRIPT_RE.search(t)) and t not in _PROPAGATION_STOPWORDS
    ]
    return tuple(dict.fromkeys(toks))


def _is_valid_bridge_entity(ent_norm: str, *, raw_ent: str | None = None) -> bool:
    if not ent_norm:
        return False
    is_cont = bool(_CONTINUOUS_SCRIPT_RE.search(ent_norm))
    raw_stripped = unicodedata.normalize("NFC", str(raw_ent or "")).strip(" \t\r\n.,;:!?\"'()[]{}")
    is_upper_acronym = (
        bool(raw_stripped)
        and 2 <= len(raw_stripped) <= 12
        and raw_stripped.isalpha()
        and raw_stripped.isupper()
    )
    if is_upper_acronym:
        return ent_norm not in _GENERIC_SINGLE_WORD_ENTITIES
    if len(ent_norm) < (2 if is_cont else 3):
        return False
    if re.fullmatch(r"\d+(?:\.\d+)?%?", ent_norm) or _NUMERIC_QUANTIFIER_RE.match(ent_norm):
        return False
    if ent_norm in _PROPAGATION_STOPWORDS:
        return False
    # Reject raw opaque database IDs / comma-separated Mongo ObjectId or UUID lists
    parts = [p.strip() for p in re.split(r"[,;\s]+", ent_norm) if p.strip()]
    if parts and all(_OPAQUE_ID_RE.fullmatch(p) for p in parts):
        return False
    # Single non-CJK words without digits/codes must be specific (>= 4 chars, non-generic)
    if not is_cont and " " not in ent_norm and not any(c.isdigit() for c in ent_norm):
        if len(ent_norm) < 4 or ent_norm in _GENERIC_SINGLE_WORD_ENTITIES:
            return False
    return True


def _extract_sparse_pairs(ku: PropagationKU, heading_anchors: Sequence[str]) -> tuple[tuple[str, int], ...]:
    counts: Counter[str] = Counter()
    if ku.sparse_terms:
        for raw_t, raw_c in ku.sparse_terms:
            t_norm = unicodedata.normalize("NFC", str(raw_t or "")).strip().lower()
            c_val = int(raw_c or 0)
            if c_val > 0 and (len(t_norm) >= 2 or _CONTINUOUS_SCRIPT_RE.search(t_norm)):
                counts[t_norm] += c_val
    elif ku.text_for_sparse:
        counts.update(tokenize_content_terms(ku.text_for_sparse, filter_stopwords=False))
    # Always reinforce section/heading anchor & entity tokens into sparse postings so title-level terms match BM25 residual.
    if ku.section_path:
        for tok in tokenize_content_terms(ku.section_path[:300], filter_stopwords=False):
            counts[tok] = max(counts.get(tok, 0), 2)
    for anchor in heading_anchors:
        for tok in tokenize_content_terms(anchor, filter_stopwords=False):
            counts[tok] = max(counts.get(tok, 0), 2)
    for ent in ku.entities:
        for tok in tokenize_content_terms(ent, filter_stopwords=False):
            counts[tok] = max(counts.get(tok, 0), 1)
    ls_anchor = _extract_logical_source_anchor(ku.logical_source_id)
    if ls_anchor:
        for tok in tokenize_content_terms(ls_anchor, filter_stopwords=True):
            counts[tok] = max(counts.get(tok, 0), 2)
    if not counts:
        return ()
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:96]
    return tuple((k, int(v)) for k, v in ordered)


def build_scope_propagation_graph(
    kus: Sequence[PropagationKU],
    *,
    typed_edges: Sequence[TypedEdgeRecord] = (),
) -> ScopePropagationGraph:
    """Build the immutable CSR Soft-Bipartite, Directed Typed, and In-Memory BM25 structures."""
    num_passages = len(kus)
    ku_ids = tuple(k.id for k in kus)
    ku_idx = {k.id: i for i, k in enumerate(kus)}
    ku_ver = tuple(k.document_version_id for k in kus)
    ku_doc = tuple(k.document_id for k in kus)
    ku_ord = tuple(int(k.ordinal) for k in kus)
    ku_part = tuple(k.security_partition_id for k in kus)
    ku_authority = tuple(int(k.authority_tier) for k in kus)
    ku_section_path = tuple(str(k.section_path or "") for k in kus)

    ver_to_indices_mut: dict[str, list[int]] = defaultdict(list)
    for i, ver_id in enumerate(ku_ver):
        ver_to_indices_mut[ver_id].append(i)
    ver_to_ku_indices = {v: tuple(idxs) for v, idxs in ver_to_indices_mut.items()}
    num_docs = max(1, len(ver_to_ku_indices))

    # 1. Collect normalized entities (merging unconditional heading anchors) & sparse terms
    passage_ent_norms: list[list[str]] = []
    ent_display_name: dict[str, str] = {}
    ent_versions: dict[str, set[str]] = defaultdict(set)
    ent_passages: dict[str, list[int]] = defaultdict(list)

    ku_entities_norm_list: list[frozenset[str]] = []
    ku_sparse_list: list[tuple[tuple[str, int], ...]] = []

    postings_mut: dict[str, list[tuple[int, int]]] = defaultdict(list)
    doc_lens = np.zeros(num_passages, dtype=np.int32)

    for p_idx, ku in enumerate(kus):
        heading_anchors = extract_unconditional_heading_anchors(ku.section_path)
        ls_anchor = _extract_logical_source_anchor(ku.logical_source_id)
        local_norms: list[str] = []
        seen_local: set[str] = set()
        raw_entity_sources = (*heading_anchors, *ku.entities, *((ls_anchor,) if ls_anchor else ()))
        for raw_ent in raw_entity_sources:
            norm = normalize_entity_label(raw_ent)
            if not _is_valid_bridge_entity(norm, raw_ent=raw_ent) or norm in seen_local:
                continue
            seen_local.add(norm)
            local_norms.append(norm)
            if norm not in ent_display_name or len(raw_ent.strip()) > len(ent_display_name[norm]):
                ent_display_name[norm] = raw_ent.strip()
            ent_versions[norm].add(ku.document_version_id)
            ent_passages[norm].append(p_idx)
        passage_ent_norms.append(local_norms)
        ku_entities_norm_list.append(frozenset(seen_local))

        sparse_pairs = _extract_sparse_pairs(ku, heading_anchors)
        ku_sparse_list.append(sparse_pairs)
        total_len = 0
        for tok, freq in sparse_pairs:
            total_len += freq
            postings_mut[tok].append((p_idx, freq))
        doc_lens[p_idx] = max(1, total_len)

    # 2. Build In-Memory BM25 index
    avg_len = float(doc_lens.mean()) if num_passages > 0 else 1.0
    bm25_postings: dict[str, tuple[tuple[int, int], ...]] = {}
    bm25_idf: dict[str, float] = {}
    for tok, plist in postings_mut.items():
        bm25_postings[tok] = tuple(plist)
        df = len(plist)
        bm25_idf[tok] = math.log(1.0 + (num_passages - df + 0.5) / (df + 0.5))
    bm25_index = InMemoryBM25Index(
        num_docs=num_passages,
        postings=bm25_postings,
        idf=bm25_idf,
        doc_lens=doc_lens,
        avg_len=max(1.0, avg_len),
    )

    # 3. Hub filtering + Deterministic Soft-Alias linking over candidate entities
    hub_min_df = max(2, int(settings.search_propagation_hub_min_df))
    max_hub_df = (
        max(hub_min_df, min(24, int(0.20 * num_docs)))
        if num_docs >= 30
        else max(hub_min_df, int(0.35 * num_docs))
    )
    candidate_ent_norms = sorted(
        norm
        for norm, vers in ent_versions.items()
        if 1 <= len(vers) <= max_hub_df
    )
    cand_tokens: dict[str, tuple[str, ...]] = {}
    tok_to_cands: dict[str, list[str]] = defaultdict(list)
    for norm in candidate_ent_norms:
        toks = _entity_word_tokens(norm)
        cand_tokens[norm] = toks
        if len(toks) >= 2:
            for tok in toks:
                tok_to_cands[tok].append(norm)

    rare_tok_limit = max(hub_min_df, int(0.04 * max(1, len(candidate_ent_norms))))
    max_alias_df = min(max_hub_df, hub_min_df)
    alias_links_norm: dict[str, dict[str, float]] = defaultdict(dict)
    checked_pairs: set[tuple[str, str]] = set()
    for _tok, ents in tok_to_cands.items():
        if len(ents) < 2 or len(ents) > rare_tok_limit:
            continue
        for i in range(len(ents)):
            e1 = ents[i]
            v1 = ent_versions[e1]
            if len(v1) > max_alias_df:
                continue
            s1 = set(cand_tokens[e1])
            for j in range(i + 1, len(ents)):
                e2 = ents[j]
                v2 = ent_versions[e2]
                if len(v2) > max_alias_df:
                    continue
                pair = (e1, e2) if e1 < e2 else (e2, e1)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                # Require cross-document potential (at least one version difference)
                if len(v1 | v2) < 2:
                    continue
                s2 = set(cand_tokens[e2])
                # Never soft-alias distinct dates, versions, or numbered reports (e.g. W40 vs W41, 25/09 vs 09/09)
                d1 = {t for t in s1 if any(ch.isdigit() for ch in t)}
                d2 = {t for t in s2 if any(ch.isdigit() for ch in t)}
                if (d1 or d2) and d1 != d2:
                    continue
                # Never soft-alias template titles carrying mutually disjoint composite codes (e.g. NOVA-LEV vs NOVA-HR)
                c1 = {c for c in _COMPOSITE_CODE_RE.findall(e1) if any("a" <= ch <= "z" for ch in c)}
                c2 = {c for c in _COMPOSITE_CODE_RE.findall(e2) if any("a" <= ch <= "z" for ch in c)}
                if c1 and c2 and not any(a == b or a in b or b in a for a in c1 for b in c2):
                    continue
                small, big = (s1, s2) if len(s1) <= len(s2) else (s2, s1)
                sim = 0.0
                if len(small) >= 2 and small < big and len(big) <= len(small) + 2:
                    sim = 0.90
                else:
                    inter = len(s1 & s2)
                    if inter >= 2:
                        jacc = inter / len(s1 | s2)
                        if jacc >= 0.70:
                            sim = 0.85 * jacc
                if sim > 0.0:
                    if sim > alias_links_norm[e1].get(e2, 0.0):
                        alias_links_norm[e1][e2] = sim
                        alias_links_norm[e2][e1] = sim

    # Keep only entities that can actually bridge cross-document (doc_df >= 2 OR has cross-doc Soft-Alias)
    active_ent_norms = [
        norm
        for norm in candidate_ent_norms
        if len(ent_versions[norm]) >= 2 or bool(alias_links_norm.get(norm))
    ]
    num_entities = len(active_ent_norms)
    entity_norm_to_id = {norm: idx for idx, norm in enumerate(active_ent_norms)}
    entity_names = tuple(ent_display_name[norm] for norm in active_ent_norms)
    entity_norms_tuple = tuple(active_ent_norms)

    entity_doc_df = np.zeros(num_entities, dtype=np.int32)
    entity_idf = np.zeros(num_entities, dtype=np.float32)
    for e_id, norm in enumerate(active_ent_norms):
        df = len(ent_versions[norm])
        entity_doc_df[e_id] = df
        entity_idf[e_id] = float(math.log((num_docs + 1.0) / (df + 1.0)) + 1.0)

    # 4. Build CSR adjacency for Soft-Linked Bipartite graph (nodes: 0..P-1 passages, P..P+E-1 entities)
    num_nodes = num_passages + num_entities
    adj_mut: list[dict[int, float]] = [{} for _ in range(num_nodes)]

    for e_id, norm in enumerate(active_ent_norms):
        e_node = num_passages + e_id
        is_code = bool(_ARTIFACT_LIKE_RE.match(norm))
        w_pe = float((float(entity_idf[e_id]) ** 1.5) * (2.0 if is_code else 1.0))
        for p_idx in ent_passages[norm]:
            adj_mut[p_idx][e_node] = max(adj_mut[p_idx].get(e_node, 0.0), w_pe)
            adj_mut[e_node][p_idx] = max(adj_mut[e_node].get(p_idx, 0.0), w_pe)

    alias_pairs_out: dict[int, tuple[tuple[int, float], ...]] = {}
    for e_id, norm in enumerate(active_ent_norms):
        neighbors_map = alias_links_norm.get(norm)
        if not neighbors_map:
            continue
        e_node = num_passages + e_id
        e_pairs: list[tuple[int, float]] = []
        for other_norm, sim in sorted(neighbors_map.items(), key=lambda x: (-x[1], x[0])):
            other_id = entity_norm_to_id.get(other_norm)
            if other_id is None:
                continue
            e_pairs.append((other_id, float(sim)))
            other_node = num_passages + other_id
            w_alias = float(sim * (max(float(entity_idf[e_id]), float(entity_idf[other_id])) ** 1.5))
            adj_mut[e_node][other_node] = max(adj_mut[e_node].get(other_node, 0.0), w_alias)
            adj_mut[other_node][e_node] = max(adj_mut[other_node].get(e_node, 0.0), w_alias)
        if e_pairs:
            alias_pairs_out[e_id] = tuple(e_pairs)

    indptr = np.zeros(num_nodes + 1, dtype=np.int32)
    deg_sum = np.zeros(num_nodes, dtype=np.float32)
    total_nnz = 0
    for u in range(num_nodes):
        total_nnz += len(adj_mut[u])
        indptr[u + 1] = total_nnz
    indices = np.zeros(total_nnz, dtype=np.int32)
    weights = np.zeros(total_nnz, dtype=np.float32)
    cursor = 0
    for u in range(num_nodes):
        d_sum = 0.0
        for v, w in sorted(adj_mut[u].items()):
            indices[cursor] = v
            weights[cursor] = w
            d_sum += w
            cursor += 1
        deg_sum[u] = d_sum

    bipartite = CSRWeightedGraph(
        num_nodes=num_nodes,
        num_passages=num_passages,
        num_entities=num_entities,
        entity_names=entity_names,
        entity_norms=entity_norms_tuple,
        entity_norm_to_id=entity_norm_to_id,
        entity_doc_df=entity_doc_df,
        entity_idf=entity_idf,
        indptr=indptr,
        indices=indices,
        weights=weights,
        deg_sum=deg_sum,
        alias_pairs=alias_pairs_out,
    )

    # 5. Build DirectedTypedGraph (Modes 1, 2, 3 structural links)
    out_mut: list[list[tuple[int, str, float, float, float, float, str]]] = [[] for _ in range(num_passages)]
    in_mut: list[list[tuple[int, str, float, float, float, float, str]]] = [[] for _ in range(num_passages)]
    has_typed = False
    for edge in typed_edges:
        s_idx = ku_idx.get(edge.source_ku_id)
        t_idx = ku_idx.get(edge.target_ku_id)
        if s_idx is None or t_idx is None or s_idx == t_idx:
            continue
        vf_ts = _to_utc_ts(edge.valid_from, default=_MIN_TS)
        vt_ts = _to_utc_ts(edge.valid_to, default=_MAX_TS)
        occ_ts = _to_utc_ts(edge.occurred_at, default=vf_ts)
        e_type = str(edge.edge_type or "").strip().upper()
        if not e_type:
            continue
        w = max(0.05, min(2.0, float(edge.weight or 1.0)))
        lbl = str(edge.label or "")
        out_mut[s_idx].append((t_idx, e_type, w, vf_ts, vt_ts, occ_ts, lbl))
        in_mut[t_idx].append((s_idx, e_type, w, vf_ts, vt_ts, occ_ts, lbl))
        has_typed = True

    directed = DirectedTypedGraph(
        out_adj=tuple(tuple(items) for items in out_mut),
        in_adj=tuple(tuple(items) for items in in_mut),
        has_edges=has_typed,
    )

    return ScopePropagationGraph(
        ku_ids=ku_ids,
        ku_idx=ku_idx,
        ku_ver=ku_ver,
        ku_doc=ku_doc,
        ku_ord=ku_ord,
        ku_part=ku_part,
        ku_authority=ku_authority,
        ku_section_path=ku_section_path,
        ku_entities_norm=tuple(ku_entities_norm_list),
        ku_sparse_terms=tuple(ku_sparse_list),
        ver_to_ku_indices=ver_to_ku_indices,
        bipartite=bipartite,
        directed=directed,
        bm25_index=bm25_index,
    )


def _detect_propagation_intents(query: str) -> frozenset[str]:
    intents: set[str] = set()
    if _CAUSAL_INTENT_RE.search(query):
        intents.add("CAUSAL")
    if _IMPACT_INTENT_RE.search(query):
        intents.add("IMPACT")
    if _LINEAGE_INTENT_RE.search(query):
        intents.add("LINEAGE")
    if _AUTHORITY_INTENT_RE.search(query):
        intents.add("AUTHORITY")
    return frozenset(intents)


def assess_coverage_gap(
    query: str,
    seed_texts: Sequence[str],
    *,
    distinct_seed_docs: int,
    requested_limit: int,
    bm25_index: InMemoryBM25Index | None = None,
    explicit_multi_hop: bool = False,
    coverage_gap_threshold: float = 0.28,
    temporal_mode: str = "atemporal",
    query_entity_count: int = 0,
    adaptive_fast_path_enabled: bool | None = None,
) -> CoverageGapAssessment:
    """Measure IDF-weighted uncovered query terms & complexity signals for Fast vs Deep retrieval routing."""
    q_tokens = list(dict.fromkeys(tokenize_content_terms(query, filter_stopwords=True)))
    seed_vocab: set[str] = set()
    for text in seed_texts:
        seed_vocab.update(tokenize_content_terms(text, filter_stopwords=True))

    oov_idf = (
        math.log(1.0 + (bm25_index.num_docs + 1.0))
        if bm25_index is not None and bm25_index.num_docs > 0
        else 2.5
    )

    def _idf(tok: str) -> float:
        if bm25_index is not None:
            return float(bm25_index.idf.get(tok, oov_idf))
        return 1.5 if len(tok) >= 4 else 1.0

    total_idf = 0.0
    uncovered_idf = 0.0
    uncovered: list[str] = []
    for tok in q_tokens:
        w = _idf(tok)
        total_idf += w
        if tok not in seed_vocab:
            uncovered_idf += w
            uncovered.append(tok)

    ratio = (uncovered_idf / total_idf) if total_idf > 0.0 else 0.0
    coverage_ratio = round(max(0.0, 1.0 - ratio), 4)
    intents = _detect_propagation_intents(query)

    norm_query_for_codes = unicodedata.normalize("NFC", query or "").lower()
    query_codes = tuple(
        dict.fromkeys(
            code
            for code in _COMPOSITE_CODE_RE.findall(norm_query_for_codes)
            if any("a" <= ch <= "z" for ch in code) and any(ch.isdigit() for ch in code)
        )
    )
    has_relational_cue = bool(_CROSS_DOC_RELATIONAL_RE.search(query or ""))
    has_temporal_mode = str(temporal_mode or "").strip().lower() in {"past_point", "change_lineage"}
    has_coverage_gap = ratio >= coverage_gap_threshold and len(uncovered) >= 1

    signals: list[str] = []
    if explicit_multi_hop:
        signals.append("explicit_multi_hop")
    for intent in sorted(intents):
        signals.append(f"intent:{intent}")
    if has_coverage_gap:
        signals.append("coverage_gap")
    if has_relational_cue:
        signals.append("cross_doc_relational")
    if len(query_codes) >= 2:
        signals.append("multi_artifact_codes")
    if int(query_entity_count or 0) >= 2:
        signals.append("multi_entity")
    if has_temporal_mode:
        signals.append("temporal_mode")

    fast_path_on = (
        _get_setting_bool("search_propagation_adaptive_fast_path_enabled", False)
        if adaptive_fast_path_enabled is None
        else bool(adaptive_fast_path_enabled)
    )

    trigger_reason = "none"
    should_propagate = False
    retrieval_path = "fast"
    if explicit_multi_hop:
        should_propagate = True
        trigger_reason = "explicit_multi_hop"
        retrieval_path = "deep"
    elif intents:
        should_propagate = True
        trigger_reason = "intent:" + ",".join(sorted(intents))
        retrieval_path = "deep"
    elif has_coverage_gap:
        should_propagate = True
        trigger_reason = "coverage_gap"
        retrieval_path = "deep"
    elif fast_path_on and (
        has_relational_cue or len(query_codes) >= 2 or int(query_entity_count or 0) >= 2 or has_temporal_mode
    ):
        should_propagate = True
        complexity_tag = next(
            (s for s in signals if s not in {"explicit_multi_hop", "coverage_gap"}),
            "complex_query",
        )
        trigger_reason = f"complexity:{complexity_tag}"
        retrieval_path = "deep"
    elif (not fast_path_on) and distinct_seed_docs < 2 and requested_limit >= 3 and len(q_tokens) >= 3:
        should_propagate = True
        trigger_reason = "single_seed_doc_breadth"
        retrieval_path = "deep"
    elif fast_path_on:
        trigger_reason = "fast_path_well_covered"
        retrieval_path = "fast"

    return CoverageGapAssessment(
        uncovered_terms=tuple(uncovered),
        uncovered_idf_ratio=round(ratio, 4),
        distinct_seed_docs=distinct_seed_docs,
        should_propagate=should_propagate,
        propagation_intents=intents,
        trigger_reason=trigger_reason,
        coverage_ratio=coverage_ratio,
        retrieval_path=retrieval_path,
        complexity_signals=tuple(signals),
    )


def run_directed_typed_propagation(
    graph: ScopePropagationGraph,
    *,
    seed_ku_ids: Sequence[str],
    seed_version_ids: set[str] | frozenset[str],
    allowed_edge_types: set[str] | frozenset[str] | None = None,
    blocked_edge_types: set[str] | frozenset[str] | None = None,
    allowed_partitions: set[str] | frozenset[str],
    as_of: datetime | None = None,
    direction: str = "out",
    max_hops: int = 3,
    max_visited: int = 64,
    limit: int = 10,
    seed_scores: Mapping[str, float] | None = None,
) -> list[PropagatedCandidate]:
    """Modes 1 & 2: Directed constrained BFS with strict inline ACL & temporal `as_of` guards."""
    if not graph.directed.has_edges or not seed_ku_ids or not allowed_partitions or max_hops < 1:
        return []
    as_of_ts = _to_utc_ts(as_of, default=datetime.now(UTC).timestamp())
    norm_edge_types = {e.upper() for e in allowed_edge_types} if allowed_edge_types else None
    norm_blocked_types = {e.upper() for e in blocked_edge_types} if blocked_edge_types else None

    best_score: dict[int, float] = {}
    best_trace: dict[int, tuple[str, ...]] = {}
    best_role: dict[int, str] = {}
    queue: deque[tuple[int, int, float, tuple[str, ...]]] = deque()
    visited_count = 0

    for sid in seed_ku_ids:
        s_idx = graph.ku_idx.get(sid)
        if s_idx is None or graph.ku_part[s_idx] not in allowed_partitions:
            continue
        init_score = float(seed_scores.get(sid, 1.0)) if seed_scores else 1.0
        if init_score > best_score.get(s_idx, -1.0):
            best_score[s_idx] = init_score
            queue.append((s_idx, 0, init_score, ()))

    def _node_label(idx: int) -> str:
        sp = graph.ku_section_path[idx].strip()
        return sp if sp else graph.ku_ids[idx]

    while queue and visited_count < max_visited:
        cur_idx, depth, cur_score, path_trace = queue.popleft()
        if depth >= max_hops:
            continue
        visited_count += 1
        adj_groups: list[tuple[str, tuple[tuple[int, str, float, float, float, float, str], ...]]] = []
        if direction in ("out", "both"):
            adj_groups.append(("out", graph.directed.out_adj[cur_idx]))
        if direction in ("in", "both"):
            adj_groups.append(("in", graph.directed.in_adj[cur_idx]))

        src_lbl = _node_label(cur_idx)
        for dir_tag, adj in adj_groups:
            for nxt_idx, edge_type, weight, vf_ts, vt_ts, _occ_ts, edge_lbl in adj:
                if norm_edge_types is not None and edge_type not in norm_edge_types:
                    continue
                if norm_blocked_types is not None and edge_type in norm_blocked_types:
                    continue
                # Tầng 0 Inline Temporal Guard
                if not (vf_ts <= as_of_ts < vt_ts):
                    continue
                # Tầng 0 Inline ACL Guard: NEVER traverse into or through a forbidden partition!
                if graph.ku_part[nxt_idx] not in allowed_partitions:
                    continue
                nxt_score = cur_score * weight * 0.88
                if nxt_score <= best_score.get(nxt_idx, 0.0):
                    continue
                tgt_lbl = _node_label(nxt_idx)
                arrow = f"--{edge_type}-->" if dir_tag == "out" else f"<--{edge_type}--"
                step_str = edge_lbl if edge_lbl else f"{src_lbl} {arrow} {tgt_lbl}"
                nxt_trace = (*path_trace, step_str)
                best_score[nxt_idx] = nxt_score
                best_trace[nxt_idx] = nxt_trace
                if edge_type in {"SUPERSEDES", "SUPERSEDED_BY", "CONTRADICTS"}:
                    best_role[nxt_idx] = "LINEAGE_SUPERSEDED"
                elif edge_type == "SAME_TASK":
                    best_role[nxt_idx] = "ENTITY_BRIDGE"
                elif dir_tag == "in" or edge_type in {"CAUSED_BY", "BLOCKED_BY"}:
                    best_role[nxt_idx] = "CAUSAL_UPSTREAM"
                else:
                    best_role[nxt_idx] = "IMPACT_DOWNSTREAM"
                queue.append((nxt_idx, depth + 1, nxt_score, nxt_trace))

    candidates: list[PropagatedCandidate] = []
    for idx, sc in best_score.items():
        if idx not in best_trace:
            continue
        if graph.ku_ver[idx] in seed_version_ids:
            continue
        if graph.ku_part[idx] not in allowed_partitions:
            continue
        candidates.append(
            PropagatedCandidate(
                ku_id=graph.ku_ids[idx],
                document_version_id=graph.ku_ver[idx],
                document_id=graph.ku_doc[idx],
                ordinal=graph.ku_ord[idx],
                score=round(sc, 6),
                channel="directed_typed",
                evidence_role=best_role.get(idx, "IMPACT_DOWNSTREAM"),
                propagation_trace=best_trace[idx][:3],
                is_strong_bridge=True,
            )
        )
    candidates.sort(key=lambda c: (-c.score, c.ku_id))
    return candidates[:limit]


def resolve_negative_authority_propagation(
    sections: Sequence[Any],
    *,
    superseded_units: Mapping[str, SupersededUnitInfo],
    temporal_mode: str = "current_effective",
) -> AuthorityResolutionResult:
    """Mode 3: Transitive winner resolution (`v1 <- v2 <- v3`) + active winner promotion."""
    promote_order: list[str] = []
    winner_info_by_id: dict[str, SupersededUnitInfo] = {}
    suppressed: set[str] = set()
    non_authoritative: set[str] = set()
    trace_by_winner: dict[str, list[str]] = defaultdict(list)

    if not sections or not superseded_units:
        return AuthorityResolutionResult(
            promote_winner_unit_ids=(),
            winner_info_by_unit_id={},
            suppressed_unit_ids=set(),
            non_authoritative_unit_ids=set(),
            trace_by_winner_unit_id={},
        )

    is_lineage = temporal_mode == "change_lineage"
    for sec in sections:
        uid = str(getattr(sec, "search_unit_id", None) or getattr(sec, "chunk_id", None) or "")
        if not uid or uid not in superseded_units:
            continue
        final_info = resolve_transitive_winner(uid, superseded_units)
        if final_info is None:
            continue
        winner_id = final_info.winner_unit_id
        if winner_id and winner_id != uid:
            if winner_id not in winner_info_by_id:
                promote_order.append(winner_id)
                winner_info_by_id[winner_id] = final_info
            heading = str(getattr(sec, "heading", "") or uid)
            trace_entry = f"SUPERSEDED_BY: {heading} -> {winner_id}"
            if trace_entry not in trace_by_winner[winner_id]:
                trace_by_winner[winner_id].append(trace_entry)
        if is_lineage:
            non_authoritative.add(uid)
        else:
            suppressed.add(uid)

    return AuthorityResolutionResult(
        promote_winner_unit_ids=tuple(promote_order),
        winner_info_by_unit_id=winner_info_by_id,
        suppressed_unit_ids=suppressed,
        non_authoritative_unit_ids=non_authoritative,
        trace_by_winner_unit_id={k: tuple(v[:3]) for k, v in trace_by_winner.items()},
    )


def _compute_uncovered_query_terms(
    graph: ScopePropagationGraph,
    seed_indices: Sequence[int],
    query: str,
) -> tuple[set[str], dict[str, float]]:
    if not query:
        return set(), {}
    q_tokens = set(tokenize_content_terms(query, filter_stopwords=True))
    if not q_tokens:
        return set(), {}
    seed_toks: set[str] = set()
    for s_idx in seed_indices:
        for tok, _cnt in graph.ku_sparse_terms[s_idx]:
            seed_toks.add(tok)
    uncovered = q_tokens - seed_toks
    oov_idf = math.log(1.0 + (graph.bm25_index.num_docs + 1.0)) if graph.bm25_index.num_docs > 0 else 2.0
    weights = {tok: float(graph.bm25_index.idf.get(tok, oov_idf)) for tok in uncovered}
    return uncovered, weights


def run_soft_bipartite_propagation(
    graph: ScopePropagationGraph,
    *,
    seed_ku_ids: Sequence[str],
    seed_version_ids: set[str] | frozenset[str],
    query: str = "",
    allowed_partitions: set[str] | frozenset[str],
    alpha: float = 0.45,
    epsilon: float = 5e-4,
    max_pushes: int = 2500,
    limit: int = 10,
    seed_scores: Mapping[str, float] | None = None,
    tier3_damping: float | None = None,
    tier4_damping: float | None = None,
    strict_strong_bridge: bool | None = None,
    strong_bridge_max_df: int | None = None,
    strong_bridge_min_distinct: int | None = None,
) -> list[PropagatedCandidate]:
    """Mode 5: CSR Andersen–Chung–Lang Forward Local Push PPR + PathRAG 2-Hop Resource-Allocation Flow."""
    bp = graph.bipartite
    if bp.num_passages == 0 or bp.num_entities == 0 or not seed_ku_ids or not allowed_partitions:
        return []

    seed_weights: dict[int, float] = {}
    for sid in seed_ku_ids:
        s_idx = graph.ku_idx.get(sid)
        if s_idx is None or graph.ku_part[s_idx] not in allowed_partitions:
            continue
        sc = max(0.05, float(seed_scores.get(sid, 1.0)) if seed_scores else 1.0)
        seed_weights[s_idx] = max(seed_weights.get(s_idx, 0.0), sc)
    if not seed_weights:
        return []

    query_norm = normalize_entity_label(query)
    num_p = bp.num_passages
    indptr = bp.indptr
    indices = bp.indices
    weights = bp.weights

    # 1. Build Query-Conditioned Novelty Reset vector (passages + novel Hop-1 bridge entities at 1.5x)
    reset_mass: dict[int, float] = {}
    for s_idx, w_s in seed_weights.items():
        reset_mass[s_idx] = reset_mass.get(s_idx, 0.0) + w_s
        start, end = int(indptr[s_idx]), int(indptr[s_idx + 1])
        for ptr in range(start, end):
            e_node = int(indices[ptr])
            if e_node < num_p:
                continue
            e_id = e_node - num_p
            e_norm = bp.entity_norms[e_id]
            novelty = 1.5 if (not query_norm or e_norm not in query_norm) else 0.9
            w_edge = float(weights[ptr])
            reset_mass[e_node] = reset_mass.get(e_node, 0.0) + (0.35 * w_s * novelty * min(3.0, w_edge))

    query_code_eids: list[int] = []
    total_seed_w = max(1.0, sum(seed_weights.values()))
    if query_norm:
        seen_q_codes: set[int] = set()
        for code in _COMPOSITE_CODE_RE.findall(query_norm):
            if not (any("a" <= ch <= "z" for ch in code) and any(ch.isdigit() for ch in code)):
                continue
            q_eid = bp.entity_norm_to_id.get(code)
            if q_eid is not None and q_eid not in seen_q_codes and int(bp.entity_doc_df[q_eid]) <= 8:
                seen_q_codes.add(q_eid)
                query_code_eids.append(q_eid)
                e_node = num_p + q_eid
                reset_mass[e_node] = reset_mass.get(e_node, 0.0) + (total_seed_w * 1.5 * float(bp.entity_idf[q_eid]))

    total_reset = sum(reset_mass.values())
    if total_reset <= 0.0:
        return []

    # 2. Andersen–Chung–Lang Forward Local Push PPR (strictly enforcing inline ACL on passage nodes!)
    pi: dict[int, float] = {}
    residual: dict[int, float] = {u: val / total_reset for u, val in reset_mass.items()}
    queue: deque[int] = deque()
    in_queue: set[int] = set()
    for u, r_val in residual.items():
        if r_val >= epsilon:
            queue.append(u)
            in_queue.add(u)

    pushes = 0
    one_minus_alpha = 1.0 - alpha
    while queue and pushes < max_pushes:
        u = queue.popleft()
        in_queue.discard(u)
        r_u = residual.get(u, 0.0)
        if r_u < epsilon:
            continue
        pushes += 1
        pi[u] = pi.get(u, 0.0) + alpha * r_u
        residual[u] = 0.0

        start, end = int(indptr[u]), int(indptr[u + 1])
        if start >= end:
            continue
        # Compute ACL-visible outgoing weight sum so forbidden passages never receive or leak mass.
        allowed_w_sum = 0.0
        for ptr in range(start, end):
            v = int(indices[ptr])
            if v < num_p and graph.ku_part[v] not in allowed_partitions:
                continue
            allowed_w_sum += float(weights[ptr])
        if allowed_w_sum <= 0.0:
            continue

        push_mass = one_minus_alpha * r_u
        inv_w_sum = 1.0 / allowed_w_sum
        for ptr in range(start, end):
            v = int(indices[ptr])
            if v < num_p and graph.ku_part[v] not in allowed_partitions:
                continue
            delta = push_mass * float(weights[ptr]) * inv_w_sum
            new_r = residual.get(v, 0.0) + delta
            residual[v] = new_r
            if new_r >= epsilon and v not in in_queue:
                queue.append(v)
                in_queue.add(v)

    # 3. PathRAG 2-Hop Resource-Allocation Flow (exact bridges + Soft-Alias bridges with explicit traces)
    flow_scores: dict[int, float] = defaultdict(float)
    bridge_traces: dict[int, dict[str, float]] = defaultdict(dict)
    strong_bridge_passages: set[int] = set()
    low_df_bridge_entities: dict[int, set[int]] = defaultdict(set)
    query_code_bridge_passages: set[int] = set()
    use_strict_strong = (
        _get_setting_bool("search_propagation_soft_bipartite_strict_strong_bridge", True)
        if strict_strong_bridge is None
        else bool(strict_strong_bridge)
    )
    max_strong_df = max(
        1,
        (
            _get_setting_int("search_propagation_soft_bipartite_strong_bridge_max_df", 4)
            if strong_bridge_max_df is None
            else int(strong_bridge_max_df)
        ),
    )
    min_strong_bridges = max(
        1,
        (
            _get_setting_int("search_propagation_soft_bipartite_strong_bridge_min_distinct", 2)
            if strong_bridge_min_distinct is None
            else int(strong_bridge_min_distinct)
        ),
    )
    doc_df = bp.entity_doc_df

    for s_idx, w_s in seed_weights.items():
        s_start, s_end = int(indptr[s_idx]), int(indptr[s_idx + 1])
        for ptr in range(s_start, s_end):
            e_node = int(indices[ptr])
            if e_node < num_p:
                continue
            e_id = e_node - num_p
            e_norm = bp.entity_norms[e_id]
            e_name = bp.entity_names[e_id]
            novelty = 1.5 if (not query_norm or e_norm not in query_norm) else 0.85
            w_se = float(weights[ptr])
            inv_df = 1.0 / (max(1, int(doc_df[e_id])) ** 0.85)

            # 3a. Exact entity bridge: s -> e -> t
            e_start, e_end = int(indptr[e_node]), int(indptr[e_node + 1])
            for e_ptr in range(e_start, e_end):
                t_idx = int(indices[e_ptr])
                if t_idx >= num_p:
                    continue
                if graph.ku_ver[t_idx] in seed_version_ids or graph.ku_part[t_idx] not in allowed_partitions:
                    continue
                f_val = w_s * novelty * w_se * inv_df
                flow_scores[t_idx] += f_val
                trace_key = f"entity_bridge: {e_name}"
                if f_val > bridge_traces[t_idx].get(trace_key, 0.0):
                    bridge_traces[t_idx][trace_key] = f_val
                if int(doc_df[e_id]) <= max_strong_df and novelty >= 1.4:
                    low_df_bridge_entities[t_idx].add(e_id)
                if int(doc_df[e_id]) <= 5 and novelty >= 1.4:
                    strong_bridge_passages.add(t_idx)

            # 3b. Soft-Alias bridge: s -> e1 ≈ e2 -> t
            for alias_id, sim in bp.alias_pairs.get(e_id, ()):
                alias_node = num_p + alias_id
                alias_name = bp.entity_names[alias_id]
                inv_df_alias = 1.0 / (max(1, int(doc_df[alias_id])) ** 0.85)
                a_start, a_end = int(indptr[alias_node]), int(indptr[alias_node + 1])
                for a_ptr in range(a_start, a_end):
                    t_idx = int(indices[a_ptr])
                    if t_idx >= num_p:
                        continue
                    if graph.ku_ver[t_idx] in seed_version_ids or graph.ku_part[t_idx] not in allowed_partitions:
                        continue
                    f_val = w_s * novelty * w_se * sim * 0.92 * min(inv_df, inv_df_alias)
                    flow_scores[t_idx] += f_val
                    trace_key = f"entity_alias: {e_name} ≈ {alias_name}"
                    if f_val > bridge_traces[t_idx].get(trace_key, 0.0):
                        bridge_traces[t_idx][trace_key] = f_val
                    if min(int(doc_df[e_id]), int(doc_df[alias_id])) <= max_strong_df and sim >= 0.85:
                        low_df_bridge_entities[t_idx].add(e_id)
                    strong_bridge_passages.add(t_idx)

    # 3c. Direct query-named alphanumeric composite code anchors (e.g. DOC-NVLEV-DB-002, CR-2026-08)
    for q_eid in query_code_eids:
        e_node = num_p + q_eid
        e_name = bp.entity_names[q_eid]
        inv_df = 1.0 / (max(1, int(doc_df[q_eid])) ** 0.85)
        e_start, e_end = int(indptr[e_node]), int(indptr[e_node + 1])
        for e_ptr in range(e_start, e_end):
            t_idx = int(indices[e_ptr])
            if t_idx >= num_p:
                continue
            if graph.ku_ver[t_idx] in seed_version_ids or graph.ku_part[t_idx] not in allowed_partitions:
                continue
            f_val = total_seed_w * 2.0 * float(bp.entity_idf[q_eid]) * inv_df
            flow_scores[t_idx] += f_val
            trace_key = f"entity_bridge: {e_name}"
            if f_val > bridge_traces[t_idx].get(trace_key, 0.0):
                bridge_traces[t_idx][trace_key] = f_val
            strong_bridge_passages.add(t_idx)
            query_code_bridge_passages.add(t_idx)

    # 4. Strictly filter SAME-DOCUMENT BEFORE normalization!
    cross_ppr: dict[int, float] = {
        p_idx: val
        for p_idx, val in pi.items()
        if p_idx < num_p
        and val > 0.0
        and graph.ku_ver[p_idx] not in seed_version_ids
        and graph.ku_part[p_idx] in allowed_partitions
    }
    cross_flow: dict[int, float] = {
        p_idx: val
        for p_idx, val in flow_scores.items()
        if val > 0.0
        and graph.ku_ver[p_idx] not in seed_version_ids
        and graph.ku_part[p_idx] in allowed_partitions
    }
    all_p_indices = set(cross_ppr) | set(cross_flow)
    if not all_p_indices:
        return []

    max_ppr = max(cross_ppr.values(), default=1.0) or 1.0
    max_flow = max(cross_flow.values(), default=1.0) or 1.0

    # 5. Query-Residual modulation (boosts candidates matching uncovered query terms like "poker", "2015")
    uncovered_terms, uncovered_idf = _compute_uncovered_query_terms(graph, list(seed_weights), query)
    total_uncovered_idf = sum(uncovered_idf.values())

    candidates: list[PropagatedCandidate] = []
    for p_idx in all_p_indices:
        ppr_norm = cross_ppr.get(p_idx, 0.0) / max_ppr if cross_ppr else 0.0
        flow_norm = cross_flow.get(p_idx, 0.0) / max_flow if cross_flow else 0.0
        base_score = 0.50 * ppr_norm + 0.50 * flow_norm
        if base_score <= 0.0:
            continue

        residual_mod = 1.0
        if uncovered_terms and total_uncovered_idf > 0.0:
            p_vocab = {tok for tok, _cnt in graph.ku_sparse_terms[p_idx]}
            matched_idf = sum(uncovered_idf[t] for t in uncovered_terms if t in p_vocab)
            residual_mod = 1.0 + 1.5 * (matched_idf / total_uncovered_idf)

        p_auth = graph.ku_authority[p_idx]
        auth_damp = authority_tier_damping(
            p_auth,
            tier3_damping=tier3_damping,
            tier4_damping=tier4_damping,
        )
        final_score = base_score * residual_mod * auth_damp
        if use_strict_strong:
            is_strong = (
                p_auth <= 3
                and (
                    p_idx in query_code_bridge_passages
                    or len(low_df_bridge_entities.get(p_idx, ())) >= min_strong_bridges
                )
            )
        else:
            is_strong = p_idx in strong_bridge_passages or final_score >= 0.85
        raw_traces = bridge_traces.get(p_idx)
        if raw_traces:
            ordered_traces = tuple(
                k for k, _v in sorted(raw_traces.items(), key=lambda x: (-x[1], x[0]))[:2]
            )
        else:
            ordered_traces = ("bipartite_ppr_bridge",)
        candidates.append(
            PropagatedCandidate(
                ku_id=graph.ku_ids[p_idx],
                document_version_id=graph.ku_ver[p_idx],
                document_id=graph.ku_doc[p_idx],
                ordinal=graph.ku_ord[p_idx],
                score=round(final_score, 6),
                channel="soft_bipartite",
                evidence_role="ENTITY_BRIDGE",
                propagation_trace=ordered_traces,
                is_strong_bridge=is_strong,
            )
        )

    candidates.sort(key=lambda c: (-c.score, c.ku_id))
    return candidates[:limit]


def run_bm25_residual_propagation(
    graph: ScopePropagationGraph,
    *,
    seed_ku_ids: Sequence[str],
    seed_version_ids: set[str] | frozenset[str],
    query: str,
    uncovered_terms: Sequence[str] | None = None,
    allowed_partitions: set[str] | frozenset[str],
    ood_min_score: float = 0.22,
    limit: int = 8,
) -> list[PropagatedCandidate]:
    """Mode 6A: Zero-API In-Memory BM25 Residual Bridge with strict OOD/Abstention floor."""
    bm25 = graph.bm25_index
    if bm25.num_docs == 0 or not allowed_partitions or not query.strip():
        return []

    q_terms = (
        list(dict.fromkeys(t.lower() for t in uncovered_terms if t and t.lower() not in _PROPAGATION_STOPWORDS))
        if uncovered_terms is not None
        else list(dict.fromkeys(tokenize_content_terms(query, filter_stopwords=True)))
    )
    if not q_terms:
        return []

    # Collect top-16 rare novel Hop-1 seed tokens (not in query) as secondary contextual reinforcement.
    q_all_set = set(tokenize_content_terms(query, filter_stopwords=True))
    seed_novel_weights: dict[str, float] = {}
    for sid in seed_ku_ids:
        s_idx = graph.ku_idx.get(sid)
        if s_idx is None or graph.ku_part[s_idx] not in allowed_partitions:
            continue
        for tok, freq in graph.ku_sparse_terms[s_idx]:
            if tok in _PROPAGATION_STOPWORDS or tok in q_all_set or len(tok) < 3:
                continue
            idf_val = bm25.idf.get(tok, 0.0)
            if idf_val <= 0.4:
                continue
            score_tok = idf_val * math.log1p(freq)
            if score_tok > seed_novel_weights.get(tok, 0.0):
                seed_novel_weights[tok] = score_tok
    top_novel = sorted(seed_novel_weights.items(), key=lambda x: (-x[1], x[0]))[:16]

    k1 = 1.2
    b = 0.75
    avg_len = bm25.avg_len
    doc_lens = bm25.doc_lens
    oov_idf = math.log(1.0 + (bm25.num_docs + 1.0))

    # Theoretical max single-passage BM25 score for the uncovered query terms (used for OOD normalization)
    q_max_possible = 0.0
    for tok in q_terms:
        idf_val = bm25.idf.get(tok, oov_idf)
        q_max_possible += idf_val * (k1 + 1.0)
    if q_max_possible <= 0.0:
        return []

    q_scores: dict[int, float] = defaultdict(float)
    q_matched_terms: dict[int, list[str]] = defaultdict(list)
    novel_scores: dict[int, float] = defaultdict(float)

    for tok in q_terms:
        plist = bm25.postings.get(tok)
        if not plist:
            continue
        idf_val = bm25.idf[tok]
        for p_idx, tf in plist:
            if graph.ku_ver[p_idx] in seed_version_ids or graph.ku_part[p_idx] not in allowed_partitions:
                continue
            dl = float(doc_lens[p_idx])
            denom = tf + k1 * (1.0 - b + b * (dl / avg_len))
            q_scores[p_idx] += idf_val * ((tf * (k1 + 1.0)) / denom)
            q_matched_terms[p_idx].append(tok)

    # Strict OOD / Abstention Guard: ONLY passages matching >= 1 uncovered query term can even be considered!
    if not q_scores:
        return []

    # Add Hop-1 novel token reinforcement strictly for passages that already matched uncovered query terms.
    for tok, _w in top_novel:
        plist = bm25.postings.get(tok)
        if not plist:
            continue
        idf_val = bm25.idf[tok]
        for p_idx, tf in plist:
            if p_idx not in q_scores:
                continue
            dl = float(doc_lens[p_idx])
            denom = tf + k1 * (1.0 - b + b * (dl / avg_len))
            novel_scores[p_idx] += idf_val * ((tf * (k1 + 1.0)) / denom)

    candidates: list[PropagatedCandidate] = []
    for p_idx, q_sc in q_scores.items():
        matched = q_matched_terms[p_idx]
        q_norm_cov = q_sc / q_max_possible
        # OOD floor: require meaningful lexical grounding in uncovered query terms.
        min_req = ood_min_score if len(matched) == 1 else (ood_min_score * 0.55)
        if q_norm_cov < min_req:
            continue
        combined = 2.0 * q_sc + 0.8 * novel_scores.get(p_idx, 0.0)
        trace = (f"bm25_residual: {', '.join(matched[:4])}",)
        candidates.append(
            PropagatedCandidate(
                ku_id=graph.ku_ids[p_idx],
                document_version_id=graph.ku_ver[p_idx],
                document_id=graph.ku_doc[p_idx],
                ordinal=graph.ku_ord[p_idx],
                score=round(combined, 6),
                channel="bm25_residual",
                evidence_role="RESIDUAL_BRIDGE",
                propagation_trace=trace,
                is_strong_bridge=(len(matched) >= 3 and q_norm_cov >= ood_min_score),
            )
        )

    candidates.sort(key=lambda c: (-c.score, c.ku_id))
    return candidates[:limit]


def fuse_propagated_channels(
    channel_results: Mapping[str, Sequence[PropagatedCandidate]],
    *,
    seed_version_ids: set[str] | frozenset[str],
    channel_weights: Mapping[str, float] | None = None,
    rrf_k: int = 10,
    limit: int = 12,
) -> list[PropagatedCandidate]:
    """Weighted Cross-Channel RRF strictly filtering same-doc BEFORE ranking and normalization."""
    weights = channel_weights if channel_weights is not None else resolve_channel_weights()
    rrf_scores: dict[str, float] = defaultdict(float)
    best_meta: dict[str, PropagatedCandidate] = {}
    traces_by_ku: dict[str, list[str]] = defaultdict(list)
    channels_hit: dict[str, set[str]] = defaultdict(set)
    strong_flags: dict[str, bool] = defaultdict(bool)

    for ch_name, raw_cands in channel_results.items():
        ch_w = float(weights.get(ch_name, 0.8))
        if ch_w <= 0.0 or not raw_cands:
            continue
        # Strictly filter out same-doc candidates BEFORE computing ranks!
        filtered = [c for c in raw_cands if c.document_version_id not in seed_version_ids]
        filtered.sort(key=lambda c: (-c.score, c.ku_id))
        seen_in_ch: set[str] = set()
        rank = 0
        for cand in filtered:
            if cand.ku_id in seen_in_ch:
                continue
            seen_in_ch.add(cand.ku_id)
            rank += 1
            rrf_scores[cand.ku_id] += ch_w / (rrf_k + rank)
            channels_hit[cand.ku_id].add(ch_name)
            if cand.is_strong_bridge:
                strong_flags[cand.ku_id] = True
            for tr in cand.propagation_trace:
                if tr and tr not in traces_by_ku[cand.ku_id]:
                    traces_by_ku[cand.ku_id].append(tr)
            prev = best_meta.get(cand.ku_id)
            if prev is None or _ROLE_PRIORITY.get(cand.evidence_role, 0) > _ROLE_PRIORITY.get(prev.evidence_role, 0):
                best_meta[cand.ku_id] = cand

    if not rrf_scores:
        return []

    max_rrf = max(rrf_scores.values()) or 1.0
    fused: list[PropagatedCandidate] = []
    for ku_id, raw_rrf in rrf_scores.items():
        meta = best_meta[ku_id]
        norm_score = raw_rrf / max_rrf
        is_strong = bool(strong_flags[ku_id] or len(channels_hit[ku_id]) >= 2)
        fused.append(
            PropagatedCandidate(
                ku_id=ku_id,
                document_version_id=meta.document_version_id,
                document_id=meta.document_id,
                ordinal=meta.ordinal,
                score=round(norm_score, 6),
                channel="+".join(sorted(channels_hit[ku_id])),
                evidence_role=meta.evidence_role,
                propagation_trace=tuple(traces_by_ku[ku_id][:3]),
                is_strong_bridge=is_strong,
            )
        )
    fused.sort(key=lambda c: (-c.score, -int(c.is_strong_bridge), c.ku_id))
    return fused[:limit]


__all__ = [
    "AuthorityResolutionResult",
    "CSRWeightedGraph",
    "CoverageGapAssessment",
    "DirectedTypedGraph",
    "InMemoryBM25Index",
    "PropagatedCandidate",
    "PropagationKU",
    "ScopePropagationGraph",
    "TypedEdgeRecord",
    "assess_coverage_gap",
    "authority_tier_damping",
    "build_scope_propagation_graph",
    "extract_unconditional_heading_anchors",
    "fuse_propagated_channels",
    "normalize_entity_label",
    "resolve_channel_weights",
    "resolve_negative_authority_propagation",
    "run_bm25_residual_propagation",
    "run_directed_typed_propagation",
    "run_soft_bipartite_propagation",
    "tokenize_content_terms",
]
