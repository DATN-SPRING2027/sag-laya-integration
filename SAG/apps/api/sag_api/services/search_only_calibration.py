"""Calibrated relevance filtering and honest empty-result detection for search-only retrieval.

Used exclusively by `POST /api/v1/search` when `answer_mode == "none"` (Wave 4 G06 Knowledge
Search and shared search-only evidence retrieval). Does NOT alter `answer_mode == "grounded"`
AI Chat synthesis, does NOT weaken ACL / eligibility / live revocation guards, and NEVER uses
any LLM generation call.

Design principles (calibrated on dev split only; zero hardcoded corpus terms):
1. Suppress zero-evidence sibling padding (`raw_dense_score is None` with no anchor/lexical support).
2. Require every Stage-1 candidate to pass at least one calibrated channel:
   - Strong semantic alignment (`raw_dense_score >= dense_strong_floor`, with a cross-lingual
     Vietnamese/English floor when query and passage languages differ).
   - Explicit technical anchor match (quoted phrase, code/header/identifier, path, version).
   - Joint moderate semantic + distinguishing IDF-weighted lexical coverage (rejects single
     generic-word collisions and out-of-domain queries whose core subject terms have df == 0).
3. Gate graph propagation bridges (`ENTITY_BRIDGE`, `RESIDUAL_BRIDGE`, `AUTHORITY_OVERRIDE`):
   - Zero bridges admitted when no Stage-1 seed passes (prevents inventing results on OOD queries).
   - Preserve `AUTHORITY_OVERRIDE` and typed/artifact bridges (bounded) for genuine multi-hop recall.
   - Require lexical alignment on `RESIDUAL_BRIDGE` and multi-hop signal on `ENTITY_BRIDGE`.
4. Adaptive `< Top-K` relative gap trimming ONLY on weak marginal tail items (never drops an
   independently strong semantic or anchor-matched candidate, protecting ACL-filtered recall).
5. Honest empty detection: when zero candidates clear the calibrated bar, return `[]` cleanly so
   upstream BFF returns uniform `NO_EVIDENCE` / `NO_AUTHORIZED_EVIDENCE` (zero existence oracle).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from sag_api.core.config import settings
from sag_api.sag import RetrievedSection
from sag_api.services.query_analysis import analyze_query
from sag_api.services.retrieval_service import (
    _LEXICAL_STOPWORDS,
    _extract_ascii_roots,
    _lexical_relevance,
    _normalize_query_term,
    _normalize_spaced_lexical_text,
    _term_matches_text,
)

# Domain-neutral English & Vietnamese function words supplementing COMMON_STOPWORDS so
# content-term coverage measures substantive topic overlap rather than prepositions/pronouns.
_CALIBRATION_EXTRA_STOPWORDS = frozenset(
    {
        # English function / interrogative / auxiliary words
        "per",
        "we",
        "us",
        "our",
        "your",
        "my",
        "its",
        "their",
        "them",
        "they",
        "you",
        "me",
        "any",
        "all",
        "some",
        "each",
        "every",
        "both",
        "few",
        "more",
        "most",
        "other",
        "how",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "does",
        "do",
        "did",
        "done",
        "doing",
        "can",
        "could",
        "should",
        "would",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "have",
        "has",
        "had",
        "having",
        "from",
        "into",
        "onto",
        "about",
        "over",
        "under",
        "between",
        "through",
        "during",
        "before",
        "after",
        "with",
        "without",
        "within",
        "than",
        "then",
        "that",
        "this",
        "these",
        "those",
        "there",
        "here",
        "also",
        "just",
        "only",
        "very",
        "much",
        "many",
        "such",
        "own",
        "same",
        "so",
        "too",
        "if",
        "whether",
        "unless",
        "until",
        "while",
        "whereas",
        "although",
        "though",
        "because",
        "since",
        "and",
        "or",
        "but",
        "not",
        "nor",
        "yet",
        "for",
        "as",
        "happen",
        "happens",
        "happened",
        # Vietnamese function / interrogative words
        "của",
        "và",
        "là",
        "có",
        "cho",
        "với",
        "trong",
        "khi",
        "được",
        "bị",
        "các",
        "những",
        "một",
        "này",
        "đó",
        "như",
        "thế",
        "nào",
        "sao",
        "tại",
        "từ",
        "đến",
        "về",
        "theo",
        "hay",
        "hoặc",
        "nhưng",
        "mà",
        "để",
        "đã",
        "đang",
        "sẽ",
        "không",
        "chưa",
        "bao",
        "nhiêu",
        "lâu",
        "gì",
        "ai",
        "đâu",
        "ở",
        "cách",
        "làm",
        "bằng",
        "nhiều",
        "ít",
        "rất",
        "hơn",
    }
)
_ALL_STOPWORDS = _LEXICAL_STOPWORDS | _CALIBRATION_EXTRA_STOPWORDS

_VI_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]",
    re.IGNORECASE,
)

# High-specificity technical anchors: HTTP headers (Idempotency-Key, X-CSRF-Token),
# acronyms/standards/ticket codes (PCI-DSS, ADR-007, SHA-256), snake_case/UPPER_SNAKE,
# camelCase, alphanumeric IDs (v2.4.0, R01, T06), and dotted version/formatted numbers.
_TECHNICAL_ANCHOR_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:"
    r"[A-Z][a-z]+(?:-[A-Z][a-zA-Z0-9]*)+"
    r"|[A-Z]{1,4}(?:-[A-Za-z0-9]+){1,}"
    r"|[A-Za-z]+(?:_[A-Za-z0-9]+)+"
    r"|[a-z]+[A-Z][A-Za-z0-9]*"
    r"|[A-Za-z]+\d+[A-Za-z0-9._-]*"
    r"|\d+(?:\.\d+){1,}"
    r")(?![A-Za-z0-9_.-])"
)

_DEFAULT_DENSE_STRONG_FLOOR = 0.525
_DEFAULT_CROSS_LINGUAL_DENSE_FLOOR = 0.49
_DEFAULT_PARAPHRASE_DENSE_FLOOR = 0.465
_DEFAULT_PARAPHRASE_MARGIN = 0.03
_DEFAULT_PARAPHRASE_SOLO_PEAK_FLOOR = 0.48
_DEFAULT_PARAPHRASE_SOLO_PEAK_MARGIN = 0.08
_DEFAULT_PARAPHRASE_SHARP_LEXICAL_FLOOR = 0.44
_DEFAULT_DENSE_MODERATE_FLOOR = 0.36
_DEFAULT_MIN_IDF_COVERAGE = 0.36
_DEFAULT_RELATIVE_DENSE_RATIO = 0.80
_DEFAULT_RELATIVE_SCORE_RATIO = 0.78

# Generic interrogative / conceptual paraphrase cues (EN & VI) that signal natural-language
# paraphrasing where verbatim spec terms may be substituted by everyday synonyms.
_PARAPHRASE_CUE_RE = re.compile(
    r"^(?:"
    r"how|what|when|where|why|which|who|can|could|should|would|do|does|did|is|are|explain|describe"
    r"|làm\s+sao|như\s+thế\s+nào|thế\s+nào|khi\s+nào|bao\s+lâu|tại\s+sao|vì\s+sao|quy\s+định|cách"
    r")\b",
    re.IGNORECASE,
)

# Common sentence-initial English words that are NOT named technical entities/products.
_SENTENCE_STARTER_NON_ENTITIES = frozenset(
    {
        "how",
        "what",
        "when",
        "where",
        "why",
        "which",
        "who",
        "can",
        "could",
        "should",
        "would",
        "will",
        "do",
        "does",
        "did",
        "is",
        "are",
        "was",
        "were",
        "the",
        "a",
        "an",
        "in",
        "on",
        "for",
        "to",
        "of",
        "with",
        "by",
        "from",
        "about",
        "please",
        "list",
        "show",
        "find",
        "explain",
        "describe",
        "compare",
        "summarize",
        "check",
        "verify",
        "rules",
        "policy",
        "steps",
        "process",
    }
)

# Capitalized / mixed-case / acronym named entity token (e.g. GraphQL, Kafka, DynamoDB, iOS, AWS).
_NAMED_ENTITY_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:"
    r"[A-Za-z]*[A-Z][a-z]+[A-Z][A-Za-z0-9]*"
    r"|[a-z]+[A-Z][A-Za-z0-9]*"
    r"|[A-Z]{2,}[0-9A-Za-z-]*"
    r"|[A-Z][a-z]{2,}"
    r")(?![A-Za-z0-9_.-])"
)

# Lower-authority operational source kinds that BE may strip post-retrieval via stricter
# author/leader ACL or source-type filters; they must never shadow-prune canonical project docs.
_RESTRICTED_SOURCE_KINDS = frozenset({"work_report", "work_note", "meeting_note"})


def _is_restricted_visibility_section(sec: RetrievedSection) -> bool:
    kind = str(sec.source_kind or "").strip().lower()
    if kind in _RESTRICTED_SOURCE_KINDS:
        return True
    tier = sec.authority_tier
    return isinstance(tier, int) and not isinstance(tier, bool) and tier >= 3


@dataclass(frozen=True, slots=True)
class SearchOnlyCalibrationResult:
    sections: list[RetrievedSection]
    input_count: int
    kept_count: int
    dropped_count: int
    bypassed: bool
    empty_reason: str | None


def _has_vi_diacritics(text: str) -> bool:
    return bool(_VI_DIACRITIC_RE.search(text or ""))


def _extract_named_entity_terms(query: str) -> frozenset[str]:
    """Extract capitalized/mixed-case technical product or acronym tokens from a query."""
    entities: set[str] = set()
    stripped = (query or "").strip()
    if not stripped:
        return frozenset()
    for match in _NAMED_ENTITY_TOKEN_RE.finditer(stripped):
        tok = match.group(0)
        lowered = tok.lower()
        if lowered in _ALL_STOPWORDS:
            continue
        is_plain_title_at_start = (
            match.start() == 0
            and tok[0].isupper()
            and tok[1:].islower()
            and "-" not in tok
        )
        if is_plain_title_at_start and (
            lowered in _SENTENCE_STARTER_NON_ENTITIES
            or lowered.endswith(("ing", "ed", "ly"))
        ):
            continue
        norm = _normalize_query_term(tok)
        if norm and norm not in _ALL_STOPWORDS:
            entities.add(norm)
    return frozenset(entities)


def _extract_technical_anchors(query: str, analysis: Any) -> frozenset[str]:
    anchors: set[str] = set()
    for term in (
        *analysis.features.exact_terms,
        *analysis.features.identifier_terms,
        *analysis.features.path_terms,
    ):
        norm = _normalize_query_term(term)
        if norm:
            anchors.add(norm)
    for match in _TECHNICAL_ANCHOR_RE.finditer(query or ""):
        norm = _normalize_query_term(match.group(0))
        if norm and norm not in _ALL_STOPWORDS:
            anchors.add(norm)
    return frozenset(anchors)


def _is_multi_hop_plan(query_strategy_plan: Any | None) -> bool:
    if query_strategy_plan is None:
        return False
    primary = getattr(query_strategy_plan, "primary_strategy", None)
    primary_val = getattr(primary, "value", primary)
    if str(primary_val or "").upper() == "MULTI_HOP":
        return True
    if bool(getattr(query_strategy_plan, "multi_hop_eligible", False)):
        return True
    reason_codes = getattr(query_strategy_plan, "reason_codes", None) or ()
    return "MULTI_HOP_CANDIDATE" in reason_codes


def calibrate_search_only_sections(
    query: str,
    sections: list[RetrievedSection],
    *,
    query_strategy_plan: Any | None = None,
    retrieval_stats: dict[str, Any] | None = None,
    dense_strong_floor: float = _DEFAULT_DENSE_STRONG_FLOOR,
    cross_lingual_dense_floor: float = _DEFAULT_CROSS_LINGUAL_DENSE_FLOOR,
    dense_moderate_floor: float = _DEFAULT_DENSE_MODERATE_FLOOR,
    min_idf_coverage: float = _DEFAULT_MIN_IDF_COVERAGE,
) -> SearchOnlyCalibrationResult:
    """Filter low-relevance distractors, zero-evidence siblings, and OOD noise in search-only mode.

    When called on synthetic/mocked retrieval outcomes that carry neither `raw_dense_score`,
    `evidence_role`, nor real retrieval engine stats (`selection_method`/`routing`), calibration
    bypasses cleanly so unit tests mocking `retrieve_search_unit_sections` remain backward-compatible.
    """
    if not sections:
        return SearchOnlyCalibrationResult(
            sections=[],
            input_count=0,
            kept_count=0,
            dropped_count=0,
            bypassed=False,
            empty_reason="no_candidates",
        )

    has_dense_or_bridge_signals = any(
        section.raw_dense_score is not None or bool(section.evidence_role)
        for section in sections
    )
    has_engine_stats = bool(
        retrieval_stats
        and (
            "selection_method" in retrieval_stats
            or "routing" in retrieval_stats
            or "rerank" in retrieval_stats
        )
    )
    if not has_dense_or_bridge_signals and not has_engine_stats:
        return SearchOnlyCalibrationResult(
            sections=list(sections),
            input_count=len(sections),
            kept_count=len(sections),
            dropped_count=0,
            bypassed=True,
            empty_reason=None,
        )

    is_multi_hop = _is_multi_hop_plan(query_strategy_plan)
    analysis = analyze_query(
        query,
        segmentation_enabled=settings.search_chinese_segmentation_enabled,
    )
    raw_terms = [_normalize_query_term(t) for t in analysis.scoring_terms]
    raw_terms = [t for t in raw_terms if t]
    content_terms = [t for t in raw_terms if t not in _ALL_STOPWORDS and len(t) >= 2]
    if not content_terms:
        content_terms = raw_terms
    content_terms = list(dict.fromkeys(content_terms))
    tech_anchors = _extract_technical_anchors(query, analysis)
    query_is_vi = _has_vi_diacritics(query)

    # Precompute normalized text & document-level DF across the candidate pool (both overall and
    # canonical-only so a peer's restricted Tier-3 WORK_REPORT can never perturb DF/IDF weights
    # for canonical Tier-1/2 documents that remain visible after BE author/leader ACL filtering).
    sec_features: list[dict[str, Any]] = []
    doc_texts: dict[str, tuple[str, str, set[str]]] = {}
    canonical_doc_texts: dict[str, tuple[str, str, set[str]]] = {}
    for sec in sections:
        contextual = " ".join(
            part
            for part in (sec.document_name, sec.section_path, sec.heading, sec.content)
            if part
        )
        full_s = _normalize_spaced_lexical_text(contextual)
        full_c = full_s.replace(" ", "")
        full_r = _extract_ascii_roots(full_s)
        d_id = str(
            sec.document_id
            or sec.document_version_id
            or sec.document_name
            or sec.chunk_id
            or ""
        )
        prev_s, prev_c, prev_r = doc_texts.get(d_id, ("", "", set()))
        merged_s = f"{prev_s}{full_s[1:]}" if prev_s and full_s else (prev_s or full_s)
        prev_r.update(full_r)
        doc_texts[d_id] = (merged_s, f"{prev_c}{full_c}", prev_r)
        is_restricted = _is_restricted_visibility_section(sec)
        if not is_restricted:
            cprev_s, cprev_c, cprev_r = canonical_doc_texts.get(d_id, ("", "", set()))
            cmerged_s = f"{cprev_s}{full_s[1:]}" if cprev_s and full_s else (cprev_s or full_s)
            cprev_r.update(full_r)
            canonical_doc_texts[d_id] = (cmerged_s, f"{cprev_c}{full_c}", cprev_r)
        sec_features.append(
            {
                "sec": sec,
                "doc_id": d_id,
                "is_restricted": is_restricted,
                "full_s": full_s,
                "full_c": full_c,
                "full_r": full_r,
                "doc_is_vi": _has_vi_diacritics(contextual),
                "lex": _lexical_relevance(query, sec, analysis=analysis),
            }
        )

    def _compute_idf_stats(
        pool: dict[str, tuple[str, str, set[str]]],
    ) -> tuple[dict[str, float], dict[str, int], float, int]:
        n_pool = max(2, len(pool))
        frozen = {d: (s, c, frozenset(r)) for d, (s, c, r) in pool.items()}
        t_idf: dict[str, float] = {}
        t_df: dict[str, int] = {}
        for term in content_terms:
            df = sum(
                1
                for _d, (ds, dc, dr) in frozen.items()
                if _term_matches_text(term, ds, spaceless_text=dc, root_tokens=dr)
            )
            t_df[term] = df
            idf = math.log(1.0 + (n_pool - df + 1.0) / (df + 1.0)) + 1.0
            if term in tech_anchors:
                idf *= 1.65
            t_idf[term] = idf
        return t_idf, t_df, (sum(t_idf.values()) or 1.0), len(pool)

    doc_frozen = {d: (s, c, frozenset(r)) for d, (s, c, r) in doc_texts.items()}
    term_idf, term_df, total_idf, distinct_doc_count = _compute_idf_stats(doc_texts)
    if canonical_doc_texts:
        can_term_idf, can_term_df, can_total_idf, can_distinct_doc_count = _compute_idf_stats(
            canonical_doc_texts
        )
    else:
        can_term_idf, can_term_df, can_total_idf, can_distinct_doc_count = (
            term_idf,
            term_df,
            total_idf,
            distinct_doc_count,
        )

    # Detect named technical entities (e.g., GraphQL, Kafka, DynamoDB, iOS) completely absent
    # from the retrieved candidate pool so OOD tech-stack queries never pass via paraphrase peaking.
    named_entities = _extract_named_entity_terms(query)
    absent_named_entities = frozenset(
        ent
        for ent in named_entities
        if not any(
            _term_matches_text(ent, ds, spaceless_text=dc, root_tokens=dr)
            for _d, (ds, dc, dr) in doc_frozen.items()
        )
    )
    is_question_paraphrase = (
        bool(_PARAPHRASE_CUE_RE.search((query or "").strip()))
        and len(content_terms) >= 3
    )
    is_conceptual_paraphrase = is_question_paraphrase or (
        len(content_terms) >= 3 and not tech_anchors and not absent_named_entities
    )

    # Track per-document max raw dense score (overall and canonical-only so restricted Tier-3
    # artifacts subject to BE author/leader ACL never mask a canonical document's paraphrase peak).
    doc_max_rd: dict[str, float] = {}
    canonical_doc_max_rd: dict[str, float] = {}
    for feat in sec_features:
        sec_obj = feat["sec"]
        sec_rd = sec_obj.raw_dense_score
        if sec_rd is not None and math.isfinite(float(sec_rd)):
            val = float(sec_rd)
            d_id = feat["doc_id"]
            if d_id not in doc_max_rd or val > doc_max_rd[d_id]:
                doc_max_rd[d_id] = val
            if not _is_restricted_visibility_section(sec_obj):
                if d_id not in canonical_doc_max_rd or val > canonical_doc_max_rd[d_id]:
                    canonical_doc_max_rd[d_id] = val
    top_dense = max(doc_max_rd.values(), default=0.0)
    canonical_top_dense = max(canonical_doc_max_rd.values(), default=top_dense)
    distinct_dense_docs = len(doc_max_rd)
    distinct_canonical_dense_docs = len(canonical_doc_max_rd)

    # Evaluate every candidate on the calibrated channels.
    evaluated: list[dict[str, Any]] = []
    any_anchor_hit_in_pool = False
    n_terms = len(content_terms)
    for feat in sec_features:
        sec: RetrievedSection = feat["sec"]
        rd = (
            float(sec.raw_dense_score)
            if sec.raw_dense_score is not None and math.isfinite(float(sec.raw_dense_score))
            else None
        )
        role = str(sec.evidence_role or "")
        traces = tuple(str(tr) for tr in (sec.propagation_trace or ()))
        matched_terms = [
            term
            for term in content_terms
            if _term_matches_text(
                term,
                feat["full_s"],
                spaceless_text=feat["full_c"],
                root_tokens=feat["full_r"],
            )
        ]
        matched_anchors = [
            anchor
            for anchor in tech_anchors
            if _term_matches_text(
                anchor,
                feat["full_s"],
                spaceless_text=feat["full_c"],
                root_tokens=feat["full_r"],
            )
        ]
        if matched_anchors:
            any_anchor_hit_in_pool = True

        is_restricted = bool(feat["is_restricted"])
        eff_term_idf = term_idf if is_restricted else can_term_idf
        eff_total_idf = total_idf if is_restricted else can_total_idf
        eff_term_df = term_df if is_restricted else can_term_df
        eff_distinct_docs = distinct_doc_count if is_restricted else can_distinct_doc_count
        matched_idf = sum(eff_term_idf.get(term, 1.0) for term in matched_terms)
        idf_cov = matched_idf / eff_total_idf
        cross_lingual = query_is_vi != feat["doc_is_vi"]

        is_bridge = role in {"ENTITY_BRIDGE", "RESIDUAL_BRIDGE", "AUTHORITY_OVERRIDE"}
        # Zero-evidence sibling padding: no dense score, not a graph bridge, no anchor/lexical signal.
        is_sibling_pad = (
            rd is None
            and not is_bridge
            and not matched_anchors
            and feat["lex"] < 0.25
            and idf_cov < 0.45
        )

        # Channel 1: Strong semantic alignment (paraphrases & cross-lingual matches).
        eff_strong_floor = cross_lingual_dense_floor if cross_lingual else dense_strong_floor
        ch_strong_sem = rd is not None and rd >= eff_strong_floor

        # Channel 2: Explicit technical anchor match (codes, HTTP headers, identifiers, versions).
        ch_anchor = bool(matched_anchors) and (rd is None or rd >= 0.30 or not is_bridge)

        # Channel 3: Joint moderate semantic + distinguishing IDF-weighted lexical alignment.
        if n_terms <= 1:
            lex_aligned = len(matched_terms) == 1 and (rd is None or rd >= 0.28)
        elif n_terms == 2:
            lex_aligned = (
                len(matched_terms) == 2 and (rd is None or rd >= dense_moderate_floor)
            ) or (
                len(matched_terms) == 1
                and rd is not None
                and rd >= 0.50
                and idf_cov >= 0.50
            )
        else:
            lex_aligned = (
                len(matched_terms) >= 2
                and idf_cov >= min_idf_coverage
                and rd is not None
                and rd >= dense_moderate_floor
            ) or (
                len(matched_terms) >= max(2, math.ceil(0.60 * n_terms))
                and idf_cov >= 0.55
            )
        ch_joint = (not is_sibling_pad) and (not is_bridge) and lex_aligned

        # Channel 4: Conceptual natural-language paraphrase peak (recovers pure-EN paraphrases
        # in [0.465, 0.525) where synonym wording dilutes verbatim lexical overlap, while blocking
        # OOD queries that name an absent product/technology or have a flat dense profile).
        ch_paraphrase_peak = False
        if (
            is_conceptual_paraphrase
            and not absent_named_entities
            and not is_sibling_pad
            and not is_bridge
            and rd is not None
        ):
            ref_doc_max_rd = doc_max_rd if is_restricted else (canonical_doc_max_rd or doc_max_rd)
            ref_top_dense = top_dense if is_restricted else canonical_top_dense
            ref_distinct_docs = (
                distinct_dense_docs
                if is_restricted
                else (distinct_canonical_dense_docs or distinct_dense_docs)
            )
            other_doc_max_rd = max(
                (v for other_d, v in ref_doc_max_rd.items() if other_d != feat["doc_id"]),
                default=0.0,
            )
            margin_over_other_doc = rd - other_doc_max_rd
            solo_or_sharp_peak = rd >= _DEFAULT_PARAPHRASE_SOLO_PEAK_FLOOR and (
                ref_distinct_docs <= 1
                or margin_over_other_doc >= _DEFAULT_PARAPHRASE_SOLO_PEAK_MARGIN
            )
            has_specific_term_match = any(
                eff_term_df.get(term, eff_distinct_docs) < eff_distinct_docs
                or eff_distinct_docs <= 1
                for term in matched_terms
            )
            peak_floor = (
                _DEFAULT_PARAPHRASE_DENSE_FLOOR
                if is_question_paraphrase
                else _DEFAULT_PARAPHRASE_DENSE_FLOOR + 0.01
            )
            peak_margin = (
                _DEFAULT_PARAPHRASE_MARGIN
                if is_question_paraphrase
                else _DEFAULT_PARAPHRASE_MARGIN + 0.005
            )
            conceptual_top_peak = (
                rd >= peak_floor
                and rd >= ref_top_dense - 0.015
                and (
                    ref_distinct_docs <= 1
                    or margin_over_other_doc >= peak_margin
                )
                and has_specific_term_match
            )
            # S03: Sharp question-paraphrase peak with distinguishing lexical match: when a
            # natural-language question has no absent named entities or technical anchors,
            # matches a specific content term, and separates clearly (>= +0.08 cosine margin)
            # above every other distinct document in the candidate pool.
            sharp_lexical_question_peak = (
                is_question_paraphrase
                and not tech_anchors
                and rd >= _DEFAULT_PARAPHRASE_SHARP_LEXICAL_FLOOR
                and rd >= ref_top_dense - 0.015
                and margin_over_other_doc >= _DEFAULT_PARAPHRASE_SOLO_PEAK_MARGIN
                and bool(matched_terms)
            )
            ch_paraphrase_peak = (
                solo_or_sharp_peak
                or conceptual_top_peak
                or sharp_lexical_question_peak
            )

        is_stage1_pass = (
            (not is_sibling_pad)
            and (not is_bridge)
            and (ch_strong_sem or ch_anchor or ch_joint or ch_paraphrase_peak)
        )
        evaluated.append(
            {
                **feat,
                "rd": rd,
                "role": role,
                "traces": traces,
                "matched_terms": matched_terms,
                "matched_anchors": matched_anchors,
                "idf_cov": idf_cov,
                "is_bridge": is_bridge,
                "is_restricted": is_restricted,
                "ch_strong_sem": ch_strong_sem,
                "ch_anchor": ch_anchor,
                "ch_joint": ch_joint,
                "ch_paraphrase_peak": ch_paraphrase_peak,
                "is_stage1_pass": is_stage1_pass,
            }
        )

    # When the query contains explicit technical anchors and at least one candidate matched them,
    # non-anchor candidates below the strong semantic floor must not pollute anchor hits.
    if tech_anchors and any_anchor_hit_in_pool:
        for ev in evaluated:
            if not ev["matched_anchors"] and not ev["ch_strong_sem"]:
                ev["is_stage1_pass"] = False

    stage1_survivors = [ev for ev in evaluated if ev["is_stage1_pass"]]

    # Graph bridges are ONLY admitted when >= 1 Stage-1 seed passed (never invent results on OOD).
    admitted_bridges: list[dict[str, Any]] = []
    if stage1_survivors:
        max_bridges = 2 if is_multi_hop else 1
        for ev in evaluated:
            if not ev["is_bridge"]:
                continue
            role = ev["role"]
            traces = ev["traces"]
            if role == "AUTHORITY_OVERRIDE":
                admitted_bridges.append(ev)
                continue
            if len(admitted_bridges) >= max_bridges:
                continue
            is_typed_or_artifact = any(
                tr.startswith(("artifact_code:", "artifact_2hop:", "directed_typed:"))
                for tr in traces
            )
            if is_typed_or_artifact:
                if (
                    is_multi_hop
                    or ev["matched_anchors"]
                    or (ev["rd"] is not None and ev["rd"] >= 0.46)
                    or (len(ev["matched_terms"]) >= 1 and ev["idf_cov"] >= 0.30)
                ):
                    ev["is_typed_or_artifact_bridge"] = True
                    admitted_bridges.append(ev)
            elif role == "RESIDUAL_BRIDGE":
                if ev["matched_anchors"] or (
                    len(ev["matched_terms"]) >= 2 and ev["idf_cov"] >= min_idf_coverage
                ):
                    admitted_bridges.append(ev)
            elif role == "ENTITY_BRIDGE" and is_multi_hop:
                if (ev["rd"] is not None and ev["rd"] >= 0.48) or ev["idf_cov"] >= 0.40:
                    admitted_bridges.append(ev)

    # Preserve SAG's document-interleaved diversity ordering across surviving candidates.
    admitted_ids = {id(ev) for ev in stage1_survivors} | {id(ev) for ev in admitted_bridges}
    survivors = [ev for ev in evaluated if id(ev) in admitted_ids]
    if not survivors:
        return SearchOnlyCalibrationResult(
            sections=[],
            input_count=len(sections),
            kept_count=0,
            dropped_count=len(sections),
            bypassed=False,
            empty_reason="below_relevance_threshold",
        )

    # Relative gap pruning: ONLY trim weak marginal tail items (never drop strong semantic,
    # technical anchor, AUTHORITY_OVERRIDE, or canonical Tier-1/2 documents shadowed by a
    # restricted Tier-3 artifact that BE may strip post-retrieval via author/leader ACL).
    max_rd = max((ev["rd"] for ev in survivors if ev["rd"] is not None), default=0.0)
    top_score = max(float(ev["sec"].score or 0.0) for ev in survivors)
    canonical_survivors = [ev for ev in survivors if not ev["is_restricted"]]
    canonical_max_rd = max(
        (ev["rd"] for ev in canonical_survivors if ev["rd"] is not None),
        default=max_rd,
    )
    canonical_top_score = (
        max(float(ev["sec"].score or 0.0) for ev in canonical_survivors)
        if canonical_survivors
        else top_score
    )
    final_items: list[dict[str, Any]] = []
    for idx, ev in enumerate(survivors):
        if (
            idx == 0
            or ev["ch_strong_sem"]
            or ev["ch_anchor"]
            or ev["role"] == "AUTHORITY_OVERRIDE"
            or ev.get("is_typed_or_artifact_bridge")
        ):
            final_items.append(ev)
            continue
        sec_score = float(ev["sec"].score or 0.0)
        rd = ev["rd"]
        ref_max_rd = max_rd if ev["is_restricted"] else canonical_max_rd
        ref_top_score = top_score if ev["is_restricted"] else canonical_top_score
        rd_ok = rd is None or ref_max_rd <= 0.0 or rd >= _DEFAULT_RELATIVE_DENSE_RATIO * ref_max_rd
        sc_ok = ref_top_score <= 0.0 or sec_score >= _DEFAULT_RELATIVE_SCORE_RATIO * ref_top_score
        strong_joint_ok = ev["ch_joint"] and ev["idf_cov"] >= 0.55 and sc_ok
        if (rd_ok and sc_ok) or strong_joint_ok:
            final_items.append(ev)

    calibrated = [
        ev["sec"].model_copy(update={"rank": idx})
        for idx, ev in enumerate(final_items)
    ]
    return SearchOnlyCalibrationResult(
        sections=calibrated,
        input_count=len(sections),
        kept_count=len(calibrated),
        dropped_count=len(sections) - len(calibrated),
        bypassed=False,
        empty_reason=None if calibrated else "below_relevance_threshold",
    )
