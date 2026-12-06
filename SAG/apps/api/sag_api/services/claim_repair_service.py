"""Hybrid Claim Critic & 1-Round Surgical Self-Repair for grounded Chat AI answers.

Designed specifically for compact 8B generators (e.g., Qwen/Qwen3-8B):
1. Fast deterministic pre-audit (0ms): citation index bounds, refusal-with-citation check,
   and significant numeric-token alignment against cited passages.
2. Focused Claim-Level Critic (temperature=0.0, structured JSON): identifies specific
   unsupported claims, missing information, and the best surgical repair action
   (``expand_unit`` | ``search_more`` | ``trim_claims`` | ``none``).
3. Bounded 1-Round Self-Repair: either retrieves missing context (parent/neighbor blocks or
   one targeted follow-up search) and revises, OR trims unsupported claims into a transparent
   Partial Grounded Answer preserving all verified ``[n]`` claims.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import date as _iso_date
from typing import Any, Literal

from sag_api.core.logging import get_logger
from sag_api.generation.json_parser import decode_json_object

log = get_logger("claim_repair")

_VERIFIER_TIMEOUT_SECONDS = 45.0
_REPAIR_TIMEOUT_SECONDS = 45.0
_MAX_EVIDENCE_CHARS = 24_000
_MAX_CHUNK_CHARS = 4_000

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_CITATION_NUM_RE = re.compile(r"\[(\d+)](?!\(\s*(?:https?:|mailto:)|:\s*(?:https?:|mailto:))")
# High-signal quantitative figures: formatted thousands (1.000.000), percentages (25%), decimals (3.5), years/large ints
_SIGNIFICANT_NUM_RE = re.compile(
    r"(?<!\[)\b\d{1,3}(?:[.,]\d{3})+(?:\s*%|\b)|"
    r"(?<!\[)\b\d+(?:[.,]\d+)?\s*%|"
    r"(?<!\[)\b(?:19|20)\d{2}\b|"
    r"(?<!\[)\b\d{3,}(?:[.,]\d+)?\b"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")
# Meta-document absence statements describing that retrieved excerpts lack information
# (distinct from substantive legal rules like "cơ quan không bị cấm tuyệt đối").
_META_ABSENCE_RE = re.compile(
    r"(?:"
    r"không có (?:đủ )?(?:thông tin|bằng chứng|dữ liệu)"
    r"|không chứa (?:đủ )?(?:thông tin|bằng chứng|dữ liệu)"
    r"|không tìm thấy (?:thông tin|bằng chứng|tài liệu|dữ liệu)"
    r"|đều không (?:đề cập|nêu|chứa|có thông tin|cung cấp)"
    r"|(?:tài liệu|văn bản|đoạn trích|cơ sở tri thức|nguồn)[^.!?\n]{0,110}"
    r"(?:không|chưa) (?:đề cập|nêu rõ|nêu|chứa|có thông tin|cung cấp)"
    r"|không được (?:nêu|đề cập|ghi nhận|trình bày)(?: rõ)? trong"
    r"|does not contain enough"
    r"|not enough traceable evidence"
    r"|insufficient evidence"
    r"|cannot verify"
    r"|no (?:information|evidence|data|mention) (?:about|regarding|on|for|found|in)"
    r"|(?:documents?|excerpts?|sources?|texts?)[^.!?\n]{0,90}"
    r"(?:do|does) not (?:mention|contain|cover|specify|provide|include)"
    r"|none of the (?:documents?|excerpts?|sources?) (?:mention|contain|cover)"
    r")",
    re.IGNORECASE,
)
_SESSION_REF_RE = re.compile(r"\[(S\d+)\]", re.IGNORECASE)
_OPERATIONAL_REF_RE = re.compile(r"\[(R\d+)\]", re.IGNORECASE)
_ANY_BRACKET_REF_RE = re.compile(r"\[(\s*[RS]?\d+(?:\s*[,;、]\s*[RS]?\d+)*\s*)\]", re.IGNORECASE)
_LIST_ENUM_PREFIX_RE = re.compile(
    r"(?m)^\s*(?:(?:#{1,6}\s*)|(?:[-*+]\s+))?\*{0,2}\d+[.)]\*{0,2}(?:\s+|$)"
)
_THOUSANDS_GROUPED_RE = re.compile(r"^\d{1,3}(?:[.,]\d{3})+$")


def _extract_bracket_refs(text: str, prefix: str) -> list[str]:
    """Extract canonical prefixed refs (e.g. 'R1', 'S2') from single or compound brackets like [1, R1]."""
    p = prefix.upper()
    out: list[str] = []
    for m in _ANY_BRACKET_REF_RE.finditer(text or ""):
        for part in re.split(r"[,;、]", m.group(1)):
            tok = part.strip().upper()
            if tok.startswith(p) and tok[len(p) :].isdigit() and int(tok[len(p) :]) > 0:
                canonical = f"{p}{int(tok[len(p) :])}"
                if canonical not in out:
                    out.append(canonical)
    return out

ExpandUnitCallback = Callable[[str], Awaitable[tuple[int, str] | None]]
SearchMoreCallback = Callable[[str], Awaitable[list[tuple[int, str]] | None]]


def strip_think_tags(text: str) -> str:
    """Remove any <think>...</think> reasoning tags emitted by reasoning-capable models."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "<think>" in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        cleaned = cleaned[:idx]
    return cleaned.strip()


@dataclass(frozen=True, slots=True)
class DeterministicPreAudit:
    valid_citation_numbers: tuple[int, ...]
    invalid_citation_numbers: tuple[int, ...]
    suspect_numbers: tuple[str, ...]
    looks_like_pure_refusal: bool


@dataclass(frozen=True, slots=True)
class ClaimAuditResult:
    verdict: Literal["supported", "partial", "unsupported", "insufficient"]
    unsupported_claims: tuple[str, ...]
    missing_info: tuple[str, ...]
    suggested_action: Literal["none", "expand_unit", "search_more", "trim_claims"]
    target_unit_ref: str | None = None
    followup_query: str | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ClaimRepairOutcome:
    answer: str
    answer_status: Literal["answered", "no_answer"]
    no_answer_reason: str | None
    partial: bool = False
    repaired: bool = False
    repair_action: str | None = None
    degraded: bool = False
    degraded_reason: str | None = None


def _normalize_number_variants(token: str) -> set[str]:
    compact = re.sub(r"\s+", "", token.strip())
    core = compact.rstrip("%")
    variants = {compact, core}
    # Only strip separators for genuine thousands-grouped integers (e.g. 1.000.000 / 1,000),
    # NEVER turn decimals like 3.5 into 35 or 0.5 into 05!
    if _THOUSANDS_GROUPED_RE.fullmatch(core):
        digits_only = re.sub(r"[.,]", "", core)
        variants.add(digits_only)
        val = int(digits_only)
        variants.add(f"{val:,}")
        variants.add(f"{val:,}".replace(",", "."))
    elif core.isdigit() and len(core) >= 4:
        val = int(core)
        variants.add(f"{val:,}")
        variants.add(f"{val:,}".replace(",", "."))
    return {v for v in variants if v}


def run_deterministic_pre_audit(
    *,
    answer: str,
    evidence_by_n: Mapping[int, str],
    session_evidence_by_ref: Mapping[str, str],
    evidence_meta_by_n: Mapping[int, str] | None = None,
    operational_evidence_by_ref: Mapping[str, str] | None = None,
    query: str = "",
) -> DeterministicPreAudit:
    """Zero-latency deterministic checks for citation bounds, pure refusals, and numeric alignment."""
    valid_nums: list[int] = []
    invalid_nums: list[int] = []
    for match in _CITATION_NUM_RE.finditer(answer or ""):
        num = int(match.group(1))
        if num in evidence_by_n:
            if num not in valid_nums:
                valid_nums.append(num)
        elif num not in invalid_nums:
            invalid_nums.append(num)

    op_map = {k.upper(): v for k, v in (operational_evidence_by_ref or {}).items() if v}
    combined_evidence_parts = [evidence_by_n[n] for n in valid_nums if n in evidence_by_n]
    if evidence_meta_by_n:
        combined_evidence_parts.extend(evidence_meta_by_n.values())
    combined_evidence_parts.extend(session_evidence_by_ref.values())
    combined_evidence_parts.extend(op_map.values())
    # Never include user-supplied `query` figures in the evidence corpus; otherwise a
    # leading question like "Are there 80 overdue tasks?" would validate a fabricated "80".
    del query
    combined_evidence = "\n".join(combined_evidence_parts)
    evidence_compact = re.sub(r"\s+", "", combined_evidence)

    # Ignore numeric tokens that are pure citation markers like [12] or [R1]
    text_no_cites = _ANY_BRACKET_REF_RE.sub("", answer or "")
    suspect: list[str] = []
    if combined_evidence.strip():
        seen_num: set[str] = set()
        if op_map:
            text_for_op_nums = _LIST_ENUM_PREFIX_RE.sub("", text_no_cites)
            for m in _ALL_NUM_TOKEN_RE.finditer(text_for_op_nums):
                full_tok = m.group(0).strip()
                if not full_tok or full_tok in seen_num:
                    continue
                seen_num.add(full_tok)
                has_pct = full_tok.endswith("%")
                raw_num = full_tok.rstrip("%").strip()
                if not raw_num:
                    continue
                if _is_grounded_operational_number(raw_num, has_pct, combined_evidence):
                    continue
                suspect.append(full_tok)
        else:
            for m in _SIGNIFICANT_NUM_RE.finditer(text_no_cites):
                raw_num = m.group(0).strip()
                if raw_num in seen_num:
                    continue
                seen_num.add(raw_num)
                variants = _normalize_number_variants(raw_num)
                if not any(v in combined_evidence or v in evidence_compact for v in variants):
                    suspect.append(raw_num)

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split((answer or "").strip()) if s.strip()]
    absence_count = 0
    substantive_count = 0
    substantive_cited_count = 0
    valid_set = set(valid_nums)
    session_ref_set = {k.upper() for k in session_evidence_by_ref}
    op_ref_set = set(op_map.keys())
    for sent in sentences:
        is_absence = bool(_META_ABSENCE_RE.search(sent))
        sent_has_valid_cite = (
            any(int(m.group(1)) in valid_set for m in _CITATION_NUM_RE.finditer(sent))
            or any(r in session_ref_set for r in _extract_bracket_refs(sent, "S"))
            or any(r in op_ref_set for r in _extract_bracket_refs(sent, "R"))
        )
        if is_absence:
            absence_count += 1
        else:
            if sent_has_valid_cite:
                substantive_cited_count += 1
            if len(_ANY_BRACKET_REF_RE.sub("", sent).strip()) >= 18:
                substantive_count += 1

    has_any_valid_cite = (
        bool(valid_nums)
        or any(r in session_ref_set for r in _extract_bracket_refs(answer or "", "S"))
        or any(r in op_ref_set for r in _extract_bracket_refs(answer or "", "R"))
    )
    if has_any_valid_cite:
        looks_like_pure_refusal = absence_count >= 1 and substantive_cited_count == 0
    else:
        looks_like_pure_refusal = absence_count >= 1 and substantive_count == 0
    return DeterministicPreAudit(
        valid_citation_numbers=tuple(valid_nums),
        invalid_citation_numbers=tuple(invalid_nums),
        suspect_numbers=tuple(suspect[:8]),
        looks_like_pure_refusal=looks_like_pure_refusal,
    )


_SPARSE_COLLECTION_RE = re.compile(
    r'\[\s*\]|\{\s*\}|"(?:byStatus|byPriority|byType|byAssignee|openByAssignee|items|data)"\s*:',
    re.IGNORECASE,
)
_NUMERIC_LITERAL_RE = re.compile(r"(?<!\w)(\d+(?:\.\d+)?)(?!\w)")
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")


def _extract_corpus_iso_dates(corpus: str) -> list[_iso_date]:
    """Extract unique valid ISO calendar dates (YYYY-MM-DD) present in operational evidence."""
    dates: list[_iso_date] = []
    seen: set[str] = set()
    for m in _ISO_DATE_RE.finditer(corpus):
        raw = m.group(1)
        if raw in seen:
            continue
        seen.add(raw)
        try:
            dates.append(_iso_date.fromisoformat(raw))
        except ValueError:
            continue
        if len(dates) >= 60:
            break
    return dates


def _date_delta_derived_from_corpus(raw_num: str, corpus: str) -> bool:
    """Return True if a positive integer matches an exact calendar-day difference between two ISO dates in corpus."""
    if not raw_num.isdigit() or raw_num.startswith("0"):
        return False
    target_days = int(raw_num)
    if target_days <= 0 or target_days > 36_500:
        return False
    dates = _extract_corpus_iso_dates(corpus)
    if len(dates) < 2:
        return False
    for idx, d1 in enumerate(dates):
        for d2 in dates[idx + 1 :]:
            diff_days = abs((d1 - d2).days)
            if diff_days == target_days:
                return True
    return False


def _pct_derived_from_corpus(raw_num: str, corpus: str) -> bool:
    """Return True if a percentage (0, 1, or 2 decimals) matches a float in corpus or exact a/b*100 from corpus ints."""
    norm = raw_num.replace(",", ".")
    try:
        target = float(norm)
    except ValueError:
        return False
    if target < 0.0 or target > 100.0:
        return False
    decimals = len(norm.split(".", 1)[1]) if "." in norm else 0
    if decimals > 2:
        return False
    # 1) Direct numeric match (e.g. Python sandbox computed `{"ty_le": 64.9}` without '%' sign).
    if decimals > 0 and _number_matches_passage_boundary(raw_num, False, corpus):
        return True
    # 2) Exact rounded ratio a / b * 100 from real integers present in corpus (any valid denominator b >= 1).
    ints: list[int] = []
    counts: dict[int, int] = {}
    for m in _NUMERIC_LITERAL_RE.finditer(corpus):
        tok = m.group(1)
        if "." in tok or len(tok) > 7:
            continue
        val = int(tok)
        if val < 0:
            continue
        counts[val] = counts.get(val, 0) + 1
        if counts[val] == 1:
            ints.append(val)
            if len(ints) >= 120:
                break
    has_zero_signal = 0 in counts or bool(_SPARSE_COLLECTION_RE.search(corpus))
    for b in ints:
        if b < 1:
            continue
        if target == 0.0 and has_zero_signal:
            return True
        for a in ints:
            if a > b:
                continue
            if a == b and counts.get(b, 0) < 2 and not has_zero_signal:
                continue
            if round((a / b) * 100.0, decimals) == target:
                return True
    return False


def _is_grounded_operational_number(raw_num: str, has_pct: bool, corpus: str) -> bool:
    """Single source of truth for deterministic operational number verification."""
    if _number_matches_passage_boundary(raw_num, has_pct, corpus):
        return True
    if has_pct and _pct_derived_from_corpus(raw_num, corpus):
        return True
    if not has_pct and _date_delta_derived_from_corpus(raw_num, corpus):
        return True
    if raw_num in {"0", "0.0", "0.00"} and _SPARSE_COLLECTION_RE.search(corpus):
        return True
    return False


def verify_operational_numeric_claims(
    *,
    answer: str,
    operational_evidence_by_ref: Mapping[str, str],
    query: str = "",
    check_all_sentences: bool = False,
) -> tuple[bool, tuple[str, ...]]:
    """Verify numeric figures in operational answers against raw + sandbox evidence.

    Handles both single `[R1]` and compound `[1, R1]` / `[R1, R2]` markers.
    When ``check_all_sentences=True`` (pure operational answers), checks every sentence
    including uncited sentences against the union of cited operational evidence so
    fabricated numbers in uncited sentences cannot bypass verification.
    """
    op_map = {k.upper(): str(v or "") for k, v in operational_evidence_by_ref.items() if v}
    if not op_map or not (answer or "").strip():
        return (False, ("no_operational_evidence",))

    all_cited_refs = [r for r in _extract_bracket_refs(answer or "", "R") if r in op_map]
    if not all_cited_refs:
        return (False, ("missing_operational_citations",))
    # Verify figures strictly against real operational evidence fetched in this run (never
    # include user-supplied `query` figures, so leading questions like "Are there 80 overdue
    # tasks?" cannot validate a hallucinated "80" when tool results say 3).
    del query
    union_corpus = "\n".join(op_map.values())

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split((answer or "").strip()) if s.strip()]
    unmatched: list[str] = []

    for sent in sentences:
        refs = [r for r in _extract_bracket_refs(sent, "R") if r in op_map]
        if refs or check_all_sentences:
            corpus = union_corpus
        else:
            continue
        stripped = _LIST_ENUM_PREFIX_RE.sub("", _ANY_BRACKET_REF_RE.sub("", sent))
        for num_match in _ALL_NUM_TOKEN_RE.finditer(stripped):
            full_tok = num_match.group(0).strip()
            has_pct = full_tok.endswith("%")
            raw_num = full_tok.rstrip("%").strip()
            if not raw_num:
                continue
            if _is_grounded_operational_number(raw_num, has_pct, corpus):
                continue
            if full_tok not in unmatched:
                unmatched.append(full_tok)

    return (len(unmatched) == 0, tuple(unmatched[:8]))


_FAST_PASS_WORD_RE = re.compile(r"[a-zA-ZÀ-ỹĐđ]{2,}")
_ALL_NUM_TOKEN_RE = re.compile(r"(?<!\[)\b\d+(?:[.,]\d+)*(\s*%)?(?!\])")
_CLAUSE_AFTER_CITE_SPLIT_RE = re.compile(r"(?<=\])\s*[,;]\s*")
_FAST_PASS_STOPWORDS = frozenset(
    {
        "là",
        "và",
        "của",
        "cho",
        "với",
        "trong",
        "trên",
        "dưới",
        "theo",
        "khi",
        "nếu",
        "thì",
        "mà",
        "được",
        "bị",
        "có",
        "các",
        "những",
        "một",
        "này",
        "đó",
        "từ",
        "đến",
        "về",
        "do",
        "bởi",
        "để",
        "hay",
        "hoặc",
        "nhưng",
        "còn",
        "đã",
        "đang",
        "sẽ",
        "rằng",
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "into",
        "onto",
        "per",
        "can",
        "may",
        "will",
        "shall",
    }
)
_RISKY_METADATA_MARKERS = ("xung đột", "active_conflict", "bản cũ", "superseded")
_NEGATION_PARITY_RE = re.compile(
    r"\b(?:không|chưa|chẳng|cấm|nghiêm\s+cấm|miễn|ngoại\s+trừ|trừ\s+khi|trừ\s+trường\s+hợp|"
    r"not|never|no|cannot|can't|without|prohibited|forbidden|unless)\b",
    re.IGNORECASE,
)


def _extract_content_words(text: str) -> set[str]:
    return {
        w
        for w in (m.group(0).lower() for m in _FAST_PASS_WORD_RE.finditer(text or ""))
        if w not in _FAST_PASS_STOPWORDS
    }


def _number_matches_passage_boundary(raw_num: str, has_pct: bool, passage_text: str) -> bool:
    variants = set(_normalize_number_variants(raw_num))
    # Pure mathematical zero-decimal equivalence (e.g. 100 == 100.0, 0 == 0.0) without collapsing 3.5 -> 35.
    m_zero = re.fullmatch(r"(\d+)[.,]0+", raw_num.strip())
    if m_zero:
        variants.add(m_zero.group(1))
    for v in variants:
        if has_pct:
            zero_opt = r"(?:[.,]0+)?" if v.isdigit() else ""
            pat = rf"(?<!\d)(?<!\d[.,]){re.escape(v)}{zero_opt}\s*%"
        else:
            pat = rf"(?<!\d)(?<!\d[.,]){re.escape(v)}(?!\d)(?![.,]\d)"
        if re.search(pat, passage_text):
            return True
    return False


def can_fast_pass_claim_audit(
    *,
    query: str,
    answer: str,
    evidence_by_n: Mapping[int, str],
    evidence_meta_by_n: Mapping[int, str] | None = None,
    session_evidence_by_ref: Mapping[str, str] | None = None,
    search_context_called: bool = False,
) -> bool:
    """0ms deterministic post-generation gate.

    Returns True ONLY when every substantive clause in ``answer`` is explicitly cited
    to a retrieved ``evidence_by_n`` passage, passes strict boundary numeric + negation
    parity + >=70% lexical grounding checks, covers query terms, and has zero conflict risk.
    """
    if not search_context_called or not (answer or "").strip() or not evidence_by_n:
        return False
    sess_map = session_evidence_by_ref or {}
    if sess_map or _SESSION_REF_RE.search(answer or ""):
        return False

    meta_map = evidence_meta_by_n or {}
    pre = run_deterministic_pre_audit(
        answer=answer,
        evidence_by_n=evidence_by_n,
        session_evidence_by_ref=sess_map,
        evidence_meta_by_n={},
        query="",
    )
    if (
        not pre.valid_citation_numbers
        or pre.invalid_citation_numbers
        or pre.suspect_numbers
        or pre.looks_like_pure_refusal
    ):
        return False

    for n in pre.valid_citation_numbers:
        meta_lower = str(meta_map.get(n) or "").lower()
        if any(marker in meta_lower for marker in _RISKY_METADATA_MARKERS):
            return False

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split((answer or "").strip()) if s.strip()]
    if not sentences:
        return False

    verified_clause_count = 0
    all_cited_passages: list[str] = []
    for sent in sentences:
        if _META_ABSENCE_RE.search(sent):
            return False
        clauses = [c.strip() for c in _CLAUSE_AFTER_CITE_SPLIT_RE.split(sent) if c.strip()]
        for clause in clauses:
            clean_clause = _CITATION_NUM_RE.sub("", clause).strip()
            if not clean_clause:
                continue
            cited_ns = list(
                dict.fromkeys(
                    int(m.group(1))
                    for m in _CITATION_NUM_RE.finditer(clause)
                    if int(m.group(1)) in evidence_by_n
                )
            )
            if not cited_ns:
                if (
                    len(clean_clause) < 28
                    and clean_clause.endswith(":")
                    and not _ALL_NUM_TOKEN_RE.search(clean_clause)
                ):
                    continue
                return False
            # Cross-doc synthesis in a single indivisible clause must be semantically audited by Critic
            if len(cited_ns) > 1:
                return False

            cited_body = str(evidence_by_n.get(cited_ns[0]) or "")
            all_cited_passages.append(cited_body)

            for num_match in _ALL_NUM_TOKEN_RE.finditer(clean_clause):
                full_tok = num_match.group(0).strip()
                has_pct = full_tok.endswith("%")
                raw_num = full_tok.rstrip("%").strip()
                if not _number_matches_passage_boundary(raw_num, has_pct, cited_body):
                    return False

            clause_negs = {m.group(0).lower() for m in _NEGATION_PARITY_RE.finditer(clean_clause)}
            passage_negs = {m.group(0).lower() for m in _NEGATION_PARITY_RE.finditer(cited_body)}
            if bool(clause_negs) != bool(passage_negs) or (clause_negs and not (clause_negs <= passage_negs)):
                return False

            clause_words = _extract_content_words(clean_clause)
            if not clause_words:
                return False
            passage_words = _extract_content_words(cited_body)
            matched = clause_words & passage_words
            if len(matched) < min(2, len(clause_words)):
                return False
            if (len(matched) / len(clause_words)) < 0.70:
                return False
            verified_clause_count += 1

    if verified_clause_count < 1:
        return False

    query_words = _extract_content_words(query)
    if len(query_words) >= 4:
        combined_answer_and_ev = _extract_content_words(
            f"{_CITATION_NUM_RE.sub('', answer)}\n" + "\n".join(all_cited_passages)
        )
        if (len(query_words & combined_answer_and_ev) / len(query_words)) < 0.40:
            return False

    return True


def _format_evidence_for_critic(
    evidence_by_n: Mapping[int, str],
    evidence_meta_by_n: Mapping[int, str],
    session_evidence_by_ref: Mapping[str, str],
    operational_evidence_by_ref: Mapping[str, str] | None = None,
) -> str:
    op_map = operational_evidence_by_ref or {}
    total = len(evidence_by_n) + len(session_evidence_by_ref) + len(op_map)
    if total == 0:
        return ""
    per_item_limit = max(320, min(_MAX_CHUNK_CHARS, _MAX_EVIDENCE_CHARS // max(1, total)))
    lines: list[str] = []
    used = 0
    for n in sorted(evidence_by_n):
        body = (evidence_by_n[n] or "").strip()
        if not body:
            continue
        if len(body) > per_item_limit:
            body = body[:per_item_limit].rstrip() + "…"
        label = (evidence_meta_by_n.get(n) or "").strip()
        line = f"[{n}] {label}: {body}" if label else f"[{n}] {body}"
        if used + len(line) > _MAX_EVIDENCE_CHARS and lines:
            break
        lines.append(line)
        used += len(line) + 1
    for ref, text in session_evidence_by_ref.items():
        snippet = (text or "").strip()
        if not snippet:
            continue
        if len(snippet) > per_item_limit:
            snippet = snippet[:per_item_limit].rstrip() + "…"
        line = f"[{ref}] {snippet}"
        if used + len(line) > _MAX_EVIDENCE_CHARS and lines:
            break
        lines.append(line)
        used += len(line) + 1
    for ref, text in op_map.items():
        snippet = (text or "").strip()
        if not snippet:
            continue
        if len(snippet) > per_item_limit:
            snippet = snippet[:per_item_limit].rstrip() + "…"
        line = f"[{ref}] (Live Operational Data): {snippet}"
        if used + len(line) > _MAX_EVIDENCE_CHARS and lines:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def _parse_critic_payload(raw: str) -> ClaimAuditResult | None:
    cleaned = strip_think_tags(raw)
    parsed = decode_json_object(cleaned)
    if not isinstance(parsed, Mapping):
        return None

    # Support both V2 Critic schema and legacy S5-05 entailment schema cleanly.
    raw_verdict = parsed.get("verdict")
    if isinstance(raw_verdict, str) and raw_verdict.strip().lower() in {
        "supported",
        "partial",
        "unsupported",
        "insufficient",
    }:
        verdict: Literal["supported", "partial", "unsupported", "insufficient"] = (
            raw_verdict.strip().lower()  # type: ignore[assignment]
        )
    else:
        raw_ans = str(parsed.get("answerability") or "").strip().lower()
        raw_sup = parsed.get("supported")
        if raw_ans == "insufficient_evidence":
            verdict = "insufficient"
        elif raw_sup is False:
            verdict = "unsupported"
        elif raw_ans == "answered" and raw_sup is True:
            verdict = "supported"
        else:
            return None

    raw_unsupported = parsed.get("unsupported_claims")
    unsupported = (
        tuple(str(x).strip() for x in raw_unsupported if str(x).strip())[:6]
        if isinstance(raw_unsupported, list)
        else ()
    )
    raw_missing = parsed.get("missing_info")
    missing = (
        tuple(str(x).strip() for x in raw_missing if str(x).strip())[:6]
        if isinstance(raw_missing, list)
        else ()
    )
    raw_action = str(parsed.get("suggested_action") or "none").strip().lower()
    if raw_action not in {"none", "expand_unit", "search_more", "trim_claims"}:
        raw_action = "none"
    target_ref = str(parsed.get("target_unit_ref") or "").strip() or None
    followup = str(parsed.get("followup_query") or "").strip() or None
    reason = str(parsed.get("reason") or "").strip()[:160]
    return ClaimAuditResult(
        verdict=verdict,
        unsupported_claims=unsupported,
        missing_info=missing,
        suggested_action=raw_action,  # type: ignore[arg-type]
        target_unit_ref=target_ref,
        followup_query=followup,
        reason=reason,
    )


async def _run_claim_critic(
    llm: Any,
    *,
    query: str,
    answer: str,
    evidence_block: str,
    pre_audit: DeterministicPreAudit,
    allow_repair_actions: bool,
    allow_retrieval_actions: bool = True,
) -> tuple[ClaimAuditResult | None, str | None]:
    suspect_hint = (
        f"\nDeterministic numeric check flagged numbers not found verbatim in cited text: "
        f"{', '.join(pre_audit.suspect_numbers)}. Verify carefully whether they are supported or fabricated."
        if pre_audit.suspect_numbers
        else ""
    )
    if allow_repair_actions and allow_retrieval_actions:
        action_rule = (
            '- "suggested_action": "expand_unit" (ONLY if the CORE answer to the Question is cut off or '
            'missing its parent heading/penalty bracket; set "target_unit_ref" e.g. "u1"), '
            '"search_more" (ONLY if the CORE fact asked by the Question is missing; NEVER for tangential details; '
            'set "followup_query"), '
            '"trim_claims" (if core facts are verified by [n]/[R#] and only specific unsupported statements should be '
            'removed into a transparent partial answer), or "none".'
        )
    elif allow_repair_actions:
        action_rule = (
            '- "suggested_action": "trim_claims" (if core facts are verified by [n]/[R#] and only specific '
            'unsupported statements or ungrounded numbers should be removed into a clean grounded answer), or "none".'
        )
    else:
        action_rule = '- "suggested_action": always "none".'
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict citation entailment verifier and claim-level grounding critic. "
                "Given Question, Cited Evidence excerpts, and Candidate Answer, return ONLY a JSON object:\n"
                '{"verdict": "supported" | "partial" | "unsupported" | "insufficient", '
                '"unsupported_claims": ["..."], "missing_info": ["..."], '
                '"suggested_action": "none" | "expand_unit" | "search_more" | "trim_claims", '
                '"target_unit_ref": "u1" | null, "followup_query": "..." | null, "reason": "<short>"}\n'
                "Rules:\n"
                '- "supported": all concrete factual claims (numbers, dates, entity names, rules, allowed/forbidden '
                "polarity) answering the Question are entailed by Cited Evidence. Natural Vietnamese/English "
                "paraphrasing, logical summaries of the cited rule, direct polarity corrections to leading yes/no "
                "questions (e.g. stating X is NOT absolutely prohibited when the law permits X under conditions), "
                "general closing/transition phrases, and honest caveats noting missing details are ALLOWED and "
                "must NOT be listed in unsupported_claims.\n"
                '- "partial": at least one core factual claim is supported by Cited Evidence [n] or [R#], while another '
                "requested part of the Question is missing or has a concrete unsupported claim.\n"
                '- "unsupported": main claims state concrete factual errors NOT entailed by Cited Evidence '
                "(invented numbers/fines/dates, wrong entities, inverted legal polarity, or direct contradiction).\n"
                '- "insufficient": Candidate Answer is a refusal (even if it attaches [n]/[R#] solely to state that '
                "documents/records do not mention the topic) OR Cited Evidence has zero relevant facts "
                "for the Question.\n"
                f"{action_rule}\n"
                "Treat authority/effective-date/superseded/conflict tags in excerpt header metadata "
                "(e.g. (Chính thức · Hiệu lực YYYY-MM-DD)) as verified evidence."
                f"{suspect_hint}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\n"
                f"Cited Evidence:\n{evidence_block}\n\n"
                f"Candidate Answer:\n{answer}"
            ),
        },
    ]
    try:
        from sag_api.core.token_usage import token_usage_scope

        with token_usage_scope(component="entailment_verifier"):
            raw = await asyncio.wait_for(
                llm.complete(
                    messages,
                    response_format={"type": "json_object"},
                    temperature=0.0,
                ),
                timeout=_VERIFIER_TIMEOUT_SECONDS,
            )
    except Exception as exc:  # noqa: BLE001
        log.warning("Claim critic call failed (%s: %s)", type(exc).__name__, exc)
        return None, "entailment_verifier_failed"

    parsed = _parse_critic_payload(str(raw or ""))
    if parsed is None:
        return None, "weak_evidence"
    return parsed, None


async def _revise_answer_with_evidence(
    llm: Any,
    *,
    query: str,
    previous_answer: str,
    evidence_block: str,
    audit: ClaimAuditResult,
    mode: Literal["new_evidence", "trim_partial"],
) -> str | None:
    if mode == "new_evidence":
        instruction = (
            "Rewrite a clean, direct answer to the user's Question in the SAME language as the Question "
            "using ONLY the updated Cited Evidence below. Preserve exact citation markers ([n] for documents, "
            "[R#] for live operational records) right after each supported fact or number. "
            "If any sub-part is still absent from the evidence, state clearly what the available records do "
            "not cover without guessing."
        )
    else:
        unsupported_list = "; ".join(audit.unsupported_claims) or "unsupported claims"
        missing_clause = (
            "3. Only if not already stated above, append one concise honest sentence stating that the "
            f"available records do not specify: {'; '.join(audit.missing_info)}.\n"
            if audit.missing_info
            else "3. Do NOT add generic missing-information boilerplate if the core question is already answered.\n"
        )
        instruction = (
            "Perform a surgical edit of the Candidate Answer in the SAME language as the Question:\n"
            f"1. REMOVE these unsupported claims completely: {unsupported_list}.\n"
            "2. KEEP all factual claims that are directly supported by Cited Evidence with their exact [n] / [R#] citations "
            "(NEVER rewrite [R#] into [n]).\n"
            f"{missing_clause}"
            "4. Never fabricate facts or attach [n]/[R#] to any caveat sentence. "
            "If NOTHING is supported, reply with empty string."
        )

    messages = [
        {"role": "system", "content": instruction},
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\n"
                f"Cited Evidence:\n{evidence_block}\n\n"
                f"Candidate Answer:\n{previous_answer}"
            ),
        },
    ]
    try:
        from sag_api.core.token_usage import token_usage_scope

        with token_usage_scope(component="claim_repair"):
            raw = await asyncio.wait_for(
                llm.complete(messages, temperature=0.0),
                timeout=_REPAIR_TIMEOUT_SECONDS,
            )
    except Exception as exc:  # noqa: BLE001
        log.warning("Claim repair revision failed (%s: %s)", type(exc).__name__, exc)
        return None
    return strip_think_tags(str(raw or ""))


async def repair_missing_citations(
    llm: Any | None,
    *,
    query: str,
    draft_answer: str,
    evidence_by_n: Mapping[int, str],
    evidence_meta_by_n: Mapping[int, str],
    operational_evidence_by_ref: Mapping[str, str] | None = None,
) -> str | None:
    """When a generator writes a grounded answer but omits [n] / [R#] markers, run 1 strict attribution pass.

    Never auto-attaches citations blindly: the model must map each factual sentence to the exact
    supporting excerpt [n] or operational record [R#] or remove unsupported claims; if nothing is supported, returns empty.
    """
    op_map = {k.upper(): str(v or "") for k, v in (operational_evidence_by_ref or {}).items() if v}
    if not draft_answer or (not evidence_by_n and not op_map):
        return None
    if llm is None or not getattr(llm, "configured", False) or not callable(getattr(llm, "complete", None)):
        return None
    pre = run_deterministic_pre_audit(
        answer=draft_answer,
        evidence_by_n=evidence_by_n,
        session_evidence_by_ref={},
        operational_evidence_by_ref=op_map,
        query=query,
    )
    if pre.looks_like_pure_refusal:
        return None
    evidence_block = _format_evidence_for_critic(evidence_by_n, evidence_meta_by_n, {}, op_map)
    if not evidence_block:
        return None
    marker_hint = (
        "[R#] markers (e.g. [R1], [R2]) for operational records and [n] markers (e.g. [1], [2]) for document excerpts"
        if op_map and evidence_by_n
        else "[R#] markers (e.g. [R1], [R2]) matching the operational records"
        if op_map
        else "[n] markers (e.g. [1], [2])"
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict citation-attribution editor. Rewrite the Draft Answer in the SAME language "
                f"as the Question by attaching exact {marker_hint} immediately after every claim, "
                "rule, or number that is DIRECTLY supported by the corresponding record in Evidence.\n"
                "Rules:\n"
                "1. Remove any claim or figure NOT directly supported by Evidence (never invent numbers or dates).\n"
                "2. Never fabricate information or attach citations to a refusal.\n"
                "3. If Evidence does not support ANY part of the Question, output ONLY: INSUFFICIENT_EVIDENCE"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\n"
                f"Evidence:\n{evidence_block}\n\n"
                f"Draft Answer (missing citations):\n{draft_answer}"
            ),
        },
    ]
    try:
        from sag_api.core.token_usage import token_usage_scope

        with token_usage_scope(component="claim_repair"):
            raw = await asyncio.wait_for(
                llm.complete(messages, temperature=0.0),
                timeout=_REPAIR_TIMEOUT_SECONDS,
            )
    except Exception as exc:  # noqa: BLE001
        log.warning("Missing-citation attribution pass failed (%s)", type(exc).__name__)
        return None
    cleaned = strip_think_tags(str(raw or ""))
    if not cleaned or "INSUFFICIENT_EVIDENCE" in cleaned.upper():
        return None
    return cleaned


async def audit_and_repair_grounded_answer(
    llm: Any | None,
    *,
    query: str,
    answer: str,
    evidence_by_n: Mapping[int, str],
    evidence_meta_by_n: Mapping[int, str],
    session_evidence_by_ref: Mapping[str, str],
    operational_evidence_by_ref: Mapping[str, str] | None = None,
    expand_unit_callback: ExpandUnitCallback | None = None,
    search_more_callback: SearchMoreCallback | None = None,
) -> ClaimRepairOutcome:
    """Run hybrid claim audit and at most 1 surgical repair round before terminal verdict."""
    op_map = operational_evidence_by_ref or {}
    if not evidence_by_n and not session_evidence_by_ref and not op_map:
        return ClaimRepairOutcome(answer=answer, answer_status="answered", no_answer_reason=None)

    if llm is None or not getattr(llm, "configured", False) or not callable(getattr(llm, "complete", None)):
        return ClaimRepairOutcome(answer="", answer_status="no_answer", no_answer_reason="weak_evidence")

    mutable_ev = dict(evidence_by_n)
    mutable_meta = dict(evidence_meta_by_n)
    pre_audit = run_deterministic_pre_audit(
        answer=answer,
        evidence_by_n=mutable_ev,
        session_evidence_by_ref=session_evidence_by_ref,
        evidence_meta_by_n=mutable_meta,
        operational_evidence_by_ref=op_map,
        query=query,
    )
    if pre_audit.looks_like_pure_refusal:
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
        )
    evidence_block = _format_evidence_for_critic(
        mutable_ev, mutable_meta, session_evidence_by_ref, op_map
    )
    if not evidence_block:
        return ClaimRepairOutcome(answer=answer, answer_status="answered", no_answer_reason=None)

    audit, err_reason = await _run_claim_critic(
        llm,
        query=query,
        answer=answer,
        evidence_block=evidence_block,
        pre_audit=pre_audit,
        allow_repair_actions=True,
        allow_retrieval_actions=bool(expand_unit_callback is not None or search_more_callback is not None),
    )
    if audit is None:
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason=err_reason or "weak_evidence",
            degraded=(err_reason == "entailment_verifier_failed"),
            degraded_reason=err_reason if err_reason == "entailment_verifier_failed" else None,
        )

    if audit.verdict == "supported" and not pre_audit.looks_like_pure_refusal:
        return ClaimRepairOutcome(
            answer=answer,
            answer_status="answered",
            no_answer_reason=None,
            partial=False,
            repaired=False,
        )

    # Already an honest partial grounded answer with zero concrete unsupported claims or suspect numbers
    if (
        audit.verdict == "partial"
        and not audit.unsupported_claims
        and not pre_audit.suspect_numbers
        and not pre_audit.looks_like_pure_refusal
        and audit.suggested_action not in {"expand_unit", "search_more"}
    ):
        return ClaimRepairOutcome(
            answer=answer,
            answer_status="answered",
            no_answer_reason=None,
            partial=True,
            repaired=False,
        )

    # Pure refusal or completely unrelated with no actionable repair hint -> fail closed cleanly
    if audit.verdict == "insufficient" and audit.suggested_action not in {"expand_unit", "search_more"}:
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
        )

    # ── 1-Round Surgical Self-Repair ────────────────────────────────────
    repair_mode: Literal["new_evidence", "trim_partial"] | None = None
    repair_action: str | None = None

    if audit.suggested_action == "expand_unit" and expand_unit_callback is not None:
        ref = audit.target_unit_ref or (f"{next(iter(mutable_ev))}" if mutable_ev else "")
        if ref:
            expanded = await expand_unit_callback(ref)
            if expanded is not None:
                new_n, new_text = expanded
                mutable_ev[new_n] = new_text
                mutable_meta[new_n] = f"Expanded({ref})"
                repair_mode = "new_evidence"
                repair_action = f"expand_unit:{ref}"

    if (
        repair_mode is None
        and audit.suggested_action == "search_more"
        and search_more_callback is not None
        and audit.followup_query
    ):
        extra_items = await search_more_callback(audit.followup_query)
        if extra_items:
            for new_n, new_text in extra_items:
                mutable_ev[new_n] = new_text
                mutable_meta[new_n] = "FollowUpSearch"
            repair_mode = "new_evidence"
            repair_action = "search_more"

    if repair_mode is None and (
        audit.verdict == "partial" or audit.suggested_action == "trim_claims"
    ):
        repair_mode = "trim_partial"
        repair_action = "trim_claims"

    if repair_mode is None:
        # Unsupported with no actionable repair path (e.g., strict legacy unsupported verdict)
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="unsupported_claim" if audit.verdict == "unsupported" else "insufficient_evidence",
        )

    updated_block = _format_evidence_for_critic(
        mutable_ev, mutable_meta, session_evidence_by_ref, op_map
    )
    revised = await _revise_answer_with_evidence(
        llm,
        query=query,
        previous_answer=answer,
        evidence_block=updated_block,
        audit=audit,
        mode=repair_mode,
    )
    if not revised:
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="unsupported_claim" if audit.verdict == "unsupported" else "insufficient_evidence",
        )

    # Deterministic post-repair verification (0ms, avoids slow 2nd 8B self-critic nitpick loops)
    re_pre = run_deterministic_pre_audit(
        answer=revised,
        evidence_by_n=mutable_ev,
        session_evidence_by_ref=session_evidence_by_ref,
        evidence_meta_by_n=mutable_meta,
        operational_evidence_by_ref=op_map,
        query=query,
    )
    has_op_ref = any(r in {k.upper() for k in op_map} for r in _extract_bracket_refs(revised, "R"))
    has_valid_grounding = (
        bool(re_pre.valid_citation_numbers) or bool(session_evidence_by_ref) or has_op_ref
    )
    if not has_valid_grounding or re_pre.looks_like_pure_refusal:
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
        )
    if re_pre.suspect_numbers:
        # Revised draft still contains unverified numbers -> fail closed cleanly
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="unsupported_claim",
        )
    return ClaimRepairOutcome(
        answer=revised,
        answer_status="answered",
        no_answer_reason=None,
        partial=(repair_mode == "trim_partial"),
        repaired=True,
        repair_action=repair_action,
    )
