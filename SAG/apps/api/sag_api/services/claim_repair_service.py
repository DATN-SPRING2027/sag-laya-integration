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
import unicodedata
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date as _iso_date
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from sag_api.core.config import settings
from sag_api.core.logging import get_logger
from sag_api.generation.json_parser import decode_json_object
from sag_api.services.temporal_metadata_format import has_risky_evidence_metadata

log = get_logger("claim_repair")

_MIN_CRITIC_EVIDENCE_CHARS = 24_000
_MAX_CRITIC_EVIDENCE_CHARS = 120_000
_MIN_CRITIC_TIMEOUT_SECONDS = 15.0

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
# High-signal quantitative figures: formatted thousands (1.000.000), percentages (25%), decimals (3.5), years/large ints
_SIGNIFICANT_NUM_RE = re.compile(
    r"(?<!\[)\b\d{1,3}(?:[.,]\d{3})+(?:\s*%|\b)|"
    r"(?<!\[)\b\d+(?:[.,]\d+)?\s*%|"
    r"(?<!\[)\b(?:19|20)\d{2}\b|"
    r"(?<!\[)\b\d{3,}(?:[.,]\d+)?\b"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")
_CLAUSE_CONTRAST_SPLIT_RE = re.compile(
    r";[ \t]*+|(?:,[ \t]*+|(?<!\s)\s++)(?:nhưng|tuy\s++nhiên|song|however|but)\b[ \t]*+",
    re.IGNORECASE,
)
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
_CORPUS_REFUSAL_MARKER_RE = re.compile(
    r"(?:"
    r"tài liệu|văn bản|đoạn trích|cơ sở tri thức|nguồn|bằng chứng"
    r"|không có đủ|không chứa đủ|không tìm thấy|đều không"
    r"|\b(?:documents?|excerpts?|sources?|texts?|knowledge\s+base|"
    r"available|provided|insufficient\s+evidence|not\s+enough|"
    r"does\s+not\s+contain\s+enough|cannot\s+verify|none\s+of\s+the)\b"
    r")",
    re.IGNORECASE,
)
# Prose citation bracket grammar: single [1], [R1], [S1] and compound [1, 2], [1, R1], [1; 2], [1、2].
# Excludes ASCII identifier-attached indexing (`arr[0]`, `items[1]`), Markdown links (`[1](https://...)`),
# and reference definitions (`[1]: https://...`), while keeping CJK/Vietnamese unspaced prose citations
# (`根据报告[1]`, `500 tỷ[1]`) aligned with Web `session-context-presentation.ts`.
_ANY_BRACKET_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_$])\[(\s*(?:\d+|[RS]\d+)(?:\s*[,;、]\s*(?:\d+|[RS]\d+))*)\s*\](?!\([^)\n]*\)|:\s*(?:https?:|mailto:))",
    re.IGNORECASE,
)
_LIST_ENUM_PREFIX_RE = re.compile(
    r"(?m)^\s*(?:(?:#{1,6}\s*)|(?:[-*+]\s+))?\*{0,2}\d+[.)]\*{0,2}(?:\s+|$)"
)
_THOUSANDS_GROUPED_RE = re.compile(r"^[1-9]\d{0,2}(?:(?:\.\d{3})+|(?:,\d{3})+)$")
_MIXED_EU_DECIMAL_RE = re.compile(r"^[1-9]\d{0,2}(?:\.\d{3})+,(\d+)$")
_MIXED_US_DECIMAL_RE = re.compile(r"^[1-9]\d{0,2}(?:,\d{3})+\.(\d+)$")
_SIMPLE_DECIMAL_RE = re.compile(r"^(\d+)[.,](\d+)$")

_VI_UNIT_MULTIPLIERS: dict[str, Decimal] = {
    "nghìn": Decimal("1000"),
    "ngàn": Decimal("1000"),
    "triệu": Decimal("1000000"),
    "tỷ": Decimal("1000000000"),
    "tỉ": Decimal("1000000000"),
}
_VI_UNIT_SUFFIX_RE = re.compile(r"^\s*(nghìn|ngàn|triệu|tỷ|tỉ)(?!\w)", re.IGNORECASE)
_SCALED_UNIT_TOKEN_RE = re.compile(
    r"(?<![\d.,])(\d++(?:[.,]\d++)*+)\s*+(nghìn|ngàn|triệu|tỷ|tỉ)(?!\w)",
    re.IGNORECASE,
)
_FULL_SCALED_UNIT_RE = re.compile(
    r"^\s*+(\d++(?:[.,]\d++)*+)\s*+(nghìn|ngàn|triệu|tỷ|tỉ)\s*+$",
    re.IGNORECASE,
)

_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
_ISO_DATETIME_OR_DATE_RE = re.compile(
    r"(?<!\d)\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?(?!\d)"
)
_CORPUS_ISO_DATE_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")
_CORPUS_DMY_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})[/-](\d{1,2})[/-]((?:19|20)\d{2})(?!\d)")
_CORPUS_VI_DATE_RE = re.compile(
    r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+((?:19|20)\d{2})",
    re.IGNORECASE,
)
_SHORT_DM_DATE_RE = re.compile(
    r"(?<!\d)(\d{1,2})/(\d{1,2})(?![/\d])(?!\s*(?:task|nhiệm\s+vụ|công\s+việc|người|bản|mục|%))",
    re.IGNORECASE,
)
_SHORT_VI_DM_DATE_RE = re.compile(
    r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})(?!\s+năm\b)",
    re.IGNORECASE,
)


def _critic_max_evidence_chars() -> int:
    ctx_window = int(getattr(settings, "effective_llm_context_window", 32_768) or 32_768)
    return max(_MIN_CRITIC_EVIDENCE_CHARS, min(_MAX_CRITIC_EVIDENCE_CHARS, int(ctx_window * 1.5)))


def _critic_verifier_timeout_seconds() -> float:
    explicit = getattr(settings, "entailment_verifier_timeout_seconds", None)
    if explicit is not None:
        return max(1.0, float(explicit))
    timeout_ms = getattr(settings, "llm_timeout_ms", 60_000) or 60_000
    return max(_MIN_CRITIC_TIMEOUT_SECONDS, float(timeout_ms) / 1000.0)


def _critic_repair_timeout_seconds() -> float:
    timeout_ms = getattr(settings, "llm_timeout_ms", 60_000) or 60_000
    return max(_MIN_CRITIC_TIMEOUT_SECONDS, float(timeout_ms) / 1000.0)


def _split_markdown_prose_and_code(text: str) -> list[tuple[bool, str]]:
    """Split text into ``(is_code, segment)`` pairs across fenced code blocks and balanced inline code spans."""
    if not text:
        return []
    if "`" not in text and "~" not in text:
        return [(False, text)]

    # Pass 1: Separate fenced code blocks (line-anchored ``` or ~~~ fences per CommonMark)
    coarse: list[tuple[bool, str]] = []
    prose_buf: list[str] = []
    code_buf: list[str] = []
    fence_char: str | None = None
    fence_len = 0

    for line in text.splitlines(keepends=True):
        stripped = line.lstrip(" \t")
        if fence_char is None:
            m_open = re.match(r"^(`{3,}|~{3,})(.*)$", stripped.rstrip("\r\n"))
            if m_open and not (m_open.group(1)[0] == "`" and "`" in m_open.group(2)):
                if prose_buf:
                    coarse.append((False, "".join(prose_buf)))
                    prose_buf = []
                fence_char = m_open.group(1)[0]
                fence_len = len(m_open.group(1))
                code_buf.append(line)
                continue
            prose_buf.append(line)
        else:
            code_buf.append(line)
            m_close = re.match(rf"^{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", stripped.rstrip("\r\n"))
            if m_close:
                coarse.append((True, "".join(code_buf)))
                code_buf = []
                fence_char = None
                fence_len = 0

    if prose_buf:
        coarse.append((False, "".join(prose_buf)))
    if code_buf:
        coarse.append((True, "".join(code_buf)))

    # Pass 2: Separate balanced inline backtick spans within prose chunks
    segments: list[tuple[bool, str]] = []
    for is_code, chunk in coarse:
        if is_code or "`" not in chunk:
            segments.append((is_code, chunk))
            continue
        i = 0
        n = len(chunk)
        prose_start = 0
        while i < n:
            if chunk[i] == "`":
                run_end = i
                while run_end < n and chunk[run_end] == "`":
                    run_end += 1
                run_len = run_end - i
                j = run_end
                found_close = -1
                while j < n:
                    if chunk[j] == "`":
                        c_end = j
                        while c_end < n and chunk[c_end] == "`":
                            c_end += 1
                        if c_end - j == run_len:
                            found_close = c_end
                            break
                        j = c_end
                    else:
                        j += 1
                if found_close != -1:
                    if i > prose_start:
                        segments.append((False, chunk[prose_start:i]))
                    segments.append((True, chunk[i:found_close]))
                    prose_start = found_close
                    i = found_close
                    continue
                i = run_end
            else:
                i += 1
        if prose_start < n:
            segments.append((False, chunk[prose_start:]))
    return segments


def _strip_markdown_code(text: str) -> str:
    """Replace fenced code blocks and balanced inline code spans with whitespace, preserving prose."""
    if not text:
        return ""
    return "".join(
        ("\n" if "\n" in seg else " ") if is_code else seg
        for is_code, seg in _split_markdown_prose_and_code(text)
    )


def _strip_prose_citation_brackets(text: str) -> str:
    """Remove prose citation brackets ([1], [1, 2], [1, R1]) while leaving code spans intact."""
    if not text:
        return ""
    return "".join(
        seg if is_code else _ANY_BRACKET_REF_RE.sub("", seg)
        for is_code, seg in _split_markdown_prose_and_code(text)
    )


def _extract_document_citation_numbers(text: str) -> list[int]:
    """Extract unique positive document citation numbers from single or compound prose brackets.

    Recognizes ``[1]``, ``[1, 2]``, ``[1, R1]``, ``[1; 2]``, ``[1、2]`` while ignoring
    Markdown links ``[1](https://...)``, reference definitions ``[1]: https://...``,
    fenced/inline code spans (`` `arr[0]` ``), and identifier-attached indexing (``arr[0]``).
    """
    prose = _strip_markdown_code(text or "")
    out: list[int] = []
    for m in _ANY_BRACKET_REF_RE.finditer(prose):
        for part in re.split(r"[,;、]", m.group(1)):
            tok = part.strip()
            if tok.isdigit():
                num = int(tok)
                if num > 0 and num not in out:
                    out.append(num)
    return out


def _extract_bracket_refs(text: str, prefix: str) -> list[str]:
    """Extract canonical prefixed refs (e.g. 'R1', 'S2') from single or compound prose brackets like [1, R1]."""
    p = prefix.upper()
    prose = _strip_markdown_code(text or "")
    out: list[str] = []
    for m in _ANY_BRACKET_REF_RE.finditer(prose):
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


def _parse_number_decimal(raw_num: str) -> Decimal | None:
    core = re.sub(r"\s+", "", (raw_num or "").strip()).rstrip("%")
    if not core:
        return None
    normalized: str | None = None
    if _THOUSANDS_GROUPED_RE.fullmatch(core):
        normalized = re.sub(r"[.,]", "", core)
    elif _MIXED_EU_DECIMAL_RE.fullmatch(core):
        normalized = core.replace(".", "").replace(",", ".")
    elif _MIXED_US_DECIMAL_RE.fullmatch(core):
        normalized = core.replace(",", "")
    elif _SIMPLE_DECIMAL_RE.fullmatch(core):
        normalized = core.replace(",", ".")
    elif core.isdigit():
        normalized = core
    if normalized is None:
        return None
    try:
        return Decimal(normalized)
    except InvalidOperation:
        return None


def _decimal_to_canonical_str(val: Decimal) -> str:
    if val == val.to_integral_value():
        return str(int(val))
    return format(val.normalize(), "f")


def _is_thousands_grouped_number(core: str, *, has_pct: bool) -> bool:
    """Return True for thousands-grouped integers, excluding 3-decimal percentages like 99.999% or 1.500%."""
    if not _THOUSANDS_GROUPED_RE.fullmatch(core):
        return False
    if has_pct and (core.count(".") + core.count(",")) == 1:
        return False
    return True


def _normalize_number_variants(token: str) -> set[str]:
    compact = re.sub(r"\s+", "", token.strip())
    has_pct = compact.endswith("%")
    core = compact.rstrip("%")
    variants: set[str] = {compact, core}
    # Only strip separators for genuine thousands-grouped integers (e.g. 1.000.000 / 1,000),
    # NEVER turn decimals like 3.5 into 35, 0.5 into 05, or 3-decimal percentages like 99.999% into 99999%!
    if _is_thousands_grouped_number(core, has_pct=has_pct):
        digits_only = re.sub(r"[.,]", "", core)
        val = int(digits_only)
        variants.update({digits_only, f"{val:,}", f"{val:,}".replace(",", ".")})
    elif (m_eu := _MIXED_EU_DECIMAL_RE.fullmatch(core)) is not None:
        int_digits = core.split(",", 1)[0].replace(".", "")
        frac = m_eu.group(1)
        val_int = int(int_digits)
        us_int = f"{val_int:,}"
        eu_int = us_int.replace(",", ".")
        variants.update(
            {
                f"{int_digits}.{frac}",
                f"{int_digits},{frac}",
                f"{us_int}.{frac}",
                f"{eu_int},{frac}",
            }
        )
        trimmed = frac.rstrip("0")
        if trimmed:
            variants.update(
                {
                    f"{int_digits}.{trimmed}",
                    f"{int_digits},{trimmed}",
                    f"{us_int}.{trimmed}",
                    f"{eu_int},{trimmed}",
                }
            )
        else:
            variants.update({int_digits, us_int, eu_int})
    elif (m_us := _MIXED_US_DECIMAL_RE.fullmatch(core)) is not None:
        int_digits = core.split(".", 1)[0].replace(",", "")
        frac = m_us.group(1)
        val_int = int(int_digits)
        us_int = f"{val_int:,}"
        eu_int = us_int.replace(",", ".")
        variants.update(
            {
                f"{int_digits}.{frac}",
                f"{int_digits},{frac}",
                f"{us_int}.{frac}",
                f"{eu_int},{frac}",
            }
        )
        trimmed = frac.rstrip("0")
        if trimmed:
            variants.update(
                {
                    f"{int_digits}.{trimmed}",
                    f"{int_digits},{trimmed}",
                    f"{us_int}.{trimmed}",
                    f"{eu_int},{trimmed}",
                }
            )
        else:
            variants.update({int_digits, us_int, eu_int})
    elif (m_dec := _SIMPLE_DECIMAL_RE.fullmatch(core)) is not None:
        int_part, frac_part = m_dec.group(1), m_dec.group(2)
        variants.update({f"{int_part}.{frac_part}", f"{int_part},{frac_part}"})
        trimmed = frac_part.rstrip("0")
        if trimmed:
            variants.update({f"{int_part}.{trimmed}", f"{int_part},{trimmed}"})
        else:
            variants.add(int_part)
    elif core.isdigit() and len(core) >= (7 if has_pct else 4):
        val = int(core)
        variants.add(f"{val:,}")
        variants.add(f"{val:,}".replace(",", "."))

    if has_pct:
        pct_variants = {f"{v}%" for v in variants if v and not v.endswith("%")}
        variants.update(pct_variants)
    return {v for v in variants if v}


def _extract_scaled_unit_values(corpus: str) -> set[Decimal]:
    values: set[Decimal] = set()
    for m in _SCALED_UNIT_TOKEN_RE.finditer(corpus or ""):
        base = _parse_number_decimal(m.group(1))
        mult = _VI_UNIT_MULTIPLIERS.get(m.group(2).lower())
        if base is not None and mult is not None:
            values.add((base * mult).normalize())
    return values


def _extract_corpus_calendar_dates(corpus: str) -> set[_iso_date]:
    dates: set[_iso_date] = set()
    for m in _CORPUS_ISO_DATE_RE.finditer(corpus or ""):
        try:
            dates.add(_iso_date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            continue
    for m in _CORPUS_DMY_DATE_RE.finditer(corpus or ""):
        try:
            dates.add(_iso_date(int(m.group(3)), int(m.group(2)), int(m.group(1))))
        except ValueError:
            continue
    for m in _CORPUS_VI_DATE_RE.finditer(corpus or ""):
        try:
            dates.add(_iso_date(int(m.group(3)), int(m.group(2)), int(m.group(1))))
        except ValueError:
            continue
    return dates


def _grounded_date_spans(text: str, corpus_dates: set[_iso_date]) -> list[tuple[int, int]]:
    """Return character spans in ``text`` that represent a calendar date present in ``corpus_dates``."""
    if not text or not corpus_dates:
        return []
    spans: list[tuple[int, int]] = []
    for m in _CORPUS_ISO_DATE_RE.finditer(text):
        try:
            if _iso_date(int(m.group(1)), int(m.group(2)), int(m.group(3))) in corpus_dates:
                spans.append((m.start(), m.end()))
        except ValueError:
            continue
    for m in _CORPUS_DMY_DATE_RE.finditer(text):
        try:
            if _iso_date(int(m.group(3)), int(m.group(2)), int(m.group(1))) in corpus_dates:
                spans.append((m.start(), m.end()))
        except ValueError:
            continue
    for m in _CORPUS_VI_DATE_RE.finditer(text):
        try:
            if _iso_date(int(m.group(3)), int(m.group(2)), int(m.group(1))) in corpus_dates:
                spans.append((m.start(), m.end()))
        except ValueError:
            continue
    day_months = {(d.day, d.month) for d in corpus_dates}
    for m in _SHORT_DM_DATE_RE.finditer(text):
        day, month = int(m.group(1)), int(m.group(2))
        if (day, month) in day_months:
            spans.append((m.start(), m.end()))
    for m in _SHORT_VI_DM_DATE_RE.finditer(text):
        day, month = int(m.group(1)), int(m.group(2))
        if (day, month) in day_months:
            spans.append((m.start(), m.end()))
    return spans


def _token_in_spans(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(span_start <= start and end <= span_end for span_start, span_end in spans)


def _match_trailing_unit_scaled(raw_num: str, trailing_text: str, corpus: str) -> bool:
    m_unit = _VI_UNIT_SUFFIX_RE.match(trailing_text or "")
    if not m_unit:
        return False
    base = _parse_number_decimal(raw_num)
    mult = _VI_UNIT_MULTIPLIERS.get(m_unit.group(1).lower())
    if base is None or mult is None:
        return False
    scaled = (base * mult).normalize()
    scaled_str = _decimal_to_canonical_str(scaled)
    if _number_matches_passage_boundary(scaled_str, False, corpus):
        return True
    return scaled in _extract_scaled_unit_values(corpus)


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
    for num in _extract_document_citation_numbers(answer or ""):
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

    # Ignore numeric tokens that are pure prose citation markers like [12], [1, 2], or [1, R1]
    text_no_cites = _strip_prose_citation_brackets(answer or "")
    suspect: list[str] = []
    if combined_evidence.strip():
        corpus_dates = _extract_corpus_calendar_dates(combined_evidence)
        seen_num: set[str] = set()
        if op_map:
            text_for_op_nums = _LIST_ENUM_PREFIX_RE.sub("", text_no_cites)
            date_spans = _grounded_date_spans(text_for_op_nums, corpus_dates)
            for m in _ALL_NUM_TOKEN_RE.finditer(text_for_op_nums):
                full_tok = m.group(0).strip()
                if not full_tok or full_tok in seen_num:
                    continue
                if _token_in_spans(m.start(), m.end(), date_spans):
                    continue
                has_pct = full_tok.endswith("%")
                raw_num = full_tok.rstrip("%").strip()
                if not raw_num:
                    continue
                if not has_pct and _match_trailing_unit_scaled(
                    raw_num, text_for_op_nums[m.end() :], combined_evidence
                ):
                    continue
                seen_num.add(full_tok)
                if _is_grounded_operational_number(raw_num, has_pct, combined_evidence):
                    continue
                suspect.append(full_tok)
        else:
            date_spans = _grounded_date_spans(text_no_cites, corpus_dates)
            for m in _SIGNIFICANT_NUM_RE.finditer(text_no_cites):
                full_tok = m.group(0).strip()
                if not full_tok or full_tok in seen_num:
                    continue
                if _token_in_spans(m.start(), m.end(), date_spans):
                    continue
                has_pct = full_tok.endswith("%")
                raw_num = full_tok.rstrip("%").strip()
                if not raw_num:
                    continue
                if not has_pct and _match_trailing_unit_scaled(
                    raw_num, text_no_cites[m.end() :], combined_evidence
                ):
                    continue
                seen_num.add(full_tok)
                if _number_matches_passage_boundary(raw_num, has_pct, combined_evidence):
                    continue
                if has_pct and _number_matches_passage_boundary(
                    raw_num, False, combined_evidence, pct_semantics=True
                ):
                    continue
                suspect.append(full_tok)

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split((answer or "").strip()) if s.strip()]
    absence_count = 0
    substantive_count = 0
    substantive_cited_count = 0
    valid_set = set(valid_nums)
    session_ref_set = {k.upper() for k in session_evidence_by_ref}
    op_ref_set = set(op_map.keys())
    for sent in sentences:
        sent_has_valid_cite = (
            any(n in valid_set for n in _extract_document_citation_numbers(sent))
            or any(r in session_ref_set for r in _extract_bracket_refs(sent, "S"))
            or any(r in op_ref_set for r in _extract_bracket_refs(sent, "R"))
        )
        # Only split comma-free contrast clauses ("SLA là 99.9% [1] nhưng tài liệu không nêu...")
        # when the sentence carries a valid citation; uncited pure refusals that concede mention
        # ("Tài liệu có đề cập nhưng không có đủ thông tin.") stay unified unless punctuation-split.
        if sent_has_valid_cite:
            clauses = [c.strip() for c in _CLAUSE_CONTRAST_SPLIT_RE.split(sent) if c.strip()]
        else:
            clauses = [sent]
        for clause in clauses:
            clause_has_valid_cite = (
                any(n in valid_set for n in _extract_document_citation_numbers(clause))
                or any(r in session_ref_set for r in _extract_bracket_refs(clause, "S"))
                or any(r in op_ref_set for r in _extract_bracket_refs(clause, "R"))
            )
            m_abs = _META_ABSENCE_RE.search(clause)
            if m_abs:
                has_corpus_refusal_scope = bool(_CORPUS_REFUSAL_MARKER_RE.search(clause))
                subject_prefix = re.sub(
                    r"[^\wÀ-ỹĐđ]+", " ", _strip_prose_citation_brackets(clause[: m_abs.start()])
                ).strip()
                # Truthful cited negative-finding about a concrete entity/report
                # (e.g. "Báo cáo sprint 3 không có thông tin về blocker [R1].") is NOT a pure refusal.
                is_absence = has_corpus_refusal_scope or not (
                    clause_has_valid_cite and len(subject_prefix) >= 4
                )
            else:
                is_absence = False

            if is_absence:
                absence_count += 1
            else:
                if clause_has_valid_cite:
                    substantive_cited_count += 1
                if len(_strip_prose_citation_brackets(clause).strip()) >= 10:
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


# Only genuine empty containers ground an implicit 0 / 0% — NEVER non-empty JSON objects/arrays!
_SPARSE_COLLECTION_RE = re.compile(r"\[\s*\]|\{\s*\}")
_EXPLICIT_ZERO_FLOAT_RE = re.compile(r"(?<!\d)(?<!\d[.,])0[.,]0+(?!\d)(?![.,]\d)")
_NUMERIC_LITERAL_RE = re.compile(r"(?<!\w)(\d+(?:\.\d+)?)(?!\w)")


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
    if target < 0.0:
        return False
    decimals = len(norm.split(".", 1)[1]) if "." in norm else 0
    if decimals > 2:
        return False
    # 1) Direct numeric match (e.g. Python sandbox computed `{"ty_le": 64.9}` without '%' sign).
    if decimals > 0 and _number_matches_passage_boundary(raw_num, False, corpus):
        return True
    # 2) Strip ISO timestamps/dates so calendar components (2026, 11, 15, 00:00:00) never pollute ratio counts.
    cleaned_corpus = _ISO_DATETIME_OR_DATE_RE.sub(" ", corpus or "")
    ints: list[int] = []
    counts: dict[int, int] = {}
    for m in _NUMERIC_LITERAL_RE.finditer(cleaned_corpus):
        tok = m.group(1)
        if "." in tok:
            continue
        if len(tok) > 1 and tok.startswith("0"):
            continue
        val = int(tok)
        if val < 0:
            continue
        # Exclude 4-digit calendar years (1900..2100) and long IDs (>= 100_000) from ratio arithmetic.
        if 1900 <= val <= 2100 or val >= 100_000:
            continue
        counts[val] = counts.get(val, 0) + 1
        if counts[val] == 1:
            ints.append(val)
    has_zero_signal = (
        0 in counts
        or bool(_EXPLICIT_ZERO_FLOAT_RE.search(cleaned_corpus))
        or bool(_SPARSE_COLLECTION_RE.search(corpus or ""))
    )
    if target == 0.0:
        return has_zero_signal
    for b in ints:
        if b < 1:
            continue
        for a in ints:
            if a < 1:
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
    if raw_num in {"0", "0.0", "0.00", "0,0", "0,00"} and _SPARSE_COLLECTION_RE.search(corpus):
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
    corpus_dates = _extract_corpus_calendar_dates(union_corpus)

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split((answer or "").strip()) if s.strip()]
    unmatched: list[str] = []

    for sent in sentences:
        refs = [r for r in _extract_bracket_refs(sent, "R") if r in op_map]
        if refs or check_all_sentences:
            corpus = union_corpus
        else:
            continue
        stripped = _LIST_ENUM_PREFIX_RE.sub("", _strip_prose_citation_brackets(sent))
        date_spans = _grounded_date_spans(stripped, corpus_dates)
        for num_match in _ALL_NUM_TOKEN_RE.finditer(stripped):
            full_tok = num_match.group(0).strip()
            if _token_in_spans(num_match.start(), num_match.end(), date_spans):
                continue
            has_pct = full_tok.endswith("%")
            raw_num = full_tok.rstrip("%").strip()
            if not raw_num:
                continue
            if not has_pct and _match_trailing_unit_scaled(raw_num, stripped[num_match.end() :], corpus):
                continue
            if _is_grounded_operational_number(raw_num, has_pct, corpus):
                continue
            if full_tok not in unmatched:
                unmatched.append(full_tok)

    return (len(unmatched) == 0, tuple(unmatched[:8]))


_FAST_PASS_WORD_RE = re.compile(r"[a-zA-ZÀ-ỹĐđ]{2,}")
_SINGLE_UPPER_LABEL_RE = re.compile(r"(?<![a-zA-ZÀ-ỹĐđ0-9_])([A-Z])(?![a-zA-ZÀ-ỹĐđ0-9_])")
_VIETNAMESE_DIACRITIC_RE = re.compile(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.IGNORECASE)
_CONTINUOUS_SCRIPT_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af\u0e00-\u0e7f\u1780-\u17ff]"
)
_ALL_NUM_TOKEN_RE = re.compile(r"(?<!\[)\b\d+(?:[.,]\d+)*(\s*%)?(?!\])")
_CLAUSE_AFTER_CITE_SPLIT_RE = re.compile(r"(?<=\])\s*[,;]\s*")
_FAST_PASS_STOPWORDS = frozenset(
    {
        "là",
        "của",
        "cho",
        "với",
        "trong",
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
        "còn",
        "đã",
        "đang",
        "sẽ",
        "rằng",
        "the",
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
_NEGATION_PARITY_RE = re.compile(
    r"\b(?:không|chưa|chẳng|cấm|nghiêm\s+cấm|miễn|ngoại\s+trừ|trừ\s+khi|trừ\s+trường\s+hợp|"
    r"not|never|no|cannot|can't|without|prohibited|forbidden|unless)\b",
    re.IGNORECASE,
)
_DIRECTIONAL_POLARITY_RE = re.compile(
    r"(?:"
    r"\b(?:trên|dưới|tăng|giảm|tối\s+thiểu|tối\s+đa|ít\s+nhất|nhiều\s+nhất|"
    r"không\s+quá|không\s+dưới|không\s+vượt\s+quá|không\s+ít\s+hơn|không\s+nhiều\s+hơn|vượt\s+quá|"
    r"ít\s+hơn|nhiều\s+hơn|lớn\s+hơn|nhỏ\s+hơn|cao\s+hơn|thấp\s+hơn|trước|sau|"
    r"above|below|over|under|increase[ds]?|increasing|decrease[ds]?|decreasing|"
    r"minimum|maximum|at\s+least|at\s+most|no\s+more\s+than|no\s+less\s+than|not\s+exceed(?:ing)?|exceed(?:s|ing|ed)?|"
    r"more\s+than|less\s+than|greater\s+than|fewer\s+than|"
    r"before|after)\b"
    r"|>=|<=|>|<|≥|≤"
    r")",
    re.IGNORECASE,
)


def _extract_single_upper_labels(text: str) -> set[str]:
    """Extract standalone single-char uppercase option/entity labels (e.g. 'A', 'B' in 'Gói A')."""
    if not text:
        return set()
    has_vi = bool(_VIETNAMESE_DIACRITIC_RE.search(text))
    labels: set[str] = set()
    for m in _SINGLE_UPPER_LABEL_RE.finditer(text):
        ch = m.group(1)
        # Skip sentence-initial English indefinite article "A" or pronoun "I" before lowercase English words.
        if (
            not has_vi
            and ch in {"A", "I"}
            and (m.start() == 0 or bool(re.search(r"[.!?]\s+$", text[: m.start()])))
            and bool(re.match(r"\s+[a-z]{2,}", text[m.end() :]))
        ):
            continue
        labels.add(ch)
    return labels


def _extract_content_words(text: str) -> set[str]:
    words = {
        w
        for w in (m.group(0).lower() for m in _FAST_PASS_WORD_RE.finditer(text or ""))
        if w not in _FAST_PASS_STOPWORDS
    }
    for label in _extract_single_upper_labels(text or ""):
        words.add(label.lower())
    return words


def _number_matches_passage_boundary(
    raw_num: str,
    has_pct: bool,
    passage_text: str,
    *,
    pct_semantics: bool = False,
) -> bool:
    stripped = (raw_num or "").strip()
    if not stripped or not passage_text:
        return False
    treat_as_pct = has_pct or pct_semantics

    # 1) Direct Vietnamese scaled-unit token (e.g. "1,5 triệu", "2 tỷ", "500 nghìn")
    if not treat_as_pct and (m_scaled := _FULL_SCALED_UNIT_RE.fullmatch(stripped)) is not None:
        base = _parse_number_decimal(m_scaled.group(1))
        mult = _VI_UNIT_MULTIPLIERS.get(m_scaled.group(2).lower())
        if base is not None and mult is not None:
            scaled = (base * mult).normalize()
            scaled_str = _decimal_to_canonical_str(scaled)
            if _number_matches_passage_boundary(scaled_str, False, passage_text):
                return True
            if scaled in _extract_scaled_unit_values(passage_text):
                return True
        return False

    # 2) Direct calendar date string equivalence (ISO <-> Vietnamese/slash/dash dates)
    if not treat_as_pct and ("/" in stripped or "-" in stripped):
        corpus_dates = _extract_corpus_calendar_dates(passage_text)
        if corpus_dates and _grounded_date_spans(stripped, corpus_dates):
            return True

    # 3) Standard / decimal-comma / thousands-grouped boundary match
    variants = set(_normalize_number_variants(f"{stripped}%" if treat_as_pct else stripped))
    for v in variants:
        if v.endswith("%"):
            continue
        is_decimal = ("." in v or "," in v) and not _is_thousands_grouped_number(
            v, has_pct=treat_as_pct
        )
        if has_pct:
            if v.isdigit():
                zero_opt = r"(?:[.,]0+)?"
            elif is_decimal:
                zero_opt = r"0*"
            else:
                zero_opt = ""
            pat = rf"(?<!\d)(?<!\d[.,]){re.escape(v)}{zero_opt}\s*%"
        else:
            if v.isdigit():
                zero_opt = r"(?:[.,]0+)?"
            elif is_decimal:
                zero_opt = r"0*"
            else:
                zero_opt = ""
            pat = rf"(?<!\d)(?<!\d[.,]){re.escape(v)}{zero_opt}(?!\d)(?![.,]\d)"
        if re.search(pat, passage_text):
            return True

    # 4) Reverse Vietnamese unit scaling: expanded number ("1.500.000") matching scaled form ("1,5 triệu") in passage
    if not treat_as_pct:
        parsed_val = _parse_number_decimal(stripped)
        if parsed_val is not None and parsed_val >= Decimal("1000"):
            if parsed_val.normalize() in _extract_scaled_unit_values(passage_text):
                return True
    return False


def can_fast_pass_claim_audit(
    *,
    query: str,
    answer: str,
    evidence_by_n: Mapping[int, str],
    evidence_meta_by_n: Mapping[int, str] | None = None,
    structured_meta_by_n: Mapping[int, Mapping[str, Any]] | None = None,
    session_evidence_by_ref: Mapping[str, str] | None = None,
    search_context_called: bool = False,
) -> bool:
    """0ms deterministic post-generation gate.

    Returns True ONLY when every substantive clause in ``answer`` is explicitly cited
    to a retrieved ``evidence_by_n`` passage, passes strict boundary numeric + negation
    parity + directional/comparative parity + single-letter label parity + >=70% lexical
    grounding checks, covers query terms, and has zero conflict/supersession risk.
    """
    if not search_context_called or not (answer or "").strip() or not evidence_by_n:
        return False
    norm_query = unicodedata.normalize("NFC", query or "")
    norm_answer = unicodedata.normalize("NFC", answer or "")
    norm_evidence = {
        k: unicodedata.normalize("NFC", str(v or "")) for k, v in evidence_by_n.items()
    }
    sess_map = session_evidence_by_ref or {}
    if sess_map or _extract_bracket_refs(norm_answer, "S"):
        return False

    meta_map = evidence_meta_by_n or {}
    structured_map = structured_meta_by_n or {}
    pre = run_deterministic_pre_audit(
        answer=norm_answer,
        evidence_by_n=norm_evidence,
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
        if n in structured_map and structured_map[n] is not None:
            if has_risky_evidence_metadata(structured_map[n]):
                return False
        elif has_risky_evidence_metadata(meta_map.get(n)):
            return False

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(norm_answer.strip()) if s.strip()]
    if not sentences:
        return False

    verified_clause_count = 0
    all_cited_passages: list[str] = []
    for sent in sentences:
        if _META_ABSENCE_RE.search(sent):
            return False
        clauses = [c.strip() for c in _CLAUSE_AFTER_CITE_SPLIT_RE.split(sent) if c.strip()]
        for clause in clauses:
            clean_clause = _strip_prose_citation_brackets(clause).strip()
            if not clean_clause:
                continue
            cited_ns = [n for n in _extract_document_citation_numbers(clause) if n in norm_evidence]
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

            # Continuous scripts (CJK/Thai/Khmer) cannot be reliably checked by Latin word boundaries
            if _CONTINUOUS_SCRIPT_RE.search(clean_clause):
                return False

            cited_body = norm_evidence.get(cited_ns[0], "")
            all_cited_passages.append(cited_body)

            corpus_dates = _extract_corpus_calendar_dates(cited_body)
            date_spans = _grounded_date_spans(clean_clause, corpus_dates)
            for num_match in _ALL_NUM_TOKEN_RE.finditer(clean_clause):
                if _token_in_spans(num_match.start(), num_match.end(), date_spans):
                    continue
                full_tok = num_match.group(0).strip()
                has_pct = full_tok.endswith("%")
                raw_num = full_tok.rstrip("%").strip()
                if not has_pct and _match_trailing_unit_scaled(
                    raw_num, clean_clause[num_match.end() :], cited_body
                ):
                    continue
                if not _number_matches_passage_boundary(raw_num, has_pct, cited_body):
                    return False

            clause_negs = [
                " ".join(m.group(0).lower().split()) for m in _NEGATION_PARITY_RE.finditer(clean_clause)
            ]
            passage_negs = [
                " ".join(m.group(0).lower().split()) for m in _NEGATION_PARITY_RE.finditer(cited_body)
            ]
            if clause_negs != passage_negs:
                return False

            clause_dirs = [
                " ".join(m.group(0).lower().split()) for m in _DIRECTIONAL_POLARITY_RE.finditer(clean_clause)
            ]
            passage_dirs = [
                " ".join(m.group(0).lower().split()) for m in _DIRECTIONAL_POLARITY_RE.finditer(cited_body)
            ]
            if clause_dirs != passage_dirs:
                return False

            clause_labels = _extract_single_upper_labels(clean_clause)
            if clause_labels:
                passage_labels = _extract_single_upper_labels(cited_body)
                if not (clause_labels <= passage_labels):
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

    query_words = _extract_content_words(norm_query)
    if len(query_words) >= 4:
        combined_answer_and_ev = _extract_content_words(
            f"{_strip_prose_citation_brackets(norm_answer)}\n" + "\n".join(all_cited_passages)
        )
        if (len(query_words & combined_answer_and_ev) / len(query_words)) < 0.40:
            return False

    return True


def _allocate_fair_budgets(needs: list[int], total_budget: int) -> list[int]:
    """Max-min fair water-filling allocation across positive item/channel needs."""
    n = len(needs)
    if n == 0 or total_budget <= 0:
        return [0] * n
    allocated = [0] * n
    remaining = total_budget
    unresolved = [idx for idx, need in enumerate(needs) if need > 0]
    while unresolved and remaining > 0:
        share = remaining // len(unresolved)
        if share <= 0:
            for idx in unresolved:
                if remaining <= 0:
                    break
                allocated[idx] += 1
                remaining -= 1
            break
        satisfied = [idx for idx in unresolved if needs[idx] - allocated[idx] <= share]
        if not satisfied:
            for idx in unresolved:
                allocated[idx] += share
            remaining -= share * len(unresolved)
            for idx in unresolved:
                if remaining <= 0:
                    break
                allocated[idx] += 1
                remaining -= 1
            break
        for idx in satisfied:
            delta = needs[idx] - allocated[idx]
            allocated[idx] += delta
            remaining -= delta
        unresolved = [idx for idx in unresolved if idx not in satisfied]
    return allocated


def _format_channel_entries(entries: list[tuple[str, str]], channel_budget: int) -> list[str]:
    if not entries or channel_budget <= 0:
        return []
    raw_needs = [len(prefix) + len(body) + 1 for prefix, body in entries]
    item_budgets = _allocate_fair_budgets(raw_needs, channel_budget)
    lines: list[str] = []
    for (prefix, body), budget in zip(entries, item_budgets, strict=True):
        if budget <= 0:
            continue
        avail_body = budget - len(prefix) - 1
        if avail_body <= 0:
            if len(prefix) + 1 <= budget:
                lines.append(prefix.rstrip())
            continue
        if len(body) > avail_body:
            body = body[: max(1, avail_body - 1)].rstrip() + "…"
        lines.append(f"{prefix}{body}")
    return lines


def _format_evidence_for_critic(
    evidence_by_n: Mapping[int, str],
    evidence_meta_by_n: Mapping[int, str],
    session_evidence_by_ref: Mapping[str, str],
    operational_evidence_by_ref: Mapping[str, str] | None = None,
    *,
    max_total_chars: int | None = None,
) -> str:
    op_map = operational_evidence_by_ref or {}
    doc_entries: list[tuple[str, str]] = []
    for n in sorted(evidence_by_n):
        body = (evidence_by_n[n] or "").strip()
        if not body:
            continue
        label = (evidence_meta_by_n.get(n) or "").strip()
        prefix = f"[{n}] {label}: " if label else f"[{n}] "
        doc_entries.append((prefix, body))

    sess_entries: list[tuple[str, str]] = []
    for ref, text in session_evidence_by_ref.items():
        snippet = (text or "").strip()
        if snippet:
            sess_entries.append((f"[{ref}] ", snippet))

    op_entries: list[tuple[str, str]] = []
    for ref, text in op_map.items():
        snippet = (text or "").strip()
        if snippet:
            op_entries.append((f"[{ref}] (Live Operational Data): ", snippet))

    if not doc_entries and not sess_entries and not op_entries:
        return ""

    total_budget = max_total_chars if max_total_chars is not None else _critic_max_evidence_chars()
    # Water-fill across active channels (prioritizing op & session on tiny remainders)
    # so long document excerpts can NEVER starve or drop [R#] or [S#] records.
    channels = [op_entries, sess_entries, doc_entries]
    channel_needs = [sum(len(prefix) + len(body) + 1 for prefix, body in ch) for ch in channels]
    op_budget, sess_budget, doc_budget = _allocate_fair_budgets(channel_needs, total_budget)

    lines: list[str] = []
    lines.extend(_format_channel_entries(doc_entries, doc_budget))
    lines.extend(_format_channel_entries(sess_entries, sess_budget))
    lines.extend(_format_channel_entries(op_entries, op_budget))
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
                timeout=_critic_verifier_timeout_seconds(),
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
                timeout=_critic_repair_timeout_seconds(),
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
                timeout=_critic_repair_timeout_seconds(),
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
    structured_meta_by_n: Mapping[int, Mapping[str, Any]] | None = None,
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
    if structured_meta_by_n:
        for n, smeta in structured_meta_by_n.items():
            if not isinstance(smeta, Mapping) or not has_risky_evidence_metadata(smeta):
                continue
            existing_label = (mutable_meta.get(n) or "").strip()
            nested_meta = smeta.get("_verifier_meta")
            meta_src = nested_meta if isinstance(nested_meta, Mapping) else smeta
            flags: list[str] = []
            if meta_src.get("is_superseded"):
                flags.append("superseded")
            c_status = str(meta_src.get("conflict_status") or "").strip().upper()
            if c_status and c_status not in {"NONE", "RESOLVED", "AUTHORITY_OVERRIDE"}:
                flags.append(c_status.lower())
            tag = f"[risk:{','.join(flags)}]" if flags else "[risk]"
            if tag not in existing_label:
                mutable_meta[n] = f"{existing_label} {tag}".strip()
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

    # V1-MISS-08: Never allow Critic "supported" fast-exit to silently pass fabricated operational
    # numbers flagged by deterministic numeric audit without 1 surgical trim/repair pass.
    op_suspect_guard = bool(op_map and pre_audit.suspect_numbers)
    if audit.verdict == "supported" and not pre_audit.looks_like_pure_refusal and not op_suspect_guard:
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
        audit.verdict == "partial"
        or audit.suggested_action == "trim_claims"
        or op_suspect_guard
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

    audit_for_repair = audit
    if op_suspect_guard and not audit.unsupported_claims:
        audit_for_repair = replace(
            audit,
            unsupported_claims=(
                f"Unverified operational figures not present in Cited Evidence: {', '.join(pre_audit.suspect_numbers)}",
            ),
        )

    updated_block = _format_evidence_for_critic(
        mutable_ev, mutable_meta, session_evidence_by_ref, op_map
    )
    revised = await _revise_answer_with_evidence(
        llm,
        query=query,
        previous_answer=answer,
        evidence_block=updated_block,
        audit=audit_for_repair,
        mode=repair_mode,
    )
    if not revised:
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason=(
                "unsupported_claim"
                if (audit.verdict == "unsupported" or op_suspect_guard)
                else "insufficient_evidence"
            ),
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
