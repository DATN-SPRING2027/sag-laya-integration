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
from collections.abc import Awaitable, Callable, Mapping, Sequence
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
# (distinct from substantive legal/governance rules like "cơ quan không bị cấm tuyệt đối"
# or "phiên bản 3.0 chưa được phê duyệt").
_META_ABSENCE_RE = re.compile(
    r"(?:"
    r"không có (?:đủ )?(?:thông tin|bằng chứng|dữ liệu)"
    r"|không chứa (?:đủ )?(?:thông tin|bằng chứng|dữ liệu)"
    r"|không tìm thấy (?:thông tin|bằng chứng|tài liệu|dữ liệu)"
    r"|đều không (?:đề cập|nêu|chứa|có thông tin|cung cấp)"
    r"|(?:tài liệu|văn bản|đoạn trích|cơ sở tri thức|nguồn)[^.!?\n]{0,110}"
    r"(?:không|chưa) (?:đề cập|nêu rõ|nêu|chứa|có thông tin|cung cấp|công bố|định nghĩa)"
    r"|không được (?:nêu|đề cập|ghi nhận|trình bày|công bố|công khai|định nghĩa)(?: rõ(?: ràng)?)? trong"
    r"|chưa được (?:công bố|công khai|ghi rõ|nêu rõ)(?: rõ(?: ràng)?)?(?: trong| hoặc)?"
    r"|không có (?:giá trị|ngưỡng|thông số|thông tin chính thức|bằng chứng)(?: cụ thể)? nào"
    r"|không cung cấp (?:ngưỡng|giá trị|thông số|thông tin) cụ thể"
    r"|không có thông tin chính thức trong"
    r"|does not contain (?:enough|sufficient)"
    r"|not (?:enough|sufficient) (?:traceable )?evidence"
    r"|insufficient evidence"
    r"|cannot verify"
    r"|no (?:information|evidence|data|mention) (?:about|regarding|on|for|found|in)"
    r"|(?:is|are) not (?:explicitly |publicly |clearly )?(?:documented|specified|stated|defined|provided|disclosed|published)"
    r"|not (?:explicitly |publicly |clearly )?(?:documented|specified|stated|defined|provided|disclosed|published) in (?:the )?(?:available|provided|retrieved|cited|current|existing)"
    r"|remain(?:s)? unavailable in (?:the )?(?:cited|available|provided|retrieved)"
    r"|no (?:direct |explicit |specific )?(?:mapping|table|configuration|values?|thresholds?|cutoffs?|details?|record)[^.!?\n]{0,180}(?:is provided|are provided|found|available|in the (?:retrieved|provided|available|cited))"
    r"|no other (?:document|record|source|excerpt)[^.!?\n]{0,90}(?:contains?|provides?|specifies?|mentions?)"
    r"|(?:available|provided|retrieved|cited) (?:evidence|documents?|excerpts?|sources?|records?|set|knowledge\s+base)[^.!?\n]{0,120}(?:do|does) not (?:mention|contain|cover|specify|provide|include|state|define|disclose)"
    r"|(?:documents?|excerpts?|sources?|texts?)[^.!?\n]{0,90}"
    r"(?:do|does) not (?:mention|contain|cover|specify|provide|include|state)"
    r"|none of the (?:documents?|excerpts?|sources?) (?:mention|contain|cover)"
    r")",
    re.IGNORECASE,
)
_CORPUS_REFUSAL_MARKER_RE = re.compile(
    r"(?:"
    r"tài liệu|văn bản|đoạn trích|cơ sở tri thức|nguồn|bằng chứng"
    r"|không có đủ|không chứa đủ|không tìm thấy|đều không|không được công bố|chưa được công khai|không có thông tin chính thức"
    r"|\b(?:documents?|excerpts?|sources?|texts?|knowledge\s+base|"
    r"available|provided|retrieved|cited|insufficient\s+evidence|not\s+enough|"
    r"does\s+not\s+contain\s+enough|cannot\s+verify|none\s+of\s+the|"
    r"not\s+explicitly\s+documented|remain(?:s)?\s+unavailable)\b"
    r")",
    re.IGNORECASE,
)
_CONCESSIVE_LEAD_RE = re.compile(
    r"^\s*(?:while|although|though|even\s+though|despite|whereas|dù|mặc\s+dù|tuy)\b",
    re.IGNORECASE,
)
_CONCLUSION_LEAD_RE = re.compile(
    r"^\s*(?:therefore|thus|hence|consequently|in\s+summary|in\s+conclusion|overall|"
    r"kết\s+luận|tóm\s+lại|do\s+đó|vì\s+vậy)\b[:,\s]*",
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


AnswerDisposition = Literal[
    "answered",
    "partial_answered",
    "cited_abstention",
    "pure_abstention",
]


@dataclass(frozen=True, slots=True)
class DeterministicPreAudit:
    valid_citation_numbers: tuple[int, ...]
    invalid_citation_numbers: tuple[int, ...]
    suspect_numbers: tuple[str, ...]
    looks_like_pure_refusal: bool


@dataclass(frozen=True, slots=True)
class AnswerDispositionResult:
    """Canonical W35-07 disposition distinguishing answered, partial, cited abstention, and pure abstention."""

    disposition: AnswerDisposition
    answer_status: Literal["answered", "no_answer"]
    no_answer_reason: str | None
    partial: bool = False
    reason: str = ""


@dataclass(frozen=True, slots=True)
class FastPassDecision:
    """Detailed outcome of the W35-06 windowed deterministic Fast-Pass gate."""

    eligible: bool
    reject_reason: str | None = None
    verified_clauses: int = 0
    max_citations_per_clause: int = 0
    min_clause_overlap: float = 0.0
    aligned_windows_used: int = 0


@dataclass(frozen=True, slots=True)
class ClaimAuditResult:
    verdict: Literal["supported", "partial", "unsupported", "insufficient"]
    unsupported_claims: tuple[str, ...]
    missing_info: tuple[str, ...]
    suggested_action: Literal["none", "expand_unit", "search_more", "trim_claims"]
    target_unit_ref: str | None = None
    followup_query: str | None = None
    reason: str = ""
    answer_disposition: AnswerDisposition | None = None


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
    answer_disposition: AnswerDisposition = "answered"
    abstention_explanation: str | None = None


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


_MARKDOWN_DECORATION_RE = re.compile(r"^[>\s#*+-]+|[*_`]+")
_PURE_HEADING_RE = re.compile(r"^\s*(?:#{1,6}\s+[^\n]{1,60}|(?:\*\*|__)?[^.!?\n]{1,48}(?:\*\*|__)?:\s*)$")


def _strip_markdown_framing(text: str) -> str:
    cleaned = re.sub(r"^\s*(?:>\s*)?(?:#{1,6}\s*)?", "", text or "")
    cleaned = re.sub(r"\*\*|__", "", cleaned)
    cleaned = re.sub(r"^\s*[-*+]\s+", "", cleaned)
    return cleaned.strip()


def _is_corpus_absence_clause(clause: str, *, clause_has_valid_cite: bool) -> bool:
    plain = _strip_markdown_framing(clause)
    m_abs = _META_ABSENCE_RE.search(plain)
    if not m_abs:
        return False
    has_corpus_refusal_scope = bool(_CORPUS_REFUSAL_MARKER_RE.search(plain))
    subject_prefix = re.sub(
        r"[^\wÀ-ỹĐđ]+", " ", _strip_prose_citation_brackets(plain[: m_abs.start()])
    ).strip()
    return has_corpus_refusal_scope or not (clause_has_valid_cite and len(subject_prefix) >= 4)


def classify_answer_disposition(
    *,
    query: str,
    answer: str,
    evidence_by_n: Mapping[int, str],
    session_evidence_by_ref: Mapping[str, str] = (),  # type: ignore[assignment]
    operational_evidence_by_ref: Mapping[str, str] | None = None,
    critic_verdict: str | None = None,
    critic_disposition: AnswerDisposition | None = None,
) -> AnswerDispositionResult:
    """Canonical W35-07 classifier distinguishing answered, partial_answered, cited_abstention, and pure_abstention.

    Fixes the ``looks_like_pure_refusal`` blind spot where an Agent explicitly abstains on the core
    asked question while citing retrieved documents to explain what neighboring evidence covers
    (e.g. Wave 3 ``qst_0481``, ``qst_0482``, ``qst_0484``), without mislabeling genuine partial
    answers or substantive negative policy findings.
    """
    sess_map = dict(session_evidence_by_ref) if isinstance(session_evidence_by_ref, Mapping) else {}
    op_map = {k.upper(): str(v or "") for k, v in (operational_evidence_by_ref or {}).items() if v}
    norm_answer = unicodedata.normalize("NFC", (answer or "").strip())
    if not norm_answer:
        return AnswerDispositionResult(
            disposition="pure_abstention",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
            partial=False,
            reason="empty_answer",
        )

    pre = run_deterministic_pre_audit(
        answer=norm_answer,
        evidence_by_n=evidence_by_n,
        session_evidence_by_ref=sess_map,
        operational_evidence_by_ref=op_map,
        query=query,
    )
    valid_set = set(pre.valid_citation_numbers)
    sess_set = {k.upper() for k in sess_map}
    op_set = set(op_map)
    has_any_valid_cite = (
        bool(valid_set)
        or any(r in sess_set for r in _extract_bracket_refs(norm_answer, "S"))
        or any(r in op_set for r in _extract_bracket_refs(norm_answer, "R"))
    )

    if pre.looks_like_pure_refusal:
        return AnswerDispositionResult(
            disposition="pure_abstention",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
            partial=False,
            reason="pure_refusal_no_substantive_claims",
        )

    if critic_verdict == "insufficient" or critic_disposition in {"cited_abstention", "pure_abstention"}:
        disp: AnswerDisposition = (
            "cited_abstention"
            if (critic_disposition == "cited_abstention" or has_any_valid_cite)
            else "pure_abstention"
        )
        return AnswerDispositionResult(
            disposition=disp,
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
            partial=False,
            reason="critic_insufficient_or_abstention",
        )

    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(norm_answer) if s.strip()]
    substantive_sentences: list[str] = []
    for raw_sent in raw_sentences:
        if _PURE_HEADING_RE.match(raw_sent) and not _META_ABSENCE_RE.search(raw_sent):
            continue
        plain_no_cite = _strip_markdown_framing(_strip_prose_citation_brackets(raw_sent))
        if len(plain_no_cite) < 8:
            continue
        substantive_sentences.append(raw_sent)

    if not substantive_sentences:
        return AnswerDispositionResult(
            disposition="answered" if has_any_valid_cite else "pure_abstention",
            answer_status="answered" if has_any_valid_cite else "no_answer",
            no_answer_reason=None if has_any_valid_cite else "insufficient_evidence",
            partial=False,
            reason="no_substantive_sentences",
        )

    def _sent_has_cite(txt: str) -> bool:
        return (
            any(n in valid_set for n in _extract_document_citation_numbers(txt))
            or any(r in sess_set for r in _extract_bracket_refs(txt, "S"))
            or any(r in op_set for r in _extract_bracket_refs(txt, "R"))
        )

    def _analyze_sentence(sent: str) -> tuple[bool, bool, bool]:
        """Return (is_absence_dominant, has_non_concessive_cited_claim, is_conclusion)."""
        plain = _strip_markdown_framing(sent)
        is_conclusion = bool(_CONCLUSION_LEAD_RE.match(plain))
        body_for_check = _CONCLUSION_LEAD_RE.sub("", plain).strip() if is_conclusion else plain
        sent_cited = _sent_has_cite(sent)
        is_concessive = bool(_CONCESSIVE_LEAD_RE.match(body_for_check))

        clauses = (
            [c.strip() for c in _CLAUSE_CONTRAST_SPLIT_RE.split(sent) if c.strip()]
            if sent_cited
            else [sent]
        )
        clause_abs_flags: list[bool] = []
        non_concessive_cited = False
        for idx_c, cl in enumerate(clauses):
            cl_cited = _sent_has_cite(cl)
            cl_abs = _is_corpus_absence_clause(cl, clause_has_valid_cite=cl_cited)
            clause_abs_flags.append(cl_abs)
            if cl_cited and not cl_abs:
                cl_plain = _strip_markdown_framing(cl)
                # Concessive context framing ("While the ticket [1] confirms X, it does not state Y")
                # explains what neighboring evidence says rather than answering the core question.
                if not (idx_c == 0 and (is_concessive or bool(_CONCESSIVE_LEAD_RE.match(cl_plain)))):
                    non_concessive_cited = True

        full_abs = _is_corpus_absence_clause(body_for_check, clause_has_valid_cite=sent_cited)
        # Lead/sentence is absence-dominant when its main clause asserts corpus/document absence
        # (including concessive "While [1] confirms X, it does not specify Y" or "X is not documented, dù Y").
        first_clause_abs = bool(clause_abs_flags and clause_abs_flags[0])
        any_clause_abs = any(clause_abs_flags)
        if is_concessive and any_clause_abs:
            return (True, False, is_conclusion)
        if first_clause_abs:
            return (True, False, is_conclusion)
        if full_abs and not non_concessive_cited:
            return (True, False, is_conclusion)
        # Sentences with trailing contrast absence ("A [1], nhưng không có giá trị cụ thể nào...")
        # still report both: not absence-dominant alone, but counted as partial/absence signal.
        return (False, non_concessive_cited, is_conclusion)

    sent_analyses = [_analyze_sentence(s) for s in substantive_sentences]
    lead_is_absence = sent_analyses[0][0]
    any_conclusion_absence = any(abs_dom and is_concl for abs_dom, _nc, is_concl in sent_analyses)
    last_is_absence = sent_analyses[-1][0]
    conclusion_is_absence = any_conclusion_absence or last_is_absence

    absence_sent_count = 0
    any_absence_marker_count = 0
    non_concessive_cited_count = 0
    for s, (abs_dom, has_nc_cited, _is_concl) in zip(substantive_sentences, sent_analyses, strict=True):
        if abs_dom:
            absence_sent_count += 1
            any_absence_marker_count += 1
        else:
            if _is_corpus_absence_clause(s, clause_has_valid_cite=_sent_has_cite(s)):
                any_absence_marker_count += 1
            if has_nc_cited:
                non_concessive_cited_count += 1

    # Cited abstention: the answer explicitly declares up front (or as its main/concluding finding)
    # that the core asked fact is absent from available sources, using [n] citations solely to
    # describe neighboring/related context that lacks the requested answer.
    if lead_is_absence and (
        absence_sent_count >= 2
        or conclusion_is_absence
        or non_concessive_cited_count == 0
        or any_absence_marker_count >= non_concessive_cited_count
    ):
        return AnswerDispositionResult(
            disposition="cited_abstention" if has_any_valid_cite else "pure_abstention",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
            partial=False,
            reason="lead_abstention_core_fact_absent",
        )

    if (
        absence_sent_count >= 2
        and conclusion_is_absence
        and absence_sent_count >= non_concessive_cited_count
    ):
        return AnswerDispositionResult(
            disposition="cited_abstention" if has_any_valid_cite else "pure_abstention",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
            partial=False,
            reason="dominant_abstention_with_refusal_conclusion",
        )

    if critic_verdict == "partial" or critic_disposition == "partial_answered" or (
        any_absence_marker_count >= 1 and (non_concessive_cited_count >= 1 or has_any_valid_cite)
    ):
        return AnswerDispositionResult(
            disposition="partial_answered",
            answer_status="answered",
            no_answer_reason=None,
            partial=True,
            reason="partial_answer_with_verified_core",
        )

    return AnswerDispositionResult(
        disposition="answered",
        answer_status="answered",
        no_answer_reason=None,
        partial=False,
        reason="grounded_answer",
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
    r"above|below|over|under(?!\s+(?:the|a|an|this|that|these|their|your|our|which|verification|review|construction|way|maintenance)\b)|increase[ds]?|increasing|decrease[ds]?|decreasing|"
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
        # Skip sentence-initial or bullet-initial English indefinite article "A" or pronoun "I"
        # before lowercase English words (while preserving option/entity labels like "Gói A", "A depends on B").
        prefix_before = text[: m.start()]
        at_clause_start = (
            m.start() == 0
            or bool(re.search(r"(?:[.!?\n]|^\s*[-*+>])\s*$", prefix_before))
            or bool(re.search(r"(?:^|\n)\s*[-*+>]+\s+$", prefix_before))
        )
        if (
            not has_vi
            and ch in {"A", "I"}
            and at_clause_start
            and bool(re.match(r"\s+[a-z]{2,}", text[m.end() :]))
            and not bool(
                re.match(
                    r"\s+(?:depends|relies|calls|triggers|blocks|precedes|follows|requires|exceeds|is|was|has|must|can|should|will)\b",
                    text[m.end() :],
                )
            )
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


_ARTIFACT_CODE_RE = re.compile(
    r"\b(?:[A-Z]{2,}(?:-[A-Z0-9]{1,20}){1,5}|[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)\b"
)
_BACKTICK_CODE_RE = re.compile(r"`([^`\n]{2,80})`")
_EXPLICIT_VERSION_RE = re.compile(
    r"\b(?:version|phiên\s+bản)\s*(\d+(?:\.\d+)*)\b|(?<![A-Za-z0-9])v(\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)
_ASYMMETRIC_RELATION_RE = re.compile(
    r"\b("
    r"depends\s+on|depend\s+on|depended\s+on|relies\s+on|rely\s+on|"
    r"calls|call|triggers|trigger|blocks|block|precedes|precede|follows|follow|"
    r"supersedes|supersede|replaces|replace|overrides|override|"
    r"inherits\s+from|inherit\s+from|extends|extend|"
    r"reports\s+to|report\s+to|delegates\s+to|delegate\s+to|"
    r"routes\s+to|route\s+to|forwards\s+to|forward\s+to|"
    r"writes\s+to|write\s+to|reads\s+from|read\s+from|"
    r"maps\s+to|map\s+to|points\s+to|point\s+to|sends\s+to|send\s+to|"
    r"phụ\s+thuộc\s+vào|thay\s+thế|kế\s+thừa|báo\s+cáo\s+cho|ủy\s+quyền\s+cho"
    r")\b",
    re.IGNORECASE,
)
_BOILERPLATE_CHUNK_PREFIX_RE = re.compile(
    r"^\s*(?:\[Ngữ cảnh đầu mục/khoản cha\]|---+)\s*$",
    re.IGNORECASE,
)
_FAST_PASS_FRAMING_WORDS = frozenset(
    {
        "theo",
        "tài",
        "liệu",
        "báo",
        "cáo",
        "quy",
        "định",
        "cụ",
        "thể",
        "ngoài",
        "ra",
        "như",
        "vậy",
        "trên",
        "dưới",
        "tại",
        "số",
        "lượng",
        "tỷ",
        "lệ",
        "cơ",
        "chế",
        "trạng",
        "thái",
        "liên",
        "quan",
        "áp",
        "dụng",
        "hiện",
        "hành",
        "specifically",
        "additionally",
        "furthermore",
        "however",
        "therefore",
        "thus",
        "overall",
        "currently",
        "explicitly",
        "according",
        "reported",
        "stated",
        "states",
        "confirms",
        "confirmed",
        "indicates",
        "shows",
        "represents",
        "following",
        "based",
    }
)


def _normalize_stem(word: str) -> str:
    w = (word or "").lower().strip()
    if len(w) < 4 or not w.isascii():
        return w
    if w.endswith("ies") and len(w) >= 5:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) >= 6:
        stem = w[:-3]
        return stem[:-1] if len(stem) >= 4 and stem[-1] == stem[-2] else stem
    if w.endswith("ed") and len(w) >= 5:
        stem = w[:-2]
        return stem[:-1] if len(stem) >= 4 and stem[-1] == stem[-2] else stem
    if w.endswith("es") and len(w) >= 5 and w[-3] in "sxzho":
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) >= 4:
        return w[:-1]
    return w


def _strip_vi_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text or "")
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D")


def _extract_normalized_content_words(text: str) -> set[str]:
    """Extract normalized/stemmed content tokens (preserving single-letter labels and hyphen/snake splits)."""
    raw = _strip_markdown_framing(text or "")
    expanded = re.sub(r"[-_/]+", " ", raw)
    words: set[str] = set()
    for m in _FAST_PASS_WORD_RE.finditer(expanded):
        tok = m.group(0).lower()
        if tok in _FAST_PASS_STOPWORDS:
            continue
        words.add(_normalize_stem(tok))
    for label in _extract_single_upper_labels(raw):
        words.add(label.lower())
    return words


def _extract_safe_metadata_corpus(
    evidence_meta_by_n: Mapping[int, str],
    cited_ns: Sequence[int],
) -> str:
    """Extract ONLY safe document/artifact codes and non-numeric title words from metadata.

    Never exposes header ``effective_from`` ISO dates or bare 1-2 digit day/month integers:
    - Fabricated small quantities (e.g. '2 giờ' against '2024-12-02') can never match metadata.
    - Claims citing temporal effective dates / authority metadata absent from the passage body
      escalate to the Tier-2 Claim Critic so metadata semantics (effective_from vs superseded /
      authority tier) are explicitly audited.
    """
    parts: list[str] = []
    for n in cited_ns:
        raw_meta = str(evidence_meta_by_n.get(n) or "").strip()
        if not raw_meta:
            continue
        # Remove bracketed internal refs like [ref:u1] and temporal/authority parenthetical headers
        cleaned = re.sub(r"\[ref:[^\]]+\]", " ", raw_meta)
        # Preserve artifact codes verbatim (e.g., DOC-PAY-ADR-003, ADR-015, SPEC-002)
        codes = _ARTIFACT_CODE_RE.findall(cleaned)
        # Strip ISO dates/timestamps and all standalone numeric tokens from prose title words
        title_no_nums = re.sub(r"\b\d+\b", " ", _ISO_DATETIME_OR_DATE_RE.sub(" ", cleaned))
        parts.extend(codes)
        if title_no_nums.strip():
            parts.append(title_no_nums.strip())
    return " ".join(parts)


def _extract_technical_identifiers(text: str) -> set[str]:
    ids: set[str] = set()
    for m in _BACKTICK_CODE_RE.finditer(text or ""):
        tok = m.group(1).strip()
        # Only concrete identifier-like code spans (skip long prose inside backticks)
        if tok and " " not in tok and re.search(r"[A-Za-z0-9]", tok):
            ids.add(tok.lower())
    for m in _ARTIFACT_CODE_RE.finditer(text or ""):
        ids.add(m.group(0).lower())
    return ids


def _extract_version_tokens(text: str) -> set[str]:
    versions: set[str] = set()
    for m in _EXPLICIT_VERSION_RE.finditer(text or ""):
        val = (m.group(1) or m.group(2) or "").strip()
        if val:
            versions.add(val)
    return versions


def _split_evidence_sentences(passage: str) -> list[str]:
    """Split an evidence passage into atomic sentences/lines, stripping chunk wrapper headers."""
    if not passage:
        return []
    lines = [
        ln.strip()
        for ln in passage.splitlines()
        if ln.strip() and not _BOILERPLATE_CHUNK_PREFIX_RE.match(ln.strip())
    ]
    sents: list[str] = []
    for ln in lines:
        for seg in re.split(r"(?<=[.!?。！？])\s+|(?<=[.!?])(?=[A-ZÀ-ỸĐ])", ln):
            cleaned = seg.strip()
            if cleaned:
                sents.append(cleaned)
    return sents or [passage.strip()]


def _select_aligned_evidence_windows(
    clean_clause: str,
    passage: str,
) -> list[str]:
    """Return ordered candidate windows around the best-matching evidence sentence:
    ``[best_sent, prev+best, best+next, prev+best+next]`` (deduplicated).
    """
    sents = _split_evidence_sentences(passage)
    if len(sents) <= 1:
        only = sents[0] if sents else passage
        return [only]

    clause_words = _extract_normalized_content_words(clean_clause)
    clause_nums = {
        m.group(0).strip().rstrip("%").strip()
        for m in _ALL_NUM_TOKEN_RE.finditer(clean_clause)
        if m.group(0).strip()
    }
    clause_tech = _extract_technical_identifiers(clean_clause)

    best_idx = 0
    best_score = -1.0
    for idx, sent in enumerate(sents):
        sw = _extract_normalized_content_words(sent)
        word_hits = len(clause_words & sw)
        word_ratio = word_hits / max(1, len(clause_words))
        num_hits = sum(
            1 for num in clause_nums if _number_matches_passage_boundary(num, False, sent)
        )
        sent_low = sent.lower()
        tech_hits = sum(1 for t in clause_tech if t in sent_low)
        score = word_ratio + (0.65 * num_hits) + (0.50 * tech_hits) + (0.02 * word_hits)
        if score > best_score:
            best_score = score
            best_idx = idx

    spans: list[str] = []
    for lo, hi in (
        (best_idx, best_idx + 1),
        (max(0, best_idx - 1), best_idx + 1),
        (best_idx, min(len(sents), best_idx + 2)),
        (max(0, best_idx - 1), min(len(sents), best_idx + 2)),
    ):
        cand = "\n".join(sents[lo:hi])
        if cand and cand not in spans:
            spans.append(cand)
    # If best_idx is inside a contiguous short bullet/spec list (e.g. parameter bullets),
    # also include that bounded contiguous list block (max 6 short items) as a candidate window.
    if sents[best_idx].lstrip().startswith(("-", "*", "•")) and len(sents[best_idx]) <= 120:
        b_lo = best_idx
        while b_lo > 0 and (best_idx - b_lo) < 5 and sents[b_lo - 1].lstrip().startswith(("-", "*", "•")) and len(sents[b_lo - 1]) <= 120:
            b_lo -= 1
        b_hi = best_idx + 1
        while b_hi < len(sents) and (b_hi - b_lo) < 6 and sents[b_hi].lstrip().startswith(("-", "*", "•")) and len(sents[b_hi]) <= 120:
            b_hi += 1
        list_block = "\n".join(sents[b_lo:b_hi])
        if list_block and list_block not in spans:
            spans.append(list_block)
    return spans or [passage]


def _select_aligned_evidence_window(
    clean_clause: str,
    passage: str,
) -> tuple[str, str]:
    """Return ``(best_sentence, window_pm1)`` around the highest-scoring evidence sentence."""
    windows = _select_aligned_evidence_windows(clean_clause, passage)
    return windows[0], windows[-1]


def _extract_relation_side_tokens(segment: str, *, take_tail: bool) -> set[str]:
    # Bound to nearest clause punctuation
    if take_tail:
        bounded = re.split(r"[,;:.\n()]", segment)[-1]
    else:
        bounded = re.split(r"[,;:.\n()]", segment)[0]
        # Stop object NP before trailing adjunct prepositional clauses (e.g. "for ...", "during ...")
        bounded = re.split(
            r"\b(?:for|during|when|while|because|if|unless|with|without|via|under|within|after|before|để|khi|trong|với|bằng|tại)\b",
            bounded,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
    raw_words = re.findall(r"[A-Za-zÀ-ỹĐđ0-9_-]+", bounded)
    picked = raw_words[-5:] if take_tail else raw_words[:5]
    tokens: set[str] = set()
    for w in picked:
        low = w.lower()
        if low in _FAST_PASS_STOPWORDS or low in {"is", "are", "was", "were", "be", "to", "of", "on", "in", "by", "and", "or", "a", "an"}:
            if len(w) == 1 and w.isupper():
                tokens.add(low)
            continue
        tokens.add(_normalize_stem(low))
    return tokens


def _has_inverted_asymmetric_relation(clean_clause: str, aligned_evidence: str) -> bool:
    """Detect swapped subject/object order across asymmetric relations (e.g. 'A depends on B' vs 'B depends on A')."""
    clause_plain = _strip_markdown_framing(clean_clause)
    clause_matches = list(_ASYMMETRIC_RELATION_RE.finditer(clause_plain))
    if not clause_matches:
        return False

    ev_sents = _split_evidence_sentences(aligned_evidence)
    for cm in clause_matches:
        c_lhs = _extract_relation_side_tokens(clause_plain[: cm.start()], take_tail=True)
        c_rhs = _extract_relation_side_tokens(clause_plain[cm.end() :], take_tail=False)
        if not c_lhs or not c_rhs:
            continue
        # Compare distinctive tokens on each side so shared type nouns (e.g. "Service A" vs "Service B")
        # do not mask a swapped subject/object pair.
        c_lhs_only = (c_lhs - c_rhs) or c_lhs
        c_rhs_only = (c_rhs - c_lhs) or c_rhs
        for ev_sent in ev_sents:
            ev_plain = _strip_markdown_framing(ev_sent)
            for em in _ASYMMETRIC_RELATION_RE.finditer(ev_plain):
                e_lhs = _extract_relation_side_tokens(ev_plain[: em.start()], take_tail=True)
                e_rhs = _extract_relation_side_tokens(ev_plain[em.end() :], take_tail=False)
                if not e_lhs or not e_rhs:
                    continue
                e_lhs_only = (e_lhs - e_rhs) or e_lhs
                e_rhs_only = (e_rhs - e_lhs) or e_rhs
                lhs_matches_ev_rhs = bool(c_lhs_only & e_rhs_only) and not bool(c_lhs_only & e_lhs_only)
                rhs_matches_ev_lhs = bool(c_rhs_only & e_lhs_only) and not bool(c_rhs_only & e_rhs_only)
                if lhs_matches_ev_rhs and rhs_matches_ev_lhs:
                    return True
                if (
                    (c_lhs_only & e_rhs_only)
                    and (c_rhs_only & e_lhs_only)
                    and not ((c_lhs_only & e_lhs_only) and (c_rhs_only & e_rhs_only))
                ):
                    return True
    return False


def _clause_numbers_and_tokens_grounded(
    clean_clause: str,
    evidence_body: str,
    safe_meta_corpus: str,
) -> tuple[bool, str | None]:
    """Verify 100% of numbers, versions, technical/code tokens, and single-letter labels in ``clean_clause``."""
    combined_for_nums = f"{evidence_body}\n{safe_meta_corpus}" if safe_meta_corpus else evidence_body
    corpus_dates = _extract_corpus_calendar_dates(combined_for_nums)
    date_spans = _grounded_date_spans(clean_clause, corpus_dates)

    # Strip leading markdown list enumeration ("1. ", "2) ") before numeric grounding
    clause_for_nums = _LIST_ENUM_PREFIX_RE.sub("", clean_clause)
    for num_match in _ALL_NUM_TOKEN_RE.finditer(clause_for_nums):
        if _token_in_spans(num_match.start(), num_match.end(), date_spans):
            continue
        full_tok = num_match.group(0).strip()
        has_pct = full_tok.endswith("%")
        raw_num = full_tok.rstrip("%").strip()
        if not raw_num:
            continue
        if not has_pct and _match_trailing_unit_scaled(
            raw_num, clause_for_nums[num_match.end() :], evidence_body
        ):
            continue
        if _number_matches_passage_boundary(raw_num, has_pct, evidence_body):
            continue
        # Only allow metadata corpus to ground artifact-code numbers or 4-digit years
        if safe_meta_corpus and not has_pct and _number_matches_passage_boundary(
            raw_num, False, safe_meta_corpus
        ):
            continue
        return False, f"numeric_mismatch:{full_tok}"

    clause_versions = _extract_version_tokens(clean_clause)
    if clause_versions:
        ev_versions = _extract_version_tokens(combined_for_nums)
        for v_tok in clause_versions:
            if v_tok not in ev_versions and not _number_matches_passage_boundary(
                v_tok, False, combined_for_nums
            ):
                return False, f"version_mismatch:{v_tok}"

    clause_tech = _extract_technical_identifiers(clean_clause)
    if clause_tech:
        ev_low = combined_for_nums.lower()
        for tech in clause_tech:
            if tech not in ev_low:
                return False, f"code_or_artifact_mismatch:{tech}"

    clause_labels = _extract_single_upper_labels(clean_clause)
    if clause_labels:
        passage_labels = _extract_single_upper_labels(combined_for_nums)
        if not (clause_labels <= passage_labels):
            return False, "single_letter_label_mismatch"

    return True, None


_NEG_CLASS_MAP: dict[str, str] = {
    "không": "NEG",
    "chưa": "NEG",
    "chẳng": "NEG",
    "not": "NEG",
    "never": "NEG",
    "no": "NEG",
    "cannot": "NEG",
    "can't": "NEG",
    "cấm": "PROHIBIT",
    "nghiêm cấm": "PROHIBIT",
    "prohibited": "PROHIBIT",
    "forbidden": "PROHIBIT",
    "miễn": "EXEMPT",
    "ngoại trừ": "EXCEPT",
    "trừ khi": "EXCEPT",
    "trừ trường hợp": "EXCEPT",
    "unless": "EXCEPT",
    "without": "WITHOUT",
}
_DIR_CLASS_MAP: dict[str, str] = {
    "trên": "GT",
    "vượt quá": "GT",
    "nhiều hơn": "GT",
    "lớn hơn": "GT",
    "cao hơn": "GT",
    "above": "GT",
    "over": "GT",
    "exceed": "GT",
    "exceeds": "GT",
    "exceeding": "GT",
    "exceeded": "GT",
    "more than": "GT",
    "greater than": "GT",
    ">": "GT",
    ">=": "GTE",
    "≥": "GTE",
    "dưới": "LT",
    "ít hơn": "LT",
    "nhỏ hơn": "LT",
    "thấp hơn": "LT",
    "below": "LT",
    "under": "LT",
    "less than": "LT",
    "fewer than": "LT",
    "<": "LT",
    "<=": "LTE",
    "≤": "LTE",
    "tăng": "INC",
    "increase": "INC",
    "increases": "INC",
    "increased": "INC",
    "increasing": "INC",
    "giảm": "DEC",
    "decrease": "DEC",
    "decreases": "DEC",
    "decreased": "DEC",
    "decreasing": "DEC",
    "tối thiểu": "MIN",
    "ít nhất": "MIN",
    "không dưới": "MIN",
    "không ít hơn": "MIN",
    "minimum": "MIN",
    "at least": "MIN",
    "no less than": "MIN",
    "tối đa": "MAX",
    "nhiều nhất": "MAX",
    "không quá": "MAX",
    "không vượt quá": "MAX",
    "không nhiều hơn": "MAX",
    "maximum": "MAX",
    "at most": "MAX",
    "no more than": "MAX",
    "not exceed": "MAX",
    "not exceeding": "MAX",
    "trước": "BEFORE",
    "before": "BEFORE",
    "sau": "AFTER",
    "after": "AFTER",
}


def _polarity_tokens(text: str) -> tuple[list[str], list[str]]:
    negs = [
        _NEG_CLASS_MAP.get(" ".join(m.group(0).lower().split()), "NEG")
        for m in _NEGATION_PARITY_RE.finditer(text)
    ]
    dirs = [
        _DIR_CLASS_MAP.get(" ".join(m.group(0).lower().split()), " ".join(m.group(0).lower().split()))
        for m in _DIRECTIONAL_POLARITY_RE.finditer(text)
    ]
    return negs, dirs


def _compute_clause_overlap(
    clean_clause: str,
    aligned_text: str,
    safe_meta_corpus: str,
) -> tuple[float, int, int]:
    """Compute normalized/stem-aware overlap ratio (matched / total) for a clause."""
    clause_words = _extract_normalized_content_words(clean_clause)
    if not clause_words:
        return 0.0, 0, 0
    ev_words = _extract_normalized_content_words(
        f"{aligned_text}\n{safe_meta_corpus}" if safe_meta_corpus else aligned_text
    )
    matched = clause_words & ev_words
    # Also allow ASCII diacritic-folded match strictly for long (>=5 char) non-polarity Vietnamese tokens
    unmatched = clause_words - matched
    if unmatched:
        ev_folded = {_strip_vi_diacritics(w) for w in ev_words if len(w) >= 5}
        for uw in unmatched:
            if (
                len(uw) >= 5
                and not _NEGATION_PARITY_RE.fullmatch(uw)
                and not _DIRECTIONAL_POLARITY_RE.fullmatch(uw)
                and _strip_vi_diacritics(uw) in ev_folded
            ):
                matched.add(uw)
    # Discount pure discourse framing words ONLY when the clause already has >= 2 grounded content words
    effective_words = clause_words
    if len(matched) >= 2:
        non_framing = clause_words - _FAST_PASS_FRAMING_WORDS
        if len(non_framing) >= 2:
            effective_words = non_framing | matched
    ratio = len(matched) / max(1, len(effective_words))
    return ratio, len(matched), len(effective_words)


def _predicate_tail_grounded(
    clean_clause: str,
    aligned_text: str,
    safe_meta_corpus: str,
    min_tail_overlap: float,
) -> bool:
    """Block subject-echo + fabricated non-numeric predicate tails after internal commas."""
    if "," not in clean_clause:
        return True
    parts = [p.strip() for p in clean_clause.split(",") if p.strip()]
    if len(parts) < 2:
        return True
    tail = parts[-1]
    tail_words = _extract_normalized_content_words(tail)
    # Only enforce when the trailing clause is a substantive multi-word predicate (>= 4 words)
    # and the prefix was also substantive (>= 5 words).
    prefix_words = _extract_normalized_content_words(" ".join(parts[:-1]))
    if len(tail_words) < 4 or len(prefix_words) < 5:
        return True
    tail_ratio, tail_matched, _ = _compute_clause_overlap(tail, aligned_text, safe_meta_corpus)
    # If the tail carries grounded numbers/codes, allow slightly lower prose overlap
    tail_has_num_or_code = bool(_ALL_NUM_TOKEN_RE.search(tail) or _extract_technical_identifiers(tail))
    floor = min(min_tail_overlap, 0.25) if tail_has_num_or_code else min_tail_overlap
    return tail_matched >= 1 and tail_ratio >= floor


def _evaluate_clause_fast_pass(
    *,
    clean_clause: str,
    cited_ns: Sequence[int],
    norm_evidence: Mapping[int, str],
    meta_map: Mapping[int, str],
    min_overlap: float,
    min_tail_overlap: float,
) -> tuple[bool, str | None, float]:
    """Run all Tier-0/Tier-1 deterministic checks on one cited clause using ±1 sentence windows."""
    if _CONTINUOUS_SCRIPT_RE.search(clean_clause):
        return False, "continuous_script", 0.0

    cited_bodies = [norm_evidence.get(n, "") for n in cited_ns]
    union_body = "\n".join(cited_bodies)
    safe_meta = _extract_safe_metadata_corpus(meta_map, cited_ns)

    # 1) 100% numeric, version, code/artifact identifier, and single-letter label grounding
    nums_ok, num_reason = _clause_numbers_and_tokens_grounded(clean_clause, union_body, safe_meta)
    if not nums_ok:
        return False, num_reason, 0.0

    # 2) Build ordered tight-to-wide claim-aligned sentence windows (best, prev+best, best+next, ±1)
    per_doc_windows = [_select_aligned_evidence_windows(clean_clause, body) for body in cited_bodies]
    widest_window = "\n".join(ws[-1] for ws in per_doc_windows)

    # 3) Asymmetric relation inversion guard ("A depends on B" vs "B depends on A")
    if _has_inverted_asymmetric_relation(clean_clause, widest_window):
        return False, "asymmetric_relation_inverted", 0.0

    # 4) Windowed negation & directional polarity parity + overlap across tightest grounding span
    clause_negs, clause_dirs = _polarity_tokens(clean_clause)
    if len(cited_bodies) == 1:
        candidate_spans = per_doc_windows[0]
    else:
        candidate_spans = [
            "\n".join(ws[0] for ws in per_doc_windows),
            widest_window,
        ]

    last_reason = "low_lexical_overlap"
    best_seen_ratio = 0.0
    for span in candidate_spans:
        span_nums_ok, _ = _clause_numbers_and_tokens_grounded(clean_clause, span, safe_meta)
        span_negs, span_dirs = _polarity_tokens(span)
        span_ratio, span_matched, span_total = _compute_clause_overlap(clean_clause, span, safe_meta)
        best_seen_ratio = max(best_seen_ratio, span_ratio)
        if not span_nums_ok:
            continue
        if clause_negs != span_negs:
            last_reason = "negation_parity_mismatch"
            continue
        if clause_dirs != span_dirs:
            last_reason = "directional_parity_mismatch"
            continue
        if span_total == 0:
            last_reason = "no_clause_words"
            continue
        if span_matched < min(2, span_total) or span_ratio < min_overlap:
            last_reason = "low_lexical_overlap"
            continue
        if not _predicate_tail_grounded(clean_clause, span, safe_meta, min_tail_overlap):
            last_reason = "ungrounded_predicate_tail"
            continue
        return True, None, span_ratio

    # If none of the tighter spans covered all numbers, evaluate widest window directly for accurate reject reason
    win_negs, win_dirs = _polarity_tokens(widest_window)
    win_ratio, win_matched, win_total = _compute_clause_overlap(clean_clause, widest_window, safe_meta)
    if clause_negs != win_negs:
        return False, "negation_parity_mismatch", win_ratio
    if clause_dirs != win_dirs:
        return False, "directional_parity_mismatch", win_ratio
    if win_total == 0:
        return False, "no_clause_words", 0.0
    if win_matched < min(2, win_total) or win_ratio < min_overlap:
        return False, "low_lexical_overlap", win_ratio
    if not _predicate_tail_grounded(clean_clause, widest_window, safe_meta, min_tail_overlap):
        return False, "ungrounded_predicate_tail", win_ratio
    return False, last_reason, best_seen_ratio


def evaluate_fast_pass_claim_audit(
    *,
    query: str,
    answer: str,
    evidence_by_n: Mapping[int, str],
    evidence_meta_by_n: Mapping[int, str] | None = None,
    structured_meta_by_n: Mapping[int, Mapping[str, Any]] | None = None,
    session_evidence_by_ref: Mapping[str, str] | None = None,
    search_context_called: bool = False,
    max_citations_per_clause: int | None = None,
    min_overlap: float | None = None,
) -> FastPassDecision:
    """W35-06 0ms windowed deterministic Fast-Pass gate with explicit telemetry reason codes.

    Enforces ALL Tier-0 / Tier-2 safety invariants:
    - Never bypasses risky evidence metadata (ACTIVE_CONFLICT / is_superseded), session refs [S#],
      operational refs [R#], invalid/missing citations, abstentions/refusals, fabricated numbers,
      version mismatches, code/artifact mismatches, flipped negation/directional polarity,
      single-letter label swaps, asymmetric relation inversions, or ungrounded predicate tails.
    - Uses claim-aligned supporting sentence windows (±1 sentence) for polarity parity and supports
      multi-citation clauses up to ``max_citations_per_clause`` (default 3) grounded in union(cited_ns).
    """
    if not search_context_called:
        return FastPassDecision(eligible=False, reject_reason="search_context_not_called")
    if not (answer or "").strip() or not evidence_by_n:
        return FastPassDecision(eligible=False, reject_reason="empty_answer_or_evidence")

    norm_query = unicodedata.normalize("NFC", query or "")
    norm_answer = unicodedata.normalize("NFC", answer or "")
    norm_evidence = {
        k: unicodedata.normalize("NFC", str(v or "")) for k, v in evidence_by_n.items()
    }
    sess_map = session_evidence_by_ref or {}
    if sess_map or _extract_bracket_refs(norm_answer, "S"):
        return FastPassDecision(eligible=False, reject_reason="session_citations_present")
    if _extract_bracket_refs(norm_answer, "R"):
        return FastPassDecision(eligible=False, reject_reason="operational_citations_present")

    meta_map = evidence_meta_by_n or {}
    structured_map = structured_meta_by_n or {}

    cited_nums_all = [n for n in _extract_document_citation_numbers(norm_answer) if n in norm_evidence]
    safe_meta_by_n = {
        n: _extract_safe_metadata_corpus(meta_map, [n])
        for n in cited_nums_all
        if meta_map.get(n)
    }
    pre = run_deterministic_pre_audit(
        answer=norm_answer,
        evidence_by_n=norm_evidence,
        session_evidence_by_ref=sess_map,
        evidence_meta_by_n=safe_meta_by_n,
        query="",
    )
    if not pre.valid_citation_numbers:
        return FastPassDecision(eligible=False, reject_reason="no_valid_citations")
    if pre.invalid_citation_numbers:
        return FastPassDecision(eligible=False, reject_reason="invalid_citations")
    if pre.suspect_numbers:
        return FastPassDecision(eligible=False, reject_reason="suspect_numbers")
    if pre.looks_like_pure_refusal:
        return FastPassDecision(eligible=False, reject_reason="pure_refusal")

    disp = classify_answer_disposition(
        query=norm_query,
        answer=norm_answer,
        evidence_by_n=norm_evidence,
        session_evidence_by_ref=sess_map,
    )
    if disp.disposition in {"cited_abstention", "pure_abstention"}:
        return FastPassDecision(eligible=False, reject_reason="abstention_detected")

    # Tier-0 invariant: NEVER fast-pass when any cited passage has ACTIVE_CONFLICT or is_superseded
    for n in pre.valid_citation_numbers:
        if n in structured_map and structured_map[n] is not None:
            if has_risky_evidence_metadata(structured_map[n]):
                return FastPassDecision(eligible=False, reject_reason="risky_evidence_metadata")
        elif has_risky_evidence_metadata(meta_map.get(n)):
            return FastPassDecision(eligible=False, reject_reason="risky_evidence_metadata")

    max_cites = (
        int(max_citations_per_clause)
        if max_citations_per_clause is not None
        else int(getattr(settings, "claim_fast_pass_max_citations_per_clause", 3))
    )
    eff_min_overlap = (
        float(min_overlap)
        if min_overlap is not None
        else float(getattr(settings, "claim_fast_pass_min_overlap", 0.48))
    )
    eff_min_tail = float(getattr(settings, "claim_fast_pass_min_predicate_tail_overlap", 0.35))

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", norm_answer.strip()) if p.strip()]
    if not paragraphs:
        return FastPassDecision(eligible=False, reject_reason="no_sentences")

    verified_clause_count = 0
    observed_max_cites = 0
    min_observed_overlap = 1.0
    trailing_absence_seen = False
    all_cited_passages: list[str] = []
    for para_idx, para in enumerate(paragraphs):
        raw_para_lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        structural_lines: set[str] = set()
        for idx_ln, ln in enumerate(raw_para_lines):
            if re.match(r"^\|[\s:|-]+\|$", ln):
                structural_lines.add(ln)
                if idx_ln > 0 and raw_para_lines[idx_ln - 1].startswith("|"):
                    hdr_plain = _strip_markdown_framing(raw_para_lines[idx_ln - 1].replace("|", " "))
                    if not _ALL_NUM_TOKEN_RE.search(hdr_plain):
                        structural_lines.add(raw_para_lines[idx_ln - 1])
        cleaned_para = "\n".join(ln for ln in raw_para_lines if ln not in structural_lines)
        if not cleaned_para:
            continue
        para_cites = [n for n in _extract_document_citation_numbers(cleaned_para) if n in norm_evidence]
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned_para) if s.strip()]
        for sent_idx, sent in enumerate(sentences):
            if _META_ABSENCE_RE.search(sent):
                is_final_trailing = (
                    para_idx == len(paragraphs) - 1
                    and sent_idx == len(sentences) - 1
                    and verified_clause_count >= 1
                    and not trailing_absence_seen
                    and disp.disposition in {"answered", "partial_answered"}
                )
                if is_final_trailing:
                    trailing_absence_seen = True
                    continue
                return FastPassDecision(eligible=False, reject_reason="meta_absence_sentence")
            clauses = [c.strip() for c in _CLAUSE_AFTER_CITE_SPLIT_RE.split(sent) if c.strip()]
            for clause in clauses:
                clean_clause = _strip_prose_citation_brackets(clause).strip(" \t|")
                if not clean_clause:
                    continue
                cited_ns = [n for n in _extract_document_citation_numbers(clause) if n in norm_evidence]
                inherited_from_para = False
                if not cited_ns:
                    plain_hdr = _strip_markdown_framing(clean_clause)
                    hdr_negs, hdr_dirs = _polarity_tokens(plain_hdr)
                    if (
                        len(plain_hdr) < 90
                        and (plain_hdr.endswith(":") or _PURE_HEADING_RE.match(clean_clause))
                        and not _ALL_NUM_TOKEN_RE.search(plain_hdr)
                        and not _extract_technical_identifiers(plain_hdr)
                        and not hdr_negs
                        and not hdr_dirs
                    ):
                        continue
                    # Allow same-paragraph citation inheritance ONLY when the paragraph has 1..max_cites
                    # valid citations AND this sentence passes ALL strict Tier-0/Tier-1 grounding checks
                    # (with stricter overlap floor >= max(eff_min_overlap, 0.50)).
                    if 1 <= len(para_cites) <= max_cites:
                        cited_ns = list(para_cites)
                        inherited_from_para = True
                    else:
                        return FastPassDecision(eligible=False, reject_reason="uncited_clause")

                if len(cited_ns) > max_cites:
                    return FastPassDecision(eligible=False, reject_reason="multi_cite_exceeds_cap")
                observed_max_cites = max(observed_max_cites, len(cited_ns))

                for n in cited_ns:
                    all_cited_passages.append(norm_evidence.get(n, ""))

                clause_ok, clause_reason, clause_ov = _evaluate_clause_fast_pass(
                    clean_clause=clean_clause,
                    cited_ns=cited_ns,
                    norm_evidence=norm_evidence,
                    meta_map=meta_map,
                    min_overlap=max(eff_min_overlap, 0.50) if inherited_from_para else eff_min_overlap,
                    min_tail_overlap=eff_min_tail,
                )
                if not clause_ok:
                    return FastPassDecision(
                        eligible=False,
                        reject_reason=(
                            "uncited_clause"
                            if inherited_from_para and clause_reason == "low_lexical_overlap"
                            else (clause_reason or "clause_check_failed")
                        ),
                        verified_clauses=verified_clause_count,
                        max_citations_per_clause=observed_max_cites,
                        min_clause_overlap=round(min(min_observed_overlap, clause_ov), 4),
                        aligned_windows_used=verified_clause_count,
                    )
                min_observed_overlap = min(min_observed_overlap, clause_ov)
                verified_clause_count += 1

    if verified_clause_count < 1:
        return FastPassDecision(eligible=False, reject_reason="no_verified_clauses")

    query_words = _extract_normalized_content_words(norm_query)
    if len(query_words) >= 4:
        combined_answer_and_ev = _extract_normalized_content_words(
            f"{_strip_prose_citation_brackets(norm_answer)}\n"
            + "\n".join(all_cited_passages)
            + "\n"
            + " ".join(safe_meta_by_n.values())
        )
        if (len(query_words & combined_answer_and_ev) / len(query_words)) < 0.40:
            return FastPassDecision(
                eligible=False,
                reject_reason="low_query_coverage",
                verified_clauses=verified_clause_count,
                max_citations_per_clause=observed_max_cites,
                min_clause_overlap=round(min_observed_overlap, 4),
                aligned_windows_used=verified_clause_count,
            )

    return FastPassDecision(
        eligible=True,
        reject_reason=None,
        verified_clauses=verified_clause_count,
        max_citations_per_clause=observed_max_cites,
        min_clause_overlap=round(min_observed_overlap, 4),
        aligned_windows_used=verified_clause_count,
    )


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
    """0ms deterministic post-generation gate (delegates to ``evaluate_fast_pass_claim_audit``)."""
    return evaluate_fast_pass_claim_audit(
        query=query,
        answer=answer,
        evidence_by_n=evidence_by_n,
        evidence_meta_by_n=evidence_meta_by_n,
        structured_meta_by_n=structured_meta_by_n,
        session_evidence_by_ref=session_evidence_by_ref,
        search_context_called=search_context_called,
    ).eligible


def verify_progressive_sentence_block(
    *,
    query: str,
    sentence: str,
    evidence_by_n: Mapping[int, str],
    evidence_meta_by_n: Mapping[int, str] | None = None,
    structured_meta_by_n: Mapping[int, Mapping[str, Any]] | None = None,
    session_evidence_by_ref: Mapping[str, str] | None = None,
) -> FastPassDecision:
    """W35-08 / DEC-W35-004 deterministic Tier-0/Tier-1 gate for releasing ONE complete sentence progressively.

    NEVER approves raw fragments, uncited sentences, risky/conflicting evidence, refusals,
    or polarity/numeric/relation mismatches. On False, callers MUST fall back to buffered release.
    """
    del query  # Single sentence need not cover all query terms; full query coverage runs at completion.
    norm_sent = unicodedata.normalize("NFC", (sentence or "").strip())
    if not norm_sent or not evidence_by_n:
        return FastPassDecision(eligible=False, reject_reason="empty_sentence_or_evidence")
    norm_evidence = {
        k: unicodedata.normalize("NFC", str(v or "")) for k, v in evidence_by_n.items()
    }
    meta_map = evidence_meta_by_n or {}
    structured_map = structured_meta_by_n or {}
    sess_map = session_evidence_by_ref or {}

    if sess_map or _extract_bracket_refs(norm_sent, "S") or _extract_bracket_refs(norm_sent, "R"):
        return FastPassDecision(eligible=False, reject_reason="non_document_citation_present")
    if _META_ABSENCE_RE.search(norm_sent):
        return FastPassDecision(eligible=False, reject_reason="meta_absence_sentence")

    # Reject if ANY available/cited evidence carries ACTIVE_CONFLICT or is_superseded
    for _n, smeta in structured_map.items():
        if smeta is not None and has_risky_evidence_metadata(smeta):
            return FastPassDecision(eligible=False, reject_reason="risky_evidence_metadata")
    for n, mtext in meta_map.items():
        if n not in structured_map and has_risky_evidence_metadata(mtext):
            return FastPassDecision(eligible=False, reject_reason="risky_evidence_metadata")

    all_nums = _extract_document_citation_numbers(norm_sent)
    invalid_nums = [n for n in all_nums if n not in norm_evidence]
    if invalid_nums:
        return FastPassDecision(eligible=False, reject_reason="invalid_citations")

    max_cites = int(getattr(settings, "claim_fast_pass_max_citations_per_clause", 3))
    min_ov = float(getattr(settings, "claim_fast_pass_min_overlap", 0.48))
    min_tail = float(getattr(settings, "claim_fast_pass_min_predicate_tail_overlap", 0.35))

    clauses = [c.strip() for c in _CLAUSE_AFTER_CITE_SPLIT_RE.split(norm_sent) if c.strip()]
    verified = 0
    min_seen = 1.0
    max_seen_cites = 0
    for clause in clauses:
        clean_clause = _strip_prose_citation_brackets(clause).strip()
        if not clean_clause:
            continue
        cited_ns = [n for n in _extract_document_citation_numbers(clause) if n in norm_evidence]
        if not cited_ns:
            return FastPassDecision(eligible=False, reject_reason="uncited_clause")
        if len(cited_ns) > max_cites:
            return FastPassDecision(eligible=False, reject_reason="multi_cite_exceeds_cap")
        max_seen_cites = max(max_seen_cites, len(cited_ns))
        ok, reason, ov = _evaluate_clause_fast_pass(
            clean_clause=clean_clause,
            cited_ns=cited_ns,
            norm_evidence=norm_evidence,
            meta_map=meta_map,
            min_overlap=min_ov,
            min_tail_overlap=min_tail,
        )
        if not ok:
            return FastPassDecision(
                eligible=False,
                reject_reason=reason or "clause_check_failed",
                verified_clauses=verified,
                max_citations_per_clause=max_seen_cites,
                min_clause_overlap=round(min(min_seen, ov), 4),
            )
        min_seen = min(min_seen, ov)
        verified += 1

    if verified < 1:
        return FastPassDecision(eligible=False, reject_reason="no_verified_clauses")
    return FastPassDecision(
        eligible=True,
        reject_reason=None,
        verified_clauses=verified,
        max_citations_per_clause=max_seen_cites,
        min_clause_overlap=round(min_seen, 4),
        aligned_windows_used=verified,
    )


def attach_deterministic_citations(
    *,
    query: str,
    answer: str,
    evidence_by_n: Mapping[int, str],
    evidence_meta_by_n: Mapping[int, str] | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """W35-07 0ms deterministic span-overlap citation attachment for Search answers omitting [n].

    Recovers genuinely grounded Search answers that omitted bracket markers instead of discarding
    them to ``weak_evidence``, while FAILING CLOSED (returning ``None``) whenever any sentence
    contains ungrounded numbers/versions/codes, inverted polarity/relations, or weak lexical overlap.
    """
    norm_answer = unicodedata.normalize("NFC", (answer or "").strip())
    if not norm_answer or not evidence_by_n:
        return None, {"repaired": False, "reason": "empty_input"}

    norm_evidence = {
        int(k): unicodedata.normalize("NFC", str(v or ""))
        for k, v in evidence_by_n.items()
        if str(v or "").strip()
    }
    if not norm_evidence:
        return None, {"repaired": False, "reason": "empty_evidence"}
    meta_map = {int(k): str(v or "") for k, v in (evidence_meta_by_n or {}).items()}

    # Never attach citations onto a refusal/abstention prose draft
    disp = classify_answer_disposition(
        query=query,
        answer=norm_answer,
        evidence_by_n=norm_evidence,
    )
    if disp.disposition in {"pure_abstention", "cited_abstention"}:
        return None, {"repaired": False, "reason": "abstention_prose"}

    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(norm_answer) if s.strip()]
    if not raw_sentences:
        return None, {"repaired": False, "reason": "no_sentences"}

    rebuilt: list[str] = []
    attached_ns: list[int] = []
    substantive_total = 0
    substantive_cited = 0
    all_evidence_union = "\n".join(norm_evidence[n] for n in sorted(norm_evidence))
    all_safe_meta = _extract_safe_metadata_corpus(meta_map, sorted(norm_evidence))

    _OPPOSITE_DIR_PAIRS = frozenset({
        ("GT", "LT"), ("LT", "GT"), ("GTE", "LTE"), ("LTE", "GTE"),
        ("GTE", "LT"), ("LT", "GTE"), ("GT", "LTE"), ("LTE", "GT"),
        ("INC", "DEC"), ("DEC", "INC"), ("MIN", "MAX"), ("MAX", "MIN"),
        ("BEFORE", "AFTER"), ("AFTER", "BEFORE"),
    })

    def _has_polarity_conflict(clause_txt: str, span_txt: str) -> bool:
        c_negs, c_dirs = _polarity_tokens(clause_txt)
        s_negs, s_dirs = _polarity_tokens(span_txt)
        # Flag opposite negation presence (e.g. "is required" vs "is not required")
        if bool(c_negs) != bool(s_negs):
            return True
        if set(c_negs) != set(s_negs):
            return True
        # Flag inverted directional comparators ("above" vs "below", "min" vs "max", "inc" vs "dec")
        c_dir_set, s_dir_set = set(c_dirs), set(s_dirs)
        for cd in c_dir_set:
            for sd in s_dir_set:
                if (cd, sd) in _OPPOSITE_DIR_PAIRS and cd not in s_dir_set:
                    return True
        if c_dir_set and not s_dir_set:
            return True
        return False

    for sent in raw_sentences:
        clean_sent = _strip_prose_citation_brackets(sent).strip()
        if not clean_sent:
            continue
        existing_valid = [n for n in _extract_document_citation_numbers(sent) if n in norm_evidence]
        if existing_valid:
            rebuilt.append(sent)
            attached_ns.extend(existing_valid)
            substantive_total += 1
            substantive_cited += 1
            continue

        plain_hdr = _strip_markdown_framing(clean_sent)
        if (
            len(plain_hdr) < 90
            and (plain_hdr.endswith(":") or _PURE_HEADING_RE.match(clean_sent))
            and not _ALL_NUM_TOKEN_RE.search(plain_hdr)
        ):
            rebuilt.append(sent)
            continue

        if _META_ABSENCE_RE.search(clean_sent):
            rebuilt.append(sent)
            continue

        sent_words = _extract_normalized_content_words(clean_sent)
        if not sent_words:
            rebuilt.append(sent)
            continue

        substantive_total += 1
        # Hard numeric/version check across union of retrieved evidence FIRST:
        # ANY fabricated number or version not present in ANY retrieved section fails closed immediately!
        union_nums_ok, union_num_reason = _clause_numbers_and_tokens_grounded(
            clean_sent, all_evidence_union, all_safe_meta
        )
        if not union_nums_ok and (
            union_num_reason
            and (union_num_reason.startswith("numeric_mismatch") or union_num_reason.startswith("version_mismatch"))
        ):
            return None, {"repaired": False, "reason": union_num_reason}

        sent_has_num_or_code = bool(
            _ALL_NUM_TOKEN_RE.search(_LIST_ENUM_PREFIX_RE.sub("", clean_sent))
            or _extract_technical_identifiers(clean_sent)
        )
        scored_candidates: list[tuple[float, int, bool, bool]] = []
        for n in sorted(norm_evidence):
            body = norm_evidence[n]
            safe_meta = _extract_safe_metadata_corpus(meta_map, [n])
            windows = _select_aligned_evidence_windows(clean_sent, body)
            widest = windows[-1]
            if _has_inverted_asymmetric_relation(clean_sent, widest):
                scored_candidates.append((-1.0, n, False, True))
                continue
            nums_ok, _ = _clause_numbers_and_tokens_grounded(clean_sent, body, safe_meta)
            # Check polarity against tightest window or full passage
            pol_ok = any(not _has_polarity_conflict(clean_sent, w) for w in windows)
            if not pol_ok and not _has_polarity_conflict(clean_sent, body):
                pol_ok = True
            ratio, matched_cnt, _ = _compute_clause_overlap(clean_sent, body, safe_meta)
            min_ratio = 0.25 if sent_has_num_or_code else 0.32
            min_shared = 1 if sent_has_num_or_code else min(2, len(sent_words))
            if matched_cnt < min_shared or ratio < min_ratio:
                continue
            if not pol_ok:
                scored_candidates.append((-0.5, n, nums_ok, True))
                continue
            score = ratio + (0.30 if (sent_has_num_or_code and nums_ok) else 0.0) + (0.02 * matched_cnt)
            scored_candidates.append((score, n, nums_ok, False))

        # If every overlapping section had a polarity or relation inversion -> fail closed!
        if scored_candidates and all(is_conflict for _sc, _n, _no, is_conflict in scored_candidates):
            return None, {"repaired": False, "reason": "polarity_or_relation_conflict"}

        valid_cands = sorted(
            [(sc, n, nums_ok) for sc, n, nums_ok, is_conf in scored_candidates if not is_conf],
            key=lambda x: (-int(x[2]), -x[0], x[1]),
        )
        chosen_ns: list[int] = []
        if valid_cands:
            top_sc, top_n, top_nums_ok = valid_cands[0]
            if top_nums_ok:
                chosen_ns = [top_n]
            elif len(valid_cands) >= 2:
                # Allow 2-section synthesis when union(n1, n2) grounds 100% of numbers/tokens
                pair_ns = [valid_cands[0][1], valid_cands[1][1]]
                pair_body = "\n".join(norm_evidence[pn] for pn in pair_ns)
                pair_meta = _extract_safe_metadata_corpus(meta_map, pair_ns)
                pair_ok, _ = _clause_numbers_and_tokens_grounded(clean_sent, pair_body, pair_meta)
                if pair_ok:
                    chosen_ns = sorted(pair_ns)
            elif not sent_has_num_or_code and top_sc >= 0.35:
                chosen_ns = [top_n]

        if not chosen_ns:
            # Never silently accept an ungrounded single-sentence answer or numeric-bearing sentence
            if sent_has_num_or_code or len(raw_sentences) == 1:
                return None, {"repaired": False, "reason": "sentence_ungroundable"}
            rebuilt.append(sent)
            continue

        cite_str = " ".join(f"[{cn}]" for cn in chosen_ns)
        m_end = re.search(r"([.!?。！？]+)\s*$", sent)
        if m_end:
            cited_sent = f"{sent[: m_end.start()].rstrip()} {cite_str}{m_end.group(1)}"
        else:
            cited_sent = f"{sent.rstrip()} {cite_str}"
        rebuilt.append(cited_sent)
        attached_ns.extend(chosen_ns)
        substantive_cited += 1

    if substantive_total == 0 or substantive_cited == 0:
        return None, {"repaired": False, "reason": "no_substantive_citations_attached"}
    if (substantive_cited / substantive_total) < 0.65:
        return None, {
            "repaired": False,
            "reason": "insufficient_sentence_grounding_coverage",
            "sentences_cited": substantive_cited,
            "substantive_total": substantive_total,
        }

    repaired_text = " ".join(rebuilt).strip()
    return repaired_text, {
        "repaired": True,
        "reason": "deterministic_span_overlap",
        "sentences_cited": substantive_cited,
        "substantive_total": substantive_total,
        "citations_attached": sorted(set(attached_ns)),
    }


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
    raw_disp = str(parsed.get("answer_disposition") or "").strip().lower()
    answer_disposition: AnswerDisposition | None = (
        raw_disp  # type: ignore[assignment]
        if raw_disp in {"answered", "partial_answered", "cited_abstention", "pure_abstention"}
        else None
    )
    return ClaimAuditResult(
        verdict=verdict,
        unsupported_claims=unsupported,
        missing_info=missing,
        suggested_action=raw_action,  # type: ignore[arg-type]
        target_unit_ref=target_ref,
        followup_query=followup,
        reason=reason,
        answer_disposition=answer_disposition,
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
                '"answer_disposition": "answered" | "partial_answered" | "cited_abstention" | "pure_abstention", '
                '"unsupported_claims": ["..."], "missing_info": ["..."], '
                '"suggested_action": "none" | "expand_unit" | "search_more" | "trim_claims", '
                '"target_unit_ref": "u1" | null, "followup_query": "..." | null, "reason": "<short>"}\n'
                "Rules:\n"
                '- "answer_disposition": "answered" (core question answered), "partial_answered" (at least one core '
                'part answered with [n]/[R#] and another sub-part absent), "cited_abstention" (core asked fact is '
                'absent even though [n]/[R#] are cited to explain neighboring/related context), or "pure_abstention" '
                "(plain refusal).\n"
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
            complete_with_opts = getattr(llm, "complete_with_options", None)
            fast_model = getattr(settings, "cortex_fast_model", None)
            if callable(complete_with_opts) and fast_model:
                raw = await asyncio.wait_for(
                    complete_with_opts(
                        messages,
                        response_format={"type": "json_object"},
                        temperature=0.0,
                        model_override=fast_model,
                        enable_thinking=False,
                    ),
                    timeout=_critic_verifier_timeout_seconds(),
                )
            else:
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
    pre_disp = classify_answer_disposition(
        query=query,
        answer=answer,
        evidence_by_n=mutable_ev,
        session_evidence_by_ref=session_evidence_by_ref,
        operational_evidence_by_ref=op_map,
    )
    if pre_audit.looks_like_pure_refusal or pre_disp.disposition in {"pure_abstention", "cited_abstention"}:
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
            answer_disposition=pre_disp.disposition,
            abstention_explanation=(
                answer.strip() if pre_disp.disposition == "cited_abstention" and answer.strip() else None
            ),
        )
    evidence_block = _format_evidence_for_critic(
        mutable_ev, mutable_meta, session_evidence_by_ref, op_map
    )
    if not evidence_block:
        return ClaimRepairOutcome(
            answer=answer,
            answer_status="answered",
            no_answer_reason=None,
            answer_disposition="answered",
        )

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
            answer_disposition="pure_abstention",
        )

    post_critic_disp = classify_answer_disposition(
        query=query,
        answer=answer,
        evidence_by_n=mutable_ev,
        session_evidence_by_ref=session_evidence_by_ref,
        operational_evidence_by_ref=op_map,
        critic_verdict=audit.verdict,
        critic_disposition=audit.answer_disposition,
    )
    if (
        post_critic_disp.disposition in {"cited_abstention", "pure_abstention"}
        and audit.suggested_action not in {"expand_unit", "search_more"}
    ):
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
            answer_disposition=post_critic_disp.disposition,
            abstention_explanation=(
                answer.strip()
                if post_critic_disp.disposition == "cited_abstention" and answer.strip()
                else None
            ),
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
            answer_disposition="answered",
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
            answer_disposition="partial_answered",
        )

    # Pure refusal or completely unrelated with no actionable repair hint -> fail closed cleanly
    if audit.verdict == "insufficient" and audit.suggested_action not in {"expand_unit", "search_more"}:
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
            answer_disposition=post_critic_disp.disposition,
            abstention_explanation=(
                answer.strip()
                if post_critic_disp.disposition == "cited_abstention" and answer.strip()
                else None
            ),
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
    re_disp = classify_answer_disposition(
        query=query,
        answer=revised,
        evidence_by_n=mutable_ev,
        session_evidence_by_ref=session_evidence_by_ref,
        operational_evidence_by_ref=op_map,
    )
    if (
        not has_valid_grounding
        or re_pre.looks_like_pure_refusal
        or re_disp.disposition in {"pure_abstention", "cited_abstention"}
    ):
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
            answer_disposition=re_disp.disposition,
            abstention_explanation=(
                revised.strip() if re_disp.disposition == "cited_abstention" and revised.strip() else None
            ),
        )
    if re_pre.suspect_numbers:
        # Revised draft still contains unverified numbers -> fail closed cleanly
        return ClaimRepairOutcome(
            answer="",
            answer_status="no_answer",
            no_answer_reason="unsupported_claim",
            answer_disposition="pure_abstention",
        )
    is_partial = (repair_mode == "trim_partial") or re_disp.partial
    return ClaimRepairOutcome(
        answer=revised,
        answer_status="answered",
        no_answer_reason=None,
        partial=is_partial,
        repaired=True,
        repair_action=repair_action,
        answer_disposition="partial_answered" if is_partial else "answered",
    )
