"""ACL-scoped hierarchical document reading & parent-header stitching over CanonicalBlocks.

Provides three progressive-disclosure primitives without requiring DB schema migrations:
1. ``stitch_parent_headers`` — automatically prepends missing parent heading / clause lead-in
   blocks (e.g. penalty brackets like ``3. Phạt tiền từ ... sau đây:``) when a SearchUnit starts
   mid-list or mid-clause.
2. ``expand_search_unit_window`` — zooms out around a retrieved SearchUnit by ordinal window.
3. ``read_document_section`` / ``list_authorized_documents`` — reads named sections or pages and
   lists verified ``SEARCH_READY`` documents strictly within the caller's authorized source set.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import and_, func, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from sag_api.core.logging import get_logger
from sag_api.db.models import CanonicalBlock, Document, DocumentVersion, SearchUnit
from sag_api.enums import DocumentStatus
from sag_api.sag import RetrievedSection
from sag_api.services.revocation_guard import BLOCKED_VERSION_STATUSES

log = get_logger("context_expansion")

_READY_SEARCH_STATUSES = ("READY", "SEARCH_READY")
_ACTIVE_DOC_STATUSES = (
    DocumentStatus.PENDING,
    DocumentStatus.LOADING,
    DocumentStatus.EXTRACTING,
    DocumentStatus.READY,
)

# Sub-item / continuation openers that strongly indicate missing parent lead-in context
_CONTINUATION_OPEN_RE = re.compile(
    r"^\s*(?:"
    r"[a-zđ]\)|"  # a), b), đ)
    r"\([a-z0-9đ]+\)|"  # (a), (1)
    r"[-•*+–—]\s+|"  # bullet list
    r"\d+\.\d+[.)]\s+|"  # nested sub-clause 3.1.
    r"(?:điểm|khoản|mục)\s+[a-z0-9đ]+\b"
    r")",
    re.IGNORECASE,
)

# Peer top-level numbered clause (e.g. "3. Phạt tiền...", "4) Penalty...") — NOT nested sub-clause "3.1."
_NUMBERED_CLAUSE_OPEN_RE = re.compile(r"^\s*\d+[.)]\s+\S+")

# Structural article/chapter/section header (may serve as parent heading even if stored as paragraph)
_STRUCTURAL_HEADER_RE = re.compile(
    r"^\s*(?:#{1,6}\s+|(?:điều|chương|mục|phần|article|section|chapter)\s+[0-9ivxlcdm]+)",
    re.IGNORECASE,
)

# Clause/list lead-in or structural header (NEVER plain sibling numbered clauses like "3. Phạt tiền...")
_LEAD_IN_LINE_RE = re.compile(
    r"(?:"
    r"^\s*(?:điều|chương|mục|phần|article|section|chapter)\s+[0-9ivxlcdm]+|"
    r":\s*$"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ExpandedUnitResult:
    """One verified, ACL-scoped expanded document excerpt."""

    section: RetrievedSection
    before_added: int
    after_added: int
    total_blocks: int
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class DocumentInventoryItem:
    """Verified active SEARCH_READY document metadata for catalog/inventory queries."""

    document_id: str
    document_version_id: str
    source_id: str
    source_name: str
    filename: str
    version_no: int
    page_count: int
    authority_tier: int | None
    effective_from: datetime | None
    top_headings: tuple[str, ...]


def _norm_fold(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text or "")
    return " ".join(normalized.casefold().split())


_DOC_TOKEN_RE = re.compile(r"[a-z0-9]+")
_GENERIC_DOC_WRAPPER_TOKENS = frozenset(
    {
        "tai",
        "lieu",
        "tep",
        "file",
        "van",
        "ban",
        "document",
        "documents",
        "doc",
        "nghi",
        "dinh",
        "thong",
        "tu",
        "quyet",
        "luat",
        "chinh",
        "sach",
        "quy",
        "che",
        "huong",
        "dan",
        "bo",
        "ve",
        "cua",
        "cac",
        "nhung",
        "trong",
        "lien",
        "quan",
        "den",
        "the",
        "of",
        "and",
        "for",
        "in",
        "on",
        "to",
        "a",
        "an",
        "related",
        "about",
    }
)


def _ascii_fold(text: str) -> str:
    """Fold Vietnamese/Unicode diacritics (including đ/Đ -> d) to lowercase ASCII."""
    if not text:
        return ""
    mapped = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", mapped)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.casefold()


def _doc_tokens(text: str) -> list[str]:
    return _DOC_TOKEN_RE.findall(_ascii_fold(text))


def _score_document_match(
    query: str,
    *,
    filename: str,
    headings: Sequence[str] = (),
    lead_text: str = "",
) -> int:
    """Rank how strongly a document matches a human title or filename query (0 = no match).

    Handles sanitized filenames (slashes/diacritics stripped into underscores or hyphens) by
    matching accent-folded tokens across both filename and extracted headings without allowing
    partial numeric substrings (e.g. '100' matching '1000067').
    """
    raw_q = _norm_fold(query)
    if not raw_q:
        return 1
    fname_fold = _norm_fold(filename)
    if fname_fold == raw_q:
        return 100

    q_ascii = " ".join(_doc_tokens(query))
    fname_ascii = " ".join(_doc_tokens(filename))
    if q_ascii and fname_ascii == q_ascii:
        return 95
    if raw_q in fname_fold:
        return 90 if fname_fold.startswith(raw_q) else 85
    if q_ascii and q_ascii in fname_ascii:
        return 80 if fname_ascii.startswith(q_ascii) else 75

    q_tokens = list(dict.fromkeys(_doc_tokens(query)))
    if not q_tokens:
        return 0

    heading_text = " ".join(headings)
    if q_ascii and q_ascii in " ".join(_doc_tokens(heading_text)):
        return 70

    doc_token_set = set(_doc_tokens(filename))
    doc_token_set.update(_doc_tokens(heading_text))
    if not headings and lead_text:
        doc_token_set.update(_doc_tokens(lead_text[:200]))

    # Exact whole-token check over specific tokens (ignoring generic wrappers like "Nghị định",
    # "tài liệu", "file" when concrete identifier/topic tokens are present).
    specific_tokens = [t for t in q_tokens if t not in _GENERIC_DOC_WRAPPER_TOKENS]
    required = specific_tokens if specific_tokens else q_tokens
    if all(tok in doc_token_set for tok in required):
        matched_all = sum(1 for tok in q_tokens if tok in doc_token_set)
        return 50 + min(19, matched_all)
    return 0


async def _load_document_block_metadata(
    session: AsyncSession,
    ver_ids: Sequence[str],
) -> tuple[dict[str, int], dict[str, list[str]], dict[str, str]]:
    """Fetch bounded page counts, top headings, and lead snippet without loading full doc bodies."""
    if not ver_ids:
        return {}, {}, {}
    page_stmt = (
        select(
            CanonicalBlock.document_version_id,
            func.max(CanonicalBlock.page_to),
        )
        .where(CanonicalBlock.document_version_id.in_(ver_ids))
        .group_by(CanonicalBlock.document_version_id)
    )
    max_page_by_ver: dict[str, int] = {
        str(vid): int(max_p or 0)
        for vid, max_p in (await session.execute(page_stmt)).all()
    }
    meta_stmt = (
        select(
            CanonicalBlock.document_version_id,
            CanonicalBlock.block_type,
            CanonicalBlock.normalized_text,
            CanonicalBlock.ordinal,
        )
        .where(
            CanonicalBlock.document_version_id.in_(ver_ids),
            or_(CanonicalBlock.block_type == "heading", CanonicalBlock.ordinal == 0),
        )
        .order_by(CanonicalBlock.document_version_id.asc(), CanonicalBlock.ordinal.asc())
    )
    headings_by_ver: dict[str, list[str]] = {}
    lead_by_ver: dict[str, str] = {}
    for ver_id, btype, text, ordinal in (await session.execute(meta_stmt)).all():
        vid = str(ver_id)
        clean = " ".join((text or "").split())
        if not clean:
            continue
        if ordinal == 0 and vid not in lead_by_ver:
            lead_by_ver[vid] = clean[:200]
        if btype == "heading":
            h_list = headings_by_ver.setdefault(vid, [])
            clipped = clean[:100]
            if len(h_list) < 4 and clipped not in h_list:
                h_list.append(clipped)
    return max_page_by_ver, headings_by_ver, lead_by_ver


def _is_nested_continuation(content: str) -> bool:
    """True when content opens with a nested sub-item (a), (1), bullet, 3.1., điểm...) or lowercase continuation."""
    stripped = (content or "").lstrip()
    if not stripped:
        return False
    if _CONTINUATION_OPEN_RE.match(stripped):
        return True
    return stripped[0].islower()


def _is_standalone_numbered_clause(content: str) -> bool:
    """True when content opens with a top-level numbered clause ('4. ...'), not a nested sub-clause ('3.1. ...')."""
    stripped = (content or "").lstrip()
    if not stripped or _CONTINUATION_OPEN_RE.match(stripped):
        return False
    return bool(_NUMBERED_CLAUSE_OPEN_RE.match(stripped))


def _is_structural_header_block(block: CanonicalBlock) -> bool:
    text = (block.normalized_text or "").strip()
    if not text:
        return False
    if block.block_type == "heading":
        return True
    return bool(_STRUCTURAL_HEADER_RE.match(text))


def _needs_parent_context(content: str) -> bool:
    stripped = (content or "").lstrip()
    if not stripped:
        return False
    if _is_nested_continuation(stripped):
        return True
    # Also stitch a parent heading/article header when the first line is not already a structural header
    first_line = stripped.splitlines()[0].strip()
    if len(first_line) > 0 and not _STRUCTURAL_HEADER_RE.match(first_line):
        return True
    return False


def _is_lead_in_block(block: CanonicalBlock, *, target_content: str | None = None) -> bool:
    """Return True iff ``block`` is a valid parent lead-in for ``target_content`` (S06-009).

    Only qualifies if:
    (a) ``block.block_type == "heading"``, OR
    (b) starts with a structural article/chapter/section header (Điều/Chương/Mục/Phần/Article/Section/Chapter), OR
    (c) ends with ``:`` introducing nested sub-items AND ``target_content`` (when provided) is a nested
        continuation/sub-item rather than a peer top-level numbered clause (e.g. ``4. ...`` following ``3. ...``).
    """
    text = (block.normalized_text or "").strip()
    if not text:
        return False
    if _is_structural_header_block(block):
        return True
    if not text.endswith(":"):
        return False
    if target_content is None:
        return True
    if _is_standalone_numbered_clause(target_content):
        return False
    return _is_nested_continuation(target_content)


def _section_path_compatible(child_path: str, candidate_path: str) -> bool:
    child = _norm_fold(child_path)
    cand = _norm_fold(candidate_path)
    if not child or not cand:
        return True
    if child == cand or child.startswith(cand) or cand.startswith(child):
        return True
    child_root = child.split(">")[0].split("/")[0].strip()
    cand_root = cand.split(">")[0].split("/")[0].strip()
    return bool(child_root and cand_root and child_root == cand_root)


def _select_parent_prefix_blocks(
    preceding_desc: Sequence[CanonicalBlock],
    *,
    section_content: str,
    section_path: str,
    max_prefix_chars: int,
) -> list[CanonicalBlock]:
    """Walk backwards from a chunk start to pick the nearest lead-in clause and parent heading."""
    if not preceding_desc:
        return []
    content_folded = _norm_fold(section_content)
    allow_colon_lead_in = _is_nested_continuation(section_content) and not _is_standalone_numbered_clause(
        section_content
    )
    picked_lead: CanonicalBlock | None = None
    picked_heading: CanonicalBlock | None = None

    for block in preceding_desc:
        if block.is_boilerplate:
            continue
        text = (block.normalized_text or "").strip()
        if not text:
            continue
        if not _section_path_compatible(section_path, block.section_path or ""):
            # Stop climbing once we cross into an unrelated section
            if picked_lead is not None or picked_heading is not None:
                break
            continue
        folded = _norm_fold(text)
        if folded and folded in content_folded:
            continue
        if _is_structural_header_block(block):
            if picked_heading is None:
                picked_heading = block
                if picked_lead is not None or not allow_colon_lead_in:
                    break
            continue
        if (
            allow_colon_lead_in
            and picked_lead is None
            and _is_lead_in_block(block, target_content=section_content)
        ):
            picked_lead = block
            continue

    ordered: list[CanonicalBlock] = []
    if picked_heading is not None:
        ordered.append(picked_heading)
    if picked_lead is not None and (picked_heading is None or picked_lead.id != picked_heading.id):
        ordered.append(picked_lead)

    if not ordered:
        return []

    kept: list[CanonicalBlock] = []
    used = 0
    for block in ordered:
        text_len = len((block.normalized_text or "").strip())
        if used + text_len <= max_prefix_chars or not kept:
            kept.append(block)
            used += text_len + 1
    return kept


async def stitch_parent_headers(
    session: AsyncSession,
    sections: Sequence[RetrievedSection],
    *,
    authorized_source_ids: Collection[str],
    lookback_blocks: int = 8,
    max_prefix_chars: int = 520,
) -> list[RetrievedSection]:
    """Automatically prepend missing parent heading/clause lead-ins for canonical SearchUnits.

    Uses at most 2 bulk SQL queries across the entire section list and enforces strict
    source ACL + active SEARCH_READY guards.
    """
    section_list = list(sections)
    if not section_list or not authorized_source_ids:
        return section_list

    allowed_ids = set(authorized_source_ids)
    candidate_unit_ids: list[str] = []
    for sec in section_list:
        uid = sec.search_unit_id or sec.chunk_id
        if (
            uid
            and sec.canonical_evidence_verified
            and _needs_parent_context(sec.content)
        ):
            candidate_unit_ids.append(uid)

    if not candidate_unit_ids:
        return section_list

    now = datetime.now(UTC)
    from_blk = aliased(CanonicalBlock)
    stmt = (
        select(
            SearchUnit.id,
            SearchUnit.document_version_id,
            from_blk.ordinal,
            Document.source_id,
        )
        .join(from_blk, from_blk.id == SearchUnit.block_from_id)
        .join(DocumentVersion, DocumentVersion.id == SearchUnit.document_version_id)
        .join(Document, Document.id == DocumentVersion.document_id)
        .where(
            SearchUnit.id.in_(set(candidate_unit_ids)),
            Document.source_id.in_(allowed_ids),
            Document.is_active.is_(True),
            Document.status.in_(_ACTIVE_DOC_STATUSES),
            DocumentVersion.search_status.in_(_READY_SEARCH_STATUSES),
            DocumentVersion.knowledge_eligible.is_(True),
            DocumentVersion.status.notin_(BLOCKED_VERSION_STATUSES),
            DocumentVersion.valid_from <= now,
            DocumentVersion.valid_to > now,
        )
    )
    try:
        rows = (await session.execute(stmt)).all()
    except SQLAlchemyError as exc:
        log.warning("Parent-header stitching lookup failed (%s); keeping original sections", type(exc).__name__)
        return section_list

    unit_loc: dict[str, tuple[str, int]] = {}
    version_ranges: dict[str, tuple[int, int]] = {}
    for unit_id, version_id, from_ord, _source_id in rows:
        if from_ord is None or int(from_ord) <= 0:
            continue
        start_ord = int(from_ord)
        unit_loc[str(unit_id)] = (str(version_id), start_ord)
        lo = max(0, start_ord - max(1, lookback_blocks))
        hi = start_ord - 1
        prev_range = version_ranges.get(str(version_id))
        if prev_range is None:
            version_ranges[str(version_id)] = (lo, hi)
        else:
            version_ranges[str(version_id)] = (min(prev_range[0], lo), max(prev_range[1], hi))

    if not version_ranges:
        return section_list

    range_filters = [
        and_(
            CanonicalBlock.document_version_id == ver_id,
            CanonicalBlock.ordinal >= lo,
            CanonicalBlock.ordinal <= hi,
        )
        for ver_id, (lo, hi) in version_ranges.items()
    ]
    blk_stmt = (
        select(CanonicalBlock)
        .where(or_(*range_filters))
        .order_by(CanonicalBlock.document_version_id.asc(), CanonicalBlock.ordinal.asc())
    )
    try:
        neighbor_blocks = list((await session.scalars(blk_stmt)).all())
    except SQLAlchemyError as exc:
        log.warning("Parent-header block fetch failed (%s); keeping original sections", type(exc).__name__)
        return section_list

    blocks_by_version: dict[str, list[CanonicalBlock]] = {}
    for block in neighbor_blocks:
        blocks_by_version.setdefault(str(block.document_version_id), []).append(block)

    stitched: list[RetrievedSection] = []
    for sec in section_list:
        uid = sec.search_unit_id or sec.chunk_id
        loc = unit_loc.get(str(uid)) if uid else None
        if loc is None:
            stitched.append(sec)
            continue
        ver_id, start_ord = loc
        lo = max(0, start_ord - max(1, lookback_blocks))
        preceding_desc = [
            b
            for b in reversed(blocks_by_version.get(ver_id, ()))
            if lo <= b.ordinal < start_ord
        ]
        prefix_blocks = _select_parent_prefix_blocks(
            preceding_desc,
            section_content=sec.content,
            section_path=sec.section_path or sec.heading or "",
            max_prefix_chars=max_prefix_chars,
        )
        if not prefix_blocks:
            stitched.append(sec)
            continue
        prefix_text = "\n".join((b.normalized_text or "").strip() for b in prefix_blocks).strip()
        if len(prefix_text) > max_prefix_chars:
            prefix_text = prefix_text[: max_prefix_chars - 1].rstrip() + "…"
        merged_content = f"[Ngữ cảnh đầu mục/khoản cha]\n{prefix_text}\n---\n{sec.content.strip()}"
        first_blk = prefix_blocks[0]
        new_page_from = (
            min(sec.page_from, int(first_blk.page_from))
            if sec.page_from is not None
            else int(first_blk.page_from)
        )
        stitched.append(
            sec.model_copy(
                update={
                    "content": merged_content,
                    "block_from_id": str(first_blk.id),
                    "page_from": new_page_from,
                }
            )
        )
    return stitched


def _build_section_from_blocks(
    blocks: Sequence[CanonicalBlock],
    *,
    doc: Document,
    ver: DocumentVersion,
    source: Any,
    unit_id: str | None = None,
    max_chars: int = 2800,
) -> tuple[RetrievedSection, bool]:
    parts: list[str] = []
    used = 0
    truncated = False
    kept_blocks: list[CanonicalBlock] = []
    for blk in blocks:
        text = (blk.normalized_text or "").strip()
        if not text:
            continue
        if used + len(text) > max_chars and kept_blocks:
            truncated = True
            break
        if len(text) > max_chars and not kept_blocks:
            text = text[: max_chars - 1].rstrip() + "…"
            truncated = True
        parts.append(text)
        kept_blocks.append(blk)
        used += len(text) + 2

    if not kept_blocks:
        kept_blocks = list(blocks[:1])
        parts = [(kept_blocks[0].normalized_text or "").strip()]

    first_blk = kept_blocks[0]
    last_blk = kept_blocks[-1]
    content = "\n\n".join(parts).strip()
    anchor = str(first_blk.source_anchor or "").strip() or f"p{first_blk.page_from}:b{first_blk.ordinal}"
    section_path = str(first_blk.section_path or last_blk.section_path or "").strip()
    heading = section_path or doc.filename
    chunk_key = unit_id or f"exp:{ver.id}:{first_blk.ordinal}-{last_blk.ordinal}"
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    section = RetrievedSection(
        chunk_id=chunk_key,
        search_unit_id=chunk_key,
        block_from_id=str(first_blk.id),
        block_to_id=str(last_blk.id),
        section_path=section_path or None,
        heading=heading,
        content=content,
        score=1.0,
        source_id=str(doc.source_id or getattr(source, "id", "")),
        source_config_id=str(getattr(source, "sag_source_config_id", "") or ""),
        project_id=doc.project_id,
        document_id=str(doc.id),
        document_version_id=str(ver.id),
        document_name=str(doc.filename),
        version_no=int(ver.version_no),
        page_from=int(min(b.page_from for b in kept_blocks)),
        page_to=int(max(b.page_to for b in kept_blocks)),
        anchor=anchor,
        content_hash=content_hash,
        canonical_evidence_verified=True,
        authority_tier=ver.authority_tier,
        effective_from=ver.effective_from,
        valid_to=ver.valid_to,
        scope_tags=tuple(ver.scope_tags_json or ()),
    )
    return section, truncated


async def expand_search_unit_window(
    session: AsyncSession,
    *,
    search_unit_id: str,
    authorized_source_ids: Collection[str],
    source_by_id: Mapping[str, Any],
    before_blocks: int = 2,
    after_blocks: int = 2,
    max_chars: int = 2800,
) -> ExpandedUnitResult | None:
    """Expand around a canonical SearchUnit by block ordinal window within authorized sources."""
    if not search_unit_id or not authorized_source_ids:
        return None
    before_n = max(0, min(8, int(before_blocks)))
    after_n = max(0, min(8, int(after_blocks)))

    now = datetime.now(UTC)
    from_blk = aliased(CanonicalBlock)
    to_blk = aliased(CanonicalBlock)
    stmt = (
        select(
            SearchUnit,
            DocumentVersion,
            Document,
            from_blk.ordinal,
            to_blk.ordinal,
        )
        .join(from_blk, from_blk.id == SearchUnit.block_from_id)
        .join(to_blk, to_blk.id == SearchUnit.block_to_id)
        .join(DocumentVersion, DocumentVersion.id == SearchUnit.document_version_id)
        .join(Document, Document.id == DocumentVersion.document_id)
        .where(
            SearchUnit.id == search_unit_id,
            Document.source_id.in_(set(authorized_source_ids)),
            Document.is_active.is_(True),
            Document.status.in_(_ACTIVE_DOC_STATUSES),
            DocumentVersion.search_status.in_(_READY_SEARCH_STATUSES),
            DocumentVersion.knowledge_eligible.is_(True),
            DocumentVersion.status.notin_(BLOCKED_VERSION_STATUSES),
            DocumentVersion.valid_from <= now,
            DocumentVersion.valid_to > now,
        )
    )
    row = (await session.execute(stmt)).first()
    if row is None:
        return None
    unit, ver, doc, from_ord, to_ord = row
    source = source_by_id.get(str(doc.source_id or ""))
    if source is None:
        return None

    start_ord = max(0, int(from_ord) - before_n)
    end_ord = int(to_ord) + after_n
    # Also fetch up to 6 earlier blocks so we never lose the enclosing clause/heading
    header_probe_start = max(0, start_ord - 6)
    blk_stmt = (
        select(CanonicalBlock)
        .where(
            CanonicalBlock.document_version_id == ver.id,
            CanonicalBlock.ordinal >= header_probe_start,
            CanonicalBlock.ordinal <= end_ord,
        )
        .order_by(CanonicalBlock.ordinal.asc())
    )
    all_blocks = [b for b in (await session.scalars(blk_stmt)).all() if not b.is_boilerplate]
    window_blocks = [b for b in all_blocks if start_ord <= b.ordinal <= end_ord]
    if not window_blocks:
        return None

    earlier_desc = [b for b in reversed(all_blocks) if b.ordinal < start_ord]
    prefix_blocks = _select_parent_prefix_blocks(
        earlier_desc,
        section_content="\n".join(b.normalized_text for b in window_blocks),
        section_path=window_blocks[0].section_path or unit.section_path or "",
        max_prefix_chars=480,
    )
    final_blocks = [*prefix_blocks, *window_blocks]
    before_added = sum(1 for b in final_blocks if b.ordinal < int(from_ord))
    after_added = sum(1 for b in final_blocks if b.ordinal > int(to_ord))
    section, truncated = _build_section_from_blocks(
        final_blocks,
        doc=doc,
        ver=ver,
        source=source,
        unit_id=str(unit.id),
        max_chars=max_chars,
    )
    return ExpandedUnitResult(
        section=section,
        before_added=before_added,
        after_added=after_added,
        total_blocks=len(final_blocks),
        truncated=truncated,
    )


async def read_document_section(
    session: AsyncSession,
    *,
    document_query: str,
    authorized_source_ids: Collection[str],
    source_by_id: Mapping[str, Any],
    section_query: str | None = None,
    page_no: int | None = None,
    max_chars: int = 3200,
) -> ExpandedUnitResult | None:
    """Read a specific section or page of an authorized active SEARCH_READY document."""
    if not document_query or not authorized_source_ids:
        return None
    doc_needle = _norm_fold(document_query)
    if not doc_needle:
        return None

    now = datetime.now(UTC)
    doc_stmt = (
        select(Document, DocumentVersion)
        .join(DocumentVersion, DocumentVersion.document_id == Document.id)
        .where(
            Document.source_id.in_(set(authorized_source_ids)),
            Document.is_active.is_(True),
            Document.status.in_(_ACTIVE_DOC_STATUSES),
            DocumentVersion.search_status.in_(_READY_SEARCH_STATUSES),
            DocumentVersion.knowledge_eligible.is_(True),
            DocumentVersion.status.notin_(BLOCKED_VERSION_STATUSES),
            DocumentVersion.valid_from <= now,
            DocumentVersion.valid_to > now,
        )
        .order_by(DocumentVersion.version_no.desc())
    )
    rows = (await session.execute(doc_stmt)).all()
    latest_pairs: list[tuple[Document, DocumentVersion]] = []
    seen_docs: set[str] = set()
    for doc, ver in rows:
        if doc.id in seen_docs:
            continue
        seen_docs.add(doc.id)
        latest_pairs.append((doc, ver))
    if not latest_pairs:
        return None

    matched_pair: tuple[Document, DocumentVersion] | None = None
    best_score = 0
    for doc, ver in latest_pairs:
        if doc.id == document_query.strip():
            matched_pair = (doc, ver)
            best_score = 101
            break
        score = _score_document_match(document_query, filename=doc.filename)
        if score > best_score:
            best_score = score
            matched_pair = (doc, ver)

    if matched_pair is None:
        _, headings_by_ver, lead_by_ver = await _load_document_block_metadata(
            session, [ver.id for _, ver in latest_pairs]
        )
        for doc, ver in latest_pairs:
            vid = str(ver.id)
            score = _score_document_match(
                document_query,
                filename=doc.filename,
                headings=headings_by_ver.get(vid, ()),
                lead_text=lead_by_ver.get(vid, ""),
            )
            if score > best_score:
                best_score = score
                matched_pair = (doc, ver)
    if matched_pair is None:
        return None

    doc, ver = matched_pair
    source = source_by_id.get(str(doc.source_id or ""))
    if source is None:
        return None

    blk_stmt = (
        select(CanonicalBlock)
        .where(CanonicalBlock.document_version_id == ver.id)
        .order_by(CanonicalBlock.ordinal.asc())
    )
    all_blocks = [b for b in (await session.scalars(blk_stmt)).all() if not b.is_boilerplate]
    if not all_blocks:
        return None

    selected: list[CanonicalBlock] = []
    if page_no is not None and int(page_no) >= 1:
        p = int(page_no)
        selected = [b for b in all_blocks if b.page_from <= p <= b.page_to]
    elif section_query and _norm_fold(section_query):
        sec_needle = _norm_fold(section_query)
        path_matches = [b for b in all_blocks if sec_needle in _norm_fold(b.section_path or "")]
        if path_matches:
            selected = path_matches
        else:
            first_hit_idx = next(
                (i for i, b in enumerate(all_blocks) if sec_needle in _norm_fold(b.normalized_text or "")),
                None,
            )
            if first_hit_idx is not None:
                lo = max(0, first_hit_idx - 1)
                hi = min(len(all_blocks), first_hit_idx + 12)
                selected = all_blocks[lo:hi]
    else:
        selected = all_blocks[:12]

    if not selected:
        return None
    section, truncated = _build_section_from_blocks(
        selected,
        doc=doc,
        ver=ver,
        source=source,
        unit_id=None,
        max_chars=max_chars,
    )
    return ExpandedUnitResult(
        section=section,
        before_added=0,
        after_added=0,
        total_blocks=len(selected),
        truncated=truncated,
    )


async def list_authorized_documents(
    session: AsyncSession,
    *,
    authorized_source_ids: Collection[str],
    source_by_id: Mapping[str, Any],
    filter_query: str | None = None,
    limit: int = 50,
) -> list[DocumentInventoryItem]:
    """Deterministically list active SEARCH_READY documents within authorized sources."""
    if not authorized_source_ids:
        return []
    cap = max(1, min(200, int(limit)))
    now = datetime.now(UTC)
    stmt = (
        select(Document, DocumentVersion)
        .join(DocumentVersion, DocumentVersion.document_id == Document.id)
        .where(
            Document.source_id.in_(set(authorized_source_ids)),
            Document.is_active.is_(True),
            Document.status.in_(_ACTIVE_DOC_STATUSES),
            DocumentVersion.search_status.in_(_READY_SEARCH_STATUSES),
            DocumentVersion.knowledge_eligible.is_(True),
            DocumentVersion.status.notin_(BLOCKED_VERSION_STATUSES),
            DocumentVersion.valid_from <= now,
            DocumentVersion.valid_to > now,
        )
        .order_by(Document.filename.asc(), DocumentVersion.version_no.desc())
    )
    rows = (await session.execute(stmt)).all()
    all_latest: list[tuple[Document, DocumentVersion]] = []
    seen_doc_ids: set[str] = set()
    for doc, ver in rows:
        if doc.id in seen_doc_ids:
            continue
        seen_doc_ids.add(doc.id)
        all_latest.append((doc, ver))
    if not all_latest:
        return []

    raw_filter = (filter_query or "").strip()
    if not raw_filter:
        selected_pairs = all_latest[:cap]
        max_page_by_ver, headings_by_ver, _ = await _load_document_block_metadata(
            session, [ver.id for _, ver in selected_pairs]
        )
    else:
        max_page_by_ver, headings_by_ver, lead_by_ver = await _load_document_block_metadata(
            session, [ver.id for _, ver in all_latest]
        )
        scored: list[tuple[int, str, Document, DocumentVersion]] = []
        for doc, ver in all_latest:
            vid = str(ver.id)
            score = _score_document_match(
                raw_filter,
                filename=doc.filename,
                headings=headings_by_ver.get(vid, ()),
                lead_text=lead_by_ver.get(vid, ""),
            )
            if score > 0:
                scored.append((score, doc.filename, doc, ver))
        if not scored:
            return []
        scored.sort(key=lambda item: (-item[0], item[1]))
        selected_pairs = [(doc, ver) for _, _, doc, ver in scored[:cap]]

    items: list[DocumentInventoryItem] = []
    for doc, ver in selected_pairs:
        src = source_by_id.get(str(doc.source_id or ""))
        src_name = str(getattr(src, "name", "") or doc.source_id or "")
        items.append(
            DocumentInventoryItem(
                document_id=str(doc.id),
                document_version_id=str(ver.id),
                source_id=str(doc.source_id or ""),
                source_name=src_name,
                filename=str(doc.filename),
                version_no=int(ver.version_no),
                page_count=max_page_by_ver.get(str(ver.id), 0),
                authority_tier=ver.authority_tier,
                effective_from=ver.effective_from,
                top_headings=tuple(headings_by_ver.get(str(ver.id), ())),
            )
        )
    return items


async def outline_authorized_document(
    session: AsyncSession,
    *,
    document_query: str,
    authorized_source_ids: Collection[str],
    allowed_partition_ids: Collection[str] | None = None,
    max_headings: int = 80,
) -> dict[str, Any] | None:
    """Return ordered heading outline of a matched active SEARCH_READY canonical document."""
    if not document_query or not authorized_source_ids:
        return None
    if not _norm_fold(document_query):
        return None

    doc_stmt = (
        select(Document, DocumentVersion)
        .join(DocumentVersion, DocumentVersion.document_id == Document.id)
        .where(
            Document.source_id.in_(set(authorized_source_ids)),
            Document.is_active.is_(True),
            Document.status.in_(_ACTIVE_DOC_STATUSES),
            DocumentVersion.search_status.in_(_READY_SEARCH_STATUSES),
        )
        .order_by(DocumentVersion.version_no.desc())
    )
    rows = (await session.execute(doc_stmt)).all()
    partition_set = {str(p) for p in allowed_partition_ids if str(p)} if allowed_partition_ids else None
    latest_pairs: list[tuple[Document, DocumentVersion]] = []
    seen_docs: set[str] = set()
    for doc, ver in rows:
        if doc.id in seen_docs:
            continue
        if partition_set is not None:
            meta = ver.metadata_json if isinstance(ver.metadata_json, Mapping) else {}
            part_id = str(meta.get("security_partition_id") or "").strip()
            if part_id and part_id not in partition_set:
                continue
        seen_docs.add(doc.id)
        latest_pairs.append((doc, ver))
    if not latest_pairs:
        return None

    matched_pair: tuple[Document, DocumentVersion] | None = None
    best_score = 0
    for doc, ver in latest_pairs:
        if doc.id == document_query.strip():
            matched_pair = (doc, ver)
            best_score = 101
            break
        score = _score_document_match(document_query, filename=doc.filename)
        if score > best_score:
            best_score = score
            matched_pair = (doc, ver)
    if matched_pair is None:
        return None

    doc, ver = matched_pair
    cap = max(1, min(300, int(max_headings)))
    blk_stmt = (
        select(CanonicalBlock)
        .where(CanonicalBlock.document_version_id == ver.id)
        .order_by(CanonicalBlock.ordinal.asc())
    )
    blocks = [b for b in (await session.scalars(blk_stmt)).all() if not b.is_boilerplate]
    headings: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for blk in blocks:
        if blk.block_type == "heading":
            title = " ".join((blk.normalized_text or "").split())[:180]
            if title:
                headings.append(
                    {
                        "heading": title,
                        "section_path": blk.section_path or title,
                        "page_from": int(blk.page_from),
                        "ordinal": int(blk.ordinal),
                    }
                )
        elif blk.section_path and blk.section_path not in seen_paths:
            seen_paths.add(blk.section_path)
            headings.append(
                {
                    "heading": blk.section_path[:180],
                    "section_path": blk.section_path,
                    "page_from": int(blk.page_from),
                    "ordinal": int(blk.ordinal),
                }
            )
        if len(headings) >= cap:
            break
    return {
        "document_id": str(doc.id),
        "document_version_id": str(ver.id),
        "document_name": str(doc.filename),
        "version_no": int(ver.version_no),
        "authority_tier": ver.authority_tier,
        "headings": headings,
    }
