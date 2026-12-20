"""Reasoner, Deterministic ConflictResolver (R4), Combined Claims+Compose (I3), and Verifier.

Conflict resolution strict precedence (R4):
  1. Explicit lineage (SUPERSEDES edge or explicit "supersedes <doc>" / "superseded by <doc>" text)
  2. is_superseded loses
  3. Disjoint scope_tags -> SCOPED_EXCEPTION (coexistence, not contradiction)
  4. Lower authority_tier integer wins (1=Chính thức > 2=Quy chuẩn > 3=Hướng dẫn > 4=Nháp)
  5. Higher version (version_no / parsed vX.Y) wins within same authority tier
  6. Newer effective_from wins (relative to as_of)
  7. Otherwise UNRESOLVED_CONFLICT (both sides must be stated with [n])
updated_at is NEVER consulted.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from sag_api.core.config import settings
from sag_api.core.logging import get_logger
from sag_api.cortex.frame import _call_narrow_json_operator
from sag_api.cortex.ledger import EvidenceLedger
from sag_api.cortex.state import (
    Claim,
    CognitiveState,
    CortexPhase,
    EvidenceItem,
    Gap,
    GapType,
    LineageEdge,
    ResolutionKind,
    SlotStatus,
)
from sag_api.services.claim_repair_service import (
    audit_and_repair_grounded_answer,
    can_fast_pass_claim_audit,
    repair_missing_citations,
    run_deterministic_pre_audit,
    strip_think_tags,
    verify_operational_numeric_claims,
)
from sag_api.services.temporal_metadata_format import has_risky_evidence_metadata

log = get_logger("cortex.reasoner")

_SUPERSEDES_TEXT_RE = re.compile(
    r"(?:supersedes|replaces|thay\s+thế(?:\s+cho)?)\s+([A-Za-z0-9_.\- ]{3,80})",
    re.IGNORECASE,
)
_SUPERSEDED_BY_TEXT_RE = re.compile(
    r"(?:superseded\s+by|bị\s+thay\s+thế\s+bởi)\s+([A-Za-z0-9_.\- ]{3,80})",
    re.IGNORECASE,
)
_SEMVER_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])v(\d+)(?:\.(\d+))?(?:\.(\d+))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_NUMBERED_OR_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_INLINE_CITE_REF_RE = re.compile(r"\[(\d+|[RS]\d+)\]", re.IGNORECASE)
_THINK_OPEN_TAG = "<think>"
_THINK_CLOSE_TAG = "</think>"


class _StreamingThinkTagFilter:
    """Incrementally strips <think>...</think> blocks from a live token stream without delaying prose."""

    def __init__(self) -> None:
        self._inside_think = False
        self._buf = ""

    def feed(self, token: str) -> str:
        if not token:
            return ""
        self._buf += token
        out: list[str] = []
        while self._buf:
            low = self._buf.lower()
            if self._inside_think:
                close_idx = low.find(_THINK_CLOSE_TAG)
                if close_idx != -1:
                    self._buf = self._buf[close_idx + len(_THINK_CLOSE_TAG) :]
                    self._inside_think = False
                    continue
                # Retain only possible partial closing tag prefix
                keep = len(_THINK_CLOSE_TAG) - 1
                if len(self._buf) > keep:
                    self._buf = self._buf[-keep:]
                break
            open_idx = low.find(_THINK_OPEN_TAG)
            if open_idx != -1:
                if open_idx > 0:
                    out.append(self._buf[:open_idx])
                self._buf = self._buf[open_idx + len(_THINK_OPEN_TAG) :]
                self._inside_think = True
                continue
            # Check if buffer ends with a partial prefix of "<think>"
            partial_hold = 0
            for k in range(min(len(_THINK_OPEN_TAG) - 1, len(self._buf)), 0, -1):
                if low.endswith(_THINK_OPEN_TAG[:k]):
                    partial_hold = k
                    break
            emit_end = len(self._buf) - partial_hold
            if emit_end > 0:
                out.append(self._buf[:emit_end])
                self._buf = self._buf[emit_end:]
            break
        return "".join(out)

    def flush(self) -> str:
        if self._inside_think:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem


def _extract_claims_from_streamed_prose(
    answer_markdown: str,
    state: CognitiveState,
    ledger: EvidenceLedger,
    resolutions: Sequence[PairResolution],
) -> list[Claim]:
    """Deterministically extract Claim objects from streamed prose sentences carrying [n]/[R#]/[S#]."""
    claims: list[Claim] = []
    res_by_winner = {r.winner_ref: r for r in resolutions if r.winner_ref}
    default_slot_id = state.frame.contract.slots[0].id if state.frame.contract.slots else "s1"

    lines = [ln.strip() for ln in (answer_markdown or "").splitlines() if ln.strip()]
    sentences: list[str] = []
    for ln in lines:
        if ln.startswith("|") or ln.startswith("#"):
            sentences.append(ln)
        else:
            sentences.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", ln) if s.strip())

    for sent in sentences:
        refs = [
            m.group(1).upper() if m.group(1)[0].isalpha() else m.group(1)
            for m in _INLINE_CITE_REF_RE.finditer(sent)
        ]
        valid_refs = list(dict.fromkeys(r for r in refs if ledger.resolve_ref(r) is not None))
        if not valid_refs:
            continue
        # Map to best-matching slot via ledger item slot_ids
        slot_id = default_slot_id
        for r in valid_refs:
            ev = ledger.resolve_ref(r)
            if ev is not None and ev.slot_ids:
                slot_id = sorted(ev.slot_ids)[0]
                break
        res_kind = ResolutionKind.UNCONTESTED
        res_detail = ""
        contradict_refs: list[str] = []
        for r in valid_refs:
            if r in res_by_winner:
                pair = res_by_winner[r]
                res_kind = pair.kind
                res_detail = pair.detail
                if pair.loser_ref:
                    contradict_refs.append(pair.loser_ref)
                break
        claims.append(
            Claim(
                id=f"c{len(claims) + 1}",
                text=sent[:400],
                slot_id=slot_id,
                support=valid_refs,
                contradict=contradict_refs,
                resolution=res_kind,
                resolution_detail=res_detail,
                verified=True,
            )
        )
        if len(claims) >= 24:
            break
    return claims


def _doc_tokens(item: EvidenceItem) -> set[str]:
    """Extract normalized identifiers from document_name & content header for lineage matching."""
    raw = f"{item.document_name} {item.content[:240]}"
    tokens: set[str] = set()
    stem = item.document_name.rsplit(".", 1)[0].strip().lower()
    if len(stem) >= 3:
        tokens.add(stem)
    for m in re.finditer(r"\b(?:DOC|ADR|POL|RCA|PRD|SDS|SRS)-[A-Z0-9\-]+\b", raw, re.IGNORECASE):
        tokens.add(m.group(0).strip().lower())
    for m in re.finditer(r"\bADR-\d+\b", raw, re.IGNORECASE):
        tokens.add(m.group(0).strip().lower())
    return tokens


def _text_declares_supersedes(winner_candidate: EvidenceItem, loser_candidate: EvidenceItem) -> bool:
    loser_toks = _doc_tokens(loser_candidate)
    if not loser_toks:
        return False
    # Case 1: winner_candidate explicitly says "supersedes <loser>"
    for m in _SUPERSEDES_TEXT_RE.finditer(winner_candidate.content or ""):
        phrase = m.group(1).strip().lower()
        if any(tok in phrase for tok in loser_toks):
            return True
    # Case 2: loser_candidate explicitly says "superseded by <winner>"
    winner_toks = _doc_tokens(winner_candidate)
    if winner_toks:
        for m in _SUPERSEDED_BY_TEXT_RE.finditer(loser_candidate.content or ""):
            phrase = m.group(1).strip().lower()
            if any(tok in phrase for tok in winner_toks):
                return True
    return False


def _parse_version_tuple(item: EvidenceItem) -> tuple[int, int, int] | None:
    """Extract comparable version tuple from explicit vX.Y(.Z) marker or integer version_no."""
    for source in (item.document_name, item.content[:240]):
        m = _SEMVER_RE.search(source or "")
        if m:
            return (int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0))
    if item.version_no is not None:
        return (int(item.version_no), 0, 0)
    return None


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class PairResolution:
    winner_ref: str | None  # None when SCOPED_EXCEPTION or UNRESOLVED_CONFLICT
    loser_ref: str | None
    kind: ResolutionKind
    detail: str


def resolve_evidence_pair(
    a: EvidenceItem,
    b: EvidenceItem,
    *,
    lineage_edges: Sequence[LineageEdge] = (),
    as_of: datetime | None = None,
) -> PairResolution:
    """Deterministic R4 conflict resolver between two evidence items (NEVER uses updated_at)."""
    # 1. Explicit lineage edges (SUPERSEDES)
    for edge in lineage_edges:
        if edge.edge_type != "SUPERSEDES":
            continue
        a_is_src = edge.source_unit_id == a.unit_id or (
            edge.source_version_id and edge.source_version_id == a.document_version_id
        )
        b_is_tgt = edge.target_unit_id == b.unit_id or (
            edge.target_version_id and edge.target_version_id == b.document_version_id
        )
        if a_is_src and b_is_tgt:
            return PairResolution(
                winner_ref=a.ref,
                loser_ref=b.ref,
                kind=ResolutionKind.EXPLICIT_LINEAGE,
                detail=f"[{a.ref}] ({a.document_name}) explicitly SUPERSEDES [{b.ref}] ({b.document_name})",
            )
        b_is_src = edge.source_unit_id == b.unit_id or (
            edge.source_version_id and edge.source_version_id == b.document_version_id
        )
        a_is_tgt = edge.target_unit_id == a.unit_id or (
            edge.target_version_id and edge.target_version_id == a.document_version_id
        )
        if b_is_src and a_is_tgt:
            return PairResolution(
                winner_ref=b.ref,
                loser_ref=a.ref,
                kind=ResolutionKind.EXPLICIT_LINEAGE,
                detail=f"[{b.ref}] ({b.document_name}) explicitly SUPERSEDES [{a.ref}] ({a.document_name})",
            )

    # 1b. Explicit textual supersession ("supersedes ADR-001" / "SUPERSEDED by DOC-PAY-ADR-003")
    if _text_declares_supersedes(a, b):
        return PairResolution(
            winner_ref=a.ref,
            loser_ref=b.ref,
            kind=ResolutionKind.EXPLICIT_LINEAGE,
            detail=f"[{a.ref}] ({a.document_name}) declares supersession over [{b.ref}] ({b.document_name})",
        )
    if _text_declares_supersedes(b, a):
        return PairResolution(
            winner_ref=b.ref,
            loser_ref=a.ref,
            kind=ResolutionKind.EXPLICIT_LINEAGE,
            detail=f"[{b.ref}] ({b.document_name}) declares supersession over [{a.ref}] ({a.document_name})",
        )

    # 2. is_superseded flag loses
    if a.is_superseded != b.is_superseded:
        winner, loser = (b, a) if a.is_superseded else (a, b)
        return PairResolution(
            winner_ref=winner.ref,
            loser_ref=loser.ref,
            kind=ResolutionKind.SUPERSEDED_LOSES,
            detail=f"[{winner.ref}] is active while [{loser.ref}] is marked superseded",
        )

    # 3. Disjoint scope_tags -> exception / different scope (NOT a contradiction)
    tags_a = {t.strip().lower() for t in a.scope_tags if str(t).strip()}
    tags_b = {t.strip().lower() for t in b.scope_tags if str(t).strip()}
    if tags_a and tags_b and tags_a.isdisjoint(tags_b):
        return PairResolution(
            winner_ref=None,
            loser_ref=None,
            kind=ResolutionKind.SCOPED_EXCEPTION,
            detail=(
                f"[{a.ref}] applies to scope {sorted(tags_a)} while [{b.ref}] applies to {sorted(tags_b)}; "
                "treat as scoped exception/coexistence"
            ),
        )

    # 4. Authority tier: LOWER integer = HIGHER authority (1=Chính thức > 2 > 3 > 4=Nháp)
    if a.authority_tier is not None and b.authority_tier is not None and a.authority_tier != b.authority_tier:
        winner, loser = (a, b) if a.authority_tier < b.authority_tier else (b, a)
        return PairResolution(
            winner_ref=winner.ref,
            loser_ref=loser.ref,
            kind=ResolutionKind.AUTHORITY_TIER,
            detail=f"[{winner.ref}] authority tier {winner.authority_tier} outranks [{loser.ref}] tier {loser.authority_tier}",
        )

    # 5. Version precedence (v3.0 > v0.9 regardless of updated_at!)
    ver_a = _parse_version_tuple(a)
    ver_b = _parse_version_tuple(b)
    if ver_a is not None and ver_b is not None and ver_a != ver_b:
        winner, loser = (a, b) if ver_a > ver_b else (b, a)
        return PairResolution(
            winner_ref=winner.ref,
            loser_ref=loser.ref,
            kind=ResolutionKind.VERSION_PRECEDENCE,
            detail=f"[{winner.ref}] version {ver_a if winner is a else ver_b} outranks [{loser.ref}] version {ver_b if winner is a else ver_a}",
        )

    # 6. effective_from newer wins (filtered by as_of when provided; NEVER updated_at)
    eff_a = _as_utc(a.effective_from)
    eff_b = _as_utc(b.effective_from)
    ref_time = _as_utc(as_of)
    if ref_time is not None:
        a_valid = eff_a is None or eff_a <= ref_time
        b_valid = eff_b is None or eff_b <= ref_time
        if a_valid != b_valid:
            winner, loser = (a, b) if a_valid else (b, a)
            return PairResolution(
                winner_ref=winner.ref,
                loser_ref=loser.ref,
                kind=ResolutionKind.EFFECTIVE_DATE,
                detail=f"[{winner.ref}] is effective as of {ref_time.date().isoformat()}",
            )
    if eff_a is not None and eff_b is not None and eff_a != eff_b:
        winner, loser = (a, b) if eff_a > eff_b else (b, a)
        return PairResolution(
            winner_ref=winner.ref,
            loser_ref=loser.ref,
            kind=ResolutionKind.EFFECTIVE_DATE,
            detail=f"[{winner.ref}] effective_from {eff_a if winner is a else eff_b} is newer than [{loser.ref}]",
        )

    # 7. Unresolved peer conflict -> state both sides explicitly
    return PairResolution(
        winner_ref=None,
        loser_ref=None,
        kind=ResolutionKind.UNRESOLVED_CONFLICT,
        detail=f"Unresolved conflict between [{a.ref}] ({a.document_name}) and [{b.ref}] ({b.document_name})",
    )


def build_conflict_resolution_notes(
    state: CognitiveState,
    ledger: EvidenceLedger,
) -> list[PairResolution]:
    """Run deterministic ConflictResolver over all conflicting / superseded pairs in the ledger."""
    resolutions: list[PairResolution] = []
    seen_pairs: set[tuple[str, str]] = set()
    as_of = state.frame.time_anchor.as_of

    # Check explicit lineage edges first
    for edge in state.lineage_edges:
        src = next((it for it in ledger.items if it.unit_id == edge.source_unit_id), None)
        tgt = next((it for it in ledger.items if it.unit_id == edge.target_unit_id), None)
        if src is None or tgt is None or src.ref == tgt.ref:
            continue
        pair_key = tuple(sorted((src.ref, tgt.ref)))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        resolutions.append(
            resolve_evidence_pair(src, tgt, lineage_edges=state.lineage_edges, as_of=as_of)
        )

    # Check within each slot for superseded vs active or active-conflict pairs
    for slot in state.frame.contract.slots:
        doc_items = [it for it in ledger.items_for_slot(slot.id) if it.namespace == "doc"]
        for i in range(len(doc_items)):
            for j in range(i + 1, len(doc_items)):
                a, b = doc_items[i], doc_items[j]
                if a.document_id and a.document_id == b.document_id and a.version_no == b.version_no:
                    continue
                is_interesting = (
                    a.is_superseded
                    or b.is_superseded
                    or str(a.conflict_status or "").upper() in {"ACTIVE_CONFLICT", "SUPERSEDED_BY_UNIT"}
                    or str(b.conflict_status or "").upper() in {"ACTIVE_CONFLICT", "SUPERSEDED_BY_UNIT"}
                    or _text_declares_supersedes(a, b)
                    or _text_declares_supersedes(b, a)
                )
                if not is_interesting:
                    continue
                pair_key = tuple(sorted((a.ref, b.ref)))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                resolutions.append(
                    resolve_evidence_pair(a, b, lineage_edges=state.lineage_edges, as_of=as_of)
                )

    return resolutions


class _ClaimPayload(BaseModel):
    id: str = "c1"
    slot_id: str = "s1"
    text: str = Field(min_length=2)
    support: list[str] = Field(default_factory=list)
    contradict: list[str] = Field(default_factory=list)


class _ReasonComposePayload(BaseModel):
    claims: list[_ClaimPayload] = Field(default_factory=list)
    answer_markdown: str = Field(min_length=1)
    unanswered_slots: list[str] = Field(default_factory=list)


def _format_voice_answer(text: str) -> str:
    """Keep meeting_voice output concise (<= 2 spoken sentences, no numbered/bulleted lists)."""
    kept_lines: list[str] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped or _NUMBERED_OR_BULLET_LINE_RE.match(stripped):
            continue
        kept_lines.append(stripped)
    merged = " ".join(kept_lines).strip() or " ".join((text or "").split()).strip()
    # Split into at most 2 sentences
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", merged) if s.strip()]
    return " ".join(sentences[:2]) if sentences else merged


def _channel_composer_instruction(channel_profile: str) -> str:
    if channel_profile == "meeting_voice":
        return (
            "Channel: MEETING VOICE. Write at most 2 crisp spoken sentences (conclusion first + 1 key supporting detail), "
            "no bullet lists, no tables, natural tone, with exact [n]/[R#]/[S#] citations."
        )
    if channel_profile == "meeting_private_text":
        return (
            "Channel: MEETING PRIVATE CHAT. Lead with direct conclusion, then concise structured details with exact [n]/[R#]/[S#] citations."
        )
    return (
        "Channel: PROJECT AI CHAT. Lead with a direct conclusion, then structured supporting details "
        "(tables/bullets when comparing or listing), with exact [n]/[R#]/[S#] citations after EVERY factual claim, number, date, or rule."
    )


async def reason_and_compose(
    llm: Any,
    state: CognitiveState,
    ledger: EvidenceLedger,
    *,
    history: Sequence[Mapping[str, Any]] = (),
    user_name: str | None = None,
    thinking_budget: int = 0,
    on_token_delta: Callable[[str], Any] | None = None,
) -> tuple[list[Claim], str, bool]:
    """Combined Claims + Compose operator (I3) guided by deterministic ConflictResolver (R4).

    When ``on_token_delta`` is provided and the LLM supports ``stream_complete``, streams real
    prose tokens live (zero JSON buffering, zero burst dump) and extracts Claims deterministically.
    Returns ``(claims, answer_markdown, streamed_live)``.
    """
    resolutions = build_conflict_resolution_notes(state, ledger)
    resolution_lines: list[str] = []
    for r in resolutions:
        if r.winner_ref and r.loser_ref:
            resolution_lines.append(
                f"- [{r.kind.value}] WINNER=[{r.winner_ref}] over LOSER=[{r.loser_ref}]: {r.detail}"
            )
        else:
            resolution_lines.append(f"- [{r.kind.value}] {r.detail}")
    resolution_block = (
        "[Deterministic Conflict & Lineage Rulings — MUST OBEY]\n" + "\n".join(resolution_lines) + "\n\n"
        if resolution_lines
        else ""
    )

    inventory_block = ""
    if (
        state.frame.contract.shape in {"document_list", "exhaustive_count"}
        and state.knowledge_map.documents
    ):
        from sag_api.cortex.narrator import friendly_doc_title

        inv_lines: list[str] = []
        for idx, doc_entry in enumerate(state.knowledge_map.documents, start=1):
            fname = str(doc_entry.get("filename") or "")
            raw_headings = doc_entry.get("top_headings") or ()
            first_h = str(raw_headings[0]) if raw_headings else None
            dtitle = str(doc_entry.get("display_title") or friendly_doc_title(fname, first_h))
            matched_ref = next(
                (
                    it.ref
                    for it in ledger.items
                    if it.namespace == "doc" and it.document_id == str(doc_entry.get("document_id") or "")
                ),
                None,
            )
            ref_tag = f"[{matched_ref}] " if matched_ref else ""
            h_preview = ", ".join(str(h) for h in list(raw_headings)[:6])
            h_part = f" — Mục chính: {h_preview}" if h_preview else ""
            inv_lines.append(f"{idx}. {ref_tag}**{dtitle}**{h_part}")
        inventory_block = (
            f"[Authoritative Project Document Inventory — Total: {len(state.knowledge_map.documents)} ready documents]\n"
            "STRICT RULE: List ONLY these exact documents (never treat sub-section headings as separate documents, "
            "never duplicate a document, and use each document's exact title above).\n"
            + "\n".join(inv_lines)
            + "\n\n"
        )

    slot_sections: list[str] = []
    for slot in state.frame.contract.slots:
        ev_block = ledger.render_for_reasoning(slot_id=slot.id, token_budget=4000)
        slot_sections.append(
            f"### Slot {slot.id} (status={slot.status.value}, coverage={slot.coverage:.2f}): {slot.question}\n{ev_block}"
        )

    # Also include any global ledger items not explicitly tagged to a slot
    all_slot_refs = {it.ref for s in state.frame.contract.slots for it in ledger.items_for_slot(s.id)}
    extra_items = [it for it in ledger.items if it.ref not in all_slot_refs]
    extra_block = ""
    if extra_items:
        extra_lines = [f"[{it.ref}] {it.document_name}: {it.content[:700]}" for it in extra_items[:6]]
        extra_block = "\n\n[Additional Verified Evidence]\n" + "\n\n".join(extra_lines)

    addr = f' The user\'s display name is "{user_name}".' if user_name else ""
    channel_rule = _channel_composer_instruction(state.channel_profile)

    # ── Live token-by-token streaming path (eliminates burst pop on UI!) ──
    stream_complete_fn = getattr(llm, "stream_complete", None)
    if (
        on_token_delta is not None
        and state.channel_profile != "meeting_voice"
        and callable(stream_complete_fn)
    ):
        stream_sys = (
            "You are Cortex Analytical Synthesizer." + addr + "\n"
            "Answer in the SAME language as the user's Question using ONLY the Verified Evidence below.\n"
            f"{channel_rule}\n"
            "Strict rules:\n"
            "1. Output clean Markdown prose directly (NO JSON wrapper, NO <think> tags).\n"
            "2. Attach exact bracketed citations [n] (or [R#] for operational data, [S#] for session memory) "
            "immediately after EVERY factual claim, number, date, test ID, risk score, or rule.\n"
            "3. NEVER cite a SUPERSEDED source as active policy; follow [Deterministic Conflict & Lineage Rulings] strictly.\n"
            "4. Preserve exact numbers, currency units, counts, test IDs, risk scores, and comparison directions.\n"
            "5. If some slots are answered and another slot has NO evidence in the ledger, answer every verified slot completely "
            "with [n] and add one explicit sentence (WITHOUT [n]) stating that the available documents do not contain information "
            "for the missing part. NEVER fabricate facts, fees, or numbers from memory."
        )
        stream_msgs: list[dict[str, Any]] = [{"role": "system", "content": stream_sys}]
        for msg in list(history)[-4:]:
            if msg.get("role") in {"user", "assistant"} and str(msg.get("content") or "").strip():
                stream_msgs.append({"role": str(msg["role"]), "content": str(msg["content"])[:500]})
        stream_msgs.append(
            {
                "role": "user",
                "content": (
                    f"Question: {state.frame.original_query}\n"
                    f"Standalone query: {state.frame.standalone_query}\n\n"
                    f"{inventory_block}"
                    f"{resolution_block}"
                    + "\n\n".join(slot_sections)
                    + extra_block
                ),
            }
        )
        state.budget.llm_calls += 1
        tag_filter = _StreamingThinkTagFilter()
        streamed_parts: list[str] = []
        try:
            from sag_api.core.token_usage import token_usage_scope

            with token_usage_scope(component="cortex_stream_compose"):
                async for raw_tok in stream_complete_fn(stream_msgs, enable_thinking=False):
                    clean_tok = tag_filter.feed(str(raw_tok or ""))
                    if clean_tok:
                        streamed_parts.append(clean_tok)
                        on_token_delta(clean_tok)
                tail = tag_filter.flush()
                if tail:
                    streamed_parts.append(tail)
                    on_token_delta(tail)
            answer_markdown = strip_think_tags("".join(streamed_parts)).strip()
            if answer_markdown:
                claims = _extract_claims_from_streamed_prose(
                    answer_markdown, state, ledger, resolutions
                )
                state.claims = claims
                state.answer_markdown = answer_markdown
                state.record_trace(
                    CortexPhase.REASONING,
                    "reason_compose_stream",
                    details={
                        "claim_count": len(claims),
                        "resolution_count": len(resolutions),
                        "answer_chars": len(answer_markdown),
                        "streamed_live": True,
                    },
                )
                return claims, answer_markdown, True
        except Exception as exc:  # noqa: BLE001
            log.warning("Cortex live stream_complete failed (%s); falling back to buffered JSON compose", type(exc).__name__)
            state.budget.mark_degraded(f"stream_compose_fallback:{type(exc).__name__}")

    system_prompt = (
        "You are Cortex Analytical Synthesizer." + addr + "\n"
        "Answer in the SAME language as the user's Question using ONLY the Verified Evidence below.\n"
        f"{channel_rule}\n"
        "Return ONLY JSON:\n"
        "{\n"
        '  "claims": [{"id": "c1", "slot_id": "s1", "text": "<atomic factual claim>", '
        '"support": ["1", "R1"], "contradict": []}],\n'
        '  "answer_markdown": "<complete final answer with [n]/[R#]/[S#] citations after every claim>",\n'
        '  "unanswered_slots": ["<slot_id if evidence is missing for that slot>"]\n'
        "}\n"
        "Strict rules:\n"
        "1. Every claim MUST cite valid evidence refs from the ledger (numbers like \"1\", operational \"R1\", session \"S1\").\n"
        "2. NEVER cite a SUPERSEDED source as active policy; follow [Deterministic Conflict & Lineage Rulings] strictly.\n"
        "3. Preserve exact numbers, currency units, counts, test IDs, risk scores, and comparison directions.\n"
        "4. If some slots are answered and another slot has NO evidence in the ledger, answer every verified slot completely "
        "with [n] and add one explicit sentence (WITHOUT [n]) stating that the available documents do not contain information "
        "for the missing part. NEVER fabricate facts, fees, or numbers from memory."
    )

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for msg in list(history)[-4:]:
        if msg.get("role") in {"user", "assistant"} and str(msg.get("content") or "").strip():
            messages.append({"role": str(msg["role"]), "content": str(msg["content"])[:500]})
    messages.append(
        {
            "role": "user",
            "content": (
                f"Question: {state.frame.original_query}\n"
                f"Standalone query: {state.frame.standalone_query}\n\n"
                f"{resolution_block}"
                + "\n\n".join(slot_sections)
                + extra_block
            ),
        }
    )

    timeout_s = max(5.0, min(45.0, float(getattr(settings, "cortex_operator_timeout_seconds", 18.0)) * 2.0))
    state.budget.llm_calls += 1
    parsed = await _call_narrow_json_operator(
        llm,
        messages,
        component="cortex_reason_compose",
        timeout_seconds=timeout_s,
    )

    claims: list[Claim] = []
    answer_markdown = ""
    if parsed is not None:
        try:
            payload = _ReasonComposePayload.model_validate(parsed)
            answer_markdown = strip_think_tags(payload.answer_markdown).strip()
            for idx, cp in enumerate(payload.claims, start=1):
                clean_support = [
                    str(r).strip().lstrip("[").rstrip("]")
                    for r in cp.support
                    if ledger.resolve_ref(str(r)) is not None
                ]
                clean_contradict = [
                    str(r).strip().lstrip("[").rstrip("]")
                    for r in cp.contradict
                    if ledger.resolve_ref(str(r)) is not None
                ]
                res_kind = ResolutionKind.UNCONTESTED
                res_detail = ""
                if clean_support and clean_contradict:
                    ev_a = ledger.resolve_ref(clean_support[0])
                    ev_b = ledger.resolve_ref(clean_contradict[0])
                    if ev_a is not None and ev_b is not None:
                        pair_res = resolve_evidence_pair(
                            ev_a,
                            ev_b,
                            lineage_edges=state.lineage_edges,
                            as_of=state.frame.time_anchor.as_of,
                        )
                        res_kind = pair_res.kind
                        res_detail = pair_res.detail
                claims.append(
                    Claim(
                        id=cp.id or f"c{idx}",
                        text=cp.text.strip(),
                        slot_id=cp.slot_id,
                        support=clean_support,
                        contradict=clean_contradict,
                        resolution=res_kind,
                        resolution_detail=res_detail,
                        verified=bool(clean_support),
                    )
                )
            for sid in payload.unanswered_slots:
                slot = next((s for s in state.frame.contract.slots if s.id == sid), None)
                if slot is not None and slot.coverage < 0.35:
                    slot.status = SlotStatus.UNANSWERABLE
        except ValidationError:
            parsed = None

    # Fallback if structured JSON failed: direct non-JSON grounded synthesis with explicit degraded flag (I4)
    if not answer_markdown:
        state.budget.mark_degraded("reason_compose_json_fallback")
        from sag_api.core.token_usage import token_usage_scope

        fallback_msgs = [
            {
                "role": "system",
                "content": (
                    "Answer the user's Question in the SAME language using ONLY the Verified Evidence below. "
                    "Attach [n] citations after every factual claim. State clearly (without [n]) any requested detail "
                    "not covered by the evidence. Never fabricate."
                ),
            },
            messages[-1],
        ]
        try:
            with token_usage_scope(component="cortex_compose_fallback"):
                complete_with_opts = getattr(llm, "complete_with_options", None)
                if callable(complete_with_opts) and thinking_budget > 0:
                    raw = await asyncio.wait_for(
                        complete_with_opts(
                            fallback_msgs,
                            temperature=0.2,
                            enable_thinking=True,
                            thinking_budget=thinking_budget,
                        ),
                        timeout=timeout_s,
                    )
                else:
                    raw = await asyncio.wait_for(
                        llm.complete(fallback_msgs, temperature=0.2),
                        timeout=timeout_s,
                    )
            answer_markdown = strip_think_tags(str(raw or "")).strip()
        except Exception as exc:  # noqa: BLE001
            log.warning("Cortex fallback synthesis failed (%s)", type(exc).__name__)
            state.budget.mark_degraded(f"compose_failed:{type(exc).__name__}")
            answer_markdown = ""

    if state.channel_profile == "meeting_voice" and answer_markdown:
        answer_markdown = _format_voice_answer(answer_markdown)

    state.claims = claims
    state.answer_markdown = answer_markdown
    state.record_trace(
        CortexPhase.REASONING,
        "reason_compose",
        details={
            "claim_count": len(claims),
            "resolution_count": len(resolutions),
            "answer_chars": len(answer_markdown),
            "streamed_live": False,
        },
    )
    return claims, answer_markdown, False


@dataclass
class VerificationOutcome:
    answer: str
    answer_status: str
    no_answer_reason: str | None
    partial: bool
    verification_meta: dict[str, Any]
    failed_claim_gaps: list[Gap]


async def verify_answer(
    llm: Any,
    state: CognitiveState,
    ledger: EvidenceLedger,
    *,
    source_refs: Mapping[str, dict[str, str]],
    operational_evidence: Mapping[str, Mapping[str, Any]] | None = None,
    session_citations: Sequence[Mapping[str, Any]] = (),
    empty_response: str = "",
) -> VerificationOutcome:
    """Phase 7 Verifier: 0ms deterministic gate + operational numeric check + LLM claim repair."""
    answer = (state.answer_markdown or "").strip()
    if not answer:
        return VerificationOutcome(
            answer=empty_response,
            answer_status="no_answer",
            no_answer_reason="empty_evidence",
            partial=False,
            verification_meta={"status": "rejected", "verified": False, "degraded": False, "reason": "empty_answer"},
            failed_claim_gaps=[],
        )

    _cits, ev_by_n, struct_meta_by_n, ev_meta_by_n = ledger.build_citations_and_verifier_maps(source_refs)
    sess_ev_by_ref = {
        str(sc.get("ref") or "").strip(): str(sc.get("content") or sc.get("snippet") or "").strip()
        for sc in session_citations
        if str(sc.get("ref") or "").strip()
    }
    op_ev_by_ref = {
        str(k): str(v.get("summary") or "")
        for k, v in (operational_evidence or {}).items()
        if str(k).strip()
    }

    # Fast deterministic abstention detection: when the synthesizer already refused purely because
    # the documents lack the requested info (e.g. out-of-scope budget/SLA trap), return clean
    # `no_answer` immediately without burning 15-20s in LLM entailment_verifier or attaching junk citations!
    all_slots_unanswerable = bool(state.frame.contract.slots) and all(
        s.status == SlotStatus.UNANSWERABLE for s in state.frame.contract.slots
    )
    pre_check = run_deterministic_pre_audit(
        answer=answer,
        evidence_by_n=ev_by_n,
        session_evidence_by_ref=sess_ev_by_ref,
        evidence_meta_by_n=ev_meta_by_n,
        operational_evidence_by_ref=op_ev_by_ref,
        query=state.frame.original_query,
    )
    if (pre_check.looks_like_pure_refusal or all_slots_unanswerable) and not op_ev_by_ref:
        from sag_api.services.claim_repair_service import _strip_prose_citation_brackets

        cleaned_refusal = _strip_prose_citation_brackets(answer).strip()
        cleaned_refusal = re.sub(r"\s+([.,;:])", r"\1", cleaned_refusal) or empty_response
        for c in state.claims:
            c.verified = False
        return VerificationOutcome(
            answer=cleaned_refusal,
            answer_status="no_answer",
            no_answer_reason="insufficient_evidence",
            partial=False,
            verification_meta={
                "status": "abstention_verified",
                "verified": True,
                "degraded": False,
                "reason": "insufficient_evidence",
                "replaced": False,
            },
            failed_claim_gaps=[],
        )

    # Repair missing inline citations if answer has prose claims without [n]
    if ev_by_n and not re.search(r"\[\d+\]", answer) and not op_ev_by_ref and not sess_ev_by_ref:
        try:
            repaired = await repair_missing_citations(
                llm,
                query=state.frame.original_query,
                answer=answer,
                evidence_by_n=ev_by_n,
                evidence_meta_by_n=ev_meta_by_n,
                session_evidence_by_ref=sess_ev_by_ref,
                operational_evidence_by_ref=op_ev_by_ref,
            )
            if repaired and repaired.strip():
                answer = repaired.strip()
        except Exception as exc:  # noqa: BLE001
            log.warning("Cortex repair_missing_citations failed (%s)", type(exc).__name__)
            state.budget.mark_degraded(f"citation_repair_failed:{type(exc).__name__}")

    # Operational numeric verification: enforce `[R#]` citations only when operational evidence
    # is actually cited in the answer OR when the answer has no document/session citations at all.
    op_nums_ok = True
    bad_op_tokens: tuple[str, ...] = ()
    has_doc_or_sess_cites = bool(re.search(r"\[\s*(?:\d+|S\d+)\b", answer))
    has_op_cites = bool(re.search(r"\[\s*R\d+\b", answer, re.IGNORECASE))
    enforce_op_numeric = bool(op_ev_by_ref) and (has_op_cites or not has_doc_or_sess_cites)
    if enforce_op_numeric:
        op_nums_ok, bad_op_tokens = verify_operational_numeric_claims(
            answer=answer,
            operational_evidence_by_ref=op_ev_by_ref,
            query=state.frame.original_query,
            check_all_sentences=(not bool(ev_by_n) and not bool(sess_ev_by_ref)),
        )

    # 0ms deterministic fast-pass gate (both pure-doc and hybrid doc+ops)
    hybrid_fast_passed = False
    if (
        op_ev_by_ref
        and op_nums_ok
        and getattr(settings, "cognitive_deterministic_audit_gate_enabled", True)
    ):
        hyb_pre = run_deterministic_pre_audit(
            answer=answer,
            evidence_by_n=ev_by_n,
            session_evidence_by_ref=sess_ev_by_ref,
            evidence_meta_by_n=ev_meta_by_n,
            operational_evidence_by_ref=op_ev_by_ref,
            query=state.frame.original_query,
        )
        has_conflict_meta = any(
            has_risky_evidence_metadata(
                struct_meta_by_n[n]
                if n in struct_meta_by_n and struct_meta_by_n[n] is not None
                else ev_meta_by_n.get(n)
            )
            for n in hyb_pre.valid_citation_numbers
        )
        hybrid_fast_passed = bool(
            not hyb_pre.invalid_citation_numbers
            and not hyb_pre.suspect_numbers
            and not hyb_pre.looks_like_pure_refusal
            and not has_conflict_meta
            and (bool(hyb_pre.valid_citation_numbers) or bool(sess_ev_by_ref) or bool(op_ev_by_ref))
        )

    doc_fast_passed = bool(
        op_nums_ok
        and getattr(settings, "cognitive_deterministic_audit_gate_enabled", True)
        and not op_ev_by_ref
        and can_fast_pass_claim_audit(
            query=state.frame.original_query,
            answer=answer,
            evidence_by_n=ev_by_n,
            evidence_meta_by_n=ev_meta_by_n,
            structured_meta_by_n=struct_meta_by_n,
            session_evidence_by_ref=sess_ev_by_ref,
            search_context_called=bool(ev_by_n),
        )
    )

    if hybrid_fast_passed or doc_fast_passed:
        for c in state.claims:
            c.verified = bool(c.support)
        any_unanswerable = any(s.status == SlotStatus.UNANSWERABLE for s in state.frame.contract.slots)
        return VerificationOutcome(
            answer=answer,
            answer_status="answered",
            no_answer_reason=None,
            partial=any_unanswerable,
            verification_meta={
                "status": "verified_hybrid_fast_pass" if hybrid_fast_passed else "verified_fast_pass",
                "verified": True,
                "degraded": False,
                "reason": None,
                "replaced": False,
            },
            failed_claim_gaps=[],
        )

    # Full LLM claim audit + surgical repair
    state.budget.llm_calls += 1
    repair_out = await audit_and_repair_grounded_answer(
        llm,
        query=state.frame.original_query,
        answer=answer,
        evidence_by_n=ev_by_n,
        evidence_meta_by_n=ev_meta_by_n,
        session_evidence_by_ref=sess_ev_by_ref,
        operational_evidence_by_ref=op_ev_by_ref,
        structured_meta_by_n=struct_meta_by_n,
    )
    if repair_out.degraded:
        state.budget.mark_degraded(repair_out.degraded_reason or "entailment_verifier_failed")

    failed_gaps: list[Gap] = []
    if repair_out.answer_status == "no_answer":
        # Convert rejected claims into concrete UNVERIFIED_CLAIM gaps so controller may pivot if budget allows!
        for slot in state.frame.contract.slots:
            if slot.required and slot.status != SlotStatus.UNANSWERABLE:
                failed_gaps.append(
                    Gap(
                        slot_id=slot.id,
                        type=GapType.UNVERIFIED_CLAIM,
                        detail=repair_out.no_answer_reason or "Answer failed entailment audit",
                    )
                )
        for c in state.claims:
            c.verified = False
        return VerificationOutcome(
            answer=empty_response,
            answer_status="no_answer",
            no_answer_reason=repair_out.no_answer_reason or "weak_evidence",
            partial=False,
            verification_meta={
                "status": "rejected",
                "verified": False,
                "degraded": bool(repair_out.degraded),
                "reason": repair_out.no_answer_reason,
                "replaced": True,
            },
            failed_claim_gaps=failed_gaps,
        )

    final_answer = (repair_out.answer or answer).strip()
    if op_ev_by_ref and not op_nums_ok:
        recheck_ok, recheck_bad = verify_operational_numeric_claims(
            answer=final_answer,
            operational_evidence_by_ref=op_ev_by_ref,
            query=state.frame.original_query,
            check_all_sentences=(not bool(ev_by_n) and not bool(sess_ev_by_ref)),
        )
        if not recheck_ok:
            bad_tok = "-".join((recheck_bad or bad_op_tokens)[:3])
            return VerificationOutcome(
                answer=empty_response,
                answer_status="no_answer",
                no_answer_reason=f"fabricated_operational_number:{bad_tok}",
                partial=False,
                verification_meta={
                    "status": "rejected",
                    "verified": False,
                    "degraded": False,
                    "reason": f"fabricated_operational_number:{bad_tok}",
                    "replaced": True,
                },
                failed_claim_gaps=[
                    Gap(
                        slot_id=state.frame.contract.slots[0].id if state.frame.contract.slots else "s1",
                        type=GapType.OPS_MISSING,
                        detail=f"Operational numeric verification failed ({bad_tok})",
                    )
                ],
            )

    for c in state.claims:
        c.verified = bool(c.support)
    any_unanswerable = bool(repair_out.partial) or any(
        s.status == SlotStatus.UNANSWERABLE for s in state.frame.contract.slots
    )
    return VerificationOutcome(
        answer=final_answer,
        answer_status="answered",
        no_answer_reason=None,
        partial=any_unanswerable,
        verification_meta={
            "status": "degraded_unverified" if repair_out.degraded else "verified",
            "verified": not repair_out.degraded,
            "degraded": bool(repair_out.degraded),
            "reason": repair_out.degraded_reason if repair_out.degraded else None,
            "replaced": bool(repair_out.repaired),
        },
        failed_claim_gaps=[],
    )
