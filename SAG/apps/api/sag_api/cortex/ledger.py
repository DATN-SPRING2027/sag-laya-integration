"""Evidence Ledger for Cortex v2 (upgraded CognitiveWorkingMemory with confidence & slot coverage).

Preserves citation_offset & seen_unit_citations continuity across turns (I1), enforces
traceable-locator verification, computes v1 rerank + hard-rule confidence (I5), and
exports citation + verifier maps compatible with agent_service & claim_repair_service.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sag_api.cortex.reranker import RerankerProtocol, SiliconFlowReranker
from sag_api.cortex.state import (
    AnswerSlot,
    BudgetState,
    EvidenceItem,
    SlotStatus,
)
from sag_api.generation import build_citations
from sag_api.generation.prompt import estimate_tokens
from sag_api.sag import RetrievedSection
from sag_api.services.evidence_service import has_traceable_locator
from sag_api.services.temporal_metadata_format import format_evidence_metadata_suffix


def _clamp01(value: float) -> float:
    if value != value:
        return 0.0
    return max(0.0, min(1.0, float(value)))


def compute_evidence_confidence(
    *,
    base_score: float,
    is_superseded: bool,
    conflict_status: str | None,
) -> float:
    """v1 deterministic confidence (I5):
    rerank/retrieval score + hard rules:
      - superseded -> 0.0 (kept for lineage visibility, never satisfies active coverage)
      - active unresolved conflict -> base * 0.5
    """
    status_upper = str(conflict_status or "").strip().upper()
    if is_superseded or status_upper == "SUPERSEDED_BY_UNIT":
        return 0.0
    clamped = _clamp01(base_score)
    if status_upper == "ACTIVE_CONFLICT":
        return round(clamped * 0.5, 4)
    return round(clamped, 4)


class EvidenceLedger:
    """Deduplicated, confidence-scored evidence store shared by all Cortex phases."""

    def __init__(
        self,
        *,
        initial_citation_offset: int = 0,
        seen_unit_citations: dict[tuple[str, str], tuple[int, str]] | None = None,
        unit_alias_map: dict[str, dict[str, Any]] | None = None,
        reranker: RerankerProtocol | None = None,
    ) -> None:
        self.items: list[EvidenceItem] = []
        self._by_unit_key: dict[tuple[str, str], EvidenceItem] = {}
        self._by_ref: dict[str, EvidenceItem] = {}
        self._by_alias: dict[str, EvidenceItem] = {}
        self._seen_unit_citations = (
            seen_unit_citations if seen_unit_citations is not None else {}
        )
        self._unit_alias_map = unit_alias_map if unit_alias_map is not None else {}
        self._next_cite_n = max(1, int(initial_citation_offset) + 1)
        self._next_alias_idx = max(1, len(self._unit_alias_map) + 1)
        self._reranker: RerankerProtocol = reranker or SiliconFlowReranker()
        # Track per-(slot_id, ref) confidence so one evidence item can score differently per slot
        self._slot_confidence: dict[tuple[str, str], float] = {}

    def add_sections(
        self,
        sections: Sequence[RetrievedSection],
        *,
        slot_ids: Sequence[str],
        probe_id: str,
        expanded: bool = False,
        truncated: bool = False,
    ) -> list[EvidenceItem]:
        """Admit verified, traceable RetrievedSections into the ledger with dedup."""
        admitted: list[EvidenceItem] = []
        clean_slots = [s for s in slot_ids if s]
        for sec in sections:
            if not getattr(sec, "canonical_evidence_verified", False) or not has_traceable_locator(sec):
                continue
            ver_key = str(sec.document_version_id or sec.document_id or "")
            uid = str(sec.search_unit_id or sec.chunk_id or "").strip()
            if not uid:
                continue
            dedup_key = (ver_key, uid)
            existing = self._by_unit_key.get(dedup_key)
            if existing is not None:
                existing.slot_ids.update(clean_slots)
                existing.probe_ids.add(probe_id)
                if expanded or len(sec.content or "") > len(existing.content or ""):
                    existing.content = (sec.content or "").strip()
                    existing.raw_section = sec
                    existing.expanded = existing.expanded or expanded
                    existing.truncated = truncated
                # Upgrade lineage/conflict metadata if newer probe brought richer status
                if sec.is_superseded:
                    existing.is_superseded = True
                if sec.conflict_status and not existing.conflict_status:
                    existing.conflict_status = sec.conflict_status
                if sec.evidence_role and not existing.evidence_role:
                    existing.evidence_role = sec.evidence_role
                if sec.propagation_trace:
                    merged_trace = tuple(
                        dict.fromkeys([*existing.propagation_trace, *sec.propagation_trace])
                    )
                    existing.propagation_trace = merged_trace
                existing.confidence = compute_evidence_confidence(
                    base_score=(
                        existing.rerank_score
                        if existing.rerank_score is not None
                        else max(existing.raw_retrieval_score, float(sec.score or 0.0))
                    ),
                    is_superseded=existing.is_superseded,
                    conflict_status=existing.conflict_status,
                )
                admitted.append(existing)
                continue

            # Honor prior-turn seen_unit_citations continuity (I1)
            if dedup_key in self._seen_unit_citations:
                cite_n, alias = self._seen_unit_citations[dedup_key]
                self._next_cite_n = max(self._next_cite_n, cite_n + 1)
            else:
                cite_n = self._next_cite_n
                self._next_cite_n += 1
                alias = f"u{self._next_alias_idx}"
                self._next_alias_idx += 1
                self._seen_unit_citations[dedup_key] = (cite_n, alias)

            raw_score = _clamp01(float(sec.score or 0.0))
            conf = compute_evidence_confidence(
                base_score=raw_score,
                is_superseded=bool(sec.is_superseded),
                conflict_status=sec.conflict_status,
            )
            item = EvidenceItem(
                ref=str(cite_n),
                alias=alias,
                cite_n=cite_n,
                namespace="doc",
                unit_id=uid,
                document_id=sec.document_id,
                document_version_id=sec.document_version_id,
                document_name=str(sec.document_name or sec.heading or "document"),
                version_no=sec.version_no,
                section_path=sec.section_path,
                page_from=sec.page_from,
                page_to=sec.page_to,
                content=(sec.content or "").strip(),
                raw_retrieval_score=raw_score,
                rerank_score=None,
                confidence=conf,
                authority_tier=sec.authority_tier,
                effective_from=sec.effective_from,
                is_superseded=bool(sec.is_superseded),
                conflict_status=sec.conflict_status,
                scope_tags=tuple(sec.scope_tags or ()),
                evidence_role=sec.evidence_role,
                propagation_trace=tuple(sec.propagation_trace or ()),
                slot_ids=set(clean_slots),
                probe_ids={probe_id},
                expanded=expanded,
                truncated=truncated,
                raw_section=sec,
            )
            self.items.append(item)
            self._by_unit_key[dedup_key] = item
            self._by_ref[item.ref] = item
            if alias:
                self._by_alias[alias] = item
                self._unit_alias_map[alias] = {
                    "search_unit_id": uid,
                    "document_id": sec.document_id,
                    "document_version_id": sec.document_version_id,
                    "document_name": item.document_name,
                    "section_path": sec.section_path or "",
                    "cite_n": cite_n,
                }
            for sid in clean_slots:
                self._slot_confidence[(sid, item.ref)] = conf
            admitted.append(item)
        return admitted

    def add_operational_evidence(
        self,
        records: Mapping[str, Mapping[str, Any]],
        *,
        slot_ids: Sequence[str],
        probe_id: str,
    ) -> list[EvidenceItem]:
        """Admit [R#] operational records from delegate_react / ops_read into the ledger."""
        admitted: list[EvidenceItem] = []
        clean_slots = [s for s in slot_ids if s]
        for ref_key, rec in records.items():
            ref = str(ref_key).strip()
            if not ref:
                continue
            summary = str(rec.get("summary") or "").strip()
            tool_name = str(rec.get("tool") or "operational_tool")
            existing = self._by_ref.get(ref)
            if existing is not None:
                existing.slot_ids.update(clean_slots)
                existing.probe_ids.add(probe_id)
                admitted.append(existing)
                continue
            item = EvidenceItem(
                ref=ref,
                namespace="ops",
                unit_id=f"ops:{ref}",
                document_name=tool_name,
                content=summary,
                raw_retrieval_score=1.0,
                rerank_score=1.0,
                confidence=1.0 if summary else 0.0,
                slot_ids=set(clean_slots),
                probe_ids={probe_id},
            )
            self.items.append(item)
            self._by_ref[ref] = item
            for sid in clean_slots:
                self._slot_confidence[(sid, ref)] = item.confidence
            admitted.append(item)
        return admitted

    def add_session_citations(
        self,
        session_citations: Sequence[Mapping[str, Any]],
        *,
        slot_ids: Sequence[str],
    ) -> list[EvidenceItem]:
        """Admit [S#] meeting/session evidence items into the ledger."""
        admitted: list[EvidenceItem] = []
        clean_slots = [s for s in slot_ids if s]
        for sc in session_citations:
            ref = str(sc.get("ref") or "").strip()
            txt = str(sc.get("content") or sc.get("snippet") or sc.get("summary_excerpt") or "").strip()
            if not ref or not txt:
                continue
            if ref in self._by_ref:
                self._by_ref[ref].slot_ids.update(clean_slots)
                admitted.append(self._by_ref[ref])
                continue
            item = EvidenceItem(
                ref=ref,
                namespace="session",
                unit_id=f"session:{ref}",
                document_name="session_memory",
                content=txt,
                raw_retrieval_score=0.85,
                confidence=0.85,
                slot_ids=set(clean_slots),
                probe_ids={"session_recall"},
            )
            self.items.append(item)
            self._by_ref[ref] = item
            for sid in clean_slots:
                self._slot_confidence[(sid, ref)] = item.confidence
            admitted.append(item)
        return admitted

    def resolve_ref(self, ref: str) -> EvidenceItem | None:
        cleaned = (ref or "").strip().lstrip("[").rstrip("]")
        low = cleaned.lower()
        if low.startswith("ref:"):
            low = low[4:].strip()
        if low in self._by_alias:
            return self._by_alias[low]
        if cleaned in self._by_ref:
            return self._by_ref[cleaned]
        if cleaned.upper() in self._by_ref:
            return self._by_ref[cleaned.upper()]
        return None

    def items_for_slot(self, slot_id: str) -> list[EvidenceItem]:
        return [it for it in self.items if slot_id in it.slot_ids]

    def slot_item_confidence(self, slot_id: str, item: EvidenceItem) -> float:
        return self._slot_confidence.get((slot_id, item.ref), item.confidence)

    async def score_slot(
        self,
        slot: AnswerSlot,
        *,
        budget: BudgetState | None = None,
    ) -> float:
        """Rerank candidates for `slot` using SiliconFlowReranker and update coverage + ceiling."""
        candidates = self.items_for_slot(slot.id)
        if not candidates:
            slot.deterministic_ceiling = 0.0
            slot.coverage = 0.0
            return 0.0

        doc_items = [it for it in candidates if it.namespace == "doc"]
        if doc_items:
            docs_text = [
                f"{it.document_name} {it.section_path or ''}\n{it.content}".strip()
                for it in doc_items
            ]
            fallback = [it.raw_retrieval_score for it in doc_items]
            res = await self._reranker.rerank(
                slot.question,
                docs_text,
                fallback_scores=fallback,
            )
            if res.degraded and budget is not None:
                budget.mark_degraded(res.degraded_reason or "reranker_degraded")
            for item, raw_rel in zip(doc_items, res.scores, strict=False):
                if res.used_reranker:
                    item.rerank_score = raw_rel
                conf = compute_evidence_confidence(
                    base_score=raw_rel,
                    is_superseded=item.is_superseded,
                    conflict_status=item.conflict_status,
                )
                self._slot_confidence[(slot.id, item.ref)] = conf
                item.confidence = max(item.confidence, conf)

        # Compute deterministic ceiling across all namespaces linked to this slot
        confs = [self.slot_item_confidence(slot.id, it) for it in candidates]
        ceiling = max(confs, default=0.0)
        has_active_conflict = any(
            str(it.conflict_status or "").strip().upper() == "ACTIVE_CONFLICT"
            for it in candidates
        )
        slot.deterministic_ceiling = round(ceiling, 4)
        # Deterministic evidence updates coverage up to ceiling (LLM assess can lower it later, I7)
        slot.coverage = round(ceiling, 4)
        if has_active_conflict:
            slot.status = SlotStatus.CONFLICTED
        elif slot.coverage > 0.0 and slot.status == SlotStatus.UNANSWERABLE:
            slot.status = SlotStatus.OPEN
        return slot.coverage

    def render_for_reasoning(
        self,
        *,
        slot_id: str | None = None,
        token_budget: int = 12_000,
    ) -> str:
        """Render clean deduplicated evidence blocks (optionally filtered to one slot)."""
        selected = self.items_for_slot(slot_id) if slot_id else list(self.items)
        if not selected:
            return "(Chưa có bằng chứng xác minh.)"
        # Sort highest confidence first while preserving superseded items at the bottom for audit
        selected.sort(
            key=lambda it: (
                not it.is_superseded,
                self.slot_item_confidence(slot_id, it) if slot_id else it.confidence,
                -(it.cite_n or 9999),
            ),
            reverse=True,
        )
        blocks: list[str] = []
        used_tokens = 0
        for it in selected:
            if it.namespace == "doc" and it.raw_section is not None:
                meta = format_evidence_metadata_suffix(it.raw_section)
                meta_str = f" {meta}" if meta else ""
            else:
                meta_str = ""
            ver_str = f" v{it.version_no}" if it.version_no is not None else ""
            sec_str = f" › {it.section_path}" if it.section_path else ""
            page_str = (
                f" (tr.{it.page_from}-{it.page_to})"
                if it.page_from is not None and it.page_to is not None and it.page_to != it.page_from
                else (f" (tr.{it.page_from})" if it.page_from is not None else "")
            )
            alias_str = f" [ref:{it.alias}]" if it.alias else ""
            role_str = f" [role:{it.evidence_role}]" if it.evidence_role else ""
            sup_str = " [SUPERSEDED]" if it.is_superseded else ""
            block = (
                f"[{it.ref}] {it.document_name}{ver_str}{sec_str}{page_str}"
                f"{meta_str}{role_str}{sup_str}{alias_str}\n{it.content}"
            )
            toks = estimate_tokens(block)
            if used_tokens + toks > token_budget and blocks:
                break
            blocks.append(block)
            used_tokens += toks
        return "\n\n".join(blocks)

    def build_citations_and_verifier_maps(
        self,
        source_refs: Mapping[str, dict[str, str]],
    ) -> tuple[
        list[dict[str, Any]],
        dict[int, str],
        dict[int, dict[str, Any]],
        dict[int, str],
    ]:
        """Export citations and verifier maps in exact agent_service / claim_repair_service shape."""
        doc_items = [it for it in self.items if it.namespace == "doc" and it.raw_section is not None]
        sections = [it.raw_section for it in doc_items]
        raw_cits = build_citations(sections, dict(source_refs)) if sections else []
        citations: list[dict[str, Any]] = []
        verifier_content: dict[int, str] = {}
        verifier_meta: dict[int, dict[str, Any]] = {}
        evidence_meta_str: dict[int, str] = {}
        for item, cit in zip(doc_items, raw_cits, strict=False):
            if item.cite_n is None:
                continue
            cit_copy = dict(cit)
            cit_copy["n"] = item.cite_n
            citations.append(cit_copy)
            verifier_content[item.cite_n] = item.content
            meta: dict[str, Any] = {}
            if item.authority_tier is not None:
                meta["authority_tier"] = item.authority_tier
            if item.effective_from is not None:
                meta["effective_from"] = item.effective_from.isoformat()
            if item.is_superseded:
                meta["is_superseded"] = True
            if item.conflict_status:
                meta["conflict_status"] = item.conflict_status
            if str(item.evidence_role or "").strip().upper() == "AUTHORITY_OVERRIDE":
                meta["evidence_role"] = "AUTHORITY_OVERRIDE"
            if meta:
                verifier_meta[item.cite_n] = meta
            suffix = format_evidence_metadata_suffix(item.raw_section)
            if suffix:
                evidence_meta_str[item.cite_n] = suffix
        return citations, verifier_content, verifier_meta, evidence_meta_str
