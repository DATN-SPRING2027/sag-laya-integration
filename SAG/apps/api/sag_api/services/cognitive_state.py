"""Structured Working Memory & Evidence Ledger for Host-Orchestrated OODA runs.

Keeps investigation state (sub-goals, bridge entities, deduplicated evidence, and
contradictions) outside the raw chat history to prevent Context Rot on compact 8B models.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from sag_api.generation import build_citations
from sag_api.generation.prompt import estimate_tokens
from sag_api.sag import RetrievedSection
from sag_api.services.temporal_metadata_format import format_evidence_metadata_suffix

SubGoalStatus = Literal["open", "resolved", "unverified"]


@dataclass
class SubGoal:
    id: str
    question: str
    search_query: str
    depends_on: str | None = None
    status: SubGoalStatus = "open"
    findings: str = ""
    bridge_entities: list[str] = field(default_factory=list)
    attempts: int = 0


@dataclass
class EvidenceEntry:
    alias: str
    cite_n: int
    section: RetrievedSection
    expanded: bool = False
    goal_ids: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class ContradictionNote:
    topic: str
    position_a: str
    cite_a: int | None
    position_b: str
    cite_b: int | None
    resolution_hint: str = "unresolved_conflict"


class CognitiveWorkingMemory:
    """In-memory investigation ledger for one Chat AI run."""

    def __init__(self, query: str, *, initial_citation_offset: int = 0) -> None:
        self.query = query
        self.sub_goals: list[SubGoal] = []
        self.entries: list[EvidenceEntry] = []
        self.contradictions: list[ContradictionNote] = []
        self._by_unit_key: dict[tuple[str, str], EvidenceEntry] = {}
        self._by_alias: dict[str, EvidenceEntry] = {}
        self._next_cite_n = max(1, initial_citation_offset + 1)
        self._next_alias_idx = 1

    def add_sub_goal(self, goal: SubGoal) -> None:
        if any(g.id == goal.id for g in self.sub_goals):
            return
        self.sub_goals.append(goal)

    def get_sub_goal(self, goal_id: str) -> SubGoal | None:
        return next((g for g in self.sub_goals if g.id == goal_id), None)

    def ready_sub_goals(self) -> list[SubGoal]:
        resolved_ids = {g.id for g in self.sub_goals if g.status == "resolved"}
        ready: list[SubGoal] = []
        for g in self.sub_goals:
            if g.status != "open" or g.attempts >= 2:
                continue
            if g.depends_on is None or g.depends_on in resolved_ids:
                ready.append(g)
        return ready

    def all_resolved(self) -> bool:
        return bool(self.sub_goals) and all(g.status == "resolved" for g in self.sub_goals)

    def add_sections(
        self,
        sections: Sequence[RetrievedSection],
        *,
        goal_id: str,
        unit_alias_map: dict[str, dict[str, Any]] | None = None,
        expanded: bool = False,
    ) -> list[EvidenceEntry]:
        added: list[EvidenceEntry] = []
        for sec in sections:
            ver_key = str(sec.document_version_id or "")
            uid = str(sec.search_unit_id or sec.chunk_id or "").strip()
            if not uid:
                continue
            dedup_key = (ver_key, uid)
            existing = self._by_unit_key.get(dedup_key)
            if existing is not None:
                existing.goal_ids.add(goal_id)
                if expanded or len(sec.content or "") > len(existing.section.content or ""):
                    existing.section = sec
                    existing.expanded = existing.expanded or expanded
                added.append(existing)
                continue
            alias = f"u{self._next_alias_idx}"
            self._next_alias_idx += 1
            cite_n = self._next_cite_n
            self._next_cite_n += 1
            entry = EvidenceEntry(
                alias=alias,
                cite_n=cite_n,
                section=sec,
                expanded=expanded,
                goal_ids={goal_id},
            )
            self.entries.append(entry)
            self._by_unit_key[dedup_key] = entry
            self._by_alias[alias] = entry
            if unit_alias_map is not None:
                unit_alias_map[alias] = {
                    "search_unit_id": uid,
                    "document_id": sec.document_id,
                    "document_version_id": sec.document_version_id,
                    "document_name": sec.document_name or "",
                    "section_path": sec.section_path or "",
                    "cite_n": cite_n,
                }
            added.append(entry)
        return added

    def resolve_entry(self, ref: str) -> EvidenceEntry | None:
        cleaned = (ref or "").strip().lstrip("[").rstrip("]").lower()
        if cleaned.startswith("ref:"):
            cleaned = cleaned[4:].strip()
        if cleaned in self._by_alias:
            return self._by_alias[cleaned]
        if cleaned.isdigit():
            target_n = int(cleaned)
            return next((e for e in self.entries if e.cite_n == target_n), None)
        return None

    def render_for_assessor(self, *, max_chars: int = 12_000) -> str:
        lines: list[str] = ["[Sub-Goals]"]
        for g in self.sub_goals:
            dep = f" (depends_on={g.depends_on})" if g.depends_on else ""
            bridges = f" | bridges={g.bridge_entities}" if g.bridge_entities else ""
            find = f" | findings={g.findings}" if g.findings else ""
            lines.append(f"- {g.id} [{g.status}]{dep}: {g.question} (query={g.search_query!r}){bridges}{find}")

        lines.append("\n[Evidence Ledger]")
        used = sum(len(ln) for ln in lines)
        for e in self.entries:
            sec = e.section
            meta = format_evidence_metadata_suffix(sec)
            meta_str = f" {meta}" if meta else ""
            doc = sec.document_name or sec.heading or "doc"
            snippet = (sec.content or "").strip()
            if len(snippet) > 900:
                snippet = snippet[:899].rstrip() + "…"
            block = f"[{e.cite_n}] {doc}{meta_str} [ref:{e.alias}] (goals={','.join(sorted(e.goal_ids))})\n{snippet}"
            if used + len(block) > max_chars and len(lines) > 3:
                break
            lines.append(block)
            used += len(block) + 2
        return "\n".join(lines)

    def render_for_synthesizer(
        self,
        *,
        token_budget: int = 14_000,
        session_citations: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        parts: list[str] = []
        used_tokens = 0

        if self.contradictions:
            conflict_lines = ["[Detected Conflicts / Exceptions — address explicitly with [n] citations]"]
            for c in self.contradictions:
                ca = f"[{c.cite_a}]" if c.cite_a else ""
                cb = f"[{c.cite_b}]" if c.cite_b else ""
                conflict_lines.append(
                    f"- {c.topic}: Side A {ca}: {c.position_a} vs Side B {cb}: {c.position_b} "
                    f"(resolution={c.resolution_hint})"
                )
            c_block = "\n".join(conflict_lines)
            parts.append(c_block)
            used_tokens += estimate_tokens(c_block)

        if session_citations:
            sess_lines = ["[Session Memory Evidence]"]
            for sc in session_citations:
                ref = str(sc.get("ref") or "").strip()
                txt = str(sc.get("content") or sc.get("snippet") or sc.get("summary_excerpt") or "").strip()
                if ref and txt:
                    sess_lines.append(f"[{ref}] {txt}")
            if len(sess_lines) > 1:
                s_block = "\n".join(sess_lines)
                parts.append(s_block)
                used_tokens += estimate_tokens(s_block)

        ev_blocks: list[str] = ["[Verified Project Evidence]"]
        for e in self.entries:
            sec = e.section
            meta = format_evidence_metadata_suffix(sec)
            meta_str = f" {meta}" if meta else ""
            doc = sec.document_name or "document"
            sec_p = sec.section_path or (sec.heading if sec.heading != doc else "")
            header = f"{doc} › {sec_p}" if sec_p else doc
            page = (
                f" (tr.{sec.page_from}-{sec.page_to})"
                if sec.page_from is not None and sec.page_to is not None and sec.page_to != sec.page_from
                else (f" (tr.{sec.page_from})" if sec.page_from is not None else "")
            )
            block = f"[{e.cite_n}] {header}{page}{meta_str}\n{(sec.content or '').strip()}"
            toks = estimate_tokens(block)
            if used_tokens + toks > token_budget and len(ev_blocks) > 1:
                break
            ev_blocks.append(block)
            used_tokens += toks
        parts.append("\n\n".join(ev_blocks))
        return "\n\n".join(parts)

    def build_citations_and_verifier_maps(
        self,
        source_refs: Mapping[str, dict[str, str]],
    ) -> tuple[list[dict[str, Any]], dict[int, str], dict[int, dict[str, Any]]]:
        sections = [e.section for e in self.entries]
        raw_cits = build_citations(sections, dict(source_refs))
        citations: list[dict[str, Any]] = []
        verifier_content: dict[int, str] = {}
        verifier_meta: dict[int, dict[str, Any]] = {}
        for entry, cit in zip(self.entries, raw_cits, strict=False):
            cit_copy = dict(cit)
            cit_copy["n"] = entry.cite_n
            citations.append(cit_copy)
            verifier_content[entry.cite_n] = (entry.section.content or "").strip()
            meta: dict[str, Any] = {}
            for key in ("authority_tier", "effective_from", "is_superseded", "conflict_status"):
                val = getattr(entry.section, key, None)
                if val is not None and val is not False:
                    meta[key] = val
            if str(getattr(entry.section, "evidence_role", "") or "").strip().upper() == "AUTHORITY_OVERRIDE":
                meta["evidence_role"] = "AUTHORITY_OVERRIDE"
            if meta:
                verifier_meta[entry.cite_n] = meta
        return citations, verifier_content, verifier_meta
