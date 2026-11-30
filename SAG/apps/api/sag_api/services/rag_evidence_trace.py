"""Bounded, in-process evidence checkpoints for one agent run."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from sag_api.sag import RetrievedSection

_MAX_SEARCHES = 16
_MAX_CONTEXTS = 16
_MAX_EVIDENCE_PER_CHECKPOINT = 64
_GENERATION_REASONS = frozenset({
    "no_sources", "empty_evidence", "weak_evidence", "insufficient_evidence", "context_budget",
})
_IDENTIFIER = re.compile(r"[A-Za-z0-9_.:-]{1,128}")


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    unit_id: str
    version_id: str


@dataclass(frozen=True, slots=True)
class RetrievedEvidence:
    ref: EvidenceRef
    position: int


@dataclass(frozen=True, slots=True)
class CitationEvidence:
    ref: EvidenceRef
    number: int


@dataclass(frozen=True, slots=True)
class SearchEvidence:
    retrieved: tuple[RetrievedEvidence, ...]
    packed: tuple[CitationEvidence, ...]
    status: Literal["empty", "weak", "sufficient"]
    truncated: bool


@dataclass(frozen=True, slots=True)
class ProviderContextEvidence:
    turn: int
    searches: tuple[int, ...]  # One-based indexes in the run's search checkpoints.


@dataclass(frozen=True, slots=True)
class RagEvidenceSnapshot:
    searches: tuple[SearchEvidence, ...]
    provider_contexts: tuple[ProviderContextEvidence, ...]
    final_citations: tuple[CitationEvidence, ...] | None
    truncated: bool


def _evidence_ref(unit_id: object, version_id: object) -> EvidenceRef | None:
    if not isinstance(unit_id, str) or not _IDENTIFIER.fullmatch(unit_id):
        return None
    if not isinstance(version_id, str) or not _IDENTIFIER.fullmatch(version_id):
        return None
    return EvidenceRef(unit_id=unit_id, version_id=version_id)


def _citation_evidence(citations: Sequence[Mapping[str, object]]) -> tuple[CitationEvidence, ...]:
    items: list[CitationEvidence] = []
    for citation in citations[:_MAX_EVIDENCE_PER_CHECKPOINT]:
        ref = _evidence_ref(
            citation.get("search_unit_id") or citation.get("chunk_id"),
            citation.get("document_version_id"),
        )
        number = citation.get("n")
        if ref is not None and type(number) is int and number > 0:
            items.append(CitationEvidence(ref=ref, number=number))
    return tuple(items)


def project_search_evidence(
    sections: Sequence[RetrievedSection],
    packed_citations: Sequence[Mapping[str, object]],
    *,
    status: Literal["empty", "weak", "sufficient"],
) -> SearchEvidence:
    retrieved: list[RetrievedEvidence] = []
    for position, section in enumerate(sections[:_MAX_EVIDENCE_PER_CHECKPOINT], start=1):
        if not section.canonical_evidence_verified:
            continue
        ref = _evidence_ref(section.search_unit_id or section.chunk_id, section.document_version_id)
        if ref is not None:
            retrieved.append(RetrievedEvidence(ref=ref, position=position))
    return SearchEvidence(
        retrieved=tuple(retrieved),
        packed=_citation_evidence(packed_citations),
        status=status,
        truncated=max(len(sections), len(packed_citations)) > _MAX_EVIDENCE_PER_CHECKPOINT,
    )


def _tool_message_key(call_id: str, content: str) -> tuple[bytes, bytes]:
    # Providers can reuse a call ID. Include the exact tool result without retaining its text.
    return (
        hashlib.sha256(call_id.encode(errors="surrogatepass")).digest(),
        hashlib.sha256(content.encode(errors="surrogatepass")).digest(),
    )


class RagEvidenceCapture:
    """Pass a fresh collector to generate_stream when diagnostics are wanted."""

    def __init__(self, *, capture_context: bool = False) -> None:
        self._searches: list[SearchEvidence] = []
        self._search_by_message: dict[tuple[bytes, bytes], int] = {}
        self._provider_contexts: list[ProviderContextEvidence] = []
        self._final_citations: tuple[CitationEvidence, ...] | None = None
        self._truncated = False
        self._capture_context = capture_context
        self._context_messages: list[dict[str, str]] = []
        self._context_truncated = False
        self._source_count: int | None = None
        self._search_attempts: list[dict[str, object]] = []
        self._generation: dict[str, object] | None = None

    def record_generation_verdict(
        self,
        *,
        answer_status: str,
        grounding_required: bool,
        gate: str,
        reason: str | None,
        draft_characters: int,
        citation_marker_count: int,
        traceable_citation_count: int,
        mapped_citation_count: int,
    ) -> None:
        if not self._capture_context:
            return

        def bounded_count(value: int) -> int:
            return max(0, min(value, 1_000_000))

        self._generation = {
            "answerStatus": "no_answer" if answer_status == "no_answer" else "answered",
            "groundingRequired": grounding_required,
            "gate": "no_claim_citations" if gate == "no_claim_citations" else "accepted",
            "reason": reason if reason in _GENERATION_REASONS else "unknown" if reason else None,
            "draftCharacters": bounded_count(draft_characters),
            "citationMarkerCount": bounded_count(citation_marker_count),
            "traceableCitationCount": bounded_count(traceable_citation_count),
            "mappedCitationCount": bounded_count(mapped_citation_count),
        }

    def record_source_scope(self, count: int) -> None:
        if self._capture_context:
            self._source_count = max(0, count)

    def record_search_attempt(self, query: str, result_count: int, reason: str | None = None) -> None:
        if self._capture_context and len(self._search_attempts) < _MAX_SEARCHES:
            self._search_attempts.append({
                "query": query[:4000], "resultCount": max(0, result_count), "reason": reason,
            })

    def record_search(self, call_id: str, content: str, evidence: SearchEvidence) -> None:
        if len(self._searches) >= _MAX_SEARCHES:
            self._truncated = True
            return
        self._searches.append(evidence)
        self._truncated |= evidence.truncated
        if evidence.packed:
            self._search_by_message[_tool_message_key(call_id, content)] = len(self._searches)

    def record_provider_context(self, messages: Sequence[Mapping[str, object]]) -> None:
        if self._capture_context:
            # Retain only the last provider call. Tool results and history here are
            # the fitted messages actually sent, rather than reconstructed inputs.
            self._context_messages = []
            remaining = 200_000
            self._context_truncated = len(messages) > 64
            for message in messages[:64]:
                role, content = message.get("role"), message.get("content")
                if role not in ("system", "user", "assistant", "tool") or not isinstance(content, str):
                    self._context_truncated = True
                    continue
                bounded = content[: min(remaining, 20_000)]
                self._context_truncated |= len(bounded) < len(content)
                self._context_messages.append({"role": role, "content": bounded})
                remaining -= len(bounded)
        if len(self._provider_contexts) >= _MAX_CONTEXTS:
            self._truncated = True
            return
        visible: dict[int, None] = {}
        if self._search_by_message:
            for message in messages:
                if message.get("role") != "tool" or message.get("name") != "search_context":
                    continue
                call_id, content = message.get("tool_call_id"), message.get("content")
                if isinstance(call_id, str) and isinstance(content, str):
                    search = self._search_by_message.get(_tool_message_key(call_id, content))
                    if search is not None:
                        visible[search] = None
        self._provider_contexts.append(
            ProviderContextEvidence(turn=len(self._provider_contexts) + 1, searches=tuple(visible))
        )

    def record_final_citations(self, citations: Sequence[Mapping[str, object]]) -> None:
        self._truncated |= len(citations) > _MAX_EVIDENCE_PER_CHECKPOINT
        known = {item for search in self._searches for item in search.packed}
        self._final_citations = tuple(item for item in _citation_evidence(citations) if item in known)

    def snapshot(self) -> RagEvidenceSnapshot:
        return RagEvidenceSnapshot(
            searches=tuple(self._searches),
            provider_contexts=tuple(self._provider_contexts),
            final_citations=self._final_citations,
            truncated=self._truncated,
        )

    def log_projection(self) -> dict[str, object]:
        references: dict[EvidenceRef, str] = {}

        def ref(evidence: EvidenceRef) -> str:
            return references.setdefault(evidence, f"E-{len(references) + 1}")

        def citations(items: tuple[CitationEvidence, ...]) -> list[dict[str, object]]:
            return [{"unitRef": ref(item.ref), "citationNumber": item.number} for item in items]

        snapshot = self.snapshot()
        return {
            "searches": [
                {
                    "retrieved": [{"unitRef": ref(item.ref), "position": item.position} for item in search.retrieved],
                    "packed": citations(search.packed),
                    "status": search.status,
                    "truncated": search.truncated,
                }
                for search in snapshot.searches
            ],
            "modelContexts": [{"turn": item.turn, "searches": item.searches} for item in snapshot.provider_contexts],
            "finalCitations": None if snapshot.final_citations is None else citations(snapshot.final_citations),
            "truncated": snapshot.truncated,
        }

    def provider_context_projection(self) -> dict[str, object]:
        """Internal BFF transport only. Raw context never enters log_projection."""
        return {
            "coverage": "not_recorded"
            if not self._context_messages
            else "truncated"
            if self._context_truncated
            else "complete",
            "messages": self._context_messages,
            "sources": [],
            **(
                {"retrieval": {"sourceCount": self._source_count, "searches": self._search_attempts}}
                if self._capture_context else {}
            ),
            **({"generation": self._generation} if self._generation is not None else {}),
        }
