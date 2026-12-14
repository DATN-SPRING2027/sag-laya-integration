"""Opt-in lineage observed through the real agent and search_context tool."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from sag_agent import EventType, ModelChunk, ModelProvider, ToolCall
from sag_api.api.v1 import agents
from sag_api.core.config import settings
from sag_api.core.errors import ServiceUnavailableError
from sag_api.sag import RetrievedSection, SearchOutcome
from sag_api.services import agent_service, search_unit_retrieval_service
from sag_api.services.agent_domain import AskPlan
from sag_api.services.rag_evidence_trace import RagEvidenceCapture, project_search_evidence
from sag_api.tools import ToolRegistry
from sag_api.tools.builtin import SearchContextTool

_QUERY = "private-query-token: Quy trình bàn giao gồm gì?"
_BODY = "private-source-body: quy trình bàn giao có danh sách kiểm tra."
_ANSWER = "private-answer-token: Bàn giao phải có danh sách kiểm tra"


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.asyncio
async def test_chat_stream_logs_safe_projection_only_when_enabled(monkeypatch, enabled):
    monkeypatch.setattr(settings, "rag_trace_log_enabled", enabled)
    emit_log = Mock()
    monkeypatch.setattr(agents.log, "info", emit_log)
    delta = SimpleNamespace(
        type=EventType.MESSAGE_DELTA.value,
        data={"run_id": "test-run", "payload": {"role": "assistant", "delta": _ANSWER}},
    )
    terminal = SimpleNamespace(
        type=EventType.RUN_COMPLETED.value,
        data={"run_id": "test-run", "payload": {"answer_status": "answered"}},
    )

    async def generate(_session, **kwargs):
        assert ("evidence_capture" in kwargs) is enabled
        if enabled:
            capture = kwargs["evidence_capture"]
            capture.record_search("tool", _BODY, project_search_evidence([_section("unit-1")], (), status="weak"))
        yield delta
        yield terminal

    monkeypatch.setattr(agent_service, "generate_stream", generate)
    events = [event async for event in agents._with_rag_trace("request-1", "ask")]

    assert events == [delta, terminal]
    if not enabled:
        emit_log.assert_not_called()
        return
    trace = json.loads(emit_log.call_args.args[1])
    assert trace["requestId"] == "request-1"
    assert trace["runId"] == "test-run"
    assert trace["runtimeState"] == "completed"
    assert trace["answerStatus"] == "answered"
    assert 0 <= trace["firstTextMs"] <= trace["durationMs"]
    assert trace["searches"][0]["retrieved"] == [{"unitRef": "E-1", "position": 1}]
    assert "unit-1" not in emit_log.call_args.args[1]
    assert "private-" not in emit_log.call_args.args[1]


@pytest.mark.asyncio
async def test_chat_stream_interruption_is_not_reported_as_completion(monkeypatch):
    monkeypatch.setattr(settings, "rag_trace_log_enabled", True)
    emit_log = Mock()
    monkeypatch.setattr(agents.log, "info", emit_log)
    closed = []

    async def generate(_session, **_kwargs):
        try:
            yield SimpleNamespace(type=EventType.RUN_STARTED.value, data={"run_id": "test-run"})
        finally:
            closed.append(True)

    monkeypatch.setattr(agent_service, "generate_stream", generate)
    events = agents._with_rag_trace("invalid\nrequest", "regenerate")
    await anext(events)
    await events.aclose()

    assert closed == [True]
    trace = json.loads(emit_log.call_args.args[1])
    assert trace["runtimeState"] == "interrupted"
    assert trace["requestId"] is None
    assert trace["finalCitations"] is None


class ScriptedModel(ModelProvider):
    configured = True

    def __init__(self, searches: int) -> None:
        self.searches = searches
        self.requests = []

    async def complete(self, messages: list[dict], **_kwargs) -> str:
        return '{"answerability":"answered","supported":true,"reason":"matches cited evidence"}'

    async def stream_turn(self, request, _cancellation):
        self.requests.append(request)
        if request.turn <= self.searches:
            yield ModelChunk(
                tool_calls=(
                    ToolCall(
                        id="private-provider-call-id",
                        name="search_context",
                        arguments={"query": "handover"},
                    ),
                ),
                finish_reason="tool_calls",
            )
        else:
            yield ModelChunk(text_delta=f"{_ANSWER} [{self.searches}].", finish_reason="stop")


def _section(unit: str, *, verified: bool = True) -> RetrievedSection:
    return RetrievedSection(
        chunk_id=unit,
        search_unit_id=unit,
        canonical_evidence_verified=verified,
        source_id="source-1",
        source_config_id="config-1",
        document_id="document-1",
        document_version_id="version-1",
        document_name="private-doc-name",
        page_from=2,
        page_to=2,
        anchor="private-anchor",
        heading="private-heading",
        content=_BODY,
    )


@asynccontextmanager
async def _session_factory():
    yield None


def _fixture(monkeypatch, sections_per_call):
    source = SimpleNamespace(id="source-1", name="private-source-name", sag_source_config_id="config-1")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[source]))
    monkeypatch.setattr(agent_service, "_initial_tool_choice", AsyncMock(return_value="required"))
    persist = AsyncMock(return_value="answer-1")
    monkeypatch.setattr(agent_service, "persist_answer", persist)
    retrieve = AsyncMock(
        side_effect=[
            SearchOutcome(query=_QUERY, sections=sections) if isinstance(sections, list) else sections
            for sections in sections_per_call
        ]
    )
    monkeypatch.setattr(search_unit_retrieval_service, "retrieve_search_unit_sections", retrieve)
    monkeypatch.setattr(settings, "llm_context_window", 4000)
    monkeypatch.setattr(settings, "llm_max_tokens", 500)
    registry = ToolRegistry()
    registry.register(SearchContextTool())
    plan = AskPlan(
        query=_QUERY,
        source_ids=[source.id],
        messages=[{"role": "user", "content": _QUERY}],
    )
    return {
        "plan": plan,
        "agent": SimpleNamespace(id="agent-1", name="Agent", persona={}, is_default=False),
        "thread_id": "thread-1",
        "engine_manager": SimpleNamespace(),
        "tool_registry": registry,
        "knowledge_only": True,
    }, persist


@pytest.mark.asyncio
async def test_tracks_actual_provider_context_and_final_citation_without_changing_sse(monkeypatch):
    # Only the meter is controlled. The real fitter must remove the older tool group.
    monkeypatch.setattr(
        agent_service,
        "_runtime_input_tokens",
        lambda messages, _schemas: 4000 if sum(message.get("role") == "tool" for message in messages) > 1 else 100,
    )
    over_budget = _section("unit-over-budget").model_copy(update={"content": "private-budget-drop " * 6000})
    sections = [
        [_section("unit-1"), _section("private-unverified-id", verified=False), over_budget],
        [_section("unit-2")],
    ]
    kwargs, persist = _fixture(monkeypatch, sections)
    capture = RagEvidenceCapture()
    model = ScriptedModel(searches=2)
    enabled = [
        event
        async for event in agent_service.generate_stream(
            _session_factory, **kwargs, llm=model, evidence_capture=capture
        )
    ]
    kwargs, plain_persist = _fixture(monkeypatch, sections)
    disabled = [
        event
        async for event in agent_service.generate_stream(_session_factory, **kwargs, llm=ScriptedModel(searches=2))
    ]

    observed_tool_messages = [
        [message.content for message in request.messages if message.role == "tool"] for request in model.requests
    ]
    assert [len(messages) for messages in observed_tool_messages] == [0, 1, 1]
    assert "[1]" in observed_tool_messages[1][0]
    assert "[2]" in observed_tool_messages[2][0]

    snapshot = capture.snapshot()
    assert [[item.ref.unit_id for item in search.retrieved] for search in snapshot.searches] == [
        ["unit-1", "unit-over-budget"],
        ["unit-2"],
    ]
    assert [[item.number for item in search.packed] for search in snapshot.searches] == [[1], [2]]
    assert [item.searches for item in snapshot.provider_contexts] == [(), (1,), (2,)]
    assert [(citation.ref.unit_id, citation.number) for citation in snapshot.final_citations] == [("unit-2", 2)]
    assert not snapshot.truncated

    def checkpoints(events):
        return [
            (
                event.type,
                {
                    key: value
                    for key, value in event.data["payload"].items()
                    if key not in {"duration_ms", "steps", "timings"}
                },
            )
            for event in events
            if event.type in {EventType.TOOL_COMPLETED, EventType.RUN_COMPLETED}
        ]

    assert checkpoints(enabled) == checkpoints(disabled)
    completed = next(event for event in enabled if event.type == EventType.RUN_COMPLETED)
    assert persist.await_args.kwargs["steps"] == completed.data["payload"]["steps"]
    assert [step["kind"] for step in persist.await_args.kwargs["steps"]] == [
        step["kind"] for step in plain_persist.await_args.kwargs["steps"]
    ]
    assert "private" not in repr(asdict(snapshot))


@pytest.mark.asyncio
async def test_failed_retrieval_records_no_content_or_tentative_final_citations(monkeypatch):
    kwargs, _ = _fixture(monkeypatch, [ServiceUnavailableError("private-provider-failure")])
    capture = RagEvidenceCapture()
    events = [event async for event in agent_service.generate_stream(
        _session_factory, **kwargs, llm=ScriptedModel(searches=1), evidence_capture=capture
    )]
    assert any(event.type == EventType.RUN_FAILED for event in events)
    snapshot = capture.snapshot()
    assert snapshot.searches == ()
    assert snapshot.final_citations is None
    assert "private" not in repr(asdict(snapshot))


@pytest.mark.asyncio
async def test_completed_no_answer_is_distinct_from_no_final_citation_checkpoint(monkeypatch):
    kwargs, _ = _fixture(monkeypatch, [[]])
    capture = RagEvidenceCapture()
    events = [event async for event in agent_service.generate_stream(
        _session_factory, **kwargs, llm=ScriptedModel(searches=1), evidence_capture=capture
    )]
    completed = next(event for event in events if event.type == EventType.RUN_COMPLETED)
    assert completed.data["payload"]["answer_status"] == "no_answer"
    assert capture.snapshot().searches[0].status == "empty"
    assert capture.snapshot().final_citations == ()


def test_evidence_projection_bounds_items_and_keeps_retrieval_positions():
    sections = [_section("private-unverified-id", verified=False)] + [_section(f"unit-{index}") for index in range(100)]
    result = project_search_evidence(sections, (), status="weak")
    assert result.truncated
    assert 1 < len(result.retrieved) < 100
    assert result.retrieved[0].ref.unit_id == "unit-0"
    assert result.retrieved[0].position == 2
    assert result.packed == ()
    assert "private" not in repr(asdict(result))


def test_internal_provider_context_is_bounded_and_never_in_log_projection():
    capture = RagEvidenceCapture(capture_context=True)
    capture.record_provider_context([
        {"role": "system", "content": "private prompt"}, {"role": "user", "content": "question"},
    ])
    assert capture.provider_context_projection()["messages"][0]["content"] == "private prompt"
    assert "private prompt" not in str(capture.log_projection())
    capture.record_provider_context([{"role": "tool", "content": "x" * 30000}])
    projection = capture.provider_context_projection()
    assert projection["coverage"] == "truncated"
    assert len(projection["messages"][0]["content"]) == 20000


def test_provider_context_is_not_retained_without_internal_capture():
    capture = RagEvidenceCapture()
    capture.record_provider_context([{"role": "user", "content": "private"}])
    assert capture.provider_context_projection() == {"coverage": "not_recorded", "messages": [], "sources": []}


@pytest.mark.asyncio
async def test_direct_session_cannot_request_private_provider_snapshot():
    from starlette.requests import Request

    from sag_api.core.errors import ForbiddenError

    request = Request({"type": "http", "headers": [(b"x-continuum-rag-trace", b"1")]})
    with pytest.raises(ForbiddenError):
        await agents.ask(
            agent_id="agent", thread_id="thread", body=agents.AskRequest(query="question"), request=request,
        )


def test_internal_capture_records_empty_mounted_scope_and_actual_search_query():
    capture = RagEvidenceCapture(capture_context=True)
    capture.record_source_scope(0)
    capture.record_search_attempt("webhook dự án", 0, "no_sources")
    assert capture.provider_context_projection()["retrieval"] == {
        "sourceCount": 0,
        "searches": [{"query": "webhook dự án", "resultCount": 0, "reason": "no_sources"}],
    }
    assert "webhook dự án" not in str(capture.log_projection())


class FinalAnswerModel(ScriptedModel):
    def __init__(self, answer: str) -> None:
        super().__init__(searches=1)
        self.answer = answer

    async def stream_turn(self, request, cancellation):
        if request.turn <= self.searches:
            async for chunk in super().stream_turn(request, cancellation):
                yield chunk
        else:
            yield ModelChunk(text_delta=self.answer, finish_reason="stop")


@pytest.mark.parametrize(
    ("has_evidence", "draft", "status", "marker_count", "mapped_count"),
    [
        (True, f"{_ANSWER} [1].", "answered", 1, 1),
        (True, _ANSWER, "no_answer", 0, 0),
        (True, f"{_ANSWER} [99].", "no_answer", 1, 0),
        (False, f"{_ANSWER} [1].", "no_answer", 1, 0),
    ],
)
@pytest.mark.asyncio
async def test_internal_generation_verdict_explains_citation_gate_without_exposing_draft(
    monkeypatch, has_evidence, draft, status, marker_count, mapped_count,
):
    kwargs, _ = _fixture(monkeypatch, [[_section("unit-1")] if has_evidence else []])
    capture = RagEvidenceCapture(capture_context=True)
    events = [event async for event in agent_service.generate_stream(
        _session_factory, **kwargs, llm=FinalAnswerModel(draft), evidence_capture=capture,
    )]
    completed = next(event for event in events if event.type == EventType.RUN_COMPLETED)
    assert completed.data["payload"]["answer_status"] == status
    projection = capture.provider_context_projection()
    assert projection["generation"] == {
        "answerStatus": status,
        "groundingRequired": True,
        "gate": "accepted" if status == "answered" else "no_claim_citations",
        "reason": completed.data["payload"]["no_answer_reason"],
        "draftCharacters": len(draft),
        "citationMarkerCount": marker_count,
        "traceableCitationCount": mapped_count,
        "mappedCitationCount": mapped_count,
    }
    assert _ANSWER not in str(projection)
    assert "generation" not in capture.log_projection()
    assert "generation" not in completed.data["payload"]
    if status == "no_answer":
        assert _ANSWER not in completed.data["payload"]["output"]


def test_numeric_citation_count_ignores_code_links_and_session_references():
    count = agent_service._numeric_citation_marker_count(
        "A [1, 2]. Session [S1]. Literal `[3]`. [4](https://example.com).\n```txt\n[5]\n```"
    )
    assert count == 2


@pytest.mark.parametrize("capture_context", [False, True])
def test_generation_verdict_is_opt_in_bounded_and_excludes_unrecognized_reason(capture_context):
    capture = RagEvidenceCapture(capture_context=capture_context)
    capture.record_generation_verdict(
        answer_status="no_answer",
        grounding_required=True,
        gate="no_claim_citations",
        reason="private-provider-detail",
        draft_characters=10_000_000,
        citation_marker_count=-10,
        traceable_citation_count=2,
        mapped_citation_count=0,
    )
    projection = capture.provider_context_projection()
    if capture_context:
        assert projection["generation"]["reason"] == "unknown"
        assert projection["generation"]["draftCharacters"] == 1_000_000
        assert projection["generation"]["citationMarkerCount"] == 0
    else:
        assert projection == {"coverage": "not_recorded", "messages": [], "sources": []}
    assert "generation" not in capture.log_projection()
    assert "private" not in str(projection)
