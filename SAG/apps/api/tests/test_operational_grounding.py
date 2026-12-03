"""Red-first TDD suite for operational routing, [R#] grounding, and deterministic numeric audit."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sag_agent import EventType, ModelChunk, ToolCall, Usage
from sag_api.services.agent_domain import AskPlan
from sag_api.services.agent_service import (
    _finalize_operational_citations,
    generate_stream,
)
from sag_api.services.claim_repair_service import (
    run_deterministic_pre_audit,
    verify_operational_numeric_claims,
)
from sag_api.services.cognitive_router import select_cognitive_plan
from sag_api.tools.operational_catalog import OperationalCatalog
from sag_api.tools.registry import registry as default_registry
from sag_api.tools.sandbox import SandboxRunner

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "operational_catalog.json"
PROJECT_ID = "660000000000000000000001"


def _load_catalog() -> OperationalCatalog:
    return OperationalCatalog.from_payload(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))


class _FakeLLM:
    """Scripted streaming LLM implementing the exact sag_agent.ModelProvider contract."""

    def __init__(self, turns: list[dict]) -> None:
        self._turns = list(turns)
        self.calls: list[dict] = []
        self.configured = True

    async def stream_turn(self, request, cancellation):
        self.calls.append({"request": request})
        turn = self._turns.pop(0)
        if "tool_calls" in turn:
            calls = tuple(
                ToolCall(
                    id=tc["id"],
                    name=tc["name"],
                    arguments=json.loads(tc["arguments"]),
                    raw_arguments=tc["arguments"],
                )
                for tc in turn["tool_calls"]
            )
            yield ModelChunk(tool_calls=calls, finish_reason="tool_calls")
            yield ModelChunk(usage=Usage(input_tokens=100, output_tokens=30))
        else:
            text = turn.get("content", "")
            yield ModelChunk(text_delta=text)
            yield ModelChunk(finish_reason="stop", usage=Usage(input_tokens=120, output_tokens=40))

    async def complete(self, messages, **kwargs):
        return json.dumps(
            {
                "verdict": "unsupported",
                "unsupported_claims": ["Fabricated count"],
                "missing_info": [],
                "suggested_action": "none",
                "reason": "Number does not match operational evidence.",
            }
        )


def _dummy_session_factory():
    class _Ctx:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, *args):
            return None

    return lambda: _Ctx()


def test_cognitive_router_routes_application_to_tier1_when_operational_available() -> None:
    rd = {
        "coarse_intent": "FACTUAL",
        "question_scope": "application",
        "memory_scope": "none",
        "intent_flags": {"needs_retrieval": False},
        "confidence": 0.92,
    }
    # Without operational plane -> tier0_instant (preserves legacy behavior!)
    off_plan = select_cognitive_plan(
        "Tôi có mấy task quá hạn?", rd, has_sources=False, knowledge_only=True, session_grounded=False
    )
    assert off_plan.tier == "tier0_instant"
    assert off_plan.operational_plane is False

    # With operational plane -> tier1_fast_grounded + operational_plane=True (same 3 SSE enum values!)
    on_plan = select_cognitive_plan(
        "Tôi có mấy task quá hạn?",
        rd,
        has_sources=False,
        knowledge_only=True,
        session_grounded=False,
        operational_available=True,
    )
    assert on_plan.tier == "tier1_fast_grounded"
    assert on_plan.operational_plane is True


def test_operational_citation_finalization_and_numeric_audit() -> None:
    ev = {
        "R1": {
            "ref": "R1",
            "tool": "continuum_list_tasks",
            "fetched_at": "2026-12-02T14:00:00Z",
            "summary": '{"total": 6, "overdueCount": 2}',
            "raw": {"total": 6, "overdueCount": 2},
            "sandbox_output": {"overdue_count": 2, "total": 6},
        }
    }
    cleaned, used, has_claim = _finalize_operational_citations(
        "Dự án hiện có 2 task quá hạn trên tổng số 6 task [R1] và không có [R99].", ev
    )
    assert has_claim is True
    assert "[R1]" in cleaned
    assert "[R99]" not in cleaned
    assert len(used) == 1 and used[0]["ref"] == "R1"

    ev_text = {"R1": '{"total": 6, "overdueCount": 2}\n{"overdue_count": 2, "total": 6}'}
    ok_good, bad_good = verify_operational_numeric_claims(
        answer="Dự án hiện có 2 task quá hạn trên tổng số 6 task [R1].",
        operational_evidence_by_ref=ev_text,
    )
    assert ok_good is True and bad_good == ()

    # Fabricated figure (47) NOT in raw or sandbox output MUST be flagged!
    ok_bad, bad_nums = verify_operational_numeric_claims(
        answer="Dự án hiện có 47 task quá hạn [R1].",
        operational_evidence_by_ref=ev_text,
    )
    assert ok_bad is False
    assert "47" in bad_nums

    # Hybrid [1] + [R1] passes deterministic pre-audit cleanly
    pre = run_deterministic_pre_audit(
        answer="SLA quy định xử lý lỗi mức cao trong 24 giờ [1]; hiện dự án có 2 task quá hạn [R1].",
        evidence_by_n={1: "SLA quy định xử lý lỗi mức cao trong 24 giờ."},
        session_evidence_by_ref={},
        operational_evidence_by_ref=ev_text,
    )
    assert pre.valid_citation_numbers == (1,)
    assert pre.invalid_citation_numbers == ()
    assert pre.suspect_numbers == ()
    assert pre.looks_like_pure_refusal is False

    # P0 #5 regressions:
    # 1) Uncited sentence with fabricated number MUST be caught when check_all_sentences=True
    ok_uncited, bad_uncited = verify_operational_numeric_claims(
        answer="Dự án có 6 task [R1]. Ngoài ra có 47 task bị block và 88% trễ hạn.",
        operational_evidence_by_ref=ev_text,
        check_all_sentences=True,
    )
    assert ok_uncited is False
    assert "47" in bad_uncited and "88%" in bad_uncited

    # 2) Compound brackets [1, R1] and [R1, R2] MUST be recognized
    ok_comp, _ = verify_operational_numeric_claims(
        answer="Dự án có 2 task quá hạn [1, R1].",
        operational_evidence_by_ref=ev_text,
    )
    assert ok_comp is True

    # 3) Decimal 3.5 MUST NOT falsely match integer 35 in evidence
    ok_dec, bad_dec = verify_operational_numeric_claims(
        answer="Tỷ lệ là 3.5 giờ [R1].",
        operational_evidence_by_ref={"R1": '{"count": 35}'},
    )
    assert ok_dec is False and "3.5" in bad_dec


def test_message_source_ids_preserves_operational_and_hybrid_citations() -> None:
    """P0 #3 regression: persisted [R#] and hybrid [1]+[R1] answers MUST NOT be redacted on read."""
    from sag_api.services.agent_domain import _message_source_ids

    op_msg = SimpleNamespace(
        citations=[{"ref": "R1", "provenance": "operational_live", "tool": "continuum_list_tasks"}],
        steps=[],
    )
    assert _message_source_ids(op_msg) == set()  # type: ignore[arg-type]

    hybrid_msg = SimpleNamespace(
        citations=[
            {"n": 1, "source_id": "src-abc", "chunk_id": "chk-1"},
            {"ref": "R1", "provenance": "operational_live", "tool": "continuum_list_tasks"},
        ],
        steps=[],
    )
    assert _message_source_ids(hybrid_msg) == {"src-abc"}  # type: ignore[arg-type]


async def test_operational_query_with_accurate_r1_answer_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    from sag_api.services import agent_service

    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))

    catalog = _load_catalog()
    ipc = AsyncMock()
    ipc.call_read.return_value = {"total": 6, "overdueCount": 2}
    sandbox = SandboxRunner(min_processes=1, max_processes=1, pre_warm=1)
    await sandbox.start()

    llm = _FakeLLM(
        [
            {
                "tool_calls": [
                    {
                        "id": "call_op_1",
                        "name": "execute_code",
                        "arguments": json.dumps(
                            {
                                "code": f'await call_tool("continuum_get_project_task_summary", {{"projectId": "{PROJECT_ID}"}})'
                            }
                        ),
                    }
                ]
            },
            {
                "content": "Dự án hiện có tổng cộng 6 task, trong đó 2 task đang quá hạn [R1]."
            },
        ]
    )
    plan = AskPlan(
        query="Dự án hiện có bao nhiêu task quá hạn?",
        messages=[
            {"role": "system", "content": "You are Continuum assistant."},
            {"role": "user", "content": "Dự án hiện có bao nhiêu task quá hạn?"},
        ],
        citations=[],
        source_ids=[],
        route_decision={
            "coarse_intent": "FACTUAL",
            "question_scope": "application",
            "memory_scope": "none",
            "intent_flags": {"needs_retrieval": False},
            "confidence": 0.95,
        },
    )
    agent = SimpleNamespace(id="a1", name="Test", persona={}, is_default=True)
    try:
        completed = None
        async for ev in generate_stream(
            _dummy_session_factory(),
            plan=plan,
            agent=agent,
            thread_id=None,
            engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
            llm=llm,  # type: ignore[arg-type]
            tool_registry=default_registry,
            knowledge_only=True,
            run_capability="cap-live-1",
            operational_catalog=catalog,
            operational_ipc=ipc,
            sandbox_runner=sandbox,
        ):
            if ev.type == EventType.RUN_COMPLETED.value:
                completed = ev.data["payload"]
        assert completed is not None
        assert completed["answer_status"] == "answered"
        assert completed["cognitive_tier"] == "tier1_fast_grounded"
        assert "[R1]" in completed["output"]
        assert any(c.get("ref") == "R1" and c.get("provenance") == "operational_live" for c in completed["citations"])
    finally:
        await sandbox.close()


async def test_operational_query_with_fabricated_number_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from sag_api.services import agent_service

    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))

    catalog = _load_catalog()
    ipc = AsyncMock()
    ipc.call_read.return_value = {"total": 6, "overdueCount": 2}
    sandbox = SandboxRunner(min_processes=1, max_processes=1, pre_warm=1)
    await sandbox.start()

    llm = _FakeLLM(
        [
            {
                "tool_calls": [
                    {
                        "id": "call_op_2",
                        "name": "execute_code",
                        "arguments": json.dumps(
                            {
                                "code": f'await call_tool("continuum_get_project_task_summary", {{"projectId": "{PROJECT_ID}"}})'
                            }
                        ),
                    }
                ]
            },
            # Hallucinated figure: claims 99 overdue tasks when tool returned 2!
            {"content": "Dự án hiện có 99 task quá hạn [R1]."},
        ]
    )
    plan = AskPlan(
        query="Dự án hiện có bao nhiêu task quá hạn?",
        messages=[
            {"role": "system", "content": "You are Continuum assistant."},
            {"role": "user", "content": "Dự án hiện có bao nhiêu task quá hạn?"},
        ],
        citations=[],
        source_ids=[],
        route_decision={
            "coarse_intent": "FACTUAL",
            "question_scope": "application",
            "memory_scope": "none",
            "intent_flags": {"needs_retrieval": False},
            "confidence": 0.95,
        },
    )
    agent = SimpleNamespace(id="a1", name="Test", persona={}, is_default=True)
    try:
        completed = None
        async for ev in generate_stream(
            _dummy_session_factory(),
            plan=plan,
            agent=agent,
            thread_id=None,
            engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
            llm=llm,  # type: ignore[arg-type]
            tool_registry=default_registry,
            knowledge_only=True,
            run_capability="cap-live-2",
            operational_catalog=catalog,
            operational_ipc=ipc,
            sandbox_runner=sandbox,
        ):
            if ev.type == EventType.RUN_COMPLETED.value:
                completed = ev.data["payload"]
        assert completed is not None
        assert completed["answer_status"] == "no_answer"
        assert "99" not in completed["output"]
    finally:
        await sandbox.close()


async def test_hybrid_doc_and_operational_answer_preserves_both_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sag_api.services import agent_service

    fake_source = SimpleNamespace(id="s1", name="Policy.md")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[fake_source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))

    catalog = _load_catalog()
    ipc = AsyncMock()
    ipc.call_read.return_value = {"total": 6, "overdueCount": 2}
    sandbox = SandboxRunner(min_processes=1, max_processes=1, pre_warm=1)
    await sandbox.start()

    llm = _FakeLLM(
        [
            {
                "tool_calls": [
                    {
                        "id": "call_op_3",
                        "name": "execute_code",
                        "arguments": json.dumps(
                            {
                                "code": f'await call_tool("continuum_get_project_task_summary", {{"projectId": "{PROJECT_ID}"}})'
                            }
                        ),
                    }
                ]
            },
            {
                "content": "Theo chính sách SLA, lỗi mức cao phải xử lý trong 24 giờ [1]. Hiện tại dự án có 2 task quá hạn trong tổng số 6 task [R1]."
            },
        ]
    )
    # Seed [1] citation (as if already retrieved from project documents)
    plan = AskPlan(
        query="Đối chiếu quy định SLA với số task quá hạn hiện tại.",
        messages=[
            {"role": "system", "content": "You are Continuum assistant."},
            {"role": "user", "content": "Đối chiếu quy định SLA với số task quá hạn hiện tại."},
        ],
        citations=[
            {
                "n": 1,
                "chunk_id": "chk-1",
                "source_id": "s1",
                "document_id": "doc-1",
                "document_version_id": "ver-1",
                "page_from": 1,
                "page_to": 1,
                "anchor": "p1-chk-1",
                "document_name": "SLA Policy",
                "snippet": "Theo chính sách SLA, lỗi mức cao phải xử lý trong 24 giờ.",
                "_verifier_content": "Theo chính sách SLA, lỗi mức cao phải xử lý trong 24 giờ.",
            }
        ],
        source_ids=[],
        route_decision={
            "coarse_intent": "FACTUAL",
            "question_scope": "project",
            "memory_scope": "project_documents",
            "intent_flags": {"needs_retrieval": True},
            "confidence": 0.95,
        },
    )
    agent = SimpleNamespace(id="a1", name="Test", persona={}, is_default=True)
    # Stub LLM critic to confirm supported for hybrid synthesis
    async def _critic_supported(messages, **kwargs):
        return json.dumps(
            {
                "verdict": "supported",
                "unsupported_claims": [],
                "missing_info": [],
                "suggested_action": "none",
                "reason": "Both doc [1] and live operational [R1] claims verified.",
            }
        )

    llm.complete = _critic_supported  # type: ignore[method-assign]
    try:
        completed = None
        async for ev in generate_stream(
            _dummy_session_factory(),
            plan=plan,
            agent=agent,
            thread_id=None,
            engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
            llm=llm,  # type: ignore[arg-type]
            tool_registry=default_registry,
            knowledge_only=True,
            run_capability="cap-live-3",
            operational_catalog=catalog,
            operational_ipc=ipc,
            sandbox_runner=sandbox,
        ):
            if ev.type == EventType.RUN_COMPLETED.value:
                completed = ev.data["payload"]
        assert completed is not None
        assert completed["answer_status"] == "answered"
        assert "[1]" in completed["output"] and "[R1]" in completed["output"]
        assert any(c.get("n") == 1 for c in completed["citations"])
        assert any(c.get("ref") == "R1" for c in completed["citations"])
    finally:
        await sandbox.close()


def test_operational_numeric_verifier_deoverfitted_percentages_and_zero_buckets() -> None:
    # 1. Vietnamese-named float variable in sandbox output (no English key-name dependency!)
    ev_vi = {"R1": '{"total": 114, "DONE": 74}\n{"ty_le_hoan_thanh": 64.9}'}
    ok_vi, bad_vi = verify_operational_numeric_claims(
        answer="Tỷ lệ hoàn thành đạt 64.9% (74/114 task) [R1].",
        operational_evidence_by_ref=ev_vi,
        check_all_sentences=True,
    )
    assert ok_vi is True and bad_vi == ()

    # 2. Exact rounded 1-decimal percentage derived from real corpus integers (74/114=64.9%, 35/114=30.7%, 5/114=4.4%)
    ev_summary = {
        "R1": '{"total": 114, "byStatus": [{"key": "DONE", "count": 74}, {"key": "TODO", "count": 35}, {"key": "IN_PROGRESS", "count": 5}]}'
    }
    ok_derived, bad_derived = verify_operational_numeric_claims(
        answer="### 1. Phân bố trạng thái\nHoàn thành 64.9% (74 task), TODO 30.7% (35 task), đang làm 4.4% (5 task), bị chặn 0 task [R1].",
        operational_evidence_by_ref=ev_summary,
        check_all_sentences=True,
    )
    assert ok_derived is True and bad_derived == ()

    # 3. Fabricated round percentages (50%, 80%, 6%) MUST STILL be strictly rejected!
    ok_fab_pct, bad_fab_pct = verify_operational_numeric_claims(
        answer="Dự án cần giảm 50% backlog để đạt 80% tiến độ [R1].",
        operational_evidence_by_ref=ev_summary,
        check_all_sentences=True,
    )
    assert ok_fab_pct is False
    assert "50%" in bad_fab_pct and "80%" in bad_fab_pct

    # 4. Legitimate "0" on empty list [] passes, while lying "0" on scalar {"total": 6, "overdueCount": 2} FAILS!
    ok_empty, bad_empty = verify_operational_numeric_claims(
        answer="Hiện có 0 task quá hạn [R1].",
        operational_evidence_by_ref={"R1": '{"items": []}'},
        check_all_sentences=True,
    )
    assert ok_empty is True and bad_empty == ()

    ok_lie_zero, bad_lie_zero = verify_operational_numeric_claims(
        answer="Hiện có 0 task quá hạn [R1].",
        operational_evidence_by_ref={"R1": '{"total": 6, "overdueCount": 2}'},
        check_all_sentences=True,
    )
    assert ok_lie_zero is False
    assert "0" in bad_lie_zero


def test_operational_evidence_corpus_includes_only_iso_date_from_fetched_at() -> None:
    """`fetched_date` grounds today's live UTC date without leaking seconds/microseconds."""
    from sag_api.services.agent_service import _format_operational_evidence_corpus

    rec = {
        "raw": {"items": [{"id": "t1", "status": "TODO"}]},
        "sandbox_output": {"open_count": 1},
        "fetched_at": "2026-12-03T03:20:47.987654+00:00",
    }
    corpus = _format_operational_evidence_corpus(rec)
    assert "fetched_date=2026-12-03" in corpus
    assert "47" not in corpus
    assert "987654" not in corpus

    # Today's live fetch date passes cleanly; stale/wrong date and timestamp seconds are rejected.
    ok_today, _ = verify_operational_numeric_claims(
        answer="Tính đến 2026-12-03, có 1 task đang mở [R1].",
        operational_evidence_by_ref={"R1": corpus},
        check_all_sentences=True,
    )
    assert ok_today is True

    ok_stale, bad_stale = verify_operational_numeric_claims(
        answer="Tính đến 2026-12-02, có 1 task đang mở [R1].",
        operational_evidence_by_ref={"R1": corpus},
        check_all_sentences=True,
    )
    assert ok_stale is False
    assert "02" in bad_stale

    ok_sec, bad_sec = verify_operational_numeric_claims(
        answer="Có 47 task đang mở [R1].",
        operational_evidence_by_ref={"R1": corpus},
        check_all_sentences=True,
    )
    assert ok_sec is False
    assert "47" in bad_sec
