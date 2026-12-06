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
        exec_step = next(
            (s for s in (completed.get("steps") or []) if s.get("kind") == "tool" and s.get("name") == "execute_code"),
            None,
        )
        assert exec_step is not None
        assert exec_step["count"] == 1
        assert "continuum_get_project_task_summary" in exec_step.get("details", {}).get("sub_tools", [])
        answer_step = next(
            (s for s in (completed.get("steps") or []) if s.get("kind") == "answer"),
            None,
        )
        assert answer_step is not None
        assert answer_step["count"] == 1
        assert answer_step["verification_status"] == "verified_operational_fast_pass"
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

    # 2. Exact rounded 1-decimal percentage derived from real corpus integers (74/114=64.9%, 35/114=30.7%, 5/114=4.4%).
    #    S04-016: non-empty "byStatus" MUST NOT rubber-stamp ungrounded "0" without an explicit 0 or empty container [].
    ev_summary = {
        "R1": '{"total": 114, "byStatus": [{"key": "DONE", "count": 74}, {"key": "TODO", "count": 35}, {"key": "IN_PROGRESS", "count": 5}]}'
    }
    ok_derived, bad_derived = verify_operational_numeric_claims(
        answer="### 1. Phân bố trạng thái\nHoàn thành 64.9% (74 task), TODO 30.7% (35 task), đang làm 4.4% (5 task) [R1].",
        operational_evidence_by_ref=ev_summary,
        check_all_sentences=True,
    )
    assert ok_derived is True and bad_derived == ()

    ok_ungrounded_zero, bad_ungrounded_zero = verify_operational_numeric_claims(
        answer="Bị chặn 0 task [R1].",
        operational_evidence_by_ref=ev_summary,
        check_all_sentences=True,
    )
    assert ok_ungrounded_zero is False and "0" in bad_ungrounded_zero

    ev_summary_with_zero = {
        "R1": '{"total": 114, "blocked": 0, "byStatus": [{"key": "DONE", "count": 74}, {"key": "TODO", "count": 35}, {"key": "IN_PROGRESS", "count": 5}]}'
    }
    ok_explicit_zero, bad_explicit_zero = verify_operational_numeric_claims(
        answer="### 1. Phân bố trạng thái\nHoàn thành 64.9% (74 task), TODO 30.7% (35 task), đang làm 4.4% (5 task), bị chặn 0 task [R1].",
        operational_evidence_by_ref=ev_summary_with_zero,
        check_all_sentences=True,
    )
    assert ok_explicit_zero is True and bad_explicit_zero == ()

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

    # 5. Small-denominator exact percentages (2/3=66.7%/67%, 1/3=33.3%/33%, 0/3=0% with explicit done=0) AND exact ISO
    #    date calendar-day differences (2026-12-06 - 2026-11-15 = 21 days, 2026-12-06 - 2026-11-22 = 14 days)
    #    must pass cleanly without hardcoded b>=5 caps, while fabricated days (25) & pcts (80%) still fail!
    ev_small = {
        "R1": (
            'fetched_date=2026-12-06\n'
            '{"total": 3, "overdue": 2, "unassignedOpen": 1, "done": 0, '
            '"byStatus": [{"key": "IN_PROGRESS", "count": 1}, {"key": "TODO", "count": 2}]}'
        ),
        "R2": (
            '{"items": ['
            '{"key": "DATN-KI8-1", "dueDate": "2026-11-15T00:00:00.000Z"}, '
            '{"key": "DATN-KI8-2", "dueDate": "2026-11-22T00:00:00.000Z"}'
            "]}"
        ),
    }
    good_small_answer = (
        "### 1. Tổng quan tiến độ\n"
        "- Tỷ lệ quá hạn: 66.7% (2/3 task, làm tròn 67%), đang làm 33.3% (1/3, khoảng 33%), hoàn thành 0% [R1].\n"
        "### 2. Chi tiết quá hạn\n"
        "- DATN-KI8-1 hạn 2026-11-15 (quá hạn 21 ngày so với 2026-12-06) [R2].\n"
        "- DATN-KI8-2 hạn 2026-11-22 (quá hạn 14 ngày) [R2]."
    )
    ok_small, bad_small = verify_operational_numeric_claims(
        answer=good_small_answer,
        operational_evidence_by_ref=ev_small,
        check_all_sentences=True,
    )
    assert ok_small is True and bad_small == ()
    pre_small = run_deterministic_pre_audit(
        answer=good_small_answer,
        evidence_by_n={},
        session_evidence_by_ref={},
        operational_evidence_by_ref=ev_small,
    )
    assert pre_small.suspect_numbers == ()

    bad_small_answer = "DATN-KI8-1 quá hạn 25 ngày và tỷ lệ đạt 80% [R1, R2]."
    ok_bad_small, bad_small_tokens = verify_operational_numeric_claims(
        answer=bad_small_answer,
        operational_evidence_by_ref=ev_small,
        check_all_sentences=True,
    )
    assert ok_bad_small is False
    assert "25" in bad_small_tokens and "80%" in bad_small_tokens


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


def test_operational_numeric_checks_exclude_user_question_figures() -> None:
    """PR #97 P2: leading question 'Are there 80 overdue tasks?' must NOT validate fabricated '80'."""
    ev = {"R1": '{"overdue": 3}'}
    question = "Are there 80 overdue tasks?"
    bad_answer = "There are 80 overdue tasks [R1]."

    ok_op, bad_nums = verify_operational_numeric_claims(
        answer=bad_answer,
        operational_evidence_by_ref=ev,
        query=question,
        check_all_sentences=True,
    )
    assert ok_op is False
    assert "80" in bad_nums

    pre = run_deterministic_pre_audit(
        answer=bad_answer,
        evidence_by_n={},
        session_evidence_by_ref={},
        operational_evidence_by_ref=ev,
        query=question,
    )
    assert "80" in pre.suspect_numbers

    # Real tool count (3) passes both checks cleanly.
    good_answer = "There are 3 overdue tasks [R1]."
    ok_good, bad_good = verify_operational_numeric_claims(
        answer=good_answer,
        operational_evidence_by_ref=ev,
        query=question,
        check_all_sentences=True,
    )
    assert ok_good is True and bad_good == ()
    pre_good = run_deterministic_pre_audit(
        answer=good_answer,
        evidence_by_n={},
        session_evidence_by_ref={},
        operational_evidence_by_ref=ev,
        query=question,
    )
    assert pre_good.suspect_numbers == ()


@pytest.mark.asyncio
async def test_operational_history_rechecks_contributing_project_access() -> None:
    """PR #97 P1: revoking access to a project hides operational answers & summaries in all-projects history."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from sag_api.core.principal_assertion import VerifiedPrincipal
    from sag_api.enums import MessageRole, MessageStatus
    from sag_api.services.agent_domain import filter_messages_for_scope

    proj_a = "660000000000000000000001"
    proj_b = "660000000000000000000002"
    msg_a = SimpleNamespace(
        id="m-a",
        thread_id="t-all",
        reply_to_message_id=None,
        regenerated_from_message_id=None,
        created_at=None,
        role=MessageRole.ASSISTANT,
        content="Project A has 12 overdue tasks [R1].",
        citations=[
            {
                "ref": "R1",
                "provenance": "operational_live",
                "tool": "continuum_get_project_task_summary",
                "project_ids": [proj_a],
                "operational_scope": "project",
            }
        ],
        attachments=[],
        steps=[
            {
                "kind": "tool",
                "name": "execute_code",
                "details": {
                    "scope": "operational",
                    "project_ids": [proj_a],
                    "output_preview": '{"overdue": 12}',
                },
            }
        ],
        status=MessageStatus.OK,
        error=None,
    )
    msg_b = SimpleNamespace(
        id="m-b",
        thread_id="t-all",
        reply_to_message_id=None,
        regenerated_from_message_id=None,
        created_at=None,
        role=MessageRole.ASSISTANT,
        content="Project B has 4 tasks [R1].",
        citations=[
            {
                "ref": "R1",
                "provenance": "operational_live",
                "tool": "continuum_get_project_task_summary",
                "project_ids": [proj_b],
                "operational_scope": "project",
            }
        ],
        attachments=[],
        steps=[
            {
                "kind": "tool",
                "name": "execute_code",
                "details": {
                    "scope": "operational",
                    "project_ids": [proj_b],
                    "output_preview": '{"total": 4}',
                },
            }
        ],
        status=MessageStatus.OK,
        error=None,
    )
    msg_unattributed = SimpleNamespace(
        id="m-unattr",
        thread_id="t-all",
        reply_to_message_id=None,
        regenerated_from_message_id=None,
        created_at=None,
        role=MessageRole.ASSISTANT,
        content="Legacy unattributed operational answer [R1].",
        citations=[{"ref": "R1", "provenance": "operational_live", "tool": "continuum_list_tasks"}],
        attachments=[],
        steps=[],
        status=MessageStatus.OK,
        error=None,
    )

    principal_only_b = VerifiedPrincipal(
        subject="u1",
        organization_id="660000000000000000000099",
        allowed_project_ids=frozenset({proj_b}),
        issuer="continuum-be-bff",
        key_id="k1",
        token_id="tok1",
        issued_at=1,
        expires_at=9999999999,
        tenant_id="660000000000000000000099",
        allowed_partition_ids=frozenset({proj_b}),
        conversation_scope="all",
    )

    filtered = await filter_messages_for_scope(
        AsyncMock(),
        [msg_a, msg_b, msg_unattributed],  # type: ignore[list-item]
        principal=principal_only_b,
    )
    # Revoked Project A answer + its operational summary steps MUST be hidden.
    assert "hidden" in filtered[0].content.lower()
    assert filtered[0].citations == []
    assert filtered[0].steps == []
    # Still-accessible Project B answer remains visible.
    assert "Project B has 4 tasks [R1]." in filtered[1].content
    # Unattributed [R1] fails closed.
    assert "hidden" in filtered[2].content.lower()


@pytest.mark.asyncio
async def test_regeneration_disables_writes_and_reuses_original_receipt() -> None:
    """PR #97 P1: 'Try again' MUST be read-only (blocks writes & proposal decisions, rewrites from receipt)."""
    from sag_api.services.proposal_confirmation import resolve_pending_proposal_turn
    from sag_api.tools.base import ToolContext
    from sag_api.tools.codemode import ExecuteCodeTool
    from sag_api.tools.operational_catalog import OperationalCatalog
    from sag_api.tools.sandbox import SandboxRunner

    catalog = OperationalCatalog.from_payload(
        {
            "hash": "regen-test",
            "tools": [
                {
                    "name": "continuum_create_task",
                    "summary": "Create task",
                    "description": "Create a task",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "projectId": {"type": "string"},
                            "title": {"type": "string"},
                        },
                        "required": ["projectId", "title"],
                    },
                    "read_only": False,
                    "destructive": False,
                    "write_policy": "safe_write",
                    "required_scope": "READ_WRITE",
                    "output_hint": "{id, key, title}",
                }
            ],
        }
    )

    class _RecordingIpc:
        def __init__(self) -> None:
            self.created = 0
            self.committed = 0
            self.cancelled: list[str] = []

        async def preflight_writes(self, **_kwargs):
            self.created += 1
            return {"ok": True, "items": []}

        async def create_proposal(self, **_kwargs):
            self.created += 1
            return {"proposal_id": "prop_dup", "expires_at": "2099-01-01T00:00:00Z"}

        async def commit_proposal(self, **_kwargs):
            self.committed += 1
            return {"proposal_id": "prop_dup", "already_committed": False, "results": []}

        async def cancel_proposal(self, *, proposal_id: str, **_kwargs):
            self.cancelled.append(proposal_id)
            return {"proposal_id": proposal_id, "already_cancelled": False}

    ipc = _RecordingIpc()
    sandbox = SandboxRunner(min_processes=1, max_processes=1)
    try:
        tool = ExecuteCodeTool(catalog=catalog, ipc_client=ipc, sandbox_runner=sandbox)  # type: ignore[arg-type]
        ctx = ToolContext(
            engine_manager=None,  # type: ignore[arg-type]
            run_capability="cap-regen",
            thread_id="t1",
            user_query="Create a task Fix login",
            operational_project_id="660000000000000000000001",
            allow_operational_writes=False,
        )
        res = await tool.invoke(
            {
                "code": 'await call_tool("continuum_create_task", {"projectId": "660000000000000000000001", "title": "Fix login"})'
            },
            ctx,
        )
        parsed = json.loads(res.content)
        assert parsed["status"] != "ok"
        assert ipc.created == 0
        assert ipc.committed == 0

        # Also verify spoken cancel invalidates proposal via IPC cancel_proposal!
        cancel_dec = await resolve_pending_proposal_turn(
            user_query="hủy bỏ",
            pending={"proposal_id": "prop_cancel_1", "summary": "create task"},
            cap="cap-cancel",
            ipc_client=ipc,  # type: ignore[arg-type]
        )
        assert cancel_dec.action == "cancelled"
        assert ipc.cancelled == ["prop_cancel_1"]

        # End-to-end generate_stream regeneration ("Try again"): must NOT commit pending proposals
        # or execute writes, and must regenerate strictly from prior_operational_receipt [R1].
        plan = AskPlan(
            query="Create a task Fix login",
            messages=[
                {"role": "system", "content": "You are Continuum AI."},
                {"role": "user", "content": "Create a task Fix login"},
            ],
            user_message_id="u-1",
            regenerated_from_message_id="a-1",
            read_only_regeneration=True,
            pending_proposal={"proposal_id": "prop_should_not_commit", "summary": "pending"},
            prior_operational_receipt={
                "kind": "operational_write_receipt",
                "writes": [
                    {
                        "proposal_id": "prop_orig",
                        "write": {
                            "name": "continuum_create_task",
                            "args": {"projectId": "660000000000000000000001", "title": "Fix login"},
                        },
                        "result": {"ok": True, "key": "BE-99"},
                    }
                ],
                "project_ids": ["660000000000000000000001"],
                "operational_scope": "project",
            },
            route_decision={
                "coarse_intent": "APPLICATION",
                "question_scope": "application",
                "confidence": 0.99,
                "intent_flags": {"needs_retrieval": False},
            },
        )
        llm = _FakeLLM(
            [
                {
                    "content": "Task BE-99 was already created in the original turn [R1].",
                }
            ]
        )
        completed = None
        async for ev in generate_stream(
            _dummy_session_factory(),
            plan=plan,
            agent=SimpleNamespace(id="ag1", name="Test", persona={}, mcp_server_ids=[]),
            thread_id=None,
            engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
            llm=llm,  # type: ignore[arg-type]
            tool_registry=SimpleNamespace(has=lambda _n: False),  # type: ignore[arg-type]
            knowledge_only=True,
            run_capability="cap-regen",
            operational_catalog=catalog,
            operational_ipc=ipc,
            sandbox_runner=sandbox,
            allow_operational_writes=False,
        ):
            if ev.type == EventType.RUN_COMPLETED.value:
                completed = ev.data["payload"]

        assert completed is not None
        assert completed["answer_status"] == "answered"
        assert "BE-99" in completed["output"] and "[R1]" in completed["output"]
        assert ipc.created == 0
        assert ipc.committed == 0
        assert len(llm.calls) == 1
        assert len(llm.calls[0]["request"].tools) == 0
    finally:
        await sandbox.close()


@pytest.mark.asyncio
async def test_unified_planes_cross_plane_pivot_and_zero_llm_hybrid_fast_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cognitive Agent Loop:
    1) Mounts BOTH `search_context` and `execute_code` even when `question_scope == 'application'`,
       and escalates to Gear 2 (`enable_thinking=True`) if Turn 1 `search_context` returns empty before Turn 2 pivots to `execute_code`.
    2) Clean hybrid `[1] + [R1]` answers pass deterministic `verified_hybrid_fast_pass` in 0ms without calling LLM critic!
    """
    from sag_api.sag.dto import SearchOutcome
    from sag_api.services import agent_service, search_unit_retrieval_service

    fake_source = SimpleNamespace(id="s1", name="Docs", sag_source_config_id="cfg-1")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[fake_source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        search_unit_retrieval_service,
        "retrieve_search_unit_sections",
        AsyncMock(return_value=SearchOutcome(query="dự án", sections=[], stats={})),
    )

    catalog = _load_catalog()
    ipc = AsyncMock()
    ipc.call_read.return_value = {"total": 3, "overdueCount": 2}
    sandbox = SandboxRunner(min_processes=1, max_processes=1, pre_warm=1)
    await sandbox.start()

    # Scenario A: Turn 1 tries search_context (returns empty) -> Turn 2 pivots to execute_code -> Turn 3 synthesizes [R1]
    pivot_llm = _FakeLLM(
        [
            {
                "tool_calls": [
                    {
                        "id": "call_kb_empty",
                        "name": "search_context",
                        "arguments": json.dumps({"query": "tiến độ dự án kỳ 8"}),
                    }
                ]
            },
            {
                "tool_calls": [
                    {
                        "id": "call_op_pivot",
                        "name": "execute_code",
                        "arguments": json.dumps(
                            {
                                "code": f'await call_tool("continuum_get_project_task_summary", {{"projectId": "{PROJECT_ID}"}})'
                            }
                        ),
                    }
                ]
            },
            {"content": "Dự án hiện có 3 đầu việc, trong đó 2 việc đang quá hạn [R1]."},
        ]
    )
    plan_pivot = AskPlan(
        query="Kiểm tra giúp các công việc quá hạn hiện tại.",
        messages=[
            {"role": "system", "content": "You are Continuum assistant."},
            {"role": "user", "content": "Kiểm tra giúp các công việc quá hạn hiện tại."},
        ],
        citations=[],
        source_ids=[],
        route_decision={
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "application",
            "memory_scope": "none",
            "intent_flags": {"needs_retrieval": True},
            "confidence": 0.91,
        },
    )
    agent = SimpleNamespace(id="a1", name="Test", persona={}, is_default=True)
    try:
        completed_a = None
        async for ev in generate_stream(
            _dummy_session_factory(),
            plan=plan_pivot,
            agent=agent,
            thread_id=None,
            engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
            llm=pivot_llm,  # type: ignore[arg-type]
            tool_registry=default_registry,
            knowledge_only=True,
            principal=SimpleNamespace(
                subject="u1",
                organization_id="660000000000000000000099",
                allowed_project_ids=frozenset({PROJECT_ID}),
                allowed_partition_ids=frozenset({PROJECT_ID}),
            ),  # type: ignore[arg-type]
            run_capability="cap-pivot-1",
            operational_catalog=catalog,
            operational_ipc=ipc,
            sandbox_runner=sandbox,
        ):
            if ev.type == EventType.RUN_COMPLETED.value:
                completed_a = ev.data["payload"]

        assert completed_a is not None
        # Both planes mounted simultaneously even under question_scope="application"!
        turn1_tool_names = {t["function"]["name"] for t in pivot_llm.calls[0]["request"].tools}
        assert "search_context" in turn1_tool_names
        assert "execute_code" in turn1_tool_names
        assert pivot_llm.calls[0]["request"].tool_choice == "required"
        # Turn 2 escalated to Gear 2 thinking after empty search_context!
        assert pivot_llm.calls[1]["request"].metadata.get("enable_thinking") is True
        assert completed_a["answer_status"] == "answered"
        assert "[R1]" in completed_a["output"]

        # Scenario B: Clean Hybrid [1] + [R1] fast-passes in 0ms with ZERO calls to llm.complete!
        critic_calls = 0

        async def _should_not_call_critic(*_a, **_kw):
            nonlocal critic_calls
            critic_calls += 1
            raise AssertionError("Hybrid deterministic fast-pass should not invoke slow LLM critic!")

        hybrid_llm = _FakeLLM(
            [
                {
                    "tool_calls": [
                        {
                            "id": "call_op_hyb",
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
                    "content": "Theo chính sách SLA, lỗi mức cao phải xử lý trong 24 giờ [1]. Hiện tại dự án có 2 task quá hạn trên tổng số 3 task [R1]."
                },
            ]
        )
        hybrid_llm.complete = _should_not_call_critic  # type: ignore[method-assign]
        plan_hyb = AskPlan(
            query="Đối chiếu SLA với số task quá hạn hiện tại.",
            messages=[
                {"role": "system", "content": "You are Continuum assistant."},
                {"role": "user", "content": "Đối chiếu SLA với số task quá hạn hiện tại."},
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
        completed_b = None
        async for ev in generate_stream(
            _dummy_session_factory(),
            plan=plan_hyb,
            agent=agent,
            thread_id=None,
            engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
            llm=hybrid_llm,  # type: ignore[arg-type]
            tool_registry=default_registry,
            knowledge_only=True,
            run_capability="cap-hyb-fast",
            operational_catalog=catalog,
            operational_ipc=ipc,
            sandbox_runner=sandbox,
        ):
            if ev.type == EventType.RUN_COMPLETED.value:
                completed_b = ev.data["payload"]

        assert completed_b is not None
        assert completed_b["answer_status"] == "answered"
        assert critic_calls == 0
        assert "[1]" in completed_b["output"] and "[R1]" in completed_b["output"]
    finally:
        await sandbox.close()

