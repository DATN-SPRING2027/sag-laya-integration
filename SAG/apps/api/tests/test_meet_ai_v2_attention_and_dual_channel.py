"""Unit tests for Meet AI v2: MeetingAttentionBrain + Cortex v2 Dual-Channel (<spoken>/<visual>)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from sag_api.cortex.ledger import EvidenceLedger
from sag_api.cortex.meeting_attention import (
    DialogueTurnContext,
    MeetingAttentionInput,
    evaluate_meeting_turn,
)
from sag_api.cortex.reasoner import (
    DualChannelStreamParser,
    reason_and_compose,
    verify_spoken_sentence_safety,
)
from sag_api.cortex.state import (
    AnswerContract,
    AnswerSlot,
    CognitiveState,
    Plane,
    QuestionFrame,
    SlotStatus,
)


class _StubAttentionLLM:
    def __init__(self, response: str | Exception, delay_s: float = 0.0) -> None:
        self.response = response
        self.delay_s = delay_s
        self.calls: list[Any] = []

    async def complete_with_options(self, messages: Any, **kwargs: Any) -> str:
        self.calls.append((messages, kwargs))
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class _StubDualStreamLLM:
    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks

    async def stream_complete(self, messages: Any, **kwargs: Any):
        del messages, kwargs
        for ch in self.chunks:
            await asyncio.sleep(0)
            yield ch


@pytest.mark.asyncio
async def test_attention_stage0_presence_modes_zero_llm_calls() -> None:
    llm = _StubAttentionLLM('{"action":"ADDRESS_AI","confidence":0.99}')

    # 1. SILENT_SCRIBE never speaks aloud
    res_silent = await evaluate_meeting_turn(
        llm,
        MeetingAttentionInput(
            presence_mode="SILENT_SCRIBE",
            speaker_id="6ad88b6fed7cd148fcd0e616",
            speaker_name="Thắng",
            current_utterance="Javis kiểm tra task giúp anh",
        ),
    )
    assert res_silent.action == "HUMAN_TO_HUMAN"
    assert res_silent.reason == "silent_scribe_mode"
    assert len(llm.calls) == 0

    # 2. Explicit Push-to-Talk triggers ADDRESS_AI immediately at 0ms
    res_ptt = await evaluate_meeting_turn(
        llm,
        MeetingAttentionInput(
            presence_mode="PUSH_TO_TALK",
            speaker_id="6ad88b6fed7cd148fcd0e616",
            speaker_name="Thắng",
            pending_buffer="Kiểm tra giúp anh",
            current_utterance="tiến độ sprint 8",
            is_push_to_talk=True,
        ),
    )
    assert res_ptt.action == "ADDRESS_AI"
    assert res_ptt.confidence == 1.0
    assert res_ptt.resolved_query == "Kiểm tra giúp anh tiến độ sprint 8"
    assert len(llm.calls) == 0

    # 3. PUSH_TO_TALK room mode stays silent on ambient open-mic speech
    res_ambient = await evaluate_meeting_turn(
        llm,
        MeetingAttentionInput(
            presence_mode="PUSH_TO_TALK",
            speaker_id="6ad88b6fed7cd148fcd0e616",
            speaker_name="Thắng",
            current_utterance="Javis ơi kiểm tra giúp anh",
            is_push_to_talk=False,
        ),
    )
    assert res_ambient.action == "HUMAN_TO_HUMAN"
    assert len(llm.calls) == 0


@pytest.mark.asyncio
async def test_attention_fail_closed_thresholds_and_anti_hijack_invariants() -> None:
    # 1. Below confidence threshold (0.68 < 0.72) -> fail-closed HUMAN_TO_HUMAN
    low_llm = _StubAttentionLLM(
        json.dumps(
            {
                "action": "ADDRESS_AI",
                "confidence": 0.68,
                "resolved_query": "Kiểm tra task",
                "speech_mode": "brief",
                "reason": "ambiguous",
            }
        )
    )
    res_low = await evaluate_meeting_turn(
        low_llm,
        MeetingAttentionInput(
            presence_mode="ACTIVE_COHOST",
            speaker_id="6ad88b6fed7cd148fcd0e616",
            speaker_name="An",
            current_utterance="Chắc lát nữa kiểm tra task xem sao",
        ),
    )
    assert res_low.action == "HUMAN_TO_HUMAN"
    assert "below_confidence_threshold" in res_low.reason

    # 2. Anti-Hijack: Speaker B tries to CONFIRM_PROPOSAL owned by Speaker A -> blocked!
    hijack_llm = _StubAttentionLLM(
        json.dumps({"action": "CONFIRM_PROPOSAL", "confidence": 0.96, "reason": "said dong y"})
    )
    res_hijack = await evaluate_meeting_turn(
        hijack_llm,
        MeetingAttentionInput(
            speaker_id="6ad88b6fed7cd148fcd0e617",  # Speaker B
            speaker_name="Minh",
            has_pending_proposal=True,
            proposal_owner_id="6ad88b6fed7cd148fcd0e616",  # Speaker A!
            proposal_owner_name="An",
            current_utterance="Ừ đồng ý tạo đi",
        ),
    )
    assert res_hijack.action == "HUMAN_TO_HUMAN"
    assert res_hijack.reason == "proposal_owner_mismatch_anti_hijack"

    # 3. Same owner confirming -> allowed!
    res_owner = await evaluate_meeting_turn(
        hijack_llm,
        MeetingAttentionInput(
            speaker_id="6ad88b6fed7cd148fcd0e616",
            speaker_name="An",
            has_pending_proposal=True,
            proposal_owner_id="6ad88b6fed7cd148fcd0e616",
            current_utterance="Đồng ý xác nhận tạo đi",
        ),
    )
    assert res_owner.action == "CONFIRM_PROPOSAL"

    # 4. RESUME_AI rejected when ai_state != INTERRUPTED
    resume_llm = _StubAttentionLLM(json.dumps({"action": "RESUME_AI", "confidence": 0.94}))
    res_no_resume = await evaluate_meeting_turn(
        resume_llm,
        MeetingAttentionInput(
            ai_state="IDLE",
            speaker_id="6ad88b6fed7cd148fcd0e616",
            current_utterance="Ừ nói tiếp đi",
        ),
    )
    assert res_no_resume.action == "HUMAN_TO_HUMAN"
    res_ok_resume = await evaluate_meeting_turn(
        resume_llm,
        MeetingAttentionInput(
            ai_state="INTERRUPTED",
            speaker_id="6ad88b6fed7cd148fcd0e616",
            current_utterance="Ừ nói tiếp đi",
        ),
    )
    assert res_ok_resume.action == "RESUME_AI"

    # 5. Timeout fails closed cleanly with degraded=True
    slow_llm = _StubAttentionLLM('{"action":"ADDRESS_AI","confidence":0.95}', delay_s=0.4)
    res_timeout = await evaluate_meeting_turn(
        slow_llm,
        MeetingAttentionInput(
            speaker_id="6ad88b6fed7cd148fcd0e616",
            current_utterance="Javis kiểm tra giúp anh",
            recent_dialogue=[
                DialogueTurnContext(
                    speaker_name="Thắng",
                    text="https://example.test/kms-spec",
                    source="chat",
                )
            ],
        ),
        timeout_seconds=0.05,
    )
    assert res_timeout.action == "HUMAN_TO_HUMAN"
    assert res_timeout.degraded is True


def test_dual_channel_stream_parser_splits_spoken_and_visual_across_tiny_chunks() -> None:
    emitted_spoken: list[tuple[str, int]] = []
    emitted_visual: list[str] = []
    visual_started_when_spoken_0_emitted: list[bool] = []

    def on_spoken(sent: str, idx: int) -> None:
        emitted_spoken.append((sent, idx))
        visual_started_when_spoken_0_emitted.append(len(emitted_visual) > 0)

    parser = DualChannelStreamParser(
        speech_mode="brief",
        on_spoken_sentence=on_spoken,
        on_visual_delta=emitted_visual.append,
    )

    full = (
        "<think>internal reasoning</think>\n"
        "<spoken>Hiện dự án có bốn công việc đang mở [R1]. Hai việc ưu tiên cao chưa có người nhận.</spoken>\n"
        "<visual>### Danh sách công việc\n| Mã | Trạng thái |\n| DATN-KI8-1 | TODO [R1] |</visual>"
    )
    # Feed adversarial 3-character chunks so every XML tag splits across boundaries
    for i in range(0, len(full), 3):
        parser.feed(full[i : i + 3])
    spoken, visual = parser.finish()

    assert parser.used_dual_tags is True
    assert len(emitted_spoken) == 2
    assert emitted_spoken[0] == ("Hiện dự án có bốn công việc đang mở.", 0)
    assert emitted_spoken[1] == ("Hai việc ưu tiên cao chưa có người nhận.", 1)
    # Spoken sentences emitted BEFORE visual block even started!
    assert visual_started_when_spoken_0_emitted == [False, False]
    assert "[R1]" not in spoken
    assert "<spoken>" not in spoken
    assert "<visual>" not in visual
    assert "### Danh sách công việc" in visual
    assert "DATN-KI8-1" in visual
    assert "internal reasoning" not in spoken
    assert "internal reasoning" not in visual


def test_dual_channel_visual_only_and_wave35_voice_grounding_gate() -> None:
    spoken_calls: list[str] = []
    parser = DualChannelStreamParser(
        speech_mode="visual_only",
        on_spoken_sentence=lambda s, _: spoken_calls.append(s),
    )
    parser.feed("<spoken>Không được phát câu này.</spoken><visual>Bảng chi tiết [1].</visual>")
    spoken, visual = parser.finish()
    assert spoken == ""
    assert spoken_calls == []
    assert "Bảng chi tiết [1]." in visual

    # Wave 3.5 grounding gate blocks CJK leaks and hallucinated operational numbers
    op_ev = {"R1": {"summary": "total=4, high_priority=2, done=1"}}
    assert verify_spoken_sentence_safety("Dự án có 4 công việc và 2 việc ưu tiên cao.", operational_evidence=op_ev) is True
    assert verify_spoken_sentence_safety("Dự án có 99 công việc quá hạn.", operational_evidence=op_ev) is False
    assert verify_spoken_sentence_safety("Dự án có 中文 công việc.", operational_evidence=op_ev) is False


@pytest.mark.asyncio
async def test_reason_and_compose_meeting_voice_streams_spoken_sentences_live() -> None:
    frame = QuestionFrame(
        original_query="Tình hình công việc dự án hiện tại thế nào?",
        standalone_query="Tình hình công việc dự án hiện tại thế nào?",
        planes=[Plane.OPS],
        contract=AnswerContract(
            shape="fact_answer",
            slots=[AnswerSlot(id="s1", question="Tình hình task", plane=Plane.OPS, status=SlotStatus.COVERED, coverage=1.0)],
        ),
    )
    state = CognitiveState(
        run_id="meet-run-1",
        channel_profile="meeting_voice",
        speech_mode="brief",
        frame=frame,
    )
    ledger = EvidenceLedger()
    ledger.add_operational_evidence(
        {"R1": {"tool": "continuum_list_tasks", "summary": "total=4 tasks, 2 high priority tasks unassigned."}},
        slot_ids=["s1"],
        probe_id="probe_ops_1",
    )

    llm = _StubDualStreamLLM(
        [
            "<spo",
            "ken>Hiện dự án có 4 công việc, trong đó 2 việc ưu tiên cao chưa có người nhận. ",
            "Mình đã hiển thị bảng chi tiết trên màn hình.</spoken>\n<vis",
            "ual>### Tổng quan task\n- Tổng: **4** [R1]\n- Ưu tiên cao chưa gán: **2** [R1]</visual>",
        ]
    )
    spoken_events: list[tuple[str, int]] = []
    visual_deltas: list[str] = []

    claims, answer_md, streamed = await reason_and_compose(
        llm,
        state,
        ledger,
        on_token_delta=visual_deltas.append,
        on_spoken_sentence=lambda s, i: spoken_events.append((s, i)),
        operational_evidence={"R1": {"summary": "total=4, high_priority=2"}},
    )

    assert streamed is True
    assert len(spoken_events) == 2
    assert "4 công việc" in state.spoken_script
    assert "[R1]" not in state.spoken_script
    assert "### Tổng quan task" in answer_md
    assert "[R1]" in answer_md
    assert len(claims) >= 1


@pytest.mark.asyncio
async def test_cortex_controller_clarification_skips_rag_and_streams_spoken_question() -> None:
    """When needs_clarification=True, Cortex must skip RAG search and stream a clarifying question."""
    from types import SimpleNamespace

    from sag_api.cortex.controller import CortexController
    from sag_api.tools.base import ToolContext

    llm = _StubDualStreamLLM(
        [
            "<spoken>Bạn muốn mình cập nhật hạn hoàn thành cho công việc nào cụ thể vậy?</spoken>\n"
            "<visual>Bạn muốn cập nhật hạn hoàn thành cho công việc nào cụ thể?</visual>"
        ]
    )
    host_ctx = ToolContext(
        engine_manager=SimpleNamespace(),
        sources=[],
        principal=None,
        persona={},
        agent=SimpleNamespace(id="a1", name="Javis"),
        channel_profile="meeting_voice",
    )
    events: list[dict] = []
    controller = CortexController(
        llm=llm,
        host_context=host_ctx,
        on_event=events.append,
        use_llm_frame=False,
        use_llm_assess=False,
    )
    res = await controller.run(
        query="Cập nhật lại cái đó sang tuần sau đi",
        channel_profile="meeting_voice",
        speech_mode="brief",
        needs_clarification=True,
        empty_response="Mình chưa tìm thấy dữ liệu.",
    )
    assert res.answer_status == "answered"
    assert "công việc nào" in res.answer
    assert "công việc nào" in res.spoken_script
    assert any(ev.get("event") == "cortex.spoken_sentence" for ev in events)


@pytest.mark.asyncio
async def test_cortex_controller_staged_proposal_does_not_abort_as_empty_evidence() -> None:
    """When delegate_react stages host_context.pending_proposal with 0 read records, Cortex must present it cleanly."""
    from types import SimpleNamespace

    from sag_api.cortex.controller import CortexController
    from sag_api.cortex.probes import ProbeAPI, ProbeResult
    from sag_api.cortex.state import ProbeKind
    from sag_api.tools.base import ToolContext

    llm = _StubDualStreamLLM(
        [
            "<spoken>Mình đã soạn sẵn đề xuất tạo task kiểm thử VieNeu mức ưu tiên cao, bạn bấm xác nhận trên màn hình nhé.</spoken>\n"
            "<visual>Đã tạo đề xuất nháp tạo task **Kiểm thử VieNeu** (ưu tiên `HIGH`). Vui lòng xác nhận để thực thi.</visual>"
        ]
    )
    host_ctx = ToolContext(
        engine_manager=SimpleNamespace(),
        sources=[],
        principal=None,
        persona={},
        agent=SimpleNamespace(id="a1", name="Javis"),
        channel_profile="meeting_voice",
    )

    async def _fake_delegate(**_kwargs) -> ProbeResult:
        host_ctx.pending_proposal_id = "prop-123"
        host_ctx.pending_proposal = {
            "proposal_id": "prop-123",
            "summary": "Tạo task Kiểm thử VieNeu (HIGH)",
            "expires_at": "2026-12-20T07:00:00Z",
            "writes": [{"name": "continuum_create_task", "args": {"title": "Kiểm thử VieNeu", "priority": "HIGH"}}],
            "preflight": [],
            "project_ids": ["6ad5ce7f4e98d4b07f5fc201"],
            "operational_scope": "project",
        }
        return ProbeResult(
            kind=ProbeKind.DELEGATE_REACT,
            operational_records={},
            stats={"record_count": 0, "has_pending_proposal": True},
        )

    probe_api = ProbeAPI(host_context=host_ctx, delegate_react_fn=_fake_delegate)
    events: list[dict] = []
    controller = CortexController(
        llm=llm,
        host_context=host_ctx,
        probe_api=probe_api,
        on_event=events.append,
        use_llm_frame=False,
        use_llm_assess=False,
    )
    res = await controller.run(
        query="Tạo giúp anh 1 task mới tên Kiểm thử VieNeu ưu tiên HIGH",
        channel_profile="meeting_voice",
        speech_mode="brief",
        operational_available=True,
        empty_response="Mình chưa tìm thấy dữ liệu.",
    )
    assert res.answer_status == "answered"
    assert "xác nhận" in res.answer.lower()
    assert "xác nhận" in res.spoken_script.lower()
    assert any(ev.get("event") == "cortex.spoken_sentence" for ev in events)


def test_meeting_fast_router_handles_greeting_and_capability_without_false_positives() -> None:
    """Natural greeting/capability asks route as CHAT; greetings + project/task asks stay KNOWLEDGE."""
    from sag_api.api.v1.meeting_javis import _fast_meeting_route_decision

    chat_1 = _fast_meeting_route_decision(
        "Chào Javis, hôm nay bạn giúp được gì cho buổi họp nhóm này?",
        has_session_context=False,
    )
    assert chat_1["coarse_intent"] == "CHAT"
    assert chat_1["is_chitchat"] is True

    chat_2 = _fast_meeting_route_decision(
        "Cảm ơn Javis nhiều nhé, giải thích dễ hiểu quá!",
        has_session_context=False,
    )
    assert chat_2["coarse_intent"] == "CHAT"
    assert chat_2["is_chitchat"] is True

    # Must NOT misroute substantive task/doc asks even when prefixed with a greeting!
    work_1 = _fast_meeting_route_decision(
        "Chào Javis, kiểm tra giúp anh danh sách task hiện tại của dự án nhé",
        has_session_context=False,
    )
    assert work_1["coarse_intent"] == "KNOWLEDGE"
    assert work_1["is_chitchat"] is False

    work_2 = _fast_meeting_route_decision(
        "Xin chào Javis, tài liệu KMS quy định gì về xoay khóa?",
        has_session_context=False,
    )
    assert work_2["coarse_intent"] == "KNOWLEDGE"
    assert work_2["is_chitchat"] is False


def test_format_voice_answer_strips_markdown_tables_and_caps_spoken_length() -> None:
    """Fallback spoken formatter must NEVER leak table separators (:---) or uncapped multi-thousand-char essays."""
    from sag_api.cortex.reasoner import _format_voice_answer, clean_spoken_text_for_tts

    table_md = (
        "**Kết quả tìm kiếm**\n\n"
        "| Tiêu chí | Kết quả | Trích dẫn |\n"
        "|:--- |:--- |:--- |\n"
        "| Doanh thu Q4/2029 | Không tìm thấy trong kho tài liệu | — |\n\n"
        "Hiện không có dữ liệu về doanh thu quý 4 năm 2029 trong tài liệu dự án."
    )
    spoken = _format_voice_answer(table_md, speech_mode="brief")
    assert "---" not in spoken
    assert "Tiêu chí" not in spoken
    assert "không có dữ liệu" in spoken.lower()
    assert "---" not in clean_spoken_text_for_tts("A |:---|:---| B")

    huge_essay = " ".join(f"Câu phân tích số {i} nêu rõ hạng mục kỹ thuật quan trọng của dự án." for i in range(1, 80))
    deep_spoken = _format_voice_answer(huge_essay, speech_mode="deep")
    brief_spoken = _format_voice_answer(huge_essay, speech_mode="brief")
    assert len(deep_spoken) <= 685
    assert len(brief_spoken) <= 385


@pytest.mark.asyncio
async def test_executor_never_skips_round1_delegate_react_when_ledger_is_empty() -> None:
    """Even if frame building consumed the initial deadline, Round-1 operational probe must still execute."""
    import time
    from types import SimpleNamespace

    from sag_api.cortex.executor import ProbeExecutor
    from sag_api.cortex.governor import MetacognitiveGovernor
    from sag_api.cortex.ledger import EvidenceLedger
    from sag_api.cortex.probes import ProbeAPI, ProbeResult
    from sag_api.cortex.state import (
        AnswerContract,
        AnswerSlot,
        CognitiveState,
        Plane,
        ProbeKind,
        ProbeSpec,
        QuestionFrame,
    )
    from sag_api.tools.base import ToolContext

    called = False

    async def _fake_delegate(**_kwargs) -> ProbeResult:
        nonlocal called
        called = True
        return ProbeResult(
            kind=ProbeKind.DELEGATE_REACT,
            operational_records={"R1": {"tool": "continuum_list_tasks", "summary": "total=4 tasks"}},
            stats={"record_count": 1},
        )

    host_ctx = ToolContext(
        engine_manager=SimpleNamespace(),
        sources=[],
        principal=None,
        persona={},
        agent=SimpleNamespace(id="a1", name="Javis"),
        channel_profile="meeting_voice",
    )
    gov = MetacognitiveGovernor.for_channel("meeting_voice")
    # Simulate frame builder consuming the whole deadline before Round-1 begins
    gov.budget.started_monotonic = time.monotonic() - (gov.budget.deadline_total_s + 2.0)
    ledger = EvidenceLedger()
    state = CognitiveState(
        run_id="r-budget",
        channel_profile="meeting_voice",
        frame=QuestionFrame(
            original_query="Kiểm tra danh sách task của dự án",
            standalone_query="Kiểm tra danh sách task của dự án",
            planes=[Plane.OPS],
            contract=AnswerContract(slots=[AnswerSlot(id="s1", question="List project tasks", plane=Plane.OPS)]),
        ),
    )
    executor = ProbeExecutor(
        probe_api=ProbeAPI(host_context=host_ctx, delegate_react_fn=_fake_delegate),
        ledger=ledger,
        governor=gov,
        llm=SimpleNamespace(),
    )
    probe = ProbeSpec(id="ops_1_1", kind=ProbeKind.DELEGATE_REACT, args={"goal": "List tasks"}, target_slots=["s1"], round_index=1)
    await executor.execute_batch(state, [probe])
    assert called is True
    assert len(ledger.items) == 1


@pytest.mark.asyncio
async def test_session_chat_never_satisfies_ops_slot_or_rejects_staged_proposal() -> None:
    """Room chat [S1] in ledger must NOT satisfy a Plane.OPS slot (M2) and must NOT cause staged proposals to fail verify_answer (M4)."""
    from types import SimpleNamespace

    from sag_api.cortex.assessor import assess_state
    from sag_api.cortex.governor import MetacognitiveGovernor
    from sag_api.cortex.ledger import EvidenceLedger
    from sag_api.cortex.planner import build_investigation_dag
    from sag_api.cortex.reasoner import verify_answer
    from sag_api.cortex.state import (
        AnswerContract,
        AnswerSlot,
        CognitiveState,
        Plane,
        ProbeKind,
        QuestionFrame,
    )

    ledger = EvidenceLedger()
    ledger.add_session_citations(
        [{"ref": "S1", "content": "[CHAT] Admin: Test Enter gui tin nhan phong hop", "snippet": "Test Enter"}],
        slot_ids=["s1"],
    )
    gov = MetacognitiveGovernor.for_channel("meeting_voice")
    state = CognitiveState(
        run_id="r-ops-session",
        channel_profile="meeting_voice",
        frame=QuestionFrame(
            original_query="Kiểm tra danh sách task hiện tại của dự án",
            standalone_query="Kiểm tra danh sách task hiện tại của dự án",
            planes=[Plane.OPS],
            contract=AnswerContract(slots=[AnswerSlot(id="s1", question="List current project tasks", plane=Plane.OPS)]),
        ),
    )
    await assess_state(state, ledger, gov, use_llm_assess=False)
    assert state.frame.contract.slots[0].coverage == 0.0
    probes = build_investigation_dag(state, gov, ledger=ledger, round_index=1)
    assert any(p.kind == ProbeKind.DELEGATE_REACT for p in probes)

    # Also verify staged write proposal with [S1] in ledger is accepted cleanly without empty_response rejection
    state.answer_markdown = "Mình đã tạo đề xuất nháp tạo task Kiểm thử giọng nói VieNeu mức ưu tiên HIGH. Bạn bấm xác nhận để thực thi nhé."
    verdict = await verify_answer(
        SimpleNamespace(),
        state,
        ledger,
        source_refs={},
        session_citations=[{"ref": "S1", "content": "Test Enter"}],
        empty_response="Mình chưa tìm thấy dữ liệu.",
        pending_proposal={"proposal_id": "prop-999", "summary": "Tạo task Kiểm thử giọng nói VieNeu (HIGH)"},
    )
    assert verdict.answer_status == "answered"
    assert "Kiểm thử giọng nói VieNeu" in verdict.answer


def test_planner_sets_expect_write_for_write_risk_operational_slots() -> None:
    """Write-intent operational queries must propagate expect_write=True and max_turns=3 so pre-reads don't preempt proposal staging."""
    from sag_api.cortex.governor import MetacognitiveGovernor
    from sag_api.cortex.planner import build_investigation_dag
    from sag_api.cortex.state import (
        AnswerContract,
        AnswerSlot,
        CognitiveState,
        Plane,
        ProbeKind,
        QuestionFrame,
        RiskLevel,
    )

    gov = MetacognitiveGovernor.for_channel("meeting_voice")
    state = CognitiveState(
        run_id="r-write-plan",
        channel_profile="meeting_voice",
        frame=QuestionFrame(
            original_query="Tạo giúp mình 1 task mới tên Kiểm thử giọng nói VieNeu độ ưu tiên HIGH",
            standalone_query="Tạo giúp mình 1 task mới tên Kiểm thử giọng nói VieNeu độ ưu tiên HIGH",
            planes=[Plane.OPS],
            risk=RiskLevel.WRITE,
            contract=AnswerContract(slots=[AnswerSlot(id="s1", question="Create task Kiểm thử giọng nói VieNeu HIGH", plane=Plane.OPS)]),
        ),
    )
    probes = build_investigation_dag(state, gov, round_index=1)
    ops_probe = next(p for p in probes if p.kind == ProbeKind.DELEGATE_REACT)
    assert ops_probe.args.get("expect_write") is True
    assert ops_probe.args.get("max_turns") == 3
