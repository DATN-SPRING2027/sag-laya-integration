"""TDD regression suite for Cortex v2 P0/P1/P2 benchmark upgrades."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from sag_api.core.token_usage import (
    TokenLedger,
    compute_bucket_cost_usd,
    get_model_pricing,
    ledger_to_sse_usage,
    record_llm_usage,
    token_usage_scope,
)
from sag_api.cortex.controller import _qualifies_for_fast_path
from sag_api.cortex.frame import build_deterministic_frame, build_question_frame
from sag_api.cortex.governor import MetacognitiveGovernor
from sag_api.cortex.ledger import EvidenceLedger
from sag_api.cortex.planner import build_investigation_dag
from sag_api.cortex.probes import ProbeAPI
from sag_api.cortex.reasoner import verify_answer
from sag_api.cortex.state import (
    AnswerContract,
    AnswerSlot,
    CardinalityKind,
    CognitiveState,
    Gap,
    GapType,
    KnowledgeMap,
    Plane,
    ProbeKind,
    QuestionFrame,
    RiskLevel,
)
from sag_api.services.agent_service import _renumber_sequential_citations
from sag_api.services.claim_repair_service import can_fast_pass_claim_audit
from sag_api.services.decision_router import route_query_async
from sag_api.tools.base import ToolContext


class _StubLLM:
    def __init__(self, json_reply: str = "{}") -> None:
        self.json_reply = json_reply
        self.calls = 0

    async def complete_with_options(self, messages, **kwargs):  # noqa: ANN001, ANN003
        self.calls += 1
        return self.json_reply

    async def complete(self, messages, **kwargs):  # noqa: ANN001, ANN003
        self.calls += 1
        return self.json_reply


@dataclass
class _FakeCatalogItem:
    document_id: str
    document_version_id: str
    source_id: str
    filename: str
    version_no: int = 1
    page_count: int = 1
    authority_tier: int | None = None
    effective_from: Any = None
    top_headings: list[str] = field(default_factory=list)


@dataclass
class _FakeSource:
    id: str = "src-1"
    name: str = "Project DATN-KI8"
    sag_source_config_id: str = "cfg-1"


def test_p0_ops_routing_groupby_tasks_uses_ops_plane() -> None:
    frame = build_deterministic_frame(
        "Đếm chính xác số lượng task theo từng người phụ trách (bao gồm cả task chưa giao), "
        "tính tỷ lệ % task chưa hoàn thành, và liệt kê các task có độ ưu tiên cao nhất.",
        route_decision={"question_scope": "project", "coarse_intent": "KNOWLEDGE", "memory_scope": "project_documents"},
        has_sources=True,
        operational_available=True,
        has_session_citations=False,
        web_enabled=False,
    )
    assert Plane.OPS in frame.planes
    assert all(s.plane == Plane.OPS for s in frame.contract.slots)


@pytest.mark.asyncio
async def test_p0_hybrid_query_overrides_task_slot_to_ops_plane() -> None:
    stub = _StubLLM(
        json_reply=(
            '{"standalone_query": "So sánh Direct KMS và Envelope Encryption, kiểm tra task đang mở", '
            '"shape": "multi_facet_compare", "planes": ["docs"], "entities": ["Direct KMS", "Envelope Encryption"], '
            '"temporal_mode": "atemporal", "as_of": null, "risk": "policy", "cardinality": "n", '
            '"slots": ['
            '{"id": "s1", "question": "So sánh Direct KMS và Envelope Encryption", "required": true, "plane": "docs"}, '
            '{"id": "s2", "question": "Kiểm tra danh sách task đang mở trong dự án liên quan bảo mật hoặc kiến trúc", "required": true, "plane": "docs"}'
            ']}'
        )
    )
    frame = await build_question_frame(
        stub,
        query="So sánh Direct KMS và Envelope Encryption, đồng thời kiểm tra task đang mở trong dự án",
        route_decision={"question_scope": "project", "coarse_intent": "KNOWLEDGE"},
        has_sources=True,
        operational_available=True,
    )
    assert Plane.DOCS in frame.planes
    assert Plane.OPS in frame.planes
    by_id = {s.id: s for s in frame.contract.slots}
    assert by_id["s1"].plane == Plane.DOCS
    assert by_id["s2"].plane == Plane.OPS


@pytest.mark.asyncio
async def test_p0_catalog_schedules_even_when_kmap_populated_and_uses_human_title() -> None:
    ctx = ToolContext(engine_manager=None, sources=[_FakeSource()])

    async def _fake_catalog(**kwargs):  # noqa: ANN003
        return [
            _FakeCatalogItem(
                document_id="d1",
                document_version_id="v1",
                source_id="src-1",
                filename="confluence__dsid_377cdf4e378f40bebd7196e3a0ff1c38.md",
                top_headings=["Key Management Standard Kms Integrations > Policy summary"],
            )
        ]

    api = ProbeAPI(host_context=ctx, catalog_fn=_fake_catalog)
    res = await api.catalog(limit=50)
    assert len(res.catalog_items) == 1
    assert res.catalog_items[0]["display_title"] == "Key Management Standard Kms Integrations"
    assert "Key Management Standard Kms Integrations" in res.sections[0].content
    assert res.sections[0].heading == "Key Management Standard Kms Integrations"

    frame = QuestionFrame(
        original_query="Liệt kê tất cả các tài liệu trong kho tri thức",
        standalone_query="Liệt kê tất cả các tài liệu trong kho tri thức",
        planes=[Plane.DOCS],
        contract=AnswerContract(
            shape="document_list",
            slots=[AnswerSlot(id="s1", question="Liệt kê tất cả tài liệu", plane=Plane.DOCS, expected_cardinality=CardinalityKind.EXHAUSTIVE)],
            cardinality=CardinalityKind.EXHAUSTIVE,
        ),
    )
    state = CognitiveState(
        run_id="r1",
        frame=frame,
        knowledge_map=KnowledgeMap(documents=res.catalog_items, populated_parts=["catalog"]),
    )
    gov = MetacognitiveGovernor.for_channel("chat")
    probes = build_investigation_dag(state, gov, round_index=1)
    assert any(p.kind == ProbeKind.CATALOG for p in probes)


def test_p0_token_ledger_shared_scope_and_qwen35_pricing() -> None:
    rates = get_model_pricing("Qwen/Qwen3.5-35B-A3B")
    assert rates, "Qwen/Qwen3.5-35B-A3B must have pricing configured"
    cost = compute_bucket_cost_usd(
        "Qwen/Qwen3.5-35B-A3B",
        {"llm_input_tokens": 10_000, "llm_cached_input_tokens": 0, "llm_output_tokens": 1_000},
    )
    assert cost > 0

    shared = TokenLedger()
    with token_usage_scope(ledger=shared, component="decision_router"):
        record_llm_usage(
            model="Kev-4b",
            usage={"llm_input_tokens": 1000, "llm_output_tokens": 500, "total_tokens": 1500, "usage_source": "provider"},
        )
    with token_usage_scope(ledger=shared, component="cortex_stream_compose"):
        record_llm_usage(
            model="Qwen/Qwen3.5-35B-A3B",
            usage={"llm_input_tokens": 2000, "llm_output_tokens": 400, "total_tokens": 2400, "usage_source": "provider"},
        )
    sse_usage = ledger_to_sse_usage(shared)
    assert sse_usage is not None
    assert sse_usage["input_tokens"] == 3000
    assert sse_usage["output_tokens"] == 900
    assert sse_usage["total_tokens"] == 3900
    assert sse_usage["requests"] == 2


@pytest.mark.asyncio
async def test_p1_zero_llm_chitchat_fast_gate() -> None:
    dec = await route_query_async("Chào bạn, hôm nay khỏe không?", has_sources=True, scoped=False)
    assert dec.coarse_intent == "CHAT"
    assert dec.model == "rule_fast_chitchat"
    assert dec.latency_ms == 0.0
    assert dec.intent_flags.needs_retrieval is False

    # Must NOT hijack substantive questions starting with a greeting
    dec_real = await route_query_async(
        "Chào bạn, liệt kê toàn bộ task hiện có trong dự án giúp tôi",
        has_sources=True,
        scoped=False,
        llm_client=_StubLLM(),
    )
    assert dec_real.model != "rule_fast_chitchat"


def test_p1_policy_single_slot_qualifies_for_fast_path() -> None:
    gov = MetacognitiveGovernor.for_channel("chat")
    slot = AnswerSlot(id="s1", question="Hệ thống có dùng dữ liệu khách hàng huấn luyện AI không?", plane=Plane.DOCS)
    slot.coverage = 0.95
    frame = QuestionFrame(
        original_query=slot.question,
        standalone_query=slot.question,
        planes=[Plane.DOCS],
        risk=RiskLevel.POLICY,
        contract=AnswerContract(shape="fact_answer", slots=[slot], cardinality=CardinalityKind.ONE),
    )
    state = CognitiveState(run_id="r-fast", frame=frame)
    assert _qualifies_for_fast_path(state, gov) is True

    # Lower coverage must NOT fast-pass policy risk
    slot.coverage = 0.72
    assert _qualifies_for_fast_path(state, gov) is False

    # High coverage WITH conflict gap must NOT fast-pass
    slot.coverage = 0.95
    state.gaps = [Gap(slot_id="s1", type=GapType.CONFLICT, detail="Active conflict")]
    assert _qualifies_for_fast_path(state, gov) is False


def test_p1_fast_pass_audit_allows_markdown_table_and_trailing_absence_note() -> None:
    evidence = {
        1: (
            "By default, Redwood does not use customer prompts, completions, files, or embeddings "
            "to train or fine-tune foundation models."
        ),
        2: (
            "Aggregated and anonymized telemetry metrics may be used to improve service "
            "performance and reliability."
        ),
    }
    answer = (
        "### Customer data policy\n\n"
        "By default, Redwood does not use customer prompts, completions, files, or embeddings "
        "to train or fine-tune foundation models [1].\n\n"
        "| Data category | Policy |\n"
        "|:--- |:--- |\n"
        "| Customer prompts and files | Redwood does not use customer prompts or files to train foundation models [1] |\n"
        "| Anonymized telemetry metrics | Aggregated and anonymized telemetry metrics may be used to improve service performance and reliability [2] |\n\n"
        "The available documents do not contain information about custom training agreements."
    )
    assert can_fast_pass_claim_audit(
        query="Does Redwood train models on customer data?",
        answer=answer,
        evidence_by_n=evidence,
        search_context_called=True,
    ) is True


@pytest.mark.asyncio
async def test_p2_pure_refusal_returns_no_answer_without_llm_verifier() -> None:
    stub = _StubLLM()
    slot = AnswerSlot(id="s1", question="Ngân sách AWS hàng tháng năm 2026 là bao nhiêu USD?", plane=Plane.DOCS)
    frame = QuestionFrame(
        original_query=slot.question,
        standalone_query=slot.question,
        planes=[Plane.DOCS],
        contract=AnswerContract(shape="fact_answer", slots=[slot]),
    )
    state = CognitiveState(run_id="r-refuse", frame=frame)
    state.answer_markdown = (
        "Không có thông tin trong các tài liệu được xác minh để trả lời câu hỏi về ngân sách AWS năm 2026 [1][2][3]. "
        "Các tài liệu được cung cấp không chứa thông tin cho câu hỏi này."
    )
    ledger = EvidenceLedger()
    out = await verify_answer(
        stub,
        state,
        ledger,
        source_refs={},
        empty_response="Không tìm thấy thông tin phù hợp.",
    )
    assert out.answer_status == "no_answer"
    assert stub.calls == 0
    assert "[1]" not in out.answer


def test_p2_sequential_citation_renumbering() -> None:
    cits = [
        {"n": 5, "chunk_id": "c5", "document_name": "docA"},
        {"n": 1, "chunk_id": "c1", "document_name": "docB"},
        {"n": 26, "chunk_id": "c26", "document_name": "docC"},
    ]
    ans, out_cits = _renumber_sequential_citations(
        "Điểm một [5]. Điểm hai [1] và [R1]. Điểm ba [5, 26] và [S1].",
        cits,
    )
    assert ans == "Điểm một [1]. Điểm hai [2] và [R1]. Điểm ba [1, 3] và [S1]."
    assert [c["n"] for c in out_cits] == [1, 2, 3]
    assert [c["chunk_id"] for c in out_cits] == ["c5", "c1", "c26"]


def test_p0_ops_slots_coalesce_into_single_delegate_probe() -> None:
    frame = QuestionFrame(
        original_query="Thống kê thành viên, task và tỷ lệ hoàn thành",
        standalone_query="Thống kê thành viên, task và tỷ lệ hoàn thành",
        planes=[Plane.OPS],
        contract=AnswerContract(
            shape="exhaustive_count",
            slots=[
                AnswerSlot(id="s1", question="Tổng số thành viên", plane=Plane.OPS),
                AnswerSlot(id="s2", question="Tổng số task theo trạng thái", plane=Plane.OPS),
                AnswerSlot(id="s3", question="Tỷ lệ hoàn thành %", plane=Plane.OPS),
            ],
            cardinality=CardinalityKind.EXHAUSTIVE,
        ),
    )
    state = CognitiveState(run_id="r-ops", frame=frame)
    gov = MetacognitiveGovernor.for_channel("chat")
    probes = build_investigation_dag(state, gov, round_index=1)
    ops_probes = [p for p in probes if p.kind == ProbeKind.DELEGATE_REACT]
    assert len(ops_probes) == 1
    assert ops_probes[0].target_slots == ["s1", "s2", "s3"]
    assert ops_probes[0].args["max_turns"] == 2


def test_p0_evidence_capture_verdict_signature_matches() -> None:
    from sag_api.services.rag_evidence_trace import RagEvidenceCapture

    cap = RagEvidenceCapture(capture_context=True)
    cap.record_generation_verdict(
        answer_status="answered",
        grounding_required=True,
        gate="accepted",
        reason=None,
        draft_characters=120,
        citation_marker_count=2,
        traceable_citation_count=2,
        mapped_citation_count=2,
    )
    cap.record_final_citations(
        [
            {
                "n": 1,
                "chunk_id": "54d30aea51b85d3bb2f7e066e695d9e9",
                "document_version_id": "7268f70cf56e540e821e64051d094137",
            }
        ]
    )
    snap = cap.snapshot()
    assert snap.final_citations is not None
    assert cap._generation is not None
    assert cap._generation["answerStatus"] == "answered"


@pytest.mark.asyncio
async def test_p1_pure_policy_query_does_not_expose_ops_plane() -> None:
    stub = _StubLLM(
        json_reply=(
            '{"standalone_query": "Hệ thống có dùng dữ liệu khách hàng huấn luyện AI không?", '
            '"shape": "fact_answer", "planes": ["docs", "ops"], "entities": [], '
            '"temporal_mode": "current_effective", "as_of": null, "risk": "policy", "cardinality": "one", '
            '"slots": [{"id": "s1", "question": "Chính sách dùng dữ liệu khách hàng huấn luyện AI", "required": true, "plane": "docs"}]}'
        )
    )
    frame = await build_question_frame(
        stub,
        query="Hệ thống có dùng dữ liệu khách hàng để huấn luyện mô hình AI (model training) không?",
        route_decision={"question_scope": "project", "coarse_intent": "KNOWLEDGE"},
        has_sources=True,
        operational_available=True,
    )
    assert frame.planes == [Plane.DOCS]
    assert len(frame.contract.slots) == 1
    assert frame.contract.slots[0].plane == Plane.DOCS
