"""Phase 1 TDD tests: Hybrid Claim Critic, 1-Round Surgical Self-Repair, Partial Grounded Answers, and Smart Grounding."""

from __future__ import annotations

import json
from typing import Any

import pytest


class _ScriptedLLM:
    def __init__(self, responses: list[str]) -> None:
        self.configured = True
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append(
            {
                "messages": messages,
                "response_format": response_format,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if not self._responses:
            raise RuntimeError("No scripted responses left")
        return self._responses.pop(0)


def test_deterministic_pre_audit_detects_suspect_numbers_and_invalid_citations() -> None:
    from sag_api.services.claim_repair_service import run_deterministic_pre_audit

    audit = run_deterministic_pre_audit(
        answer="Tài xế bị phạt từ 5.000.000 đồng [1] theo điều khoản [99].",
        evidence_by_n={1: "b) Đe dọa, xúc phạm hành khách; phạt tiền từ 1.000.000 đồng đến 2.000.000 đồng."},
        session_evidence_by_ref={},
    )
    assert 99 in audit.invalid_citation_numbers
    assert "5.000.000" in audit.suspect_numbers


@pytest.mark.asyncio
async def test_repair_expand_unit_recovers_missing_parent_fine() -> None:
    from sag_api.services.claim_repair_service import audit_and_repair_grounded_answer

    llm = _ScriptedLLM(
        [
            # 1. Critic sees fine amount missing from [1], asks to expand u1
            json.dumps(
                {
                    "verdict": "unsupported",
                    "unsupported_claims": ["Phạt tiền từ 1.000.000 đến 2.000.000 đồng"],
                    "missing_info": ["Mức tiền phạt nằm ở khoản cha"],
                    "suggested_action": "expand_unit",
                    "target_unit_ref": "u1",
                    "followup_query": None,
                    "reason": "chunk_missing_parent_fine",
                }
            ),
            # 2. Revision LLM writes corrected answer using expanded [2]
            "Theo Điều 23 Nghị định 100, hành vi đe dọa hành khách bị phạt tiền từ 1.000.000 đồng đến 2.000.000 đồng [2].",
        ]
    )

    expanded_calls: list[str] = []

    async def fake_expand(ref: str) -> tuple[int, str] | None:
        expanded_calls.append(ref)
        return (
            2,
            "3. Phạt tiền từ 1.000.000 đồng đến 2.000.000 đồng đối với hành vi:\nb) Đe dọa, xúc phạm hành khách.",
        )

    outcome = await audit_and_repair_grounded_answer(
        llm,
        query="Tài xế xe khách đe dọa hành khách bị phạt bao nhiêu?",
        answer="Hành vi đe dọa hành khách bị phạt từ 1.000.000 đến 2.000.000 đồng [1].",
        evidence_by_n={1: "b) Đe dọa, xúc phạm hành khách."},
        evidence_meta_by_n={1: "Nghi_dinh_100.md [ref:u1]"},
        session_evidence_by_ref={},
        expand_unit_callback=fake_expand,
        search_more_callback=None,
    )
    assert expanded_calls == ["u1"]
    assert outcome.answer_status == "answered"
    assert outcome.partial is False
    assert outcome.repaired is True
    assert "1.000.000 đồng đến 2.000.000 đồng [2]" in outcome.answer


@pytest.mark.asyncio
async def test_repair_trim_claims_produces_transparent_partial_answer() -> None:
    from sag_api.services.claim_repair_service import audit_and_repair_grounded_answer

    llm = _ScriptedLLM(
        [
            # 1. Critic flags partial answer (claim A verified, claim B missing)
            json.dumps(
                {
                    "verdict": "partial",
                    "unsupported_claims": ["Bị tước GPLX 6 tháng"],
                    "missing_info": ["Thời hạn tước giấy phép lái xe"],
                    "suggested_action": "trim_claims",
                    "target_unit_ref": None,
                    "followup_query": None,
                    "reason": "missing_license_suspension_clause",
                }
            ),
            # 2. Surgical revision preserves verified [1] and explicitly notes missing info
            (
                "Hành vi đe dọa hành khách bị phạt tiền từ 1.000.000 đồng đến 2.000.000 đồng [1]. "
                "Tuy nhiên, tài liệu hiện có không nêu thông tin về thời hạn tước giấy phép lái xe."
            ),
        ]
    )

    outcome = await audit_and_repair_grounded_answer(
        llm,
        query="Tài xế đe dọa hành khách bị phạt bao nhiêu tiền và tước GPLX bao lâu?",
        answer="Phạt 1.000.000 đến 2.000.000 đồng [1] và bị tước GPLX 6 tháng [1].",
        evidence_by_n={
            1: "3. Phạt tiền từ 1.000.000 đồng đến 2.000.000 đồng: b) Đe dọa, xúc phạm hành khách."
        },
        evidence_meta_by_n={1: "Nghi_dinh_100.md [ref:u1]"},
        session_evidence_by_ref={},
        expand_unit_callback=None,
        search_more_callback=None,
    )
    assert outcome.answer_status == "answered"
    assert outcome.partial is True
    assert outcome.repaired is True
    assert "tước GPLX 6 tháng" not in outcome.answer
    assert "1.000.000 đồng đến 2.000.000 đồng [1]" in outcome.answer


@pytest.mark.asyncio
async def test_repair_returns_no_answer_when_zero_evidence_supports_query() -> None:
    from sag_api.services.claim_repair_service import audit_and_repair_grounded_answer

    llm = _ScriptedLLM(
        [
            json.dumps(
                {
                    "verdict": "insufficient",
                    "unsupported_claims": ["Toàn bộ câu trả lời không có căn cứ"],
                    "missing_info": ["Không có quy định liên quan"],
                    "suggested_action": "none",
                    "target_unit_ref": None,
                    "followup_query": None,
                    "reason": "completely_unrelated",
                }
            )
        ]
    )

    outcome = await audit_and_repair_grounded_answer(
        llm,
        query="Chính sách thưởng Tết năm 2030 là bao nhiêu?",
        answer="Chính sách thưởng Tết là 3 tháng lương [1].",
        evidence_by_n={1: "Hướng dẫn sử dụng máy in văn phòng tầng 2."},
        evidence_meta_by_n={1: "Printer.md [ref:u1]"},
        session_evidence_by_ref={},
        expand_unit_callback=None,
        search_more_callback=None,
    )
    assert outcome.answer_status == "no_answer"
    assert outcome.no_answer_reason == "insufficient_evidence"


@pytest.mark.asyncio
async def test_repair_missing_citations_recovers_grounded_draft_and_rejects_unsupported() -> None:
    from sag_api.services.claim_repair_service import repair_missing_citations

    llm_ok = _ScriptedLLM(
        ["Theo Điều 24 Nghị định 59/2019/NĐ-CP, cơ quan được sử dụng tài sản công làm quà tặng từ thiện [1]."]
    )
    recovered = await repair_missing_citations(
        llm_ok,
        query="Dùng tài sản công quyên góp từ thiện có trái luật không?",
        draft_answer="Theo Điều 24 Nghị định 59/2019/NĐ-CP, cơ quan được dùng tài sản công làm quà tặng từ thiện.",
        evidence_by_n={1: "1. Cơ quan chỉ được sử dụng tài sản công để làm quà tặng vì mục đích từ thiện."},
        evidence_meta_by_n={1: "59_2019_ND_CP.md"},
    )
    assert recovered is not None and "[1]" in recovered

    llm_reject = _ScriptedLLM(["INSUFFICIENT_EVIDENCE"])
    rejected = await repair_missing_citations(
        llm_reject,
        query="Thưởng Tết 2030 bao nhiêu?",
        draft_answer="Thưởng Tết 2030 là 3 tháng lương.",
        evidence_by_n={1: "Hướng dẫn sử dụng máy in văn phòng."},
        evidence_meta_by_n={1: "Printer.md"},
    )
    assert rejected is None


@pytest.mark.asyncio
async def test_pure_refusal_with_decorative_citations_fails_closed_without_preserving_partial_or_polarity() -> None:
    from sag_api.services.claim_repair_service import (
        audit_and_repair_grounded_answer,
        run_deterministic_pre_audit,
    )

    ev = {
        1: "Văn bản 17/2019/TT-BTC quy định về kế toán bảo hiểm.",
        2: "Văn bản 100/2019/NĐ-CP xử phạt giao thông đường bộ.",
        3: "Điều 24 NĐ 59/2019: Cơ quan được sử dụng tài sản công làm quà tặng vì mục đích từ thiện.",
    }
    # 1. Pure refusal citing [1], [2] just to say they don't mention the topic -> pure refusal!
    refusal_vi = (
        "Không có thông tin về thuế suất giao dịch Bitcoin theo Nghị định 99/2025/NĐ-CP "
        "trong các tài liệu được trích dẫn. Các văn bản pháp quy [1], [2] đều không đề cập đến nội dung này."
    )
    pre_vi = run_deterministic_pre_audit(answer=refusal_vi, evidence_by_n=ev, session_evidence_by_ref={})
    assert pre_vi.looks_like_pure_refusal is True

    # Must fail closed immediately as no_answer without calling LLM critic
    unused_llm = _ScriptedLLM([])
    out = await audit_and_repair_grounded_answer(
        unused_llm,
        query="Thuế suất giao dịch Bitcoin theo NĐ 99/2025 là bao nhiêu?",
        answer=refusal_vi,
        evidence_by_n=ev,
        evidence_meta_by_n={1: "17_2019.md", 2: "100_2019.md"},
        session_evidence_by_ref={},
    )
    assert out.answer_status == "no_answer"
    assert out.no_answer_reason == "insufficient_evidence"
    assert unused_llm.calls == []

    # 2. English pure refusal with decorative citations -> pure refusal!
    refusal_en = (
        "There is no information regarding crypto tax rates in the available documents. "
        "Excerpts [1] and [2] do not mention this topic."
    )
    pre_en = run_deterministic_pre_audit(answer=refusal_en, evidence_by_n=ev, session_evidence_by_ref={})
    assert pre_en.looks_like_pure_refusal is True

    # 3. Partial grounded answer (verified claim [3] + honest caveat) -> NOT pure refusal!
    partial_ans = (
        "Theo Điều 24 Nghị định 59/2019/NĐ-CP, cơ quan được sử dụng tài sản công để làm quà tặng "
        "vì mục đích từ thiện [3]. Tuy nhiên, các tài liệu hiện có không đề cập đến hạn mức tối đa bằng tiền mặt."
    )
    pre_partial = run_deterministic_pre_audit(answer=partial_ans, evidence_by_n=ev, session_evidence_by_ref={})
    assert pre_partial.looks_like_pure_refusal is False

    # 4. Polarity-negation grounded answer ("không bị cấm tuyệt đối [3]") -> NOT pure refusal!
    polarity_ans = (
        "Theo Điều 24 Nghị định 59/2019/NĐ-CP, cơ quan nhà nước không bị cấm tuyệt đối "
        "dùng tài sản công tặng quà từ thiện [3]."
    )
    pre_pol = run_deterministic_pre_audit(answer=polarity_ans, evidence_by_n=ev, session_evidence_by_ref={})
    assert pre_pol.looks_like_pure_refusal is False

    # 5. Uncited partial draft (for repair_missing_citations) -> NOT pure refusal!
    uncited_partial = (
        "Cơ quan được dùng tài sản công để làm quà tặng vì mục đích từ thiện. "
        "Tài liệu không nêu rõ hạn mức tiền mặt tối đa."
    )
    pre_uncited = run_deterministic_pre_audit(answer=uncited_partial, evidence_by_n=ev, session_evidence_by_ref={})
    assert pre_uncited.looks_like_pure_refusal is False
