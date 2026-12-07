"""Strict TDD (Red -> Green) suite for Wave 2A: Claim Repair, Evidence Pack, Risk Metadata & Hybrid Audit.

Covers every Wave 2A fix:
1. S04-020 / DUP-25: Compound citation ([1, 2], [1, R1], [1; 2], [1、2]) & code-span / markdown-link /
   identifier-index (`arr[0]`, items[1]) aware extraction across pre-audit, fast-pass, and post-repair.
2. S04-015 / S04-016 / V1-MISS-08: Decimal comma equivalence (`12,5%` <-> `12.5%`, `3,5` <-> `3.5`)
   without collapsing `3.5 -> 35`, ISO <-> Vietnamese calendar date equivalence (`2026-04-05` <-> `5/4/2026`,
   `05/04/2026`, `5/4`), Vietnamese unit scaling (`1,5 triệu` <-> `1.500.000`, `2 tỷ` <-> `2.000.000.000`,
   `500 nghìn` <-> `500.000`), strict non-empty collection zero rejection (`items: [{"id": 1}]`),
   >100% ratios (`150%`), excluding calendar years / long IDs from ratio pairs, removing 120-int cap,
   and blocking Critic `"supported"` fast-exit when operational `suspect_numbers` is non-empty.
3. S04-017: Clause-level refusal check preserving single-sentence partial grounded answers and truthful
   cited negative-finding answers while preserving pure refusal fail-closed behavior.
4. S04-018: Fast-pass directional/comparative polarity parity (`trên`/`dưới`, `tối thiểu`/`tối đa`,
   `và`/`hoặc`), single-char uppercase entity labels (`Gói A` vs `Gói B`), and CJK/continuous-script deferral.
5. V1-MISS-02 / DUP-06 / S01A-014: Structured `has_risky_evidence_metadata` not misclassifying
   winning `AUTHORITY_OVERRIDE` (`Thay thế bản cũ`) as superseded/conflicting across fast-pass & hybrid audit.
6. S04-019: Dynamic context-window critic evidence budget, fair 3-channel allocation preventing `[R#]` /
   `[S#]` starvation by long docs, and dynamic verifier/repair timeouts from `settings.llm_timeout_ms`.
7. S01A-012: Missing-citation 1-pass attribution repair triggered on operational turns even when LLM emits
   unmapped doc bracket `[1]` instead of `[R1]`.
8. S04-025: `build_tool_evidence_pack` and `build_evidence_pack` defaulting to `soft_anchors=True`
   (preserving semantic hits + surfacing `missing_exact_anchors`, while honoring `soft_anchors=False`)
   and using `settings.effective_llm_context_window`.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from sag_agent import EventType, ModelChunk, ToolCall, Usage
from sag_api.core.config import settings
from sag_api.sag.dto import RetrievedSection
from sag_api.services import agent_service, claim_repair_service
from sag_api.services.agent_domain import AskPlan
from sag_api.services.claim_repair_service import (
    _format_evidence_for_critic,
    _number_matches_passage_boundary,
    audit_and_repair_grounded_answer,
    can_fast_pass_claim_audit,
    run_deterministic_pre_audit,
    verify_operational_numeric_claims,
)
from sag_api.services.evidence_service import build_evidence_pack, build_tool_evidence_pack
from sag_api.services.temporal_metadata_format import format_evidence_metadata_suffix
from sag_api.tools.operational_catalog import OperationalCatalog
from sag_api.tools.registry import registry as default_registry
from sag_api.tools.sandbox import SandboxRunner

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "operational_catalog.json"
PROJECT_ID = "660000000000000000000001"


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


def _traceable_section(
    content: str,
    *,
    chunk_id: str = "su-1",
    heading: str = "Section",
    doc_name: str = "policy.md",
    is_superseded: bool = False,
    conflict_status: str | None = None,
    evidence_role: str | None = None,
    authority_tier: int | None = None,
    effective_from: datetime | None = None,
) -> RetrievedSection:
    return RetrievedSection(
        chunk_id=chunk_id,
        search_unit_id=chunk_id,
        block_from_id=f"b-{chunk_id}",
        block_to_id=f"b-{chunk_id}",
        section_path="Docs > Section",
        heading=heading,
        content=content,
        score=0.9,
        source_id="src-1",
        source_config_id="cfg-1",
        document_id=f"doc-{chunk_id}",
        document_version_id=f"ver-{chunk_id}",
        document_name=doc_name,
        page_from=1,
        page_to=1,
        anchor=f"p1-{chunk_id}",
        canonical_evidence_verified=True,
        is_superseded=is_superseded,
        conflict_status=conflict_status,
        evidence_role=evidence_role,
        authority_tier=authority_tier,
        effective_from=effective_from,
    )


def _dummy_session_factory():
    class _Ctx:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, *args):
            return None

    return lambda: _Ctx()


# ── 1. Compound Citation & Code-Span Aware Extraction (S04-020, DUP-25) ──


def test_compound_citation_and_code_span_extraction_s04_020() -> None:
    extractor = claim_repair_service._extract_document_citation_numbers

    # Single + compound forms ([1, 2], [1, R1], [1; 2], [1、2])
    assert extractor("Doanh thu tăng 20% [1, 2].") == [1, 2]
    assert extractor("SLA 24h, hiện có 2 task trễ [1, R1].") == [1]
    assert extractor("Theo [1; 3] và [2、4].") == [1, 3, 2, 4]

    # Ignores Markdown links, reference definitions, inline code, fenced code blocks, and identifier indexing
    noisy = (
        "Xem `arr[0]` và `items[99]` cũng như items[88] hoặc arr[0] trong mã.\n"
        "Tham khảo [77](https://example.com/doc) theo quy định [2].\n"
        "[66]: https://example.com/ref\n"
        "```python\n"
        "val = data[55] + matrix[1, 44]\n"
        "# comment [33]\n"
        "```\n"
        "Kết luận hợp lệ [1, 2]."
    )
    assert extractor(noisy) == [2, 1]

    # Pre-audit pulls BOTH [1] and [2] bodies for compound [1, 2]
    pre_comp = run_deterministic_pre_audit(
        answer="Doanh thu tăng 20% [1, 2].",
        evidence_by_n={
            1: "Báo cáo doanh thu quý này.",
            2: "Mức tăng trưởng đạt 20% so với cùng kỳ.",
        },
        session_evidence_by_ref={},
    )
    assert pre_comp.valid_citation_numbers == (1, 2)
    assert pre_comp.invalid_citation_numbers == ()
    assert pre_comp.suspect_numbers == ()

    # Pre-audit pulls [1] + [R1] for hybrid compound [1, R1]
    pre_hybrid = run_deterministic_pre_audit(
        answer="SLA 24h, hiện có 2 task trễ [1, R1].",
        evidence_by_n={1: "SLA quy định xử lý trong 24h."},
        session_evidence_by_ref={},
        operational_evidence_by_ref={"R1": '{"overdue": 2}'},
    )
    assert pre_hybrid.valid_citation_numbers == (1,)
    assert pre_hybrid.invalid_citation_numbers == ()
    assert pre_hybrid.suspect_numbers == ()

    # Code span `arr[99]` and identifier `items[88]` must NOT be flagged as invalid citations
    pre_code = run_deterministic_pre_audit(
        answer="Dùng `arr[99]` và items[88] theo hướng dẫn [1].",
        evidence_by_n={1: "Hướng dẫn sử dụng mảng tiêu chuẩn."},
        session_evidence_by_ref={},
    )
    assert pre_code.valid_citation_numbers == (1,)
    assert pre_code.invalid_citation_numbers == ()


@pytest.mark.asyncio
async def test_post_repair_preserves_valid_compound_cited_answer_s04_020() -> None:
    llm = _ScriptedLLM(
        [
            json.dumps(
                {
                    "verdict": "partial",
                    "unsupported_claims": ["Thưởng thêm 50%"],
                    "missing_info": [],
                    "suggested_action": "trim_claims",
                    "reason": "Remove fabricated bonus",
                }
            ),
            "Doanh thu tăng 20% [1, 2].",
        ]
    )
    outcome = await audit_and_repair_grounded_answer(
        llm,
        query="Doanh thu tăng bao nhiêu?",
        answer="Doanh thu tăng 20% [1, 2] và thưởng thêm 50% [1].",
        evidence_by_n={
            1: "Báo cáo kết quả doanh thu quý 4.",
            2: "Doanh thu ghi nhận tăng 20% so với kế hoạch.",
        },
        evidence_meta_by_n={1: "q4.md", 2: "growth.md"},
        session_evidence_by_ref={},
    )
    assert outcome.answer_status == "answered"
    assert outcome.repaired is True
    assert outcome.answer == "Doanh thu tăng 20% [1, 2]."


# ── 2. Numeric Audit Accuracy & Broken Band-Aid Removal (S04-015, S04-016, V1-MISS-08) ──


def test_decimal_comma_dates_and_vietnamese_unit_scaling_s04_015() -> None:
    # 1) Decimal comma <-> dot equivalence without collapsing 3.5 -> 35
    assert _number_matches_passage_boundary("12,5", True, "Tăng trưởng 12.5% trong năm.") is True
    assert _number_matches_passage_boundary("12.5", True, "Tăng trưởng 12,5% trong năm.") is True
    assert _number_matches_passage_boundary("3,5", False, "Thời gian xử lý là 3.5 giờ.") is True
    assert _number_matches_passage_boundary("3,5", False, '{"count": 35}') is False
    assert _number_matches_passage_boundary("3.5", False, '{"count": 35}') is False

    ok_dec, bad_dec = verify_operational_numeric_claims(
        answer="Tỷ lệ tăng trưởng đạt 12,5% và thời gian trung bình 3,5 giờ [R1].",
        operational_evidence_by_ref={"R1": '{"growth_pct": 12.5, "avg_hours": 3.5}'},
        check_all_sentences=True,
    )
    assert ok_dec is True and bad_dec == ()

    ok_collapse, bad_collapse = verify_operational_numeric_claims(
        answer="Thời gian trung bình 3,5 giờ [R1].",
        operational_evidence_by_ref={"R1": '{"count": 35}'},
        check_all_sentences=True,
    )
    assert ok_collapse is False and "3,5" in bad_collapse

    # 2) ISO <-> Vietnamese calendar date equivalence
    ev_iso = {"R1": '{"dueDate": "2026-04-05T00:00:00.000Z", "total": 2}'}
    for date_phrase in ("5/4/2026", "05/04/2026", "5/4", "ngày 5/4/2026", "05-04-2026"):
        ok_d, bad_d = verify_operational_numeric_claims(
            answer=f"Hạn hoàn thành 2 task là {date_phrase} [R1].",
            operational_evidence_by_ref=ev_iso,
            check_all_sentences=True,
        )
        assert ok_d is True, f"Date {date_phrase!r} should match 2026-04-05, got bad={bad_d!r}"

    # Wrong Vietnamese date MUST still be rejected!
    ok_wrong_d, bad_wrong_d = verify_operational_numeric_claims(
        answer="Hạn hoàn thành 2 task là ngày 6/4/2026 [R1].",
        operational_evidence_by_ref=ev_iso,
        check_all_sentences=True,
    )
    assert ok_wrong_d is False and "6" in bad_wrong_d

    # 3) Vietnamese unit scaling equivalence (both directions)
    assert _number_matches_passage_boundary("1,5 triệu", False, "Mức phạt 1.500.000 đồng.") is True
    assert _number_matches_passage_boundary("1.500.000", False, "Mức phạt 1,5 triệu đồng.") is True
    assert _number_matches_passage_boundary("2 tỷ", False, "Ngân sách 2.000.000.000 đồng.") is True
    assert _number_matches_passage_boundary("500 nghìn", False, "Phí 500000 đồng.") is True
    assert _number_matches_passage_boundary("1,8 triệu", False, "Mức phạt 1.500.000 đồng.") is False

    pre_unit = run_deterministic_pre_audit(
        answer="Mức phạt là 1,5 triệu đồng, ngân sách 2 tỷ và phụ phí 500 nghìn [R1].",
        evidence_by_n={},
        session_evidence_by_ref={},
        operational_evidence_by_ref={
            "R1": '{"fine": 1500000, "budget": 2000000000, "fee": 500000}'
        },
    )
    assert pre_unit.suspect_numbers == ()

    pre_unit_bad = run_deterministic_pre_audit(
        answer="Mức phạt là 1,8 triệu đồng [R1].",
        evidence_by_n={},
        session_evidence_by_ref={},
        operational_evidence_by_ref={"R1": '{"fine": 1500000}'},
    )
    assert "1,8" in pre_unit_bad.suspect_numbers


def test_non_empty_collections_never_rubber_stamp_zero_and_ratios_s04_016() -> None:
    # 1) Non-empty "items", "data", "byStatus" MUST NOT rubber-stamp fabricated 0 / 0%
    for payload in (
        '{"items": [{"id": 1}]}',
        '{"data": [{"count": 4}]}',
        '{"total": 5, "byStatus": [{"key": "TODO", "count": 5}]}',
    ):
        ok_zero, bad_zero = verify_operational_numeric_claims(
            answer="Tỷ lệ hoàn thành là 0% và có 0 task đang mở [R1].",
            operational_evidence_by_ref={"R1": payload},
            check_all_sentences=True,
        )
        assert ok_zero is False, f"Non-empty payload {payload} must NOT validate fabricated 0/0%"
        assert "0%" in bad_zero and "0" in bad_zero

    # Empty container [] / {} and explicit 0 STILL ground 0 / 0%
    ok_empty, bad_empty = verify_operational_numeric_claims(
        answer="Hiện có 0 task (0%) quá hạn [R1].",
        operational_evidence_by_ref={"R1": '{"items": []}'},
        check_all_sentences=True,
    )
    assert ok_empty is True and bad_empty == ()

    ok_explicit_zero, bad_explicit_zero = verify_operational_numeric_claims(
        answer="Hiện có 0 task (0%) quá hạn [R1].",
        operational_evidence_by_ref={"R1": '{"total": 5, "overdue": 0}'},
        check_all_sentences=True,
    )
    assert ok_explicit_zero is True and bad_explicit_zero == ()

    # 2) >100% valid growth/ratio accepted (e.g. 30 / 20 = 150%)
    ok_over100, bad_over100 = verify_operational_numeric_claims(
        answer="Sản lượng đạt 150% so với kế hoạch (30 so với 20) [R1].",
        operational_evidence_by_ref={"R1": '{"planned": 20, "actual": 30}'},
        check_all_sentences=True,
    )
    assert ok_over100 is True and bad_over100 == ()

    # 3) Calendar years (1900..2100) and long IDs (>= 100_000) MUST NOT pair into fake ratios
    ok_year_ratio, bad_year_ratio = verify_operational_numeric_claims(
        answer="Tỷ lệ tăng đạt 99.9% [R1].",
        operational_evidence_by_ref={"R1": '{"year_prev": 2024, "year_curr": 2026}'},
        check_all_sentences=True,
    )
    assert ok_year_ratio is False and "99.9%" in bad_year_ratio

    ok_id_ratio, bad_id_ratio = verify_operational_numeric_claims(
        answer="Tỷ lệ hoàn thành đạt 50% [R1].",
        operational_evidence_by_ref={"R1": '{"projectId": 100000, "orgId": 200000}'},
        check_all_sentences=True,
    )
    assert ok_id_ratio is False and "50%" in bad_id_ratio

    # 4) Removing arbitrary 120-int cap: 135 distinct ints before the real pair (37 / 50 = 74%)
    filler = ", ".join(f'"k{i}": {i + 100}' for i in range(1, 136))
    big_payload = "{" + filler + ', "done": 37, "total": 50}'
    ok_many_ints, bad_many_ints = verify_operational_numeric_claims(
        answer="Tiến độ đạt 74% [R1].",
        operational_evidence_by_ref={"R1": big_payload},
        check_all_sentences=True,
    )
    assert ok_many_ints is True and bad_many_ints == ()


@pytest.mark.asyncio
async def test_critic_supported_cannot_pass_fabricated_operational_numbers_v1_miss_08() -> None:
    # Case 1: Critic rubber-stamps "supported" despite fabricated 99; 1 surgical repair trims it cleanly
    llm_repair = _ScriptedLLM(
        [
            json.dumps(
                {
                    "verdict": "supported",
                    "unsupported_claims": [],
                    "missing_info": [],
                    "suggested_action": "none",
                    "reason": "Looks ok",
                }
            ),
            "Dự án hiện có 2 task quá hạn trên tổng số 6 task [R1].",
        ]
    )
    out_repaired = await audit_and_repair_grounded_answer(
        llm_repair,
        query="Dự án có bao nhiêu task quá hạn?",
        answer="Dự án hiện có 2 task quá hạn trên tổng số 6 task và 99 task bị block [R1].",
        evidence_by_n={},
        evidence_meta_by_n={},
        session_evidence_by_ref={},
        operational_evidence_by_ref={"R1": '{"total": 6, "overdueCount": 2}'},
    )
    assert out_repaired.answer_status == "answered"
    assert out_repaired.repaired is True
    assert "99" not in out_repaired.answer
    assert len(llm_repair.calls) == 2

    # Case 2: If surgical repair STILL keeps fabricated 99, fail closed cleanly
    llm_stubborn = _ScriptedLLM(
        [
            json.dumps(
                {
                    "verdict": "supported",
                    "unsupported_claims": [],
                    "missing_info": [],
                    "suggested_action": "none",
                    "reason": "Looks ok",
                }
            ),
            "Dự án có 99 task bị block [R1].",
        ]
    )
    out_rejected = await audit_and_repair_grounded_answer(
        llm_stubborn,
        query="Dự án có bao nhiêu task quá hạn?",
        answer="Dự án có 99 task bị block [R1].",
        evidence_by_n={},
        evidence_meta_by_n={},
        session_evidence_by_ref={},
        operational_evidence_by_ref={"R1": '{"total": 6, "overdueCount": 2}'},
    )
    assert out_rejected.answer_status == "no_answer"
    assert out_rejected.no_answer_reason == "unsupported_claim"


# ── 3. Refusal Regex Short-Circuit Fix (S04-017) ─────────────────────────


def test_refusal_regex_preserves_single_sentence_partial_and_cited_negative_finding_s04_017() -> None:
    ev = {1: "SLA của hệ thống là 99.9% thời gian hoạt động."}

    # 1) Single-sentence partial grounded answer with contrast clause -> NOT pure refusal
    for partial_single in (
        "SLA là 99.9% [1], nhưng tài liệu không đề cập mức phạt.",
        "SLA là 99.9% [1], tuy nhiên tài liệu chưa nêu mức phạt.",
        "SLA là 99.9% [1]; tài liệu không đề cập mức phạt.",
        "The SLA is 99.9% [1], however the document does not mention penalties.",
        "The SLA is 99.9% [1], but the document does not specify penalties.",
    ):
        pre = run_deterministic_pre_audit(
            answer=partial_single,
            evidence_by_n=ev,
            session_evidence_by_ref={},
        )
        assert pre.looks_like_pure_refusal is False, f"Falsely wiped partial answer: {partial_single!r}"

    # 2) Truthful cited negative-finding answer about a specific report/record -> NOT pure refusal
    pre_neg_op = run_deterministic_pre_audit(
        answer="Báo cáo sprint 3 không có thông tin về blocker [R1].",
        evidence_by_n={},
        session_evidence_by_ref={},
        operational_evidence_by_ref={"R1": '{"sprint": 3, "blockers": []}'},
    )
    assert pre_neg_op.looks_like_pure_refusal is False

    # 3) Pure refusal with decorative citations MUST STILL be pure refusal
    pre_refusal = run_deterministic_pre_audit(
        answer="Không có thông tin về thuế crypto trong các tài liệu được trích dẫn [1].",
        evidence_by_n=ev,
        session_evidence_by_ref={},
    )
    assert pre_refusal.looks_like_pure_refusal is True


# ── 4. Bag-of-Words Fast-Pass Directional Inversion Bug (S04-018) ────────


def test_fast_pass_blocks_directional_inversion_entity_swap_and_cjk_s04_018() -> None:
    # 1) Directional inversion ("dưới" vs "trên") MUST NOT fast-pass
    assert (
        can_fast_pass_claim_audit(
            query="Hóa đơn bao nhiêu thì được miễn thuế?",
            answer="Hóa đơn dưới 10 triệu được miễn thuế [1].",
            evidence_by_n={1: "Hóa đơn trên 10 triệu được miễn thuế."},
            evidence_meta_by_n={1: "tax.md"},
            search_context_called=True,
        )
        is False
    )

    # Comparative inversion ("tối đa" vs "tối thiểu", "below" vs "above", "<=" vs ">=")
    assert (
        can_fast_pass_claim_audit(
            query="Thời gian lưu khóa idempotency?",
            answer="Khóa idempotency phải được lưu tối đa 72 giờ [1].",
            evidence_by_n={1: "Khóa idempotency phải được lưu tối thiểu 72 giờ."},
            evidence_meta_by_n={1: "pay.md"},
            search_context_called=True,
        )
        is False
    )
    assert (
        can_fast_pass_claim_audit(
            query="Approval threshold",
            answer="Orders below 500 dollars require director approval [1].",
            evidence_by_n={1: "Orders above 500 dollars require director approval."},
            evidence_meta_by_n={1: "proc.md"},
            search_context_called=True,
        )
        is False
    )

    # 2) Single-character uppercase entity label swap ("Gói A" -> "Gói B") MUST NOT fast-pass even in long sentence
    assert (
        can_fast_pass_claim_audit(
            query="Gói nào được miễn phí vận chuyển toàn quốc trong năm đầu?",
            answer="Khách hàng đăng ký Gói B được miễn phí vận chuyển toàn quốc trong năm đầu [1].",
            evidence_by_n={
                1: "Khách hàng đăng ký Gói A được miễn phí vận chuyển toàn quốc trong năm đầu."
            },
            evidence_meta_by_n={1: "pricing.md"},
            search_context_called=True,
        )
        is False
    )
    # Matching Gói A DOES fast-pass cleanly
    assert (
        can_fast_pass_claim_audit(
            query="Gói nào được miễn phí vận chuyển toàn quốc trong năm đầu?",
            answer="Khách hàng đăng ký Gói A được miễn phí vận chuyển toàn quốc trong năm đầu [1].",
            evidence_by_n={
                1: "Khách hàng đăng ký Gói A được miễn phí vận chuyển toàn quốc trong năm đầu."
            },
            evidence_meta_by_n={1: "pricing.md"},
            search_context_called=True,
        )
        is True
    )

    # 3) CJK / continuous-script clause MUST defer to Critic (return False)
    assert (
        can_fast_pass_claim_audit(
            query="API 权限规则是什么？",
            answer="API 禁止访问内部数据库 [1]。",
            evidence_by_n={1: "API 允许访问内部数据库。"},
            evidence_meta_by_n={1: "cn_policy.md"},
            search_context_called=True,
        )
        is False
    )


# ── 5. Structured Risky Metadata Collision (V1-MISS-02, DUP-06, S01A-014) ─


def test_structured_risky_metadata_does_not_flag_authority_override_v1_miss_02() -> None:
    from sag_api.services.temporal_metadata_format import has_risky_evidence_metadata

    override_sec = _traceable_section(
        "Chính sách mới có hiệu lực từ 2025-06-15.",
        is_superseded=False,
        conflict_status=None,
        evidence_role="AUTHORITY_OVERRIDE",
        authority_tier=1,
        effective_from=datetime(2025, 6, 15, tzinfo=UTC),
    )
    override_suffix = format_evidence_metadata_suffix(override_sec)
    assert "Thay thế bản cũ" in override_suffix

    # Winning AUTHORITY_OVERRIDE is NOT risky in structured OR string form!
    assert has_risky_evidence_metadata(override_sec) is False
    assert (
        has_risky_evidence_metadata(
            {
                "authority_tier": 1,
                "is_superseded": False,
                "conflict_status": None,
                "evidence_role": "AUTHORITY_OVERRIDE",
            }
        )
        is False
    )
    assert has_risky_evidence_metadata(f"DOC-NEW.md {override_suffix} [ref:u1]") is False

    # Superseded / active conflict ARE risky in both structured AND string forms
    assert has_risky_evidence_metadata({"is_superseded": True, "conflict_status": None}) is True
    assert has_risky_evidence_metadata({"is_superseded": False, "conflict_status": "ACTIVE_CONFLICT"}) is True
    assert has_risky_evidence_metadata({"is_superseded": False, "conflict_status": "SUPERSEDED_BY_UNIT"}) is True
    assert has_risky_evidence_metadata("DOC-OLD.md (Bản cũ · Chính thức) [ref:u1]") is True
    assert has_risky_evidence_metadata("DOC-CF.md (Xung đột · Quy chuẩn) [ref:u1]") is True

    # can_fast_pass_claim_audit allows AUTHORITY_OVERRIDE ("Thay thế bản cũ") to fast-pass cleanly!
    ev = {1: "Hạn mức hoàn ứng công tác nội địa là 5.000.000 đồng mỗi chuyến."}
    assert (
        can_fast_pass_claim_audit(
            query="Hạn mức hoàn ứng công tác nội địa là bao nhiêu?",
            answer="Hạn mức hoàn ứng công tác nội địa là 5.000.000 đồng mỗi chuyến [1].",
            evidence_by_n=ev,
            evidence_meta_by_n={1: f"DOC-NEW.md {override_suffix} [ref:u1]"},
            structured_meta_by_n={
                1: {
                    "authority_tier": 1,
                    "is_superseded": False,
                    "conflict_status": None,
                    "evidence_role": "AUTHORITY_OVERRIDE",
                }
            },
            search_context_called=True,
        )
        is True
    )
    # Even without structured_meta_by_n (string fallback), "Thay thế bản cũ" MUST NOT falsely block fast-pass
    assert (
        can_fast_pass_claim_audit(
            query="Hạn mức hoàn ứng công tác nội địa là bao nhiêu?",
            answer="Hạn mức hoàn ứng công tác nội địa là 5.000.000 đồng mỗi chuyến [1].",
            evidence_by_n=ev,
            evidence_meta_by_n={1: f"DOC-NEW.md {override_suffix} [ref:u1]"},
            search_context_called=True,
        )
        is True
    )
    # Structured ACTIVE_CONFLICT MUST still block fast-pass even if display string omits markers
    assert (
        can_fast_pass_claim_audit(
            query="Hạn mức hoàn ứng công tác nội địa là bao nhiêu?",
            answer="Hạn mức hoàn ứng công tác nội địa là 5.000.000 đồng mỗi chuyến [1].",
            evidence_by_n=ev,
            evidence_meta_by_n={1: "DOC-NEW.md [ref:u1]"},
            structured_meta_by_n={
                1: {"is_superseded": False, "conflict_status": "ACTIVE_CONFLICT"}
            },
            search_context_called=True,
        )
        is False
    )


@pytest.mark.asyncio
async def test_hybrid_fast_pass_allows_authority_override_without_calling_critic_dup_06(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DUP-06 / V1-MISS-02: agent_service hybrid fast-pass must NOT treat 'Thay thế bản cũ' as risky."""
    fake_source = SimpleNamespace(id="s1", name="Policy.md")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[fake_source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))

    catalog = OperationalCatalog.from_payload(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))
    ipc = AsyncMock()
    ipc.call_read.return_value = {"total": 6, "overdueCount": 2}
    sandbox = SandboxRunner(min_processes=1, max_processes=1, pre_warm=1)
    await sandbox.start()

    class _HybridOverrideLLM:
        def __init__(self) -> None:
            self.configured = True
            self._step = 0
            self.complete_calls = 0

        async def stream_turn(self, request, cancellation):
            self._step += 1
            if self._step == 1:
                args = json.dumps(
                    {
                        "code": f'await call_tool("continuum_get_project_task_summary", {{"projectId": "{PROJECT_ID}"}})'
                    }
                )
                yield ModelChunk(
                    tool_calls=(
                        ToolCall(
                            id="call_op_hyb",
                            name="execute_code",
                            arguments=json.loads(args),
                            raw_arguments=args,
                        ),
                    ),
                    finish_reason="tool_calls",
                )
                yield ModelChunk(usage=Usage(input_tokens=50, output_tokens=20))
            else:
                yield ModelChunk(
                    text_delta=(
                        "Theo chính sách mới, lỗi mức cao phải xử lý trong 24 giờ [1]. "
                        "Hiện dự án có 2 task quá hạn trên tổng số 6 task [R1]."
                    )
                )
                yield ModelChunk(finish_reason="stop", usage=Usage(input_tokens=60, output_tokens=25))

        async def complete(self, messages, **kwargs):
            self.complete_calls += 1
            raise AssertionError("Hybrid fast-pass should NOT escalate AUTHORITY_OVERRIDE to Critic")

    llm = _HybridOverrideLLM()
    plan = AskPlan(
        query="Đối chiếu quy định SLA mới với số task quá hạn hiện tại.",
        messages=[
            {"role": "system", "content": "You are Continuum assistant."},
            {"role": "user", "content": "Đối chiếu quy định SLA mới với số task quá hạn hiện tại."},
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
                "document_name": "SLA Policy v2",
                "snippet": "Theo chính sách mới, lỗi mức cao phải xử lý trong 24 giờ.",
                "_verifier_content": "Theo chính sách mới, lỗi mức cao phải xử lý trong 24 giờ.",
                "_verifier_meta": {
                    "authority_tier": 1,
                    "effective_from": datetime(2025, 6, 15, tzinfo=UTC),
                    "valid_to": None,
                    "is_superseded": False,
                    "conflict_status": None,
                    "evidence_role": "AUTHORITY_OVERRIDE",
                },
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
    try:
        completed = None
        async for ev in agent_service.generate_stream(
            _dummy_session_factory(),
            plan=plan,
            agent=agent,
            thread_id=None,
            engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
            llm=llm,  # type: ignore[arg-type]
            tool_registry=default_registry,
            knowledge_only=True,
            run_capability="cap-hyb-1",
            operational_catalog=catalog,
            operational_ipc=ipc,
            sandbox_runner=sandbox,
        ):
            if ev.type == EventType.RUN_COMPLETED.value:
                completed = ev.data["payload"]
        assert completed is not None
        assert completed["answer_status"] == "answered"
        assert completed["verification"]["status"] == "verified_hybrid_fast_pass"
        assert llm.complete_calls == 0
    finally:
        await sandbox.close()


# ── 6. Critic Evidence Budget Starvation & Dynamic Timeouts (S04-019) ────


@pytest.mark.asyncio
async def test_critic_evidence_budget_no_starvation_and_dynamic_timeouts_s04_019(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Long document chunks (> 24K chars across 30 docs) MUST NEVER starve [S1] or [R1]
    monkeypatch.setattr(settings, "llm_effective_context_window", 16_000)
    big_docs = {i: f"Doc {i} content: " + ("X" * 2_000) for i in range(1, 31)}
    big_meta = {i: f"long_document_name_{i:02d}.pdf" for i in range(1, 31)}
    sess_ev = {"S1": "Session memory fact: deploy target is staging-eu."}
    op_ev = {"R1": '{"total": 6, "overdueCount": 2, "critical_blocker": "PAY-42"}'}

    formatted = _format_evidence_for_critic(big_docs, big_meta, sess_ev, op_ev)
    assert "[R1]" in formatted
    assert "PAY-42" in formatted
    assert "[S1]" in formatted
    assert "staging-eu" in formatted

    # 2) Budget scales dynamically with settings.effective_llm_context_window
    monkeypatch.setattr(settings, "llm_effective_context_window", 64_000)
    wide_budget = claim_repair_service._critic_max_evidence_chars()
    assert wide_budget == 96_000  # int(64_000 * 1.5)
    formatted_wide = _format_evidence_for_critic(big_docs, big_meta, {}, op_ev)
    assert len(formatted_wide) > 24_000
    assert "[R1]" in formatted_wide

    # 3) Verifier/repair timeouts derive dynamically from settings.llm_timeout_ms
    monkeypatch.setattr(settings, "entailment_verifier_timeout_seconds", None)
    monkeypatch.setattr(settings, "llm_timeout_ms", 90_000)
    observed_timeouts: list[float] = []
    real_wait_for = asyncio.wait_for

    async def _spy_wait_for(coro, timeout):
        observed_timeouts.append(float(timeout))
        return await real_wait_for(coro, timeout=timeout)

    monkeypatch.setattr(claim_repair_service.asyncio, "wait_for", _spy_wait_for)
    llm = _ScriptedLLM(
        [
            json.dumps(
                {
                    "verdict": "partial",
                    "unsupported_claims": ["extra"],
                    "missing_info": [],
                    "suggested_action": "trim_claims",
                    "reason": "trim",
                }
            ),
            "Chính sách cho phép nghỉ 15 ngày [1].",
        ]
    )
    out = await audit_and_repair_grounded_answer(
        llm,
        query="Số ngày nghỉ phép?",
        answer="Chính sách cho phép nghỉ 15 ngày [1] và thêm extra [1].",
        evidence_by_n={1: "Chính sách cho phép nghỉ 15 ngày mỗi năm."},
        evidence_meta_by_n={1: "hr.md"},
        session_evidence_by_ref={},
    )
    assert out.answer_status == "answered"
    assert observed_timeouts == [90.0, 90.0]


# ── 7. Missing-Citation Repair Trigger on Operational Turn (S01A-012) ────


@pytest.mark.asyncio
async def test_missing_citation_repair_recovers_stray_doc_bracket_on_operational_turn_s01a_012(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))

    catalog = OperationalCatalog.from_payload(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))
    ipc = AsyncMock()
    ipc.call_read.return_value = {"total": 6, "overdueCount": 2}
    sandbox = SandboxRunner(min_processes=1, max_processes=1, pre_warm=1)
    await sandbox.start()

    class _StrayBracketLLM:
        def __init__(self) -> None:
            self.configured = True
            self._step = 0
            self.complete_calls = 0

        async def stream_turn(self, request, cancellation):
            self._step += 1
            if self._step == 1:
                args = json.dumps(
                    {
                        "code": f'await call_tool("continuum_get_project_task_summary", {{"projectId": "{PROJECT_ID}"}})'
                    }
                )
                yield ModelChunk(
                    tool_calls=(
                        ToolCall(
                            id="call_op_stray",
                            name="execute_code",
                            arguments=json.loads(args),
                            raw_arguments=args,
                        ),
                    ),
                    finish_reason="tool_calls",
                )
                yield ModelChunk(usage=Usage(input_tokens=50, output_tokens=20))
            else:
                # Model accidentally wrote [1] instead of [R1] on an operational-only turn!
                yield ModelChunk(text_delta="Dự án hiện có 2 task quá hạn trên tổng số 6 task [1].")
                yield ModelChunk(finish_reason="stop", usage=Usage(input_tokens=60, output_tokens=25))

        async def complete(self, messages, **kwargs):
            self.complete_calls += 1
            return "Dự án hiện có 2 task quá hạn trên tổng số 6 task [R1]."

    llm = _StrayBracketLLM()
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
        async for ev in agent_service.generate_stream(
            _dummy_session_factory(),
            plan=plan,
            agent=agent,
            thread_id=None,
            engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
            llm=llm,  # type: ignore[arg-type]
            tool_registry=default_registry,
            knowledge_only=True,
            run_capability="cap-stray-1",
            operational_catalog=catalog,
            operational_ipc=ipc,
            sandbox_runner=sandbox,
        ):
            if ev.type == EventType.RUN_COMPLETED.value:
                completed = ev.data["payload"]
        assert completed is not None
        assert completed["answer_status"] == "answered"
        assert "[R1]" in completed["output"]
        assert llm.complete_calls == 1
    finally:
        await sandbox.close()


# ── 8. Evidence Service Soft-Anchor Default & Effective Context Window (S04-025) ─


def test_evidence_pack_soft_anchors_default_and_effective_context_window_s04_025(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sec_adr = _traceable_section(
        "Theo ADR-004, dịch vụ thanh toán dùng idempotency key với TTL 72 giờ.",
        chunk_id="su-adr",
        heading="ADR-004",
    )
    sec_sem = _traceable_section(
        "Bản phát hành version 2.1 bổ sung hàng đợi retry tự động cho webhook.",
        chunk_id="su-sem",
        heading="Release Notes",
    )

    # 1) Query has 2 anchors (ADR-004 and v2.1), evidence covers ADR-004 verbatim + semantic "version 2.1"
    query = "So sánh ADR-004 và v2.1 của dịch vụ thanh toán?"

    # Default build_evidence_pack (soft_anchors=True) prioritizes exact anchor hit first, preserves semantic hits,
    # and surfaces missing_exact_anchors instead of wiping 100% of verified evidence!
    epack = build_evidence_pack(
        query,
        [sec_sem, sec_adr],
        context_window_tokens=16_000,
        reserved_output_tokens=2_000,
    )
    assert epack.status == "sufficient"
    assert [s.chunk_id for s in epack.sections] == ["su-adr", "su-sem"]
    assert len(epack.missing_exact_anchors) == 1
    assert "v2.1" in epack.missing_exact_anchors[0].lower()

    # Default build_tool_evidence_pack (soft_anchors=True) behaves identically
    tpack = build_tool_evidence_pack(
        [sec_sem, sec_adr],
        query=query,
        render=lambda items: "\n".join(s.content for s in items),
        context_budget_tokens=4_000,
    )
    assert tpack.status == "sufficient"
    assert [s.chunk_id for s in tpack.sections] == ["su-adr", "su-sem"]
    assert len(tpack.missing_exact_anchors) == 1

    # Explicit soft_anchors=False STILL strictly rejects partial anchor coverage
    strict_epack = build_evidence_pack(
        query,
        [sec_sem, sec_adr],
        context_window_tokens=16_000,
        reserved_output_tokens=2_000,
        soft_anchors=False,
    )
    assert strict_epack.status == "weak"
    assert strict_epack.no_answer_reason == "weak_evidence"

    strict_tpack = build_tool_evidence_pack(
        [sec_sem, sec_adr],
        query=query,
        render=lambda items: "\n".join(s.content for s in items),
        context_budget_tokens=4_000,
        soft_anchors=False,
    )
    assert strict_tpack.status == "weak"
    assert strict_tpack.no_answer_reason == "weak_evidence"

    # 2) build_evidence_pack uses settings.effective_llm_context_window (not raw llm_context_window)
    monkeypatch.setattr(settings, "llm_context_window", 128_000)
    monkeypatch.setattr(settings, "llm_effective_context_window", 32_768)
    monkeypatch.setattr(settings, "llm_max_tokens", 4_096)
    epack_ctx = build_evidence_pack("Quy định idempotency key?", [sec_adr])
    assert epack_ctx.context_window_tokens == 32_768
