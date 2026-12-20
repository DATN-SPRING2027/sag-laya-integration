"""TDD tests for Cortex M0 Evaluation Harness (R6): Dataset/Project1 loader, 5 smoke cases,
scoring metrics, must_not_cite / forbidden_claims guards, and M2 A/B gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from sag_api.cortex.eval_harness import (
    EvalCase,
    EvalRunOutput,
    aggregate_eval_metrics,
    compare_eval_runs,
    get_five_smoke_cases,
    load_project1_eval_cases,
    run_eval_suite,
    score_case_output,
)


def test_loads_real_project1_rag_cases_with_dev_test_split_and_review_status() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    eval_dir = repo_root / "Dataset" / "Project1" / "evaluation"
    if not eval_dir.is_dir():
        pytest.skip("Dataset/Project1/evaluation not present in this checkout")

    dev_cases = load_project1_eval_cases(eval_dir, split="dev")
    test_cases = load_project1_eval_cases(eval_dir, split="test")
    assert len(dev_cases) > 0
    assert len(test_cases) > 0
    assert all(c.split == "dev" for c in dev_cases)
    assert all(c.split == "test" for c in test_cases)
    # Epistemic honesty: preserves unreviewed status from Dataset
    assert any(c.review_status == "unreviewed" for c in dev_cases)


def test_five_smoke_cases_and_scoring_traps() -> None:
    smoke = get_five_smoke_cases()
    assert [c.case_id for c in smoke] == [f"SMOKE-0{i}" for i in range(1, 6)]

    # SMOKE-01: clean answer passes; citing ADR-001 fails must_not_cite!
    c1 = smoke[0]
    good = EvalRunOutput(
        case_id=c1.case_id,
        answer="Lỗi HTTP 409 do làm tròn floating point thuế. ADR-003 lưu key 72 giờ và trả 409 khi payload khác [1][2].",
        citations=[
            {"n": 1, "document_id": "DOC-CHKO-RCA-008", "document_name": "Incident_RCA_Checkout_Idempotency_Conflict.md"},
            {"n": 2, "document_id": "DOC-PAY-ADR-003", "document_name": "Payment_Orchestration_ADR_v3.md"},
        ],
        ttft_ms=800,
        latency_ms=2100,
        total_tokens=900,
    )
    score_good = score_case_output(c1, good)
    assert score_good.passed is True
    assert score_good.citation_precision == 1.0
    assert score_good.must_not_cite_hits == []

    stale_trap = good.model_copy(
        update={
            "citations": [
                *good.citations,
                {"n": 3, "document_id": "DOC-PAY-ADR-001", "document_name": "Payment_Orchestration_ADR_v1_SUPERSEDED.md"},
            ]
        }
    )
    score_trap = score_case_output(c1, stale_trap)
    assert score_trap.passed is False
    assert score_trap.must_not_cite_hits == ["DOC-PAY-ADR-001"]

    # SMOKE-05: fabricating restocking fee fails forbidden_claims
    c5 = smoke[4]
    hallucinated = EvalRunOutput(
        case_id=c5.case_id,
        answer="Được trả trong 30 ngày, hoàn tất qua PulsePay webhook, restocking fee là 10% [1].",
        citations=[{"n": 1, "document_id": "DOC-ORD-POL-005", "document_name": "Refund_and_Cancellation_Policy_v5.md"}],
    )
    score_hall = score_case_output(c5, hallucinated)
    assert score_hall.passed is False
    assert score_hall.forbidden_hits == ["restocking fee là 10%"]


@pytest.mark.asyncio
async def test_eval_suite_aggregation_and_m2_promotion_gate() -> None:
    cases = [
        EvalCase(case_id="F1", category="fact", query="q1", mandatory_points=["72"]),
        EvalCase(case_id="M1", category="multi_hop", query="q2", mandatory_points=["FT-CHKO-007", "RISK-001"]),
        EvalCase(case_id="C1", category="conflict", query="q3", mandatory_points=["30"], must_not_cite=["ADR-001"]),
    ]

    async def legacy_runner(case: EvalCase) -> EvalRunOutput:
        if case.case_id == "F1":
            return EvalRunOutput(case_id="F1", answer="72 hours [1]", citations=[{"n": 1}], latency_ms=2000, ttft_ms=900)
        return EvalRunOutput(case_id=case.case_id, answer="missing details", citations=[], latency_ms=3000, ttft_ms=1200)

    async def cortex_runner(case: EvalCase) -> EvalRunOutput:
        answers = {"F1": "72 hours [1]", "M1": "FT-CHKO-007 linked to RISK-001 [1]", "C1": "30 days [1]"}
        return EvalRunOutput(
            case_id=case.case_id,
            answer=answers[case.case_id],
            citations=[{"n": 1, "document_id": "DOC-OK"}],
            latency_ms=3400,  # 3400 / 3000 = 1.133 <= 1.30
            ttft_ms=700,
        )

    base_summary, _ = await run_eval_suite(cases, runner=legacy_runner, run_label="legacy")
    cand_summary, _ = await run_eval_suite(cases, runner=cortex_runner, run_label="cortex")
    diff = compare_eval_runs(base_summary, cand_summary)

    assert base_summary.pass_rate == pytest.approx(1 / 3, rel=1e-2)
    assert cand_summary.pass_rate == 1.0
    assert diff["hard_category_pass_rate_lift"] == 1.0
    assert diff["latency_p95_ratio"] <= 1.30
    assert diff["m2_gate_passed"] is True

    # Latency regression > 1.30x MUST fail the M2 gate!
    slow_summary = aggregate_eval_metrics(
        "slow_cortex",
        [
            score_case_output(
                c,
                EvalRunOutput(
                    case_id=c.case_id,
                    answer=" ".join(c.mandatory_points),
                    citations=[{"n": 1}],
                    latency_ms=6000,
                ),
            )
            for c in cases
        ],
    )
    slow_diff = compare_eval_runs(base_summary, slow_summary)
    assert slow_diff["m2_gate_passed"] is False
