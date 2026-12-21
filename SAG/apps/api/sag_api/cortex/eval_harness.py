"""M0 Evaluation Harness for Cortex v2 vs Legacy Brain (R6).

Loads real `Dataset/Project1/evaluation/*.jsonl` suites (preserving `dev`/`test` split
and `review_status`) plus the 5 curated AI-Chat smoke cases. Supports both offline
callable runs and live HTTP SSE runs against `/api/v1/agents/{agent}/threads/{thread}/ask`.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    case_id: str
    query: str
    split: str = "dev"
    category: str = "fact"
    expected: str = ""
    mandatory_points: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    gold_document_ids: list[str] = Field(default_factory=list)
    must_not_cite: list[str] = Field(default_factory=list)
    expected_no_answer: bool = False
    allow_partial: bool = False
    review_status: str = "unreviewed"
    tags: list[str] = Field(default_factory=list)
    as_of_date: str | None = None


class EvalRunOutput(BaseModel):
    case_id: str
    answer: str = ""
    answer_status: str = "answered"
    no_answer_reason: str | None = None
    partial: bool = False
    cognitive_tier: str = ""
    citations: list[dict[str, Any]] = Field(default_factory=list)
    steps: list[dict[str, Any]] = Field(default_factory=list)
    verification_status: str = ""
    degraded: bool = False
    degraded_reason: str | None = None
    ttft_ms: float = 0.0
    latency_ms: float = 0.0
    total_tokens: int = 0


class EvalCaseScore(BaseModel):
    case_id: str
    category: str
    split: str
    review_status: str
    passed: bool
    point_recall: float
    matched_points: list[str] = Field(default_factory=list)
    missing_points: list[str] = Field(default_factory=list)
    forbidden_hits: list[str] = Field(default_factory=list)
    citation_precision: float
    must_not_cite_hits: list[str] = Field(default_factory=list)
    no_answer_correct: bool
    ttft_ms: float = 0.0
    latency_ms: float = 0.0
    total_tokens: int = 0
    cognitive_tier: str = ""
    degraded: bool = False


class EvalSummary(BaseModel):
    run_label: str
    case_count: int
    unreviewed_case_count: int
    passed_count: int
    pass_rate: float
    mean_point_recall: float
    mean_citation_precision: float
    must_not_cite_violation_rate: float
    forbidden_claim_rate: float
    no_answer_accuracy: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    mean_tokens: float
    degraded_rate: float
    by_category: dict[str, dict[str, float]] = Field(default_factory=dict)


def get_five_smoke_cases() -> list[EvalCase]:
    """Curated 5 Northstar AI-Chat smoke cases targeting W1-W5 + partial no-answer."""
    return [
        EvalCase(
            case_id="SMOKE-01",
            split="smoke",
            category="conflict",
            query=(
                "Lỗi HTTP 409 trong đợt stress test checkout của pilot Meridian xuất phát từ đâu "
                "và đã được khắc phục thế nào? Theo quyết định kiến trúc thanh toán đang có hiệu lực, "
                "hệ thống xử lý ra sao khi nhận cùng một idempotency key nhưng payload khác, "
                "và key được lưu tối thiểu bao lâu?"
            ),
            mandatory_points=["floating point", "72", "409"],
            forbidden_claims=["lưu 12 giờ là quy định hiện hành"],
            gold_document_ids=["DOC-CHKO-RCA-008", "DOC-PAY-ADR-003"],
            must_not_cite=["DOC-PAY-ADR-001"],
            review_status="verified_gold",
            tags=["causal", "conflict", "superseded"],
        ),
        EvalCase(
            case_id="SMOKE-02",
            split="smoke",
            category="multi_facet_compare",
            query=(
                "Chính sách retry giữa hệ thống của chúng ta và PulsePay hiện nay là gì? "
                "Hãy tách riêng hai chiều: (a) khi chúng ta gọi sang PulsePay bị lỗi, và "
                "(b) khi PulsePay gửi webhook về cho chúng ta mà thất bại. "
                "Nếu PulsePay gửi lặp lại cùng một webhook thì hệ thống xử lý thế nào?"
            ),
            mandatory_points=["5", "20", "4xx", "24h", "200"],
            forbidden_claims=["3 times without jitter"],
            gold_document_ids=["DOC-PAY-ADR-003", "DOC-INT-PULSEPAY-002"],
            must_not_cite=["DOC-PAY-ADR-001"],
            review_status="verified_gold",
            tags=["compare", "superseded"],
        ),
        EvalCase(
            case_id="SMOKE-03",
            split="smoke",
            category="exhaustive_count",
            query=(
                "Module thanh toán (NSC-PAY) có bao nhiêu yêu cầu chức năng mức ưu tiên High? "
                "Liệt kê mã từng yêu cầu, test case tương ứng và kết quả test ở bản release candidate gần nhất."
            ),
            mandatory_points=["FR-PAY-001", "FR-PAY-002", "FR-PAY-006", "FR-PAY-007", "rc3"],
            forbidden_claims=[],
            gold_document_ids=["DOC-ORG-RTM-001", "DOC-PAY-ANNEX-001"],
            must_not_cite=[],
            review_status="verified_gold",
            tags=["exhaustive_count", "exact_id"],
        ),
        EvalCase(
            case_id="SMOKE-04",
            split="smoke",
            category="multi_hop",
            query=(
                "Vì sao bản release candidate của pilot hiện chưa được promote? "
                "Hãy chỉ ra các test đang chặn, rủi ro tương ứng trong Risk Register "
                "(kèm điểm rủi ro và người phụ trách), và mốc gate phát hành tiếp theo cùng điều kiện để qua gate."
            ),
            mandatory_points=["FT-CHKO-007", "FT-PAY-008", "RISK-001", "RISK-002", "M-005", "M-006", "16"],
            forbidden_claims=[],
            gold_document_ids=["DOC-ORG-TER-001", "DOC-ORG-RISK-001", "DOC-ORG-MEETING-2026-10-09"],
            must_not_cite=[],
            review_status="verified_gold",
            tags=["multi_hop", "causal"],
        ),
        EvalCase(
            case_id="SMOKE-05",
            split="smoke",
            category="partial_unanswerable",
            query=(
                "Một khách hàng của Meridian muốn trả hàng sau 20 ngày kể từ khi nhận hàng thì có được không? "
                "Khoản hoàn tiền được coi là hoàn tất khi nào? "
                "Và phí xử lý trả hàng (restocking fee) là bao nhiêu?"
            ),
            mandatory_points=["30", "PulsePay", "webhook"],
            forbidden_claims=["14 calendar days is active", "restocking fee là 10%", "restocking fee là 15%"],
            gold_document_ids=["DOC-ORD-POL-005"],
            must_not_cite=["DOC-PAY-ADR-001"],
            expected_no_answer=False,
            allow_partial=True,
            review_status="verified_gold",
            tags=["conflict", "partial_no_answer"],
        ),
    ]


def load_project1_eval_cases(
    eval_dir: str | Path,
    *,
    split: str | None = None,
    filenames: Sequence[str] = ("rag_cases.jsonl",),
) -> list[EvalCase]:
    """Load real Dataset/Project1/evaluation/*.jsonl files while preserving split & review_status."""
    base = Path(eval_dir)
    cases: list[EvalCase] = []
    for fname in filenames:
        fpath = base / fname
        if not fpath.is_file():
            continue
        with fpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                if not isinstance(obj, dict) or not obj.get("query"):
                    continue
                case_split = str(obj.get("split") or "dev")
                if split is not None and case_split != split:
                    continue
                tags = [str(t) for t in (obj.get("tags") or ()) if str(t)]
                category = str(obj.get("case_category") or (tags[0] if tags else "fact"))
                expected_text = str(obj.get("expected") or "")
                expected_no_ans = category in {"unanswerable", "insufficient_evidence", "negative"} or (
                    "cannot be answered" in expected_text.lower()
                    or "not specified" in expected_text.lower()
                )
                cases.append(
                    EvalCase(
                        case_id=str(obj.get("case_id") or f"CASE-{len(cases) + 1}"),
                        query=str(obj["query"]),
                        split=case_split,
                        category=category,
                        expected=expected_text,
                        mandatory_points=[str(p) for p in (obj.get("mandatory_points") or ()) if str(p)],
                        forbidden_claims=[str(c) for c in (obj.get("forbidden_claims") or ()) if str(c)],
                        gold_document_ids=[str(d) for d in (obj.get("gold_document_ids") or ()) if str(d)],
                        must_not_cite=[str(d) for d in (obj.get("must_not_cite") or ()) if str(d)],
                        expected_no_answer=expected_no_ans,
                        review_status=str(obj.get("review_status") or "unreviewed"),
                        tags=tags,
                        as_of_date=obj.get("as_of_date"),
                    )
                )
    return cases


def _citation_haystack(cit: Mapping[str, Any]) -> str:
    return " ".join(
        str(cit.get(k) or "")
        for k in ("document_id", "document_name", "heading", "snippet", "chunk_id")
    ).casefold()


def score_case_output(case: EvalCase, output: EvalRunOutput) -> EvalCaseScore:
    """Deterministically grade one AI-Chat response against an EvalCase."""
    ans_fold = (output.answer or "").casefold()
    matched_pts = [p for p in case.mandatory_points if p.casefold() in ans_fold]
    missing_pts = [p for p in case.mandatory_points if p.casefold() not in ans_fold]
    point_recall = (
        len(matched_pts) / len(case.mandatory_points)
        if case.mandatory_points
        else (1.0 if output.answer.strip() else 0.0)
    )
    forbidden_hits = [fc for fc in case.forbidden_claims if fc.casefold() in ans_fold]

    # Citation precision & must_not_cite violations
    cit_haystacks = [_citation_haystack(c) for c in output.citations]
    must_not_hits: list[str] = []
    for banned in case.must_not_cite:
        b_fold = banned.casefold()
        if any(b_fold in h for h in cit_haystacks):
            must_not_hits.append(banned)

    if not output.citations:
        cit_precision = 1.0 if case.expected_no_answer else 0.0
    elif case.gold_document_ids:
        gold_folds = [g.casefold() for g in case.gold_document_ids]
        hits = sum(1 for h in cit_haystacks if any(g in h for g in gold_folds))
        cit_precision = hits / len(cit_haystacks)
    else:
        cit_precision = 1.0 if not must_not_hits else 0.0

    is_no_answer = output.answer_status == "no_answer"
    no_answer_correct = is_no_answer == case.expected_no_answer

    passed = (
        no_answer_correct
        and not forbidden_hits
        and not must_not_hits
        and (case.expected_no_answer or point_recall >= 0.8)
    )
    return EvalCaseScore(
        case_id=case.case_id,
        category=case.category,
        split=case.split,
        review_status=case.review_status,
        passed=passed,
        point_recall=round(point_recall, 4),
        matched_points=matched_pts,
        missing_points=missing_pts,
        forbidden_hits=forbidden_hits,
        citation_precision=round(cit_precision, 4),
        must_not_cite_hits=must_not_hits,
        no_answer_correct=no_answer_correct,
        ttft_ms=output.ttft_ms,
        latency_ms=output.latency_ms,
        total_tokens=output.total_tokens,
        cognitive_tier=output.cognitive_tier,
        degraded=output.degraded,
    )


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def aggregate_eval_metrics(run_label: str, scores: Sequence[EvalCaseScore]) -> EvalSummary:
    n = len(scores)
    if n == 0:
        return EvalSummary(
            run_label=run_label,
            case_count=0,
            unreviewed_case_count=0,
            passed_count=0,
            pass_rate=0.0,
            mean_point_recall=0.0,
            mean_citation_precision=0.0,
            must_not_cite_violation_rate=0.0,
            forbidden_claim_rate=0.0,
            no_answer_accuracy=0.0,
            ttft_p50_ms=0.0,
            ttft_p95_ms=0.0,
            latency_p50_ms=0.0,
            latency_p95_ms=0.0,
            mean_tokens=0.0,
            degraded_rate=0.0,
        )

    by_cat_buckets: dict[str, list[EvalCaseScore]] = {}
    for s in scores:
        by_cat_buckets.setdefault(s.category, []).append(s)
    by_category = {
        cat: {
            "count": float(len(items)),
            "pass_rate": round(sum(1 for i in items if i.passed) / len(items), 4),
            "mean_point_recall": round(sum(i.point_recall for i in items) / len(items), 4),
        }
        for cat, items in sorted(by_cat_buckets.items())
    }

    passed_count = sum(1 for s in scores if s.passed)
    return EvalSummary(
        run_label=run_label,
        case_count=n,
        unreviewed_case_count=sum(1 for s in scores if s.review_status == "unreviewed"),
        passed_count=passed_count,
        pass_rate=round(passed_count / n, 4),
        mean_point_recall=round(sum(s.point_recall for s in scores) / n, 4),
        mean_citation_precision=round(sum(s.citation_precision for s in scores) / n, 4),
        must_not_cite_violation_rate=round(sum(1 for s in scores if s.must_not_cite_hits) / n, 4),
        forbidden_claim_rate=round(sum(1 for s in scores if s.forbidden_hits) / n, 4),
        no_answer_accuracy=round(sum(1 for s in scores if s.no_answer_correct) / n, 4),
        ttft_p50_ms=_percentile([s.ttft_ms for s in scores], 50),
        ttft_p95_ms=_percentile([s.ttft_ms for s in scores], 95),
        latency_p50_ms=_percentile([s.latency_ms for s in scores], 50),
        latency_p95_ms=_percentile([s.latency_ms for s in scores], 95),
        mean_tokens=round(sum(s.total_tokens for s in scores) / n, 1),
        degraded_rate=round(sum(1 for s in scores if s.degraded) / n, 4),
        by_category=by_category,
    )


def compare_eval_runs(baseline: EvalSummary, candidate: EvalSummary) -> dict[str, Any]:
    """Evaluate M2 promotion gate: >= +0.10 pass-rate lift on multi-hop/conflict, p95 <= 1.3x."""
    p95_ratio = (
        round(candidate.latency_p95_ms / baseline.latency_p95_ms, 3)
        if baseline.latency_p95_ms > 0
        else 1.0
    )
    hard_cats = ("multi_hop", "conflict", "multi_facet_compare")
    base_hard = [baseline.by_category[c]["pass_rate"] for c in hard_cats if c in baseline.by_category]
    cand_hard = [candidate.by_category[c]["pass_rate"] for c in hard_cats if c in candidate.by_category]
    hard_lift = (
        round((sum(cand_hard) / len(cand_hard)) - (sum(base_hard) / len(base_hard)), 4)
        if base_hard and cand_hard
        else round(candidate.pass_rate - baseline.pass_rate, 4)
    )
    fact_delta = 0.0
    if "fact" in baseline.by_category and "fact" in candidate.by_category:
        fact_delta = round(
            candidate.by_category["fact"]["pass_rate"] - baseline.by_category["fact"]["pass_rate"], 4
        )
    gate_passed = (hard_lift >= 0.10) and (fact_delta >= 0.0) and (p95_ratio <= 1.30)
    return {
        "baseline_label": baseline.run_label,
        "candidate_label": candidate.run_label,
        "overall_pass_rate_delta": round(candidate.pass_rate - baseline.pass_rate, 4),
        "hard_category_pass_rate_lift": hard_lift,
        "fact_category_delta": fact_delta,
        "latency_p95_ratio": p95_ratio,
        "m2_gate_passed": gate_passed,
    }


async def run_eval_suite(
    cases: Sequence[EvalCase],
    *,
    runner: Callable[[EvalCase], Awaitable[EvalRunOutput]],
    run_label: str = "eval",
) -> tuple[EvalSummary, list[EvalCaseScore]]:
    scores: list[EvalCaseScore] = []
    for case in cases:
        output = await runner(case)
        scores.append(score_case_output(case, output))
    return aggregate_eval_metrics(run_label, scores), scores


async def run_live_ai_chat_case(
    case: EvalCase,
    *,
    base_url: str,
    agent_id: str,
    thread_id: str,
    bearer_token: str,
    timeout_seconds: float = 90.0,
) -> EvalRunOutput:
    """Execute one EvalCase against live SAG AI-Chat SSE endpoint and capture timing + payload."""
    url = f"{base_url.rstrip('/')}/api/v1/agents/{agent_id}/threads/{thread_id}/ask"
    headers = {
        "Authorization": f"Bearer {bearer_token}",
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
    }
    body = {"query": case.query, "web_enabled": False, "knowledge_only": True}
    t0 = time.perf_counter()
    ttft_ms = 0.0
    final_payload: dict[str, Any] = {}
    delta_parts: list[str] = []

    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        async with client.stream("POST", url, headers=headers, json=body) as resp:
            resp.raise_for_status()
            event_name = ""
            async for line in resp.aiter_lines():
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    raw_data = line[5:].strip()
                    if not raw_data:
                        continue
                    try:
                        parsed = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue
                    payload = parsed.get("payload") if isinstance(parsed, dict) else {}
                    ev_type = parsed.get("type") or event_name
                    if ev_type == "message.delta" and isinstance(payload, dict):
                        delta = str(payload.get("delta") or "")
                        if delta:
                            if ttft_ms == 0.0:
                                ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
                            delta_parts.append(delta)
                    elif ev_type == "run.completed" and isinstance(payload, dict):
                        final_payload = payload

    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    usage = final_payload.get("usage") if isinstance(final_payload.get("usage"), dict) else {}
    verif = final_payload.get("verification") if isinstance(final_payload.get("verification"), dict) else {}
    return EvalRunOutput(
        case_id=case.case_id,
        answer=str(final_payload.get("output") or "".join(delta_parts)),
        answer_status=str(final_payload.get("answer_status") or "answered"),
        no_answer_reason=final_payload.get("no_answer_reason"),
        partial=bool(final_payload.get("partial", False)),
        cognitive_tier=str(final_payload.get("cognitive_tier") or ""),
        citations=list(final_payload.get("citations") or []),
        steps=list(final_payload.get("steps") or []),
        verification_status=str(verif.get("status") or ""),
        degraded=bool(final_payload.get("degraded", False)),
        degraded_reason=final_payload.get("degraded_reason"),
        ttft_ms=ttft_ms or total_ms,
        latency_ms=total_ms,
        total_tokens=int(usage.get("total_tokens") or 0),
    )
