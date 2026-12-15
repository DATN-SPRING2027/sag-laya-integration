"""Comprehensive $0.00 deterministic test suite for Wave 3.5 Sprint 3:
- W35-06: Adaptive Claim Critic & Windowed Fast-Pass (incl. all 4 §17 adversarial cases + Wave 3 45-row replay)
- W35-07: Canonical answer_status / answer_disposition & Search FRR reduction (incl. qst_0481/0482/0484 + Agent_Full AbstF1 replay)
- W35-08: Secure Progressive Streaming (DEC-W35-004), Mid-Stream Revocation Cancellation & Latency Instrumentation
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sag_agent import EventType
from sag_api.api.v1 import search as search_api
from sag_api.core.config import settings
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.sag import RetrievedSection, SearchOutcome
from sag_api.schemas.search import GlobalSearchRequest, SearchResponse, SectionOut
from sag_api.services import agent_service
from sag_api.services.agent_domain import AskPlan
from sag_api.services.claim_repair_service import (
    attach_deterministic_citations,
    audit_and_repair_grounded_answer,
    can_fast_pass_claim_audit,
    classify_answer_disposition,
    evaluate_fast_pass_claim_audit,
    verify_progressive_sentence_block,
)
from sag_api.services.evidence_service import _search_prompt_messages
from sag_api.services.retrieval_service import (
    finalize_stream_timings,
    stream_synthesize_search_answer,
    synthesize_search_answer,
)
from sag_api.services.revocation_guard import (
    bump_revocation_epoch,
    reset_local_revocation_state_for_tests,
)
from sag_api.tools import ToolRegistry

_WAVE3_E2E_DIR = Path(
    r"F:\LEARN KÌ 8\ĐATN\WAVE3_AI_RESEARCH_VALIDATION\raw_results\EXP-E2E-STAGE4C-LIVE-20261213"
)


def _principal(project_id: str = "proj-w35") -> VerifiedPrincipal:
    return VerifiedPrincipal(
        subject="user-w35",
        organization_id="org-w35",
        allowed_project_ids=frozenset({project_id}),
        issuer="continuum-test",
        key_id="kid-w35",
        token_id="tok-w35",
        issued_at=1_700_000_000,
        expires_at=1_900_000_000,
        tenant_id="tenant-w35",
    )


def _traceable_section(
    *,
    content: str = "Session access tokens expire after 24 hours by policy. Refresh tokens remain valid for 7 days.",
    doc_name: str = "Auth_Policy_SPEC-001.md",
    version_id: str = "ver-auth-1",
    source_id: str = "src-auth-1",
    project_id: str = "proj-w35",
    conflict_status: str | None = None,
    is_superseded: bool = False,
) -> RetrievedSection:
    return RetrievedSection(
        chunk_id="su-auth-1",
        heading="Token Policy",
        content=content,
        score=0.92,
        source_id=source_id,
        source_config_id="cfg-auth-1",
        document_id="doc-auth-1",
        document_version_id=version_id,
        document_name=doc_name,
        version_no=1,
        page_from=1,
        page_to=1,
        anchor="p1-b1",
        project_id=project_id,
        conflict_status=conflict_status,
        is_superseded=is_superseded,
    )


def _source(source_id: str = "src-auth-1", project_id: str = "proj-w35") -> SimpleNamespace:
    return SimpleNamespace(
        id=source_id,
        name="Security Docs",
        sag_source_config_id="cfg-auth-1",
        project_id=project_id,
    )


# ============================================================================
# W35-06: Adaptive Claim Critic & Windowed Fast-Pass
# ============================================================================


def test_w35_06_windowed_fast_pass_ignores_unrelated_distant_negation_and_direction() -> None:
    """Fix Wave 3 L1137/L1146: distant unrelated negation/direction in the same chunk must not block Fast-Pass."""
    evidence = (
        "Legacy v0 endpoints are not supported in production and queue depths below 500 trigger alerts. "
        "Session access tokens expire after 24 hours for all standard users. "
        "Do not share admin secrets without written approval from security."
    )
    decision = evaluate_fast_pass_claim_audit(
        query="What is the session access token expiry?",
        answer="Session access tokens expire after 24 hours for standard users [1].",
        evidence_by_n={1: evidence},
        evidence_meta_by_n={1: "Auth_Policy.md"},
        structured_meta_by_n={1: {"authority_tier": 1, "is_superseded": False, "conflict_status": None}},
        search_context_called=True,
    )
    assert decision.eligible is True, f"Expected windowed Fast-Pass, got reject_reason={decision.reject_reason}"
    assert decision.reject_reason is None
    assert decision.verified_clauses == 1
    assert can_fast_pass_claim_audit(
        query="What is the session access token expiry?",
        answer="Session access tokens expire after 24 hours for standard users [1].",
        evidence_by_n={1: evidence},
        evidence_meta_by_n={1: "Auth_Policy.md"},
        search_context_called=True,
    )


def test_w35_06_multi_citation_clause_up_to_3_passes_and_4_rejects() -> None:
    """Fix Wave 3 L1106: allow up to 3 citations per clause when 100% grounded in union; reject >=4."""
    ev = {
        1: "The payment gateway enforces a 30-second timeout per checkout request.",
        2: "Retry backoff uses exponential jitter with maximum 3 retries.",
        3: "Circuit breaker opens after 5 consecutive failures in production.",
        4: "Audit logs are archived to cold storage every Sunday.",
    }
    ans_2 = "The payment gateway enforces a 30-second timeout and uses maximum 3 retries [1][2]."
    d2 = evaluate_fast_pass_claim_audit(
        query="Timeout and retry limits?",
        answer=ans_2,
        evidence_by_n=ev,
        search_context_called=True,
    )
    assert d2.eligible is True, f"Expected [1][2] fast-pass, got {d2.reject_reason}"
    assert d2.max_citations_per_clause == 2

    ans_3 = (
        "The payment gateway enforces a 30-second timeout, uses maximum 3 retries, "
        "and the circuit breaker opens after 5 consecutive failures [1][2][3]."
    )
    d3 = evaluate_fast_pass_claim_audit(
        query="Timeout, retry, circuit breaker?",
        answer=ans_3,
        evidence_by_n=ev,
        search_context_called=True,
    )
    assert d3.eligible is True, f"Expected [1][2][3] fast-pass, got {d3.reject_reason}"
    assert d3.max_citations_per_clause == 3

    ans_4 = (
        "The payment gateway enforces a 30-second timeout, 3 retries, 5 consecutive failures, "
        "and archives audit logs every Sunday [1][2][3][4]."
    )
    d4 = evaluate_fast_pass_claim_audit(
        query="All rules?",
        answer=ans_4,
        evidence_by_n=ev,
        search_context_called=True,
    )
    assert d4.eligible is False
    assert d4.reject_reason == "multi_cite_exceeds_cap"


def test_w35_06_artifact_code_grounding_and_effective_date_escalation() -> None:
    """Document codes (DOC-PAY-ADR-003) ground safely; metadata-only effective_from escalates to Tier-2 Critic."""
    ev = {1: "Idempotency keys are hashed from normalized minor-unit integer totals."}
    d_code = evaluate_fast_pass_claim_audit(
        query="How are idempotency keys hashed?",
        answer="Per DOC-PAY-ADR-003, idempotency keys are hashed from normalized minor-unit integer totals [1].",
        evidence_by_n=ev,
        evidence_meta_by_n={1: "DOC-PAY-ADR-003.md (Chính thức · Hiệu lực 2025-06-15)"},
        search_context_called=True,
    )
    assert d_code.eligible is True, f"Expected artifact code grounding to pass, got {d_code.reject_reason}"

    # Effective date present ONLY in header metadata must escalate so Tier-2 Critic verifies temporal semantics
    d_date = evaluate_fast_pass_claim_audit(
        query="When did this policy take effect?",
        answer="Effective 2025-06-15, idempotency keys are hashed from minor-unit integer totals [1].",
        evidence_by_n=ev,
        evidence_meta_by_n={1: "DOC-PAY-ADR-003.md (Chính thức · Hiệu lực 2025-06-15)"},
        search_context_called=True,
    )
    assert d_date.eligible is False
    assert d_date.reject_reason == "suspect_numbers"


def test_w35_06_adversarial_section17_four_examples_and_positive_twins() -> None:
    """Mandatory adversarial regression suite covering ALL 4 Wave 3 §17 examples + positive twins."""
    # Example 1: Negation flip ("Authentication is required" vs "not required")
    ev1_pos = {1: "Authentication is required for all external webhook endpoints."}
    ev1_neg = {1: "Authentication is not required for public healthcheck endpoints."}
    assert (
        evaluate_fast_pass_claim_audit(
            query="Is auth required?",
            answer="Authentication is not required for external webhook endpoints [1].",
            evidence_by_n=ev1_pos,
            search_context_called=True,
        ).eligible
        is False
    )
    assert (
        evaluate_fast_pass_claim_audit(
            query="Is auth required?",
            answer="Authentication is required for public healthcheck endpoints [1].",
            evidence_by_n=ev1_neg,
            search_context_called=True,
        ).eligible
        is False
    )
    assert (
        evaluate_fast_pass_claim_audit(
            query="Is auth required?",
            answer="Authentication is required for external webhook endpoints [1].",
            evidence_by_n=ev1_pos,
            search_context_called=True,
        ).eligible
        is True
    )
    assert (
        evaluate_fast_pass_claim_audit(
            query="Is auth required?",
            answer="Authentication is not required for public healthcheck endpoints [1].",
            evidence_by_n=ev1_neg,
            search_context_called=True,
        ).eligible
        is True
    )

    # Example 2: Numeric substitution ("15 minutes" vs "24 hours")
    ev2 = {1: "The access token timeout is 15 minutes for privileged admin sessions."}
    d2_bad = evaluate_fast_pass_claim_audit(
        query="What is the admin token timeout?",
        answer="The access token timeout is 24 hours for privileged admin sessions [1].",
        evidence_by_n=ev2,
        search_context_called=True,
    )
    assert d2_bad.eligible is False
    assert (
        evaluate_fast_pass_claim_audit(
            query="What is the admin token timeout?",
            answer="The access token timeout is 15 minutes for privileged admin sessions [1].",
            evidence_by_n=ev2,
            search_context_called=True,
        ).eligible
        is True
    )

    # Example 3: Version mismatch ("Version 1" vs "Version 3")
    ev3 = {1: "Production billing currently runs on Version 3 of the webhook schema."}
    d3_bad = evaluate_fast_pass_claim_audit(
        query="Which webhook schema version is active?",
        answer="Production billing currently runs on Version 1 of the webhook schema [1].",
        evidence_by_n=ev3,
        search_context_called=True,
    )
    assert d3_bad.eligible is False
    assert (
        evaluate_fast_pass_claim_audit(
            query="Which webhook schema version is active?",
            answer="Production billing currently runs on Version 3 of the webhook schema [1].",
            evidence_by_n=ev3,
            search_context_called=True,
        ).eligible
        is True
    )

    # Example 4: Asymmetric relation inversion ("A depends on B" vs "B depends on A")
    ev4 = {1: "Service A depends on Service B for ledger reconciliation."}
    d4_bad = evaluate_fast_pass_claim_audit(
        query="How do Service A and Service B relate?",
        answer="Service B depends on Service A for ledger reconciliation [1].",
        evidence_by_n=ev4,
        search_context_called=True,
    )
    assert d4_bad.eligible is False
    assert d4_bad.reject_reason == "asymmetric_relation_inverted"
    assert (
        evaluate_fast_pass_claim_audit(
            query="How do Service A and Service B relate?",
            answer="Service A depends on Service B for ledger reconciliation [1].",
            evidence_by_n=ev4,
            search_context_called=True,
        ).eligible
        is True
    )

    # Bare single-letter A/B inversion too
    ev4_short = {1: "A depends on B during bootstrap."}
    d4_short_bad = evaluate_fast_pass_claim_audit(
        query="Dependency direction?",
        answer="B depends on A during bootstrap [1].",
        evidence_by_n=ev4_short,
        search_context_called=True,
    )
    assert d4_short_bad.eligible is False
    assert d4_short_bad.reject_reason == "asymmetric_relation_inverted"


def test_w35_06_tier0_safety_invariants_never_bypassed() -> None:
    """Tier-0 invariants: ACTIVE_CONFLICT, is_superseded, invalid/session/op citations, flipped comparators, ungrounded tail."""
    ev = {1: "API p95 latency stays below 200 ms under standard production traffic."}
    ans_ok = "API p95 latency stays below 200 ms under standard production traffic [1]."

    # 1) ACTIVE_CONFLICT
    d_conf = evaluate_fast_pass_claim_audit(
        query="Latency?",
        answer=ans_ok,
        evidence_by_n=ev,
        structured_meta_by_n={1: {"conflict_status": "ACTIVE_CONFLICT", "is_superseded": False}},
        search_context_called=True,
    )
    assert d_conf.eligible is False
    assert d_conf.reject_reason == "risky_evidence_metadata"

    # 2) is_superseded
    d_sup = evaluate_fast_pass_claim_audit(
        query="Latency?",
        answer=ans_ok,
        evidence_by_n=ev,
        structured_meta_by_n={1: {"conflict_status": None, "is_superseded": True}},
        search_context_called=True,
    )
    assert d_sup.eligible is False
    assert d_sup.reject_reason == "risky_evidence_metadata"

    # 3) Invalid citation [9] (alone and alongside valid [1])
    d_inv_only = evaluate_fast_pass_claim_audit(
        query="Latency?",
        answer="API p95 latency stays below 200 ms [9].",
        evidence_by_n=ev,
        search_context_called=True,
    )
    assert d_inv_only.eligible is False
    assert d_inv_only.reject_reason in {"invalid_citations", "no_valid_citations"}

    d_inv_mixed = evaluate_fast_pass_claim_audit(
        query="Latency?",
        answer="API p95 latency stays below 200 ms [1][9].",
        evidence_by_n=ev,
        search_context_called=True,
    )
    assert d_inv_mixed.eligible is False
    assert d_inv_mixed.reject_reason == "invalid_citations"

    # 4) Session citation [S1]
    d_sess = evaluate_fast_pass_claim_audit(
        query="Latency?",
        answer="API p95 latency stays below 200 ms [1] [S1].",
        evidence_by_n=ev,
        session_evidence_by_ref={"S1": "Agreed 200 ms."},
        search_context_called=True,
    )
    assert d_sess.eligible is False
    assert d_sess.reject_reason == "session_citations_present"

    # 5) Flipped comparator ("above 200 ms" vs "below 200 ms")
    d_dir = evaluate_fast_pass_claim_audit(
        query="Latency?",
        answer="API p95 latency stays above 200 ms under standard production traffic [1].",
        evidence_by_n=ev,
        search_context_called=True,
    )
    assert d_dir.eligible is False
    assert d_dir.reject_reason == "directional_parity_mismatch"

    # 6) Ungrounded comma predicate tail (subject-echo + fabricated predicate)
    d_tail = evaluate_fast_pass_claim_audit(
        query="Latency?",
        answer="API p95 latency stays below 200 ms under standard production traffic, and automatically triggers emergency kernel failover to Singapore [1].",
        evidence_by_n=ev,
        search_context_called=True,
    )
    assert d_tail.eligible is False


@pytest.mark.skipif(
    not (_WAVE3_E2E_DIR / "per_query_e2e_results.jsonl").exists(),
    reason="Wave 3 Stage 4C local dataset not mounted",
)
def test_w35_06_offline_wave3_stage4c_45_row_and_b6_replay_zero_incorrect_fast_pass() -> None:
    """Offline $0.00 replay over all 45 real Wave 3 Agent_Full+A13 rows and 77 B6 grounded rows."""
    e2e_by_key: dict[tuple[str, str], dict] = {}
    for line in (_WAVE3_E2E_DIR / "per_query_e2e_results.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            e2e_by_key[(rec["system_id"], rec["composite_id"])] = rec

    ckpt_dir = _WAVE3_E2E_DIR / "checkpoints"
    total_agent = 0
    raw_fp = 0
    clean_fp = 0
    incorrect_fp = 0

    for fname in ("raw_agent_Agent_Full.jsonl", "raw_agent_A13_NoGear2Escalation.jsonl"):
        for line in (ckpt_dir / fname).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            total_agent += 1
            rec = json.loads(line)
            resp = rec["response"]
            e2e = e2e_by_key[(rec["system_id"], rec["composite_id"])]
            ans = resp.get("answer_text") or ""
            is_answerable = bool((e2e.get("answer_metrics") or {}).get("is_answerable", True))
            claims = (e2e.get("judge_j1") or {}).get("claims") or []
            has_bad_claim = any(
                str(c.get("label", "")).upper() in {"CONTRADICTED", "UNSUPPORTED"} for c in claims
            )

            sec_by_n: dict[int, str] = {}
            meta_by_n: dict[int, str] = {}
            raw_struct: dict[int, dict] = {}
            clean_struct: dict[int, dict] = {}
            for s in resp.get("sections") or []:
                cn = s.get("citation_n")
                if isinstance(cn, int):
                    sec_by_n[cn] = s.get("content") or ""
                    meta_by_n[cn] = f"{s.get('document_name') or ''} {s.get('heading') or ''} {s.get('effective_from') or ''}".strip()
                    raw_struct[cn] = {
                        "authority_tier": s.get("authority_tier"),
                        "is_superseded": bool(s.get("is_superseded")),
                        "conflict_status": s.get("conflict_status"),
                        "evidence_role": s.get("evidence_role"),
                    }
                    clean_struct[cn] = {
                        "authority_tier": s.get("authority_tier"),
                        "is_superseded": bool(s.get("is_superseded")),
                        "conflict_status": None,
                        "evidence_role": s.get("evidence_role"),
                    }
            for c in resp.get("citations") or []:
                cn = c.get("n")
                if isinstance(cn, int) and cn not in sec_by_n:
                    sec_by_n[cn] = c.get("snippet") or ""
                    meta_by_n[cn] = str(c.get("document_name") or c.get("heading") or "")
                    raw_struct[cn] = {"is_superseded": bool(c.get("is_superseded"))}
                    clean_struct[cn] = {"is_superseded": bool(c.get("is_superseded"))}

            d_raw = evaluate_fast_pass_claim_audit(
                query=e2e.get("question", ""),
                answer=ans,
                evidence_by_n=sec_by_n,
                evidence_meta_by_n=meta_by_n,
                structured_meta_by_n=raw_struct,
                search_context_called=True,
            )
            d_clean = evaluate_fast_pass_claim_audit(
                query=e2e.get("question", ""),
                answer=ans,
                evidence_by_n=sec_by_n,
                evidence_meta_by_n=meta_by_n,
                structured_meta_by_n=clean_struct,
                search_context_called=True,
            )
            if d_raw.eligible:
                raw_fp += 1
            if d_clean.eligible:
                clean_fp += 1
                if (not is_answerable) or has_bad_claim:
                    incorrect_fp += 1

    assert total_agent == 45
    assert raw_fp == 0  # 100% strict ACTIVE_CONFLICT safety enforcement
    assert clean_fp >= 3  # Strictly improves over Wave 3 0/45 baseline on clean post-W35-05 metadata
    assert incorrect_fp == 0  # 0% incorrect fast-pass on any unanswerable/unsupported/contradicted row

    # B6 77 grounded rows check
    b6_total = 0
    b6_fp = 0
    b6_bad = 0
    for line in (ckpt_dir / "raw_search_B6.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        resp = rec["response"]
        if resp.get("answer_status") != "answered":
            continue
        b6_total += 1
        e2e = e2e_by_key[(rec["system_id"], rec["composite_id"])]
        claims = (e2e.get("judge_j1") or {}).get("claims") or []
        has_bad = any(str(c.get("label", "")).upper() in {"CONTRADICTED", "UNSUPPORTED"} for c in claims)
        sec_by_n = {
            s["citation_n"]: s.get("content") or ""
            for s in (resp.get("sections") or [])
            if isinstance(s.get("citation_n"), int)
        }
        meta_by_n = {
            s["citation_n"]: f"{s.get('document_name') or ''} {s.get('heading') or ''}"
            for s in (resp.get("sections") or [])
            if isinstance(s.get("citation_n"), int)
        }
        dec = evaluate_fast_pass_claim_audit(
            query=e2e.get("question", ""),
            answer=resp.get("answer_text") or "",
            evidence_by_n=sec_by_n,
            evidence_meta_by_n=meta_by_n,
            structured_meta_by_n={},
            search_context_called=True,
        )
        if dec.eligible:
            b6_fp += 1
            if has_bad or not (e2e.get("answer_metrics") or {}).get("is_answerable", True):
                b6_bad += 1
    assert b6_total == 77
    assert b6_fp >= 14  # >= 2.8x over 5/77 baseline
    assert b6_bad == 0


# ============================================================================
# W35-07: Canonical answer_status / answer_disposition & Search FRR Reduction
# ============================================================================


@pytest.mark.asyncio
async def test_w35_07_canonical_answer_disposition_matrix() -> None:
    """Verify all 4 dispositions + substantive negative policy finding (zero over-abstention)."""
    ev = {1: "Session access tokens expire after 24 hours. Sharing credentials with third parties is prohibited."}

    # 1) answered
    d_ans = classify_answer_disposition(
        query="What is the token TTL?",
        answer="Session access tokens expire after 24 hours [1].",
        evidence_by_n=ev,
    )
    assert d_ans.disposition == "answered"

    # 2) Substantive negative policy finding -> MUST stay answered!
    d_neg_policy = classify_answer_disposition(
        query="Can engineers share credentials with contractors?",
        answer="No, sharing credentials with third parties is strictly prohibited [1].",
        evidence_by_n=ev,
    )
    assert d_neg_policy.disposition == "answered"

    # 3) partial_answered
    d_part = classify_answer_disposition(
        query="What is the token TTL and what is the hardware HSM model?",
        answer=(
            "Session access tokens expire after 24 hours [1]. "
            "However, the provided documents do not specify the hardware HSM model."
        ),
        evidence_by_n=ev,
    )
    assert d_part.disposition == "partial_answered"

    # 4) cited_abstention -> short-circuits audit_and_repair_grounded_answer to no_answer with 0 LLM calls!
    cited_abs_text = (
        "Based on the available documents, there is no information about the enterprise SLA penalty fee. "
        "Document [1] only specifies that session access tokens expire after 24 hours."
    )
    d_ca = classify_answer_disposition(
        query="What is the enterprise SLA penalty fee?",
        answer=cited_abs_text,
        evidence_by_n=ev,
    )
    assert d_ca.disposition == "cited_abstention"

    critic_never_called = AsyncMock(side_effect=AssertionError("LLM critic should not be needed for deterministic cited_abstention"))
    outcome = await audit_and_repair_grounded_answer(
        SimpleNamespace(configured=True, complete=critic_never_called),
        query="What is the enterprise SLA penalty fee?",
        answer=cited_abs_text,
        evidence_by_n=ev,
        evidence_meta_by_n={},
        session_evidence_by_ref={},
    )
    critic_never_called.assert_not_called()
    assert outcome.answer_status == "no_answer"
    assert outcome.no_answer_reason == "insufficient_evidence"
    assert outcome.answer_disposition == "cited_abstention"
    assert outcome.abstention_explanation == cited_abs_text

    # 5) pure_abstention
    d_pa = classify_answer_disposition(
        query="What is the office Wi-Fi password?",
        answer="The provided knowledge base does not contain sufficient evidence to answer this question.",
        evidence_by_n=ev,
    )
    assert d_pa.disposition == "pure_abstention"


@pytest.mark.skipif(
    not (_WAVE3_E2E_DIR / "per_query_e2e_results.jsonl").exists(),
    reason="Wave 3 Stage 4C local dataset not mounted",
)
def test_w35_07_offline_wave3_qst_0481_0482_0484_and_agent_full_abstf1_replay() -> None:
    """Replay Wave 3 Agent_Full (30 rows): qst_0481/0482/0484 become cited_abstention -> AbstF1 >= 0.90."""
    e2e_by_cid = {}
    for line in (_WAVE3_E2E_DIR / "per_query_e2e_results.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["system_id"] == "Agent_Full":
            e2e_by_cid[r["composite_id"]] = r

    tp = fp = fn = 0
    false_abstentions_on_answerable = 0
    seen_targets: dict[str, str] = {}

    for line in (_WAVE3_E2E_DIR / "checkpoints" / "raw_agent_Agent_Full.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cid = rec["composite_id"]
        resp = rec["response"]
        e2e = e2e_by_cid[cid]
        is_answerable = bool((e2e.get("answer_metrics") or {}).get("is_answerable", True))
        sec_by_n = {
            s["citation_n"]: s.get("content") or ""
            for s in (resp.get("sections") or [])
            if isinstance(s.get("citation_n"), int)
        }
        disp = classify_answer_disposition(
            query=e2e.get("question", ""),
            answer=resp.get("answer_text") or "",
            evidence_by_n=sec_by_n,
        )
        if cid.endswith(("qst_0481", "qst_0482", "qst_0484")):
            seen_targets[cid] = disp.disposition

        was_api_no_answer = resp.get("answer_status") == "no_answer"
        now_api_no_answer = was_api_no_answer or disp.disposition in {"cited_abstention", "pure_abstention"}

        if is_answerable and (not was_api_no_answer) and now_api_no_answer:
            false_abstentions_on_answerable += 1

        if not is_answerable:
            if now_api_no_answer:
                tp += 1
            else:
                fn += 1
        else:
            if now_api_no_answer:
                fp += 1

    assert seen_targets == {
        "retrievalci_v0::qst_0481": "cited_abstention",
        "retrievalci_v0::qst_0482": "cited_abstention",
        "retrievalci_v0::qst_0484": "cited_abstention",
    }
    assert false_abstentions_on_answerable == 0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    assert recall == 1.0
    assert f1 >= 0.90


@pytest.mark.asyncio
async def test_w35_07_agent_stream_surfaces_cited_abstention_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end generate_stream converts cited abstention to no_answer + insufficient_evidence + explanation."""
    source = _source()
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-ca-1"))

    @asynccontextmanager
    async def _noop_session():
        yield SimpleNamespace()

    cited_abs_prose = (
        "There is no information in the provided documents regarding the SSO certificate thumbprint. "
        "Source [1] only covers the 24-hour token expiry window."
    )

    class CitedAbstentionRuntime:
        async def start(self):
            return None

        def run(self, *_args, context=None, **_kwargs):
            async def _events():
                if context is not None:
                    context.search_context_called = True
                yield SimpleNamespace(
                    type=EventType.RUN_STARTED,
                    run_id="r-ca",
                    sequence=1,
                    timestamp=1,
                    turn=0,
                    version="1",
                    payload={},
                    to_dict=lambda: {"type": "run.started", "run_id": "r-ca", "sequence": 1},
                )
                yield SimpleNamespace(
                    type=EventType.RUN_COMPLETED,
                    run_id="r-ca",
                    sequence=2,
                    timestamp=2,
                    turn=1,
                    version="1",
                    payload={"output": cited_abs_prose},
                    to_dict=lambda: {"type": "run.completed", "run_id": "r-ca", "sequence": 2},
                )

            return _events()

    plan = AskPlan(
        query="What is the SSO certificate thumbprint?",
        user_message_id="u-ca",
        messages=[{"role": "user", "content": "What is the SSO certificate thumbprint?"}],
        citations=[
            {
                "n": 1,
                "chunk_id": "su-1",
                "source_id": "src-auth-1",
                "document_id": "doc-1",
                "document_version_id": "ver-auth-1",
                "document_name": "Auth_Policy.md",
                "page_from": 1,
                "page_to": 1,
                "anchor": "p1",
                "snippet": "Session access tokens expire after 24 hours.",
            }
        ],
        route_decision={"coarse_intent": "KNOWLEDGE", "question_scope": "project", "confidence": 0.95},
    )
    critic_mock = AsyncMock(side_effect=AssertionError("Critic LLM should not be invoked"))
    events = [
        ev
        async for ev in agent_service.generate_stream(
            _noop_session,
            plan=plan,
            agent=SimpleNamespace(id="a-1", name="Bot", persona={}, is_default=True),
            thread_id="t-ca",
            engine_manager=SimpleNamespace(),
            llm=SimpleNamespace(configured=True, complete=critic_mock),
            tool_registry=ToolRegistry(),
            runtime=CitedAbstentionRuntime(),
            knowledge_only=True,
        )
    ]
    critic_mock.assert_not_called()
    comp = next(e for e in events if e.type == EventType.RUN_COMPLETED.value).data["payload"]
    assert comp["answer_status"] == "no_answer"
    assert comp["answer_disposition"] == "cited_abstention"
    assert comp["no_answer_reason"] == "insufficient_evidence"
    assert comp["abstention_explanation"] == cited_abs_prose
    assert comp["revoked_by_security_guard"] is False
    assert comp["citations"] == []


@pytest.mark.asyncio
async def test_w35_07_search_deterministic_citation_attachment_recovers_grounded_and_blocks_fabricated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Search citation attachment rescues grounded uncited JSON while failing closed on fabricated/flipped prose."""
    sec = _traceable_section(
        content="Session access tokens expire after 24 hours by policy. Service A depends on Service B."
    )
    src = _source()
    monkeypatch.setattr(
        "sag_api.services.retrieval_service.resolve_traceable_evidence",
        AsyncMock(return_value=[sec]),
    )

    # 1) Grounded uncited JSON -> recovers [1]
    llm_grounded = SimpleNamespace(
        configured=True,
        complete=AsyncMock(
            return_value=json.dumps({"answerability": "answered", "answer": "Session access tokens expire after 24 hours."})
        ),
    )
    ans_ok = await synthesize_search_answer("Token TTL?", [sec], llm=llm_grounded, sources=[src])
    assert ans_ok.status == "answered"
    assert "[1]" in ans_ok.text
    assert len(ans_ok.citations) == 1
    assert ans_ok.citation_repair and ans_ok.citation_repair["repaired"] is True

    # 2) Fabricated number -> fail closed to weak_evidence
    llm_fab = SimpleNamespace(
        configured=True,
        complete=AsyncMock(
            return_value=json.dumps({"answerability": "answered", "answer": "Session access tokens expire after 999 hours."})
        ),
    )
    ans_fab = await synthesize_search_answer("Token TTL?", [sec], llm=llm_fab, sources=[src])
    assert ans_fab.status == "no_answer"
    assert ans_fab.no_answer_reason == "weak_evidence"
    assert ans_fab.citations == []

    # 3) Negation flip -> fail closed
    repaired_neg, info_neg = attach_deterministic_citations(
        query="Token TTL?",
        answer="Session access tokens do not expire after 24 hours.",
        evidence_by_n={1: sec.content},
    )
    assert repaired_neg is None
    assert info_neg["repaired"] is False

    # 4) Inverted relation -> fail closed
    repaired_inv, info_inv = attach_deterministic_citations(
        query="Dependency?",
        answer="Service B depends on Service A.",
        evidence_by_n={1: sec.content},
    )
    assert repaired_inv is None
    assert info_inv["repaired"] is False

    # 5) Rollback flag disables repair -> fails closed
    monkeypatch.setattr(settings, "search_citation_repair_enabled", False)
    ans_disabled = await synthesize_search_answer("Token TTL?", [sec], llm=llm_grounded, sources=[src])
    assert ans_disabled.status == "no_answer"
    assert ans_disabled.no_answer_reason == "weak_evidence"
    monkeypatch.setattr(settings, "search_citation_repair_enabled", True)

    # 6) Search cited abstention -> reclassified to no_answer / insufficient_evidence / cited_abstention
    llm_cited_abs = SimpleNamespace(
        configured=True,
        complete=AsyncMock(
            return_value=json.dumps(
                {
                    "answerability": "answered",
                    "answer": "The provided document does not specify the SLA penalty fee; it only states that tokens expire after 24 hours [1].",
                }
            )
        ),
    )
    ans_ca = await synthesize_search_answer("What is the SLA penalty fee?", [sec], llm=llm_cited_abs, sources=[src])
    assert ans_ca.status == "no_answer"
    assert ans_ca.no_answer_reason == "insufficient_evidence"
    assert ans_ca.answer_disposition == "cited_abstention"
    assert ans_ca.citations == []


def test_w35_07_search_prompt_v2_calibration_and_v1_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify v2 Search rubric handles active single-version documents cleanly and rolls back to v1."""
    sec = _traceable_section()
    monkeypatch.setattr(settings, "search_synthesis_prompt_version", "v2")
    msgs_v2 = _search_prompt_messages("What is the current token TTL?", [sec])
    sys_v2 = msgs_v2[0]["content"]
    assert "single active excerpt" in sys_v2.lower()
    assert "insufficient_evidence" in sys_v2
    assert "[1]" in sys_v2

    monkeypatch.setattr(settings, "search_synthesis_prompt_version", "v1")
    msgs_v1 = _search_prompt_messages("What is the current token TTL?", [sec])
    sys_v1 = msgs_v1[0]["content"]
    assert "single active excerpt" not in sys_v1.lower()


# ============================================================================
# W35-08: Secure Progressive Streaming, Revocation Cancellation & Timings
# ============================================================================


@pytest.mark.asyncio
async def test_w35_08_search_stream_safe_default_progress_and_monotonic_timings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /search/stream safe default buffering, non-sensitive progress opt-in, and monotonic timings."""
    reset_local_revocation_state_for_tests()
    sec = _traceable_section(doc_name="CONFIDENTIAL_M_AND_A_2026.pdf")
    src = _source()
    monkeypatch.setattr(
        "sag_api.services.retrieval_service.resolve_traceable_evidence",
        AsyncMock(return_value=[sec]),
    )
    monkeypatch.setattr(settings, "streaming_progressive_enabled", False)
    monkeypatch.setattr(settings, "search_stream_progress_events_enabled", True)

    async def _fake_stream_complete(*_args, **_kwargs):
        yield '{"answerability":"answered","answer":"Session access '
        yield 'tokens expire after 24 hours [1]."}'

    fake_llm = SimpleNamespace(configured=True, stream_complete=_fake_stream_complete)
    prepared = search_api._PreparedGlobalSearch(
        sources=[src],
        outcome=SearchOutcome(query="What is the token TTL?", sections=[sec], stats={"sources": 1}),
        response=SearchResponse(
            query="What is the token TTL?",
            sections=[SectionOut(**{**sec.model_dump(), "source_id": src.id}, source_name=src.name)],
            stats={"sources": 1},
            answer_status="pending",
        ),
    )
    monkeypatch.setattr(search_api, "_prepare_global_search", AsyncMock(return_value=prepared))
    monkeypatch.setattr(
        "sag_api.services.retrieval_service._verify_post_gen_search_authorization",
        AsyncMock(return_value=True),
    )

    sse_resp = await search_api.global_search_stream(
        body=GlobalSearchRequest(query="What is the token TTL?", save_exploration=False),
        user=SimpleNamespace(id="user-w35", is_active=True),  # type: ignore[arg-type]
        principal=_principal(),
        session=SimpleNamespace(),  # type: ignore[arg-type]
        engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
        llm=fake_llm,  # type: ignore[arg-type]
    )
    events = [ev async for ev in sse_resp.body_iterator]
    prog_events = [ev for ev in events if ev["event"] == "progress"]
    assert len(prog_events) >= 3
    for pev in prog_events:
        # Progress frames MUST NEVER leak confidential document names or passage snippets
        assert "CONFIDENTIAL_M_AND_A_2026" not in pev["data"]
        assert "24 hours" not in pev["data"]
        pdata = json.loads(pev["data"])
        assert pdata["phase"] in {
            "searching_knowledge",
            "selecting_evidence",
            "generating_answer",
            "verifying_answer",
            "finalizing",
        }

    deltas = [json.loads(ev["data"]) for ev in events if ev["event"] == "summary.delta"]
    assert len(deltas) == 1
    assert deltas[0]["delta"] == "Session access tokens expire after 24 hours [1]."
    assert deltas[0]["verified"] is True
    assert deltas[0]["verification_tier"] == "post_verification_buffered"

    comp = json.loads(next(ev["data"] for ev in events if ev["event"] == "completed"))
    timings = comp["stats"]["timings"]
    assert 0.0 <= timings["retrieval_ms"] <= timings["first_verified_answer_ms"] <= timings["e2e_ms"]
    assert timings["first_progress_ms"] is not None
    assert timings["first_raw_provider_token_ms"] is not None
    assert timings["first_raw_provider_token_ms"] <= timings["first_verified_answer_ms"]
    assert comp["stats"]["answer_disposition"] == "answered"
    assert comp["stats"]["revoked_by_security_guard"] is False


@pytest.mark.asyncio
async def test_w35_08_search_stream_opt_in_progressive_sentence_release_and_risky_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in progressive Search releases verified Sentence #1 before Sentence #2; risky pack buffers all."""
    reset_local_revocation_state_for_tests()
    sec_clean = _traceable_section()
    src = _source()
    monkeypatch.setattr(
        "sag_api.services.retrieval_service.resolve_traceable_evidence",
        AsyncMock(return_value=[sec_clean]),
    )
    monkeypatch.setattr(
        "sag_api.services.retrieval_service._verify_post_gen_search_authorization",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(settings, "streaming_progressive_enabled", True)

    chunk2_released = False

    async def _two_sentence_stream(*_args, **_kwargs):
        nonlocal chunk2_released
        yield '{"answerability":"answered","answer":"Session access '
        yield "tokens expire after 24 hours [1]. "
        chunk2_released = True
        yield 'Refresh tokens remain valid for 7 days [1]."}'

    updates = []
    first_delta_seen_before_chunk2 = False
    async for upd in stream_synthesize_search_answer(
        "Token expiry?",
        [sec_clean],
        llm=SimpleNamespace(configured=True, stream_complete=_two_sentence_stream),
        sources=[src],
        principal=_principal(),
        emit_progress=True,
    ):
        if upd.kind == "delta" and not updates_has_delta(updates):
            first_delta_seen_before_chunk2 = not chunk2_released
        updates.append(upd)

    assert first_delta_seen_before_chunk2 is True, "Verified sentence #1 should release before sentence #2 arrives"
    deltas = [u for u in updates if u.kind == "delta"]
    assert "".join(d.text for d in deltas) == (
        "Session access tokens expire after 24 hours [1]. Refresh tokens remain valid for 7 days [1]."
    )
    assert deltas[0].verified is True
    assert deltas[0].verification_tier == "deterministic_sentence_block"
    assert deltas[0].text == "Session access tokens expire after 24 hours [1]. "

    # Risky metadata (ACTIVE_CONFLICT) MUST NOT release progressive sentence blocks!
    sec_risky = _traceable_section(conflict_status="ACTIVE_CONFLICT")
    monkeypatch.setattr(
        "sag_api.services.retrieval_service.resolve_traceable_evidence",
        AsyncMock(return_value=[sec_risky]),
    )
    chunk2_released = False
    risky_updates = []
    risky_delta_before_end = False
    async for upd in stream_synthesize_search_answer(
        "Token expiry?",
        [sec_risky],
        llm=SimpleNamespace(configured=True, stream_complete=_two_sentence_stream),
        sources=[src],
        principal=_principal(),
    ):
        if upd.kind == "delta" and not chunk2_released:
            risky_delta_before_end = True
        risky_updates.append(upd)
    assert risky_delta_before_end is False
    risky_deltas = [u for u in risky_updates if u.kind == "delta"]
    assert len(risky_deltas) == 1
    assert risky_deltas[0].verification_tier == "post_verification_buffered"


def updates_has_delta(updates: list) -> bool:
    return any(u.kind == "delta" for u in updates)


@pytest.mark.asyncio
async def test_w35_08_search_stream_midstream_revocation_aborts_upstream_and_skips_exploration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-stream revocation aborts upstream provider generator immediately, skips exploration save, zero canary."""
    reset_local_revocation_state_for_tests()
    canary = "CANARY-SEARCH-REVOKED-7741"
    sec = _traceable_section(
        content=f"Emergency vault code is {canary}.",
        version_id="ver-rev-search-1",
    )
    src = _source()
    monkeypatch.setattr(
        "sag_api.services.retrieval_service.resolve_traceable_evidence",
        AsyncMock(return_value=[sec]),
    )
    save_expl_mock = AsyncMock()
    monkeypatch.setattr("sag_api.services.universe_service.save_exploration", save_expl_mock)

    upstream_closed = False
    post_revocation_chunk_emitted = False

    async def _revoking_provider_stream(*_args, **_kwargs):
        nonlocal upstream_closed, post_revocation_chunk_emitted
        try:
            yield '{"answerability":"answered","answer":"Emergency vault code '
            # Revoke document version mid-stream BEFORE sensitive canary finishes!
            await bump_revocation_epoch("proj-w35", version_id="ver-rev-search-1")
            yield f"is {canary} [1]."
            post_revocation_chunk_emitted = True
            yield ' Extra tail."}'
        finally:
            upstream_closed = True

    prepared = search_api._PreparedGlobalSearch(
        sources=[src],
        outcome=SearchOutcome(query="Vault code?", sections=[sec], stats={"sources": 1}),
        response=SearchResponse(
            query="Vault code?",
            sections=[SectionOut(**{**sec.model_dump(), "source_id": src.id}, source_name=src.name)],
            stats={"sources": 1},
            answer_status="pending",
        ),
    )
    monkeypatch.setattr(search_api, "_prepare_global_search", AsyncMock(return_value=prepared))

    try:
        sse_resp = await search_api.global_search_stream(
            body=GlobalSearchRequest(query="Vault code?", save_exploration=True),
            user=SimpleNamespace(id="user-w35", is_active=True),  # type: ignore[arg-type]
            principal=_principal(),
            session=SimpleNamespace(),  # type: ignore[arg-type]
            engine_manager=SimpleNamespace(),  # type: ignore[arg-type]
            llm=SimpleNamespace(configured=True, stream_complete=_revoking_provider_stream),  # type: ignore[arg-type]
        )
        events = [ev async for ev in sse_resp.body_iterator]
    finally:
        reset_local_revocation_state_for_tests()

    assert upstream_closed is True
    assert post_revocation_chunk_emitted is False
    assert save_expl_mock.await_count == 0
    # ZERO canary in summary.delta or completed!
    non_result_wire = "".join(ev["data"] for ev in events if ev["event"] != "result")
    assert canary not in non_result_wire
    assert not any(ev["event"] == "summary.delta" for ev in events)
    comp = json.loads(next(ev["data"] for ev in events if ev["event"] == "completed"))
    assert comp["answer_status"] == "no_answer"
    assert comp["no_answer_reason"] == "source_revoked_in_flight"
    assert comp["sections"] == []
    assert comp["citations"] == []
    assert comp["exploration_id"] is None
    assert comp["stats"]["revoked_by_security_guard"] is True
    assert comp["stats"]["timings"]["cancellation_ms"] is not None
    assert comp["stats"]["timings"]["cancellation_ms"] >= 0.0


@pytest.mark.asyncio
async def test_w35_08_agent_stream_opt_in_progressive_and_ungrounded_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in Agent progressive mode releases verified Sentence #1 and safely falls back when Sentence #2 is ungrounded."""
    reset_local_revocation_state_for_tests()
    monkeypatch.setattr(settings, "streaming_progressive_enabled", True)
    source = _source()
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-prog-2"))

    @asynccontextmanager
    async def _noop_session():
        yield SimpleNamespace()

    sent2_seen = False

    class TwoSentenceRuntime:
        async def start(self):
            return None

        def run(self, *_args, context=None, **_kwargs):
            async def _events():
                if context is not None:
                    context.search_context_called = True
                nonlocal sent2_seen
                yield SimpleNamespace(
                    type=EventType.RUN_STARTED,
                    run_id="r-p2",
                    sequence=1,
                    timestamp=1,
                    turn=0,
                    version="1",
                    payload={},
                    to_dict=lambda: {"type": "run.started", "run_id": "r-p2", "sequence": 1},
                )
                yield SimpleNamespace(
                    type=EventType.MESSAGE_DELTA,
                    run_id="r-p2",
                    sequence=2,
                    timestamp=2,
                    turn=1,
                    version="1",
                    payload={"role": "assistant", "delta": "Session access tokens "},
                    to_dict=lambda: {"type": "message.delta", "run_id": "r-p2", "sequence": 2},
                )
                yield SimpleNamespace(
                    type=EventType.MESSAGE_DELTA,
                    run_id="r-p2",
                    sequence=3,
                    timestamp=3,
                    turn=1,
                    version="1",
                    payload={"role": "assistant", "delta": "expire after 24 hours [1]. "},
                    to_dict=lambda: {"type": "message.delta", "run_id": "r-p2", "sequence": 3},
                )
                sent2_seen = True
                # Fabricated sentence #2 MUST NOT leak progressively!
                yield SimpleNamespace(
                    type=EventType.MESSAGE_DELTA,
                    run_id="r-p2",
                    sequence=4,
                    timestamp=4,
                    turn=1,
                    version="1",
                    payload={"role": "assistant", "delta": "Admin password is 999 [1]."},
                    to_dict=lambda: {"type": "message.delta", "run_id": "r-p2", "sequence": 4},
                )
                yield SimpleNamespace(
                    type=EventType.RUN_COMPLETED,
                    run_id="r-p2",
                    sequence=5,
                    timestamp=5,
                    turn=1,
                    version="1",
                    payload={
                        "output": "Session access tokens expire after 24 hours [1]. Admin password is 999 [1]."
                    },
                    to_dict=lambda: {"type": "run.completed", "run_id": "r-p2", "sequence": 5},
                )

            return _events()

    plan = AskPlan(
        query="What is the token TTL?",
        user_message_id="u-p2",
        messages=[{"role": "user", "content": "What is the token TTL?"}],
        citations=[
            {
                "n": 1,
                "chunk_id": "su-1",
                "source_id": "src-auth-1",
                "document_id": "doc-1",
                "document_version_id": "ver-auth-1",
                "document_name": "Auth_Policy.md",
                "page_from": 1,
                "page_to": 1,
                "anchor": "p1",
                "snippet": "Session access tokens expire after 24 hours.",
            }
        ],
        route_decision={"coarse_intent": "KNOWLEDGE", "question_scope": "project", "confidence": 0.95},
    )
    # Claim Critic strips fabricated sentence #2
    critic_llm = SimpleNamespace(
        configured=True,
        complete=AsyncMock(
            side_effect=[
                json.dumps(
                    {
                        "answerability": "answered",
                        "supported": False,
                        "unsupported_claims": ["Admin password is 999"],
                        "contradicted_claims": [],
                        "supported_claims": ["Session access tokens expire after 24 hours [1]."],
                    }
                ),
                json.dumps(
                    {
                        "answerability": "answered",
                        "answer": "Session access tokens expire after 24 hours [1].",
                        "partial": False,
                    }
                ),
            ]
        ),
    )

    events = []
    delta1_before_sent2 = False
    async for ev in agent_service.generate_stream(
        _noop_session,
        plan=plan,
        agent=SimpleNamespace(id="a-1", name="Bot", persona={}, is_default=True),
        thread_id="t-p2",
        engine_manager=SimpleNamespace(),
        llm=critic_llm,
        tool_registry=ToolRegistry(),
        runtime=TwoSentenceRuntime(),
        knowledge_only=True,
    ):
        if ev.type == EventType.MESSAGE_DELTA.value and not any(
            x.type == EventType.MESSAGE_DELTA.value for x in events
        ):
            delta1_before_sent2 = not sent2_seen
        events.append(ev)

    assert delta1_before_sent2 is True
    deltas = [ev.data["payload"]["delta"] for ev in events if ev.type == EventType.MESSAGE_DELTA.value]
    # Sentence #1 released progressively; fabricated "999" NEVER appeared in ANY delta or final output!
    assert deltas == ["Session access tokens expire after 24 hours [1]. "]
    assert "999" not in "".join(deltas)
    comp = next(e for e in events if e.type == EventType.RUN_COMPLETED.value).data["payload"]
    assert "999" not in comp["output"]
    assert comp["verification"]["progressive_sentences_released"] == 1
    assert comp["timings"]["first_raw_provider_token_ms"] <= comp["timings"]["first_verified_answer_ms"]


@pytest.mark.asyncio
async def test_w35_08_agent_stream_midstream_revocation_cancels_upstream_skips_db_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-stream revocation in Agent stream cancels upstream handle, skips DB persist, zero canary, records cancellation_ms."""
    reset_local_revocation_state_for_tests()
    canary = "CANARY-AGENT-REVOKED-8821"
    source = _source(project_id="proj-rev-agent")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    persist_mock = AsyncMock(return_value="should-never-persist")
    monkeypatch.setattr(agent_service, "persist_answer", persist_mock)

    @asynccontextmanager
    async def _noop_session():
        yield SimpleNamespace()

    cancel_called = False
    post_revoke_yielded = False

    class CancellableHandle:
        done = False

        def cancel(self) -> None:
            nonlocal cancel_called
            cancel_called = True
            self.done = True

        async def result(self) -> None:
            return None

        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            nonlocal post_revoke_yielded
            yield SimpleNamespace(
                type=EventType.RUN_STARTED,
                run_id="r-rev",
                sequence=1,
                timestamp=1,
                turn=0,
                version="1",
                payload={},
                to_dict=lambda: {"type": "run.started", "run_id": "r-rev", "sequence": 1},
            )
            yield SimpleNamespace(
                type=EventType.MESSAGE_DELTA,
                run_id="r-rev",
                sequence=2,
                timestamp=2,
                turn=1,
                version="1",
                payload={"role": "assistant", "delta": "Emergency vault key "},
                to_dict=lambda: {"type": "message.delta", "run_id": "r-rev", "sequence": 2},
            )
            # Trigger project-level revocation epoch bump mid-stream!
            await bump_revocation_epoch("proj-rev-agent")
            yield SimpleNamespace(
                type=EventType.MESSAGE_DELTA,
                run_id="r-rev",
                sequence=3,
                timestamp=3,
                turn=1,
                version="1",
                payload={"role": "assistant", "delta": f"is {canary} [1]."},
                to_dict=lambda: {"type": "message.delta", "run_id": "r-rev", "sequence": 3},
            )
            if not cancel_called:
                post_revoke_yielded = True
                yield SimpleNamespace(
                    type=EventType.RUN_COMPLETED,
                    run_id="r-rev",
                    sequence=4,
                    timestamp=4,
                    turn=1,
                    version="1",
                    payload={"output": f"Emergency vault key is {canary} [1]."},
                    to_dict=lambda: {"type": "run.completed", "run_id": "r-rev", "sequence": 4},
                )

    class RevokingRuntime:
        async def start(self):
            return None

        def run(self, *_args, **_kwargs):
            return CancellableHandle()

    plan = AskPlan(
        query="What is the emergency vault key?",
        user_message_id="u-rev",
        messages=[{"role": "user", "content": "What is the emergency vault key?"}],
        citations=[
            {
                "n": 1,
                "chunk_id": "su-rev-1",
                "source_id": "src-auth-1",
                "document_id": "doc-rev-1",
                "document_version_id": "ver-rev-agent-1",
                "document_name": "Vault_Secret.md",
                "page_from": 1,
                "page_to": 1,
                "anchor": "p1",
                "snippet": f"Emergency vault key is {canary}.",
            }
        ],
        route_decision={"coarse_intent": "KNOWLEDGE", "question_scope": "project", "confidence": 0.95},
    )

    try:
        events = [
            ev
            async for ev in agent_service.generate_stream(
                _noop_session,
                plan=plan,
                agent=SimpleNamespace(id="a-1", name="Bot", persona={}, is_default=True),
                thread_id="t-rev",
                engine_manager=SimpleNamespace(),
                llm=SimpleNamespace(configured=True, complete=AsyncMock()),
                tool_registry=ToolRegistry(),
                runtime=RevokingRuntime(),
                knowledge_only=True,
                principal=_principal(project_id="proj-rev-agent"),
            )
        ]
    finally:
        reset_local_revocation_state_for_tests()

    assert cancel_called is True
    assert post_revoke_yielded is False
    # Mid-stream revocation abort MUST skip DB persistence completely!
    assert persist_mock.await_count == 0
    # ZERO canary in ANY post-RUN_STARTED SSE event!
    post_start_wire = json.dumps(
        [e.data for e in events if e.type != EventType.RUN_STARTED.value], default=str
    )
    assert canary not in post_start_wire
    assert not any(e.type == EventType.MESSAGE_DELTA.value for e in events)

    comp = next(e for e in events if e.type == EventType.RUN_COMPLETED.value).data["payload"]
    assert comp["answer_status"] == "no_answer"
    assert comp["no_answer_reason"] == "source_revoked_in_flight"
    assert comp["revoked_by_security_guard"] is True
    assert comp["answer_disposition"] == "pure_abstention"
    assert comp["abstention_explanation"] is None
    assert comp["message_id"] is None
    assert comp["citations"] == []
    assert comp["prompt_preview"] is None
    assert comp["timings"]["cancellation_ms"] is not None
    assert comp["timings"]["cancellation_ms"] >= 0.0


def test_w35_08_timing_helper_enforces_physical_monotonicity() -> None:
    """finalize_stream_timings enforces 0 <= retrieval_ms <= first_verified_answer_ms <= e2e_ms."""
    t = finalize_stream_timings(
        retrieval_ms=120.5,
        first_progress_ms=12.2,
        first_raw_provider_token_ms=250.0,
        first_verified_answer_ms=410.75,
        e2e_ms=612.3,
        cancellation_ms=None,
    )
    assert t["retrieval_ms"] == 120.5
    assert t["first_progress_ms"] == 12.2
    assert t["first_raw_provider_token_ms"] == 250.0
    assert t["first_verified_answer_ms"] == 410.75
    assert t["e2e_ms"] == 612.3
    assert t["cancellation_ms"] is None
    assert 0.0 <= t["retrieval_ms"] <= t["first_verified_answer_ms"] <= t["e2e_ms"]

    # Even with noisy/clamped inputs, monotonicity holds strictly
    t_clamped = finalize_stream_timings(
        retrieval_ms=300.0,
        first_raw_provider_token_ms=200.0,
        first_verified_answer_ms=100.0,
        e2e_ms=250.0,
    )
    assert 0.0 <= t_clamped["retrieval_ms"] <= t_clamped["first_verified_answer_ms"] <= t_clamped["e2e_ms"]


def test_w35_08_verify_progressive_sentence_block_enforces_tier0_safety() -> None:
    """Progressive sentence verification gate blocks ungrounded, risky, or un-cited sentences."""
    ev = {1: "Session access tokens expire after 24 hours."}
    ok = verify_progressive_sentence_block(
        query="Token TTL?",
        sentence="Session access tokens expire after 24 hours [1].",
        evidence_by_n=ev,
    )
    assert ok.eligible is True

    no_cite = verify_progressive_sentence_block(
        query="Token TTL?",
        sentence="Session access tokens expire after 24 hours.",
        evidence_by_n=ev,
    )
    assert no_cite.eligible is False

    flipped = verify_progressive_sentence_block(
        query="Token TTL?",
        sentence="Session access tokens do not expire after 24 hours [1].",
        evidence_by_n=ev,
    )
    assert flipped.eligible is False

    risky = verify_progressive_sentence_block(
        query="Token TTL?",
        sentence="Session access tokens expire after 24 hours [1].",
        evidence_by_n=ev,
        structured_meta_by_n={1: {"conflict_status": "ACTIVE_CONFLICT"}},
    )
    assert risky.eligible is False


@pytest.mark.asyncio
async def test_w35_07_search_stream_citation_repair_and_cited_abstention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming Search synthesis also applies deterministic citation repair and cited-abstention classification."""
    reset_local_revocation_state_for_tests()
    sec = _traceable_section()
    src = _source()
    monkeypatch.setattr(
        "sag_api.services.retrieval_service.resolve_traceable_evidence",
        AsyncMock(return_value=[sec]),
    )
    monkeypatch.setattr(
        "sag_api.services.retrieval_service._verify_post_gen_search_authorization",
        AsyncMock(return_value=True),
    )

    async def _uncited_stream(*_args, **_kwargs):
        yield '{"answerability":"answered","answer":"Session access tokens expire after 24 hours."}'

    updates = [
        u
        async for u in stream_synthesize_search_answer(
            "What is the token TTL?",
            [sec],
            llm=SimpleNamespace(configured=True, stream_complete=_uncited_stream),
            sources=[src],
            principal=_principal(),
        )
    ]
    comp = updates[-1]
    assert comp.kind == "completed"
    assert comp.status == "answered"
    assert "[1]" in comp.text
    assert comp.citation_repair and comp.citation_repair["repaired"] is True
    assert len(comp.citations or []) == 1

    async def _cited_abs_stream(*_args, **_kwargs):
        yield (
            '{"answerability":"answered","answer":"The provided document does not specify the hardware HSM model; '
            'source [1] only covers token expiry."}'
        )

    abs_updates = [
        u
        async for u in stream_synthesize_search_answer(
            "What is the hardware HSM model?",
            [sec],
            llm=SimpleNamespace(configured=True, stream_complete=_cited_abs_stream),
            sources=[src],
            principal=_principal(),
        )
    ]
    abs_comp = abs_updates[-1]
    assert abs_comp.status == "no_answer"
    assert abs_comp.no_answer_reason == "insufficient_evidence"
    assert abs_comp.answer_disposition == "cited_abstention"
    assert abs_comp.citations == []


@pytest.mark.asyncio
async def test_w35_08_agent_stream_safe_default_nonsensitive_progress_and_monotonic_timings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Safe default buffers Agent text until verification while emitting non-sensitive progress + monotonic timings."""
    reset_local_revocation_state_for_tests()
    monkeypatch.setattr(settings, "streaming_progressive_enabled", False)
    monkeypatch.setattr(settings, "streaming_progress_events_enabled", True)
    source = _source()
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-safe-1"))

    @asynccontextmanager
    async def _noop_session():
        yield SimpleNamespace()

    class ToolAndAnswerRuntime:
        async def start(self):
            return None

        def run(self, *_args, context=None, **_kwargs):
            async def _events():
                if context is not None:
                    context.search_context_called = True
                yield SimpleNamespace(
                    type=EventType.RUN_STARTED,
                    run_id="r-safe",
                    sequence=1,
                    timestamp=1,
                    turn=0,
                    version="1",
                    payload={},
                    to_dict=lambda: {"type": "run.started", "run_id": "r-safe", "sequence": 1},
                )
                yield SimpleNamespace(
                    type=EventType.TOOL_STARTED,
                    run_id="r-safe",
                    sequence=2,
                    timestamp=2,
                    turn=1,
                    version="1",
                    payload={"tool_call_id": "tc-1", "name": "search_context", "arguments": {"query": "token"}},
                    to_dict=lambda: {"type": "tool.started", "run_id": "r-safe", "sequence": 2},
                )
                yield SimpleNamespace(
                    type=EventType.TOOL_COMPLETED,
                    run_id="r-safe",
                    sequence=3,
                    timestamp=3,
                    turn=1,
                    version="1",
                    payload={
                        "tool_call_id": "tc-1",
                        "name": "search_context",
                        "duration_ms": 12,
                        "details": {"count": 1},
                        "artifacts": {},
                    },
                    to_dict=lambda: {"type": "tool.completed", "run_id": "r-safe", "sequence": 3},
                )
                yield SimpleNamespace(
                    type=EventType.MESSAGE_DELTA,
                    run_id="r-safe",
                    sequence=4,
                    timestamp=4,
                    turn=2,
                    version="1",
                    payload={"role": "assistant", "delta": "Session access tokens expire after 24 hours [1]."},
                    to_dict=lambda: {"type": "message.delta", "run_id": "r-safe", "sequence": 4},
                )
                yield SimpleNamespace(
                    type=EventType.RUN_COMPLETED,
                    run_id="r-safe",
                    sequence=5,
                    timestamp=5,
                    turn=2,
                    version="1",
                    payload={"output": "Session access tokens expire after 24 hours [1]."},
                    to_dict=lambda: {"type": "run.completed", "run_id": "r-safe", "sequence": 5},
                )

            return _events()

    plan = AskPlan(
        query="What is the session access token expiry?",
        user_message_id="u-safe",
        messages=[{"role": "user", "content": "What is the session access token expiry?"}],
        citations=[
            {
                "n": 1,
                "chunk_id": "su-1",
                "source_id": "src-auth-1",
                "document_id": "doc-1",
                "document_version_id": "ver-auth-1",
                "document_name": "TOP_SECRET_AUTH_RUNBOOK.pdf",
                "page_from": 1,
                "page_to": 1,
                "anchor": "p1",
                "snippet": "Session access tokens expire after 24 hours.",
            }
        ],
        route_decision={"coarse_intent": "KNOWLEDGE", "question_scope": "project", "confidence": 0.95},
    )
    events = [
        ev
        async for ev in agent_service.generate_stream(
            _noop_session,
            plan=plan,
            agent=SimpleNamespace(id="a-1", name="Bot", persona={}, is_default=True),
            thread_id="t-safe",
            engine_manager=SimpleNamespace(),
            llm=SimpleNamespace(configured=True, complete=AsyncMock()),
            tool_registry=ToolRegistry(),
            runtime=ToolAndAnswerRuntime(),
            knowledge_only=True,
        )
    ]

    prog = [ev for ev in events if ev.type == "stream.progress"]
    phases = [ev.data["payload"]["phase"] for ev in prog]
    assert phases == [
        "searching_knowledge",
        "selecting_evidence",
        "generating_answer",
        "verifying_answer",
    ]
    for pev in prog:
        assert "TOP_SECRET_AUTH_RUNBOOK" not in str(pev.data)
        assert "24 hours" not in str(pev.data)

    # All MESSAGE_DELTA events emitted only AFTER verifying_answer progress frame!
    ver_idx = next(i for i, e in enumerate(events) if e.type == "stream.progress" and e.data["payload"]["phase"] == "verifying_answer")
    delta_indices = [i for i, e in enumerate(events) if e.type == EventType.MESSAGE_DELTA.value]
    assert delta_indices and all(i > ver_idx for i in delta_indices)
    assert events[delta_indices[0]].data["payload"]["verified"] is True
    assert events[delta_indices[0]].data["payload"]["verification_tier"] == "post_verification_buffered"

    comp = next(e for e in events if e.type == EventType.RUN_COMPLETED.value).data["payload"]
    assert comp["answer_status"] == "answered"
    assert comp["answer_disposition"] == "answered"
    assert comp["verification"]["fast_pass_used"] is True
    t = comp["timings"]
    assert 0.0 <= t["retrieval_ms"] <= t["first_verified_answer_ms"] <= t["e2e_ms"]
    assert t["first_progress_ms"] is not None and t["first_progress_ms"] <= t["first_verified_answer_ms"]
    assert t["first_raw_provider_token_ms"] is not None and t["first_raw_provider_token_ms"] <= t["first_verified_answer_ms"]
