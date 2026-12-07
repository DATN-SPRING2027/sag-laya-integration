"""TDD regression suite for Triad Rework Worker A (all 12 Backend & OpenAPI findings).

Covers:
1. Forensic VETO #1 + Challenger N2: proposal_confirmation ReDoS (< 1ms) & malformed/throwing IPC fail-closed.
2. Forensic VETO #2 + NB1 + Challenger B3 + Reviewer NB2: claim_repair_service ReDoS (< 5ms / < 2ms),
   comma-free contrast clause splitting, 3-decimal percentage normalization (99.999% vs 99999%, 1.500% == 1.5%),
   symmetric directional boundary parity + NFD/NFC normalization, and structured_meta_by_n critic risk wiring.
3. Forensic NB2: session_context/extractor _VERSION_SUFFIX_RE ReDoS hardening (< 5ms).
4. Challenger B1: cross-chunk ASCII identifier-attached bracket streaming in openai.py & agent_service.py
   year/identifier citation parity.
5. Challenger B2: QdrantVectorStore._normalize_score NaN/+Inf/-Inf handling across all distance metrics.
6. Challenger B4 & B5: LLMClient.complete_with_options policy-routed thinking_override & JSON-quoted secret redaction.
7. Challenger B6: knowledge_conflict_service.classify_conflict_candidates non-string raw_content fail-closed.
8. Challenger N1 & N2: deps.py empty-email JWT rejection in password mode, meeting_javis non-string CJK repair guard,
   and operational_catalog non-Mapping schema/payload guards.
9. Challenger N3 + Reviewer NB1: temporal_date_parser non-temporal Vietnamese compound prefix exclusion & <2ms headroom.
10. Reviewer B3: litellm dotenv isolation via tests/conftest.py.
"""

from __future__ import annotations

import json
import logging
import math
import time
import unicodedata
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from sag_agent import EventType
from sag_api.api.v1 import meeting_javis
from sag_api.api.v1 import openai as openai_api
from sag_api.core import deps
from sag_api.core.config import Settings, settings
from sag_api.core.errors import AuthError
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.core.security import create_access_token
from sag_api.generation import llm as llm_module
from sag_api.generation.llm import LLMClient, redact_secrets
from sag_api.sag.qdrant_store import QdrantVectorStore
from sag_api.services import (
    agent_service,
    claim_repair_service,
    knowledge_conflict_service,
    proposal_confirmation,
    temporal_date_parser,
)
from sag_api.services.agent_domain import AskPlan
from sag_api.services.agent_service import AgentStreamEvent
from sag_api.services.session_context import extractor as sc_extractor
from sag_api.tools.operational_catalog import (
    OperationalCatalog,
    OperationalCatalogCache,
    OperationalToolSpec,
)


def _best_ms(fn: Any, *, repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    return best


def _principal() -> VerifiedPrincipal:
    return VerifiedPrincipal(
        subject="user-triad",
        organization_id="tenant-triad",
        allowed_project_ids=frozenset({"proj-triad"}),
        issuer="test-issuer",
        key_id="kid-triad",
        token_id="tok-triad",
        issued_at=1,
        expires_at=9_999_999_999,
        tenant_id="tenant-triad",
        allowed_partition_ids=frozenset({"part-triad"}),
    )


# ---------------------------------------------------------------------------
# 1. Forensic VETO #1 + Challenger N2: proposal_confirmation.py
# ---------------------------------------------------------------------------


def test_forensic_veto1_proposal_confirmation_redos_strictly_under_1ms() -> None:
    adversarial_cases = [
        "ok" + " a" * 50 + "x",
        "huy" + " a" * 50 + "x",
        "ok " * 39 + "x",
        "a " * 59 + "x",
        "a  " * 50 + "x",
        "thoi " * 50 + "x",
        "dung roi " * 40 + "x",
    ]
    # Warm up regex engine once
    proposal_confirmation.classify_confirmation_reply("ok")
    for payload in adversarial_cases:
        elapsed_classify = _best_ms(
            lambda p=payload: proposal_confirmation.classify_confirmation_reply(p)
        )
        assert proposal_confirmation.classify_confirmation_reply(payload) == "other"
        assert elapsed_classify < 1.0, (
            f"classify_confirmation_reply exceeded 1ms ({elapsed_classify:.3f}ms) on {payload[:30]!r}"
        )

        # Also test compiled regexes directly on uncollapsed adversarial inputs (no length gate)
        elapsed_confirm = _best_ms(
            lambda p=payload: proposal_confirmation._CONFIRM_EXACT_RE.fullmatch(p)
        )
        elapsed_cancel = _best_ms(
            lambda p=payload: proposal_confirmation._CANCEL_EXACT_RE.fullmatch(p)
        )
        assert proposal_confirmation._CONFIRM_EXACT_RE.fullmatch(payload) is None
        assert proposal_confirmation._CANCEL_EXACT_RE.fullmatch(payload) is None
        assert elapsed_confirm < 1.0, f"_CONFIRM_EXACT_RE took {elapsed_confirm:.3f}ms"
        assert elapsed_cancel < 1.0, f"_CANCEL_EXACT_RE took {elapsed_cancel:.3f}ms"

    # Semantics preserved for accented, unaccented, comma-separated, and strict negative boundaries
    for phrase, expected in (
        ("được làm đi", "confirm"),
        ("ok, tạo luôn đi!", "confirm"),
        ("ok,lam", "confirm"),
        ("đúng rồi, làm giúp mình nhé", "confirm"),
        ("thôi, để lúc khác nha", "cancel"),
        ("ok thôi hủy bỏ đi", "cancel"),
        ("nevermind", "cancel"),
        ("never mind", "cancel"),
        ("được làm đi. viết body chi tiết vào", "other"),
        ("oklam", "other"),
    ):
        assert proposal_confirmation.classify_confirmation_reply(phrase) == expected, phrase


@pytest.mark.asyncio
async def test_challenger_n2_proposal_turn_guards_malformed_and_throwing_ipc(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pending = {
        "proposal_id": "prop-n2",
        "expires_at": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
        "summary": "continuum_create_task(title='Fix')",
    }

    # 1) commit_proposal returning None / non-Mapping fails closed cleanly (no AttributeError)
    for bad_resp in (None, 123, ["not-a-dict"]):
        ipc_bad = SimpleNamespace(commit_proposal=AsyncMock(return_value=bad_resp))
        with caplog.at_level(logging.WARNING, logger="sag.codemode.confirmation"):
            dec = await proposal_confirmation.resolve_pending_proposal_turn(
                user_query="xác nhận",
                pending=pending,
                cap="cap-1",
                ipc_client=ipc_bad,
            )
        assert dec.action == "failed"
        assert dec.error_code == "INVALID_IPC_RESPONSE"

    # 2) commit_proposal raising generic RuntimeError fails closed with warning
    ipc_err = SimpleNamespace(commit_proposal=AsyncMock(side_effect=RuntimeError("ipc crash")))
    dec_err = await proposal_confirmation.resolve_pending_proposal_turn(
        user_query="confirm",
        pending=pending,
        cap="cap-1",
        ipc_client=ipc_err,
    )
    assert dec_err.action == "failed"
    assert dec_err.error_code == "OPERATIONAL_IPC_ERROR"

    # 3) cancel_proposal raising generic RuntimeError fails closed cleanly
    ipc_cancel_err = SimpleNamespace(cancel_proposal=AsyncMock(side_effect=RuntimeError("cancel crash")))
    dec_cancel = await proposal_confirmation.resolve_pending_proposal_turn(
        user_query="hủy",
        pending=pending,
        cap="cap-1",
        ipc_client=ipc_cancel_err,
    )
    assert dec_cancel.action == "failed"
    assert dec_cancel.error_code == "OPERATIONAL_IPC_ERROR"

    # 4) Minimal stub without `writes_override` param works when `patched_writes` is absent
    class _MinimalCommitIpc:
        async def commit_proposal(self, *, cap: str, proposal_id: str, depth: int = 0) -> dict[str, Any]:
            assert cap == "cap-1" and proposal_id == "prop-n2" and depth == 0
            return {"ok": True, "already_committed": False, "results": [{"id": "t-1"}]}

    dec_ok = await proposal_confirmation.resolve_pending_proposal_turn(
        user_query="đồng ý",
        pending=pending,
        cap="cap-1",
        ipc_client=_MinimalCommitIpc(),  # type: ignore[arg-type]
    )
    assert dec_ok.action == "committed"
    assert dec_ok.results == [{"id": "t-1"}]


# ---------------------------------------------------------------------------
# 2. Forensic VETO #2 + NB1 + Challenger B3 + Reviewer NB2: claim_repair_service.py
# ---------------------------------------------------------------------------


def test_forensic_veto2_and_nb1_claim_repair_regex_redos_linear() -> None:
    adv_scaled = "1." * 1600 + "1x"
    t_scaled = _best_ms(lambda: claim_repair_service._SCALED_UNIT_TOKEN_RE.findall(adv_scaled))
    assert claim_repair_service._SCALED_UNIT_TOKEN_RE.findall(adv_scaled) == []
    assert t_scaled < 5.0, f"_SCALED_UNIT_TOKEN_RE took {t_scaled:.3f}ms"

    # Valid scaled unit tokens still extract accurately
    assert claim_repair_service._SCALED_UNIT_TOKEN_RE.findall("Mức phạt 1,5 triệu và 1.500 nghìn, 2 tỷ.") == [
        ("1,5", "triệu"),
        ("1.500", "nghìn"),
        ("2", "tỷ"),
    ]

    adv_spaces = " " * 1600 + "x"
    t_contrast = _best_ms(lambda: claim_repair_service._CLAUSE_CONTRAST_SPLIT_RE.split(adv_spaces))
    assert t_contrast < 2.0, f"_CLAUSE_CONTRAST_SPLIT_RE took {t_contrast:.3f}ms"


def test_challenger_b3c_comma_free_contrast_clauses_preserve_partial_answers() -> None:
    ev = {1: "SLA của hệ thống là 99.9% thời gian hoạt động."}
    for partial in (
        "SLA là 99.9% [1] nhưng tài liệu không nêu penalty.",
        "SLA is 99.9% [1] but the document does not mention penalties.",
        "SLA là 99.9% [1] tuy nhiên tài liệu chưa đề cập mức phạt.",
        "SLA is 99.9% [1] however the sources do not cover penalties.",
    ):
        pre = claim_repair_service.run_deterministic_pre_audit(
            answer=partial,
            evidence_by_n=ev,
            session_evidence_by_ref={},
        )
        assert pre.looks_like_pure_refusal is False, f"Falsely wiped partial answer: {partial!r}"

    # Pure refusal still fails closed
    pre_pure = claim_repair_service.run_deterministic_pre_audit(
        answer="Tài liệu không nêu penalty [1].",
        evidence_by_n=ev,
        session_evidence_by_ref={},
    )
    assert pre_pure.looks_like_pure_refusal is True


def test_challenger_b3a_three_decimal_percentages_never_collapse_to_thousands() -> None:
    v_99 = claim_repair_service._normalize_number_variants("99.999%")
    assert "99999" not in v_99
    assert "99999%" not in v_99
    assert "99.999%" in v_99
    assert "99,999%" in v_99

    v_15 = claim_repair_service._normalize_number_variants("1.500%")
    assert "1500" not in v_15
    assert "1500%" not in v_15
    assert "1.5%" in v_15
    assert "1,5%" in v_15

    # Multi-group percentages still normalize as thousands-grouped
    v_mil = claim_repair_service._normalize_number_variants("1,000,000%")
    assert "1000000%" in v_mil

    # Boundary matcher & pre-audit: 99.999% MUST NOT match 99999% or bare 99999; 1.500% MUST match 1.5%
    assert claim_repair_service._number_matches_passage_boundary("99.999", True, "SLA is 99999%.") is False
    assert claim_repair_service._number_matches_passage_boundary("1.500", True, "Tăng trưởng 1.5%.") is True
    assert claim_repair_service._number_matches_passage_boundary("1,500", True, "Tăng trưởng 1.5%.") is True
    # Non-percentage thousands-grouped integers still work
    assert claim_repair_service._number_matches_passage_boundary("1.500", False, "Chi phí 1500 đồng.") is True

    pre_bad = claim_repair_service.run_deterministic_pre_audit(
        answer="SLA đạt 99.999% [1].",
        evidence_by_n={1: "Giá trị mục tiêu là 99999 (99999%)."},
        session_evidence_by_ref={},
    )
    assert "99.999%" in pre_bad.suspect_numbers

    pre_good = claim_repair_service.run_deterministic_pre_audit(
        answer="Tỷ lệ tăng trưởng đạt 1.500% [1].",
        evidence_by_n={1: "Tỷ lệ tăng trưởng đạt 1.5% trong quý 4."},
        session_evidence_by_ref={},
    )
    assert pre_good.suspect_numbers == ()


def test_challenger_b3b_fast_pass_symmetric_directional_parity_and_nfd_nfc() -> None:
    # Dropping "dưới" from evidence ("Mức phạt là dưới 10 triệu đồng." -> "Mức phạt là 10 triệu đồng [1].")
    # MUST NOT fast-pass; must defer to Critic.
    assert (
        claim_repair_service.can_fast_pass_claim_audit(
            query="Mức phạt là bao nhiêu?",
            answer="Mức phạt là 10 triệu đồng [1].",
            evidence_by_n={1: "Mức phạt là dưới 10 triệu đồng."},
            evidence_meta_by_n={1: "fine.md"},
            search_context_called=True,
        )
        is False
    )
    assert (
        claim_repair_service.can_fast_pass_claim_audit(
            query="Approval threshold?",
            answer="Orders of 500 dollars require director approval [1].",
            evidence_by_n={1: "Orders above 500 dollars require director approval."},
            evidence_meta_by_n={1: "policy.md"},
            search_context_called=True,
        )
        is False
    )

    # NFD vs NFC parity: matching directional term passes; dropped NFD term blocks fast-pass
    ev_nfc = "Mức phạt là dưới 10 triệu đồng."
    ans_nfd_match = unicodedata.normalize("NFD", "Mức phạt là dưới 10 triệu đồng [1].")
    ans_nfd_drop = unicodedata.normalize("NFD", "Mức phạt là 10 triệu đồng [1].")
    assert (
        claim_repair_service.can_fast_pass_claim_audit(
            query=unicodedata.normalize("NFD", "Mức phạt là bao nhiêu?"),
            answer=ans_nfd_match,
            evidence_by_n={1: ev_nfc},
            evidence_meta_by_n={1: "fine.md"},
            search_context_called=True,
        )
        is True
    )
    assert (
        claim_repair_service.can_fast_pass_claim_audit(
            query="Mức phạt là bao nhiêu?",
            answer=ans_nfd_drop,
            evidence_by_n={1: unicodedata.normalize("NFD", ev_nfc)},
            evidence_meta_by_n={1: "fine.md"},
            search_context_called=True,
        )
        is False
    )


@pytest.mark.asyncio
async def test_reviewer_nb2_audit_and_repair_surfaces_structured_risk_meta() -> None:
    captured_prompts: list[str] = []

    class _CapturingLLM:
        configured = True

        async def complete(self, messages: list[dict[str, Any]], **_kwargs: Any) -> str:
            captured_prompts.append(messages[1]["content"])
            return '{"verdict": "supported", "unsupported_claims": [], "missing_info": [], "suggested_action": "none"}'

    outcome = await claim_repair_service.audit_and_repair_grounded_answer(
        _CapturingLLM(),
        query="Mức hoàn ứng là bao nhiêu?",
        answer="Mức hoàn ứng là 5 triệu đồng [1].",
        evidence_by_n={1: "Mức hoàn ứng là 5 triệu đồng."},
        evidence_meta_by_n={1: "policy.md"},
        session_evidence_by_ref={},
        structured_meta_by_n={1: {"is_superseded": True, "conflict_status": "ACTIVE_CONFLICT"}},
    )
    assert outcome.answer_status == "answered"
    assert len(captured_prompts) == 1
    assert "[risk:superseded,active_conflict]" in captured_prompts[0]


# ---------------------------------------------------------------------------
# 3. Forensic NB2: session_context/extractor.py _VERSION_SUFFIX_RE ReDoS
# ---------------------------------------------------------------------------


def test_forensic_nb2_extractor_version_suffix_re_linear() -> None:
    for payload in (" " * 1600 + "x", "a" + " " * 1600 + "x", "a " * 800 + "x", "v1 " * 600 + "x"):
        elapsed = _best_ms(lambda p=payload: sc_extractor._VERSION_SUFFIX_RE.match(p))
        assert sc_extractor._VERSION_SUFFIX_RE.match(payload) is None
        assert elapsed < 5.0, f"_VERSION_SUFFIX_RE took {elapsed:.3f}ms on {payload[:20]!r}"

    # Valid versioned entities still normalize properly
    assert sc_extractor.normalize_entity_key("Postgres 16") == "entity:postgresql 16"
    assert sc_extractor.normalize_entity_key("k8s v1.30.2") == "entity:kubernetes v1.30.2"
    assert sc_extractor.normalize_entity_key("PostgreSQL 18") == "entity:postgresql 18"


# ---------------------------------------------------------------------------
# 4. Challenger B1: Cross-chunk identifier bracket streaming & finalizer parity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_challenger_b1_cross_chunk_identifier_brackets_and_year_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Direct stateful streaming across multi-chunk and 1-char splits for items[1]
    for chunks in (
        ["Use items", "[", "1] ok"],
        ["Use items", "[1] ok"],
        list("Use items[1] ok"),
    ):
        pending = ""
        at_ls = True
        fence: str | None = None
        ends_ident = False
        flushed_all: list[str] = []
        for delta in chunks:
            flushed, pending, at_ls, fence = openai_api._split_unbuffered_citation_tail_stateful(
                pending + delta,
                at_line_start=at_ls,
                code_fence=fence,
                prev_ends_ascii_ident=ends_ident,
            )
            if flushed:
                ends_ident = bool(openai_api._ASCII_IDENT_CHAR_RE.match(flushed[-1]))
                flushed_all.append(flushed)
        assert pending == "", f"Over-buffered identifier bracket for chunks={chunks!r}: pending={pending!r}"
        assert "".join(flushed_all) == "Use items[1] ok"

    # 2) Prose citations [1, R1] and unspaced CJK citations 根据报告[1] STILL hold and strip at EOF
    for chunks, expected_flushed, expected_eof in (
        (["Tasks [1, ", "R", "99]."], "Tasks", "."),
        (["根据报告[", "99", "]"], "根据报告", ""),
    ):
        pending = ""
        at_ls = True
        fence = None
        ends_ident = False
        flushed_all = []
        for delta in chunks:
            flushed, pending, at_ls, fence = openai_api._split_unbuffered_citation_tail_stateful(
                pending + delta,
                at_line_start=at_ls,
                code_fence=fence,
                prev_ends_ascii_ident=ends_ident,
            )
            if flushed:
                ends_ident = bool(openai_api._ASCII_IDENT_CHAR_RE.match(flushed[-1]))
                flushed_all.append(flushed)
        assert "".join(flushed_all) == expected_flushed
        assert pending != ""
        eof = openai_api._resolve_turn_eof_pending(
            pending,
            at_line_start=at_ls,
            code_fence=fence,
            has_prior_turn_text=bool(flushed_all),
            prior_ends_non_ws=bool(flushed_all) and not flushed_all[-1][-1].isspace(),
            prev_ends_ascii_ident=ends_ident,
        )
        assert eof == expected_eof

    # 3) agent_service._finalize_answer_citations preserves items[1] and 4-digit prose years [2026]
    canon_ident, used_ident = agent_service._finalize_answer_citations("Use items[1] ok", [])
    assert canon_ident == "Use items[1] ok"
    assert used_ident == []
    assert openai_api._compute_unstreamed_suffix("Use items[1] ok", canon_ident) == ""

    canon_year, used_year = agent_service._finalize_answer_citations("In [2026] ok", [])
    assert canon_year == "In [2026] ok"
    assert used_year == []
    assert openai_api._compute_unstreamed_suffix("In [2026] ok", canon_year) == ""

    canon_years, used_years = agent_service._finalize_answer_citations("Compare [2025, 2026] ok", [])
    assert canon_years == "Compare [2025, 2026] ok"
    assert used_years == []

    # Invalid prose citation [99] is still stripped
    canon_bad, _ = agent_service._finalize_answer_citations("Claim [99].", [])
    assert canon_bad == "Claim."

    # 4) End-to-end OpenAI SSE endpoint streaming split chunks ["Use items", "[", "1] ok"]
    agent = SimpleNamespace(id="agent-b1", name="Tester", persona={})
    monkeypatch.setattr(openai_api.svc, "get_agent", AsyncMock(return_value=agent))
    monkeypatch.setattr(openai_api.svc, "resolve_sources", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        openai_api.svc,
        "build_ask_context",
        lambda **_kwargs: AskPlan(
            query="q",
            user_message_id="u-b1",
            messages=[{"role": "user", "content": "q"}],
            citations=[],
            session_citations=[],
            route_decision={"coarse_intent": "CHAT", "degraded": False},
        ),
    )

    async def fake_stream(*_args, **_kwargs):
        yield AgentStreamEvent(type=EventType.RUN_STARTED.value, data={"payload": {"grounding_required": False}})
        for part in ("Use items", "[", "1] ok"):
            yield AgentStreamEvent(type=EventType.MESSAGE_DELTA.value, data={"payload": {"delta": part}})
        yield AgentStreamEvent(
            type=EventType.RUN_COMPLETED.value,
            data={"payload": {"output": "Use items[1] ok", "citations": []}},
        )

    monkeypatch.setattr(openai_api.agent_service, "generate_stream", fake_stream)
    resp = await openai_api.chat_completions(
        agent_id="agent-b1",
        body=openai_api.ChatCompletionRequest(
            messages=[openai_api.ChatMessage(role="user", content="q")],
            stream=True,
        ),
        _user=SimpleNamespace(name="User"),
        owner_key="owner-1",
        principal=_principal(),
        session=SimpleNamespace(),
        engine_manager=SimpleNamespace(),
        llm=SimpleNamespace(configured=True),
        tool_registry=SimpleNamespace(),
        agent_runtime=SimpleNamespace(),
    )
    raw_body = "".join(
        [c.decode() if isinstance(c, bytes) else c async for c in resp.body_iterator]
    )
    assembled = "".join(
        (json.loads(line[6:]).get("choices") or [{}])[0].get("delta", {}).get("content", "")
        for line in raw_body.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    )
    assert assembled == "Use items[1] ok"


# ---------------------------------------------------------------------------
# 5. Challenger B2: QdrantVectorStore._normalize_score NaN / Inf guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("distance", ["cosine", "dot", "euclid", "manhattan"])
@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf")])
def test_challenger_b2_qdrant_normalize_score_non_finite_returns_zero(
    distance: str, bad_score: float
) -> None:
    out = QdrantVectorStore._normalize_score(bad_score, distance)
    assert math.isfinite(out)
    assert out == 0.0


# ---------------------------------------------------------------------------
# 6. Challenger B4 & B5: LLMClient.complete_with_options & redact_secrets
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_challenger_b4_complete_with_options_routes_thinking_via_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    async def fake_litellm(**kwargs: Any) -> Any:
        captured.append(dict(kwargs))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=None,
        )

    monkeypatch.setattr(llm_module, "_litellm_completion", fake_litellm)

    # 1) Non-thinking OpenAI model (gpt-4o): MUST NOT leak enable_thinking or reasoning_effort
    gpt_client = LLMClient(
        Settings(_env_file=None, llm_provider="openai", llm_api_key="sk-test", llm_model="gpt-4o")
    )
    await gpt_client.complete_with_options(
        [{"role": "user", "content": "hi"}],
        enable_thinking=False,
    )
    assert "enable_thinking" not in (captured[-1].get("extra_body") or {})
    assert "reasoning_effort" not in captured[-1]

    # 2) DeepSeek v4 model: routes to extra_body.thinking = {"type": "enabled" | "disabled"}
    ds_client = LLMClient(
        Settings(
            _env_file=None,
            llm_provider="openai",
            llm_api_key="sk-test",
            llm_model="deepseek-v4-flash",
        )
    )
    await ds_client.complete_with_options(
        [{"role": "user", "content": "reason"}],
        enable_thinking=True,
    )
    assert captured[-1]["extra_body"]["thinking"] == {"type": "enabled"}
    assert "enable_thinking" not in captured[-1]["extra_body"]

    await ds_client.complete_with_options(
        [{"role": "user", "content": "fast"}],
        enable_thinking=False,
    )
    assert captured[-1]["extra_body"]["thinking"] == {"type": "disabled"}

    # 3) Qwen3 model: routes to enable_thinking + thinking_budget
    qwen_client = LLMClient(
        Settings(
            _env_file=None,
            llm_provider="openai",
            llm_api_key="sk-test",
            llm_model="Qwen/Qwen3-8B",
        )
    )
    await qwen_client.complete_with_options(
        [{"role": "user", "content": "reason"}],
        enable_thinking=True,
        thinking_budget=512,
    )
    assert captured[-1]["extra_body"]["enable_thinking"] is True
    assert captured[-1]["extra_body"]["thinking_budget"] == 512


def test_challenger_b5_redact_secrets_handles_json_quoted_keys_linearly() -> None:
    sample_json = '{"api_key": "raw_secret_999", \'password\': \'JsonPassword888\', "token": "tokval123"}'
    redacted = redact_secrets(sample_json)
    assert "raw_secret_999" not in redacted
    assert "JsonPassword888" not in redacted
    assert "tokval123" not in redacted
    assert "[REDACTED]" in redacted

    # Already-redacted JSON / headers must stay intact (no double redaction)
    already = '{"api_key": "[REDACTED]", "authorization": "Bearer [REDACTED]"}'
    assert redact_secrets(already) == already

    # Linear ReDoS bound (< 2ms)
    for adv in ("password" + " " * 2000 + "x", "'" * 2000 + "x", '"api_key": ' + " " * 2000 + "x"):
        assert _best_ms(lambda s=adv: redact_secrets(s)) < 2.0


# ---------------------------------------------------------------------------
# 7. Challenger B6: knowledge_conflict_service non-string raw_content guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_raw", [123, None, {"items": []}, ["unexpected"]])
async def test_challenger_b6_conflict_classifier_non_string_raw_content_fails_closed(
    bad_raw: Any,
) -> None:
    fake_ver = SimpleNamespace(
        authority_tier=2,
        effective_from=datetime(2025, 1, 1, tzinfo=UTC),
        scope_tags_json=None,
    )
    cand = knowledge_conflict_service.ConflictCandidate(
        pair_id="pair-b6",
        pair_key="pk-b6",
        cosine_similarity=0.85,
        new_document_id="d1",
        new_document_name="a.md",
        new_version_id="v1",
        new_version=fake_ver,  # type: ignore[arg-type]
        new_unit_id="u1",
        new_content_hash="h1",
        new_section_path="Policy",
        new_text="Employees receive 15 leave days.",
        new_security_partition_id="p1",
        existing_document_id="d2",
        existing_document_name="b.md",
        existing_version_id="v2",
        existing_version=fake_ver,  # type: ignore[arg-type]
        existing_unit_id="u2",
        existing_content_hash="h2",
        existing_section_path="Policy",
        existing_text="Employees receive 12 leave days.",
        existing_security_partition_id="p1",
    )
    stub_llm = SimpleNamespace(configured=True, complete=AsyncMock(return_value=bad_raw))
    result = await knowledge_conflict_service.classify_conflict_candidates(
        [cand],
        llm=stub_llm,
        project_id="proj-b6",
        document_version_id="v1",
    )
    assert result.degraded is True
    assert result.degraded_reason == "classifier_invalid_json"
    assert len(result.decisions) == 1
    assert result.decisions[0].degraded_fallback is True


# ---------------------------------------------------------------------------
# 8. Challenger N1 & N2: deps.py, meeting_javis.py, operational_catalog.py
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_challenger_n1_deps_rejects_empty_email_jwt_in_password_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "auth_mode", "password")
    token = create_access_token("u-empty-email")
    req = SimpleNamespace(state=SimpleNamespace())

    for bad_email in ("", "   ", None):
        bad_user = SimpleNamespace(id="u-empty-email", email=bad_email, is_active=True)
        monkeypatch.setattr(deps, "get_user", AsyncMock(return_value=bad_user))
        with pytest.raises(AuthError):
            await deps.get_current_user(req, token=token, session=SimpleNamespace())  # type: ignore[arg-type]
        assert await deps._authenticate_user_principal(SimpleNamespace(), token) is None  # type: ignore[arg-type]

    # Valid non-empty email succeeds
    good_user = SimpleNamespace(id="u-empty-email", email="user@example.com", is_active=True)
    monkeypatch.setattr(deps, "get_user", AsyncMock(return_value=good_user))
    authed = await deps.get_current_user(req, token=token, session=SimpleNamespace())  # type: ignore[arg-type]
    assert authed is good_user


@pytest.mark.asyncio
async def test_challenger_n2_meeting_javis_cjk_repair_rejects_non_string_return(
    caplog: pytest.LogCaptureFixture,
) -> None:
    original = "Dự án có 3 任务 đang mở [R1]."

    llm_opts_int = SimpleNamespace(complete_with_options=AsyncMock(return_value=123))
    with caplog.at_level(logging.WARNING):
        out1 = await meeting_javis._repair_unrequested_cjk_output(
            original, target_lang="vi", llm=llm_opts_int
        )
    assert out1 != "123"
    assert "3" in out1 and "[R1]" in out1 and "任务" not in out1

    llm_complete_int = SimpleNamespace(complete=AsyncMock(return_value=456))
    out2 = await meeting_javis._repair_unrequested_cjk_output(
        original, target_lang="vi", llm=llm_complete_int
    )
    assert out2 != "456"
    assert "3" in out2 and "[R1]" in out2 and "任务" not in out2


@pytest.mark.asyncio
async def test_challenger_n2_operational_catalog_guards_non_mapping_schema_and_payload() -> None:
    malformed_spec = OperationalToolSpec(
        name="continuum_list_tasks",
        summary="List tasks",
        description="List tasks in project",
        input_schema={"type": "object", "properties": ["not-a-mapping"], "required": "bad"},  # type: ignore[dict-item]
        read_only=True,
        destructive=False,
        write_policy="read",
        output_hint="dict",
    )
    catalog = OperationalCatalog(catalog_hash="h1", tools=[malformed_spec])
    sig = catalog.render_tool_signature(malformed_spec)
    assert "continuum_list_tasks()" in sig
    found = catalog.search("tasks")
    assert [t.name for t in found] == ["continuum_list_tasks"]

    bad_ipc = SimpleNamespace(get_catalog=AsyncMock(return_value=None))
    cache = OperationalCatalogCache(bad_ipc)  # type: ignore[arg-type]
    res = await cache.get(cap="cap-1")
    assert isinstance(res, OperationalCatalog)
    assert res.tools == ()


# ---------------------------------------------------------------------------
# 9. Challenger N3 + Primary Reviewer NB1: temporal_date_parser.py
# ---------------------------------------------------------------------------


def test_challenger_n3_and_nb1_temporal_non_temporal_dau_prefixes_and_headroom() -> None:
    # Non-temporal compound prefixes before "đầu <YEAR>" MUST NOT parse as Q1
    for query in (
        "Top công ty hàng đầu 2025",
        "top cong ty hang dau 2025",
        "Sự kiện lần đầu 2025",
        "Kế hoạch ban đầu 2025",
        "Kết quả bước đầu 2025",
        "Danh sách tốp đầu 2025",
        "Danh sách top đầu 2025",
        "Đánh giá giai đoạn đầu 2025",
    ):
        assert temporal_date_parser.extract_as_of_datetime(query) is None, (
            f"Non-temporal compound prefix falsely parsed as date: {query!r}"
        )

    # "Top công ty hàng đầu năm 2025" -> full year 2025 (Dec 31), NOT Q1 (Mar 31)
    assert temporal_date_parser.extract_as_of_datetime("Top công ty hàng đầu năm 2025") == datetime(
        2025, 12, 31, 23, 59, 59, 999999, tzinfo=UTC
    )

    # Genuine early-year temporal phrases MUST still resolve to Q1 (2025-03-31)
    q1_2025 = datetime(2025, 3, 31, 23, 59, 59, 999999, tzinfo=UTC)
    for query in ("đầu 2025", "đầu năm 2025", "từ đầu 2025", "Chính sách vào đầu năm 2025"):
        assert temporal_date_parser.extract_as_of_datetime(query) == q1_2025, query

    # NB1: >2x latency headroom under 5ms cap on 4080-char repeated invalid dates
    payload = ("ngày 32 tháng 1 năm 2025 " * 170)[:4080]
    temporal_date_parser.extract_as_of_datetime("31/2/2025")
    elapsed = _best_ms(lambda: temporal_date_parser.extract_as_of_datetime(payload))
    assert temporal_date_parser.extract_as_of_datetime(payload) is None
    assert elapsed < 2.5, f"Repeated invalid Vietnamese date payload took {elapsed:.3f}ms (target < 2.5ms)"


# ---------------------------------------------------------------------------
# 10. Primary Reviewer B3: litellm dotenv isolation via conftest.py
# ---------------------------------------------------------------------------


def test_reviewer_b3_litellm_import_does_not_pollute_settings_defaults() -> None:
    import litellm  # noqa: F401

    fresh = Settings(_env_file=None)
    assert fresh.decision_provider == "disabled"
    assert fresh.embedding_base_url is None


# ---------------------------------------------------------------------------
# 11. Round 2 Polish: URL Redaction O(N), Escaped/Multi-Token JSON Redaction,
#     Pure Refusal Symmetry, 99999% Hallucination Block, Directional Bounds,
#     Nested required Guard & Stale enable_thinking Cleanup
# ---------------------------------------------------------------------------


def test_r2_redact_secrets_url_linear_and_escaped_json_and_nested_objects() -> None:
    # 1) Primary Reviewer B1 / Forensic NB1: 20KB contiguous payloads complete in < 5ms
    for label, payload in [
        ("alpha_20k", "A" * 20_000),
        ("url_no_at_20k", "http://" + "a" * 20_000 + ":"),
        ("eyJ_20k", "eyJ" + "a" * 20_000 + "!"),
        ("sk_20k", "sk-" + "a" * 20_000 + "!"),
    ]:
        elapsed = _best_ms(lambda p=payload: llm_module.redact_secrets(p))
        assert elapsed < 5.0, f"redact_secrets({label}) took {elapsed:.3f}ms (target < 5ms)"

    # URL credentials across RFC 3986 schemes still redact cleanly
    assert (
        llm_module.redact_secrets("postgresql://admin:s3cr3t@db:5432/sag")
        == "postgresql://[REDACTED]:[REDACTED]@db:5432/sag"
    )
    assert (
        llm_module.redact_secrets("redis+tls://user:p4ss@cache:6379/0")
        == "redis+tls://[REDACTED]:[REDACTED]@cache:6379/0"
    )

    # 2) Challenger B3: escaped JSON quotes, multi-token passphrases, short Bearer/Token, and nested JSON objects
    escaped = r'body="{\"api_key\": \"raw_secret_999\", \"password\": \"JsonPassword888\"}"'
    redacted_escaped = llm_module.redact_secrets(escaped)
    assert "raw_secret_999" not in redacted_escaped
    assert "JsonPassword888" not in redacted_escaped

    multi_token = llm_module.redact_secrets(
        '{"password": "my secret pass 123", "authorization": "Token my_raw_auth_token_999"}'
    )
    assert "my secret pass 123" not in multi_token
    assert "secret pass" not in multi_token
    assert "my_raw_auth_token_999" not in multi_token

    short_bearer = llm_module.redact_secrets('{"authorization": "Bearer short99"}')
    assert "short99" not in short_bearer

    # Non-secret nested JSON object keyed "token" MUST stay intact (not corrupted)
    nested_obj = '{"token": {"type": "usage", "count": 120}}'
    assert llm_module.redact_secrets(nested_obj) == nested_obj


def test_r2_claim_repair_pure_refusal_99999_pct_and_directional_bounds() -> None:
    # 1) Challenger B1: Uncited pure refusals with comma-free "nhưng"/"but" stay looks_like_pure_refusal=True
    for refusal in (
        "Tài liệu có đề cập nhưng không có đủ thông tin.",
        "Tài liệu có đề cập chủ đề này nhưng không có đủ thông tin chi tiết.",
        "The document mentions this topic but does not contain enough information.",
    ):
        pre = claim_repair_service.run_deterministic_pre_audit(
            answer=refusal,
            evidence_by_n={1: "SLA là 99.9%."},
            session_evidence_by_ref={},
        )
        assert pre.looks_like_pure_refusal is True, refusal

    # Cited comma-free partial negative MUST still NOT be treated as pure refusal
    partial_pre = claim_repair_service.run_deterministic_pre_audit(
        answer="SLA là 99.9% [1] nhưng tài liệu không nêu penalty.",
        evidence_by_n={1: "SLA là 99.9%."},
        session_evidence_by_ref={},
    )
    assert partial_pre.looks_like_pure_refusal is False

    # 2) Challenger B2: 1000x hallucinated percentage (99999% vs 99.999%, 1500% vs 1.500%) MUST fail both boundary & fast-pass
    assert not claim_repair_service._number_matches_passage_boundary(
        "99999", True, "SLA đạt 99.999% trong năm."
    )
    assert not claim_repair_service._number_matches_passage_boundary(
        "1500", True, "Lãi suất là 1.500%."
    )
    assert not claim_repair_service.can_fast_pass_claim_audit(
        query="Mức SLA cam kết là bao nhiêu?",
        answer="Mức SLA cam kết là 99999% [1].",
        evidence_by_n={1: "Mức SLA cam kết là 99.999%."},
        search_context_called=True,
    )

    # 3) Challenger NB5: "không quá" directional drop with another "không", and dropping 1 of 2 bounds
    assert not claim_repair_service.can_fast_pass_claim_audit(
        query="Thời gian phản hồi là bao lâu?",
        answer="Hệ thống không tắt nguồn và thời gian phản hồi là 24 giờ [1].",
        evidence_by_n={1: "Hệ thống không tắt nguồn và thời gian phản hồi không quá 24 giờ."},
        search_context_called=True,
    )
    assert not claim_repair_service.can_fast_pass_claim_audit(
        query="Thời gian xử lý quy định thế nào?",
        answer="Thời gian xử lý tối thiểu 2 giờ và 24 giờ [1].",
        evidence_by_n={1: "Thời gian xử lý tối thiểu 2 giờ và tối đa 24 giờ."},
        search_context_called=True,
    )


def test_r2_operational_catalog_nested_required_and_litellm_stale_thinking_cleanup() -> None:
    from sag_api.core.litellm_policy import apply_litellm_completion_policy

    # 1) Challenger NB4: non-iterable nested `required` does not crash render_tool_signature
    spec = OperationalToolSpec(
        name="t",
        summary="s",
        description="d",
        input_schema={
            "properties": {
                "cfg": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "required": 123,
                }
            }
        },
        read_only=True,
        destructive=False,
        write_policy="read",
        output_hint="",
    )
    rendered = OperationalCatalog("h", [spec]).render_tool_signature(spec)
    assert "t(" in rendered

    # 2) Challenger NB6: stale extra_body["enable_thinking"]=True is cleared when setting thinking={"type":"disabled"}
    for model_name in ("deepseek-v4-flash", "claude-sonnet-4"):
        s = Settings(_env_file=None, llm_provider="openai", llm_model=model_name, llm_api_key="sk-test12345678")
        req = apply_litellm_completion_policy(
            s,
            {
                "model": model_name,
                "messages": [{"role": "user", "content": "hi"}],
                "extra_body": {"enable_thinking": True},
                "_sag_thinking_override": (False, None),
            },
        )
        assert req["extra_body"].get("thinking") == {"type": "disabled"}
        assert "enable_thinking" not in req["extra_body"]

    # 3) Temporal non-temporal "dẫn đầu 2025" / "đứng đầu 2025" excluded
    assert temporal_date_parser.extract_as_of_datetime("Top công ty dẫn đầu 2025") is None
    assert temporal_date_parser.extract_as_of_datetime("Doanh nghiệp đứng đầu 2025") is None


def test_r3_redact_truncated_escaped_quotes_redis_acl_qwen_thinking_and_negation_parity() -> None:
    from sag_api.core.litellm_policy import apply_litellm_completion_policy

    # 1) Challenger R3 B1 + NB2: truncated/unclosed quoted secrets, inner escaped quotes,
    #    double-escaped JSON, multiline secrets, Redis empty-user ACL URL, and unquoted Authorization headers
    for secret_token, sample in [
        ("my_raw_provider_key_999", 'BadRequestError: status=400 body={"error": "bad", "api_key": "my_raw_provider_key_999'),
        ("raw_secret_999_truncated", '{"api_key": "raw_secret_999_truncated'),
        ("my_password_999_trunc", "{'password': 'my_password_999_trunc"),
        ("line2_secret_888", '{"secret": "line1_secret_999\nline2_secret_888"}'),
        ("secret_pass_999", r'{"password": "my\"secret_pass_999", "ok": 1}'),
        ("s_my_secret_999", r"{'password': 'it\'s_my_secret_999'}"),
        ("def_secret_999", r'body="{\"password\": \"abc\\\"def_secret_999\"}"'),
        ("def_secret_999", r'body="{\"password\": \"abc\\\\def_secret_999\"}"'),
        ("raw_secret_999", r'body="{\\"api_key\\": \\"raw_secret_999\\"}"'),
        ("redis_acl_pass99", "redis://:redis_acl_pass99@cache:6379/0"),
        ("my_raw_auth_token_999", "Authorization: Token my_raw_auth_token_999"),
        ("short99", "Authorization: Bearer short99"),
    ]:
        redacted = llm_module.redact_secrets(sample)
        assert secret_token not in redacted, (sample, redacted)
        # Strict idempotency
        assert llm_module.redact_secrets(redacted) == redacted, (sample, redacted)

    # Preserves adjacent non-secret fields after escaped-quote value
    assert '"ok": 1' in llm_module.redact_secrets(r'{"password": "my\"secret_pass_999", "ok": 1}')

    # 2) Challenger R3 B2: Qwen pops stale `thinking`, and explicit enable clears stale `reasoning_effort="none"`
    qwen_s = Settings(_env_file=None, llm_provider="openai", llm_model="Qwen/Qwen3.5-35B-A3B", llm_api_key="sk-test12345678")
    qwen_off = apply_litellm_completion_policy(
        qwen_s,
        {
            "model": "Qwen/Qwen3.5-35B-A3B",
            "messages": [{"role": "user", "content": "hi"}],
            "extra_body": {"thinking": {"type": "enabled", "budget_tokens": 1024}},
            "_sag_thinking_override": (False, None),
        },
    )
    assert "thinking" not in qwen_off["extra_body"]
    assert qwen_off["extra_body"]["enable_thinking"] is False

    qwen_on = apply_litellm_completion_policy(
        qwen_s,
        {
            "model": "Qwen/Qwen3.5-35B-A3B",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            "extra_body": {"thinking": {"type": "disabled"}},
            "_sag_thinking_override": (True, 512),
        },
    )
    assert "thinking" not in qwen_on["extra_body"]
    assert "reasoning_effort" not in qwen_on
    assert qwen_on["extra_body"]["enable_thinking"] is True
    assert qwen_on["extra_body"]["thinking_budget"] == 512

    # 3) Challenger R3 B3: Negation parity requires exact set match (dropping cấm/trừ khi/unless/miễn defers to Critic)
    for query_txt, ans_txt, ev_txt in [
        (
            "Quy định bảo mật thế nào?",
            "Nhân viên không chia sẻ mật khẩu và truy cập thiết bị lạ [1].",
            "Nhân viên không chia sẻ mật khẩu và cấm truy cập thiết bị lạ.",
        ),
        (
            "Điều kiện hoàn tiền?",
            "Nhân viên không được hoàn tiền có hóa đơn gốc hợp lệ [1].",
            "Nhân viên không được hoàn tiền trừ khi có hóa đơn gốc hợp lệ.",
        ),
        (
            "Reimbursement rule?",
            "Employees are not reimbursed with original receipts [1].",
            "Employees are not reimbursed unless with original receipts.",
        ),
        (
            "Quy định phí thuế?",
            "Khách hàng không nộp phí và chịu thuế dịch vụ [1].",
            "Khách hàng không nộp phí và miễn chịu thuế dịch vụ.",
        ),
    ]:
        assert not claim_repair_service.can_fast_pass_claim_audit(
            query=query_txt,
            answer=ans_txt,
            evidence_by_n={1: ev_txt},
            search_context_called=True,
        ), (ans_txt, ev_txt)

    # 4) Challenger R3 NB1 & NB4: unhashable top-level `required` & quote/verb non-temporal prefixes
    spec_dict_req = OperationalToolSpec(
        name="t2",
        summary="s",
        description="d",
        input_schema={"properties": {"a": {"type": "string"}}, "required": [{"a": 1}]},
        read_only=True,
        destructive=False,
        write_policy="read",
        output_hint="",
    )
    assert "t2(" in OperationalCatalog("h", [spec_dict_req]).render_tool_signature(spec_dict_req)
    for phrase in ("Dự án bắt đầu 2025", "Kế hoạch khởi đầu 2025", 'Top "dẫn đầu 2025"'):
        assert temporal_date_parser.extract_as_of_datetime(phrase) is None, phrase


def test_r4_redact_compound_tail_nested_json_backslash_and_claim_multiplicity_order() -> None:
    import json

    from sag_api.core.litellm_policy import apply_litellm_completion_policy

    # 1) Challenger R4 B1: unquoted compound credentials never leak tail after partial redaction
    for secret_tail, sample in [
        ("secret999999", "Authorization: Bearer key12345678:secret999999"),
        ("secret999999", "Authorization: Bearer key12345678$secret999999"),
        ("real_secret_part2", "token=sk-12345678:real_secret_part2"),
    ]:
        redacted = llm_module.redact_secrets(sample)
        assert secret_tail not in redacted, (sample, redacted)
        assert llm_module.redact_secrets(redacted) == redacted

    # Compound Token + sk-... keeps clean non-doubled brackets
    assert llm_module.redact_secrets("Authorization: Token sk-1234567890") == "Authorization: Token [REDACTED]"

    # 2) Challenger R4 B2a/b/c: valid 2-layer json.dumps trailing backslashes, truncated nested JSON
    #    inside outer JSON envelope, and backslash-truncated quoted values
    nested_bs_1 = json.dumps({"error": json.dumps({"api_key": "my_secret_999\\"})})
    nested_bs_2 = json.dumps({"error": json.dumps({"api_key": "my_secret_999\\\\"})})
    nested_bs_adj = json.dumps({"error": json.dumps({"api_key": "my_secret_999\\", "ok": 1})})
    for sample in (
        nested_bs_1,
        nested_bs_2,
        nested_bs_adj,
        r'{"error": "{\"api_key\": \"raw_secret_999", "status": 400}',
        r'{"error": "{\\"api_key\\": \\"raw_secret_999", "ok": 1}',
        '{"api_key": "my_secret_999\\',
        "{'password': 'my_secret_999\\",
        r'body="{\"api_key\": \"raw_secret_999' + "\\",
    ):
        redacted = llm_module.redact_secrets(sample)
        assert "my_secret_999" not in redacted and "raw_secret_999" not in redacted, (sample, redacted)
        assert llm_module.redact_secrets(redacted) == redacted
    # Adjacent non-secret field preserved cleanly after 2-layer trailing-backslash secret
    assert '\\"ok\\": 1' in llm_module.redact_secrets(nested_bs_adj)

    # 3) Challenger R4 B3a/b: multiplicity drop, directional order swap, and bare ít hơn / nhiều hơn / exceeding
    for query_txt, ans_txt, ev_txt in [
        (
            "Nhân viên chia sẻ mật khẩu thiết bị thế nào?",
            "Nhân viên không chia sẻ mật khẩu và truy cập thiết bị lạ [1].",
            "Nhân viên không chia sẻ mật khẩu và không truy cập thiết bị lạ.",
        ),
        (
            "Security policy?",
            "Employees must not share passwords and access unknown devices [1].",
            "Employees must not share passwords and not access unknown devices.",
        ),
        (
            "Hạn mức chi phí?",
            "Chi phí không quá 10 triệu và phụ cấp 5 triệu [1].",
            "Chi phí không quá 10 triệu và phụ cấp không quá 5 triệu.",
        ),
        (
            "Ngân sách dự án hàng tháng?",
            "Ngân sách dự án cần 10 triệu đồng mỗi tháng [1].",
            "Ngân sách dự án cần nhiều hơn 10 triệu đồng mỗi tháng.",
        ),
        (
            "Thời gian xử lý?",
            "Thời gian xử lý 5 ngày làm việc [1].",
            "Thời gian xử lý ít hơn 5 ngày làm việc.",
        ),
        (
            "Approval threshold?",
            "Costs 10 million require director approval [1].",
            "Costs exceeding 10 million require director approval.",
        ),
        (
            "Quý 1 và quý 2 tăng giảm thế nào?",
            "Quý 1 giảm 10% và quý 2 tăng 5% [1].",
            "Quý 1 tăng 10% và quý 2 giảm 5%.",
        ),
    ]:
        assert not claim_repair_service.can_fast_pass_claim_audit(
            query=query_txt,
            answer=ans_txt,
            evidence_by_n={1: ev_txt},
            search_context_called=True,
        ), (ans_txt, ev_txt)

    # Positive twin for directional swap (non-vacuous proof that ordered list parity drives the rejection)
    assert claim_repair_service.can_fast_pass_claim_audit(
        query="Quý 1 và quý 2 tăng giảm thế nào?",
        answer="Quý 1 tăng 10% và quý 2 giảm 5% [1].",
        evidence_by_n={1: "Quý 1 tăng 10% và quý 2 giảm 5%."},
        search_context_called=True,
    )

    # 4) Challenger R4 NB2 & NB4: explicit disable overrides stale reasoning_effort="high"; bracket/verb prefixes
    qwen_s = Settings(_env_file=None, llm_provider="openai", llm_model="Qwen/Qwen3.5-35B-A3B", llm_api_key="sk-test12345678")
    qwen_disabled = apply_litellm_completion_policy(
        qwen_s,
        {
            "model": "Qwen/Qwen3.5-35B-A3B",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "high",
            "_sag_thinking_override": (False, None),
        },
    )
    assert qwen_disabled["reasoning_effort"] == "none"
    for phrase in ("Top [dẫn đầu 2025]", "Top/hàng đầu 2025", "Lễ mở đầu 2025", "Trận đối đầu 2025"):
        assert temporal_date_parser.extract_as_of_datetime(phrase) is None, phrase


def test_r5_redact_outer_envelope_backslash_truncation_multiline_and_stale_reasoning_effort() -> None:
    import json

    from sag_api.core.litellm_policy import apply_litellm_completion_policy

    # 1) Challenger R5 B1a: truncated escaped JSON ending in trailing backslashes inside outer JSON envelope
    env_samples = [
        ("my_secret_999", json.dumps({"error": '{"api_key": "my_secret_999\\', "status": 400}), '"status": 400'),
        ("my_secret_999", json.dumps({"error": '{"api_key": "my_secret_999\\\\\\', "status": 400}), '"status": 400'),
        ("my_secret_999", json.dumps({"error": '{"api_key": "my_secret_999\\'}), None),
        ("raw_secret_999", r'{"error": "{\\"api_key\\": \\"raw_secret_999\\\\", "ok": 1}', '"ok": 1'),
        ("raw_secret_999", r'{"error": "{\\"api_key\\": \\"raw_secret_999\", "ok": 1}', '"ok": 1'),
        ("raw_secret_999", r'{"error": "{\\"api_key\\": \\"raw_secret_999\\\", "ok": 1}', '"ok": 1'),
    ]
    for secret, sample, keep_field in env_samples:
        redacted = llm_module.redact_secrets(sample)
        assert secret not in redacted, (sample, redacted)
        assert llm_module.redact_secrets(redacted) == redacted
        if keep_field:
            assert keep_field in redacted, (sample, redacted)

    # 2) Challenger R5 B1b: 1-layer json.dumps multiline/tab/unicode escapes in single- & double-escaped JSON
    multiline_samples = [
        ("SUPER_SECRET_12345", json.dumps({"error": '{"secret": "-----BEGIN KEY-----\nSUPER_SECRET_12345\n-----END KEY-----"}'})),
        ("secret_p2", json.dumps({"error": '{"password": "secret_p1\tsecret_p2"}', "status": 400})),
        ("raw_secret", r'{"error": "{\"api_key\": \"raw_secret\u0041999\"}"}'),
        ("raw_secret", r'{"error": "{\"api_key\": \"raw_secret\\\n999\"}"}'),
        ("ret", r'{"error": "{\\"api_key\\": \\"sec\\nret\\"}"}'),
        ("ret", r'{"error": "{\\"api_key\\": \\"sec\nret\\"}"}'),
    ]
    for secret, sample in multiline_samples:
        redacted = llm_module.redact_secrets(sample)
        assert secret not in redacted, (sample, redacted)
        assert llm_module.redact_secrets(redacted) == redacted

    # 3) Challenger R5 NB1: stale reasoning_effort ("high" / "NONE") cleared when thinking is explicitly enabled
    for model_name in ("Qwen/Qwen3.5-35B-A3B", "deepseek/deepseek-v4-flash", "anthropic/claude-sonnet-4"):
        s = Settings(_env_file=None, llm_provider="openai", llm_model=model_name, llm_api_key="sk-test12345678")
        for stale_effort in ("high", "NONE", "none"):
            req = apply_litellm_completion_policy(
                s,
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": stale_effort,
                    "_sag_thinking_override": (True, 512),
                },
            )
            assert "reasoning_effort" not in req, (model_name, stale_effort, req)
