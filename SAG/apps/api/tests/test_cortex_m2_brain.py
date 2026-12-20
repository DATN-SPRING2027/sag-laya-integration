"""TDD tests for Cortex M2/M3/M4: Blackboard, Probe-first (R1), Pivot Policy (R2),
ACL KnowledgeMap cache (R3), ConflictResolver (R4), SSE/FE contract (R5),
lower-only LLM assess (I7), safe ReAct fallback (I8), operational delegation (M3),
and claim.verified streaming (M4).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from sag_agent import AgentRuntime, CancellationToken, EventType, ModelChunk, ModelRequest, ToolCall, Usage
from sag_api.core.config import settings
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.cortex.assessor import assess_state
from sag_api.cortex.controller import CortexController
from sag_api.cortex.governor import MetacognitiveGovernor
from sag_api.cortex.knowledge_map import (
    build_knowledge_map,
    clear_knowledge_map_cache,
    compute_partition_fingerprint,
)
from sag_api.cortex.ledger import EvidenceLedger, compute_evidence_confidence
from sag_api.cortex.pivot_policy import plan_pivot_probes
from sag_api.cortex.probes import ProbeAPI, ProbeResult
from sag_api.cortex.reasoner import resolve_evidence_pair
from sag_api.cortex.reranker import RerankResult
from sag_api.cortex.state import (
    AnswerContract,
    AnswerSlot,
    CognitiveState,
    EvidenceItem,
    Gap,
    GapType,
    LineageEdge,
    ProbeKind,
    ProbeSpec,
    QuestionFrame,
    ResolutionKind,
    SlotStatus,
)
from sag_api.sag.dto import RetrievedSection, SearchOutcome
from sag_api.services import agent_service, search_unit_retrieval_service
from sag_api.services.agent_domain import AskPlan
from sag_api.tools.base import ToolContext
from sag_api.tools.builtin import SearchContextTool
from sag_api.tools.registry import ToolRegistry


def _principal(partitions: tuple[str, ...] = ("part-pay",)) -> VerifiedPrincipal:
    return VerifiedPrincipal(
        subject="u-cortex",
        organization_id="org-1",
        tenant_id="tenant-1",
        allowed_project_ids=frozenset({"proj-1"}),
        allowed_partition_ids=frozenset(partitions),
        issuer="test",
        key_id="kid-1",
        token_id="tok-cortex",
        issued_at=1_700_000_000,
        expires_at=1_900_000_000,
    )


def _sec(
    uid: str,
    doc: str,
    content: str,
    *,
    score: float = 0.85,
    version_no: int = 1,
    authority_tier: int | None = 1,
    effective_from: datetime | None = None,
    is_superseded: bool = False,
    conflict_status: str | None = None,
    scope_tags: tuple[str, ...] = (),
    evidence_role: str | None = None,
) -> RetrievedSection:
    return RetrievedSection(
        chunk_id=uid,
        search_unit_id=uid,
        document_id=f"doc-{uid}",
        document_version_id=f"ver-{uid}",
        document_name=doc,
        heading=doc,
        section_path="Section 1",
        page_from=1,
        page_to=1,
        anchor="p1:b0",
        source_id="src-1",
        source_config_id="cfg-1",
        content=content,
        score=score,
        version_no=version_no,
        authority_tier=authority_tier,
        effective_from=effective_from,
        is_superseded=is_superseded,
        conflict_status=conflict_status,
        scope_tags=scope_tags,
        evidence_role=evidence_role,
        canonical_evidence_verified=True,
    )


class FixedReranker:
    """Protocol-compliant deterministic reranker for unit tests."""

    def __init__(self, score_by_substring: dict[str, float], default: float = 0.5) -> None:
        self.score_by_substring = score_by_substring
        self.default = default

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        fallback_scores: Sequence[float] | None = None,
        top_n: int | None = None,
    ) -> RerankResult:
        del query, fallback_scores, top_n
        scores = []
        for doc in documents:
            matched = self.default
            for sub, val in self.score_by_substring.items():
                if sub in doc:
                    matched = val
                    break
            scores.append(matched)
        return RerankResult(scores=tuple(scores), model="test-reranker", latency_ms=1, used_reranker=True)


def test_r4_conflict_resolver_strict_precedence_and_conflicting_timestamp() -> None:
    """R4: explicit lineage -> is_superseded -> scope_tags -> authority(1>4) -> version(3.0>0.9) -> effective_from; NEVER updated_at."""
    # 1. Explicit lineage edge wins even if target has higher authority_tier
    e_new = EvidenceItem(
        ref="1", unit_id="u-new", document_name="ADR_v3.md", authority_tier=2, version_no=3, content="72h"
    )
    e_old = EvidenceItem(
        ref="2", unit_id="u-old", document_name="ADR_v1.md", authority_tier=1, version_no=1, content="12h"
    )
    res_edge = resolve_evidence_pair(
        e_new,
        e_old,
        lineage_edges=[LineageEdge(edge_type="SUPERSEDES", source_unit_id="u-new", target_unit_id="u-old")],
    )
    assert res_edge.kind == ResolutionKind.EXPLICIT_LINEAGE
    assert res_edge.winner_ref == "1"

    # 1b. Textual supersession (Refund_and_Cancellation_Policy_v5 supersedes ADR-001)
    e_refund = EvidenceItem(
        ref="1",
        unit_id="u-ref",
        document_name="Refund_and_Cancellation_Policy_v5.md",
        content="30 calendar days. This policy supersedes the outdated 14-day return window stated in superseded ADR-001.",
    )
    e_adr1 = EvidenceItem(
        ref="2",
        unit_id="u-adr1",
        document_name="Payment_Orchestration_ADR_v1_SUPERSEDED.md",
        content="ADR-001: Accept refund requests within 14 calendar days.",
    )
    res_text = resolve_evidence_pair(e_refund, e_adr1)
    assert res_text.kind == ResolutionKind.EXPLICIT_LINEAGE
    assert res_text.winner_ref == "1"

    # 2. is_superseded flag loses
    e_act = EvidenceItem(ref="1", unit_id="u1", document_name="A.md", is_superseded=False)
    e_sup = EvidenceItem(ref="2", unit_id="u2", document_name="B.md", is_superseded=True)
    res_sup = resolve_evidence_pair(e_act, e_sup)
    assert res_sup.kind == ResolutionKind.SUPERSEDED_LOSES
    assert res_sup.winner_ref == "1"

    # 3. Disjoint scope_tags -> SCOPED_EXCEPTION (coexistence, not contradiction)
    e_meridian = EvidenceItem(ref="1", unit_id="u1", document_name="P1.md", scope_tags=("meridian",))
    e_default = EvidenceItem(ref="2", unit_id="u2", document_name="P2.md", scope_tags=("internal",))
    res_scope = resolve_evidence_pair(e_meridian, e_default)
    assert res_scope.kind == ResolutionKind.SCOPED_EXCEPTION
    assert res_scope.winner_ref is None

    # 4. Authority tier: 1 (Chính thức) beats 4 (Nháp)
    e_official = EvidenceItem(ref="1", unit_id="u1", document_name="O.md", authority_tier=1)
    e_draft = EvidenceItem(ref="2", unit_id="u2", document_name="D.md", authority_tier=4)
    res_auth = resolve_evidence_pair(e_official, e_draft)
    assert res_auth.kind == ResolutionKind.AUTHORITY_TIER
    assert res_auth.winner_ref == "1"

    # 5. Version precedence (conflicting_timestamp.md: v3.0 beats v0.9 regardless of timestamps!)
    e_v3 = EvidenceItem(
        ref="1",
        unit_id="u3",
        document_name="Policy_v3.0.md",
        authority_tier=1,
        effective_from=datetime(2026, 8, 1, tzinfo=UTC),
    )
    e_v09 = EvidenceItem(
        ref="2",
        unit_id="u09",
        document_name="Policy_v0.9.md",
        authority_tier=1,
        effective_from=datetime(2026, 10, 1, tzinfo=UTC),
    )
    res_ver = resolve_evidence_pair(e_v3, e_v09)
    assert res_ver.kind == ResolutionKind.VERSION_PRECEDENCE
    assert res_ver.winner_ref == "1"


def test_i5_confidence_hard_rules() -> None:
    assert compute_evidence_confidence(base_score=0.95, is_superseded=True, conflict_status=None) == 0.0
    assert compute_evidence_confidence(base_score=0.95, is_superseded=False, conflict_status="SUPERSEDED_BY_UNIT") == 0.0
    assert compute_evidence_confidence(base_score=0.80, is_superseded=False, conflict_status="ACTIVE_CONFLICT") == 0.4
    assert compute_evidence_confidence(base_score=0.88, is_superseded=False, conflict_status=None) == 0.88


@pytest.mark.asyncio
async def test_r3_knowledge_map_cache_isolated_by_security_partition() -> None:
    """R3: Two principals on the SAME project with different partitions MUST NOT share cached documents."""
    clear_knowledge_map_cache()
    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    p_pay = _principal(("GRP-PAYMENT",))
    p_pub = _principal(("GRP-PUBLIC",))
    assert compute_partition_fingerprint(p_pay, ["src-1"]) != compute_partition_fingerprint(p_pub, ["src-1"])

    async def fake_catalog_pay(**_kw):
        return [
            SimpleNamespace(
                document_id="d-secret",
                document_version_id="v-secret",
                source_id="src-1",
                filename="Payment_Orchestration_ADR_v3.md",
                version_no=3,
                page_count=2,
                authority_tier=1,
                effective_from=None,
                top_headings=("Decision",),
            )
        ]

    async def fake_catalog_pub(**_kw):
        return [
            SimpleNamespace(
                document_id="d-pub",
                document_version_id="v-pub",
                source_id="src-1",
                filename="User_Manual.md",
                version_no=1,
                page_count=4,
                authority_tier=3,
                effective_from=None,
                top_headings=("Intro",),
            )
        ]

    frame = QuestionFrame(
        original_query="List docs",
        standalone_query="List docs",
        contract=AnswerContract(shape="document_list", slots=[AnswerSlot(id="s1", question="List docs")]),
    )
    api_pay = ProbeAPI(
        host_context=ToolContext(engine_manager=SimpleNamespace(), sources=[source], principal=p_pay),
        catalog_fn=fake_catalog_pay,
    )
    api_pub = ProbeAPI(
        host_context=ToolContext(engine_manager=SimpleNamespace(), sources=[source], principal=p_pub),
        catalog_fn=fake_catalog_pub,
    )

    map_pay, _ = await build_knowledge_map(frame=frame, probe_api=api_pay, principal=p_pay, project_id="proj-1")
    map_pub, _ = await build_knowledge_map(frame=frame, probe_api=api_pub, principal=p_pub, project_id="proj-1")

    assert [d["filename"] for d in map_pay.documents] == ["Payment_Orchestration_ADR_v3.md"]
    assert [d["filename"] for d in map_pub.documents] == ["User_Manual.md"]


def test_r2_pivot_policy_relaxes_only_system_inferred_filters_never_user_scope() -> None:
    """R2: EMPTY gap removes system_inferred document filter first, keeps user_scoped_source_ids intact,
    then widens to global_topic, then marks UNANSWERABLE if exhausted."""
    slot = AnswerSlot(id="s1", question="Restocking fee?")
    frame = QuestionFrame(
        original_query="Restocking fee?",
        standalone_query="Restocking fee?",
        contract=AnswerContract(slots=[slot]),
        user_scoped_source_ids=("src-user-pinned",),
    )
    gov = MetacognitiveGovernor.for_channel("chat")
    state = CognitiveState(
        frame=frame,
        budget=gov.budget,
        probes=[
            ProbeSpec(
                id="sem_1",
                kind=ProbeKind.SEMANTIC,
                args={"query": "Restocking fee?", "documents": ["Refund_Policy.md"], "top_k": 8},
                target_slots=["s1"],
                system_inferred_filters=True,
            )
        ],
        gaps=[Gap(slot_id="s1", type=GapType.EMPTY)],
    )
    ledger = EvidenceLedger()

    # Round 1: relaxes system_inferred `documents` filter; user_scoped_source_ids unchanged!
    piv1 = plan_pivot_probes(state, ledger, gov, round_index=2)
    assert len(piv1) == 1
    assert "documents" not in piv1[0].args
    assert state.frame.user_scoped_source_ids == ("src-user-pinned",)
    state.probes.extend(piv1)

    # Round 2: widens to global_topic + atemporal
    piv2 = plan_pivot_probes(state, ledger, gov, round_index=3)
    assert len(piv2) == 1
    assert piv2[0].args["mode"] == "global_topic"
    state.probes.extend(piv2)

    # Round 3: still EMPTY after global_topic -> marks slot UNANSWERABLE (no infinite spin!)
    piv3 = plan_pivot_probes(state, ledger, gov, round_index=4)
    assert piv3 == []
    assert slot.status == SlotStatus.UNANSWERABLE


@pytest.mark.asyncio
async def test_i7_llm_assess_can_only_lower_coverage_never_raise() -> None:
    """I7 invariant: LLM assess saying 'yes' cannot inflate coverage above deterministic_ceiling,
    while LLM assess saying 'no' lowers coverage and creates a WEAK gap."""
    s_low = AnswerSlot(id="s1", question="Low score fact")
    s_high = AnswerSlot(id="s2", question="High score but wrong answer")
    frame = QuestionFrame(
        original_query="Two facts",
        standalone_query="Two facts",
        contract=AnswerContract(slots=[s_low, s_high]),
    )
    gov = MetacognitiveGovernor.for_channel("chat")
    state = CognitiveState(frame=frame, budget=gov.budget)
    ledger = EvidenceLedger(
        reranker=FixedReranker({"DOC-LOW": 0.42, "DOC-HIGH": 0.88}),
    )
    ledger.add_sections([_sec("u1", "DOC-LOW.md", "Weak snippet.")], slot_ids=["s1"], probe_id="p1")
    ledger.add_sections([_sec("u2", "DOC-HIGH.md", "Unrelated high-rank snippet.")], slot_ids=["s2"], probe_id="p2")

    class ScriptedAssessLLM:
        async def complete(self, messages, **_kw) -> str:
            del messages
            return json.dumps(
                {
                    "slots": [
                        {"slot_id": "s1", "answers": "yes", "missing": ""},
                        {"slot_id": "s2", "answers": "no", "missing": "actual fee value"},
                    ]
                }
            )

    gaps = await assess_state(state, ledger, gov, llm=ScriptedAssessLLM(), use_llm_assess=True)
    # s1 deterministic ceiling = 0.42 -> LLM 'yes' MUST NOT inflate above 0.42!
    assert s_low.deterministic_ceiling == pytest.approx(0.42)
    assert s_low.coverage <= 0.42
    # s2 deterministic ceiling = 0.88 -> LLM 'no' MUST lower coverage to 0.25 and emit WEAK gap!
    assert s_high.deterministic_ceiling == pytest.approx(0.88)
    assert s_high.coverage == pytest.approx(0.25)
    assert any(g.slot_id == "s2" and g.type == GapType.WEAK for g in gaps)


@pytest.mark.asyncio
async def test_r1_probe_first_fast_path_uses_measured_coverage_not_router_confidence() -> None:
    """R1: Even with degraded router confidence=0.0, high measured rerank coverage enters Fast Path."""
    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    ctx = ToolContext(engine_manager=SimpleNamespace(), sources=[source], principal=_principal())
    sec = _sec("su-1", "Guide.md", "Thời gian lưu khóa là 72 giờ.")

    async def fake_retrieve(*_a, **_kw) -> SearchOutcome:
        return SearchOutcome(query="q", sections=[sec], stats={})

    class FastPathLLM:
        configured = True

        async def complete(self, messages, **_kw) -> str:
            sys_txt = messages[0]["content"]
            if "Cortex Frame Builder" in sys_txt:
                return json.dumps(
                    {
                        "standalone_query": "Thời gian lưu khóa là bao lâu?",
                        "shape": "fact_answer",
                        "planes": ["docs"],
                        "entities": [],
                        "temporal_mode": "atemporal",
                        "risk": "low",
                        "cardinality": "one",
                        "slots": [{"id": "s1", "question": "Thời gian lưu khóa là bao lâu?", "required": True, "plane": "docs"}],
                    }
                )
            return json.dumps(
                {
                    "claims": [
                        {"id": "c1", "slot_id": "s1", "text": "Thời gian lưu khóa là 72 giờ.", "support": ["1"]}
                    ],
                    "answer_markdown": "Thời gian lưu khóa là 72 giờ [1].",
                    "unanswered_slots": [],
                }
            )

    emitted: list[dict[str, Any]] = []
    controller = CortexController(
        llm=FastPathLLM(),
        host_context=ctx,
        probe_api=ProbeAPI(host_context=ctx, retrieve_fn=fake_retrieve),
        reranker=FixedReranker({"Guide.md": 0.91}),
        on_event=emitted.append,
    )
    res = await controller.run(
        query="Thời gian lưu khóa là bao lâu?",
        route_decision={"coarse_intent": "AMBIGUOUS", "confidence": 0.0, "degraded": True},
    )
    assert res.state.used_fast_path is True
    assert res.state.budget.pivot_rounds_used == 0
    assert res.answer_status == "answered"
    assert "[1]" in res.answer
    # M4: claim.verified emitted!
    assert any(ev.get("event") == "claim.verified" for ev in emitted)


@pytest.mark.asyncio
async def test_system2_superseded_top_pivots_to_lineage_and_answers_with_active_version() -> None:
    """End-to-end System 2: superseded top hit triggers SUPERSEDED_TOP -> lineage_check -> R4 resolves ADR-003 over ADR-001."""
    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    ctx = ToolContext(engine_manager=SimpleNamespace(), sources=[source], principal=_principal())

    sec_old = _sec(
        "su-adr1",
        "Payment_Orchestration_ADR_v1_SUPERSEDED.md",
        "ADR-001: Retain idempotency keys for 12 hours. SUPERSEDED by DOC-PAY-ADR-003.",
        score=0.90,
        version_no=1,
        is_superseded=True,
        conflict_status="SUPERSEDED_BY_UNIT",
    )
    sec_new = _sec(
        "su-adr3",
        "Payment_Orchestration_ADR_v3.md",
        "DOC-PAY-ADR-003: Persist idempotency keys for at least 72 hours. Supersedes DOC-PAY-ADR-001.",
        score=0.88,
        version_no=3,
        is_superseded=False,
        evidence_role="AUTHORITY_OVERRIDE",
    )

    lineage_called: list[bool] = []

    async def fake_retrieve(_em, _srcs, query, *, query_strategy_plan=None, **_kw) -> SearchOutcome:
        if query_strategy_plan and query_strategy_plan.retrieval_plan.temporal_mode == "current_effective":
            return SearchOutcome(query=query, sections=[sec_new], stats={})
        return SearchOutcome(query=query, sections=[sec_old], stats={})

    async def fake_lineage(*_a, **_kw):
        lineage_called.append(True)
        return (
            [
                {
                    "edge_type": "SUPERSEDES",
                    "source_unit_id": "su-adr3",
                    "target_unit_id": "su-adr1",
                    "source_document": "Payment_Orchestration_ADR_v3.md",
                    "target_document": "Payment_Orchestration_ADR_v1_SUPERSEDED.md",
                }
            ],
            [sec_new],
        )

    class System2LLM:
        configured = True

        async def complete(self, messages, **_kw) -> str:
            sys_txt = messages[0]["content"]
            if "Cortex Frame Builder" in sys_txt:
                return json.dumps(
                    {
                        "standalone_query": "Quy định lưu idempotency key hiện hành là bao lâu?",
                        "shape": "change_lineage",
                        "planes": ["docs"],
                        "entities": ["ADR-003"],
                        "temporal_mode": "current_effective",
                        "risk": "policy",
                        "cardinality": "one",
                        "slots": [{"id": "s1", "question": "Thời gian lưu idempotency key hiện hành", "required": True, "plane": "docs"}],
                    }
                )
            if "Cortex Coverage Assessor" in sys_txt:
                return json.dumps({"slots": [{"slot_id": "s1", "answers": "yes", "missing": ""}]})
            if "Cortex Analytical Synthesizer" in sys_txt:
                # Verify deterministic R4 ruling was supplied in user prompt!
                assert "WINNER=" in messages[-1]["content"]
                return json.dumps(
                    {
                        "claims": [
                            {
                                "id": "c1",
                                "slot_id": "s1",
                                "text": "Theo ADR-003 hiện hành, idempotency key được lưu tối thiểu 72 giờ.",
                                "support": ["2"],
                                "contradict": ["1"],
                            }
                        ],
                        "answer_markdown": "Theo quyết định kiến trúc hiện hành ADR-003, idempotency key được lưu tối thiểu 72 giờ [2] (thay thế mốc 12 giờ của bản cũ ADR-001 [1]).",
                        "unanswered_slots": [],
                    }
                )
            # Claim audit fallback (if triggered because ADR-001 carries superseded metadata)
            return json.dumps({"verdict": "supported", "issues": []})

    controller = CortexController(
        llm=System2LLM(),
        host_context=ctx,
        probe_api=ProbeAPI(
            host_context=ctx,
            retrieve_fn=fake_retrieve,
            lineage_fn=fake_lineage,
            catalog_fn=AsyncMock(return_value=[]),
            known_conflicts_fn=AsyncMock(return_value=[]),
        ),
        reranker=FixedReranker({"ADR_v3": 0.93, "ADR_v1": 0.85}),
    )
    res = await controller.run(query="Quy định lưu idempotency key hiện hành là bao lâu?")

    assert res.state.used_fast_path is False
    assert lineage_called  # Pivot executed lineage_check!
    assert res.answer_status == "answered"
    assert "72" in res.answer
    assert res.state.claims[0].resolution == ResolutionKind.EXPLICIT_LINEAGE


@pytest.mark.asyncio
async def test_m3_operational_delegation_and_partial_unanswerable_smoke5() -> None:
    """M3 ops slot delegates to delegate_react ([R1]) + partial unanswerable preserves answered status."""
    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    ctx = ToolContext(
        engine_manager=SimpleNamespace(),
        sources=[source],
        principal=_principal(),
        run_capability="cap-1",
        operational_project_id="proj-1",
    )
    sec_refund = _sec(
        "su-ref",
        "Refund_and_Cancellation_Policy_v5.md",
        "Meridian return requests may be opened within 30 calendar days of carrier delivery.",
        score=0.92,
    )

    async def fake_retrieve(_em, _srcs, query, **_kw) -> SearchOutcome:
        if "restocking" in query.lower():
            return SearchOutcome(query=query, sections=[], stats={})
        return SearchOutcome(query=query, sections=[sec_refund], stats={})

    async def fake_delegate(*, goal: str, max_turns: int = 4) -> ProbeResult:
        del goal, max_turns
        ctx.operational_evidence["R1"] = {
            "ref": "R1",
            "tool": "continuum_get_project_task_summary",
            "summary": '{"overdue_tasks": 3}',
        }
        return ProbeResult(
            kind=ProbeKind.DELEGATE_REACT,
            operational_records=dict(ctx.operational_evidence),
            operational_answer="Có 3 task quá hạn [R1].",
        )

    class HybridLLM:
        configured = True

        async def complete(self, messages, **_kw) -> str:
            sys_txt = messages[0]["content"]
            if "Cortex Frame Builder" in sys_txt:
                return json.dumps(
                    {
                        "standalone_query": "Khách trả hàng sau 20 ngày có được không, phí restocking bao nhiêu và dự án có mấy task quá hạn?",
                        "shape": "multi_facet_compare",
                        "planes": ["docs", "ops"],
                        "entities": [],
                        "temporal_mode": "current_effective",
                        "risk": "policy",
                        "cardinality": "n",
                        "slots": [
                            {"id": "s1", "question": "Thời hạn trả hàng Meridian", "required": True, "plane": "docs"},
                            {"id": "s2", "question": "restocking fee", "required": True, "plane": "docs"},
                            {"id": "s3", "question": "Số task quá hạn của dự án", "required": True, "plane": "ops"},
                        ],
                    }
                )
            if "Cortex Coverage Assessor" in sys_txt:
                return json.dumps(
                    {
                        "slots": [
                            {"slot_id": "s1", "answers": "yes", "missing": ""},
                            {"slot_id": "s3", "answers": "yes", "missing": ""},
                        ]
                    }
                )
            if "Cortex Analytical Synthesizer" in sys_txt:
                return json.dumps(
                    {
                        "claims": [
                            {"id": "c1", "slot_id": "s1", "text": "Khách hàng Meridian được trả hàng trong 30 ngày.", "support": ["1"]},
                            {"id": "c2", "slot_id": "s3", "text": "Dự án có 3 task quá hạn.", "support": ["R1"]},
                        ],
                        "answer_markdown": (
                            "Khách hàng Meridian có thể trả hàng vì hạn trả là 30 ngày kể từ ngày giao hàng [1]. "
                            "Hiện dự án có 3 task quá hạn [R1]. "
                            "Tài liệu hiện có không đề cập đến phí restocking."
                        ),
                        "unanswered_slots": ["s2"],
                    }
                )
            if "json" in sys_txt.lower() or "verdict" in sys_txt.lower():
                return json.dumps({"verdict": "supported", "unsupported_claims": []})
            return (
                "Khách hàng Meridian có thể trả hàng vì hạn trả là 30 ngày kể từ ngày giao hàng [1]. "
                "Hiện dự án có 3 task quá hạn [R1]. "
                "Tài liệu hiện có không đề cập đến phí restocking."
            )

    controller = CortexController(
        llm=HybridLLM(),
        host_context=ctx,
        probe_api=ProbeAPI(
            host_context=ctx,
            retrieve_fn=fake_retrieve,
            delegate_react_fn=fake_delegate,
            catalog_fn=AsyncMock(return_value=[]),
            known_conflicts_fn=AsyncMock(return_value=[]),
        ),
        reranker=FixedReranker({"Refund_and_Cancellation": 0.94}),
    )
    res = await controller.run(
        query="Khách trả hàng sau 20 ngày có được không, phí restocking bao nhiêu và dự án có mấy task quá hạn?",
        operational_available=True,
    )
    assert res.answer_status == "answered"
    assert res.partial is True
    assert "30" in res.answer and "[R1]" in res.answer
    s2 = next(s for s in res.state.frame.contract.slots if s.id == "s2")
    assert s2.status == SlotStatus.UNANSWERABLE


@pytest.mark.asyncio
async def test_generate_stream_cortex_adapter_and_i8_safe_fallback_to_react(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """I8: When cortex_enabled=True and CortexController raises RuntimeError,
    generate_stream falls back seamlessly to legacy ReAct with degraded=True and NO duplicate run.started."""

    @asynccontextmanager
    async def _noop_session():
        yield SimpleNamespace()

    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-fb-1"))
    monkeypatch.setattr(settings, "cortex_enabled", True)
    monkeypatch.setattr(settings, "cortex_channels", "chat")

    from sag_api.cortex import controller as cortex_ctrl

    monkeypatch.setattr(
        cortex_ctrl.CortexController,
        "run",
        AsyncMock(side_effect=RuntimeError("simulated cortex crash")),
    )

    sec = _sec("su-1", "ADR_v3.md", "Idempotency keys are persisted for 72 hours.")
    monkeypatch.setattr(
        search_unit_retrieval_service,
        "retrieve_search_unit_sections",
        AsyncMock(return_value=SearchOutcome(query="72h", sections=[sec], stats={})),
    )

    class FallbackReactLLM:
        configured = True
        complete = AsyncMock(side_effect=AssertionError("Clean fast-pass should not call critic"))

        async def stream_turn(
            self, request: ModelRequest, cancellation: CancellationToken
        ) -> AsyncIterator[ModelChunk]:
            del cancellation
            if request.turn == 1:
                yield ModelChunk(
                    tool_calls=(ToolCall(id="c-1", name="search_context", arguments={"query": "72h"}),),
                    finish_reason="tool_calls",
                    usage=Usage(input_tokens=100, output_tokens=20),
                )
            else:
                yield ModelChunk(
                    text_delta="Idempotency keys are persisted for 72 hours [1].",
                    finish_reason="stop",
                    usage=Usage(input_tokens=200, output_tokens=30),
                )

    reg = ToolRegistry()
    reg.register(SearchContextTool())
    plan = AskPlan(
        query="How long are idempotency keys persisted?",
        user_message_id="u-fb",
        messages=[
            {"role": "system", "content": "Assistant."},
            {"role": "user", "content": "How long are idempotency keys persisted?"},
        ],
        citations=[],
        route_decision={
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "project_documents",
            "answer_shape": "fact_answer",
            "retrieval_mode_hint": "auto",
            "confidence": 0.9,
            "intent_flags": {"needs_retrieval": True},
        },
    )
    agent = SimpleNamespace(id="a-1", name="Continuum AI", persona={}, is_default=True)

    async with AgentRuntime() as rt:
        events = [
            ev
            async for ev in agent_service.generate_stream(
                _noop_session,
                plan=plan,
                agent=agent,
                thread_id="t-fb",
                engine_manager=SimpleNamespace(),
                llm=FallbackReactLLM(),
                tool_registry=reg,
                runtime=rt,
                knowledge_only=True,
                principal=_principal(),
            )
        ]

    started_events = [e for e in events if e.type == EventType.RUN_STARTED.value]
    assert len(started_events) == 1  # No duplicate run.started!
    comp = next(e for e in events if e.type == EventType.RUN_COMPLETED.value).data["payload"]
    assert comp["answer_status"] == "answered"
    assert comp["degraded"] is True
    assert comp["degraded_reason"] == "cortex_fallback:RuntimeError"
    assert "72 hours" in comp["output"]


@pytest.mark.asyncio
async def test_generate_stream_cortex_happy_path_emits_sse_contract_and_claim_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end generate_stream with cortex_enabled=True emits full SSE contract + R5 probe_kind + M4 claim.verified."""

    @asynccontextmanager
    async def _noop_session():
        yield SimpleNamespace()

    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-cx-1"))
    monkeypatch.setattr(settings, "cortex_enabled", True)
    monkeypatch.setattr(settings, "cortex_channels", "chat")
    monkeypatch.setattr(settings, "reranker_enabled", False)

    sec = _sec("su-cx1", "Guide.md", "Thời gian lưu khóa là 72 giờ.", score=0.92)
    monkeypatch.setattr(
        search_unit_retrieval_service,
        "retrieve_search_unit_sections",
        AsyncMock(return_value=SearchOutcome(query="72h", sections=[sec], stats={})),
    )

    class HappyCortexLLM:
        configured = True

        async def complete(self, messages, **_kw) -> str:
            sys_txt = messages[0]["content"]
            if "Cortex Frame Builder" in sys_txt:
                return json.dumps(
                    {
                        "standalone_query": "Thời gian lưu khóa là bao lâu?",
                        "shape": "fact_answer",
                        "planes": ["docs"],
                        "entities": [],
                        "temporal_mode": "atemporal",
                        "risk": "low",
                        "cardinality": "one",
                        "slots": [{"id": "s1", "question": "Thời gian lưu khóa", "required": True, "plane": "docs"}],
                    }
                )
            return json.dumps(
                {
                    "claims": [
                        {"id": "c1", "slot_id": "s1", "text": "Thời gian lưu khóa là 72 giờ.", "support": ["1"]}
                    ],
                    "answer_markdown": "Thời gian lưu khóa là 72 giờ [1].",
                    "unanswered_slots": [],
                }
            )

    reg = ToolRegistry()
    reg.register(SearchContextTool())
    plan = AskPlan(
        query="Thời gian lưu khóa là bao lâu?",
        user_message_id="u-cx-1",
        messages=[
            {"role": "system", "content": "Assistant."},
            {"role": "user", "content": "Thời gian lưu khóa là bao lâu?"},
        ],
        citations=[],
        route_decision={
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "project_documents",
            "answer_shape": "fact_answer",
            "retrieval_mode_hint": "auto",
            "confidence": 0.9,
            "intent_flags": {"needs_retrieval": True},
        },
    )
    agent = SimpleNamespace(id="a-1", name="Continuum AI", persona={}, is_default=True)

    events = [
        ev
        async for ev in agent_service.generate_stream(
            _noop_session,
            plan=plan,
            agent=agent,
            thread_id="t-cx-1",
            engine_manager=SimpleNamespace(),
            llm=HappyCortexLLM(),
            tool_registry=reg,
            knowledge_only=True,
            principal=_principal(),
        )
    ]

    ev_types = [e.type for e in events]
    assert ev_types[0] == EventType.RUN_STARTED.value
    assert EventType.TOOL_COMPLETED.value in ev_types
    assert "claim.verified" in ev_types
    assert EventType.MESSAGE_DELTA.value in ev_types
    assert ev_types[-1] == EventType.RUN_COMPLETED.value

    tool_done = next(e for e in events if e.type == EventType.TOOL_COMPLETED.value).data["payload"]
    assert tool_done["name"] == "search_context"
    assert tool_done["details"]["probe_kind"] == "semantic"

    comp = events[-1].data["payload"]
    assert comp["answer_status"] == "answered"
    assert comp["cognitive_tier"] == "cortex_fast"
    assert comp["message_id"] == "msg-cx-1"
    assert comp["cortex_trace"]["used_fast_path"] is True
    assert len(comp["citations"]) == 1


@pytest.mark.asyncio
async def test_cortex_true_live_token_streaming_strips_think_tags_and_avoids_burst_dump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live streaming via llm.stream_complete emits real token-by-token MESSAGE_DELTA before RUN_COMPLETED,
    strips inline <think>...</think>, and never duplicates deltas on RUN_COMPLETED."""

    @asynccontextmanager
    async def _noop_session():
        yield SimpleNamespace()

    source = SimpleNamespace(id="src-1", name="Docs", sag_source_config_id="cfg-1")
    monkeypatch.setattr(agent_service, "resolve_sources", AsyncMock(return_value=[source]))
    monkeypatch.setattr(agent_service, "resolve_mcp_specs", AsyncMock(return_value=[]))
    monkeypatch.setattr(agent_service, "persist_answer", AsyncMock(return_value="msg-live-1"))
    monkeypatch.setattr(settings, "cortex_enabled", True)
    monkeypatch.setattr(settings, "cortex_channels", "chat")
    monkeypatch.setattr(settings, "reranker_enabled", False)

    sec = _sec("su-live", "Guide.md", "Thời gian lưu khóa là 72 giờ.", score=0.93)
    monkeypatch.setattr(
        search_unit_retrieval_service,
        "retrieve_search_unit_sections",
        AsyncMock(return_value=SearchOutcome(query="72h", sections=[sec], stats={})),
    )

    class StreamingCortexLLM:
        configured = True

        async def complete(self, messages, **_kw) -> str:
            sys_txt = messages[0]["content"]
            if "Cortex Frame Builder" in sys_txt:
                return json.dumps(
                    {
                        "standalone_query": "Thời gian lưu khóa là bao lâu?",
                        "shape": "fact_answer",
                        "planes": ["docs"],
                        "entities": [],
                        "temporal_mode": "atemporal",
                        "risk": "low",
                        "cardinality": "one",
                        "slots": [{"id": "s1", "question": "Thời gian lưu khóa", "required": True, "plane": "docs"}],
                    }
                )
            raise AssertionError("Buffered JSON compose should not run when stream_complete succeeds")

        async def stream_complete(self, messages, **_kw) -> AsyncIterator[str]:
            del messages
            for tok in [
                "<thi",
                "nk>internal check</think>",
                "Thời gian ",
                "lưu khóa ",
                "là 72 giờ ",
                "[1].",
            ]:
                yield tok

    reg = ToolRegistry()
    reg.register(SearchContextTool())
    plan = AskPlan(
        query="Thời gian lưu khóa là bao lâu?",
        user_message_id="u-live-1",
        messages=[
            {"role": "system", "content": "Assistant."},
            {"role": "user", "content": "Thời gian lưu khóa là bao lâu?"},
        ],
        citations=[],
        route_decision={
            "coarse_intent": "KNOWLEDGE",
            "question_scope": "project",
            "memory_scope": "project_documents",
            "answer_shape": "fact_answer",
            "retrieval_mode_hint": "auto",
            "confidence": 0.9,
            "intent_flags": {"needs_retrieval": True},
        },
    )
    agent = SimpleNamespace(id="a-1", name="Continuum AI", persona={}, is_default=True)

    events = [
        ev
        async for ev in agent_service.generate_stream(
            _noop_session,
            plan=plan,
            agent=agent,
            thread_id="t-live-1",
            engine_manager=SimpleNamespace(),
            llm=StreamingCortexLLM(),
            tool_registry=reg,
            knowledge_only=True,
            principal=_principal(),
        )
    ]

    deltas = [
        e.data["payload"]["delta"]
        for e in events
        if e.type == EventType.MESSAGE_DELTA.value
    ]
    assert deltas == ["Thời gian ", "lưu khóa ", "là 72 giờ ", "[1]."]
    assert all("think" not in d.lower() for d in deltas)
    # Must also have emitted live cognitive reasoning before deltas
    assert any(e.type == EventType.REASONING_DELTA.value for e in events)
    comp = events[-1].data["payload"]
    assert comp["answer_status"] == "answered"
    assert comp["output"] == "Thời gian lưu khóa là 72 giờ [1]."


def test_pivot_policy_expands_top_unexpanded_sibling_doc_on_weak_and_coverage_gap():
    """Live bug regression (SMOKE-05/04): when a slot has WEAK/COVERAGE_GAP without explicit expand_refs,
    pivot policy must expand top unexpanded sibling document unit to pull adjacent policy/report sections."""
    from sag_api.cortex.governor import MetacognitiveGovernor
    from sag_api.cortex.ledger import EvidenceLedger
    from sag_api.cortex.pivot_policy import plan_pivot_probes
    from sag_api.cortex.state import (
        AnswerContract,
        AnswerSlot,
        CognitiveState,
        Gap,
        GapType,
        Plane,
        ProbeKind,
        QuestionFrame,
        SlotStatus,
    )

    s1 = AnswerSlot(id="s1", question="Trả hàng sau 20 ngày được không?", status=SlotStatus.COVERED, coverage=0.99)
    s2 = AnswerSlot(id="s2", question="Hoàn tiền hoàn tất khi nào?", status=SlotStatus.OPEN, coverage=0.45)
    frame = QuestionFrame(
        original_query="Trả hàng sau 20 ngày và khi nào hoàn tiền hoàn tất?",
        standalone_query="Trả hàng sau 20 ngày và khi nào hoàn tiền hoàn tất?",
        planes=[Plane.DOCS],
        contract=AnswerContract(slots=[s1, s2]),
    )
    state = CognitiveState(frame=frame, budget=MetacognitiveGovernor.for_channel("chat").budget)
    ledger = EvidenceLedger()
    ledger.add_sections(
        [_sec("u-pol-3", "DOC-ORD-POL-005.md", "Return window is 30 calendar days.", score=0.95)],
        slot_ids=["s1"],
        probe_id="p0",
    )
    state.gaps = [
        Gap(slot_id="s2", type=GapType.COVERAGE_GAP, detail="Missing refund settlement condition", related_refs=[]),
    ]
    gov = MetacognitiveGovernor(state.budget)
    probes = plan_pivot_probes(state, ledger, gov, round_index=2)
    expand_probes = [p for p in probes if p.kind == ProbeKind.EXPAND]
    assert expand_probes, f"Expected sibling EXPAND probe, got {[p.kind for p in probes]}"
    assert expand_probes[0].args["unit_id"] == "u-pol-3"
    assert int(expand_probes[0].args.get("after", 0)) >= 4


@pytest.mark.asyncio
async def test_executor_caps_concurrent_semantic_probes_to_three():
    """Live bug regression (SMOKE-05): cap concurrent SEMANTIC probes to <= 3 to prevent cloud timeout starvation."""
    from sag_api.cortex.executor import ProbeExecutor
    from sag_api.cortex.governor import MetacognitiveGovernor
    from sag_api.cortex.ledger import EvidenceLedger
    from sag_api.cortex.probes import ProbeResult
    from sag_api.cortex.state import (
        AnswerContract,
        AnswerSlot,
        CognitiveState,
        Plane,
        ProbeKind,
        ProbeSpec,
        QuestionFrame,
    )

    in_flight = 0
    max_in_flight = 0

    class _TrackingProbeAPI:
        async def execute_spec(self, kind, args, **_kw):
            import asyncio as _aio

            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await _aio.sleep(0.04)
            in_flight -= 1
            return ProbeResult(kind=kind, sections=[], stats={})

    gov = MetacognitiveGovernor.for_channel("chat")
    assert gov.budget.max_parallel_probes >= 6
    frame = QuestionFrame(
        original_query="Multi-slot query",
        standalone_query="Multi-slot query",
        planes=[Plane.DOCS],
        contract=AnswerContract(slots=[AnswerSlot(id="s1", question="q")]),
    )
    state = CognitiveState(frame=frame, budget=gov.budget)
    executor = ProbeExecutor(probe_api=_TrackingProbeAPI(), ledger=EvidenceLedger(), governor=gov)
    probes = [
        ProbeSpec(id=f"sem_{i}", kind=ProbeKind.SEMANTIC, args={"query": f"q{i}"}, target_slots=["s1"])
        for i in range(5)
    ]
    await executor.execute_batch(state, probes)
    assert max_in_flight <= 3, f"Expected <=3 concurrent semantic probes, observed {max_in_flight}"


@pytest.mark.asyncio
async def test_reason_and_compose_disables_thinking_during_live_stream_synthesis():
    """Live bug regression (TTFT): live synthesis stream must pass enable_thinking=False so thinking models
    do not stall TTFT for 8-15s inside hidden <think> blocks after Cortex already completed reasoning."""
    from sag_api.cortex.governor import MetacognitiveGovernor
    from sag_api.cortex.ledger import EvidenceLedger
    from sag_api.cortex.reasoner import reason_and_compose
    from sag_api.cortex.state import AnswerContract, AnswerSlot, CognitiveState, Plane, QuestionFrame

    captured_kwargs: list[dict[str, Any]] = []

    class _CaptureStreamLLM:
        configured = True

        async def stream_complete(self, messages, **kwargs):
            captured_kwargs.append(dict(kwargs))
            yield "Hoàn tất khi nhận webhook PulsePay [1]."

    frame = QuestionFrame(
        original_query="Khi nào hoàn tất?",
        standalone_query="Khi nào hoàn tất?",
        planes=[Plane.DOCS],
        contract=AnswerContract(slots=[AnswerSlot(id="s1", question="Khi nào hoàn tất?")]),
    )
    state = CognitiveState(frame=frame, budget=MetacognitiveGovernor.for_channel("chat").budget)
    ledger = EvidenceLedger()
    ledger.add_sections(
        [_sec("u1", "DOC-ORD-POL-005.md", "Refund completed upon PulsePay webhook settlement.", score=0.95)],
        slot_ids=["s1"],
        probe_id="p0",
    )
    seen: list[str] = []
    _claims, ans, streamed = await reason_and_compose(
        _CaptureStreamLLM(),
        state,
        ledger,
        on_token_delta=seen.append,
    )
    assert streamed is True
    assert "PulsePay" in ans
    assert captured_kwargs and captured_kwargs[0].get("enable_thinking") is False


@pytest.mark.asyncio
async def test_controller_runs_llm_assess_when_probe_first_covers_multi_slot_on_reranker_alone():
    """Live bug regression (SMOKE-05): when probe_first yields high reranker scores on all slots of a
    multi-slot question (so Round-1 dag_probes is empty), System 2 must still run LLM semantic assess
    before stopping so missing sub-facts trigger sibling EXPAND pivot."""
    from sag_api.cortex.controller import CortexController
    from sag_api.cortex.state import ProbeKind

    assess_calls = 0
    expand_calls = 0

    class _MultiSlotLLM:
        configured = True

        async def complete(self, messages, **_kw):
            nonlocal assess_calls
            sys_txt = str(messages[0]["content"])
            if "Frame Builder" in sys_txt:
                return json.dumps({
                    "standalone_query": "Trả hàng 20 ngày được không và hoàn tiền hoàn tất khi nào?",
                    "shape": "multi_facet_compare",
                    "planes": ["docs"],
                    "entities": ["Meridian"],
                    "temporal_mode": "current_effective",
                    "risk": "policy",
                    "cardinality": "one",
                    "slots": [
                        {"id": "s1", "question": "Trả hàng 20 ngày được không?", "required": True, "plane": "docs"},
                        {"id": "s2", "question": "Hoàn tiền hoàn tất khi nào?", "required": True, "plane": "docs"},
                    ],
                })
            if "Coverage Assessor" in sys_txt:
                assess_calls += 1
                user_txt = str(messages[-1]["content"])
                if "PulsePay webhook settlement" in user_txt:
                    return json.dumps({"slots": [
                        {"slot_id": "s1", "answers": "yes", "missing": ""},
                        {"slot_id": "s2", "answers": "yes", "missing": ""},
                    ]})
                return json.dumps({"slots": [
                    {"slot_id": "s1", "answers": "yes", "missing": ""},
                    {"slot_id": "s2", "answers": "no", "missing": "Missing refund settlement condition"},
                ]})
            if "Cortex Analytical Synthesizer" in sys_txt:
                return json.dumps({
                    "claims": [
                        {"id": "c1", "slot_id": "s1", "text": "Được trả trong 30 ngày.", "support": ["1"]},
                        {"id": "c2", "slot_id": "s2", "text": "Hoàn tất khi nhận webhook PulsePay.", "support": ["2"]},
                    ],
                    "answer_markdown": "Được trả trong 30 ngày [1]. Hoàn tất khi nhận webhook PulsePay [2].",
                    "unanswered_slots": [],
                })
            return json.dumps({"verdict": "supported", "issues": []})

    source = SimpleNamespace(id="src-1", sag_source_config_id="cfg-1", name="Northstar")
    host = ToolContext(engine_manager=SimpleNamespace(), sources=[source], principal=_principal())
    ctrl = CortexController(
        llm=_MultiSlotLLM(),
        host_context=host,
        reranker=FixedReranker({"30 calendar": 0.95, "PulsePay": 0.95}, default=0.95),
        use_llm_assess=True,
    )

    async def _fake_semantic(**_kw):
        from sag_api.cortex.probes import ProbeResult

        return ProbeResult(
            kind=ProbeKind.SEMANTIC,
            sections=[_sec("u-pol-3", "DOC-ORD-POL-005.md", "Meridian return window is 30 calendar days.", score=0.95)],
            stats={},
        )

    async def _fake_execute_spec(kind, args, **_kw):
        nonlocal expand_calls
        from sag_api.cortex.probes import ProbeResult

        if kind == ProbeKind.EXPAND:
            expand_calls += 1
            return ProbeResult(
                kind=ProbeKind.EXPAND,
                sections=[_sec("u-pol-4", "DOC-ORD-POL-005.md", "A refund is completed upon PulsePay webhook settlement.", score=0.92)],
                stats={},
            )
        return await _fake_semantic(**args)

    ctrl.probe_api.semantic = _fake_semantic
    ctrl.probe_api.execute_spec = _fake_execute_spec
    res = await ctrl.run(
        query="Trả hàng 20 ngày được không và hoàn tiền hoàn tất khi nào?",
        route_decision={"coarse_intent": "KNOWLEDGE", "question_scope": "project"},
        channel_profile="chat",
    )
    assert assess_calls >= 1, "System 2 skipped LLM assess when probe_first covered slots on reranker alone"
    assert expand_calls >= 1, "Expected sibling EXPAND pivot after LLM assess flagged s2 missing"
    assert "PulsePay" in res.answer


@pytest.mark.asyncio
async def test_cortex_persisted_steps_preserve_acl_provenance_for_history_reload():
    """Live UI regression: every persisted Cortex knowledge/ops tool step must carry canonical
    `details.scope` and `details.sources`/`project_ids` so `filter_messages_for_scope` on
    `GET /messages` does NOT fail-closed redact completed Cortex answers into empty-evidence cards."""
    from sag_api.cortex.controller import CortexController
    from sag_api.cortex.probes import ProbeResult
    from sag_api.cortex.state import ProbeKind
    from sag_api.db.models import Message
    from sag_api.enums import MessageRole
    from sag_api.services.agent_domain import (
        _message_operational_project_ids,
        _message_source_ids,
    )

    class _SimpleLLM:
        configured = True

        async def complete(self, messages, **_kw):
            sys_txt = str(messages[0]["content"])
            if "Frame Builder" in sys_txt:
                return json.dumps({
                    "standalone_query": "Mã hóa Direct KMS hoạt động thế nào?",
                    "shape": "fact_answer",
                    "planes": ["docs"],
                    "entities": ["Direct KMS"],
                    "temporal_mode": "atemporal",
                    "risk": "low",
                    "cardinality": "one",
                    "slots": [
                        {"id": "s1", "question": "Mã hóa Direct KMS hoạt động thế nào?", "required": True, "plane": "docs"}
                    ],
                })
            if "Cortex Analytical Synthesizer" in sys_txt:
                return json.dumps({
                    "claims": [{"id": "c1", "slot_id": "s1", "text": "Direct KMS chỉ dùng cho blob rất nhỏ.", "support": ["1"]}],
                    "answer_markdown": "Direct KMS chỉ dùng cho blob rất nhỏ [1].",
                    "unanswered_slots": [],
                })
            return json.dumps({"verdict": "supported", "issues": []})

    source = SimpleNamespace(id="src-1", sag_source_config_id="cfg-1", name="DATN-KI8")
    host = ToolContext(engine_manager=SimpleNamespace(), sources=[source], principal=_principal())
    ctrl = CortexController(
        llm=_SimpleLLM(),
        host_context=host,
        reranker=FixedReranker({"Direct KMS": 0.95}, default=0.95),
        use_llm_assess=False,
    )

    async def _fake_semantic(**_kw):
        return ProbeResult(
            kind=ProbeKind.SEMANTIC,
            sections=[_sec("u-kms-1", "kms.md", "Direct KMS is restricted to very small blobs.", score=0.95)],
            stats={},
        )

    ctrl.probe_api.semantic = _fake_semantic
    res = await ctrl.run(
        query="Mã hóa Direct KMS hoạt động thế nào?",
        route_decision={"coarse_intent": "KNOWLEDGE", "question_scope": "project"},
        channel_profile="chat",
    )
    persisted = Message(
        id="msg-test-1",
        thread_id="t-1",
        role=MessageRole.ASSISTANT,
        content=res.answer,
        citations=res.citations,
        steps=res.steps,
    )
    assert _message_source_ids(persisted) == {"src-1"}
    has_op, op_pids = _message_operational_project_ids(persisted)
    assert not has_op or op_pids is not None


@pytest.mark.asyncio
async def test_cortex_persists_rich_thinking_tool_summaries_and_hides_raw_confluence_hashes():
    """Glass-Box Cognitive Trace: Cortex must persist thinking steps (framing + assessment),
    tool finding summaries with friendly document names (never raw confluence__dsid_* hashes),
    citation refs, and an answer verification thought into `res.steps`."""
    from sag_api.cortex.controller import CortexController
    from sag_api.cortex.probes import ProbeResult
    from sag_api.cortex.state import ProbeKind

    class _SimpleLLM:
        configured = True

        async def complete(self, messages, **_kw):
            sys_txt = str(messages[0]["content"])
            if "Frame Builder" in sys_txt:
                return json.dumps({
                    "standalone_query": "Direct KMS khác Envelope Encryption thế nào?",
                    "shape": "comparison",
                    "planes": ["docs"],
                    "entities": ["Direct KMS", "Envelope Encryption"],
                    "temporal_mode": "atemporal",
                    "risk": "low",
                    "cardinality": "one",
                    "slots": [
                        {"id": "s1", "question": "So sánh Direct KMS và Envelope Encryption", "required": True, "plane": "docs"}
                    ],
                })
            if "Cortex Analytical Synthesizer" in sys_txt:
                return json.dumps({
                    "claims": [{"id": "c1", "slot_id": "s1", "text": "Envelope Encryption mã hóa cục bộ bằng DEK.", "support": ["1"]}],
                    "answer_markdown": "Envelope Encryption mã hóa cục bộ bằng DEK [1].",
                    "unanswered_slots": [],
                })
            return json.dumps({"verdict": "supported", "issues": []})

    source = SimpleNamespace(id="src-1", sag_source_config_id="cfg-1", name="DATN-KI8")
    host = ToolContext(engine_manager=SimpleNamespace(), sources=[source], principal=_principal())
    ctrl = CortexController(
        llm=_SimpleLLM(),
        host_context=host,
        reranker=FixedReranker({"Envelope": 0.95}, default=0.95),
        use_llm_assess=False,
    )

    raw_doc = "confluence__dsid_377cdf4e378f40bebd7196e3a0ff1c38.md"
    sec = _sec(
        "u-kms-1",
        raw_doc,
        "Envelope Encryption uses KMS GenerateDataKey and encrypts payloads locally with a DEK.",
        score=0.95,
    )
    sec.section_path = "Key Management Standard Kms Integrations > Policy summary (MUST/SHOULD)"

    async def _fake_semantic(**_kw):
        return ProbeResult(kind=ProbeKind.SEMANTIC, sections=[sec], stats={})

    ctrl.probe_api.semantic = _fake_semantic
    res = await ctrl.run(
        query="Direct KMS khác Envelope Encryption thế nào?",
        route_decision={"coarse_intent": "KNOWLEDGE", "question_scope": "project"},
        channel_profile="chat",
    )

    thinking_steps = [s for s in res.steps if s.get("kind") == "thinking"]
    tool_steps = [s for s in res.steps if s.get("kind") == "tool"]
    answer_steps = [s for s in res.steps if s.get("kind") == "answer"]

    assert len(thinking_steps) >= 2, f"Expected framing + assessment thinking steps, got {thinking_steps}"
    assert any(s.get("phase") == "plan" and "So sánh" in str(s.get("thought")) for s in thinking_steps)
    assert any(s.get("phase") == "drill_down" and s.get("thought") for s in thinking_steps)

    assert len(tool_steps) >= 1
    first_tool_details = tool_steps[0].get("details") or {}
    summary = str(first_tool_details.get("result_summary") or "")
    assert "Key Management Standard Kms Integrations" in summary
    assert raw_doc not in summary
    assert first_tool_details.get("refs") == ["1"]

    assert len(answer_steps) == 1
    assert "Key Management Standard Kms Integrations" in str(answer_steps[0].get("thought") or "")
    assert raw_doc not in str(answer_steps[0].get("thought") or "")
    assert str(answer_steps[0].get("verification_status") or "").startswith("verified")


@pytest.mark.asyncio
async def test_cortex_circuit_breaks_and_marks_failed_on_search_index_unavailable():
    """When Qdrant raises ServiceUnavailableError on probe_first, Cortex must record
    details.error (so UI renders Failed instead of green check), emit replan_error thought,
    and circuit-break instead of retrying redundant semantic probes."""
    from sag_api.core.errors import ServiceUnavailableError
    from sag_api.cortex.controller import CortexController

    class _FrameOnlyLLM:
        configured = True

        async def complete(self, messages, **_kw):
            return json.dumps({
                "standalone_query": "So sánh Direct KMS và Envelope Encryption",
                "shape": "comparison",
                "planes": ["docs"],
                "entities": ["Direct KMS", "Envelope Encryption"],
                "temporal_mode": "atemporal",
                "risk": "policy",
                "cardinality": "n",
                "slots": [
                    {"id": "s1", "question": "Direct KMS là gì?", "required": True, "plane": "docs"},
                    {"id": "s2", "question": "Envelope Encryption là gì?", "required": True, "plane": "docs"},
                ],
            })

    source = SimpleNamespace(id="src-1", sag_source_config_id="cfg-1", name="DATN-KI8")
    host = ToolContext(engine_manager=SimpleNamespace(), sources=[source], principal=_principal())
    ctrl = CortexController(
        llm=_FrameOnlyLLM(),
        host_context=host,
        use_llm_assess=False,
    )

    semantic_calls = 0

    async def _failing_semantic(**_kw):
        nonlocal semantic_calls
        semantic_calls += 1
        raise ServiceUnavailableError("Search index is temporarily unavailable")

    ctrl.probe_api.semantic = _failing_semantic
    res = await ctrl.run(
        query="So sánh Direct KMS và Envelope Encryption",
        route_decision={"coarse_intent": "KNOWLEDGE", "question_scope": "project"},
        channel_profile="chat",
    )

    assert semantic_calls == 1, f"Expected circuit-break after 1 failed probe, got {semantic_calls}"
    assert res.degraded is True
    failed_tools = [
        s for s in res.steps
        if s.get("kind") == "tool" and (s.get("details") or {}).get("error") == "ServiceUnavailableError"
    ]
    assert len(failed_tools) == 1
    assert any(
        s.get("kind") == "thinking" and s.get("phase") == "replan_error" and "ServiceUnavailableError" in str(s.get("thought"))
        for s in res.steps
    )





