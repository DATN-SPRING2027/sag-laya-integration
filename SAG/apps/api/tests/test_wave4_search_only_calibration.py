"""Unit tests for Wave 4 G06 search-only relevance calibration & honest empty detection."""

from __future__ import annotations

from types import SimpleNamespace

from sag_api.sag import RetrievedSection
from sag_api.services.search_only_calibration import calibrate_search_only_sections


def _sec(
    n: int,
    *,
    doc_id: str,
    doc_name: str,
    heading: str,
    content: str,
    score: float,
    raw_dense_score: float | None,
    evidence_role: str | None = None,
    propagation_trace: tuple[str, ...] = (),
    authority_tier: int | None = 2,
    source_kind: str | None = "document",
) -> RetrievedSection:
    return RetrievedSection(
        chunk_id=f"su-{doc_id}-{n}",
        search_unit_id=f"su-{doc_id}-{n}",
        heading=heading,
        content=content,
        score=score,
        raw_dense_score=raw_dense_score,
        rank=n,
        source_id="src-1",
        source_config_id="cfg-1",
        document_id=doc_id,
        document_version_id=f"ver-{doc_id}",
        document_name=doc_name,
        version_no=1,
        project_id="proj-1",
        canonical_evidence_verified=True,
        evidence_role=evidence_role,
        propagation_trace=propagation_trace,
        authority_tier=authority_tier,
        source_kind=source_kind,
    )


def test_bypasses_stubbed_unit_test_sections_without_dense_or_engine_stats() -> None:
    stub = _sec(
        1,
        doc_id="d1",
        doc_name="doc1.md",
        heading="Heading 1",
        content="Evidence body 1",
        score=0.9,
        raw_dense_score=None,
    )
    res = calibrate_search_only_sections("refresh token", [stub], retrieval_stats={})
    assert res.bypassed is True
    assert len(res.sections) == 1


def test_honest_empty_on_ood_query_with_only_generic_domain_term_collision() -> None:
    sections = [
        _sec(
            1,
            doc_id="d-arch",
            doc_name="Payments Gateway v2 architecture overview",
            heading="System Overview",
            content="The payments gateway forwards requests to downstream bank adapters.",
            score=0.71,
            raw_dense_score=0.48,
        ),
        _sec(
            2,
            doc_id="d-test",
            doc_name="Payments Gateway v2 test strategy",
            heading="Test Strategy",
            content="Gateway integration tests validate latency budgets.",
            score=0.69,
            raw_dense_score=0.41,
        ),
        _sec(
            3,
            doc_id="d-bridge",
            doc_name="Merchant rate limiting design",
            heading="Limits",
            content="Per merchant requests per second caps.",
            score=0.54,
            raw_dense_score=None,
            evidence_role="ENTITY_BRIDGE",
            propagation_trace=("bipartite_ppr_bridge",),
        ),
    ]
    res = calibrate_search_only_sections(
        "GraphQL federation gateway schema stitching",
        sections,
        retrieval_stats={"selection_method": "authorized_content_dedup_mmr"},
    )
    assert res.bypassed is False
    assert res.sections == []
    assert res.empty_reason == "below_relevance_threshold"


def test_adaptive_top_k_trims_zero_evidence_siblings_and_noisy_residual_bridges() -> None:
    sections = [
        _sec(
            1,
            doc_id="d-api",
            doc_name="Payment Intent API v2 contract",
            heading="S3: Webhooks",
            content="Webhook signature verification uses a shared webhook secret rotated every 90 days.",
            score=0.83,
            raw_dense_score=0.47,
        ),
        _sec(
            2,
            doc_id="d-rel",
            doc_name="Release notes 2.4.0",
            heading="S3: Known limitations",
            content="Webhook retries are paused during maintenance.",
            score=0.71,
            raw_dense_score=0.47,
        ),
        _sec(
            3,
            doc_id="d-recon",
            doc_name="Settlement reconciliation runbook",
            heading="S2: Operations",
            content="On-call rotation covers weekend settlement batches.",
            score=0.70,
            raw_dense_score=None,
            evidence_role="RESIDUAL_BRIDGE",
            propagation_trace=("bm25_residual: rotation",),
        ),
        _sec(
            4,
            doc_id="d-api",
            doc_name="Payment Intent API v2 contract",
            heading="S1: Authentication",
            content="Clients authenticate with bearer tokens.",
            score=0.60,
            raw_dense_score=None,
        ),
    ]
    res = calibrate_search_only_sections("webhook secret rotation", sections)
    assert [s.document_id for s in res.sections] == ["d-api"]
    assert res.kept_count == 1
    assert res.dropped_count == 3


def test_technical_header_anchor_prioritizes_exact_docs_and_drops_generic_distractor() -> None:
    sections = [
        _sec(
            1,
            doc_id="d-pci",
            doc_name="PCI-DSS data handling constraints",
            heading="S3: Data Retention",
            content="Raw bank responses follow a 7-year retention schedule.",
            score=0.81,
            raw_dense_score=0.44,
        ),
        _sec(
            2,
            doc_id="d-arch",
            doc_name="Payments Gateway architecture",
            heading="S2: Deduplication",
            content="Requests include an Idempotency-Key header stored in Redis for 24 hours.",
            score=0.75,
            raw_dense_score=0.43,
        ),
        _sec(
            3,
            doc_id="d-api",
            doc_name="Payment Intent API contract",
            heading="S1: Headers",
            content="Every mutating request requires Idempotency-Key to guarantee at-most-once writes.",
            score=0.74,
            raw_dense_score=0.36,
        ),
    ]
    res = calibrate_search_only_sections("Idempotency-Key retention", sections)
    assert [s.document_id for s in res.sections] == ["d-arch", "d-api"]
    assert [s.rank for s in res.sections] == [0, 1]


def test_preserves_pure_semantic_paraphrase_and_cross_lingual_vietnamese_to_english() -> None:
    paraphrase_sec = _sec(
        1,
        doc_id="d-pci",
        doc_name="PCI-DSS data handling constraints",
        heading="S3: Storage",
        content="Upstream acquirer payloads are archived encrypted for 180 days.",
        score=0.77,
        raw_dense_score=0.75,
    )
    res_para = calibrate_search_only_sections(
        "how long do we keep the raw responses from the bank",
        [paraphrase_sec],
    )
    assert [s.document_id for s in res_para.sections] == ["d-pci"]

    cross_lingual_sec = _sec(
        1,
        doc_id="d-rate",
        doc_name="Merchant rate limiting design",
        heading="S1: Limits",
        content="Per merchant throughput caps enforce 200 requests per second.",
        score=0.71,
        raw_dense_score=0.51,
    )
    res_vi2en = calibrate_search_only_sections(
        "giới hạn số lượng yêu cầu theo từng đối tác",
        [cross_lingual_sec],
    )
    assert [s.document_id for s in res_vi2en.sections] == ["d-rate"]


def test_preserves_multi_doc_and_authority_override_bridges_in_multi_hop() -> None:
    plan = SimpleNamespace(
        primary_strategy=SimpleNamespace(value="MULTI_HOP"),
        multi_hop_eligible=True,
        reason_codes=("MULTI_HOP_CANDIDATE",),
    )
    sections = [
        _sec(
            1,
            doc_id="d-rel",
            doc_name="Release notes 2.4.0",
            heading="S2: Breaking changes",
            content="Release 2.4.0 changed payment confirmation timeout behavior.",
            score=0.90,
            raw_dense_score=0.69,
        ),
        _sec(
            2,
            doc_id="d-adr",
            doc_name="ADR-007 Payment confirmation flow",
            heading="S2: Decision",
            content="Payment confirmation uses asynchronous callbacks.",
            score=0.74,
            raw_dense_score=0.61,
        ),
        _sec(
            3,
            doc_id="d-override",
            doc_name="ADR-012 Amendment",
            heading="Amendment",
            content="Amends timeout floor to 15 seconds.",
            score=0.72,
            raw_dense_score=None,
            evidence_role="AUTHORITY_OVERRIDE",
            propagation_trace=("authority_override:supersedes",),
        ),
        _sec(
            4,
            doc_id="d-typed",
            doc_name="Runbook cross-ref",
            heading="Linked Runbook",
            content="Operational checklist for confirmation callback alerts.",
            score=0.69,
            raw_dense_score=None,
            evidence_role="ENTITY_BRIDGE",
            propagation_trace=("directed_typed:REFERENCES",),
        ),
    ]
    res = calibrate_search_only_sections(
        "what changed about payment confirmation in release 2.4.0",
        sections,
        query_strategy_plan=plan,
    )
    assert [s.document_id for s in res.sections] == ["d-rel", "d-adr", "d-override", "d-typed"]


def test_relative_gap_never_drops_independently_strong_second_document() -> None:
    sections = [
        _sec(
            1,
            doc_id="d-report-acl-hidden-later",
            doc_name="Weekly report W48",
            heading="Summary",
            content="Rate limit policy discussed for merchant onboarding.",
            score=0.98,
            raw_dense_score=0.92,
        ),
        _sec(
            2,
            doc_id="d-policy-visible",
            doc_name="Merchant rate limiting design",
            heading="S1: Caps",
            content="Per merchant rate limit is 100 RPS.",
            score=0.75,
            raw_dense_score=0.58,
        ),
    ]
    res = calibrate_search_only_sections("per merchant rate limit", sections)
    assert [s.document_id for s in res.sections] == [
        "d-report-acl-hidden-later",
        "d-policy-visible",
    ]


def test_recovers_pure_english_paraphrase_in_moderate_dense_zone_while_blocking_named_entity_ood() -> None:
    # Pure-EN conceptual paraphrase peaking at 0.489 (+0.118 over distractor) with zero absent named entities
    para_sections = [
        _sec(
            1,
            doc_id="d-test",
            doc_name="Payments Gateway v2 test strategy",
            heading="S1: Automation gates",
            content="Automated integration tests must pass before shipping production releases.",
            score=0.76,
            raw_dense_score=0.489,
        ),
        _sec(
            2,
            doc_id="d-rel",
            doc_name="Release notes 2.4.0",
            heading="S1: Changes",
            content="Updated throughput defaults for payment confirmation.",
            score=0.61,
            raw_dense_score=0.371,
        ),
    ]
    res_para = calibrate_search_only_sections(
        "what are the automated test expectations before shipping changes",
        para_sections,
    )
    assert [s.document_id for s in res_para.sections] == ["d-test"]

    # Pure-EN conceptual question paraphrase peaking at 0.466 (+0.033 over 2nd doc) with specific term match
    q_sections = [
        _sec(
            1,
            doc_id="d-api",
            doc_name="Payment Intent API v2 contract",
            heading="S3: Signature verification",
            content="Consumers verify incoming event signatures using HMAC-SHA256.",
            score=0.74,
            raw_dense_score=0.466,
        ),
        _sec(
            2,
            doc_id="d-adr",
            doc_name="ADR-007 Payment confirmation flow",
            heading="S2: Flow",
            content="Confirmation events are processed asynchronously.",
            score=0.67,
            raw_dense_score=0.433,
        ),
    ]
    res_q = calibrate_search_only_sections(
        "how does the receiver verify that an event genuinely came from our platform",
        q_sections,
    )
    assert [s.document_id for s in res_q.sections] == ["d-api"]

    # OOD query naming an absent technology ("Kafka") with similar dense 0.518 must STILL return honest empty
    ood_sections = [
        _sec(
            1,
            doc_id="d-adr",
            doc_name="ADR-007 Payment confirmation flow",
            heading="S2: Confirmation events",
            content="Confirmation events are emitted asynchronously after acquirer settlement.",
            score=0.75,
            raw_dense_score=0.518,
        ),
        _sec(
            2,
            doc_id="d-api",
            doc_name="Payment Intent API v2 contract",
            heading="S2: Callbacks",
            content="Confirmation callback schema.",
            score=0.69,
            raw_dense_score=0.456,
        ),
    ]
    res_ood = calibrate_search_only_sections(
        "Kafka topic partitions for confirmation events",
        ood_sections,
    )
    assert res_ood.sections == []
    assert res_ood.empty_reason == "below_relevance_threshold"


def test_single_hop_paraphrase_drops_unrelated_artifact_bridge_while_keeping_declarative_peak() -> None:
    sections = [
        _sec(
            1,
            doc_id="d-test",
            doc_name="Payments Gateway v2 test strategy",
            heading="S1: Automation gates",
            content="Automated integration test suite runs before production rollout.",
            score=0.77,
            raw_dense_score=0.508,
        ),
        _sec(
            2,
            doc_id="d-adr-bridge",
            doc_name="ADR-007 Payment confirmation flow",
            heading="S2: Decision",
            content="Confirmation events use asynchronous callbacks.",
            score=0.69,
            raw_dense_score=None,
            evidence_role="ENTITY_BRIDGE",
            propagation_trace=("entity_bridge: adr 007", "artifact_code: adr 007"),
        ),
        _sec(
            3,
            doc_id="d-rel",
            doc_name="Release notes 2.4.0",
            heading="S2: Changes",
            content="Webhook retries pause during maintenance windows.",
            score=0.62,
            raw_dense_score=0.382,
        ),
    ]
    res = calibrate_search_only_sections(
        "automated test suite expectations prior to production rollout",
        sections,
    )
    assert [s.document_id for s in res.sections] == ["d-test"]
    assert res.dropped_count == 2


def test_tier3_work_report_never_shadow_prunes_canonical_document_and_preserves_strong_joint() -> None:
    # Tier-3 WORK_REPORT at rd=0.623 must NOT shadow-prune canonical Tier-2 doc at rd=0.454
    # (because BE author/leader ACL may strip the peer WORK_REPORT post-retrieval).
    sections_shadow = [
        _sec(
            1,
            doc_id="r01-peer-report",
            doc_name="Weekly Work Report W48",
            heading="Webhook rollout",
            content="Webhook secret rotation period verified at 90 days.",
            score=0.804,
            raw_dense_score=0.623,
            authority_tier=3,
            source_kind="work_report",
        ),
        _sec(
            2,
            doc_id="d02-api-contract",
            doc_name="Payment Intent API v2 contract",
            heading="S3: Webhooks",
            content="Webhook secret uses HMAC-SHA256 verification.",
            score=0.741,
            raw_dense_score=0.454,
            authority_tier=2,
            source_kind="document",
        ),
        _sec(
            3,
            doc_id="d13-release-notes",
            doc_name="Release notes 2.4.0",
            heading="S3: Limitations",
            content="Webhook retries pause during maintenance.",
            score=0.649,
            raw_dense_score=0.458,
            authority_tier=2,
            source_kind="document",
        ),
    ]
    res_shadow = calibrate_search_only_sections(
        "webhook secret rotation period",
        sections_shadow,
    )
    assert [s.document_id for s in res_shadow.sections] == [
        "r01-peer-report",
        "d02-api-contract",
    ]

    # Strong multi-term ch_joint Tier-3 report (3/4 terms, high hybrid score) also survives
    # alongside a steeper Tier-2 doc so authorized authors/leaders keep full multi-source recall.
    sections_joint = [
        _sec(
            1,
            doc_id="d09-rate-limit",
            doc_name="Merchant rate limiting design",
            heading="S1: Caps",
            content="Per merchant rate limit is 200 RPS.",
            score=0.951,
            raw_dense_score=0.706,
            authority_tier=2,
            source_kind="document",
        ),
        _sec(
            2,
            doc_id="r02-rate-report",
            doc_name="Weekly Work Report W49",
            heading="Rate limit upgrade",
            content="Merchant rate limit rollout completed.",
            score=0.829,
            raw_dense_score=0.491,
            authority_tier=3,
            source_kind="work_report",
        ),
    ]
    res_joint = calibrate_search_only_sections("per merchant rate limit", sections_joint)
    assert [s.document_id for s in res_joint.sections] == [
        "d09-rate-limit",
        "r02-rate-report",
    ]


def test_s03_english_function_words_do_not_dilute_idf_coverage() -> None:
    """S03 regression (G06-TEST-002 class): 'if' and 'happens' are domain-neutral function words."""
    sections = [
        _sec(
            1,
            doc_id="d02-api-contract",
            doc_name="Payment-Intent-API-v2-contract.md",
            heading="S1: Idempotency",
            content="Idempotency-Key reuse with a different request body returns HTTP 409 conflict.",
            score=0.722,
            raw_dense_score=0.4407,
        ),
        _sec(
            2,
            doc_id="d13-release-notes",
            doc_name="Release-notes-2.4.0.md",
            heading="S2: Highlights",
            content="Release highlights cover confirmation webhooks and rate limits.",
            score=0.580,
            raw_dense_score=0.310,
        ),
        _sec(
            3,
            doc_id="d09-rate-limit",
            doc_name="Merchant-rate-limiting-design.md",
            heading="S1: Algorithm",
            content="Per merchant token bucket limits incoming requests per second.",
            score=0.540,
            raw_dense_score=0.305,
        ),
    ]
    res = calibrate_search_only_sections(
        "what happens if a client resends the same request key with a different payload",
        sections,
        retrieval_stats={"selection_method": "authorized_content_dedup_mmr"},
    )
    assert [s.document_id for s in res.sections] == ["d02-api-contract"]
    assert res.empty_reason is None


def test_s03_sharp_lexical_question_paraphrase_peak_recovers_release_gate_without_breaking_ood() -> None:
    """S03 regression (G06-TEST-021 class): sharp >= +0.08 single-doc question peak with specific term."""
    sections = [
        _sec(
            1,
            doc_id="d12-test-strategy",
            doc_name="Payments-Gateway-v2-test-strategy.md",
            heading="S3: Release gate",
            content="Before shipping a release, p95 latency and zero critical security issues are required.",
            score=0.7108,
            raw_dense_score=0.4489,
        ),
        _sec(
            2,
            doc_id="d13-release-notes",
            doc_name="Release-notes-2.4.0.md",
            heading="S1: Summary",
            content="Release 2.4.0 summary for payment gateway components.",
            score=0.6699,
            raw_dense_score=0.3527,
        ),
    ]
    res = calibrate_search_only_sections(
        "what must be true before we are allowed to ship a release",
        sections,
        retrieval_stats={"selection_method": "authorized_content_dedup_mmr"},
    )
    assert [s.document_id for s in res.sections] == ["d12-test-strategy"]

    # OOD flat-margin question MUST still return empty (margin 0.02 < 0.08 and absent named entity).
    ood_sections = [
        _sec(
            1,
            doc_id="d12-test-strategy",
            doc_name="Payments-Gateway-v2-test-strategy.md",
            heading="S3: Release gate",
            content="Release verification checklist.",
            score=0.55,
            raw_dense_score=0.445,
        ),
        _sec(
            2,
            doc_id="d13-release-notes",
            doc_name="Release-notes-2.4.0.md",
            heading="S1: Summary",
            content="Release summary notes.",
            score=0.53,
            raw_dense_score=0.425,
        ),
    ]
    res_ood = calibrate_search_only_sections(
        "what must be true before we deploy Kubernetes release charts",
        ood_sections,
        retrieval_stats={"selection_method": "authorized_content_dedup_mmr"},
    )
    assert res_ood.sections == []
    assert res_ood.empty_reason == "below_relevance_threshold"
