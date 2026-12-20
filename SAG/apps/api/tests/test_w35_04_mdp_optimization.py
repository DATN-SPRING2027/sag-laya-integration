"""Wave 3.5 Sprint 2 (`W35-04`) unit & regression tests for MDP v2, soft_bipartite, and Adaptive Retrieval."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import httpx
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from sag_api.core.config import settings
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.db.base import Base
from sag_api.db.models import (
    CanonicalBlock,
    Document,
    DocumentVersion,
    IngestionRun,
    KnowledgeUnit,
    ProjectSearchState,
    SearchUnit,
    Source,
    SourceProjectMapping,
    StageRun,
)
from sag_api.enums import DocumentStatus
from sag_api.sag.dto import RetrievedSection
from sag_api.services import search_unit_retrieval_service as surs
from sag_api.services.propagation_engine import (
    PropagatedCandidate,
    PropagationKU,
    assess_coverage_gap,
    authority_tier_damping,
    build_scope_propagation_graph,
    fuse_propagated_channels,
    resolve_channel_weights,
    run_soft_bipartite_propagation,
)
from sag_api.services.search_index_service import generate_search_unit_point_id

_TENANT = "tenant-w35-04"
_PROJECT = "b50000000000000000000094"
_PART_OK = "part-w35-04-ok"
_PART_SECRET = "part-w35-04-secret"
_SOURCE = "src-w35-04"
_CFG = "cfg-w35-04"


def _override_setting(monkeypatch: pytest.MonkeyPatch, attr_name: str, value: object) -> None:
    """Override a Settings attribute when declared on Settings, else fall back to SAG_* env."""
    if hasattr(settings, attr_name):
        monkeypatch.setattr(settings, attr_name, value)
    else:
        raw = str(value).lower() if isinstance(value, bool) else str(value)
        monkeypatch.setenv(f"SAG_{attr_name.upper()}", raw)


def _principal() -> VerifiedPrincipal:
    return VerifiedPrincipal(
        subject="user-w35-04",
        organization_id=_TENANT,
        issuer="https://issuer.w35.test",
        key_id="k-w35-04",
        token_id="tok-w35-04",
        issued_at=1000,
        expires_at=9999999999,
        tenant_id=_TENANT,
        allowed_project_ids=frozenset({_PROJECT}),
        allowed_partition_ids=frozenset({_PART_OK}),
    )


def _ku(
    ku_id: str,
    ver: str,
    doc: str,
    ordinal: int,
    text: str,
    *,
    section_path: str = "",
    entities: tuple[str, ...] = (),
    partition: str = _PART_OK,
    authority_tier: int = 1,
    logical_source_id: str = "",
) -> PropagationKU:
    return PropagationKU(
        id=ku_id,
        document_version_id=ver,
        document_id=doc,
        ordinal=ordinal,
        security_partition_id=partition,
        section_path=section_path,
        entities=entities,
        sparse_terms=(),
        text_for_sparse=text,
        authority_tier=authority_tier,
        logical_source_id=logical_source_id,
    )


# ---------------------------------------------------------------------------
# 1. Authority-Aware Damping in `run_soft_bipartite_propagation`
# ---------------------------------------------------------------------------


def test_authority_tier_damping_orders_tier1_tier2_above_tier3_and_tier4() -> None:
    """Tier 1-2 keep 1.0x, Tier 3 dampens to 0.90x, Tier 4 dampens to 0.55x, and Tier 4 is never strong-bridge."""
    assert authority_tier_damping(None) == pytest.approx(1.0)
    assert authority_tier_damping(1) == pytest.approx(1.0)
    assert authority_tier_damping(2) == pytest.approx(1.0)
    assert authority_tier_damping(3) == pytest.approx(0.90)
    assert authority_tier_damping(4) == pytest.approx(0.55)

    kus = [
        _ku(
            "ku-seed",
            "v-seed",
            "d-seed",
            0,
            "Gateway rollout depends on Helios Cluster and Quota Guard.",
            section_path="Gateway Spec",
            entities=("Helios Cluster", "Quota Guard"),
            authority_tier=1,
        ),
        _ku(
            "ku-t1",
            "v-t1",
            "d-t1",
            0,
            "Official architecture specification for Helios Cluster and Quota Guard limits.",
            section_path="Spec Tier 1",
            entities=("Helios Cluster", "Quota Guard"),
            authority_tier=1,
        ),
        _ku(
            "ku-t2",
            "v-t2",
            "d-t2",
            0,
            "Official report specification for Helios Cluster and Quota Guard limits.",
            section_path="Report Tier 2",
            entities=("Helios Cluster", "Quota Guard"),
            authority_tier=2,
        ),
        _ku(
            "ku-t3",
            "v-t3",
            "d-t3",
            0,
            "Secondary historical summary for Helios Cluster and Quota Guard limits.",
            section_path="Archive Tier 3",
            entities=("Helios Cluster", "Quota Guard"),
            authority_tier=3,
        ),
        _ku(
            "ku-t4",
            "v-t4",
            "d-t4",
            0,
            "Informal scratch note for Helios Cluster and Quota Guard limits.",
            section_path="Note Tier 4",
            entities=("Helios Cluster", "Quota Guard"),
            authority_tier=4,
        ),
    ]
    graph = build_scope_propagation_graph(kus)
    cands = run_soft_bipartite_propagation(
        graph,
        seed_ku_ids=["ku-seed"],
        seed_version_ids={"v-seed"},
        query="What are the deployment rollout limits?",
        allowed_partitions={_PART_OK},
        limit=10,
        strong_bridge_max_df=5,
    )
    by_id = {c.ku_id: c for c in cands}
    assert set(by_id) == {"ku-t1", "ku-t2", "ku-t3", "ku-t4"}
    assert by_id["ku-t1"].score == pytest.approx(by_id["ku-t2"].score, rel=1e-4)
    assert by_id["ku-t3"].score == pytest.approx(by_id["ku-t1"].score * 0.90, rel=1e-3)
    assert by_id["ku-t4"].score == pytest.approx(by_id["ku-t1"].score * 0.55, rel=1e-3)
    assert [c.ku_id for c in cands][-2:] == ["ku-t3", "ku-t4"]
    # Tier 1-3 backed by 2 distinct low-DF bridges earn strong_bridge; Tier 4 NEVER does!
    assert by_id["ku-t1"].is_strong_bridge is True
    assert by_id["ku-t4"].is_strong_bridge is False


# ---------------------------------------------------------------------------
# 2. Channel Re-Weighting & Rollback Config Semantics
# ---------------------------------------------------------------------------


def test_channel_reweighting_prioritizes_artifact_2hop_and_supports_env_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High-precision artifact_2hop outranks standalone soft_bipartite; env rollback restores C1 weights cleanly."""
    weights = resolve_channel_weights()
    assert weights["directed_typed"] == pytest.approx(1.20)
    assert weights["artifact_2hop"] == pytest.approx(1.15)
    assert weights["bm25_residual"] == pytest.approx(0.85)
    assert weights["soft_bipartite"] == pytest.approx(0.40)
    assert weights["directed_typed"] >= weights["artifact_2hop"] > weights["soft_bipartite"]

    art_cand = PropagatedCandidate(
        ku_id="ku-art",
        document_version_id="v-art",
        document_id="d-art",
        ordinal=0,
        score=0.90,
        channel="artifact_2hop",
        evidence_role="ENTITY_BRIDGE",
        propagation_trace=("artifact_code: PR-19422",),
        is_strong_bridge=True,
    )
    soft_cand = PropagatedCandidate(
        ku_id="ku-soft",
        document_version_id="v-soft",
        document_id="d-soft",
        ordinal=0,
        score=0.95,
        channel="soft_bipartite",
        evidence_role="ENTITY_BRIDGE",
        propagation_trace=("entity_bridge: Payment Gateway",),
        is_strong_bridge=False,
    )
    consensus_cand = PropagatedCandidate(
        ku_id="ku-both",
        document_version_id="v-both",
        document_id="d-both",
        ordinal=0,
        score=0.70,
        channel="soft_bipartite",
        evidence_role="ENTITY_BRIDGE",
        propagation_trace=("entity_bridge: Billing Core",),
        is_strong_bridge=False,
    )
    fused = fuse_propagated_channels(
        {
            "artifact_2hop": [art_cand, consensus_cand],
            "soft_bipartite": [soft_cand, consensus_cand],
        },
        seed_version_ids={"v-seed"},
        limit=5,
    )
    order = [c.ku_id for c in fused]
    # Multi-channel consensus wins #1 and gets is_strong_bridge=True; artifact_2hop beats standalone soft_bipartite.
    assert order[0] == "ku-both"
    assert fused[0].is_strong_bridge is True
    assert order.index("ku-art") < order.index("ku-soft")

    # Instant rollback to C1 weights (soft_bipartite=1.00, artifact_2hop=0.75)
    _override_setting(monkeypatch, "search_propagation_soft_bipartite_weight", 1.00)
    _override_setting(monkeypatch, "search_propagation_artifact_2hop_weight", 0.75)
    rolled_back = resolve_channel_weights()
    assert rolled_back["soft_bipartite"] == pytest.approx(1.00)
    assert rolled_back["artifact_2hop"] == pytest.approx(0.75)
    fused_c1 = fuse_propagated_channels(
        {"artifact_2hop": [art_cand], "soft_bipartite": [soft_cand]},
        seed_version_ids={"v-seed"},
        limit=5,
    )
    assert fused_c1[0].ku_id == "ku-soft"


# ---------------------------------------------------------------------------
# 3. Corroboration-Gated `is_strong_bridge` (No Auto-Promotion at score>=0.85)
# ---------------------------------------------------------------------------


def test_soft_bipartite_strict_strong_bridge_requires_two_low_df_bridges_or_query_code() -> None:
    """Single entity bridge no longer auto-promotes to is_strong_bridge; >=2 distinct low-DF bridges or query code do."""
    kus = [
        _ku(
            "ku-seed",
            "v-seed",
            "d-seed",
            0,
            "Service Alpha connects to Aurora Bus, Orion Mesh, and references DOC-NVLEV-DB-002.",
            section_path="Alpha Spec",
            entities=("Aurora Bus", "Orion Mesh", "DOC-NVLEV-DB-002"),
            authority_tier=1,
        ),
        # Only 1 shared entity bridge ('Aurora Bus') -> NOT strong bridge despite being #1 normalized score!
        _ku(
            "ku-one-bridge",
            "v-one",
            "d-one",
            0,
            "Aurora Bus overview doc with general notes.",
            section_path="Aurora Overview",
            entities=("Aurora Bus",),
            authority_tier=1,
        ),
        # 2 distinct low-DF entity bridges ('Aurora Bus' + 'Orion Mesh') -> strong bridge!
        _ku(
            "ku-two-bridges",
            "v-two",
            "d-two",
            0,
            "Detailed integration between Aurora Bus and Orion Mesh.",
            section_path="Integration Spec",
            entities=("Aurora Bus", "Orion Mesh"),
            authority_tier=1,
        ),
        # Explicit query-named composite code ('DOC-NVLEV-DB-002') -> strong bridge!
        _ku(
            "ku-code-anchor",
            "v-code",
            "d-code",
            0,
            "Leave database design DOC-NVLEV-DB-002 schema specification.",
            section_path="DOC-NVLEV-DB-002",
            entities=("DOC-NVLEV-DB-002",),
            authority_tier=1,
            logical_source_id="DOC-NVLEV-DB-002",
        ),
    ]
    graph = build_scope_propagation_graph(kus)

    # Query without composite code: single-bridge doc must NOT be strong; two-bridge doc MUST be strong!
    cands_single = run_soft_bipartite_propagation(
        graph,
        seed_ku_ids=["ku-seed"],
        seed_version_ids={"v-seed"},
        query="What is the failover behavior?",
        allowed_partitions={_PART_OK},
        limit=10,
        strict_strong_bridge=True,
    )
    by_id = {c.ku_id: c for c in cands_single}
    assert by_id["ku-one-bridge"].is_strong_bridge is False
    assert by_id["ku-two-bridges"].is_strong_bridge is True

    # Query explicitly naming composite code DOC-NVLEV-DB-002 -> query_code anchor MUST be strong!
    cands_code = run_soft_bipartite_propagation(
        graph,
        seed_ku_ids=["ku-seed"],
        seed_version_ids={"v-seed"},
        query="Check schema rules in DOC-NVLEV-DB-002",
        allowed_partitions={_PART_OK},
        limit=10,
        strict_strong_bridge=True,
    )
    by_code = {c.ku_id: c for c in cands_code}
    assert "ku-code-anchor" in by_code
    assert by_code["ku-code-anchor"].is_strong_bridge is True


# ---------------------------------------------------------------------------
# 4. Adaptive Fast vs Deep Path Classification (`assess_coverage_gap`)
# ---------------------------------------------------------------------------


def test_adaptive_fast_vs_deep_path_routing_and_rollback() -> None:
    """Well-covered simple single-hop queries take fast path; complex/gap/multi-hop queries take deep path."""
    seed = [
        "Quy định nghỉ phép năm của nhân viên toàn thời gian là 12 ngày phép có lương mỗi năm theo chính sách nhân sự."
    ]
    # Simple well-covered single-hop query with distinct_seed_docs=1
    fast_gap = assess_coverage_gap(
        query="Quy định nghỉ phép năm của nhân viên toàn thời gian là bao nhiêu ngày?",
        seed_texts=seed,
        distinct_seed_docs=1,
        requested_limit=5,
        adaptive_fast_path_enabled=True,
    )
    assert fast_gap.retrieval_path == "fast"
    assert fast_gap.should_propagate is False
    assert fast_gap.trigger_reason == "fast_path_well_covered"
    assert fast_gap.coverage_ratio > 0.72

    # Rollback toggle adaptive_fast_path_enabled=False restores legacy single_seed_doc_breadth
    legacy_gap = assess_coverage_gap(
        query="Quy định nghỉ phép năm của nhân viên toàn thời gian là bao nhiêu ngày?",
        seed_texts=seed,
        distinct_seed_docs=1,
        requested_limit=5,
        adaptive_fast_path_enabled=False,
    )
    assert legacy_gap.retrieval_path == "deep"
    assert legacy_gap.should_propagate is True
    assert legacy_gap.trigger_reason == "single_seed_doc_breadth"

    # Deep path triggers: causal intent, cross-doc relational, multi-artifact codes, temporal mode, uncovered gap
    causal_gap = assess_coverage_gap(
        query="Tại sao dịch vụ thanh toán bị chặn khi nghỉ phép năm?",
        seed_texts=seed,
        distinct_seed_docs=1,
        requested_limit=5,
        adaptive_fast_path_enabled=True,
    )
    assert causal_gap.retrieval_path == "deep" and causal_gap.should_propagate is True
    assert "CAUSAL" in causal_gap.propagation_intents

    rel_gap = assess_coverage_gap(
        query="So sánh quy định nghỉ phép năm giữa nhân viên chính thức và thử việc",
        seed_texts=seed + ["thử việc nhân viên chính thức"],
        distinct_seed_docs=2,
        requested_limit=5,
        adaptive_fast_path_enabled=True,
    )
    assert rel_gap.retrieval_path == "deep" and rel_gap.should_propagate is True
    assert "cross_doc_relational" in rel_gap.complexity_signals

    multi_code_gap = assess_coverage_gap(
        query="DOC-NVLEV-DB-002 DOC-NVDMG-CR-003",
        seed_texts=["DOC-NVLEV-DB-002 DOC-NVDMG-CR-003"],
        distinct_seed_docs=1,
        requested_limit=5,
        adaptive_fast_path_enabled=True,
    )
    assert multi_code_gap.retrieval_path == "deep" and multi_code_gap.should_propagate is True
    assert "multi_artifact_codes" in multi_code_gap.complexity_signals

    temporal_gap = assess_coverage_gap(
        query="Quy định nghỉ phép năm nhân viên chính thức",
        seed_texts=seed,
        distinct_seed_docs=1,
        requested_limit=5,
        temporal_mode="past_point",
        adaptive_fast_path_enabled=True,
    )
    assert temporal_gap.retrieval_path == "deep" and temporal_gap.should_propagate is True
    assert "temporal_mode" in temporal_gap.complexity_signals

    uncovered_gap = assess_coverage_gap(
        query="Quy định nghỉ phép năm và thưởng cổ phiếu ESOP cho kỹ sư senior",
        seed_texts=seed,
        distinct_seed_docs=2,
        requested_limit=5,
        adaptive_fast_path_enabled=True,
    )
    assert uncovered_gap.retrieval_path == "deep" and uncovered_gap.should_propagate is True
    assert uncovered_gap.trigger_reason == "coverage_gap"


# ---------------------------------------------------------------------------
# 5. End-to-End Anchor Protection, Secondary-Tail Admission, & Security Invariants
# ---------------------------------------------------------------------------


def _make_qdrant_point(version_id: str, unit_id: str, content: str, score: float) -> dict:
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return {
        "id": generate_search_unit_point_id(f"search_units_{_PROJECT}", unit_id),
        "score": score,
        "payload": {
            "search_unit_id": unit_id,
            "document_version_id": version_id,
            "project_id": _PROJECT,
            "tenant_id": _TENANT,
            "security_partition_id": _PART_OK,
            "content_hash": digest,
            "content": content,
            "knowledge_eligible": True,
        },
    }


async def _seed_sqlite(monkeypatch: pytest.MonkeyPatch, doc_specs: list[dict]):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(surs, "SessionLocal", factory)
    surs.invalidate_retrieval_caches()
    now = datetime.now(UTC)

    async with factory() as session:
        src = Source(id=_SOURCE, name="W35-04 KB", sag_source_config_id=_CFG)
        session.add(src)
        await session.flush()
        session.add(
            SourceProjectMapping(
                id="map-w35-04",
                source_id=_SOURCE,
                organization_id=_TENANT,
                project_id=_PROJECT,
                state="CONFIRMED",
                mapping_version=1,
                confirmed_at=now,
                confirmed_by="admin",
                approval_ref="ref-w35-04",
            )
        )
        session.add(
            ProjectSearchState(
                project_id=_PROJECT,
                active_routing_slot="SLOT_A",
                active_search_epoch=1,
            )
        )
        for spec in doc_specs:
            doc_id = spec["document_id"]
            vid = spec["version_id"]
            part = spec.get("partition_id", _PART_OK)
            session.add(
                Document(
                    id=doc_id,
                    source_id=_SOURCE,
                    tenant_id=_TENANT,
                    project_id=_PROJECT,
                    filename=spec.get("filename", f"{doc_id}.md"),
                    storage_path=f"/tmp/{doc_id}.md",
                    logical_source_id=spec.get("logical_source_id", f"continuum:project_document:{doc_id}"),
                    status=DocumentStatus.READY,
                    is_active=True,
                )
            )
            await session.flush()
            session.add(
                DocumentVersion(
                    id=vid,
                    document_id=doc_id,
                    version_no=1,
                    file_hash=f"fh-{vid}",
                    valid_from=now - timedelta(days=5),
                    valid_to=datetime(9999, 12, 31, tzinfo=UTC),
                    status="READY",
                    search_status="SEARCH_READY",
                    search_ready_at=now,
                    authority_tier=spec.get("authority_tier", 1),
                    knowledge_eligible=spec.get("knowledge_eligible", True),
                    metadata_json={"security_partition_id": part},
                )
            )
            await session.flush()
            for ordinal, (unit_id, heading, content) in enumerate(spec["units"]):
                digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
                blk_id = f"blk-{unit_id}"
                session.add(
                    CanonicalBlock(
                        id=blk_id,
                        document_version_id=vid,
                        ordinal=ordinal,
                        block_type="paragraph",
                        page_from=1,
                        page_to=1,
                        section_path=heading,
                        source_anchor=f"{vid}-b{ordinal}",
                        normalized_text=content,
                        content_hash=digest,
                    )
                )
                await session.flush()
                session.add(
                    SearchUnit(
                        id=unit_id,
                        document_version_id=vid,
                        block_from_id=blk_id,
                        block_to_id=blk_id,
                        security_partition_id=part,
                        content_hash=digest,
                        token_count=max(1, len(content.split())),
                        page_from=1,
                        page_to=1,
                        section_path=heading,
                    )
                )
                ents = list(spec.get("entities", ()))
                session.add(
                    KnowledgeUnit(
                        id=f"ku-{unit_id}",
                        document_version_id=vid,
                        tenant_id=_TENANT,
                        project_id=_PROJECT,
                        source_id=_SOURCE,
                        security_partition_id=part,
                        ordinal=ordinal,
                        text=content,
                        content_hash=digest,
                        input_checksum=digest,
                        checksum=digest,
                        is_current=True,
                        provenance_json={"section_path": heading},
                        features_json={"entities": ents},
                        entity_index_json=ents,
                        sparse_index_json=None,
                        valid_from=now - timedelta(days=5),
                        valid_to=datetime(9999, 12, 31, tzinfo=UTC),
                    )
                )
            run = IngestionRun(
                id=f"run-{vid}",
                document_version_id=vid,
                tenant_id=_TENANT,
                project_id=_PROJECT,
                idempotency_key=f"idem-{vid}",
                payload_hash=f"ph-{vid}",
                status="COMPLETED",
                attempt_count=1,
                started_at=now,
            )
            session.add(run)
            await session.flush()
            chk = hashlib.sha256(vid.encode("utf-8")).hexdigest()
            session.add(
                StageRun(
                    id=f"sr-{vid}",
                    run_id=run.id,
                    stage="INDEX_SEARCH",
                    status="SUCCESS",
                    created_at=now,
                    metrics_json={
                        "manifest_verified": True,
                        "collection_name": f"search_units_{_PROJECT}",
                        "search_unit_count": len(spec["units"]),
                        "pg_count": len(spec["units"]),
                        "qdrant_count": len(spec["units"]),
                        "qdrant_indexed_count": len(spec["units"]),
                        "manifest_checksum": chk,
                        "qdrant_checksum": chk,
                        "attempt_count": 1,
                    },
                )
            )
        await session.commit()
    return engine, factory, src


@pytest.mark.asyncio
async def test_standalone_soft_bipartite_capped_below_top2_anchors_but_admitted_in_top10(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone soft_bipartite never jumps above Top-2 direct hybrid anchors, yet enters Top-10 when gap exists."""
    doc_specs = [
        {
            "document_id": "doc-anchor-1",
            "version_id": "ver-anchor-1",
            "authority_tier": 1,
            "entities": ["Zephyr Broker"],
            "units": [
                (
                    "su-a1",
                    "Checkout Retry Policy",
                    "Checkout retry policy uses Zephyr Broker with 3 exponential backoff attempts.",
                )
            ],
        },
        {
            "document_id": "doc-anchor-2",
            "version_id": "ver-anchor-2",
            "authority_tier": 1,
            "entities": ["Idempotency Store"],
            "units": [
                (
                    "su-a2",
                    "Checkout Idempotency Spec",
                    "Checkout retry idempotency key TTL is 24 hours in Idempotency Store.",
                )
            ],
        },
        {
            "document_id": "doc-soft-bridge",
            "version_id": "ver-soft-bridge",
            "authority_tier": 2,
            "entities": ["Zephyr Broker"],
            "units": [
                (
                    "su-soft",
                    "Zephyr Broker Operations",
                    "Zephyr Broker dead letter queue alerts trigger PagerDuty escalation.",
                )
            ],
        },
        # Ineligible Tier-4 Task Note sharing Zephyr Broker — MUST remain 100% blocked by Sprint 1!
        {
            "document_id": "doc-ineligible-note",
            "version_id": "ver-ineligible-note",
            "authority_tier": 4,
            "knowledge_eligible": False,
            "entities": ["Zephyr Broker"],
            "units": [
                (
                    "su-inelig",
                    "Task Note Zephyr",
                    "CANARY-INELIGIBLE-W3504 Zephyr Broker scratch note.",
                )
            ],
        },
    ]
    engine, factory, src = await _seed_sqlite(monkeypatch, doc_specs)
    principal = _principal()
    try:
        async with factory() as session:
            ready = await surs._load_current_ready_versions_checked(session, [src], principal)
            assert "ver-ineligible-note" not in ready
            k_index = await surs._get_or_build_scope_knowledge_index(
                session, ready, [_PART_OK], principal=principal
            )

        seed1 = RetrievedSection(
            chunk_id="su-a1",
            search_unit_id="su-a1",
            document_id="doc-anchor-1",
            document_version_id="ver-anchor-1",
            heading="Checkout Retry Policy",
            content=doc_specs[0]["units"][0][2],
            score=1.00,
            raw_dense_score=0.92,
            source_id=_SOURCE,
            source_config_id=_CFG,
            canonical_evidence_verified=True,
        )
        seed2 = RetrievedSection(
            chunk_id="su-a2",
            search_unit_id="su-a2",
            document_id="doc-anchor-2",
            document_version_id="ver-anchor-2",
            heading="Checkout Idempotency Spec",
            content=doc_specs[1]["units"][0][2],
            score=0.88,
            raw_dense_score=0.86,
            source_id=_SOURCE,
            source_config_id=_CFG,
            canonical_evidence_verified=True,
        )

        # (A) Standalone uncorroborated soft_bipartite (no bm25_residual overlap on su-soft) must be capped
        # <= 0.76 * top_anchor_score (below seed2=0.88!) while staying >= 0.72 so it enriches ranks 3..10!
        trace_standalone: dict = {}
        expanded_standalone = await surs._expand_multi_hop_sections(
            seed_sections=[seed1, seed2],
            unit_ordinals={"su-a1": (0, 0), "su-a2": (0, 0), "su-soft": (0, 0)},
            current_versions=ready,
            existing_unit_ids={"su-a1", "su-a2"},
            sources=[src],
            limit=8,
            query="Checkout retry policy and failover orchestration topology",
            preloaded_k_index=k_index,
            allowed_partitions=[_PART_OK],
            organization_id=_TENANT,
            force_v2_channels=True,
            explicit_multi_hop=False,
            propagation_trace_out=trace_standalone,
            principal=principal,
        )
        by_uid_s = {s.search_unit_id: s for s in expanded_standalone}
        assert "su-inelig" not in by_uid_s
        assert "su-soft" in by_uid_s
        assert by_uid_s["su-soft"].score <= 0.761  # Strictly capped below seed2 (0.88) and < 0.82 boost cliff!
        assert by_uid_s["su-soft"].score >= float(settings.search_multihop_admission_ratio)
        assert trace_standalone.get("standalone_soft_capped_count", 0) >= 1
        assert trace_standalone.get("retrieval_path") == "deep"

        # (B) Multi-channel consensus (bm25_residual + soft_bipartite both hit su-soft) earns strong-bridge promotion!
        trace_consensus: dict = {}
        expanded_consensus = await surs._expand_multi_hop_sections(
            seed_sections=[seed1, seed2],
            unit_ordinals={"su-a1": (0, 0), "su-a2": (0, 0), "su-soft": (0, 0)},
            current_versions=ready,
            existing_unit_ids={"su-a1", "su-a2"},
            sources=[src],
            limit=8,
            query="Checkout retry policy and dead letter escalation alerts",
            preloaded_k_index=k_index,
            allowed_partitions=[_PART_OK],
            organization_id=_TENANT,
            force_v2_channels=True,
            explicit_multi_hop=False,
            propagation_trace_out=trace_consensus,
            principal=principal,
        )
        by_uid_c = {s.search_unit_id: s for s in expanded_consensus}
        assert "su-soft" in by_uid_c
        assert by_uid_c["su-soft"].score > 0.82
        assert trace_consensus.get("standalone_soft_capped_count") == 0
    finally:
        surs.invalidate_retrieval_caches()
        await engine.dispose()


@pytest.mark.asyncio
async def test_legacy_null_authority_tier_maps_neutrally_to_tier2_in_propagation_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy approved docs with authority_tier=None must NOT be penalized as Tier 4 inside ScopePropagationGraph."""
    doc_specs = [
        {
            "document_id": "doc-legacy-null",
            "version_id": "ver-legacy-null",
            "authority_tier": None,
            "entities": ["Legacy Bus"],
            "units": [("su-leg", "Legacy Spec", "Legacy Bus specification without explicit tier.")],
        }
    ]
    engine, factory, src = await _seed_sqlite(monkeypatch, doc_specs)
    principal = _principal()
    try:
        async with factory() as session:
            ready = await surs._load_current_ready_versions_checked(session, [src], principal)
            k_index = await surs._get_or_build_scope_knowledge_index(
                session, ready, [_PART_OK], principal=principal
            )
            assert k_index.propagation_graph is not None
            idx = k_index.propagation_graph.ku_idx["ku-su-leg"]
            assert k_index.propagation_graph.ku_authority[idx] == 2
            assert authority_tier_damping(k_index.propagation_graph.ku_authority[idx]) == pytest.approx(1.0)
    finally:
        surs.invalidate_retrieval_caches()
        await engine.dispose()


@pytest.mark.asyncio
async def test_soft_bipartite_min_gap_ratio_skips_soft_bipartite_while_preserving_artifact_2hop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When soft_bipartite_min_gap_ratio exceeds current gap, soft_bipartite skips while artifact_2hop still runs."""
    _override_setting(monkeypatch, "search_propagation_soft_bipartite_min_gap_ratio", 0.50)
    doc_specs = [
        {
            "document_id": "doc-seed-art",
            "version_id": "ver-seed-art",
            "authority_tier": 1,
            "entities": ["PR-77101", "Shared Concept"],
            "units": [("su-s1", "Seed PR-77101", "PR-77101 gateway rollout Shared Concept spec.")],
        },
        {
            "document_id": "doc-art-target",
            "version_id": "ver-art-target",
            "authority_tier": 1,
            "entities": ["PR-77101"],
            "units": [("su-art", "Target PR-77101", "PR-77101 rollout checklist and rollback owner.")],
        },
        {
            "document_id": "doc-soft-only",
            "version_id": "ver-soft-only",
            "authority_tier": 2,
            "entities": ["Shared Concept"],
            "units": [("su-soft-only", "Concept Note", "Shared Concept unrelated background note.")],
        },
    ]
    engine, factory, src = await _seed_sqlite(monkeypatch, doc_specs)
    principal = _principal()
    try:
        async with factory() as session:
            ready = await surs._load_current_ready_versions_checked(session, [src], principal)
            k_index = await surs._get_or_build_scope_knowledge_index(
                session, ready, [_PART_OK], principal=principal
            )
        seed = RetrievedSection(
            chunk_id="su-s1",
            search_unit_id="su-s1",
            document_id="doc-seed-art",
            document_version_id="ver-seed-art",
            heading="Seed PR-77101",
            content=doc_specs[0]["units"][0][2],
            score=0.95,
            raw_dense_score=0.90,
            source_id=_SOURCE,
            source_config_id=_CFG,
            canonical_evidence_verified=True,
        )
        trace: dict = {}
        expanded = await surs._expand_multi_hop_sections(
            seed_sections=[seed],
            unit_ordinals={"su-s1": (0, 0), "su-art": (0, 0), "su-soft-only": (0, 0)},
            current_versions=ready,
            existing_unit_ids={"su-s1"},
            sources=[src],
            limit=8,
            query="PR-77101 gateway rollout spec",
            preloaded_k_index=k_index,
            allowed_partitions=[_PART_OK],
            organization_id=_TENANT,
            force_v2_channels=True,
            explicit_multi_hop=True,
            propagation_trace_out=trace,
            principal=principal,
        )
        ids = {s.search_unit_id for s in expanded}
        assert "su-art" in ids
        assert "su-soft-only" not in ids
        assert trace.get("soft_bipartite_skipped_by_gap") is True
        assert "artifact_2hop" in (trace.get("channels_used") or [])
        assert "soft_bipartite" not in (trace.get("channels_used") or [])
    finally:
        surs.invalidate_retrieval_caches()
        await engine.dispose()


def test_soft_bipartite_inline_acl_blocks_forbidden_partition_under_w35_04() -> None:
    """Tầng 0 inline ACL invariant: forbidden partition passages NEVER leak even through shared low-DF entities."""
    kus = [
        _ku(
            "ku-pub-a",
            "v-pub-a",
            "d-pub-a",
            0,
            "Public doc referencing Nebula Key and Quantum Seal.",
            entities=("Nebula Key", "Quantum Seal"),
            partition=_PART_OK,
            authority_tier=1,
        ),
        _ku(
            "ku-secret-b",
            "v-sec-b",
            "d-sec-b",
            0,
            "CONFIDENTIAL SECRET referencing Nebula Key, Quantum Seal, and Hidden Bridge.",
            entities=("Nebula Key", "Quantum Seal", "Hidden Bridge"),
            partition=_PART_SECRET,
            authority_tier=1,
        ),
        _ku(
            "ku-pub-c",
            "v-pub-c",
            "d-pub-c",
            0,
            "Public downstream doc linked ONLY through Hidden Bridge.",
            entities=("Hidden Bridge",),
            partition=_PART_OK,
            authority_tier=1,
        ),
    ]
    graph = build_scope_propagation_graph(kus)
    cands = run_soft_bipartite_propagation(
        graph,
        seed_ku_ids=["ku-pub-a"],
        seed_version_ids={"v-pub-a"},
        query="Hidden Bridge",
        allowed_partitions={_PART_OK},
        limit=10,
    )
    assert cands == []


@pytest.mark.asyncio
async def test_fast_path_skips_unnecessary_graph_displacement_on_well_covered_single_hop_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full _retrieve_search_unit_sections check: well-covered single-hop query takes fast path and preserves top ranks."""
    doc_specs = [
        {
            "document_id": "doc-hr",
            "version_id": "ver-hr",
            "authority_tier": 1,
            "entities": ["Annual Leave Policy"],
            "units": [
                (
                    "su-hr-1",
                    "Annual Leave Policy",
                    "Full-time employees receive 12 paid annual leave days per calendar year.",
                )
            ],
        },
        {
            "document_id": "doc-distractor",
            "version_id": "ver-distractor",
            "authority_tier": 2,
            "entities": ["Annual Leave Policy"],
            "units": [
                (
                    "su-dist-1",
                    "Payroll Memo",
                    "Annual Leave Policy accounting accrual note for finance team.",
                )
            ],
        },
    ]
    engine, factory, src = await _seed_sqlite(monkeypatch, doc_specs)
    principal = _principal()
    p_hr = _make_qdrant_point("ver-hr", "su-hr-1", doc_specs[0]["units"][0][2], 0.91)
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"result": [{"points": [p_hr]}, {"points": []}]})
    )
    qdrant_client = httpx.AsyncClient(transport=transport, base_url="http://mock-qdrant")

    class _FakeEngineManager:
        async def get_sag_embedding(self, *args, **kwargs):
            class _Emb:
                model = "mock-emb"

                async def generate(self, text: str) -> list[float]:
                    return [0.1] * 8

            return _Emb()

        async def get_search_unit_qdrant_client(self, *args, **kwargs):
            return qdrant_client

    monkeypatch.setattr(surs, "capture_routing_decisions", AsyncMock(return_value={}))
    try:
        # Opt-in adaptive fast path enabled: well-covered single-hop query stays fast without single_seed_doc_breadth displacement
        _override_setting(monkeypatch, "search_propagation_adaptive_fast_path_enabled", True)
        outcome = await surs.retrieve_search_unit_sections(
            _FakeEngineManager(),
            [src],
            "Full-time employees paid annual leave days per calendar year",
            principal=principal,
            top_k=5,
        )
        ids = [s.search_unit_id for s in outcome.sections]
        assert ids == ["su-hr-1"]
        prop_trace = (outcome.stats.get("routing") or {}).get("propagation_v2") or {}
        assert prop_trace.get("retrieval_path") == "fast"
        assert prop_trace.get("triggered_reason") == "fast_path_well_covered"

        # Default (adaptive_fast_path_enabled=False, validated on DEV): preserves C1 single_seed_doc_breadth
        _override_setting(monkeypatch, "search_propagation_adaptive_fast_path_enabled", False)
        outcome_legacy = await surs.retrieve_search_unit_sections(
            _FakeEngineManager(),
            [src],
            "Full-time employees paid annual leave days per calendar year",
            principal=principal,
            top_k=5,
        )
        legacy_ids = [s.search_unit_id for s in outcome_legacy.sections]
        assert "su-dist-1" in legacy_ids
    finally:
        await qdrant_client.aclose()
        surs.invalidate_retrieval_caches()
        await engine.dispose()


@pytest.mark.asyncio
async def test_retrieve_search_unit_sections_preserves_top3_direct_anchors_over_standalone_soft_bipartite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full pipeline test: standalone soft_bipartite enters rank #4 (preserving EvCov@10) without displacing Top-3."""
    _override_setting(monkeypatch, "search_propagation_soft_bipartite_protect_top_n", 3)
    doc_specs = [
        {
            "document_id": "doc-1",
            "version_id": "ver-1",
            "authority_tier": 1,
            "entities": ["Helios Gateway"],
            "units": [("su-1", "Gateway Retry", "Helios Gateway retry backoff specification 3 attempts.")],
        },
        {
            "document_id": "doc-2",
            "version_id": "ver-2",
            "authority_tier": 1,
            "entities": ["Circuit Breaker"],
            "units": [("su-2", "Breaker Policy", "Circuit Breaker opens after 5 consecutive gateway timeouts.")],
        },
        {
            "document_id": "doc-3",
            "version_id": "ver-3",
            "authority_tier": 1,
            "entities": ["Rate Limiter"],
            "units": [("su-3", "Quota Policy", "Rate Limiter enforces 500 requests per second per tenant.")],
        },
        {
            "document_id": "doc-soft-4",
            "version_id": "ver-soft-4",
            "authority_tier": 2,
            "entities": ["Helios Gateway"],
            "units": [("su-soft-4", "Gateway Telemetry", "Helios Gateway emits Prometheus histogram metrics.")],
        },
    ]
    engine, factory, src = await _seed_sqlite(monkeypatch, doc_specs)
    principal = _principal()
    pts = [
        _make_qdrant_point("ver-1", "su-1", doc_specs[0]["units"][0][2], 0.94),
        _make_qdrant_point("ver-2", "su-2", doc_specs[1]["units"][0][2], 0.89),
        _make_qdrant_point("ver-3", "su-3", doc_specs[2]["units"][0][2], 0.85),
    ]
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"result": [{"points": pts}, {"points": []}]})
    )
    qdrant_client = httpx.AsyncClient(transport=transport, base_url="http://mock-qdrant")

    class _FakeEngineManager:
        async def get_sag_embedding(self, *args, **kwargs):
            class _Emb:
                model = "mock-emb"

                async def generate(self, text: str) -> list[float]:
                    return [0.2] * 8

            return _Emb()

        async def get_search_unit_qdrant_client(self, *args, **kwargs):
            return qdrant_client

    monkeypatch.setattr(surs, "capture_routing_decisions", AsyncMock(return_value={}))
    try:
        # Uncovered query terms ("failover orchestration") trigger deep path without matching su-soft-4 via BM25
        outcome = await surs.retrieve_search_unit_sections(
            _FakeEngineManager(),
            [src],
            "Helios Gateway retry backoff and failover orchestration architecture",
            principal=principal,
            top_k=5,
        )
        ids = [s.search_unit_id for s in outcome.sections]
        assert ids[:3] == ["su-1", "su-2", "su-3"], f"Top-3 direct anchors were displaced: {ids}"
        assert "su-soft-4" in ids[3:], f"Standalone soft_bipartite bridge missing from secondary tail: {ids}"
    finally:
        await qdrant_client.aclose()
        surs.invalidate_retrieval_caches()
        await engine.dispose()
