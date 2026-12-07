"""Wave 2B TDD test suite: RetrievalPlan honesty & top-k, canonical & legacy constraint-before-truncation,
real has_more, structured-only supersession, Propagation V2 cosine calibration & conflict edges,
BM25 Unicode/acronym/stem/query-vector recall, Dify hybrid threshold, AST parent stitching, and DP chunk config.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from sag_api.api.v1 import dify as dify_api
from sag_api.core.bm25_tokenizer import (
    COMMON_STOPWORDS,
    english_stem,
    token_hash_bucket,
    tokenize_bm25_tokens,
)
from sag_api.core.config import settings
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.db.base import Base
from sag_api.db.models import (
    CanonicalBlock,
    Document,
    DocumentVersion,
    IngestionRun,
    KnowledgeGraphEdge,
    KnowledgeUnit,
    SearchUnit,
    Source,
    SourceProjectMapping,
    StageRun,
)
from sag_api.enums import DocumentStatus
from sag_api.sag.dto import RetrievedSection, SearchOutcome
from sag_api.sag.search_unit_store import SearchUnitHit, build_sparse_query_vector
from sag_api.schemas.dify import DifyRetrievalRequest, DifyRetrievalSetting
from sag_api.services import context_expansion_service as ces
from sag_api.services import propagation_engine as pe
from sag_api.services import retrieval_plan as rp
from sag_api.services import retrieval_service as rs
from sag_api.services import search_index_service as sis
from sag_api.services import search_unit_retrieval_service as surs
from sag_api.services.query_strategy_planner import plan_query

_PROJECT_ID = "proj-w2b"
_TENANT_ID = "tenant-w2b"
_PARTITION_ID = "part-w2b"
_SOURCE_ID = "src-w2b"
_CFG_ID = "cfg-w2b"


def _principal() -> VerifiedPrincipal:
    return VerifiedPrincipal(
        subject="user-w2b",
        organization_id=_TENANT_ID,
        issuer="https://issuer.test",
        key_id="k-w2b",
        token_id="tok-w2b",
        issued_at=1000,
        expires_at=9999999999,
        tenant_id=_TENANT_ID,
        allowed_project_ids=frozenset({_PROJECT_ID}),
        allowed_partition_ids=frozenset({_PARTITION_ID}),
    )


def _qdrant_point(version_id: str, unit_id: str, content: str, score: float) -> dict:
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return {
        "id": sis.generate_search_unit_point_id(f"search_units_{_PROJECT_ID}", unit_id),
        "score": score,
        "payload": {
            "search_unit_id": unit_id,
            "document_version_id": version_id,
            "project_id": _PROJECT_ID,
            "tenant_id": _TENANT_ID,
            "security_partition_id": _PARTITION_ID,
            "content_hash": digest,
            "content": content,
        },
    }


async def _seed_canonical_db(
    monkeypatch: pytest.MonkeyPatch,
    doc_specs: list[dict],
    *,
    kg_edges: list[dict] | None = None,
):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(surs, "SessionLocal", factory)
    now = datetime.now(UTC)

    async with factory() as session:
        src = Source(id=_SOURCE_ID, name="Wave2B KB", sag_source_config_id=_CFG_ID)
        session.add(src)
        await session.flush()
        session.add(
            SourceProjectMapping(
                id="map-w2b",
                source_id=_SOURCE_ID,
                organization_id=_TENANT_ID,
                project_id=_PROJECT_ID,
                state="CONFIRMED",
                mapping_version=1,
                confirmed_at=now,
                confirmed_by="admin",
                approval_ref="ref-w2b",
            )
        )
        for spec in doc_specs:
            doc_id = spec["document_id"]
            vid = spec["version_id"]
            session.add(
                Document(
                    id=doc_id,
                    source_id=_SOURCE_ID,
                    tenant_id=_TENANT_ID,
                    project_id=_PROJECT_ID,
                    filename=spec["filename"],
                    storage_path=f"/tmp/{spec['filename']}",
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
                    valid_from=spec.get("valid_from", now - timedelta(days=365)),
                    valid_to=spec.get("valid_to", datetime(9999, 12, 31, tzinfo=UTC)),
                    status="READY",
                    search_status="SEARCH_READY",
                    search_ready_at=now,
                    effective_from=spec.get("effective_from", now - timedelta(days=10)),
                    metadata_json={"security_partition_id": _PARTITION_ID},
                )
            )
            await session.flush()
            units = spec["units"]
            for ordinal, (unit_id, heading, content) in enumerate(units):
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
                        security_partition_id=_PARTITION_ID,
                        content_hash=digest,
                        token_count=max(1, len(content.split())),
                        page_from=1,
                        page_to=1,
                        section_path=heading,
                    )
                )
                if spec.get("with_ku"):
                    ent_list = list(spec.get("entities", ()))
                    session.add(
                        KnowledgeUnit(
                            id=f"ku-{unit_id}",
                            document_version_id=vid,
                            source_id=_SOURCE_ID,
                            project_id=_PROJECT_ID,
                            tenant_id=_TENANT_ID,
                            security_partition_id=_PARTITION_ID,
                            ordinal=ordinal,
                            text=content,
                            content_hash=digest,
                            input_checksum=digest,
                            checksum=digest,
                            is_current=True,
                            provenance_json={"section_path": heading, "block_from_id": blk_id, "block_to_id": blk_id},
                            features_json={"entities": ent_list},
                            entity_index_json=ent_list,
                            sparse_index_json=None,
                            valid_from=spec.get("valid_from", now - timedelta(days=365)),
                            valid_to=spec.get("valid_to", datetime(9999, 12, 31, tzinfo=UTC)),
                        )
                    )
            run = IngestionRun(
                id=f"run-{vid}",
                document_version_id=vid,
                tenant_id=_TENANT_ID,
                project_id=_PROJECT_ID,
                idempotency_key=f"idem-{vid}",
                payload_hash=f"ph-{vid}",
                status="COMPLETED",
                attempt_count=1,
                started_at=now,
            )
            session.add(run)
            await session.flush()
            checksum = "c" * 64
            session.add(
                StageRun(
                    id=f"sr-{vid}",
                    run_id=run.id,
                    stage="INDEX_SEARCH",
                    status="SUCCESS",
                    created_at=now,
                    metrics_json={
                        "manifest_verified": True,
                        "collection_name": f"search_units_{_PROJECT_ID}",
                        "search_unit_count": len(units),
                        "pg_count": len(units),
                        "qdrant_count": len(units),
                        "qdrant_indexed_count": len(units),
                        "manifest_checksum": checksum,
                        "qdrant_checksum": checksum,
                        "attempt_count": 1,
                    },
                )
            )
        if kg_edges:
            for edge_spec in kg_edges:
                session.add(
                    KnowledgeGraphEdge(
                        id=edge_spec["id"],
                        project_id=_PROJECT_ID,
                        source_unit_id=edge_spec["source_unit_id"],
                        target_unit_id=edge_spec["target_unit_id"],
                        edge_type=edge_spec["edge_type"],
                        weight=edge_spec.get("weight", 0.95),
                        calibrated_weight=edge_spec.get("weight", 0.95),
                    )
                )
        await session.commit()
    return engine, factory, src


# ---------------------------------------------------------------------------
# 1. RetrievalPlan Constraint Honesty, Configurable Top-K, & OPEN_DOCUMENT
# ---------------------------------------------------------------------------


def test_05b_001_zero_match_constraints_return_empty_honestly_and_support_opt_in_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sections = [
        RetrievedSection(
            chunk_id="c-2024",
            document_id="doc-1",
            document_name="report_2024.pdf",
            content="Budget summary for 2024.",
            score=0.92,
            effective_from=datetime(2024, 5, 1, tzinfo=UTC),
        ),
        RetrievedSection(
            chunk_id="c-2025",
            document_id="doc-2",
            document_name="report_2025.pdf",
            content="Budget summary for 2025.",
            score=0.88,
            effective_from=datetime(2025, 5, 1, tzinfo=UTC),
        ),
    ]
    plan = rp.build_retrieval_plan(
        "Show 2026 budget",
        constraints=(rp.FieldPredicate("document_name", "contains", "2026"),),
    )

    # Default: NEVER silently drop constraints and return wrong-year chunks!
    filtered, meta = rp.apply_plan_constraints_and_order(sections, plan)
    assert filtered == []
    assert meta["constraints_applied"] is True
    assert meta["constraints_fallback"] is False
    assert meta["constraint_miss"] is True
    assert meta["filtered_out"] == 2

    # Explicit opt-in fallback logs warning and flags degraded=True
    with caplog.at_level(logging.WARNING):
        fb_sections, fb_meta = rp.apply_plan_constraints_and_order(
            sections, plan, allow_constraint_fallback=True
        )
    assert len(fb_sections) == 2
    assert fb_meta["constraints_applied"] is True
    assert fb_meta["constraints_fallback"] is True
    assert fb_meta["degraded"] is True
    assert any("constraint" in rec.message.lower() for rec in caplog.records)


def test_dup33_retrieval_plan_honors_settings_search_top_k_and_preserves_api_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default settings.search_top_k (8) must be honored rather than hardcoded 5
    monkeypatch.setattr(settings, "search_top_k", 8)
    plan_default = plan_query("When must an evidence claim be rejected?").retrieval_plan
    assert plan_default.cardinality.effective_n == 8

    # Dynamically updating settings.search_top_k must take effect immediately
    monkeypatch.setattr(settings, "search_top_k", 11)
    plan_custom = rp.build_retrieval_plan("Explain token rotation policy")
    assert plan_custom.cardinality.effective_n == 11
    fact_plan = rp.build_retrieval_plan("What is the retention limit?", target_unit="FACT")
    assert fact_plan.cardinality.effective_n == 11

    # Explicit API top_k override still wins
    plan_override = rp.build_retrieval_plan("Explain token rotation policy", requested_top_k=3)
    assert plan_override.cardinality.effective_n == 3
    assert plan_override.cardinality.count_source == rp.CountSource.API


def test_ch14_open_document_allows_multi_chunk_reading_without_breaking_list_and_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "search_open_document_default_chunks", 6)
    open_plan = rp.build_retrieval_plan(
        "Tóm tắt toàn bộ tài liệu kiến trúc hệ thống",
        answer_shape="open_document",
    )
    assert open_plan.target == rp.TargetUnit.DOCUMENT
    assert open_plan.output == rp.OutputMode.OPEN
    assert open_plan.cardinality.effective_n == 6
    assert open_plan.per_document_limit is None or open_plan.per_document_limit >= 6

    # DOCUMENT_LIST and EXHAUSTIVE_COUNT keep distinct-doc grouping (per_document_limit == 1)
    list_plan = rp.build_retrieval_plan("Liệt kê tài liệu", answer_shape="document_list")
    count_plan = rp.build_retrieval_plan("Có bao nhiêu tài liệu?", answer_shape="exhaustive_count")
    assert list_plan.per_document_limit == 1
    assert count_plan.per_document_limit == 1


# ---------------------------------------------------------------------------
# 2. Legacy & Canonical Filter/Order BEFORE Truncation + Real has_more + Structured Supersession
# ---------------------------------------------------------------------------


def test_05b_009_is_superseded_section_ignores_prose_deprecated_markers_and_uses_structured_metadata() -> None:
    now = datetime(2026, 10, 1, tzinfo=UTC)
    active_migration_guide = RetrievedSection(
        chunk_id="c-api-guide",
        document_id="doc-api",
        document_name="API_v2_Migration_Guide.md",
        heading="[DEPRECATED] Legacy Endpoint Migration Notes",
        content='Endpoint /v1/orders has status: deprecated in OpenAPI 3.1; migrate clients to /v2/orders.',
        score=0.91,
        raw_dense_score=0.88,
        is_superseded=False,
        valid_to=datetime(9999, 12, 31, tzinfo=UTC),
    )
    assert rs._is_superseded_section(active_migration_guide, reference_time=now) is False

    # Structured is_superseded=True MUST be detected
    structured_flag = active_migration_guide.model_copy(update={"is_superseded": True})
    assert rs._is_superseded_section(structured_flag, reference_time=now) is True

    # Structured valid_to <= reference_time MUST be detected
    expired_doc = active_migration_guide.model_copy(
        update={"is_superseded": False, "valid_to": datetime(2026, 9, 1, tzinfo=UTC)}
    )
    assert rs._is_superseded_section(expired_doc, reference_time=now) is True


@pytest.mark.asyncio
async def test_05b_010_legacy_retrieval_filters_and_orders_before_truncation_and_reports_real_has_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 7 matching sections; target constrained doc is ranked #6 (index 5) by relevance!
    raw_sections = []
    for i in range(7):
        is_target = i == 5
        raw_sections.append(
            RetrievedSection(
                chunk_id=f"leg-{i}",
                document_id=f"doc-{i}",
                document_name="target_compliance_2026.pdf" if is_target else f"general_doc_{i}.md",
                heading=f"Policy Section {i}",
                content=f"Compliance encryption rotation rules details item {i}.",
                score=round(0.95 - 0.04 * i, 4),
                raw_dense_score=round(0.90 - 0.04 * i, 4),
                rank=i,
                source_id="src-1",
                source_config_id="cfg-1",
                effective_from=datetime(2026, 1 + i, 1, tzinfo=UTC),
            )
        )

    fake_engine = SimpleNamespace(
        supports_document_source_exclusions=False,
        search_many=AsyncMock(return_value=SearchOutcome(query="compliance encryption", sections=raw_sections, stats={})),
        grep_chunks=AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        rs,
        "_hidden_document_derivatives",
        AsyncMock(
            return_value=SimpleNamespace(
                source_ids=set(),
                source_config_ids=set(),
                source_keys=set(),
                event_keys=set(),
            )
        ),
    )
    src = SimpleNamespace(id="src-1", name="KB", sag_source_config_id="cfg-1")

    # 1. Constrained doc ranked #6 survives top_k=3 filtering!
    base_plan = plan_query("compliance encryption", requested_top_k=3)
    constrained_rp = rp.build_retrieval_plan(
        "compliance encryption",
        requested_top_k=3,
        constraints=(rp.FieldPredicate("document_name", "contains", "target_compliance_2026"),),
    )
    constrained_qsp = SimpleNamespace(
        retrieval_plan=constrained_rp,
        multi_hop_eligible=False,
    )
    out_constrained = await rs.retrieve_relevant_sections(
        fake_engine,
        [src],
        "compliance encryption",
        top_k=3,
        query_strategy_plan=constrained_qsp,
    )
    assert [s.chunk_id for s in out_constrained.sections] == ["leg-5"]
    assert out_constrained.stats["has_more"] is False

    # 2. Unconstrained top_k=3 with 7 relevant matches must report real has_more=True!
    out_paged = await rs.retrieve_relevant_sections(
        fake_engine,
        [src],
        "compliance encryption",
        top_k=3,
        query_strategy_plan=base_plan,
    )
    assert len(out_paged.sections) == 3
    assert out_paged.stats["has_more"] is True

    # 3. Non-relevance ordering (TIME_DESC) brings newest doc ranked #7 into top_k=3!
    time_desc_rp = rp.build_retrieval_plan(
        "compliance encryption",
        requested_top_k=3,
        order_mode="time_desc",
    )
    out_time = await rs.retrieve_relevant_sections(
        fake_engine,
        [src],
        "compliance encryption",
        top_k=3,
        query_strategy_plan=SimpleNamespace(retrieval_plan=time_desc_rp, multi_hop_eligible=False),
    )
    assert [s.chunk_id for s in out_time.sections] == ["leg-6", "leg-5", "leg-4"]
    assert out_time.stats["has_more"] is True


@pytest.mark.asyncio
async def test_v2_miss_01_canonical_retrieval_filters_ranked6_before_truncation_and_reports_real_has_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc_specs = []
    dense_points = []
    for i in range(7):
        is_target = i == 5
        vid = f"ver-c-{i}"
        uid = f"unit-c-{i}"
        fname = "target_security_2026.pdf" if is_target else f"other_spec_{i}.md"
        content = f"Enterprise security encryption key policy section {i} specification alpha{i}."
        doc_specs.append(
            {
                "document_id": f"doc-c-{i}",
                "version_id": vid,
                "filename": fname,
                "effective_from": datetime(2026, 1 + i, 1, tzinfo=UTC),
                "units": [(uid, f"Heading {i}", content)],
            }
        )
        dense_points.append(_qdrant_point(vid, uid, content, round(0.94 - 0.03 * i, 4)))

    db_engine, _factory, src = await _seed_canonical_db(monkeypatch, doc_specs)

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/points/count"):
            return httpx.Response(200, json={"result": {"count": len(dense_points)}})
        if request.url.path.endswith("/points/query/batch"):
            return httpx.Response(
                200,
                json={"result": [{"points": dense_points}, {"points": []}]},
            )
        raise AssertionError(f"Unexpected Qdrant request: {request.method} {request.url.path}")

    monkeypatch.setattr(surs, "capture_routing_decisions", AsyncMock(return_value={}))
    monkeypatch.setattr(surs, "_query_vector", AsyncMock(return_value=[1.0, 0.0]))
    try:
        async with httpx.AsyncClient(
            base_url="https://qdrant.invalid", transport=httpx.MockTransport(respond)
        ) as client:
            engine_mgr = SimpleNamespace(get_search_unit_qdrant_client=AsyncMock(return_value=client))

            # 1. Constrained doc ranked #6 survives top_k=3!
            qsp_base = plan_query("enterprise security encryption key policy", requested_top_k=3)
            constrained_rp = rp.build_retrieval_plan(
                "enterprise security encryption key policy",
                requested_top_k=3,
                constraints=(rp.FieldPredicate("document_name", "contains", "target_security_2026"),),
            )
            qsp_constrained = replace(qsp_base, retrieval_plan=constrained_rp)
            out_c = await surs.retrieve_search_unit_sections(
                engine_mgr,
                [src],
                "enterprise security encryption key policy",
                principal=_principal(),
                top_k=3,
                query_strategy_plan=qsp_constrained,
            )
            assert [s.chunk_id for s in out_c.sections] == ["unit-c-5"]
            assert out_c.stats["has_more"] is False

            # 2. Unconstrained top_k=3 with 7 matching docs reports real has_more=True!
            out_all = await surs.retrieve_search_unit_sections(
                engine_mgr,
                [src],
                "enterprise security encryption key policy",
                principal=_principal(),
                top_k=3,
            )
            assert len(out_all.sections) == 3
            assert out_all.stats["has_more"] is True

            # 3. Non-relevance ordering (TIME_DESC) surfaces newest docs ranked #7, #6, #5!
            time_rp = rp.build_retrieval_plan(
                "enterprise security encryption key policy",
                requested_top_k=3,
                order_mode="time_desc",
            )
            out_time = await surs.retrieve_search_unit_sections(
                engine_mgr,
                [src],
                "enterprise security encryption key policy",
                principal=_principal(),
                top_k=3,
                query_strategy_plan=replace(qsp_base, retrieval_plan=time_rp),
            )
            assert [s.chunk_id for s in out_time.sections] == ["unit-c-6", "unit-c-5", "unit-c-4"]
            assert out_time.stats["has_more"] is True

            # 4. Zero-match constraint returns [] honestly with constraint_miss=True & has_more=False
            miss_rp = rp.build_retrieval_plan(
                "enterprise security encryption key policy",
                requested_top_k=3,
                constraints=(rp.FieldPredicate("document_name", "contains", "does_not_exist_2099"),),
            )
            out_miss = await surs.retrieve_search_unit_sections(
                engine_mgr,
                [src],
                "enterprise security encryption key policy",
                principal=_principal(),
                top_k=3,
                query_strategy_plan=replace(qsp_base, retrieval_plan=miss_rp),
            )
            assert out_miss.sections == []
            assert out_miss.stats["plan_execution"]["constraint_miss"] is True
            assert out_miss.stats["plan_execution"]["constraints_fallback"] is False
            assert out_miss.stats["has_more"] is False
    finally:
        await db_engine.dispose()


# ---------------------------------------------------------------------------
# 3. Propagation V2 Cosine Calibration, Multi-Hop Admission, Conflicts & CH-14/15
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_s05a_001_seed_dense_floor_honors_ood_min_score_without_045_clamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "search_min_dense_score", 0.20)
    monkeypatch.setattr(settings, "search_propagation_ood_min_score", 0.22)
    monkeypatch.setattr(settings, "search_propagation_seed_dense_floor", None)
    monkeypatch.setattr(settings, "search_propagation_v2_enabled", True)

    doc_specs = [
        {
            "document_id": "doc-seed",
            "version_id": "ver-seed",
            "filename": "seed_arch.md",
            "with_ku": True,
            "entities": ("Project Helios", "Helios Gateway"),
            "units": [
                (
                    "unit-seed",
                    "Project Helios Overview",
                    "Project Helios uses Helios Gateway for cross-region traffic routing.",
                )
            ],
        },
        {
            "document_id": "doc-hop2",
            "version_id": "ver-hop2",
            "filename": "helios_failover.md",
            "with_ku": True,
            "entities": ("Helios Gateway", "Failover Runbook"),
            "units": [
                (
                    "unit-hop2",
                    "Helios Gateway Failover",
                    "Helios Gateway failover timeout is 45 seconds under quorum loss.",
                )
            ],
        },
    ]
    db_engine, _factory, src = await _seed_canonical_db(monkeypatch, doc_specs)
    seed_pt = _qdrant_point(
        "ver-seed",
        "unit-seed",
        doc_specs[0]["units"][0][2],
        0.35,  # Above 0.22 ood_min_score, BELOW old hardcoded 0.45 clamp!
    )

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/points/count"):
            return httpx.Response(200, json={"result": {"count": 2}})
        if request.url.path.endswith("/points/query/batch"):
            return httpx.Response(200, json={"result": [{"points": [seed_pt]}, {"points": []}]})
        raise AssertionError(f"Unexpected Qdrant request: {request.method} {request.url.path}")

    monkeypatch.setattr(surs, "capture_routing_decisions", AsyncMock(return_value={}))
    monkeypatch.setattr(surs, "_query_vector", AsyncMock(return_value=[1.0, 0.0]))
    try:
        async with httpx.AsyncClient(
            base_url="https://qdrant.invalid", transport=httpx.MockTransport(respond)
        ) as client:
            engine_mgr = SimpleNamespace(get_search_unit_qdrant_client=AsyncMock(return_value=client))
            out = await surs._retrieve_search_unit_sections(
                engine_mgr,
                [src],
                "What is the Project Helios failover timeout under quorum loss?",
                principal=_principal(),
                top_k=5,
                candidate_limit=10,
                deadline=asyncio.get_running_loop().time() + 10.0,
            )
        routing = out.stats["routing"]
        assert routing["multi_hop"]["graph_expansion_skip_reason"] != "seed_below_ood_floor"
        assert routing["multi_hop"]["graph_expansion_attempted"] is True
        assert "unit-hop2" in [s.chunk_id for s in out.sections]
    finally:
        await db_engine.dispose()


def test_ch10_multihop_doc3_at_078_top_passes_select_diverse_sections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "search_multihop_admission_ratio", 0.72)
    # 6 candidates (> limit+1 = 4) with limit=3 so the doc #3+ ratio branch is exercised!
    candidates = [
        RetrievedSection(
            chunk_id="d0-c0",
            document_id="d0",
            document_name="alpha.md",
            heading="Alpha",
            content="Primary hop-1 evidence about Helios Gateway architecture part zero.",
            score=1.00,
            rank=0,
        ),
        RetrievedSection(
            chunk_id="d0-c1",
            document_id="d0",
            document_name="alpha.md",
            heading="Alpha Details",
            content="Secondary paragraph inside alpha document about deployment topology.",
            score=0.88,
            rank=1,
        ),
        RetrievedSection(
            chunk_id="d1-c0",
            document_id="d1",
            document_name="beta.md",
            heading="Beta",
            content="Second distinct document covering beta network metrics and latency.",
            score=0.86,
            rank=2,
        ),
        RetrievedSection(
            chunk_id="d2-c0",
            document_id="d2",
            document_name="gamma_bridge.md",
            heading="Gamma Bridge",
            content="Propagated hop-2 bridge document answering failover timeout threshold.",
            score=0.78,  # 0.78 * top_doc_score: previously REJECTED by hardcoded 0.82 wall!
            rank=3,
            evidence_role="ENTITY_BRIDGE",
        ),
        RetrievedSection(
            chunk_id="d3-c0",
            document_id="d3",
            document_name="delta.md",
            heading="Delta",
            content="Lower ranked candidate delta with supplementary logging details.",
            score=0.60,
            rank=4,
        ),
        RetrievedSection(
            chunk_id="d4-c0",
            document_id="d4",
            document_name="epsilon.md",
            heading="Epsilon",
            content="Lowest ranked candidate epsilon unrelated operational note.",
            score=0.50,
            rank=5,
        ),
    ]
    selected, _ = rs.select_diverse_sections(
        "Helios Gateway failover timeout",
        candidates,
        limit=3,
        multi_hop=True,
    )
    selected_docs = {s.document_id for s in selected}
    assert "d2" in selected_docs, f"Propagated doc #3 at 0.78*top was rejected: {selected_docs}"


@pytest.mark.asyncio
async def test_s05a_012_contradicts_edge_propagates_on_anchor_free_query_when_seed_has_active_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc_specs = [
        {
            "document_id": "doc-pol-a",
            "version_id": "ver-pol-a",
            "filename": "leave_policy_hr.md",
            "with_ku": True,
            "units": [
                (
                    "unit-pol-a",
                    "Leave Policy HR",
                    "Employees receive twelve days of paid annual leave per calendar year.",
                )
            ],
        },
        {
            "document_id": "doc-pol-b",
            "version_id": "ver-pol-b",
            "filename": "leave_policy_ops.md",
            "with_ku": True,
            "units": [
                (
                    "unit-pol-b",
                    "Leave Policy Ops",
                    "Employees receive fifteen days of paid annual leave under operations addendum.",
                )
            ],
        },
    ]
    kg_edges = [
        {
            "id": "edge-conflict-1",
            "source_unit_id": "unit-pol-a",
            "target_unit_id": "unit-pol-b",
            "edge_type": "CONTRADICTS",
            "weight": 0.95,
        }
    ]
    db_engine, _factory, src = await _seed_canonical_db(monkeypatch, doc_specs, kg_edges=kg_edges)
    seed_pt = _qdrant_point("ver-pol-a", "unit-pol-a", doc_specs[0]["units"][0][2], 0.88)

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/points/count"):
            return httpx.Response(200, json={"result": {"count": 2}})
        if request.url.path.endswith("/points/query/batch"):
            return httpx.Response(200, json={"result": [{"points": [seed_pt]}, {"points": []}]})
        raise AssertionError(f"Unexpected Qdrant request: {request.method} {request.url.path}")

    monkeypatch.setattr(surs, "capture_routing_decisions", AsyncMock(return_value={}))
    monkeypatch.setattr(surs, "_query_vector", AsyncMock(return_value=[1.0, 0.0]))
    monkeypatch.setattr(
        surs,
        "load_active_conflict_unit_ids_for_scope",
        AsyncMock(return_value=frozenset({"unit-pol-a"})),
    )
    try:
        async with httpx.AsyncClient(
            base_url="https://qdrant.invalid", transport=httpx.MockTransport(respond)
        ) as client:
            engine_mgr = SimpleNamespace(get_search_unit_qdrant_client=AsyncMock(return_value=client))
            # Anchor-free query (no numbers, no quoted phrases, no ticket codes)
            out = await surs._retrieve_search_unit_sections(
                engine_mgr,
                [src],
                "annual leave policy for employees",
                principal=_principal(),
                top_k=5,
                candidate_limit=10,
                deadline=asyncio.get_running_loop().time() + 10.0,
            )
        returned_ids = [s.chunk_id for s in out.sections]
        assert "unit-pol-a" in returned_ids
        assert "unit-pol-b" in returned_ids, f"CONTRADICTS neighbor did not propagate: {returned_ids}"
    finally:
        await db_engine.dispose()


@pytest.mark.asyncio
async def test_s05a_013_catalog_backfill_sorts_by_real_filename_and_reports_degraded_on_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    doc_specs = [
        {
            "document_id": "doc-z",
            "version_id": "ver-z",
            "filename": "zebra_guide.md",
            "units": [("unit-z", "Zebra", "Zebra deployment document overview.")],
        },
        {
            "document_id": "doc-a",
            "version_id": "ver-a",
            "filename": "alpha_guide.md",
            "units": [("unit-a", "Alpha", "Alpha deployment document overview.")],
        },
        {
            "document_id": "doc-b",
            "version_id": "ver-b",
            "filename": "beta_guide.md",
            "units": [("unit-b", "Beta", "Beta deployment document overview.")],
        },
    ]
    db_engine, _factory, src = await _seed_canonical_db(monkeypatch, doc_specs)
    pt_z = _qdrant_point("ver-z", "unit-z", doc_specs[0]["units"][0][2], 0.90)

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/points/count"):
            return httpx.Response(200, json={"result": {"count": 3}})
        if request.url.path.endswith("/points/query/batch"):
            return httpx.Response(200, json={"result": [{"points": [pt_z]}, {"points": []}]})
        if "/points/" in request.url.path:
            # Simulate Qdrant exact-point read outage during catalog backfill
            return httpx.Response(503, json={"status": "unavailable"})
        raise AssertionError(f"Unexpected Qdrant request: {request.method} {request.url.path}")

    monkeypatch.setattr(surs, "capture_routing_decisions", AsyncMock(return_value={}))
    monkeypatch.setattr(surs, "_query_vector", AsyncMock(return_value=[1.0, 0.0]))
    try:
        qsp_catalog = plan_query(
            "list all documents",
            answer_shape="document_list",
            is_catalog_query=True,
        )
        async with httpx.AsyncClient(
            base_url="https://qdrant.invalid", transport=httpx.MockTransport(respond)
        ) as client:
            engine_mgr = SimpleNamespace(get_search_unit_qdrant_client=AsyncMock(return_value=client))
            with caplog.at_level(logging.WARNING):
                out = await surs._retrieve_search_unit_sections(
                    engine_mgr,
                    [src],
                    "list all documents",
                    principal=_principal(),
                    top_k=10,
                    query_strategy_plan=qsp_catalog,
                    candidate_limit=10,
                    deadline=asyncio.get_running_loop().time() + 10.0,
                )
        assert out.stats.get("catalog_backfill_degraded") is True
        assert out.stats.get("degraded") is True
        assert any("backfill" in rec.message.lower() for rec in caplog.records)
        # Verify _ReadyVersion exposes filename attribute directly
        assert hasattr(surs._ReadyVersion, "filename")
    finally:
        await db_engine.dispose()


def test_s05a_002_interleave_hit_lists_preserves_original_raw_score() -> None:
    primary = [SearchUnitHit(point_id="p-1", score=0.90, payload={"search_unit_id": "u-1"})]
    subquery = [SearchUnitHit(point_id="p-2", score=0.22, payload={"search_unit_id": "u-2"})]
    merged = surs._interleave_hit_lists([primary, subquery], limit=4)
    by_id = {h.point_id: h for h in merged}
    assert by_id["p-2"].raw_score == pytest.approx(0.22)
    assert by_id["p-1"].raw_score == pytest.approx(0.90)


@pytest.mark.asyncio
async def test_s05a_011_latency_fallback_does_not_fabricate_eff_dense_for_sparse_only_ood(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc_specs = [
        {
            "document_id": "doc-sparse-ood",
            "version_id": "ver-sparse-ood",
            "filename": "menu.md",
            "units": [
                (
                    "unit-sparse-ood",
                    "Cafeteria",
                    "Friday lunch menu serves roasted chicken and system soup.",
                )
            ],
        },
        {
            "document_id": "doc-dense-good",
            "version_id": "ver-dense-good",
            "filename": "auth.md",
            "units": [
                (
                    "unit-dense-good",
                    "Token Rotation",
                    "Rotate JWT signing keys every ninety days for API gateway security.",
                )
            ],
        },
    ]
    db_engine, _factory, src = await _seed_canonical_db(monkeypatch, doc_specs)
    dense_good = _qdrant_point("ver-dense-good", "unit-dense-good", doc_specs[1]["units"][0][2], 0.80)
    # Sparse-ONLY hit (NOT present in dense results!) that matches only 1 generic word "system"
    sparse_ood = _qdrant_point("ver-sparse-ood", "unit-sparse-ood", doc_specs[0]["units"][0][2], 4.2)

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/points/count"):
            return httpx.Response(200, json={"result": {"count": 2}})
        if request.url.path.endswith("/points/query/batch"):
            return httpx.Response(
                200,
                json={"result": [{"points": [dense_good]}, {"points": [sparse_ood]}]},
            )
        raise AssertionError(f"Unexpected Qdrant request: {request.method} {request.url.path}")

    monkeypatch.setattr(surs, "capture_routing_decisions", AsyncMock(return_value={}))
    monkeypatch.setattr(surs, "_query_vector", AsyncMock(return_value=[1.0, 0.0]))
    monkeypatch.setattr(settings, "search_rerank_min_remaining_seconds", 999.0)
    try:
        async with httpx.AsyncClient(
            base_url="https://qdrant.invalid", transport=httpx.MockTransport(respond)
        ) as client:
            engine_mgr = SimpleNamespace(get_search_unit_qdrant_client=AsyncMock(return_value=client))
            out = await surs._retrieve_search_unit_sections(
                engine_mgr,
                [src],
                "JWT signing key rotation schedule for system gateway",
                principal=_principal(),
                top_k=5,
                candidate_limit=8,
                deadline=asyncio.get_running_loop().time() + 10.0,
            )
        kept = [s.chunk_id for s in out.sections]
        assert kept == ["unit-dense-good"], f"Sparse-only OOD hit bypassed min_dense via fabricated eff_dense: {kept}"
    finally:
        await db_engine.dispose()


def test_dup16_dup17_dup22_propagation_entity_acronyms_unicode_artifacts_and_hangul() -> None:
    # DUP-16: Uppercase technical acronyms (2-3 chars) & 4-char entities preserved as bridge entities
    for acr in ("AI", "IT", "AWS", "SQL", "JWT", "API"):
        assert pe._is_valid_bridge_entity(acr.lower(), raw_ent=acr) is True, f"Acronym {acr} rejected"
    for name in ("Jira", "Auth", "Minh", "Redis", "Kafka"):
        assert pe._is_valid_bridge_entity(name.lower(), raw_ent=name) is True, f"Entity {name} rejected"
    # Lowercase stopwords 'ai'/'it' are still rejected when not uppercase acronyms
    assert pe._is_valid_bridge_entity("ai", raw_ent="ai") is False
    assert pe._is_valid_bridge_entity("it", raw_ent="it") is False

    # DUP-17: Unicode Vietnamese legal codes and multi-segment ISO codes match _ARTIFACT_LIKE_RE
    for code in ("QĐ 123", "NĐ 100", "ISO-27001-2022"):
        assert pe._ARTIFACT_LIKE_RE.match(code) is not None, f"Artifact code {code!r} failed _ARTIFACT_LIKE_RE"

    # DUP-22: Korean Hangul is NOT in continuous unspaced script regex
    assert pe._CONTINUOUS_SCRIPT_RE.search("한국어") is None
    assert surs._is_cjk_or_continuous_entity("한국어") is False


# ---------------------------------------------------------------------------
# 4. BM25 Tokenizer, Sparse Query Vector, & Dify Score Threshold
# ---------------------------------------------------------------------------


def test_s12a_001_004_005_bm25_acronyms_vietnamese_compounds_proper_boost_and_stemming() -> None:
    # S12A-001: All-caps acronyms AI, IT, US preserved BEFORE stopword filtering
    acr_res = tokenize_bm25_tokens("AI and IT policies in US offices")
    assert "ai" in acr_res.tokens
    assert "it" in acr_res.tokens
    assert "us" in acr_res.tokens
    # Lowercase stopwords still filtered when content tokens exist
    lower_res = tokenize_bm25_tokens("ai là người dùng it trong báo cáo")
    assert "ai" not in lower_res.tokens
    assert "it" not in lower_res.tokens

    # Productive Vietnamese compound syllables removed from COMMON_STOPWORDS
    for syl in ("ra", "vào", "chỉ", "sao", "từ", "lên", "xuống", "bao", "thế"):
        assert syl not in COMMON_STOPWORDS
    in_res = tokenize_bm25_tokens("dữ liệu đầu vào")
    out_res = tokenize_bm25_tokens("dữ liệu đầu ra")
    assert in_res.tokens != out_res.tokens
    assert "vào" in in_res.tokens
    assert "ra" in out_res.tokens

    # S12A-005: Sentence-initial acronyms & proper brands appear in proper_tokens
    res_ai = tokenize_bm25_tokens("AI architecture uses Qdrant storage")
    assert "ai" in res_ai.proper_tokens
    assert "qdrant" in res_ai.proper_tokens
    res_qdrant = tokenize_bm25_tokens("Qdrant vector search indexing")
    assert "qdrant" in res_qdrant.proper_tokens
    res_camel = tokenize_bm25_tokens("FastAPI gateway metrics")
    assert "fastapi" in res_camel.proper_tokens

    # S12A-004: Silent-e stem alignment across index and query
    assert english_stem("updating") == english_stem("update") == english_stem("updated") == english_stem("updates")
    assert english_stem("configuring") == english_stem("configure") == english_stem("configured")
    assert english_stem("configurations") == "configuration"


def test_s11_006_sparse_query_vector_does_not_crush_technical_domain_nouns() -> None:
    query = "Please explain HTTP response state reference information handling in gateway service"
    vec = build_sparse_query_vector(query)
    weight_by_bucket = dict(zip(vec["indices"], vec["values"], strict=True))
    for noun in ("state", "response", "reference", "information"):
        w = weight_by_bucket[token_hash_bucket(noun)]
        assert w >= 1.0, f"Technical noun {noun!r} was crushed to weight={w}"
    # True framing filler verbs still down-weighted on long queries
    assert weight_by_bucket[token_hash_bucket("please")] <= 0.25
    assert weight_by_bucket[token_hash_bucket("explain")] <= 0.25


@pytest.mark.asyncio
async def test_12b_007_dify_keeps_high_rrf_bm25_exact_hit_and_drops_genuinely_weak_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = SimpleNamespace(id="source-dify", name="Ops KB", sag_source_config_id="cfg-dify")
    monkeypatch.setattr(dify_api, "get_authorized_source", AsyncMock(return_value=source))
    monkeypatch.setattr(dify_api, "versioned_source_ids", AsyncMock(return_value={"source-dify"}))

    bm25_exact_hit = RetrievedSection(
        chunk_id="c-bm25-ticket",
        search_unit_id="c-bm25-ticket",
        document_id="doc-ticket",
        heading="Incident INC-9821",
        content="Ticket INC-9821 root cause was TLS cert expiry.",
        score=0.86,
        raw_dense_score=0.22,
        source_id="source-dify",
    )
    truly_weak_hit = RetrievedSection(
        chunk_id="c-low",
        search_unit_id="c-low",
        document_id="doc-low",
        heading="Low",
        content="Tangential mention.",
        score=0.30,
        raw_dense_score=0.20,
        source_id="source-dify",
    )
    monkeypatch.setattr(
        surs,
        "retrieve_search_unit_sections",
        AsyncMock(return_value=SearchOutcome(query="INC-9821", sections=[bm25_exact_hit, truly_weak_hit], stats={})),
    )

    req = DifyRetrievalRequest(
        knowledge_id="source-dify",
        query="INC-9821",
        retrieval_setting=DifyRetrievalSetting(top_k=5, score_threshold=0.50),
    )
    resp = await dify_api.retrieval(
        body=req,
        _authorized=None,
        principal=_principal(),
        session=SimpleNamespace(),
        engine_manager=SimpleNamespace(),
    )
    assert [r.metadata["chunk_id"] for r in resp.records] == ["c-bm25-ticket"]
    assert resp.records[0].score == pytest.approx(0.86)


# ---------------------------------------------------------------------------
# 5. Context Expansion AST Parent Stitching & Search Index DP Config
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_s06_009_stitch_parent_headers_never_grafts_sibling_clause_penalty_onto_clause4(
    tmp_path,
) -> None:
    db_path = tmp_path / "w2b_stitch.sqlite"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async with factory() as session:
        session.add(Source(id="src-law", name="Law KB", sag_source_config_id="cfg-law"))
        session.add(
            Document(
                id="doc-law",
                source_id="src-law",
                filename="Nghi_dinh_12.md",
                storage_path="/tmp/nd12.md",
                status=DocumentStatus.READY,
                is_active=True,
                tenant_id="t1",
                project_id="p1",
            )
        )
        session.add(
            DocumentVersion(
                id="ver-law",
                document_id="doc-law",
                version_no=1,
                file_hash="h-law",
                status="READY",
                search_status="SEARCH_READY",
                search_ready_at=datetime.now(UTC),
            )
        )
        blocks = [
            CanonicalBlock(
                id="b-art12",
                document_version_id="ver-law",
                ordinal=0,
                block_type="heading",
                page_from=2,
                page_to=2,
                section_path="Điều 12",
                source_anchor="p2:b0",
                normalized_text="Điều 12. Xử phạt các hành vi vi phạm quy định an toàn giao thông",
                content_hash="h0",
            ),
            CanonicalBlock(
                id="b-clause3",
                document_version_id="ver-law",
                ordinal=1,
                block_type="paragraph",
                page_from=2,
                page_to=2,
                section_path="Điều 12",
                source_anchor="p2:b1",
                normalized_text="3. Phạt tiền từ 2.000.000 đồng đến 5.000.000 đồng đối với hành vi A.",
                content_hash="h1",
            ),
            CanonicalBlock(
                id="b-clause4",
                document_version_id="ver-law",
                ordinal=2,
                block_type="paragraph",
                page_from=2,
                page_to=2,
                section_path="Điều 12",
                source_anchor="p2:b2",
                normalized_text="4. Phạt tiền từ 10.000.000 đồng đến 20.000.000 đồng đối với hành vi B:",
                content_hash="h2",
            ),
            CanonicalBlock(
                id="b-clause4-a",
                document_version_id="ver-law",
                ordinal=3,
                block_type="paragraph",
                page_from=2,
                page_to=2,
                section_path="Điều 12",
                source_anchor="p2:b3",
                normalized_text="a) Không chấp hành hiệu lệnh kiểm tra tải trọng;",
                content_hash="h3",
            ),
            CanonicalBlock(
                id="b-clause5",
                document_version_id="ver-law",
                ordinal=4,
                block_type="paragraph",
                page_from=2,
                page_to=2,
                section_path="Điều 12",
                source_anchor="p2:b4",
                normalized_text="5. Phạt tiền từ 30.000.000 đồng đến 40.000.000 đồng đối với hành vi C.",
                content_hash="h4",
            ),
        ]
        session.add_all(blocks)
        session.add_all(
            [
                SearchUnit(
                    id="su-c4",
                    document_version_id="ver-law",
                    block_from_id="b-clause4",
                    block_to_id="b-clause4",
                    page_from=2,
                    page_to=2,
                    section_path="Điều 12",
                    text_snapshot=blocks[2].normalized_text,
                    token_count=20,
                    content_hash="uh2",
                    security_partition_id="p1",
                ),
                SearchUnit(
                    id="su-c4a",
                    document_version_id="ver-law",
                    block_from_id="b-clause4-a",
                    block_to_id="b-clause4-a",
                    page_from=2,
                    page_to=2,
                    section_path="Điều 12",
                    text_snapshot=blocks[3].normalized_text,
                    token_count=15,
                    content_hash="uh3",
                    security_partition_id="p1",
                ),
                SearchUnit(
                    id="su-c5",
                    document_version_id="ver-law",
                    block_from_id="b-clause5",
                    block_to_id="b-clause5",
                    page_from=2,
                    page_to=2,
                    section_path="Điều 12",
                    text_snapshot=blocks[4].normalized_text,
                    token_count=20,
                    content_hash="uh4",
                    security_partition_id="p1",
                ),
            ]
        )
        await session.commit()

    try:
        sec_c4 = RetrievedSection(
            chunk_id="su-c4",
            search_unit_id="su-c4",
            block_from_id="b-clause4",
            block_to_id="b-clause4",
            section_path="Điều 12",
            heading="Điều 12",
            content="4. Phạt tiền từ 10.000.000 đồng đến 20.000.000 đồng đối với hành vi B:",
            source_id="src-law",
            source_config_id="cfg-law",
            document_id="doc-law",
            document_version_id="ver-law",
            document_name="Nghi_dinh_12.md",
            page_from=2,
            page_to=2,
            anchor="p2:b2",
            canonical_evidence_verified=True,
        )
        sec_c4a = sec_c4.model_copy(
            update={
                "chunk_id": "su-c4a",
                "search_unit_id": "su-c4a",
                "block_from_id": "b-clause4-a",
                "block_to_id": "b-clause4-a",
                "content": "a) Không chấp hành hiệu lệnh kiểm tra tải trọng;",
                "anchor": "p2:b3",
            }
        )
        sec_c5 = sec_c4.model_copy(
            update={
                "chunk_id": "su-c5",
                "search_unit_id": "su-c5",
                "block_from_id": "b-clause5",
                "block_to_id": "b-clause5",
                "content": "5. Phạt tiền từ 30.000.000 đồng đến 40.000.000 đồng đối với hành vi C.",
                "anchor": "p2:b4",
            }
        )
        async with factory() as session:
            stitched = await ces.stitch_parent_headers(
                session,
                [sec_c4, sec_c4a, sec_c5],
                authorized_source_ids={"src-law"},
            )
        # Clause 4 gets Điều 12 header, NEVER sibling Clause 3's 2-5M penalty!
        assert "Điều 12." in stitched[0].content
        assert "2.000.000" not in stitched[0].content
        assert "10.000.000" in stitched[0].content

        # Nested sub-item a) under Clause 4 DOES get BOTH Điều 12 AND Clause 4's colon lead-in (and NOT Clause 3)!
        assert "Điều 12." in stitched[1].content
        assert "10.000.000" in stitched[1].content
        assert "2.000.000" not in stitched[1].content

        # Clause 5 (following colon-terminated Clause 4!) gets ONLY Điều 12, NEVER Clause 4's 10-20M penalty!
        assert "Điều 12." in stitched[2].content
        assert "10.000.000" not in stitched[2].content
        assert "30.000.000" in stitched[2].content
    finally:
        await engine.dispose()


def test_s06_014_search_index_dp_honors_configurable_chunk_max_tokens_and_cosine_floors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. build_search_units_from_blocks honors settings.document_chunk_max_tokens instead of hardcoded 512
    monkeypatch.setattr(settings, "document_chunk_max_tokens", 1200)
    b1 = CanonicalBlock(
        id="dp-b1",
        document_version_id="ver-dp",
        ordinal=0,
        block_type="paragraph",
        page_from=1,
        page_to=1,
        section_path="Sec",
        source_anchor="p1:b0",
        normalized_text=" ".join(["alpha"] * 350),
        content_hash="h1",
    )
    b2 = CanonicalBlock(
        id="dp-b2",
        document_version_id="ver-dp",
        ordinal=1,
        block_type="paragraph",
        page_from=1,
        page_to=1,
        section_path="Sec",
        source_anchor="p1:b1",
        normalized_text=" ".join(["beta"] * 350),
        content_hash="h2",
    )
    # Without block_vectors, 350 + 350 = 700 tokens (> old hardcoded 512, <= 1200) must stay in 1 unit!
    units = sis.build_search_units_from_blocks(
        [b1, b2],
        document_version_id="ver-dp",
        security_partition_id="part-1",
    )
    assert len(units) == 1

    # 2. _segment_section_body_blocks_dp honors settings.search_dp_tau and settings.search_dp_min_adj
    # Two vectors with cosine = 0.56 (below hardcoded tau=0.62, above configured tau=0.50 & min_adj=0.45)
    v1 = [1.0, 0.0]
    v2 = [0.56, (1.0 - 0.56**2) ** 0.5]
    body_b1 = SimpleNamespace(id="v-b1")
    body_b2 = SimpleNamespace(id="v-b2")

    monkeypatch.setattr(settings, "search_dp_tau", 0.62)
    monkeypatch.setattr(settings, "search_dp_min_adj", 0.52)
    cuts_strict = sis._segment_section_body_blocks_dp(
        [body_b1, body_b2],
        [80, 80],
        block_vectors={"v-b1": v1, "v-b2": v2},
        lead_heading_tokens=0,
        max_tokens_per_unit=512,
    )
    assert cuts_strict == [(0, 1), (1, 2)]

    monkeypatch.setattr(settings, "search_dp_tau", 0.48)
    monkeypatch.setattr(settings, "search_dp_min_adj", 0.45)
    cuts_tuned = sis._segment_section_body_blocks_dp(
        [body_b1, body_b2],
        [80, 80],
        block_vectors={"v-b1": v1, "v-b2": v2},
        lead_heading_tokens=0,
        max_tokens_per_unit=512,
    )
    assert cuts_tuned == [(0, 2)]
