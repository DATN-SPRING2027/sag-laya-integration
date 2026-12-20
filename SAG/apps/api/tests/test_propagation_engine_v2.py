"""TDD test suite for Multi-Data Propagation Engine v2 & Latency Overhaul."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from sag_api.generation.prompt import _format_context
from sag_api.sag.dto import RetrievedSection
from sag_api.services.knowledge_service import extract_e0_e1
from sag_api.services.propagation_engine import (
    PropagationKU,
    TypedEdgeRecord,
    assess_coverage_gap,
    build_scope_propagation_graph,
    fuse_propagated_channels,
    resolve_negative_authority_propagation,
    run_bm25_residual_propagation,
    run_directed_typed_propagation,
    run_soft_bipartite_propagation,
)
from sag_api.services.unit_supersession_overlay import (
    SupersededUnitInfo,
    resolve_transitive_winner,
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
    partition: str = "part-a",
    authority_tier: int = 4,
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
    )


def test_extract_e0_e1_unconditionally_anchors_section_path_and_strips_parens() -> None:
    """Title/section anchors like 'Lupita Nyong'o' or 'Extraction (phim)' must enter entities even without exact body match."""
    blk_lupita = SimpleNamespace(
        id="blk-1",
        ordinal=1,
        block_type="paragraph",
        section_path="Lupita Nyong'o",
        source_anchor="p1:b1",
        normalized_text="Lupita Amondi Nyong'o (sinh ngày 1 tháng 3 năm 1983) là một nữ diễn viên người Kenya-Mexico.",
    )
    _, feat_lupita = extract_e0_e1(blk_lupita)
    ents_lower = {e.lower() for e in feat_lupita["entities"]}
    assert "lupita nyong'o" in ents_lower

    blk_movie = SimpleNamespace(
        id="blk-2",
        ordinal=1,
        block_type="paragraph",
        section_path="Extraction (phim)",
        source_anchor="p1:b1",
        normalized_text="Bộ phim hành động năm 2015 do Steven C. Miller đạo diễn có sự tham gia của Dan Bilzerian.",
    )
    _, feat_movie = extract_e0_e1(blk_movie)
    ents_movie = {e.lower() for e in feat_movie["entities"]}
    assert "extraction" in ents_movie
    assert "extraction (phim)" in ents_movie


def test_soft_bipartite_and_flow_solve_real_low_cosine_alias_hops_without_same_doc_trap() -> None:
    """Reproduces vn_hotpot_017 (Dan Bilzerian) and vn_hotpot_020 (Lupita Nyong'o) under heavy same-doc load."""
    kus: list[PropagationKU] = [
        # Seed doc 1: Extraction (phim) + 16 same-doc filler siblings to simulate Same-Document Trap
        _ku(
            "ku-ext-0",
            "v-ext",
            "d-ext",
            0,
            "Extraction là bộ phim hành động Mỹ năm 2015 có sự tham gia của Kellan Lutz, Bruce Willis và Dan Bilzerian.",
            section_path="Extraction (phim)",
            entities=("Extraction", "Kellan Lutz", "Bruce Willis", "Dan Bilzerian", "Mỹ"),
        ),
    ]
    for i in range(1, 17):
        kus.append(
            _ku(
                f"ku-ext-{i}",
                "v-ext",
                "d-ext",
                i,
                f"Đoạn mô tả cảnh phim hành động Extraction thứ {i} của Bruce Willis tại Mỹ.",
                section_path="Extraction (phim)",
                entities=("Extraction", "Bruce Willis", "Mỹ"),
            )
        )
    # Target Hop-2 doc: Dan Bilzerian (body uses middle name 'Dan Brandon Bilzerian')
    kus.append(
        _ku(
            "ku-dan-0",
            "v-dan",
            "d-dan",
            0,
            "Dan Brandon Bilzerian (sinh ngày 7 tháng 12 năm 1980) là một tay chơi bài poker chuyên nghiệp người Mỹ.",
            section_path="Dan Bilzerian",
            entities=("Dan Brandon Bilzerian", "Mỹ"),
        )
    )
    # Seed doc 2: Lupita Amondi Nyong'o -> Hop-2: Star Wars VII mentioning Lupita Nyong'o
    kus.append(
        _ku(
            "ku-lup-0",
            "v-lup",
            "d-lup",
            0,
            "Lupita Amondi Nyong'o là nữ diễn viên Kenya-Mexico tốt nghiệp Cao đẳng Hampshire.",
            section_path="Lupita Nyong'o",
            entities=("Lupita Amondi Nyong'o", "Cao đẳng Hampshire", "Kenya-Mexico"),
        )
    )
    kus.append(
        _ku(
            "ku-sw-0",
            "v-sw",
            "d-sw",
            0,
            "Thần Lực Thức Tỉnh là phim Star Wars năm 2015 với Harrison Ford, Daisy Ridley và Lupita Nyong'o.",
            section_path="Star Wars: Thần Lực Thức Tỉnh",
            entities=("Star Wars", "Thần Lực Thức Tỉnh", "Harrison Ford", "Lupita Nyong'o"),
        )
    )
    # Distractor docs sharing generic entity 'Mỹ' (hub)
    for j in range(10):
        kus.append(
            _ku(
                f"ku-dist-{j}",
                f"v-dist-{j}",
                f"d-dist-{j}",
                0,
                f"Tài liệu nhiễu số {j} nói về điện ảnh và lịch sử tại Mỹ năm 2015.",
                section_path=f"Distractor {j}",
                entities=("Mỹ", "2015"),
            )
        )

    graph = build_scope_propagation_graph(kus)

    # Case 1: Extraction -> Dan Bilzerian (must NEVER return same-doc ku-ext-1..16!)
    cands_17 = run_soft_bipartite_propagation(
        graph,
        seed_ku_ids=["ku-ext-0"],
        seed_version_ids={"v-ext"},
        query='Ai là cầu thủ poker chuyên nghiệp người Mỹ cũng đóng vai trong bộ phim năm 2015 "Extraction"?',
        allowed_partitions={"part-a"},
        limit=5,
    )
    assert cands_17, "Expected cross-doc candidate for Dan Bilzerian"
    assert all(c.document_version_id != "v-ext" for c in cands_17)
    assert cands_17[0].document_version_id == "v-dan"
    assert cands_17[0].propagation_trace

    # Case 2: Lupita Amondi Nyong'o -> Star Wars VII
    cands_20 = run_soft_bipartite_propagation(
        graph,
        seed_ku_ids=["ku-lup-0"],
        seed_version_ids={"v-lup"},
        query="Nữ diễn viên người Kenya-Mexico, tốt nghiệp từ trường Hampshire College đóng vai chính trong phim nào năm 2015?",
        allowed_partitions={"part-a"},
        limit=5,
    )
    assert cands_20
    assert cands_20[0].document_version_id == "v-sw"


def test_bm25_residual_solves_broken_entity_bridge_and_blocks_ood_unanswerable() -> None:
    """Reproduces vn_hotpot_008 (missing entity bridge solved by uncovered query terms) and OOD abstention guard."""
    kus = [
        _ku(
            "ku-arc-0",
            "v-arc",
            "d-arc",
            0,
            "Mùa đầu tiên của The Amazing Race Canada là chương trình truyền hình thực tế 9 đội đua quanh Canada.",
            section_path="Cuộc đua kỳ thú Canada 1",
            entities=("The Amazing Race Canada", "Canada"),
        ),
        _ku(
            "ku-corv-0",
            "v-corv",
            "d-corv",
            0,
            "Chevrolet Corvette (C7) là chiếc xe thể thao bắt đầu bán ra thị trường năm 2014 với tên gọi Stingray.",
            section_path="Chevrolet Corvette (C7)",
            entities=("Chevrolet Corvette", "Stingray"),
        ),
        _ku(
            "ku-other-0",
            "v-other",
            "d-other",
            0,
            "Quy trình nghỉ phép năm và chính sách bảo hiểm xã hội doanh nghiệp.",
            section_path="Chính sách HR",
            entities=("Chính sách HR",),
        ),
    ]
    graph = build_scope_propagation_graph(kus)
    q_008 = "Tên gọi đã được đổi tên vào năm 2014, chiếc xe nào là giải thưởng dành cho người chiến thắng trong mùa đầu tiên của cuộc thi The Amazing Race Canada?"
    gap = assess_coverage_gap(
        query=q_008,
        seed_texts=[kus[0].text_for_sparse],
        distinct_seed_docs=1,
        requested_limit=5,
        bm25_index=graph.bm25_index,
    )
    assert gap.should_propagate is True
    assert gap.uncovered_idf_ratio >= 0.28

    cands = run_bm25_residual_propagation(
        graph,
        seed_ku_ids=["ku-arc-0"],
        seed_version_ids={"v-arc"},
        query=q_008,
        uncovered_terms=gap.uncovered_terms,
        allowed_partitions={"part-a"},
        ood_min_score=0.22,
        limit=5,
    )
    assert cands and cands[0].document_version_id == "v-corv"
    assert cands[0].evidence_role == "RESIDUAL_BRIDGE"

    # Unanswerable / completely off-topic query must yield ZERO residual candidates!
    q_ood = "Công thức nấu phở bò Hà Nội truyền thống dùng mấy loại thảo mộc?"
    gap_ood = assess_coverage_gap(
        query=q_ood,
        seed_texts=[kus[2].text_for_sparse],
        distinct_seed_docs=1,
        requested_limit=5,
        bm25_index=graph.bm25_index,
    )
    cands_ood = run_bm25_residual_propagation(
        graph,
        seed_ku_ids=["ku-other-0"],
        seed_version_ids={"v-other"},
        query=q_ood,
        uncovered_terms=gap_ood.uncovered_terms,
        allowed_partitions={"part-a"},
        ood_min_score=0.22,
        limit=5,
    )
    assert cands_ood == []


def test_directed_typed_graph_enforces_inline_acl_temporal_and_direction() -> None:
    """Tầng 0 invariants: NEVER traverse through forbidden partition (no indirect ACL leak), respect as_of and edge direction."""
    t0 = datetime(2026, 9, 1, tzinfo=UTC)
    t_future = datetime(2026, 11, 1, tzinfo=UTC)
    t_end = datetime(9999, 12, 31, tzinfo=UTC)

    kus = [
        _ku("ku-a", "v-a", "d-a", 0, "Task NVDMG-25 bị chặn", partition="part-public"),
        _ku("ku-secret", "v-sec", "d-sec", 0, "Báo cáo nội bộ mật", partition="part-secret"),
        _ku("ku-c", "v-c", "d-c", 0, "Tài liệu UAT phía sau nút mật", partition="part-public"),
        _ku("ku-d", "v-d", "d-d", 0, "Bước UAT công khai bị chặn trực tiếp", partition="part-public"),
        _ku("ku-fut", "v-fut", "d-fut", 0, "Thay đổi chỉ hiệu lực tháng 11", partition="part-public"),
    ]
    typed_edges = [
        # Indirect ACL side-channel attempt: A (public) -> Secret (forbidden) -> C (public)
        TypedEdgeRecord("ku-a", "ku-secret", "BLOCKS", 1.0, t0, t_end, t0),
        TypedEdgeRecord("ku-secret", "ku-c", "BLOCKS", 1.0, t0, t_end, t0),
        # Legitimate directed edge: A -> D
        TypedEdgeRecord("ku-a", "ku-d", "BLOCKS", 0.95, t0, t_end, t0),
        # Future edge not yet valid at as_of = 2026-10-01
        TypedEdgeRecord("ku-a", "ku-fut", "BLOCKS", 1.0, t_future, t_end, t_future),
    ]
    graph = build_scope_propagation_graph(kus, typed_edges=typed_edges)
    as_of = datetime(2026, 10, 1, tzinfo=UTC)

    # Forward impact from A under allowed_partitions={"part-public"}
    fwd = run_directed_typed_propagation(
        graph,
        seed_ku_ids=["ku-a"],
        seed_version_ids={"v-a"},
        allowed_edge_types={"BLOCKS"},
        allowed_partitions={"part-public"},
        as_of=as_of,
        direction="out",
        max_hops=3,
    )
    found_ids = {c.ku_id for c in fwd}
    assert found_ids == {"ku-d"}, f"Must block secret hop (ku-c) and future hop (ku-fut), got {found_ids}"

    # Directionality check: starting from D going 'out' must NOT reverse-traverse BLOCKS back to A
    rev = run_directed_typed_propagation(
        graph,
        seed_ku_ids=["ku-d"],
        seed_version_ids={"v-d"},
        allowed_edge_types={"BLOCKS"},
        allowed_partitions={"part-public"},
        as_of=as_of,
        direction="out",
        max_hops=2,
    )
    assert rev == []


def test_negative_authority_propagation_resolves_transitive_winner_and_cycles() -> None:
    """Mode 3: v1 <- v2 <- v3 resolves winner=v3, promotes winner actively, and survives cycles safely."""
    now = datetime.now(UTC)
    sup_map = {
        "u1": SupersededUnitInfo("u1", "u2", "v2", "d2", now - timedelta(days=5), "res-1"),
        "u2": SupersededUnitInfo("u2", "u3", "v3", "d3", now - timedelta(days=1), "res-2"),
        # Deliberate cycle guard: c1 <-> c2
        "c1": SupersededUnitInfo("c1", "c2", "vc2", "dc2", now, "res-c1"),
        "c2": SupersededUnitInfo("c2", "c1", "vc1", "dc1", now, "res-c2"),
    }
    w1 = resolve_transitive_winner("u1", sup_map)
    assert w1 is not None and w1.winner_unit_id == "u3"

    wc = resolve_transitive_winner("c1", sup_map)
    assert wc is not None  # terminates safely without infinite loop

    sec_loser = RetrievedSection(
        chunk_id="u1",
        search_unit_id="u1",
        document_version_id="v1",
        document_id="d1",
        heading="DB Spec v1 Legacy",
        content="Old rule",
        score=0.90,
        authority_tier=2,
    )
    res_curr = resolve_negative_authority_propagation(
        [sec_loser],
        superseded_units=sup_map,
        temporal_mode="current_effective",
    )
    assert "u3" in res_curr.promote_winner_unit_ids
    assert res_curr.suppressed_unit_ids == {"u1"}

    res_hist = resolve_negative_authority_propagation(
        [sec_loser],
        superseded_units=sup_map,
        temporal_mode="change_lineage",
    )
    assert res_hist.suppressed_unit_ids == set()
    assert "u3" in res_hist.promote_winner_unit_ids


def test_retrieved_section_and_prompt_preserve_citations_with_role_metadata() -> None:
    sec = RetrievedSection.from_section(
        {
            "chunk_id": "u-win",
            "heading": "DOC-NVLEV-DB-002",
            "content": "Cho phép hoàn trả 0.5 ngày.",
            "score": 0.92,
            "evidence_role": "AUTHORITY_OVERRIDE",
            "propagation_trace": ["SUPERSEDED_BY: DOC-NVLEV-DB-001-LEGACY -> DOC-NVLEV-DB-002"],
        }
    )
    assert sec.evidence_role == "AUTHORITY_OVERRIDE"
    assert sec.propagation_trace == ("SUPERSEDED_BY: DOC-NVLEV-DB-001-LEGACY -> DOC-NVLEV-DB-002",)
    ctx = _format_context([sec])
    assert ctx.startswith("[1] DOC-NVLEV-DB-002 (Thay thế bản cũ)")
    assert "[Role:" not in ctx
    assert "Cho phép hoàn trả 0.5 ngày." in ctx



def test_soft_alias_bridges_middle_name_even_without_heading_anchor() -> None:
    """Even with empty section_path, deterministic Soft-Alias links 'Dan Bilzerian' <-> 'Dan Brandon Bilzerian'."""
    kus = [
        _ku(
            "ku-ext-0",
            "v-ext",
            "d-ext",
            0,
            "Extraction là phim hành động năm 2015 với Dan Bilzerian.",
            section_path="",
            entities=("Extraction", "Dan Bilzerian"),
        ),
        _ku(
            "ku-dan-0",
            "v-dan",
            "d-dan",
            0,
            "Dan Brandon Bilzerian là tay chơi bài poker chuyên nghiệp.",
            section_path="",
            entities=("Dan Brandon Bilzerian",),
        ),
    ]
    graph = build_scope_propagation_graph(kus)
    cands = run_soft_bipartite_propagation(
        graph,
        seed_ku_ids=["ku-ext-0"],
        seed_version_ids={"v-ext"},
        query="Ai là cầu thủ poker đóng phim Extraction?",
        allowed_partitions={"part-a"},
        limit=5,
    )
    assert cands and cands[0].document_version_id == "v-dan"
    assert any("entity_alias:" in tr for tr in cands[0].propagation_trace)


@pytest.mark.asyncio
async def test_get_entity_neighbor_twin_bug_excludes_same_doc_stale_build_and_forbidden_partition() -> None:
    """Twin-bug fix in tools/builtin.py: excludes same-doc edges, stale KnowledgeGraphBuild, and forbidden partitions."""
    from datetime import timedelta

    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from sag_api.db.base import Base
    from sag_api.db.models import (
        Document,
        DocumentVersion,
        KnowledgeGraphBuild,
        KnowledgeUnit,
        KnowledgeUnitEdge,
        ProjectSearchState,
        Source,
        TreeManifest,
        TypedEntityLink,
    )
    from sag_api.enums import DocumentStatus
    from sag_api.tools.builtin import _load_cross_doc_entity_neighbors

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    now = datetime.now(UTC)
    far_future = datetime(9999, 12, 31, tzinfo=UTC)
    try:
        async with factory() as session:
            # Pin active_build via ProjectSearchState + ACTIVE TreeManifest
            session.add(
                ProjectSearchState(
                    project_id="proj-1",
                    active_search_epoch=1,
                    active_tree_version="tree-v2",
                )
            )
            session.add(
                TreeManifest(
                    tree_version="tree-v2",
                    project_id="proj-1",
                    config_version="v1",
                    node_count=1,
                    leaf_count=1,
                    max_leaf_size=1,
                    giant_ratio=0.0,
                    routing_recall_at_k=1.0,
                    escape_win_rate=0.0,
                    acl_blackhole_rate=0.0,
                    status="ACTIVE",
                    checksum="tm-chk-1",
                    manifest_json={"knowledge_graph_build_id": "build-active"},
                )
            )
            session.add_all(
                [
                    KnowledgeGraphBuild(
                        id="build-stale",
                        tenant_id="t1",
                        project_id="proj-1",
                        checksum="chk-stale",
                        manifest_json={},
                    ),
                    KnowledgeGraphBuild(
                        id="build-active",
                        tenant_id="t1",
                        project_id="proj-1",
                        checksum="chk-active",
                        manifest_json={},
                    ),
                ]
            )
            session.add(Source(id="src-1", name="Test KB", sag_source_config_id="cfg-1"))
            await session.flush()
            for vid in ("ver-seed", "ver-stale", "ver-secret", "ver-other", "ver-typed"):
                did = f"doc-{vid}"
                session.add(
                    Document(
                        id=did,
                        source_id="src-1",
                        tenant_id="t1",
                        project_id="proj-1",
                        filename=f"{vid}.md",
                        storage_path=f"/tmp/{vid}.md",
                        status=DocumentStatus.READY,
                        is_active=True,
                    )
                )
            await session.flush()
            for vid in ("ver-seed", "ver-stale", "ver-secret", "ver-other", "ver-typed"):
                session.add(
                    DocumentVersion(
                        id=vid,
                        document_id=f"doc-{vid}",
                        version_no=1,
                        file_hash=f"fh-{vid}",
                        status="READY",
                        search_status="SEARCH_READY",
                        search_ready_at=now,
                        valid_from=now - timedelta(minutes=1),
                        valid_to=far_future,
                        authority_tier=1,
                        knowledge_eligible=True,
                    )
                )
            await session.flush()
            session.add_all(
                [
                    KnowledgeUnit(
                        id="ku-seed",
                        document_version_id="ver-seed",
                        tenant_id="t1",
                        project_id="proj-1",
                        source_id="src-1",
                        security_partition_id="part-pub",
                        ordinal=0,
                        text="Seed passage about Project Alpha",
                        content_hash="h0",
                        input_checksum="i0",
                        checksum="c0",
                        is_current=True,
                        provenance_json={},
                        features_json={},
                        valid_from=now,
                        valid_to=far_future,
                    ),
                    # Same-doc sibling with highest edge weight (0.99) — MUST BE EXCLUDED!
                    KnowledgeUnit(
                        id="ku-same-doc",
                        document_version_id="ver-seed",
                        tenant_id="t1",
                        project_id="proj-1",
                        source_id="src-1",
                        security_partition_id="part-pub",
                        ordinal=1,
                        text="SAME_DOC_LEAK should never appear",
                        content_hash="h1",
                        input_checksum="i1",
                        checksum="c1",
                        is_current=True,
                        provenance_json={},
                        features_json={},
                        valid_from=now,
                        valid_to=far_future,
                    ),
                    # Cross-doc from STALE build — MUST BE EXCLUDED!
                    KnowledgeUnit(
                        id="ku-stale-target",
                        document_version_id="ver-stale",
                        tenant_id="t1",
                        project_id="proj-1",
                        source_id="src-1",
                        security_partition_id="part-pub",
                        ordinal=0,
                        text="STALE_BUILD_LEAK should never appear",
                        content_hash="h2",
                        input_checksum="i2",
                        checksum="c2",
                        is_current=True,
                        provenance_json={},
                        features_json={},
                        valid_from=now,
                        valid_to=far_future,
                    ),
                    # Cross-doc from FORBIDDEN partition — MUST BE EXCLUDED!
                    KnowledgeUnit(
                        id="ku-secret-target",
                        document_version_id="ver-secret",
                        tenant_id="t1",
                        project_id="proj-1",
                        source_id="src-1",
                        security_partition_id="part-secret",
                        ordinal=0,
                        text="SECRET_PARTITION_LEAK should never appear",
                        content_hash="h3",
                        input_checksum="i3",
                        checksum="c3",
                        is_current=True,
                        provenance_json={},
                        features_json={},
                        valid_from=now,
                        valid_to=far_future,
                    ),
                    # Legitimate cross-doc neighbor in ACTIVE build
                    KnowledgeUnit(
                        id="ku-good-edge",
                        document_version_id="ver-other",
                        tenant_id="t1",
                        project_id="proj-1",
                        source_id="src-1",
                        security_partition_id="part-pub",
                        ordinal=0,
                        text="GOOD_ACTIVE_CROSS_DOC neighbor context",
                        content_hash="h4",
                        input_checksum="i4",
                        checksum="c4",
                        is_current=True,
                        provenance_json={},
                        features_json={},
                        valid_from=now,
                        valid_to=far_future,
                    ),
                    # Legitimate cross-doc neighbor via TypedEntityLink
                    KnowledgeUnit(
                        id="ku-good-typed",
                        document_version_id="ver-typed",
                        tenant_id="t1",
                        project_id="proj-1",
                        source_id="src-1",
                        security_partition_id="part-pub",
                        ordinal=0,
                        text="GOOD_TYPED_LINK neighbor context",
                        content_hash="h5",
                        input_checksum="i5",
                        checksum="c5",
                        is_current=True,
                        provenance_json={},
                        features_json={},
                        valid_from=now,
                        valid_to=far_future,
                    ),
                ]
            )
            session.add_all(
                [
                    KnowledgeUnitEdge(
                        build_id="build-active",
                        security_partition_id="part-pub",
                        source_unit_id="ku-seed",
                        target_unit_id="ku-same-doc",
                        weight=0.99,
                        signals_json={},
                    ),
                    KnowledgeUnitEdge(
                        build_id="build-stale",
                        security_partition_id="part-pub",
                        source_unit_id="ku-seed",
                        target_unit_id="ku-stale-target",
                        weight=0.98,
                        signals_json={},
                    ),
                    KnowledgeUnitEdge(
                        build_id="build-active",
                        security_partition_id="part-pub",
                        source_unit_id="ku-seed",
                        target_unit_id="ku-secret-target",
                        weight=0.97,
                        signals_json={},
                    ),
                    KnowledgeUnitEdge(
                        build_id="build-active",
                        security_partition_id="part-pub",
                        source_unit_id="ku-seed",
                        target_unit_id="ku-good-edge",
                        weight=0.72,
                        signals_json={},
                    ),
                    TypedEntityLink(
                        id="tl-good",
                        tenant_id="t1",
                        project_id="proj-1",
                        security_partition_id="part-pub",
                        source_kind="KNOWLEDGE_UNIT",
                        source_ref_id="ku-seed",
                        target_kind="KNOWLEDGE_UNIT",
                        target_ref_id="ku-good-typed",
                        edge_type="BLOCKS",
                        weight=1.0,
                        valid_from=now,
                        valid_to=far_future,
                    ),
                ]
            )
            await session.commit()

            lines = await _load_cross_doc_entity_neighbors(
                session,
                seed_version_ids={"ver-seed"},
                allowed_source_ids={"src-1"},
                allowed_partitions={"part-pub"},
                limit=4,
            )
            joined = "\n".join(lines)
            assert "GOOD_TYPED_LINK" in joined
            assert "GOOD_ACTIVE_CROSS_DOC" in joined
            assert "SAME_DOC_LEAK" not in joined
            assert "STALE_BUILD_LEAK" not in joined
            assert "SECRET_PARTITION_LEAK" not in joined
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_lean_columns_and_fallback_and_sibling_hydration_decoupling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies lean non-TOAST read + NULL fallback on KnowledgeUnit and decoupled sibling hydration."""
    import hashlib

    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from sag_api.db.base import Base
    from sag_api.db.models import (
        CanonicalBlock,
        Document,
        DocumentVersion,
        KnowledgeUnit,
        SearchUnit,
        Source,
    )
    from sag_api.services import search_unit_retrieval_service as surs

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(surs, "SessionLocal", factory)
    surs._SCOPE_KNOWLEDGE_INDEX_CACHE.clear()
    surs._SCOPE_KNOWLEDGE_EPOCH_CACHE.clear()
    surs._HYDRATED_VERSION_SU_CACHE.clear()

    now = datetime.now(UTC)
    far_future = datetime(9999, 12, 31, tzinfo=UTC)
    txt_seed = "Extraction là bộ phim năm 2015 có Dan Bilzerian tham gia."
    txt_sib = "Đoạn anh em cùng tài liệu Extraction mô tả thêm bối cảnh phim."
    txt_hop2 = "Dan Brandon Bilzerian là cầu thủ poker chuyên nghiệp người Mỹ."

    try:
        async with factory() as session:
            src = Source(
                id="src-lean",
                name="Lean Source",
                sag_source_config_id="cfg-lean",
            )
            session.add(src)
            for doc_id, ver_id, fname, blocks in [
                ("doc-ext", "ver-ext", "ext.md", [("blk-e0", "su-e0", 0, "Extraction (phim)", txt_seed), ("blk-e1", "su-e1", 1, "Extraction (phim)", txt_sib)]),
                ("doc-dan", "ver-dan", "dan.md", [("blk-d0", "su-d0", 0, "Dan Bilzerian", txt_hop2)]),
            ]:
                session.add(
                    Document(
                        id=doc_id,
                        tenant_id="t1",
                        project_id="proj-lean",
                        source_id=src.id,
                        filename=fname,
                        storage_path=f"/tmp/{fname}",
                        is_active=True,
                    )
                )
                session.add(
                    DocumentVersion(
                        id=ver_id,
                        document_id=doc_id,
                        version_no=1,
                        file_hash=f"fh-{ver_id}",
                        status="ACTIVE",
                        search_status="READY",
                        search_ready_at=now,
                        valid_from=now,
                        valid_to=far_future,
                        metadata_json={"security_partition_id": "part-a"},
                    )
                )
                for b_id, su_id, b_ord, sec_p, b_txt in blocks:
                    c_hash = hashlib.sha256(b_txt.encode("utf-8")).hexdigest()
                    session.add(
                        CanonicalBlock(
                            id=b_id,
                            document_version_id=ver_id,
                            ordinal=b_ord,
                            block_type="paragraph",
                            page_from=1,
                            page_to=1,
                            section_path=sec_p,
                            source_anchor=f"p1:b{b_ord}",
                            normalized_text=b_txt,
                            content_hash=c_hash,
                            is_boilerplate=False,
                        )
                    )
                    session.add(
                        SearchUnit(
                            id=su_id,
                            document_version_id=ver_id,
                            security_partition_id="part-a",
                            block_from_id=b_id,
                            block_to_id=b_id,
                            token_count=len(b_txt.split()),
                            page_from=1,
                            page_to=1,
                            section_path=sec_p,
                            content_hash=c_hash,
                        )
                    )
            # KU 1 uses lean non-TOAST columns (entity_index_json / sparse_index_json populated, features_json empty!)
            session.add(
                KnowledgeUnit(
                    id="ku-e0",
                    document_version_id="ver-ext",
                    tenant_id="t1",
                    project_id="proj-lean",
                    source_id=src.id,
                    security_partition_id="part-a",
                    ordinal=0,
                    text=txt_seed,
                    content_hash="he0",
                    input_checksum="ie0",
                    checksum="ce0",
                    is_current=True,
                    provenance_json={"section_path": "Extraction (phim)"},
                    features_json={},
                    entity_index_json=["Extraction", "Dan Bilzerian"],
                    sparse_index_json=[["extraction", 1], ["bilzerian", 1], ["2015", 1]],
                    valid_from=now,
                    valid_to=far_future,
                )
            )
            # KU 2 simulates legacy pre-0016 row (entity_index_json IS NULL -> must fall back cleanly to features_json!)
            session.add(
                KnowledgeUnit(
                    id="ku-d0",
                    document_version_id="ver-dan",
                    tenant_id="t1",
                    project_id="proj-lean",
                    source_id=src.id,
                    security_partition_id="part-a",
                    ordinal=0,
                    text=txt_hop2,
                    content_hash="hd0",
                    input_checksum="id0",
                    checksum="cd0",
                    is_current=True,
                    provenance_json={"section_path": "Dan Bilzerian"},
                    features_json={
                        "entities": ["Dan Brandon Bilzerian"],
                        "sparse": [["poker", 2], ["bilzerian", 1], ["brandon", 1]],
                    },
                    entity_index_json=None,
                    sparse_index_json=None,
                    valid_from=now,
                    valid_to=far_future,
                )
            )
            await session.commit()

            current_versions = {
                "ver-ext": surs._ReadyVersion(
                    document_version_id="ver-ext",
                    document_id="doc-ext",
                    source_id=src.id,
                    project_id="proj-lean",
                    tenant_id="t1",
                    partition_id="part-a",
                    source=src,
                    search_manifest_checksum="chk-ext",
                    valid_to=far_future,
                ),
                "ver-dan": surs._ReadyVersion(
                    document_version_id="ver-dan",
                    document_id="doc-dan",
                    source_id=src.id,
                    project_id="proj-lean",
                    tenant_id="t1",
                    partition_id="part-a",
                    source=src,
                    search_manifest_checksum="chk-dan",
                    valid_to=far_future,
                ),
            }

            # 1. Verify _hydrate_sibling_sections_for_top_versions NEVER calls _get_or_build_scope_knowledge_index!
            original_builder = surs._get_or_build_scope_knowledge_index
            builder_calls = 0

            async def _spy_builder(*args, **kwargs):
                nonlocal builder_calls
                builder_calls += 1
                return await original_builder(*args, **kwargs)

            monkeypatch.setattr(surs, "_get_or_build_scope_knowledge_index", _spy_builder)
            seed_sec = RetrievedSection(
                chunk_id="su-e0",
                search_unit_id="su-e0",
                document_id="doc-ext",
                document_version_id="ver-ext",
                heading="Extraction (phim)",
                content=txt_seed,
                score=0.90,
                source_id=src.id,
            )
            holder: list[surs._ScopeKnowledgeIndex] = []
            sibs = await surs._hydrate_sibling_sections_for_top_versions(
                sections=[seed_sec],
                current_versions=current_versions,
                sources=[src],
                limit=5,
                index_holder=holder,
                overlay_fingerprint="none",
                allowed_partitions=["part-a"],
            )
            assert builder_calls == 0, "Sibling hydration MUST NOT invoke _get_or_build_scope_knowledge_index!"
            assert len(sibs) == 1 and sibs[0].search_unit_id == "su-e1"
            assert len(holder) == 1 and holder[0].is_hydration_only is True

            # 2. Verify _expand_multi_hop_sections seamlessly promotes hydration-only holder -> full ScopePropagationGraph
            # reading lean column on ku-e0 + NULL fallback on ku-d0 and surfaces Dan Bilzerian cross-doc!
            prop_trace: dict = {}
            expanded = await surs._expand_multi_hop_sections(
                seed_sections=[seed_sec],
                unit_ordinals={"su-e0": (0, 0)},
                current_versions=current_versions,
                existing_unit_ids={"su-e0"},
                sources=[src],
                limit=6,
                lineage_only=False,
                query='Ai là cầu thủ poker đóng phim "Extraction"?',
                preloaded_k_index=holder[0],
                overlay_fingerprint="none",
                allowed_partitions=["part-a"],
                force_v2_channels=True,
                propagation_trace_out=prop_trace,
            )
            assert builder_calls == 1
            assert expanded and expanded[0].search_unit_id == "su-d0"
            assert expanded[0].evidence_role == "ENTITY_BRIDGE"
            assert expanded[0].propagation_trace
            assert prop_trace.get("engine") == "v2"
            assert "soft_bipartite" in (prop_trace.get("channels_used") or [])
    finally:
        surs._SCOPE_KNOWLEDGE_INDEX_CACHE.clear()
        surs._SCOPE_KNOWLEDGE_EPOCH_CACHE.clear()
        surs._HYDRATED_VERSION_SU_CACHE.clear()
        await engine.dispose()


def test_fuse_propagated_channels_filters_same_doc_before_ranking_and_normalization() -> None:
    """Weighted cross-channel RRF discards same-doc hits BEFORE computing ranks and normalizes top cross-doc to 1.0."""
    from sag_api.services.propagation_engine import PropagatedCandidate

    same_doc_spam = [
        PropagatedCandidate(
            ku_id=f"ku-same-{i}",
            document_version_id="v-seed",
            document_id="d-seed",
            ordinal=i,
            score=0.99 - 0.01 * i,
            channel="soft_bipartite",
            evidence_role="ENTITY_BRIDGE",
            propagation_trace=("same_doc",),
        )
        for i in range(15)
    ]
    real_cross = PropagatedCandidate(
        ku_id="ku-cross-1",
        document_version_id="v-target",
        document_id="d-target",
        ordinal=0,
        score=0.42,
        channel="soft_bipartite",
        evidence_role="ENTITY_BRIDGE",
        propagation_trace=("entity_bridge: Dan Bilzerian",),
    )
    fused = fuse_propagated_channels(
        {"soft_bipartite": [*same_doc_spam, real_cross]},
        seed_version_ids={"v-seed"},
        limit=5,
    )
    assert len(fused) == 1
    assert fused[0].ku_id == "ku-cross-1"
    assert fused[0].score == 1.0



def test_authority_override_3site_metadata_sync_and_zero_legacy_drift() -> None:
    """Wave 2: format_evidence_metadata_suffix, CognitiveWorkingMemory & _extract_verifier_metadata sync AUTHORITY_OVERRIDE with zero legacy drift."""
    from sag_api.services.agent_service import _extract_verifier_metadata
    from sag_api.services.cognitive_state import CognitiveWorkingMemory
    from sag_api.services.temporal_metadata_format import format_evidence_metadata_suffix

    sec_normal = RetrievedSection(
        chunk_id="su-norm",
        search_unit_id="su-norm",
        heading="Policy",
        content="Normal excerpt",
        score=0.8,
        evidence_role="ENTITY_BRIDGE",
        propagation_trace=("entity_bridge: Foo",),
    )
    # Zero drift for normal / ENTITY_BRIDGE sections without temporal/authority metadata
    assert format_evidence_metadata_suffix(sec_normal) == ""
    assert _extract_verifier_metadata(sec_normal) is None

    sec_override = RetrievedSection(
        chunk_id="su-win",
        search_unit_id="su-win",
        heading="DOC-NVLEV-DB-002",
        content="Cho phép hoàn trả 0.5 ngày.",
        score=0.95,
        authority_tier=2,
        evidence_role="AUTHORITY_OVERRIDE",
    )
    suffix = format_evidence_metadata_suffix(sec_override)
    assert "Thay thế bản cũ" in suffix
    assert "Quy chuẩn" in suffix
    assert "[" not in suffix and "]" not in suffix
    assert len(suffix) <= 50

    extracted = _extract_verifier_metadata(sec_override)
    assert extracted is not None and extracted.get("evidence_role") == "AUTHORITY_OVERRIDE"
    assert format_evidence_metadata_suffix(extracted) == suffix

    state = CognitiveWorkingMemory("test query")
    state.add_sections([sec_override, sec_normal], goal_id="g1")
    citations, _content_map, verifier_meta = state.build_citations_and_verifier_maps({})
    assert verifier_meta[1].get("evidence_role") == "AUTHORITY_OVERRIDE"
    assert format_evidence_metadata_suffix(verifier_meta[1]) == suffix
    assert "evidence_role" not in verifier_meta.get(2, {})
    # BFF-safe citations invariant: never leak internal evidence_role / propagation_trace into public citation dicts
    assert all("evidence_role" not in c and "propagation_trace" not in c for c in citations)


def test_composite_hyphenated_code_tokenization_and_logical_source_residual_bridge() -> None:
    """Wave 2: Hyphenated codes like DOC-NVLEV-DB-002 stay intact in BM25 residual while blocking OOD codes."""
    from sag_api.services.propagation_engine import tokenize_content_terms

    toks = tokenize_content_terms(
        "Quyền rà soát tài liệu DOC-NVLEV-DB-002, TASK-GENERAL-4 và CR-2026-08 ngày 2026-10-12"
    )
    assert "doc-nvlev-db-002" in toks
    assert "db-002" in toks
    assert "task-general-4" in toks
    assert "general-4" in toks
    assert "cr-2026-08" in toks
    assert "2026-08" not in toks
    assert "2026-10-12" not in toks  # pure date stays split/excluded from code token

    kus = [
        # Noisy Work Reports covering 'nova', 'lev', 'nvlev'
        _ku(
            "ku-wr-1",
            "v-wr-1",
            "d-wr-1",
            0,
            "Approved Work Report NOVA-LEV-WR-W40-L1 cho dự án NOVA-LEV báo cáo tiến độ tuần 40.",
            section_path="NOVA-LEV-WR-W40-L1",
            entities=("NOVA-LEV", "NOVA-LEV-WR-W40-L1"),
        ),
        PropagationKU(
            id="ku-db-2",
            document_version_id="v-db-2",
            document_id="d-db-2",
            ordinal=0,
            security_partition_id="part-a",
            section_path="Thiết kế DB nghỉ phép v2",
            entities=("DOC-NVLEV-DB-002",),
            sparse_terms=(("nvlev", 5), ("db", 4), ("doc", 4), ("002", 4)),
            text_for_sparse="",
            logical_source_id="DOC-NVLEV-DB-002",
        ),
    ]
    graph = build_scope_propagation_graph(kus)
    q = "Trần Quốc Bảo có quyền rà soát tài liệu DOC-NVLEV-DB-002 trong NOVA-LEV không?"
    gap = assess_coverage_gap(
        query=q,
        seed_texts=[kus[0].text_for_sparse],
        distinct_seed_docs=1,
        requested_limit=5,
        bm25_index=graph.bm25_index,
    )
    assert "doc-nvlev-db-002" in gap.uncovered_terms
    cands = run_bm25_residual_propagation(
        graph,
        seed_ku_ids=["ku-wr-1"],
        seed_version_ids={"v-wr-1"},
        query=q,
        uncovered_terms=gap.uncovered_terms,
        allowed_partitions={"part-a"},
        ood_min_score=0.22,
        limit=5,
    )
    assert cands and cands[0].document_version_id == "v-db-2"

    # Nonexistent OOD code must still return []
    q_ood = "Quy định của tài liệu XYZ-9999-NONEXISTENT là gì?"
    gap_ood = assess_coverage_gap(
        query=q_ood,
        seed_texts=[kus[0].text_for_sparse],
        distinct_seed_docs=1,
        requested_limit=5,
        bm25_index=graph.bm25_index,
    )
    assert (
        run_bm25_residual_propagation(
            graph,
            seed_ku_ids=["ku-wr-1"],
            seed_version_ids={"v-wr-1"},
            query=q_ood,
            uncovered_terms=gap_ood.uncovered_terms,
            allowed_partitions={"part-a"},
            ood_min_score=0.22,
            limit=5,
        )
        == []
    )

    # Soft-Alias must NEVER conflate distinct dates/report weeks or mutually disjoint project codes
    alias_kus = [
        _ku("k-w40", "v-w40", "d-w40", 0, "Report W40", entities=("Approved Work Report NOVA-LEV-WR-W40-L1 (LEADER / WEEKLY)", "25/09/2026")),
        _ku("k-w41", "v-w41", "d-w41", 0, "Report W41", entities=("Approved Work Report NOVA-LEV-WR-W41-L1 (LEADER / WEEKLY)", "09/09/2026")),
        _ku("k-hr", "v-hr", "d-hr", 0, "Report HR", entities=("Approved Work Report NOVA-HR-WR-W40-L1 (LEADER / WEEKLY)",)),
    ]
    alias_graph = build_scope_propagation_graph(alias_kus)
    assert alias_graph.bipartite.alias_pairs == {}


@pytest.mark.asyncio
async def test_typed_links_upload_validation_idempotency_and_dynamic_graph_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave 2: _parse_typed_links_form fail-closed validation, idempotent sync, and dynamic LOGICAL_SOURCE + TASK resolution."""
    import json

    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from sag_api.api.v1.documents import _parse_typed_links_form
    from sag_api.core.errors import ValidationError
    from sag_api.db.base import Base
    from sag_api.db.models import Document, DocumentVersion, KnowledgeUnit, Source, TypedEntityLink
    from sag_api.services import search_unit_retrieval_service as surs
    from sag_api.services.document_service import sync_typed_entity_links_for_source

    # 1. Parser fail-closed validation checks
    assert _parse_typed_links_form(None) == []
    assert _parse_typed_links_form("   ") == []
    valid = _parse_typed_links_form(
        json.dumps(
            [
                {
                    "target_kind": "LOGICAL_SOURCE",
                    "target_ref_id": "continuum:project_document:doc-1",
                    "edge_type": "REFERENCES_DOC",
                    "weight": 1.0,
                },
                {
                    "target_kind": "TASK",
                    "target_ref_id": "task-42",
                    "edge_type": "ATTACHED_TO_TASK",
                },
            ]
        )
    )
    assert len(valid) == 2

    with pytest.raises(ValidationError):
        _parse_typed_links_form("{bad-json")
    with pytest.raises(ValidationError):
        _parse_typed_links_form(json.dumps([{"target_kind": "UNKNOWN", "target_ref_id": "x", "edge_type": "REFERENCES_DOC"}]))
    with pytest.raises(ValidationError):
        _parse_typed_links_form(json.dumps([{"target_kind": "TASK", "target_ref_id": "x", "edge_type": "FAKE_EDGE"}]))
    with pytest.raises(ValidationError):
        _parse_typed_links_form(json.dumps([{"target_kind": "TASK", "target_ref_id": "x", "edge_type": "ATTACHED_TO_TASK", "weight": 0}]))

    # 2. Idempotent DB sync + orphan cleanup + dynamic LOGICAL_SOURCE & shared TASK resolution in _get_or_build_scope_knowledge_index
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(surs, "SessionLocal", factory)
    surs._SCOPE_KNOWLEDGE_INDEX_CACHE.clear()
    surs._SCOPE_KNOWLEDGE_EPOCH_CACHE.clear()

    now = datetime.now(UTC)
    far_future = datetime(9999, 12, 31, tzinfo=UTC)
    try:
        async with factory() as session:
            # Upload Work Report links BEFORE target project document even exists!
            await sync_typed_entity_links_for_source(
                session,
                tenant_id="t1",
                project_id="proj-tl",
                security_partition_id="part-pub",
                source_kind="LOGICAL_SOURCE",
                source_ref_id="continuum:work_report:wr-1",
                links=[
                    {"target_kind": "LOGICAL_SOURCE", "target_ref_id": "continuum:project_document:doc-stale", "edge_type": "REFERENCES_DOC"},
                    {"target_kind": "LOGICAL_SOURCE", "target_ref_id": "continuum:project_document:doc-1", "edge_type": "REFERENCES_DOC"},
                ],
            )
            # Re-sync with doc-stale removed -> doc-stale link MUST be cleaned up, doc-1 kept idempotently!
            await sync_typed_entity_links_for_source(
                session,
                tenant_id="t1",
                project_id="proj-tl",
                security_partition_id="part-pub",
                source_kind="LOGICAL_SOURCE",
                source_ref_id="continuum:work_report:wr-1",
                links=[
                    {"target_kind": "LOGICAL_SOURCE", "target_ref_id": "continuum:project_document:doc-1", "edge_type": "REFERENCES_DOC"},
                    {"target_kind": "LOGICAL_SOURCE", "target_ref_id": "continuum:project_document:doc-secret", "edge_type": "REFERENCES_DOC"},
                ],
            )
            # Two Task Notes attached to the SAME task-42
            for wn_ref in ("continuum:work_note:wn-a", "continuum:work_note:wn-b"):
                await sync_typed_entity_links_for_source(
                    session,
                    tenant_id="t1",
                    project_id="proj-tl",
                    security_partition_id="part-pub",
                    source_kind="LOGICAL_SOURCE",
                    source_ref_id=wn_ref,
                    links=[{"target_kind": "TASK", "target_ref_id": "task-42", "edge_type": "ATTACHED_TO_TASK"}],
                )
            await session.commit()

            wr_links = list(
                (
                    await session.scalars(
                        select(TypedEntityLink).where(TypedEntityLink.source_ref_id == "continuum:work_report:wr-1")
                    )
                ).all()
            )
            assert {link.target_ref_id for link in wr_links} == {
                "continuum:project_document:doc-1",
                "continuum:project_document:doc-secret",
            }

            # Seed documents & KUs (including doc-secret in forbidden partition!)
            src = Source(id="src-tl", name="TL", sag_source_config_id="cfg-tl")
            session.add(src)
            specs = [
                ("doc-wr1", "ver-wr1", "continuum:work_report:wr-1", "part-pub", "ku-wr1", "Weekly report W40"),
                ("doc-pd1", "ver-pd1", "continuum:project_document:doc-1", "part-pub", "ku-pd1", "Architecture Spec v2"),
                ("doc-sec", "ver-sec", "continuum:project_document:doc-secret", "part-secret", "ku-sec", "Secret Spec"),
                ("doc-wna", "ver-wna", "continuum:work_note:wn-a", "part-pub", "ku-wna", "Task note A on auth retry"),
                ("doc-wnb", "ver-wnb", "continuum:work_note:wn-b", "part-pub", "ku-wnb", "Task note B on token cache"),
            ]
            for d_id, v_id, lsid, part, ku_id, txt in specs:
                session.add(
                    Document(
                        id=d_id,
                        tenant_id="t1",
                        project_id="proj-tl",
                        source_id=src.id,
                        logical_source_id=lsid,
                        filename=f"{d_id}.md",
                        storage_path=f"/tmp/{d_id}.md",
                        is_active=True,
                    )
                )
                session.add(
                    DocumentVersion(
                        id=v_id,
                        document_id=d_id,
                        version_no=1,
                        file_hash=f"fh-{v_id}",
                        status="ACTIVE",
                        search_status="READY",
                        search_ready_at=now,
                        valid_from=now,
                        valid_to=far_future,
                        metadata_json={"security_partition_id": part},
                    )
                )
                session.add(
                    KnowledgeUnit(
                        id=ku_id,
                        document_version_id=v_id,
                        tenant_id="t1",
                        project_id="proj-tl",
                        source_id=src.id,
                        security_partition_id=part,
                        ordinal=0,
                        text=txt,
                        content_hash=f"ch-{ku_id}",
                        input_checksum=f"ic-{ku_id}",
                        checksum=f"ck-{ku_id}",
                        is_current=True,
                        provenance_json={"section_path": txt},
                        features_json={},
                        entity_index_json=[],
                        sparse_index_json=[],
                        valid_from=now,
                        valid_to=far_future,
                    )
                )
            await session.commit()

            # Build scope graph for part-pub ONLY (doc-secret is NOT in current_versions!)
            current_versions = {
                v_id: surs._ReadyVersion(
                    document_version_id=v_id,
                    document_id=d_id,
                    source_id=src.id,
                    project_id="proj-tl",
                    tenant_id="t1",
                    partition_id=part,
                    source=src,
                    logical_source_id=lsid,
                    valid_to=far_future,
                )
                for d_id, v_id, lsid, part, _ku_id, _txt in specs
                if part == "part-pub"
            }
            k_index = await surs._get_or_build_scope_knowledge_index(
                session,
                current_versions,
                ["part-pub"],
                overlay_fingerprint="none",
            )
            assert k_index.propagation_graph is not None

            # 1) Work Report -> Project Document resolved dynamically; doc-secret excluded by ACL!
            cands_wr = run_directed_typed_propagation(
                k_index.propagation_graph,
                seed_ku_ids=["ku-wr1"],
                seed_version_ids={"ver-wr1"},
                allowed_partitions={"part-pub"},
                direction="out",
            )
            assert [c.ku_id for c in cands_wr] == ["ku-pd1"]

            # 2) Task Note A -> Task Note B bridged via shared TASK:task-42!
            cands_wn = run_directed_typed_propagation(
                k_index.propagation_graph,
                seed_ku_ids=["ku-wna"],
                seed_version_ids={"ver-wna"},
                allowed_partitions={"part-pub"},
                direction="both",
            )
            assert [c.ku_id for c in cands_wn] == ["ku-wnb"]
    finally:
        surs._SCOPE_KNOWLEDGE_INDEX_CACHE.clear()
        surs._SCOPE_KNOWLEDGE_EPOCH_CACHE.clear()
        await engine.dispose()
