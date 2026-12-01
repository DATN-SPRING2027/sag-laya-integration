"""Phase 1 TDD tests: Hierarchical context expansion, Kính lúp tools, ACL isolation, and clean evidence formatting."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from sag_api.db.base import Base
from sag_api.db.models import CanonicalBlock, Document, DocumentVersion, SearchUnit, Source
from sag_api.enums import DocumentStatus
from sag_api.sag import RetrievedSection
from sag_api.services.evidence_service import build_tool_evidence_pack


async def _seed_legal_db(tmp_path):
    db_path = tmp_path / "phase1_expand.sqlite"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)

    async with session_factory() as session:
        src_allowed = Source(
            id="src-allowed",
            name="Legal KB",
            sag_source_config_id="cfg-allowed",
        )
        src_secret = Source(
            id="src-secret",
            name="Secret KB",
            sag_source_config_id="cfg-secret",
        )
        session.add_all([src_allowed, src_secret])

        doc1 = Document(
            id="doc-nd100",
            source_id="src-allowed",
            filename="Nghi_dinh_100_2019.md",
            storage_path="/tmp/nd100.md",
            status=DocumentStatus.READY,
            is_active=True,
            tenant_id="tenant-1",
            project_id="proj-1",
        )
        doc_secret = Document(
            id="doc-secret",
            source_id="src-secret",
            filename="Secret_Policy.md",
            storage_path="/tmp/secret.md",
            status=DocumentStatus.READY,
            is_active=True,
            tenant_id="tenant-1",
            project_id="proj-2",
        )
        doc_inactive = Document(
            id="doc-inactive",
            source_id="src-allowed",
            filename="Old_Inactive.md",
            storage_path="/tmp/old.md",
            status=DocumentStatus.READY,
            is_active=False,
            tenant_id="tenant-1",
            project_id="proj-1",
        )
        session.add_all([doc1, doc_secret, doc_inactive])

        ver1 = DocumentVersion(
            id="ver-nd100-v1",
            document_id="doc-nd100",
            version_no=1,
            file_hash="h1",
            status="READY",
            search_status="SEARCH_READY",
            search_ready_at=datetime.now(UTC),
            authority_tier=1,
            effective_from=datetime(2020, 1, 1, tzinfo=UTC),
        )
        ver_secret = DocumentVersion(
            id="ver-secret-v1",
            document_id="doc-secret",
            version_no=1,
            file_hash="h2",
            status="READY",
            search_status="SEARCH_READY",
            search_ready_at=datetime.now(UTC),
        )
        ver_inactive = DocumentVersion(
            id="ver-inactive-v1",
            document_id="doc-inactive",
            version_no=1,
            file_hash="h3",
            status="READY",
            search_status="SEARCH_READY",
            search_ready_at=datetime.now(UTC),
        )
        session.add_all([ver1, ver_secret, ver_inactive])

        blocks = [
            CanonicalBlock(
                id="blk-0",
                document_version_id="ver-nd100-v1",
                ordinal=0,
                block_type="heading",
                page_from=4,
                page_to=4,
                section_path="Điều 23",
                source_anchor="p4:b0",
                normalized_text="Điều 23. Xử phạt người điều khiển xe ô tô chở hành khách",
                content_hash="c0",
            ),
            CanonicalBlock(
                id="blk-1",
                document_version_id="ver-nd100-v1",
                ordinal=1,
                block_type="paragraph",
                page_from=4,
                page_to=4,
                section_path="Điều 23 > Khoản 3",
                source_anchor="p4:b1",
                normalized_text="3. Phạt tiền từ 1.000.000 đồng đến 2.000.000 đồng đối với một trong các hành vi vi phạm sau đây:",
                content_hash="c1",
            ),
            CanonicalBlock(
                id="blk-2",
                document_version_id="ver-nd100-v1",
                ordinal=2,
                block_type="paragraph",
                page_from=4,
                page_to=4,
                section_path="Điều 23 > Khoản 3",
                source_anchor="p4:b2",
                normalized_text="a) Không đóng cửa lên xuống khi xe đang chạy;",
                content_hash="c2",
            ),
            CanonicalBlock(
                id="blk-3",
                document_version_id="ver-nd100-v1",
                ordinal=3,
                block_type="paragraph",
                page_from=4,
                page_to=4,
                section_path="Điều 23 > Khoản 3",
                source_anchor="p4:b3",
                normalized_text="b) Đe dọa, xúc phạm, tranh giành, lôi kéo hành khách; bắt ép hành khách sử dụng dịch vụ ngoài ý muốn;",
                content_hash="c3",
            ),
            CanonicalBlock(
                id="blk-4",
                document_version_id="ver-nd100-v1",
                ordinal=4,
                block_type="paragraph",
                page_from=5,
                page_to=5,
                section_path="Điều 23 > Khoản 3",
                source_anchor="p5:b4",
                normalized_text="c) Sang nhượng hành khách dọc đường cho xe khác mà không được hành khách đồng ý.",
                content_hash="c4",
            ),
            CanonicalBlock(
                id="blk-secret-0",
                document_version_id="ver-secret-v1",
                ordinal=0,
                block_type="paragraph",
                page_from=1,
                page_to=1,
                section_path="Secret",
                source_anchor="p1:s0",
                normalized_text="TOP SECRET COMPENSATION TABLE",
                content_hash="cs0",
            ),
        ]
        session.add_all(blocks)

        unit_b = SearchUnit(
            id="su-clause-b",
            document_version_id="ver-nd100-v1",
            block_from_id="blk-3",
            block_to_id="blk-3",
            page_from=4,
            page_to=4,
            section_path="Điều 23 > Khoản 3",
            text_snapshot="b) Đe dọa, xúc phạm, tranh giành, lôi kéo hành khách; bắt ép hành khách sử dụng dịch vụ ngoài ý muốn;",
            token_count=30,
            content_hash="u3",
            security_partition_id="proj-1",
        )
        unit_secret = SearchUnit(
            id="su-secret",
            document_version_id="ver-secret-v1",
            block_from_id="blk-secret-0",
            block_to_id="blk-secret-0",
            page_from=1,
            page_to=1,
            section_path="Secret",
            text_snapshot="TOP SECRET COMPENSATION TABLE",
            token_count=10,
            content_hash="us0",
            security_partition_id="proj-2",
        )
        session.add_all([unit_b, unit_secret])
        await session.commit()

    return engine, session_factory


@pytest.mark.asyncio
async def test_stitch_parent_headers_recovers_fine_lead_in_and_respects_acl(tmp_path) -> None:
    from sag_api.services.context_expansion_service import (
        expand_search_unit_window,
        list_authorized_documents,
        read_document_section,
        stitch_parent_headers,
    )

    engine, session_factory = await _seed_legal_db(tmp_path)
    try:
        src_allowed = SimpleNamespace(
            id="src-allowed", name="Legal KB", sag_source_config_id="cfg-allowed"
        )
        raw_section = RetrievedSection(
            chunk_id="su-clause-b",
            search_unit_id="su-clause-b",
            block_from_id="blk-3",
            block_to_id="blk-3",
            section_path="Điều 23 > Khoản 3",
            heading="Điều 23 > Khoản 3",
            content="b) Đe dọa, xúc phạm, tranh giành, lôi kéo hành khách; bắt ép hành khách sử dụng dịch vụ ngoài ý muốn;",
            source_id="src-allowed",
            source_config_id="cfg-allowed",
            document_id="doc-nd100",
            document_version_id="ver-nd100-v1",
            document_name="Nghi_dinh_100_2019.md",
            version_no=1,
            page_from=4,
            page_to=4,
            anchor="p4:b3",
            canonical_evidence_verified=True,
        )

        async with session_factory() as session:
            stitched = await stitch_parent_headers(
                session,
                [raw_section],
                authorized_source_ids={"src-allowed"},
            )
            assert len(stitched) == 1
            assert "1.000.000 đồng đến 2.000.000 đồng" in stitched[0].content
            assert "b) Đe dọa, xúc phạm" in stitched[0].content
            assert stitched[0].block_from_id == "blk-0" or stitched[0].block_from_id == "blk-1"

            # Expand window around su-clause-b retrieves neighbors a), b), c) + lead-in
            expanded = await expand_search_unit_window(
                session,
                search_unit_id="su-clause-b",
                authorized_source_ids={"src-allowed"},
                source_by_id={"src-allowed": src_allowed},
                before_blocks=2,
                after_blocks=1,
            )
            assert expanded is not None
            assert "1.000.000 đồng đến 2.000.000 đồng" in expanded.section.content
            assert "a) Không đóng cửa lên xuống" in expanded.section.content
            assert "c) Sang nhượng hành khách" in expanded.section.content
            assert expanded.section.page_from == 4
            assert expanded.section.page_to == 5
            assert expanded.section.canonical_evidence_verified is True

            # ACL enforcement: unauthorized source cannot expand secret unit
            denied = await expand_search_unit_window(
                session,
                search_unit_id="su-secret",
                authorized_source_ids={"src-allowed"},
                source_by_id={"src-allowed": src_allowed},
            )
            assert denied is None

            # Read section by filename + section query
            sec_read = await read_document_section(
                session,
                document_query="Nghi_dinh_100",
                section_query="Điều 23",
                authorized_source_ids={"src-allowed"},
                source_by_id={"src-allowed": src_allowed},
            )
            assert sec_read is not None
            assert "Điều 23. Xử phạt người điều khiển" in sec_read.section.content
            assert "1.000.000 đồng đến 2.000.000 đồng" in sec_read.section.content

            # List documents only returns active + authorized SEARCH_READY documents
            docs = await list_authorized_documents(
                session,
                authorized_source_ids={"src-allowed"},
                source_by_id={"src-allowed": src_allowed},
            )
            assert [d.filename for d in docs] == ["Nghi_dinh_100_2019.md"]
            assert any("Điều 23" in h for h in docs[0].top_headings)
    finally:
        await engine.dispose()


def test_soft_anchor_prioritization_does_not_wipe_semantic_evidence() -> None:
    sec = RetrievedSection(
        chunk_id="su-1",
        search_unit_id="su-1",
        block_from_id="b1",
        block_to_id="b1",
        heading="Điều 5",
        content="Phạt tiền từ 3.000.000 đến 5.000.000 đồng với hành vi không chấp hành hiệu lệnh của đèn tín hiệu giao thông.",
        source_id="src-1",
        source_config_id="cfg-1",
        document_id="doc-1",
        document_version_id="ver-1",
        document_name="Nghi_dinh_100.md",
        page_from=2,
        page_to=2,
        anchor="p2:b1",
        canonical_evidence_verified=True,
    )
    # Hard mode (legacy) wipes when quoted slang "vượt đèn đỏ" isn't verbatim
    hard_pack = build_tool_evidence_pack(
        [sec],
        query='Mức phạt hành vi "vượt đèn đỏ" là bao nhiêu?',
        render=lambda items: "\n".join(s.content for s in items),
        context_budget_tokens=4000,
        soft_anchors=False,
    )
    assert hard_pack.status == "weak"
    assert hard_pack.sections == []

    # Soft mode (Cognitive V2) preserves evidence and flags missing exact anchor
    soft_pack = build_tool_evidence_pack(
        [sec],
        query='Mức phạt hành vi "vượt đèn đỏ" là bao nhiêu?',
        render=lambda items: "\n".join(s.content for s in items),
        context_budget_tokens=4000,
        soft_anchors=True,
    )
    assert soft_pack.status == "sufficient"
    assert len(soft_pack.sections) == 1
    assert len(soft_pack.missing_exact_anchors) >= 1
    assert any("vượt đèn đỏ" in a or "vuot den do" in a for a in soft_pack.missing_exact_anchors), (
        f"Unexpected missing_exact_anchors: {soft_pack.missing_exact_anchors!r}"
    )


def test_clean_evidence_formatting_omits_uuid_locator_noise() -> None:
    from sag_api.tools.builtin import _format_sections

    sec = RetrievedSection(
        chunk_id="11111111-2222-3333-4444-555555555555",
        search_unit_id="11111111-2222-3333-4444-555555555555",
        block_from_id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        block_to_id="ffffffff-0000-1111-2222-333333333333",
        section_path="Điều 23 > Khoản 3",
        heading="Điều 23",
        content="Phạt tiền từ 1.000.000 đồng đến 2.000.000 đồng.",
        document_id="99999999-8888-7777-6666-555555555555",
        document_version_id="77777777-6666-5555-4444-333333333333",
        document_name="Nghi_dinh_100.md",
        page_from=4,
        page_to=4,
        anchor="p4:b1",
        canonical_evidence_verified=True,
    )
    rendered = _format_sections([sec], offset=0, unit_aliases={"11111111-2222-3333-4444-555555555555": "u1"})
    assert "[1] Nghi_dinh_100.md" in rendered
    assert "[ref:u1]" in rendered
    assert "11111111-2222-3333-4444-555555555555" not in rendered
    assert "99999999-8888-7777-6666-555555555555" not in rendered
    assert "Locator:" not in rendered


@pytest.mark.asyncio
async def test_kinh_lup_tools_expand_read_section_and_list_documents(tmp_path, monkeypatch) -> None:
    import sag_api.core.db as core_db
    from sag_api.tools.base import ToolContext
    from sag_api.tools.builtin import ExpandEvidenceTool, ListDocumentsTool, ReadSectionTool

    engine, session_factory = await _seed_legal_db(tmp_path)
    monkeypatch.setattr(core_db, "SessionLocal", session_factory)
    try:
        src_allowed = SimpleNamespace(
            id="src-allowed", name="Legal KB", sag_source_config_id="cfg-allowed"
        )
        ctx = ToolContext(
            engine_manager=SimpleNamespace(),
            sources=[src_allowed],
            citation_offset=2,
            unit_alias_map={"u1": {"search_unit_id": "su-clause-b", "cite_n": 1}},
            next_unit_alias_index=2,
        )
        exp_res = await ExpandEvidenceTool().invoke({"ref": "u1", "before_blocks": 2, "after_blocks": 1}, ctx)
        assert "1.000.000 đồng đến 2.000.000 đồng" in exp_res.content
        assert "[3]" in exp_res.content
        assert len(exp_res.citations) == 1
        assert exp_res.citations[0]["n"] == 3

        sec_res = await ReadSectionTool().invoke({"document": "Nghi_dinh_100", "section": "Điều 23"}, ctx)
        assert "Điều 23. Xử phạt" in sec_res.content
        assert len(sec_res.citations) == 1

        list_res = await ListDocumentsTool().invoke({}, ctx)
        assert "Nghi_dinh_100_2019.md" in list_res.content
        assert "Secret_Policy.md" not in list_res.content
        assert "Old_Inactive.md" not in list_res.content
        assert len(list_res.citations) == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_catalog_and_section_reader_match_human_titles_across_sanitized_filenames_and_headings(
    tmp_path,
) -> None:
    from sag_api.services.context_expansion_service import (
        list_authorized_documents,
        read_document_section,
    )

    engine, session_factory = await _seed_legal_db(tmp_path)
    try:
        async with session_factory() as session:
            # Add realistic sanitized filenames with headings + distractor numbers
            doc_nd100_art6 = Document(
                id="doc-zalo-100-6",
                source_id="src-allowed",
                filename="zalo_legal__100_2019_n_-cp_6__b9f48689.md",
                storage_path="/tmp/z100.md",
                status=DocumentStatus.READY,
                is_active=True,
                tenant_id="tenant-1",
                project_id="proj-1",
            )
            doc_nd59 = Document(
                id="doc-zalo-59-24",
                source_id="src-allowed",
                filename="zalo_legal__59_2019_n_-cp_24__02f91c96.md",
                storage_path="/tmp/z59.md",
                status=DocumentStatus.READY,
                is_active=True,
                tenant_id="tenant-1",
                project_id="proj-1",
            )
            doc_distractor_num = Document(
                id="doc-hotpot-1000067",
                source_id="src-allowed",
                filename="hotpot_vn__1000067__4245c61f.md",
                storage_path="/tmp/h1000067.md",
                status=DocumentStatus.READY,
                is_active=True,
                tenant_id="tenant-1",
                project_id="proj-1",
            )
            doc_hr_en = Document(
                id="doc-hr-leave",
                source_id="src-allowed",
                filename="hr-leave-policy_v2_final.pdf",
                storage_path="/tmp/hr.pdf",
                status=DocumentStatus.READY,
                is_active=True,
                tenant_id="tenant-1",
                project_id="proj-1",
            )
            session.add_all([doc_nd100_art6, doc_nd59, doc_distractor_num, doc_hr_en])
            session.add_all(
                [
                    DocumentVersion(
                        id="ver-z100-6",
                        document_id="doc-zalo-100-6",
                        version_no=1,
                        file_hash="hz100",
                        status="READY",
                        search_status="SEARCH_READY",
                        search_ready_at=datetime.now(UTC),
                    ),
                    DocumentVersion(
                        id="ver-z59-24",
                        document_id="doc-zalo-59-24",
                        version_no=1,
                        file_hash="hz59",
                        status="READY",
                        search_status="SEARCH_READY",
                        search_ready_at=datetime.now(UTC),
                    ),
                    DocumentVersion(
                        id="ver-h1000067",
                        document_id="doc-hotpot-1000067",
                        version_no=1,
                        file_hash="hh1",
                        status="READY",
                        search_status="SEARCH_READY",
                        search_ready_at=datetime.now(UTC),
                    ),
                    DocumentVersion(
                        id="ver-hr-v2",
                        document_id="doc-hr-leave",
                        version_no=1,
                        file_hash="hhr",
                        status="READY",
                        search_status="SEARCH_READY",
                        search_ready_at=datetime.now(UTC),
                    ),
                ]
            )
            session.add_all(
                [
                    CanonicalBlock(
                        id="blk-z100-0",
                        document_version_id="ver-z100-6",
                        ordinal=0,
                        block_type="heading",
                        page_from=1,
                        page_to=1,
                        section_path="Điều 6",
                        source_anchor="p1:b0",
                        normalized_text="Văn bản 100/2019/NĐ-CP - Điều 6. Xử phạt xe mô tô",
                        content_hash="cz1000",
                    ),
                    CanonicalBlock(
                        id="blk-z59-0",
                        document_version_id="ver-z59-24",
                        ordinal=0,
                        block_type="heading",
                        page_from=1,
                        page_to=1,
                        section_path="Điều 24",
                        source_anchor="p1:b0",
                        normalized_text="Văn bản 59/2019/NĐ-CP - Điều 24. Tặng quà từ thiện",
                        content_hash="cz590",
                    ),
                    CanonicalBlock(
                        id="blk-h100-0",
                        document_version_id="ver-h1000067",
                        ordinal=0,
                        block_type="heading",
                        page_from=1,
                        page_to=1,
                        section_path="tế bào tủy",
                        source_anchor="p1:b0",
                        normalized_text="tế bào tủy",
                        content_hash="ch1000",
                    ),
                    CanonicalBlock(
                        id="blk-hr-0",
                        document_version_id="ver-hr-v2",
                        ordinal=0,
                        block_type="heading",
                        page_from=1,
                        page_to=2,
                        section_path="Annual Leave",
                        source_anchor="p1:b0",
                        normalized_text="HR Leave Policy - Annual Leave Entitlement",
                        content_hash="chr0",
                    ),
                ]
            )
            await session.commit()

            src_allowed = SimpleNamespace(
                id="src-allowed", name="Legal KB", sag_source_config_id="cfg-allowed"
            )
            # 1. Human Vietnamese legal title matches sanitized filename + heading, rejects 59/2019 & 1000067
            nd100_docs = await list_authorized_documents(
                session,
                authorized_source_ids={"src-allowed"},
                source_by_id={"src-allowed": src_allowed},
                filter_query="Nghị định 100/2019/NĐ-CP",
            )
            names = [d.filename for d in nd100_docs]
            assert "zalo_legal__100_2019_n_-cp_6__b9f48689.md" in names
            assert "zalo_legal__59_2019_n_-cp_24__02f91c96.md" not in names
            assert "hotpot_vn__1000067__4245c61f.md" not in names
            assert "Secret_Policy.md" not in names

            # 2. English title with spaces matches hyphen/underscore filename
            hr_docs = await list_authorized_documents(
                session,
                authorized_source_ids={"src-allowed"},
                source_by_id={"src-allowed": src_allowed},
                filter_query="HR Leave Policy",
            )
            assert [d.filename for d in hr_docs] == ["hr-leave-policy_v2_final.pdf"]

            # 3. Nonexistent filter returns empty (never random docs)
            none_docs = await list_authorized_documents(
                session,
                authorized_source_ids={"src-allowed"},
                source_by_id={"src-allowed": src_allowed},
                filter_query="Nghị định 99/2025/NĐ-CP Bitcoin",
            )
            assert none_docs == []

            # 4. Twin check: read_document_section also resolves human title over sanitized filename/headings
            sec_nd100 = await read_document_section(
                session,
                document_query="Nghị định 100/2019/NĐ-CP",
                section_query="Điều 6",
                authorized_source_ids={"src-allowed"},
                source_by_id={"src-allowed": src_allowed},
            )
            assert sec_nd100 is not None
            assert sec_nd100.section.document_name == "zalo_legal__100_2019_n_-cp_6__b9f48689.md"
            assert "Điều 6" in sec_nd100.section.content
    finally:
        await engine.dispose()
