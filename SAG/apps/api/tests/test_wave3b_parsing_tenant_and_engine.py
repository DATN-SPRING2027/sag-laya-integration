"""Wave 3B TDD regression tests: parsing (.rtf/PDF blank-note/encoding), MCP decoding,
tenant_default fail-closed isolation, EngineManager/IncrementalDocumentProcessor language
& PromptManager concurrency isolation, and sibling manifest checksum unification.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import sys
import unicodedata
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from sag_api.core.config import Settings
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.db.base import Base
from sag_api.db.models import (
    CanonicalBlock,
    Document,
    DocumentVersion,
    IngestionRun,
    Job,
    SearchUnit,
    Source,
    SourceProjectMapping,
    TreeManifest,
)
from sag_api.enums import DocumentStatus, JobStatus, JobType, SourceType
from sag_api.jobs import tasks
from sag_api.mcp.server import build_source_mcp, use_scope
from sag_api.parsing import canonical, local_worker
from sag_api.parsing import service as parsing_service
from sag_api.parsing import text as parsing_text
from sag_api.sag import engine_manager as em_mod
from sag_api.sag.incremental_processor import (
    IncrementalDocumentProcessor,
    detect_document_language,
)
from sag_api.services import (
    knowledge_quality_repository as kq_repo,
)
from sag_api.services import (
    rebuild_service,
    search_index_service,
    tree_publish_service,
)


def _make_settings(**overrides) -> Settings:
    return Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///:memory:",
        **overrides,
    )


def _build_minimal_pdf(page_streams: list[bytes]) -> bytes:
    """Build a valid minimal multi-page PDF with Helvetica Type1 font and raw content streams."""
    objects: list[bytes] = []
    num_pages = len(page_streams)
    page_ids = [4 + i * 2 for i in range(num_pages)]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {num_pages} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for idx, stream in enumerate(page_streams):
        page_obj_id = 4 + idx * 2
        content_obj_id = page_obj_id + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_id} 0 R >>"
            ).encode("ascii")
        )
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj_id, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


def _encode_cp1258(text: str) -> bytes:
    """Encode Vietnamese Unicode text into Windows-1258 (combining tone marks)."""
    out = bytearray()
    for ch in text:
        try:
            out.extend(ch.encode("cp1258"))
        except UnicodeEncodeError:
            nfd = unicodedata.normalize("NFD", ch)
            non_tone = [m for m in nfd[1:] if m in {"\u0302", "\u0306", "\u031b"}]
            tone = [m for m in nfd[1:] if m not in {"\u0302", "\u0306", "\u031b"}]
            recombined = unicodedata.normalize("NFC", nfd[0] + "".join(non_tone)) + "".join(tone)
            out.extend(recombined.encode("cp1258"))
    return bytes(out)


# ---------------------------------------------------------------------------
# 1. S10-001: .rtf excluded from plain-text suffixes & routes to RTF extractor
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_s10_001_rtf_excluded_from_plain_text_and_routes_to_rtf_extractor(
    tmp_path, monkeypatch
) -> None:
    assert parsing_text.is_plain_text_path("memo.rtf") is False
    assert parsing_text.is_plain_text_path("MEMO.RTF") is False
    assert parsing_text.is_text_preview("memo.rtf", "application/rtf") is False
    assert parsing_text.is_text_preview("memo.rtf", "text/rtf") is False

    rtf_path = tmp_path / "contract.rtf"
    rtf_bytes = (
        br"{\rtf1\ansi\ansicpg1252\deff0{\fonttbl{\f0 Arial;}}"
        br"Enterprise SLA Summary\par Uptime guarantee: 99.95%\par}"
    )
    rtf_path.write_bytes(rtf_bytes)

    # Avoid spawning a subprocess in unit tests while executing the real worker entrypoint
    async def _inline_isolated(path: str, _settings: Settings) -> str:
        return local_worker._parse_binary_file_worker(path).strip() + "\n"

    monkeypatch.setattr(parsing_service, "convert_local_isolated", _inline_isolated)

    prepared = await parsing_service.prepare_document(str(rtf_path), _make_settings(), state={})
    parsed_md = open(prepared.path, encoding="utf-8").read()
    assert "Enterprise SLA Summary" in parsed_md
    assert "Uptime guarantee: 99.95%" in parsed_md
    assert r"\rtf1" not in parsed_md
    assert "fonttbl" not in parsed_md


# ---------------------------------------------------------------------------
# 2. S10-005 / CH-17: PDF blank/image-only pages emit ONLY <!-- PAGE N -->
# ---------------------------------------------------------------------------


def test_s10_005_pdf_blank_pages_emit_only_page_marker_without_vietnamese_prose(
    tmp_path, monkeypatch
) -> None:
    pdf_path = tmp_path / "cover_plus_english.pdf"
    p1_blank = b""
    p2_english = b"BT /F1 12 Tf 72 720 Td (Quarterly Financial Summary 2026) Tj ET\n"
    p3_blank = b""
    pdf_path.write_bytes(_build_minimal_pdf([p1_blank, p2_english, p3_blank]))

    # Verify default extractor (PyMuPDF / pdfplumber / pypdf) emits NO Vietnamese blank-page prose
    md = local_worker._extract_pdf_streaming(str(pdf_path))
    assert "<!-- PAGE 1 -->" in md
    assert "<!-- PAGE 2 -->" in md
    assert "<!-- PAGE 3 -->" in md
    assert "Quarterly Financial Summary 2026" in md
    assert "không có lớp văn bản" not in md
    assert "Trang 1" not in md
    assert "Trang 3" not in md
    assert detect_document_language(md) == "en"

    blocks = canonical.extract_canonical_blocks(md, version_id="ver-pdf-blank")
    assert len(blocks) == 1
    assert blocks[0].page_from == 2
    assert blocks[0].page_to == 2
    assert "Quarterly Financial Summary 2026" in blocks[0].normalized_text

    # Also verify pdfplumber fallback branch (disabling fitz) and pypdf fallback branch (disabling fitz + pdfplumber)
    monkeypatch.setitem(sys.modules, "fitz", None)
    md_plumber = local_worker._extract_pdf_streaming(str(pdf_path))
    assert "<!-- PAGE 1 -->" in md_plumber
    assert "không có lớp văn bản" not in md_plumber
    assert "Trang 1" not in md_plumber

    monkeypatch.setitem(sys.modules, "pdfplumber", None)

    class _FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class _FakePdfReader:
        def __init__(self, _path: str) -> None:
            self.pages = [_FakePage(""), _FakePage("Quarterly Financial Summary 2026"), _FakePage("")]

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=_FakePdfReader))
    md_pypdf = local_worker._extract_pdf_streaming(str(pdf_path))
    assert "<!-- PAGE 1 -->" in md_pypdf
    assert "<!-- PAGE 2 -->" in md_pypdf
    assert "<!-- PAGE 3 -->" in md_pypdf
    assert "không có lớp văn bản" not in md_pypdf
    assert "Trang 1" not in md_pypdf
    assert detect_document_language(md_pypdf) == "en"

    # Restore real modules before checking scanned PDF fail-closed path
    monkeypatch.undo()

    # Wholly scanned / blank PDF must still fail closed
    scanned_pdf = tmp_path / "all_blank.pdf"
    scanned_pdf.write_bytes(_build_minimal_pdf([b"", b""]))
    with pytest.raises(local_worker._LocalParseValidationError):
        local_worker._extract_pdf_streaming(str(scanned_pdf))


# ---------------------------------------------------------------------------
# 3. CH-24 / S10-002: Non-UTF-8 encoding decoding without GB18030 mojibake
# ---------------------------------------------------------------------------


def test_ch24_s10_002_non_utf8_decoding_avoids_gb18030_mojibake_and_preserves_cjk() -> None:
    western_cases = [
        ("fr_short", "Résumé du projet: élève et naïve", "cp1252"),
        (
            "fr_long",
            "Résumé du projet: Café, naïve, façade, élève, château, coût, être, déjà vu. "
            "L'équipe prépare le rapport annuel pour la réunion à Montréal.",
            "cp1252",
        ),
        ("es_short", "Información técnica: año y acción", "cp1252"),
        (
            "es_long",
            "Información técnica del proyecto: año, niño, acción, España, más allá. "
            "La configuración será actualizada mañana por la tarde.",
            "cp1252",
        ),
        (
            "de_long",
            "Übersicht über die Änderungen: Größe, Straße, Prüfung, München. "
            "Für alle Mitarbeiter gelten die neuen Sicherheitsrichtlinien.",
            "cp1252",
        ),
    ]
    for label, expected, enc in western_cases:
        decoded = parsing_text.decode_text_bytes(expected.encode(enc))
        assert decoded.text == expected, f"{label} mangled as {decoded.encoding}: {decoded.text!r}"
        assert parsing_text._east_asian_count(decoded.text) == 0

    vi_cases = [
        "Xin chào thế giới, thông báo kế hoạch mới.",
        "Báo cáo tổng kết dự án quý 1 năm 2026: đánh giá chất lượng dữ liệu và kiến trúc hệ thống truy xuất thông tin.",
    ]
    for expected_vi in vi_cases:
        decoded_vi = parsing_text.decode_text_bytes(_encode_cp1258(expected_vi))
        assert unicodedata.normalize("NFC", decoded_vi.text) == expected_vi
        assert parsing_text._east_asian_count(decoded_vi.text) == 0

    cjk_cases = [
        ("gbk_short", "中文测试报告", "gbk"),
        ("gbk_med", "这是一个关于企业知识库系统的中文测试文档，包含核心指标与架构说明。", "gbk"),
        ("gbk_mixed", "API Gateway 架构说明：支持高并发请求与缓存策略，P99 延迟低于 50ms。", "gbk"),
        ("gb18030", "测试数据：2026年第一季度财务报表", "gb18030"),
        ("big5", "繁體中文測試文件：系統架構與效能分析報告", "big5"),
        ("shift_jis", "日本語のテスト文書：システム設計と性能評価レポート", "shift_jis"),
    ]
    for label, expected, enc in cjk_cases:
        decoded = parsing_text.decode_text_bytes(expected.encode(enc))
        assert decoded.text == expected, f"{label} mangled as {decoded.encoding}: {decoded.text!r}"

    with pytest.raises(parsing_text.TextDecodingError):
        parsing_text.decode_text_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00")


# ---------------------------------------------------------------------------
# 4. DUP-30 & V3-MISS-06: Consolidated is_meaningful_markdown & MCP read decoding
# ---------------------------------------------------------------------------


def test_dup30_is_meaningful_markdown_single_source_of_truth() -> None:
    assert hasattr(parsing_text, "is_meaningful_markdown")
    assert parsing_service._is_meaningful_markdown is parsing_text.is_meaningful_markdown
    assert local_worker._is_meaningful_markdown is parsing_text.is_meaningful_markdown
    assert parsing_text.is_meaningful_markdown("# Valid") is True
    for sentinel in ("", "   ", "None", "null", "undefined", "NaN", "{}", "[]"):
        assert parsing_text.is_meaningful_markdown(sentinel) is False


@pytest.mark.asyncio
async def test_v3_miss_06_mcp_read_decodes_non_utf8_plain_text_via_read_text_file(
    tmp_path, monkeypatch
) -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr("sag_api.core.db.SessionLocal", factory)

    now = datetime.now(UTC)
    principal = VerifiedPrincipal(
        subject="user-mcp",
        organization_id="tenant-1",
        allowed_project_ids=frozenset({"proj-1"}),
        issuer="https://issuer.test",
        key_id="k1",
        token_id="tok1",
        issued_at=1000,
        expires_at=9999999999,
        tenant_id="tenant-1",
        allowed_partition_ids=frozenset({"part-1"}),
    )

    gbk_txt = tmp_path / "notes_gbk.txt"
    gbk_content = "第一行：系统架构说明\n第二行：检索精度测试报告\n"
    gbk_txt.write_bytes(gbk_content.encode("gbk"))

    fr_txt = tmp_path / "notes_fr.txt"
    fr_content = "Résumé du projet: élève et naïve\nCafé à Montréal\n"
    fr_txt.write_bytes(fr_content.encode("cp1252"))

    corrupt_txt = tmp_path / "corrupt.txt"
    corrupt_txt.write_bytes(b"\x00\x01\x02\x03\x00\x00BINARY_NOT_TEXT")

    async with factory() as session:
        src = Source(
            id="src-mcp-enc",
            name="MCP Encoding Src",
            source_type=SourceType.DOCUMENT,
            sag_source_config_id="cfg-mcp-enc",
            config={},
        )
        mapping = SourceProjectMapping(
            source_id="src-mcp-enc",
            organization_id="tenant-1",
            project_id="proj-1",
            state="CONFIRMED",
            confirmed_at=now,
            confirmed_by="admin",
            approval_ref="apr-enc",
        )
        doc_gbk = Document(
            id="doc-gbk",
            source_id="src-mcp-enc",
            tenant_id="tenant-1",
            project_id="proj-1",
            filename="notes_gbk.txt",
            content_type="text/plain",
            storage_path=str(gbk_txt),
            status=DocumentStatus.READY,
            is_active=True,
        )
        doc_fr = Document(
            id="doc-fr",
            source_id="src-mcp-enc",
            tenant_id="tenant-1",
            project_id="proj-1",
            filename="notes_fr.txt",
            content_type="text/plain",
            storage_path=str(fr_txt),
            status=DocumentStatus.READY,
            is_active=True,
        )
        doc_corrupt = Document(
            id="doc-corrupt",
            source_id="src-mcp-enc",
            tenant_id="tenant-1",
            project_id="proj-1",
            filename="corrupt.txt",
            content_type="text/plain",
            storage_path=str(corrupt_txt),
            status=DocumentStatus.READY,
            is_active=True,
        )
        for doc_id in ("doc-gbk", "doc-fr", "doc-corrupt"):
            session.add(
                DocumentVersion(
                    id=f"ver-{doc_id}",
                    document_id=doc_id,
                    version_no=1,
                    file_hash="a" * 64,
                    status="READY",
                    search_status="SEARCH_READY",
                    search_ready_at=now,
                    valid_from=now - timedelta(minutes=1),
                    valid_to=now + timedelta(days=30),
                    metadata_json={"security_partition_id": "part-1"},
                )
            )
        session.add_all([src, mapping, doc_gbk, doc_fr, doc_corrupt])
        await session.commit()

        mcp = build_source_mcp(mode="legacy")
        with use_scope(SimpleNamespace(), [src], principal):
            gbk_res = await mcp._tool_manager.call_tool("read", {"document_id": "doc-gbk"})
            gbk_out = "".join(getattr(p, "text", str(p)) for p in gbk_res)
            assert "系统架构说明" in gbk_out
            assert "检索精度测试报告" in gbk_out
            assert "\ufffd" not in gbk_out

            fr_res = await mcp._tool_manager.call_tool("read", {"document_id": "doc-fr"})
            fr_out = "".join(getattr(p, "text", str(p)) for p in fr_res)
            assert "Résumé du projet: élève et naïve" in fr_out
            assert "Café à Montréal" in fr_out
            assert "\ufffd" not in fr_out

            corrupt_res = await mcp._tool_manager.call_tool("read", {"document_id": "doc-corrupt"})
            corrupt_out = "".join(getattr(p, "text", str(p)) for p in corrupt_res)
            assert "BINARY_NOT_TEXT" not in corrupt_out
            assert "\ufffd" not in corrupt_out

    await engine.dispose()


# ---------------------------------------------------------------------------
# 5. V3-MISS-05 / DUP-23: tenant_default fail-closed isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_v3_miss_05_dup23_tenant_id_fails_closed_under_continuum_and_warns_locally(
    monkeypatch, caplog
) -> None:
    from sag_api.core import config as config_mod

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    now = datetime.now(UTC)
    async with factory() as session:
        src = Source(
            id="src-tfail",
            name="Tenant Fail Closed",
            source_type=SourceType.DOCUMENT,
            sag_source_config_id="cfg-tfail",
            config={},
        )
        doc = Document(
            id="doc-tfail",
            source_id="src-tfail",
            tenant_id=None,
            project_id="proj-tfail",
            filename="missing_tenant.md",
            storage_path="/tmp/missing_tenant.md",
            status=DocumentStatus.READY,
            is_active=True,
        )
        ver = DocumentVersion(
            id="ver-tfail",
            document_id="doc-tfail",
            version_no=1,
            file_hash="b" * 64,
            status="READY",
            search_status="PENDING",
            valid_from=now,
            metadata_json={"security_partition_id": "part-1"},
        )
        blk = CanonicalBlock(
            id="blk-tfail",
            document_version_id="ver-tfail",
            ordinal=0,
            block_type="paragraph",
            page_from=1,
            page_to=1,
            section_path="Sec",
            source_anchor="p-0",
            normalized_text="Tenant isolation policy.",
            content_hash=hashlib.sha256(b"Tenant isolation policy.").hexdigest(),
        )
        su = SearchUnit(
            id="su-tfail",
            document_version_id="ver-tfail",
            security_partition_id="part-1",
            block_from_id="blk-tfail",
            block_to_id="blk-tfail",
            content_hash=blk.content_hash,
            token_count=4,
            page_from=1,
            page_to=1,
            section_path="Sec",
        )
        su._text_content = "Tenant isolation policy."
        reproc_job = Job(
            id="job-reproc-tfail",
            type=JobType.REPROCESS_DOCUMENT,
            source_id="src-tfail",
            document_id="doc-tfail",
            status=JobStatus.QUEUED,
            payload={},
        )
        session.add_all([src, doc, ver, blk, su, reproc_job])
        await session.commit()

        # Under auth_mode="continuum", EVERY site must fail closed instead of falling back to "tenant_default"
        monkeypatch.setattr(config_mod.settings, "auth_mode", "continuum")
        monkeypatch.setattr(tasks, "settings", config_mod.settings)

        with pytest.raises(ValueError, match="tenant_id"):
            search_index_service.build_qdrant_payload(
                su,
                version=ver,
                project_id="proj-tfail",
                tenant_id=None,
            )

        async with httpx.AsyncClient(
            base_url="http://qdrant.local",
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"result": {}})),
        ) as q_client:
            with pytest.raises(ValueError, match="tenant_id"):
                await search_index_service.index_search_units_to_qdrant(
                    q_client,
                    project_id="proj-tfail",
                    units=[su],
                    version=ver,
                    tenant_id=None,
                )

            with pytest.raises(ValueError, match="tenant_id"):
                await search_index_service.run_search_indexing_stage(
                    session,
                    project_id="proj-tfail",
                    document_version=ver,
                    security_partition_id="part-1",
                    tenant_id=None,
                    qdrant_client=q_client,
                )

            with pytest.raises(ValueError, match="tenant_id"):
                await rebuild_service.rebuild_search_index_for_version(
                    session,
                    document_version_id="ver-tfail",
                    project_id="proj-tfail",
                    security_partition_id="part-1",
                    qdrant_client=q_client,
                    embedder=None,
                )

            with pytest.raises(ValueError, match="tenant_id"):
                await rebuild_service.rebuild_search_index_for_project(
                    session,
                    project_id="proj-tfail",
                    qdrant_client=q_client,
                    embedder=None,
                )
            await session.refresh(ver)
            assert ver.search_status == "INDEX_FAILED"

            fake_manager = SimpleNamespace(
                delete_document=AsyncMock(),
                get_search_unit_qdrant_client=AsyncMock(return_value=q_client),
            )
            with pytest.raises(ValueError, match="tenant_id"):
                await tasks._reprocess_document_task_unlocked(
                    session,
                    reproc_job,
                    engine_manager=fake_manager,
                    job_queue=None,
                )

        # Under auth_mode="local", single-user fallback is explicit AND logs a warning
        monkeypatch.setattr(config_mod.settings, "auth_mode", "local")
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            resolved = search_index_service.resolve_required_tenant_id(
                None,
                context="search indexing",
                project_id="proj-tfail",
            )
        assert resolved == "tenant_default"
        assert any("tenant_default" in rec.getMessage() for rec in caplog.records)

        # Reprocess with explicit tenant_id honors configurable settings.job_max_attempts
        doc.tenant_id = "tenant-ok"
        ver.search_status = "PENDING"
        monkeypatch.setattr(config_mod.settings, "job_max_attempts", 5)
        monkeypatch.setattr(tasks, "settings", config_mod.settings)
        await session.commit()

        async with httpx.AsyncClient(
            base_url="http://qdrant.local",
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"result": {}})),
        ) as q_client:
            fake_manager = SimpleNamespace(
                delete_document=AsyncMock(),
                get_search_unit_qdrant_client=AsyncMock(return_value=q_client),
            )
            reproc_job_ok = Job(
                id="job-reproc-ok",
                type=JobType.REPROCESS_DOCUMENT,
                source_id="src-tfail",
                document_id="doc-tfail",
                status=JobStatus.QUEUED,
                payload={},
            )
            session.add(reproc_job_ok)
            await session.commit()
            await tasks._reprocess_document_task_unlocked(
                session,
                reproc_job_ok,
                engine_manager=fake_manager,
                job_queue=None,
            )
            ing_run = await session.scalar(
                select(IngestionRun).where(IngestionRun.document_version_id == "ver-tfail")
            )
            assert ing_run is not None
            assert ing_run.tenant_id == "tenant-ok"
            assert ing_run.max_attempts == 5

    await engine.dispose()


# ---------------------------------------------------------------------------
# 6. CH-17 / V3-MISS-02 / S11-001..005: Language detection, wiring & concurrency
# ---------------------------------------------------------------------------


def test_ch17_s11_detect_document_language_ratio_precedence() -> None:
    # 95%-Chinese document containing a single Vietnamese name/city or French loanword MUST stay "zh"
    zh_with_vi_name = (
        "这是一份关于企业知识库架构设计与向量检索系统的完整技术报告，"
        "详细说明了数据同步、分块策略、索引一致性以及与 Đà Nẵng 研发团队的协作流程。"
    )
    zh_with_cafe = (
        "系统架构设计说明书：涵盖网关路由、分布式缓存、高并发限流及团队 café 交流纪要。"
    )
    assert detect_document_language(zh_with_vi_name) == "zh"
    assert detect_document_language(zh_with_cafe) == "zh"

    # Vietnamese document mentioning a single Chinese keyword MUST stay "vi"
    vi_with_zh_term = (
        "Hệ thống quản trị tri thức doanh nghiệp hỗ trợ phân tích tài liệu đa ngôn ngữ, "
        "kiểm tra tính nhất quán chỉ mục và đối chiếu thuật ngữ 知识库 khi cần thiết."
    )
    assert detect_document_language(vi_with_zh_term) == "vi"

    # English document with a stray French loanword ("café" / "résumé") MUST stay "en"
    en_with_loanword = (
        "The quarterly engineering review summarizes API latency metrics, storage quotas, "
        "and hiring résumé screening improvements across all backend services."
    )
    assert detect_document_language(en_with_loanword) == "en"


@pytest.mark.asyncio
async def test_v3_miss_02_engine_manager_forwards_configured_language_and_concise_limit(
    monkeypatch,
) -> None:
    cfg = _make_settings(
        sag_language="zh",
        document_concise_max_events_per_chunk=5,
        sag_relational_provider="postgres",
    )
    manager = em_mod.EngineManager(cfg)

    @asynccontextmanager
    async def _fake_use_concurrently(*_args, **_kwargs):
        yield SimpleNamespace(resources=SimpleNamespace(prompts=None))

    captured_kwargs: dict[str, object] = {}

    class _SpyProcessor:
        def __init__(self, _engine, _source_config_id, **kwargs) -> None:
            captured_kwargs.update(kwargs)

        async def process(self, *_args, **_kwargs):
            return SimpleNamespace(
                source_id="src-1",
                chunk_count=1,
                event_count=0,
                chunk_ids=["c1"],
                event_ids=[],
                processed_chunk_ids=[],
                eventless_chunk_ids=[],
                token_usage=0,
                paused=False,
            )

    monkeypatch.setattr(manager, "use_concurrently", _fake_use_concurrently)
    monkeypatch.setattr(em_mod, "IncrementalDocumentProcessor", _SpyProcessor)

    await manager.process_document("cfg-1", "/tmp/doc.md", document_title="Test")
    assert captured_kwargs.get("configured_language") == "zh"
    assert captured_kwargs.get("concise_max_events_per_chunk") == 5


@pytest.mark.asyncio
async def test_ch17_concurrent_incremental_processor_isolates_prompt_manager_and_concise_rules() -> None:
    from zleap.sag.core.prompt.manager import PromptManager

    base_pm = PromptManager(language="en")
    original_templates_obj = base_pm.templates
    original_template_keys = set(base_pm.templates.keys())

    # Synchronize two concurrent _extract calls so both are active inside engine.extract simultaneously
    both_entered = asyncio.Event()
    entered_count = 0
    observed: dict[str, dict[str, object]] = {}

    async def fake_extract(chunk_set, options, observer=None, cancellation=None):
        nonlocal entered_count
        tag = chunk_set.chunk_ids[0]
        before_lang = engine.resources.prompts.language
        before_ext_lang = engine._extractor.prompt_manager.language
        entered_count += 1
        if entered_count == 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        await asyncio.sleep(0.01)
        after_lang = engine.resources.prompts.language
        after_ext_lang = engine._extractor.prompt_manager.language
        observed[tag] = {
            "before_lang": before_lang,
            "after_lang": after_lang,
            "before_ext_lang": before_ext_lang,
            "after_ext_lang": after_ext_lang,
            "guidance_rules": tuple(options.guidance_rules),
        }
        return SimpleNamespace(stats={"token_usage": 0, "zero_event_chunks": []})

    engine = SimpleNamespace(
        resources=SimpleNamespace(prompts=base_pm),
        _extractor=SimpleNamespace(prompt_manager=base_pm),
        extract=fake_extract,
    )

    proc_zh = IncrementalDocumentProcessor(
        engine,
        "cfg-conc",
        max_concurrency=2,
        extraction_profile="concise",
        concise_max_events_per_chunk=5,
    )
    proc_zh._detected_language = "zh"

    proc_en = IncrementalDocumentProcessor(
        engine,
        "cfg-conc",
        max_concurrency=2,
        extraction_profile="concise",
        concise_max_events_per_chunk=4,
    )
    proc_en._detected_language = "en"

    async def never_pause() -> bool:
        return False

    async def noop_cp(_cp) -> None:
        return None

    cp_zh = SimpleNamespace(processed_chunk_ids=[], token_usage=0, eventless_chunk_ids=[])
    cp_en = SimpleNamespace(processed_chunk_ids=[], token_usage=0, eventless_chunk_ids=[])

    await asyncio.gather(
        proc_zh._extract(cp_zh, SimpleNamespace(chunk_ids=("zh-doc",)), never_pause, noop_cp),
        proc_en._extract(cp_en, SimpleNamespace(chunk_ids=("en-doc",)), never_pause, noop_cp),
    )

    # Zero cross-coroutine interference
    assert observed["zh-doc"]["before_lang"] == "zh"
    assert observed["zh-doc"]["after_lang"] == "zh"
    assert observed["zh-doc"]["before_ext_lang"] == "zh"
    assert observed["zh-doc"]["after_ext_lang"] == "zh"

    assert observed["en-doc"]["before_lang"] == "en"
    assert observed["en-doc"]["after_lang"] == "en"
    assert observed["en-doc"]["before_ext_lang"] == "en"
    assert observed["en-doc"]["after_ext_lang"] == "en"

    # Shared base PromptManager singleton MUST remain completely untouched
    assert base_pm.language == "en"
    assert base_pm.templates is original_templates_obj
    assert set(base_pm.templates.keys()) == original_template_keys
    assert engine.resources.prompts.language == "en"

    # Multilingual concise_rule + configurable max_events_per_chunk
    zh_rules = "\n".join(str(r) for r in observed["zh-doc"]["guidance_rules"])
    assert "Extract at most" not in zh_rules
    assert "5" in zh_rules

    en_rules = "\n".join(str(r) for r in observed["en-doc"]["guidance_rules"])
    assert "Extract at most 4" in en_rules

    # Vietnamese document gets Vietnamese concise rule while keeping zleap boundary at "en"
    vi_observed: dict[str, object] = {}

    async def fake_vi_extract(_chunk_set, options, observer=None, cancellation=None):
        vi_observed["pm_lang"] = engine.resources.prompts.language
        vi_observed["rules"] = tuple(options.guidance_rules)
        return SimpleNamespace(stats={"token_usage": 0, "zero_event_chunks": []})

    engine.extract = fake_vi_extract
    proc_vi = IncrementalDocumentProcessor(
        engine,
        "cfg-conc",
        max_concurrency=1,
        extraction_profile="concise",
        concise_max_events_per_chunk=6,
    )
    proc_vi._detected_language = "vi"
    await proc_vi._extract(
        SimpleNamespace(processed_chunk_ids=[], token_usage=0, eventless_chunk_ids=[]),
        SimpleNamespace(chunk_ids=("vi-doc",)),
        never_pause,
        noop_cp,
    )
    assert vi_observed["pm_lang"] == "en"
    vi_rules = "\n".join(str(r) for r in vi_observed["rules"])
    assert "Extract at most" not in vi_rules
    assert "6" in vi_rules
    assert "sự kiện" in vi_rules


# ---------------------------------------------------------------------------
# 7. Sibling Checksum Unification: knowledge_quality_repository uses compute_manifest_checksum
# ---------------------------------------------------------------------------


def test_sibling_checksum_unification_knowledge_quality_repository_uses_compute_manifest_checksum() -> None:
    source = inspect.getsource(kq_repo._tree_manifest_checksum_is_valid)
    assert "compute_manifest_checksum" in source
    assert '"lineage_events"' not in source
    assert "'lineage_events'" not in source
    assert kq_repo.compute_manifest_checksum is tree_publish_service.compute_manifest_checksum

    payload = {
        "project_id": "proj-kq",
        "tenant_id": "tenant-kq",
        "routing_profiles": [],
        "lineage_events": [{"op": "publish"}],
        "status": "ACTIVE",
        "unit_count": 3,
        "node_count": 1,
    }
    digest = tree_publish_service.compute_manifest_checksum(payload)
    payload["checksum"] = digest
    payload["tree_version"] = f"tree-{digest[:24]}"

    manifest = TreeManifest(
        tree_version=payload["tree_version"],
        project_id="proj-kq",
        config_version="v1",
        node_count=1,
        leaf_count=1,
        max_leaf_size=3,
        giant_ratio=0.0,
        routing_recall_at_k=1.0,
        escape_win_rate=0.0,
        acl_blackhole_rate=0.0,
        status="ACTIVE",
        checksum=digest,
        manifest_json=json.dumps(payload),
    )
    assert kq_repo._tree_manifest_checksum_is_valid(manifest) is True

    # Tampered payload fails closed
    tampered = dict(payload, project_id="proj-other")
    manifest.manifest_json = json.dumps(tampered)
    assert kq_repo._tree_manifest_checksum_is_valid(manifest) is False

    # Non-canonical NaN payload fails closed without raising uncaught PublishVerificationError
    manifest.manifest_json = dict(payload, extra=float("nan"))
    assert kq_repo._tree_manifest_checksum_is_valid(manifest) is False
