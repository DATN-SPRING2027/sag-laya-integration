"""Single source of truth for SAG Knowledge MCP tools, schemas, handlers, and CodeMode catalog."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import os
import unicodedata
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypedDict

import httpx
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator
from sqlalchemy.exc import SQLAlchemyError
from zleap.sag.exceptions import SagError

from sag_api.core.errors import ApiError
from sag_api.core.logging import get_logger
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.services.query_strategy_planner import plan_query
from sag_api.services.retrieval_service import retrieve_relevant_sections
from sag_api.services.search_unit_retrieval_service import retrieve_search_unit_sections
from sag_api.services.source_service import versioned_source_ids

if TYPE_CHECKING:
    from sag_api.db.models import Document, Source
    from sag_api.sag import EngineManager

log = get_logger("mcp")


class MCPToolDetail(TypedDict):
    name: str
    label: str
    description: str


MCP_TOOL_DETAILS: tuple[MCPToolDetail, ...] = (
    {
        "name": "list_sources",
        "label": "Liệt kê nguồn dữ liệu",
        "description": "Liệt kê các nguồn tri thức hiện có thể truy cập, số tài liệu, số đoạn và source_id.",
    },
    {
        "name": "search",
        "label": "Tìm kiếm ngữ nghĩa",
        "description": "Tìm tài liệu liên quan theo ý nghĩa, phù hợp với câu hỏi ngôn ngữ tự nhiên, khái niệm và cách diễn đạt chưa rõ; trả về bằng chứng cùng chunk_id.",
    },
    {
        "name": "get_entity",
        "label": "Tra cứu thực thể",
        "description": "Tìm người, tổ chức hoặc khái niệm và tổng hợp ngữ cảnh liên quan trong tài liệu.",
    },
    {
        "name": "list_documents",
        "label": "Liệt kê tài liệu",
        "description": "Liệt kê tài liệu, trạng thái xử lý, số đoạn và document_id.",
    },
    {
        "name": "outline",
        "label": "Mục lục tài liệu",
        "description": "Xem các chương mục và cấu trúc đoạn của tài liệu được chỉ định; lấy chunk_id để định vị nội dung nhanh.",
    },
    {
        "name": "grep",
        "label": "Tìm chính xác",
        "description": "Tìm theo nội dung nguyên văn, phù hợp với tên riêng, mã số, cụm từ cố định và mã nguồn; trả về ngữ cảnh khớp cùng chunk_id.",
    },
    {
        "name": "read",
        "label": "Đọc nguyên văn theo dòng",
        "description": "Đọc văn bản gốc của tài liệu theo từng trang và dòng, phù hợp để xem ngữ cảnh liên tục.",
    },
    {
        "name": "get_chunk",
        "label": "Đọc đoạn văn bản",
        "description": "Đọc toàn văn một đoạn bằng chunk_id để đối chiếu và trích dẫn bằng chứng.",
    },
)
MCP_TOOL_NAMES = tuple(tool["name"] for tool in MCP_TOOL_DETAILS)
MCP_TOOL_LABELS = {tool["name"]: tool["label"] for tool in MCP_TOOL_DETAILS}
MCP_TOOL_DESCRIPTIONS = {tool["name"]: tool["description"] for tool in MCP_TOOL_DETAILS}

MCP_CODEMODE_TOOL_DETAILS: tuple[MCPToolDetail, ...] = (
    {
        "name": "search_tools",
        "label": "Khám phá công cụ tri thức",
        "description": (
            "Tra cứu danh mục và chữ ký đầy đủ (tham số, kiểu dữ liệu, ví dụ gọi) của các công cụ tri thức SAG "
            "(list_sources, search, get_entity, list_documents, outline, grep, read, get_chunk); truyền query='' để liệt kê toàn bộ."
        ),
    },
    {
        "name": "execute_code",
        "label": "Thực thi Python CodeMode",
        "description": (
            "Thực thi mã Python cách ly (pydantic-monty) gọi trực tiếp các công cụ tri thức SAG hoặc qua "
            "await call_tool(name, args), hỗ trợ asyncio.gather để tổng hợp bằng chứng trong một lượt."
        ),
    },
)
MCP_CODEMODE_TOOL_NAMES = tuple(tool["name"] for tool in MCP_CODEMODE_TOOL_DETAILS)
MCP_CODEMODE_TOOL_LABELS = {tool["name"]: tool["label"] for tool in MCP_CODEMODE_TOOL_DETAILS}
MCP_CODEMODE_TOOL_DESCRIPTIONS = {tool["name"]: tool["description"] for tool in MCP_CODEMODE_TOOL_DETAILS}
MCP_META_TOOL_NAMES = frozenset(MCP_CODEMODE_TOOL_NAMES)

READ_ONLY_TOOL_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)

SourceId = Annotated[
    str,
    Field(description="Không bắt buộc. Lấy từ list_sources; để trống để truy vấn tất cả nguồn dữ liệu có thể xem."),
]
DocumentId = Annotated[str, Field(description="ID tài liệu lấy từ list_documents.")]
ChunkId = Annotated[
    str,
    Field(description="ID đoạn lấy từ kết quả search, outline hoặc grep."),
]


@dataclass(frozen=True)
class MCPScope:
    """Nguồn dữ liệu và engine đã khởi tạo sẵn mà một lần gọi MCP có thể truy cập."""

    engine_manager: EngineManager
    sources: tuple[Source, ...]
    principal: VerifiedPrincipal


_scope: contextvars.ContextVar[MCPScope | None] = contextvars.ContextVar(
    "sag_mcp_scope", default=None
)


def require_scope() -> MCPScope:
    scope = _scope.get()
    if scope is None:
        raise RuntimeError("Lần gọi MCP thiếu phạm vi kho tri thức")
    return scope


@contextlib.contextmanager
def use_scope(
    engine_manager: EngineManager,
    sources: Source | Iterable[Source],
    principal: VerifiedPrincipal,
):
    """Gắn một hoặc nhiều nguồn dữ liệu vào ngữ cảnh hiện tại."""
    if hasattr(sources, "sag_source_config_id"):
        selected = (sources,)
    else:
        selected = tuple(sources)
    token = _scope.set(MCPScope(engine_manager=engine_manager, sources=selected, principal=principal))
    try:
        yield
    finally:
        _scope.reset(token)


def selected_sources(scope: MCPScope, source_id: str = "") -> tuple[Source, ...]:
    target = (source_id or "").strip()
    if not target:
        return scope.sources
    return tuple(source for source in scope.sources if source.id == target)


def source_title(source: Source) -> str:
    return f"{source.name}（source_id={source.id}）"


def sections_to_text(sections: list, sources: tuple[Source, ...]) -> str:
    if not sections:
        return "(Không tìm thấy tài liệu liên quan.)"
    by_config = {source.sag_source_config_id: source for source in sources}
    by_id = {source.id: source for source in sources}
    blocks = []
    for index, section in enumerate(sections, start=1):
        heading = getattr(section, "heading", None) or "Đoạn"
        chunk_id = getattr(section, "chunk_id", None) or ""
        tag = f"（chunk_id={chunk_id}）" if chunk_id else ""
        source = by_config.get(getattr(section, "source_config_id", None))
        source = source or by_id.get(getattr(section, "source_id", None))
        source_line = f"Nguồn: {source_title(source)}\n" if source and len(sources) > 1 else ""
        blocks.append(
            f"[{index}] {heading}{tag}\n{source_line}{getattr(section, 'content', '')}"
        )
    return "\n\n".join(blocks)


async def document_in_scope(
    scope: MCPScope, document_id: str
) -> tuple[Document, Source] | None:
    from sag_api.core.db import SessionLocal
    from sag_api.services.source_service import get_authorized_document

    async with SessionLocal() as session:
        document = await get_authorized_document(
            session,
            principal=scope.principal,
            source_ids=[source.id for source in scope.sources],
            document_id=(document_id or "").strip(),
        )
    if document is None:
        return None
    source = next((item for item in scope.sources if item.id == document.source_id), None)
    return (document, source) if source is not None else None


# ── Strict input models for sandboxed tool validation ────────────────────


def _reject_bool_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("must be an integer")
    return value


class _StrictArgsModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListSourcesArgs(_StrictArgsModel):
    pass


class SearchArgs(_StrictArgsModel):
    query: StrictStr
    top_k: int | None = None
    source_id: StrictStr = ""

    @field_validator("top_k", mode="before")
    @classmethod
    def _check_top_k(cls, v: Any) -> int | None:
        if v is None:
            return None
        val = _reject_bool_int(v)
        if val < 1:
            raise ValueError("top_k must be >= 1")
        return val


class GetEntityArgs(_StrictArgsModel):
    name: StrictStr
    source_id: StrictStr = ""


class ListDocumentsArgs(_StrictArgsModel):
    source_id: StrictStr = ""


class OutlineArgs(_StrictArgsModel):
    document_id: StrictStr


class GrepArgs(_StrictArgsModel):
    pattern: StrictStr
    limit: int = 20
    source_id: StrictStr = ""

    @field_validator("limit", mode="before")
    @classmethod
    def _check_limit(cls, v: Any) -> int:
        return _reject_bool_int(v)


class ReadArgs(_StrictArgsModel):
    document_id: StrictStr
    offset: int = 1
    limit: int = 120

    @field_validator("offset", "limit", mode="before")
    @classmethod
    def _check_ints(cls, v: Any) -> int:
        return _reject_bool_int(v)


class GetChunkArgs(_StrictArgsModel):
    chunk_id: StrictStr
    source_id: StrictStr = ""


# ── Scope-bound underlying tool handlers ────────────────────────────────


async def handle_list_sources(scope: MCPScope) -> str:
    if not scope.sources:
        return "(Kho tri thức chưa có nguồn dữ liệu.)"
    return "\n".join(f"- {source_title(source)}" for source in scope.sources)


async def handle_search(
    scope: MCPScope,
    query: str,
    top_k: int | None = None,
    source_id: str = "",
) -> str:
    selected = selected_sources(scope, source_id)
    if not selected:
        return (
            "(Không có nguồn dữ liệu để tìm kiếm.)"
            if not source_id
            else "(Nguồn dữ liệu không tồn tại hoặc nằm ngoài phạm vi hiện tại.)"
        )
    normalized = (query or "").strip()
    if not normalized:
        return "(Truy vấn trống.)"
    from sag_api.core.db import SessionLocal

    async with SessionLocal() as session:
        partitioned_ids = await versioned_source_ids(session, [source.id for source in selected])
    strategy_plan = plan_query(normalized, requested_top_k=top_k)
    bounded_top_k = strategy_plan.retrieval_plan.cardinality.effective_n
    sections = []
    canonical_sources = [source for source in selected if source.id in partitioned_ids]
    legacy_sources = [source for source in selected if source.id not in partitioned_ids]
    if canonical_sources:
        canonical = await retrieve_search_unit_sections(
            scope.engine_manager,
            canonical_sources,
            normalized,
            principal=scope.principal,
            top_k=bounded_top_k,
            query_strategy_plan=strategy_plan,
        )
        sections.extend(canonical.sections)
    if legacy_sources:
        legacy = await retrieve_relevant_sections(
            scope.engine_manager,
            legacy_sources,
            normalized,
            top_k=bounded_top_k,
        )
        sections.extend(legacy.sections)
    sections.sort(key=lambda item: item.score, reverse=True)
    return sections_to_text(sections[:bounded_top_k], selected)


async def handle_get_entity(
    scope: MCPScope,
    name: str,
    source_id: str = "",
) -> str:
    selected = selected_sources(scope, source_id)
    if not selected:
        return (
            "(Không có nguồn dữ liệu để tra cứu.)"
            if not source_id
            else "(Nguồn dữ liệu không tồn tại hoặc nằm ngoài phạm vi hiện tại.)"
        )
    target = (name or "").strip()
    if not target:
        return "(Không tìm thấy thực thể này.)"

    from sag_api.core.db import SessionLocal

    async with SessionLocal() as session:
        partitioned_ids = await versioned_source_ids(session, [source.id for source in selected])
    matches = []
    canonical_sources = [source for source in selected if source.id in partitioned_ids]
    legacy_sources = [source for source in selected if source.id not in partitioned_ids]
    if canonical_sources:
        outcome = await retrieve_search_unit_sections(
            scope.engine_manager,
            canonical_sources,
            target,
            principal=scope.principal,
            query_strategy_plan=plan_query(target),
        )
        if outcome.sections:
            matches.append(sections_to_text(outcome.sections, canonical_sources))

    async def _legacy_entity(source: Source) -> str | None:
        try:
            entities = await scope.engine_manager.list_entities(
                source.sag_source_config_id, source=source, limit=200
            )
            lowered = target.lower()
            entity = next((item for item in entities if (item.name or "").lower() == lowered), None)
            entity = entity or next((item for item in entities if lowered in (item.name or "").lower()), None)
            if entity is None:
                return None
            snippets = await scope.engine_manager.entity_context(
                source.sag_source_config_id, entity.id, source=source, limit=6
            )
            body = "\n\n".join(snippets) if snippets else (entity.description or "")
            prefix = f"Nguồn: {source_title(source)}\n" if len(selected) > 1 else ""
            return f"{prefix}Thực thể “{entity.name}” ({entity.type}):\n{body}".strip()
        except (ApiError, SagError, httpx.HTTPError, TimeoutError, OSError, SQLAlchemyError) as exc:
            log.warning(
                "MCP legacy get_entity failed source=%s error_type=%s",
                source.id,
                type(exc).__name__,
            )
            return None

    legacy_matches = await asyncio.gather(*(_legacy_entity(source) for source in legacy_sources))
    matches.extend(item for item in legacy_matches if item)
    return "\n\n".join(matches) if matches else "(Không tìm thấy thực thể này.)"


async def handle_list_documents(scope: MCPScope, source_id: str = "") -> str:
    selected = selected_sources(scope, source_id)
    if not selected:
        return (
            "(Kho tri thức chưa có nguồn dữ liệu.)"
            if not source_id
            else "(Nguồn dữ liệu không tồn tại hoặc nằm ngoài phạm vi hiện tại.)"
        )
    from sag_api.core.db import SessionLocal
    from sag_api.services.source_service import list_authorized_documents

    source_ids = [source.id for source in selected]
    async with SessionLocal() as session:
        documents = await list_authorized_documents(
            session, principal=scope.principal, source_ids=source_ids
        )
    documents.sort(key=lambda document: (document.created_at, document.id))
    if not documents:
        return "(Kho tri thức chưa có tài liệu.)"
    by_source: dict[str, list[Document]] = {item.id: [] for item in selected}
    for document in documents:
        by_source.setdefault(document.source_id, []).append(document)
    blocks = []
    for source in selected:
        rows = by_source.get(source.id) or []
        if not rows:
            continue
        lines = []
        for document in rows:
            status = getattr(document.status, "value", document.status)
            lines.append(
                f"- {document.filename} · id={document.id} · {status} · "
                f"{document.chunk_count} đoạn"
            )
        header = f"## {source_title(source)}\n" if len(selected) > 1 else ""
        blocks.append(header + "\n".join(lines))
    return "\n\n".join(blocks)


async def handle_outline(scope: MCPScope, document_id: str) -> str:
    match = await document_in_scope(scope, document_id)
    if match is None:
        return "(Không tìm thấy tài liệu này.)"
    document, source = match

    from sag_api.core.db import SessionLocal
    from sag_api.services.document_service import resolve_document_canonical_outline

    async with SessionLocal() as session:
        is_versioned = source.id in await versioned_source_ids(session, [source.id])
        if is_versioned:
            rows = await resolve_document_canonical_outline(
                session,
                document=document,
                principal=scope.principal,
            )
            if not rows:
                return "(Chưa có mục lục; tài liệu có thể vẫn đang được xử lý.)"
            return "\n".join(
                f"{row['rank']:>3}. {row['heading'] or '(Đoạn không có tiêu đề)'}"
                f"（chunk_id={row['chunk_id']}）"
                for row in rows
            )

    if not document.sag_source_id:
        return "(Chưa có mục lục; tài liệu có thể vẫn đang được xử lý.)"
    rows = await scope.engine_manager.list_chunk_headings(
        source.sag_source_config_id,
        source=source,
        doc_sag_id=document.sag_source_id,
    )
    if not rows:
        return "(Chưa có mục lục; tài liệu có thể vẫn đang được xử lý.)"
    return "\n".join(
        f"{row['rank']:>3}. {row['heading'] or '(Đoạn không có tiêu đề)'}"
        f"（chunk_id={row['chunk_id']}）"
        for row in rows
    )


async def handle_grep(
    scope: MCPScope,
    pattern: str,
    limit: int = 20,
    source_id: str = "",
) -> str:
    selected = selected_sources(scope, source_id)
    if not selected:
        return (
            "(Không có nguồn dữ liệu để tra cứu.)"
            if not source_id
            else "(Nguồn dữ liệu không tồn tại hoặc nằm ngoài phạm vi hiện tại.)"
        )
    needle = (pattern or "").strip()
    if not needle:
        return "(Chuỗi tìm kiếm trống.)"
    bounded_limit = max(1, min(limit, 100))

    from sag_api.core.db import SessionLocal
    from sag_api.services.search_unit_retrieval_service import grep_search_unit_blocks

    async with SessionLocal() as session:
        partitioned_ids = await versioned_source_ids(session, [source.id for source in selected])
    blocks_by_source: list[list[str]] = []
    canonical_sources = [source for source in selected if source.id in partitioned_ids]
    legacy_sources = [source for source in selected if source.id not in partitioned_ids]
    for source in canonical_sources:
        async with SessionLocal() as session:
            matches = await grep_search_unit_blocks(
                session,
                [source],
                needle,
                principal=scope.principal,
                limit=bounded_limit,
            )
        source_line = f"Nguồn: {source_title(source)}\n" if len(selected) > 1 else ""
        blocks_by_source.append([
            f"{match.section_path or 'Đoạn không có tiêu đề'} (chunk_id={match.id})\n"
            f"{source_line}{match.normalized_text}"
            for match in matches
        ])

    async def _legacy_grep(source: Source) -> list[dict]:
        try:
            return await scope.engine_manager.grep_chunks(
                source.sag_source_config_id, needle, source=source, limit=bounded_limit
            )
        except (ApiError, SagError, httpx.HTTPError, TimeoutError, OSError, SQLAlchemyError) as exc:
            log.warning(
                "MCP legacy grep failed source=%s error_type=%s",
                source.id,
                type(exc).__name__,
            )
            return []

    results = await asyncio.gather(*(_legacy_grep(source) for source in legacy_sources))
    for source, rows in zip(legacy_sources, results, strict=True):
        source_line = f"Nguồn: {source_title(source)}\n" if len(selected) > 1 else ""
        blocks_by_source.append([
            f"{row['heading'] or 'Đoạn không có tiêu đề'} (chunk_id={row['chunk_id']})\n"
            f"{source_line}{row['snippet']}"
            for row in rows
        ])
    blocks = []
    for rank in range(max((len(items) for items in blocks_by_source), default=0)):
        for source_blocks in blocks_by_source:
            if rank < len(source_blocks):
                blocks.append(source_blocks[rank])
                if len(blocks) == bounded_limit:
                    break
        if len(blocks) == bounded_limit:
            break
    if not blocks:
        return "(Không tìm thấy nội dung khớp.)"
    return "\n\n".join(f"[{index}] {block}" for index, block in enumerate(blocks[:bounded_limit], 1))


async def handle_read(
    scope: MCPScope,
    document_id: str,
    offset: int = 1,
    limit: int = 120,
) -> str:
    match = await document_in_scope(scope, document_id)
    if match is None:
        return "(Không tìm thấy tài liệu này.)"
    document, source = match

    from sag_api.core.db import SessionLocal
    from sag_api.parsing.text import TextDecodingError, is_plain_text_path, read_text_file
    from sag_api.services.document_service import resolve_document_parsed_markdown

    storage_path = document.storage_path or ""
    file_exists = bool(storage_path and os.path.isfile(storage_path))
    lines: list[str] | None = None

    if not file_exists or not is_plain_text_path(storage_path):
        async with SessionLocal() as session:
            parsed_md = await resolve_document_parsed_markdown(
                session,
                document=document,
                source=source,
                principal=scope.principal,
                engine_manager=scope.engine_manager,
            )
        if parsed_md:
            lines = parsed_md.splitlines(keepends=True)
        elif not file_exists:
            return "(Tệp gốc không tồn tại hoặc đã được dọn dẹp.)"
        else:
            return "(Tài liệu nhị phân chưa có nội dung Markdown đã phân tích.)"
    else:
        def _read_lines_sync(path: str) -> list[str]:
            return read_text_file(path).text.splitlines(keepends=True)

        try:
            lines = await asyncio.to_thread(_read_lines_sync, storage_path)
        except TextDecodingError as exc:
            log.warning(
                "MCP read text decoding failed document_id=%s error_type=%s",
                document.id,
                type(exc).__name__,
            )
            return "(Không nhận diện được mã hóa văn bản của tệp.)"
        except OSError as exc:
            log.warning(
                "MCP read file failed document_id=%s error_type=%s",
                document.id,
                type(exc).__name__,
            )
            return "(Đọc tệp thất bại.)"

    start = max(0, offset - 1)
    page = lines[start : start + max(1, min(limit, 500))]
    if not page:
        return f"(Vượt quá phạm vi: toàn văn có {len(lines)} dòng.)"
    body = "".join(f"{start + index + 1:>5}\t{line}" for index, line in enumerate(page))
    source_line = f"Nguồn: {source_title(source)}\n" if len(scope.sources) > 1 else ""
    return (
        f"{document.filename} · dòng {start + 1}-{start + len(page)} / "
        f"tổng cộng {len(lines)} dòng\n{source_line}{body}"
    )


async def handle_get_chunk(
    scope: MCPScope,
    chunk_id: str,
    source_id: str = "",
) -> str:
    selected = selected_sources(scope, source_id)
    if not selected:
        return (
            "(Không có nguồn dữ liệu để tra cứu.)"
            if not source_id
            else "(Nguồn dữ liệu không tồn tại hoặc nằm ngoài phạm vi hiện tại.)"
        )
    cid = (chunk_id or "").strip()
    if not cid:
        return "(Thiếu chunk_id.)"

    from sag_api.core.db import SessionLocal
    from sag_api.services.search_unit_retrieval_service import get_search_unit_citation

    partitioned_ids: set[str] = set()
    found = None
    async with SessionLocal() as session:
        partitioned_ids = await versioned_source_ids(session, [source.id for source in selected])
        for source in selected:
            citation = await get_search_unit_citation(
                session,
                source=source,
                principal=scope.principal,
                search_unit_id=cid,
                engine_manager=scope.engine_manager,
            )
            if citation is not None:
                found = (source, citation)
                break
    if found is None:
        legacy_sources = [source for source in selected if source.id not in partitioned_ids]

        async def _one(source: Source):
            try:
                chunk = await scope.engine_manager.get_chunk(
                    source.sag_source_config_id, cid, source=source
                )
                return source, chunk
            except (ApiError, SagError, httpx.HTTPError, TimeoutError, OSError, SQLAlchemyError) as exc:
                log.warning(
                    "MCP legacy get_chunk failed source=%s error_type=%s",
                    source.id,
                    type(exc).__name__,
                )
                return source, None

        results = await asyncio.gather(*(_one(source) for source in legacy_sources))
        legacy = next(((source, chunk) for source, chunk in results if chunk is not None), None)
        found = legacy
    if found is None:
        return "(Không tìm thấy đoạn này.)"
    source, chunk = found
    if isinstance(chunk, dict):
        heading = str(chunk.get("heading") or "").strip()
        content = str(chunk.get("content") or "")
        body = f"{heading}\n\n{content}".strip() if heading else content
        return f"Nguồn: {source_title(source)}\n\n{body}" if len(selected) > 1 else body
    heading = (chunk.heading or "").strip()
    body = f"{heading}\n\n{chunk.content}".strip() if heading else chunk.content
    return f"Nguồn: {source_title(source)}\n\n{body}" if len(selected) > 1 else body


# ── Tool Registry & Zero-Hardcode Catalog Discovery ────────────────────


@dataclass(frozen=True)
class MCPKnowledgeToolSpec:
    name: str
    label: str
    description: str
    category: Literal["discovery", "search", "document_read"]
    signature: str
    returns_hint: str
    input_model: type[BaseModel]
    handler: Callable[..., Awaitable[str]]


KNOWLEDGE_TOOL_SPECS: tuple[MCPKnowledgeToolSpec, ...] = (
    MCPKnowledgeToolSpec(
        name="list_sources",
        label=MCP_TOOL_LABELS["list_sources"],
        description=MCP_TOOL_DESCRIPTIONS["list_sources"],
        category="discovery",
        signature="async def list_sources() -> str",
        returns_hint="Formatted bullet list of authorized knowledge sources with their source_id values.",
        input_model=ListSourcesArgs,
        handler=handle_list_sources,
    ),
    MCPKnowledgeToolSpec(
        name="list_documents",
        label=MCP_TOOL_LABELS["list_documents"],
        description=MCP_TOOL_DESCRIPTIONS["list_documents"],
        category="discovery",
        signature="async def list_documents(source_id: str = '') -> str",
        returns_hint="Documents sorted by creation time with document id, processing status, and chunk count.",
        input_model=ListDocumentsArgs,
        handler=handle_list_documents,
    ),
    MCPKnowledgeToolSpec(
        name="search",
        label=MCP_TOOL_LABELS["search"],
        description=MCP_TOOL_DESCRIPTIONS["search"],
        category="search",
        signature="async def search(query: str, top_k: int | None = None, source_id: str = '') -> str",
        returns_hint="Ranked evidence passages labeled [1], [2], ... with headings, chunk_id, and source provenance.",
        input_model=SearchArgs,
        handler=handle_search,
    ),
    MCPKnowledgeToolSpec(
        name="get_entity",
        label=MCP_TOOL_LABELS["get_entity"],
        description=MCP_TOOL_DESCRIPTIONS["get_entity"],
        category="search",
        signature="async def get_entity(name: str, source_id: str = '') -> str",
        returns_hint="Entity context and evidence sections mentioning the target person, org, or concept.",
        input_model=GetEntityArgs,
        handler=handle_get_entity,
    ),
    MCPKnowledgeToolSpec(
        name="grep",
        label=MCP_TOOL_LABELS["grep"],
        description=MCP_TOOL_DESCRIPTIONS["grep"],
        category="search",
        signature="async def grep(pattern: str, limit: int = 20, source_id: str = '') -> str",
        returns_hint="Exact literal text matches (1..100) with chunk_id and surrounding content.",
        input_model=GrepArgs,
        handler=handle_grep,
    ),
    MCPKnowledgeToolSpec(
        name="outline",
        label=MCP_TOOL_LABELS["outline"],
        description=MCP_TOOL_DESCRIPTIONS["outline"],
        category="document_read",
        signature="async def outline(document_id: str) -> str",
        returns_hint="Ordered section headings and chunk_id entries for a document.",
        input_model=OutlineArgs,
        handler=handle_outline,
    ),
    MCPKnowledgeToolSpec(
        name="read",
        label=MCP_TOOL_LABELS["read"],
        description=MCP_TOOL_DESCRIPTIONS["read"],
        category="document_read",
        signature="async def read(document_id: str, offset: int = 1, limit: int = 120) -> str",
        returns_hint="Numbered text lines (up to 500 per call) from the original or parsed Markdown document.",
        input_model=ReadArgs,
        handler=handle_read,
    ),
    MCPKnowledgeToolSpec(
        name="get_chunk",
        label=MCP_TOOL_LABELS["get_chunk"],
        description=MCP_TOOL_DESCRIPTIONS["get_chunk"],
        category="document_read",
        signature="async def get_chunk(chunk_id: str, source_id: str = '') -> str",
        returns_hint="Full heading and content of a single chunk identified by chunk_id.",
        input_model=GetChunkArgs,
        handler=handle_get_chunk,
    ),
)

KNOWLEDGE_TOOL_SPECS_BY_NAME: dict[str, MCPKnowledgeToolSpec] = {
    spec.name: spec for spec in KNOWLEDGE_TOOL_SPECS
}


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn").casefold()


def search_knowledge_tools(query: str = "") -> tuple[list[MCPKnowledgeToolSpec], bool]:
    """Return matching knowledge tool specs.

    Empty query always returns the full catalog of 8 tools (never gated behind
    rigid keyword regexes). Non-empty query scores tools cleanly and falls back
    to the full index when nothing matches strictly.
    """
    needle = (query or "").strip()
    if not needle:
        return list(KNOWLEDGE_TOOL_SPECS), True

    tokens = [t for t in _strip_accents(needle).replace("_", " ").split() if t]
    if not tokens:
        return list(KNOWLEDGE_TOOL_SPECS), True

    scored: list[tuple[int, MCPKnowledgeToolSpec]] = []
    for spec in KNOWLEDGE_TOOL_SPECS:
        name_norm = _strip_accents(spec.name).replace("_", " ")
        haystack = _strip_accents(
            f"{spec.name} {spec.label} {spec.description} {spec.category} {spec.signature} {spec.returns_hint}"
        )
        score = 0
        for token in tokens:
            if token == spec.name.casefold():
                score += 20
            elif token in name_norm:
                score += 10
            elif token in haystack:
                score += 4
        if score > 0:
            scored.append((score, spec))

    if not scored:
        return list(KNOWLEDGE_TOOL_SPECS), False
    scored.sort(key=lambda item: item[0], reverse=True)
    return [spec for _, spec in scored], True


def format_knowledge_tool_docs(specs: Iterable[MCPKnowledgeToolSpec]) -> str:
    blocks = []
    for spec in specs:
        blocks.append(
            f"- {spec.signature}\n"
            f"  [{spec.category}] {spec.label}: {spec.description}\n"
            f"  Returns: {spec.returns_hint}"
        )
    return "\n".join(blocks)


def render_compact_index() -> str:
    return "\n".join(f"- {spec.signature} — {spec.label}" for spec in KNOWLEDGE_TOOL_SPECS)


def render_mcp_type_check_stubs() -> str:
    stub_lines = [
        "from typing import Any",
        "async def call_tool(name: str, args: dict[str, Any] | None = None, **kwargs: Any) -> str: ...",
    ]
    for spec in KNOWLEDGE_TOOL_SPECS:
        stub_lines.append(f"{spec.signature}: ...")
    return "\n".join(stub_lines) + "\n"


def build_mcp_tools_descriptor() -> dict[str, Any]:
    """Build shared REST descriptor fields reflecting active CodeMode + legacy capability."""
    from sag_api.core.config import settings

    codemode_active = bool(settings.mcp_codemode_enabled)
    return {
        "mode": "codemode" if codemode_active else "legacy",
        "tools": list(MCP_CODEMODE_TOOL_NAMES if codemode_active else MCP_TOOL_NAMES),
        "tool_details": list(MCP_CODEMODE_TOOL_DETAILS if codemode_active else MCP_TOOL_DETAILS),
        "underlying_tools": list(MCP_TOOL_NAMES),
        "underlying_tool_details": list(MCP_TOOL_DETAILS),
        "legacy_mode_enabled": bool(settings.mcp_legacy_mode_enabled),
    }
