"""Expose SAG evidence tools through an authorization-scoped MCP request context.

By default, external MCP clients (Cursor, Claude Desktop, IDE agents) receive a
Cloudflare CodeMode interface (`search_tools` + `execute_code`) backed by the
isolated `pydantic-monty` Python sandbox and all 8 underlying SAG knowledge tools.
Legacy 8-tool mode (`mode="legacy"`) is available only when explicitly enabled.
"""

from __future__ import annotations

import asyncio
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field

from sag_api.core.config import settings
from sag_api.mcp.catalog import (
    MCP_CODEMODE_TOOL_DESCRIPTIONS,
    MCP_CODEMODE_TOOL_DETAILS,
    MCP_CODEMODE_TOOL_LABELS,
    MCP_CODEMODE_TOOL_NAMES,
    MCP_TOOL_DESCRIPTIONS,
    MCP_TOOL_DETAILS,
    MCP_TOOL_LABELS,
    MCP_TOOL_NAMES,
    READ_ONLY_TOOL_ANNOTATIONS,
    ChunkId,
    DocumentId,
    MCPScope,
    MCPToolDetail,
    SourceId,
    handle_get_chunk,
    handle_get_entity,
    handle_grep,
    handle_list_documents,
    handle_list_sources,
    handle_outline,
    handle_read,
    handle_search,
    render_compact_index,
    use_scope,
)
from sag_api.mcp.catalog import (
    require_scope as _require_scope,
)
from sag_api.mcp.codemode import execute_knowledge_code, run_search_tools


def build_source_mcp(
    *,
    stateless_http: bool = False,
    transport_security: TransportSecuritySettings | None = None,
    mode: Literal["codemode", "legacy"] | None = None,
) -> FastMCP:
    """Create the scoped Knowledge MCP server (`codemode` by default, optional `legacy`)."""
    resolved_mode: Literal["codemode", "legacy"] = (
        mode if mode is not None else ("codemode" if settings.mcp_codemode_enabled else "legacy")
    )

    if resolved_mode == "codemode":
        mcp = FastMCP(
            "sag-knowledge",
            instructions=(
                "SAG Knowledge MCP (CodeMode): search authorized SAG sources via `search_tools` and "
                "`execute_code` (isolated pydantic-monty Python sandbox). Prefer calling multiple "
                "knowledge functions cleanly in one `execute_code` script using `await asyncio.gather(...)`, "
                "filter/aggregate in Python, and end with a dict/list/str expression (no top-level `return`).\n"
                "Available functions inside `execute_code`:\n"
                + render_compact_index()
            ),
            stateless_http=stateless_http,
            transport_security=transport_security,
        )

        @mcp.tool(
            title=MCP_CODEMODE_TOOL_LABELS["search_tools"],
            description=MCP_CODEMODE_TOOL_DESCRIPTIONS["search_tools"],
            annotations=READ_ONLY_TOOL_ANNOTATIONS,
        )
        async def search_tools(
            query: Annotated[
                str,
                Field(
                    description="Từ khóa (VD: 'search', 'outline', 'chính xác') hoặc '' để liệt kê toàn bộ 8 công cụ tri thức."
                ),
            ] = "",
        ) -> str:
            return run_search_tools(query)

        @mcp.tool(
            title=MCP_CODEMODE_TOOL_LABELS["execute_code"],
            description=MCP_CODEMODE_TOOL_DESCRIPTIONS["execute_code"],
            annotations=READ_ONLY_TOOL_ANNOTATIONS,
        )
        async def execute_code(
            code: Annotated[
                str,
                Field(
                    description=(
                        "Mã Python async chạy trong Monty sandbox gọi các hàm tri thức "
                        "(VD: `res = await search(query='...', top_k=5)`). Kết thúc bằng biểu thức cần trả về, không dùng `return` ở cấp cao nhất."
                    )
                ),
            ],
        ) -> str:
            return await execute_knowledge_code(code)

        return mcp

    mcp = FastMCP(
        "sag-knowledge",
        instructions=(
            "MCP kho tri thức SAG: tìm kiếm trong các nguồn thuộc phạm vi đã được cấp quyền cho lần gọi này; có thể truyền source_id vào công cụ để giới hạn thêm. "
            "Trước tiên dùng list_sources/list_documents để nắm phạm vi tài liệu, sau đó dùng search, grep, outline, "
            "read và get_chunk để lấy bằng chứng có thể trích dẫn. Khi trả lời, hãy dựa trên bằng chứng được đánh số từ search."
        ),
        stateless_http=stateless_http,
        transport_security=transport_security,
    )

    @mcp.tool(
        title=MCP_TOOL_LABELS["list_sources"],
        description=MCP_TOOL_DESCRIPTIONS["list_sources"],
        annotations=READ_ONLY_TOOL_ANNOTATIONS,
    )
    async def list_sources() -> str:
        return await handle_list_sources(_require_scope())

    @mcp.tool(
        title=MCP_TOOL_LABELS["search"],
        description=MCP_TOOL_DESCRIPTIONS["search"],
        annotations=READ_ONLY_TOOL_ANNOTATIONS,
    )
    async def search(
        query: Annotated[str, Field(description="Câu hỏi, chủ đề hoặc từ khóa cần tìm.")],
        top_k: Annotated[
            int | None,
            Field(
                description="Số bằng chứng hoặc tài liệu cần lấy; tự động điều chỉnh theo câu hỏi (mặc định 5 cho câu hỏi chuẩn, tối đa 50 khi liệt kê tài liệu).",
                ge=1,
            ),
        ] = None,
        source_id: SourceId = "",
    ) -> str:
        return await handle_search(_require_scope(), query=query, top_k=top_k, source_id=source_id)

    @mcp.tool(
        title=MCP_TOOL_LABELS["get_entity"],
        description=MCP_TOOL_DESCRIPTIONS["get_entity"],
        annotations=READ_ONLY_TOOL_ANNOTATIONS,
    )
    async def get_entity(
        name: Annotated[
            str,
            Field(description="Tên thực thể như người, tổ chức hoặc khái niệm; hỗ trợ tên đầy đủ hoặc một phần."),
        ],
        source_id: SourceId = "",
    ) -> str:
        return await handle_get_entity(_require_scope(), name=name, source_id=source_id)

    @mcp.tool(
        title=MCP_TOOL_LABELS["list_documents"],
        description=MCP_TOOL_DESCRIPTIONS["list_documents"],
        annotations=READ_ONLY_TOOL_ANNOTATIONS,
    )
    async def list_documents(source_id: SourceId = "") -> str:
        return await handle_list_documents(_require_scope(), source_id=source_id)

    @mcp.tool(
        title=MCP_TOOL_LABELS["outline"],
        description=MCP_TOOL_DESCRIPTIONS["outline"],
        annotations=READ_ONLY_TOOL_ANNOTATIONS,
    )
    async def outline(document_id: DocumentId) -> str:
        return await handle_outline(_require_scope(), document_id=document_id)

    @mcp.tool(
        title=MCP_TOOL_LABELS["grep"],
        description=MCP_TOOL_DESCRIPTIONS["grep"],
        annotations=READ_ONLY_TOOL_ANNOTATIONS,
    )
    async def grep(
        pattern: Annotated[
            str,
            Field(description="Văn bản cần tìm chính xác trong nội dung gốc; phù hợp với tên riêng, mã số, cụm từ cố định và mã nguồn."),
        ],
        limit: Annotated[
            int,
            Field(description="Số kết quả khớp tối đa; mặc định 20, máy chủ giới hạn trong khoảng 1–100."),
        ] = 20,
        source_id: SourceId = "",
    ) -> str:
        return await handle_grep(_require_scope(), pattern=pattern, limit=limit, source_id=source_id)

    @mcp.tool(
        title=MCP_TOOL_LABELS["read"],
        description=MCP_TOOL_DESCRIPTIONS["read"],
        annotations=READ_ONLY_TOOL_ANNOTATIONS,
    )
    async def read(
        document_id: DocumentId,
        offset: Annotated[
            int,
            Field(description="Bắt đầu đọc từ dòng nào; dòng đầu tiên là 1, mặc định 1."),
        ] = 1,
        limit: Annotated[
            int,
            Field(description="Số dòng cần đọc trong lần này; mặc định 120, máy chủ trả về tối đa 500 dòng."),
        ] = 120,
    ) -> str:
        return await handle_read(_require_scope(), document_id=document_id, offset=offset, limit=limit)

    @mcp.tool(
        title=MCP_TOOL_LABELS["get_chunk"],
        description=MCP_TOOL_DESCRIPTIONS["get_chunk"],
        annotations=READ_ONLY_TOOL_ANNOTATIONS,
    )
    async def get_chunk(chunk_id: ChunkId, source_id: SourceId = "") -> str:
        return await handle_get_chunk(_require_scope(), chunk_id=chunk_id, source_id=source_id)

    return mcp


_singleton: FastMCP | None = None


def get_source_mcp() -> FastMCP:
    """Trả về MCP server dùng chung cho lời gọi stdio hoặc trong tiến trình."""
    global _singleton
    if _singleton is None:
        _singleton = build_source_mcp()
    return _singleton


async def serve_stdio(source_id: str | None = None) -> None:
    """Disable stdio until each MCP call can carry a current signed principal."""
    del source_id
    raise SystemExit(
        "SAG MCP stdio is disabled: a process-wide Source ID is not an authorization grant; "
        "use the authenticated HTTP transport with a current Continuum principal assertion."
    )


def _main() -> None:
    import os

    source_id = os.environ.get("SAG_MCP_SOURCE_ID", "").strip() or None
    asyncio.run(serve_stdio(source_id))


__all__ = [
    "MCP_CODEMODE_TOOL_DETAILS",
    "MCP_CODEMODE_TOOL_NAMES",
    "MCP_TOOL_DETAILS",
    "MCP_TOOL_NAMES",
    "MCPScope",
    "MCPToolDetail",
    "build_source_mcp",
    "get_source_mcp",
    "serve_stdio",
    "use_scope",
]

if __name__ == "__main__":
    _main()
