"""Typed ProbeAPI wrapping existing SAG retrieval, lineage, catalog, and operational capabilities.

7 core v1 probes (I6):
  semantic, exact_grep, expand, read_section, catalog, lineage_check, delegate_react
Plus lazy orient probes:
  topic_route, known_conflicts, outline, entity_hop
"""

from __future__ import annotations

import unicodedata
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from sag_api.core.logging import get_logger
from sag_api.cortex.state import LineageEdge, ProbeKind
from sag_api.sag import RetrievedSection, SearchOutcome
from sag_api.services.evidence_service import has_traceable_locator
from sag_api.tools.base import ToolContext

log = get_logger("cortex.probes")


@dataclass
class ProbeResult:
    kind: ProbeKind
    sections: list[RetrievedSection] = field(default_factory=list)
    lineage_edges: list[LineageEdge] = field(default_factory=list)
    catalog_items: list[dict[str, Any]] = field(default_factory=list)
    topic_nodes: list[dict[str, Any]] = field(default_factory=list)
    known_conflicts: list[dict[str, Any]] = field(default_factory=list)
    operational_records: dict[str, dict[str, Any]] = field(default_factory=dict)
    operational_answer: str = ""
    stats: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False
    degraded: bool = False
    degraded_reason: str | None = None
    error: str | None = None


def _parse_as_of(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=UTC)
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except ValueError:
        pass
    try:
        from sag_api.services.temporal_date_parser import extract_as_of_datetime

        return extract_as_of_datetime(text)
    except Exception:  # noqa: BLE001
        return None


class ProbeAPI:
    """Single typed interface over SAG knowledge & operational primitives."""

    def __init__(
        self,
        *,
        host_context: ToolContext,
        session_factory: Callable[[], Any] | None = None,
        retrieve_fn: Callable[..., Awaitable[SearchOutcome]] | None = None,
        grep_fn: Callable[..., Awaitable[list[RetrievedSection]]] | None = None,
        expand_fn: Callable[..., Awaitable[Any]] | None = None,
        read_section_fn: Callable[..., Awaitable[Any]] | None = None,
        catalog_fn: Callable[..., Awaitable[list[Any]]] | None = None,
        lineage_fn: Callable[..., Awaitable[tuple[list[dict[str, Any]], list[RetrievedSection]]]] | None = None,
        delegate_react_fn: Callable[..., Awaitable[ProbeResult]] | None = None,
        known_conflicts_fn: Callable[..., Awaitable[list[Any]]] | None = None,
    ) -> None:
        self.ctx = host_context
        self._session_factory = session_factory
        self._retrieve_fn = retrieve_fn
        self._grep_fn = grep_fn
        self._expand_fn = expand_fn
        self._read_section_fn = read_section_fn
        self._catalog_fn = catalog_fn
        self._lineage_fn = lineage_fn
        self._delegate_react_fn = delegate_react_fn
        self._known_conflicts_fn = known_conflicts_fn

    def _get_session_factory(self) -> Callable[[], Any]:
        if self._session_factory is not None:
            return self._session_factory
        import sag_api.core.db as core_db

        return core_db.SessionLocal

    def _source_by_id(self) -> dict[str, Any]:
        return {str(s.id): s for s in self.ctx.sources if getattr(s, "id", None)}

    async def semantic(
        self,
        *,
        query: str,
        mode: str | None = None,
        temporal_mode: str | None = None,
        as_of: datetime | str | None = None,
        entities: Sequence[str] = (),
        subqueries: Sequence[str] = (),
        documents: Sequence[str] = (),
        top_k: int = 8,
    ) -> ProbeResult:
        cleaned_query = unicodedata.normalize("NFC", (query or "").strip())
        if not cleaned_query or not self.ctx.sources:
            return ProbeResult(kind=ProbeKind.SEMANTIC)

        from sag_api.services.query_strategy_planner import plan_query
        from sag_api.services.retrieval_plan import (
            FieldPredicate,
            rebuild_retrieval_plan_with_top_k,
        )
        from sag_api.services.search_unit_retrieval_service import retrieve_search_unit_sections

        limit = max(1, min(30, int(top_k)))
        plan_kwargs: dict[str, Any] = {"route_decision": self.ctx.route_decision}
        if mode:
            plan_kwargs["requested_mode"] = mode
        if temporal_mode:
            plan_kwargs["temporal_mode"] = temporal_mode
        parsed_as_of = _parse_as_of(as_of)
        if parsed_as_of is not None:
            plan_kwargs["as_of"] = parsed_as_of
        if entities:
            plan_kwargs["entities"] = tuple(str(e).strip() for e in entities if str(e).strip())[:10]
        if subqueries:
            plan_kwargs["subqueries"] = tuple(str(sq).strip() for sq in subqueries if str(sq).strip())[:3]
        doc_filters = tuple(str(d).strip() for d in (documents or ()) if str(d).strip())[:10]
        if len(doc_filters) == 1:
            plan_kwargs["constraints"] = (
                FieldPredicate(field="document_name", op="contains", value=doc_filters[0]),
            )

        auto_plan = plan_query(cleaned_query, **plan_kwargs)
        eff_plan = replace(
            auto_plan,
            retrieval_plan=rebuild_retrieval_plan_with_top_k(auto_plan.retrieval_plan, limit),
        )

        retrieve_callable = self._retrieve_fn or retrieve_search_unit_sections
        outcome = await retrieve_callable(
            self.ctx.engine_manager,
            self.ctx.sources,
            cleaned_query,
            principal=self.ctx.principal,
            top_k=limit,
            query_strategy_plan=eff_plan,
        )
        sections = [
            sec
            for sec in (outcome.sections or [])
            if sec.canonical_evidence_verified and has_traceable_locator(sec)
        ]
        if len(doc_filters) > 1 and sections:
            folded = tuple(unicodedata.normalize("NFC", f).casefold() for f in doc_filters)
            sections = [
                sec
                for sec in sections
                if any(
                    flt in unicodedata.normalize("NFC", str(sec.document_name or "")).casefold()
                    for flt in folded
                )
            ]

        return ProbeResult(
            kind=ProbeKind.SEMANTIC,
            sections=sections,
            stats=dict(outcome.stats or {}),
        )

    async def exact_grep(
        self,
        *,
        pattern: str,
        documents: Sequence[str] = (),
        limit: int = 12,
    ) -> ProbeResult:
        cleaned = (pattern or "").strip()
        if not cleaned or not self.ctx.sources or self.ctx.principal is None:
            return ProbeResult(kind=ProbeKind.EXACT_GREP)

        cap = max(1, min(20, int(limit)))
        if self._grep_fn is not None:
            sections = await self._grep_fn(
                self.ctx.sources,
                cleaned,
                principal=self.ctx.principal,
                limit=cap,
                document_filters=tuple(documents or ()),
            )
        else:
            from sag_api.services.search_unit_retrieval_service import grep_search_unit_sections

            sf = self._get_session_factory()
            async with sf() as session:
                sections = await grep_search_unit_sections(
                    session,
                    self.ctx.sources,
                    cleaned,
                    principal=self.ctx.principal,
                    limit=cap,
                    document_filters=tuple(documents or ()),
                )
        verified = [
            sec for sec in (sections or []) if sec.canonical_evidence_verified and has_traceable_locator(sec)
        ]
        return ProbeResult(
            kind=ProbeKind.EXACT_GREP,
            sections=verified,
            stats={"pattern": cleaned, "match_count": len(verified)},
        )

    async def expand(
        self,
        *,
        unit_id: str,
        before: int = 2,
        after: int = 2,
    ) -> ProbeResult:
        uid = (unit_id or "").strip()
        if not uid or not self.ctx.sources:
            return ProbeResult(kind=ProbeKind.EXPAND)
        source_by_id = self._source_by_id()
        if self._expand_fn is not None:
            res = await self._expand_fn(
                search_unit_id=uid,
                authorized_source_ids=set(source_by_id),
                source_by_id=source_by_id,
                before_blocks=before,
                after_blocks=after,
            )
        else:
            from sag_api.services.context_expansion_service import expand_search_unit_window

            sf = self._get_session_factory()
            async with sf() as session:
                res = await expand_search_unit_window(
                    session,
                    search_unit_id=uid,
                    authorized_source_ids=set(source_by_id),
                    source_by_id=source_by_id,
                    before_blocks=before,
                    after_blocks=after,
                )
        if res is None or not getattr(res, "section", None):
            return ProbeResult(kind=ProbeKind.EXPAND)
        sec = res.section
        if not (sec.canonical_evidence_verified and has_traceable_locator(sec)):
            return ProbeResult(kind=ProbeKind.EXPAND)
        return ProbeResult(
            kind=ProbeKind.EXPAND,
            sections=[sec],
            truncated=bool(getattr(res, "truncated", False)),
            stats={"unit_id": uid, "total_blocks": int(getattr(res, "total_blocks", 1))},
        )

    async def read_section(
        self,
        *,
        document: str,
        section: str | None = None,
        page: int | None = None,
    ) -> ProbeResult:
        doc_q = (document or "").strip()
        if not doc_q or not self.ctx.sources:
            return ProbeResult(kind=ProbeKind.READ_SECTION)
        source_by_id = self._source_by_id()
        if self._read_section_fn is not None:
            res = await self._read_section_fn(
                document_query=doc_q,
                authorized_source_ids=set(source_by_id),
                source_by_id=source_by_id,
                section_query=section,
                page_no=page,
            )
        else:
            from sag_api.services.context_expansion_service import read_document_section

            sf = self._get_session_factory()
            async with sf() as session:
                res = await read_document_section(
                    session,
                    document_query=doc_q,
                    authorized_source_ids=set(source_by_id),
                    source_by_id=source_by_id,
                    section_query=section,
                    page_no=page,
                )
        if res is None or not getattr(res, "section", None):
            return ProbeResult(kind=ProbeKind.READ_SECTION)
        sec = res.section
        if not (sec.canonical_evidence_verified and has_traceable_locator(sec)):
            return ProbeResult(kind=ProbeKind.READ_SECTION)
        return ProbeResult(
            kind=ProbeKind.READ_SECTION,
            sections=[sec],
            truncated=bool(getattr(res, "truncated", False)),
            stats={"document": doc_q, "section": section or "", "page": page},
        )

    async def catalog(
        self,
        *,
        filter_query: str | None = None,
        limit: int = 50,
    ) -> ProbeResult:
        if not self.ctx.sources:
            return ProbeResult(kind=ProbeKind.CATALOG)
        source_by_id = self._source_by_id()
        if self._catalog_fn is not None:
            items = await self._catalog_fn(
                authorized_source_ids=set(source_by_id),
                source_by_id=source_by_id,
                filter_query=filter_query,
                limit=limit,
            )
        else:
            from sag_api.services.context_expansion_service import list_authorized_documents

            sf = self._get_session_factory()
            async with sf() as session:
                items = await list_authorized_documents(
                    session,
                    authorized_source_ids=set(source_by_id),
                    source_by_id=source_by_id,
                    filter_query=filter_query,
                    limit=limit,
                )

        from sag_api.cortex.narrator import friendly_doc_title

        catalog_dicts: list[dict[str, Any]] = []
        sections: list[RetrievedSection] = []
        for idx, item in enumerate(items or (), start=1):
            src = source_by_id.get(str(item.source_id))
            first_heading = item.top_headings[0] if item.top_headings else None
            display_title = friendly_doc_title(item.filename, first_heading)
            headings_part = f" | Mục chính: {', '.join(item.top_headings)}" if item.top_headings else ""
            pages_part = f" ({item.page_count} trang)" if item.page_count > 0 else ""
            content = f"Tài liệu: {display_title} (file: {item.filename}){pages_part}{headings_part}"
            catalog_dicts.append(
                {
                    "document_id": item.document_id,
                    "document_version_id": item.document_version_id,
                    "source_id": item.source_id,
                    "filename": item.filename,
                    "display_title": display_title,
                    "version_no": item.version_no,
                    "page_count": item.page_count,
                    "authority_tier": item.authority_tier,
                    "effective_from": item.effective_from.isoformat() if item.effective_from else None,
                    "top_headings": list(item.top_headings),
                }
            )
            sections.append(
                RetrievedSection(
                    chunk_id=f"doc:{item.document_version_id}",
                    search_unit_id=f"doc:{item.document_version_id}",
                    heading=display_title,
                    content=content,
                    score=1.0,
                    rank=idx,
                    source_id=item.source_id,
                    source_config_id=str(getattr(src, "sag_source_config_id", "") or ""),
                    document_id=item.document_id,
                    document_version_id=item.document_version_id,
                    document_name=item.filename,
                    version_no=item.version_no,
                    page_from=1,
                    page_to=max(1, int(item.page_count or 1)),
                    anchor="p1:doc",
                    canonical_evidence_verified=True,
                    authority_tier=item.authority_tier,
                    effective_from=item.effective_from,
                )
            )
        return ProbeResult(
            kind=ProbeKind.CATALOG,
            sections=sections,
            catalog_items=catalog_dicts,
            stats={"ready_documents": len(catalog_dicts)},
        )

    async def lineage_check(
        self,
        *,
        unit_ids: Sequence[str] = (),
        version_ids: Sequence[str] = (),
        limit: int = 12,
    ) -> ProbeResult:
        if not self.ctx.sources or self.ctx.principal is None:
            return ProbeResult(kind=ProbeKind.LINEAGE_CHECK)
        if not unit_ids and not version_ids:
            return ProbeResult(kind=ProbeKind.LINEAGE_CHECK)

        if self._lineage_fn is not None:
            raw_edges, raw_sections = await self._lineage_fn(
                self.ctx.sources,
                principal=self.ctx.principal,
                unit_ids=tuple(unit_ids),
                version_ids=tuple(version_ids),
                limit=limit,
            )
        else:
            from sag_api.services.search_unit_retrieval_service import query_unit_lineage

            sf = self._get_session_factory()
            async with sf() as session:
                raw_edges, raw_sections = await query_unit_lineage(
                    session,
                    self.ctx.sources,
                    principal=self.ctx.principal,
                    unit_ids=tuple(unit_ids),
                    version_ids=tuple(version_ids),
                    limit=limit,
                )

        edges = [
            LineageEdge(
                edge_type=str(e.get("edge_type") or ""),
                source_unit_id=str(e.get("source_unit_id") or ""),
                target_unit_id=str(e.get("target_unit_id") or ""),
                source_version_id=str(e.get("source_version_id") or ""),
                target_version_id=str(e.get("target_version_id") or ""),
                source_document=str(e.get("source_document") or ""),
                target_document=str(e.get("target_document") or ""),
            )
            for e in (raw_edges or ())
            if isinstance(e, Mapping)
        ]
        verified = [
            sec for sec in (raw_sections or ()) if sec.canonical_evidence_verified and has_traceable_locator(sec)
        ]
        return ProbeResult(
            kind=ProbeKind.LINEAGE_CHECK,
            sections=verified,
            lineage_edges=edges,
            stats={"edge_count": len(edges), "hydrated_count": len(verified)},
        )

    async def delegate_react(
        self,
        *,
        goal: str,
        llm: Any = None,
        operational_catalog: Any = None,
        operational_ipc: Any = None,
        sandbox_runner: Any = None,
        max_turns: int = 4,
        expect_write: bool = False,
    ) -> ProbeResult:
        """Delegate narrow operational read/compute/write-proposal tasks to AgentRuntime + ExecuteCodeTool."""
        if self._delegate_react_fn is not None:
            return await self._delegate_react_fn(goal=goal, max_turns=max_turns)

        if not (
            self.ctx.run_capability
            and llm is not None
            and operational_catalog is not None
            and operational_ipc is not None
            and sandbox_runner is not None
        ):
            return ProbeResult(
                kind=ProbeKind.DELEGATE_REACT,
                degraded=True,
                degraded_reason="operational_plane_unavailable",
            )

        from sag_agent import Agent as RuntimeAgent
        from sag_agent import AgentRuntime, EventType
        from sag_agent.tools import AgentTool, ToolSpec
        from sag_agent.types import ToolResult as RtToolResult
        from sag_api.tools.codemode import ExecuteCodeTool, SearchToolsTool

        allow_personal = self.ctx.channel_profile != "meeting_voice"
        exec_tool = ExecuteCodeTool(
            catalog=operational_catalog,
            ipc_client=operational_ipc,
            sandbox_runner=sandbox_runner,
            allow_personal=allow_personal,
        )
        search_tool = SearchToolsTool(catalog=operational_catalog)

        def _wrap(host_tool: Any) -> AgentTool:
            async def _run(arguments: Mapping[str, Any], _rt_ctx: Any) -> RtToolResult:
                res = await host_tool.invoke(dict(arguments), self.ctx)
                return RtToolResult(content=res.content, details=res.data)

            return AgentTool(
                spec=ToolSpec(
                    name=host_tool.meta.name,
                    description=host_tool.meta.description,
                    parameters=host_tool.meta.parameters,
                    capabilities=host_tool.meta.capabilities,
                ),
                executor=_run,
            )

        matched_specs = operational_catalog.select_planning_signatures(
            goal,
            project_scoped=bool(self.ctx.operational_project_id),
            allow_personal=allow_personal,
            limit=24,
        )
        sig_lines = "\n".join(operational_catalog.render_tool_signature(s) for s in matched_specs)
        proj_hint = (
            f'projectId hiện tại: "{self.ctx.operational_project_id}". '
            if self.ctx.operational_project_id
            else ""
        )
        write_directive = (
            " Đây là yêu cầu THAO TÁC GHI (tạo/cập nhật): BẮT BUỘC gọi công cụ ghi tương ứng "
            "(ví dụ `continuum_create_task` với các tham số đã có, không cần bỏ qua chỉ vì thiếu assignee tùy chọn) "
            "để hệ thống tạo đề xuất xác nhận (proposal) cho người dùng duyệt."
            if expect_write
            else ""
        )
        messages = [
            {
                "role": "system",
                "content": (
                    f"Bạn là đặc vụ thực thi vận hành hẹp. {proj_hint}"
                    "Dùng DUY NHẤT 1 lệnh `execute_code` với `import asyncio` và `await asyncio.gather(...)` "
                    "để lấy toàn bộ dữ liệu thật song song (nếu có câu hỏi về người phụ trách/thành viên/thống kê, "
                    "BẮT BUỘC gọi kèm `continuum_list_project_members` để ánh xạ `assigneeId` sang tên đầy đủ `fullName` "
                    "và TỰ TÍNH SẴN bằng Python mọi tổng số, số chưa hoàn thành, phân bổ theo trạng thái/người phụ trách, "
                    "tỷ lệ % (`round(..., 2)`), và danh sách task ưu tiên cao nhất rồi in rõ kết quả có cấu trúc); "
                    "mọi thao tác ghi phải đi qua `execute_code` để tự động tạo đề xuất xác nhận (proposal)."
                    f"{write_directive} "
                    "Gắn đúng mã `[R#]` cho mỗi số liệu lấy từ kết quả công cụ. Không dùng top-level `return`.\n"
                    f"[Operational tools]\n{sig_lines}"
                ),
            },
            {"role": "user", "content": goal},
        ]
        definition = RuntimeAgent(
            name="cortex_ops_delegate",
            model=llm,
            tools=(_wrap(exec_tool), _wrap(search_tool)),
            initial_tool_choice="required",
            max_turns=max(1, min(3 if expect_write else 2, int(max_turns))),
            finalize_on_max_turns=False,
        )
        final_output = ""
        before_count = len(self.ctx.operational_evidence)
        async with AgentRuntime() as rt:
            handle = rt.run(definition, history=messages, context=self.ctx)
            async for ev in handle:
                if ev.type == EventType.TOOL_COMPLETED:
                    # Cortex synthesizes the final prose answer from EvidenceLedger, so once
                    # execute_code has satisfied the goal (or staged a proposal for write goals),
                    # exit immediately instead of burning a throwaway prose turn.
                    ev_name = str(ev.payload.get("name") or "")
                    ev_details = ev.payload.get("details") or {}
                    had_err = bool(
                        isinstance(ev_details, Mapping)
                        and (ev_details.get("error") or ev_details.get("failed"))
                    )
                    done_early = (
                        self.ctx.pending_proposal is not None
                        if expect_write
                        else (
                            len(self.ctx.operational_evidence) > before_count
                            or self.ctx.pending_proposal is not None
                        )
                    )
                    if ev_name == "execute_code" and not had_err and done_early:
                        break
                elif ev.type == EventType.RUN_COMPLETED:
                    final_output = str(ev.payload.get("output") or "")
        return ProbeResult(
            kind=ProbeKind.DELEGATE_REACT,
            operational_records=dict(self.ctx.operational_evidence),
            operational_answer=final_output,
            degraded=bool(self.ctx.operational_degraded),
            degraded_reason=self.ctx.operational_degraded_reason,
            stats={
                "record_count": len(self.ctx.operational_evidence),
                "has_pending_proposal": bool(self.ctx.pending_proposal_id),
            },
        )

    # ── Lazy Orient probes (used selectively by KnowledgeMap) ───────────

    async def known_conflicts(self, *, project_id: str | None) -> ProbeResult:
        if not project_id or self.ctx.principal is None:
            return ProbeResult(kind=ProbeKind.KNOWN_CONFLICTS)
        if not self.ctx.principal.tenant_id or not self.ctx.principal.allowed_partition_ids:
            return ProbeResult(kind=ProbeKind.KNOWN_CONFLICTS)
        try:
            if self._known_conflicts_fn is not None:
                items = await self._known_conflicts_fn(
                    tenant_id=self.ctx.principal.tenant_id,
                    project_id=project_id,
                    allowed_partition_ids=self.ctx.principal.allowed_partition_ids,
                    status_filter="OPEN",
                    limit=20,
                )
            else:
                from sag_api.services.knowledge_conflict_service import list_project_conflicts

                sf = self._get_session_factory()
                async with sf() as session:
                    items = await list_project_conflicts(
                        session,
                        tenant_id=self.ctx.principal.tenant_id,
                        project_id=project_id,
                        allowed_partition_ids=self.ctx.principal.allowed_partition_ids,
                        status_filter="OPEN",
                        limit=20,
                    )
            rows = [
                {
                    "id": str(getattr(c, "id", "")),
                    "status": str(getattr(c, "status", "")),
                    "topic": str(getattr(c, "summary", "") or getattr(c, "conflict_type", "")),
                    "source_doc": str(getattr(c, "source_document_name", "") or ""),
                    "target_doc": str(getattr(c, "target_document_name", "") or ""),
                }
                for c in (items or ())
            ]
            return ProbeResult(kind=ProbeKind.KNOWN_CONFLICTS, known_conflicts=rows)
        except Exception as exc:  # noqa: BLE001
            log.warning("known_conflicts orient probe failed (%s)", type(exc).__name__)
            return ProbeResult(
                kind=ProbeKind.KNOWN_CONFLICTS,
                degraded=True,
                degraded_reason=f"known_conflicts_error:{type(exc).__name__}",
            )

    async def execute_spec(
        self,
        kind: ProbeKind,
        args: Mapping[str, Any],
        *,
        llm: Any = None,
        operational_catalog: Any = None,
        operational_ipc: Any = None,
        sandbox_runner: Any = None,
    ) -> ProbeResult:
        """Dispatch a typed ProbeSpec by ProbeKind."""
        if kind == ProbeKind.SEMANTIC:
            return await self.semantic(
                query=str(args.get("query") or ""),
                mode=args.get("mode"),
                temporal_mode=args.get("temporal_mode"),
                as_of=args.get("as_of"),
                entities=args.get("entities") or (),
                subqueries=args.get("subqueries") or (),
                documents=args.get("documents") or (),
                top_k=int(args.get("top_k") or 8),
            )
        if kind == ProbeKind.EXACT_GREP:
            return await self.exact_grep(
                pattern=str(args.get("pattern") or args.get("query") or ""),
                documents=args.get("documents") or (),
                limit=int(args.get("limit") or 12),
            )
        if kind == ProbeKind.EXPAND:
            return await self.expand(
                unit_id=str(args.get("unit_id") or ""),
                before=int(args.get("before") or 2),
                after=int(args.get("after") or 2),
            )
        if kind == ProbeKind.READ_SECTION:
            return await self.read_section(
                document=str(args.get("document") or ""),
                section=args.get("section"),
                page=args.get("page"),
            )
        if kind == ProbeKind.CATALOG:
            return await self.catalog(
                filter_query=args.get("filter"),
                limit=int(args.get("limit") or 50),
            )
        if kind == ProbeKind.LINEAGE_CHECK:
            return await self.lineage_check(
                unit_ids=args.get("unit_ids") or (),
                version_ids=args.get("version_ids") or (),
                limit=int(args.get("limit") or 12),
            )
        if kind == ProbeKind.DELEGATE_REACT:
            return await self.delegate_react(
                goal=str(args.get("goal") or args.get("query") or ""),
                llm=llm,
                operational_catalog=operational_catalog,
                operational_ipc=operational_ipc,
                sandbox_runner=sandbox_runner,
                max_turns=int(args.get("max_turns") or 4),
                expect_write=bool(args.get("expect_write", False)),
            )
        if kind == ProbeKind.KNOWN_CONFLICTS:
            return await self.known_conflicts(project_id=args.get("project_id"))
        return ProbeResult(
            kind=kind,
            degraded=True,
            degraded_reason=f"unsupported_probe_kind:{kind.value}",
        )
