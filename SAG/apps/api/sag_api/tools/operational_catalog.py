"""Operational tool catalog cache, compact index renderer, stub builder, and search."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from sag_api.tools.operational_ipc import OperationalIpcClient

WritePolicy = Literal["read", "safe_write", "confirm"]

# Hard defense-in-depth denylist preventing recursive AI calls, large binary uploads,
# and org-wide write tools that are always rejected under project-scoped Operational IPC.
OPERATIONAL_TOOL_DENYLIST: frozenset[str] = frozenset(
    {
        "continuum_search_knowledge",
        "continuum_ask_knowledge",
        "continuum_chat",
        "continuum_upload_document_file",
        "continuum_create_project",
    }
)

# Narrow allowlist of low-blast-radius non-destructive single writes.
SAFE_WRITE_ALLOWLIST: frozenset[str] = frozenset(
    {
        "continuum_create_task",
        "continuum_add_task_comment",
        "continuum_create_work_note",
        "continuum_save_work_report_draft",
    }
)

_COMPACT_ENV_SKIP_KEYS: frozenset[str] = frozenset(
    {
        "pagination",
        "asOf",
        "projectId",
        "etag",
        "version",
        "capabilities",
        "nextCursor",
        "id",
        "name",
        "code",
        "description",
        "title",
        "type",
        "status",
        "visibility",
        "comments",
        "history",
        "knowledgeStatus",
    }
)
_HINT_ENTRY_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\??\s*(?::\s*(.*))?$", re.S)


def _split_hint_top_entries(obj_str: str) -> list[tuple[str, str]]:
    """Parse top-level `key[: shape]` entries from an output_hint `{...}` object."""
    s = obj_str.strip()
    if not s.startswith("{"):
        return []
    depth = 0
    buf: list[str] = []
    raw_items: list[str] = []
    for ch in s[1:]:
        if ch in "{[(":
            depth += 1
            buf.append(ch)
        elif ch in "}])":
            if depth == 0:
                if buf:
                    raw_items.append("".join(buf).strip())
                break
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            raw_items.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    entries: list[tuple[str, str]] = []
    for item in raw_items:
        m = _HINT_ENTRY_RE.match(item)
        if m:
            entries.append((m.group(1), (m.group(2) or "").strip()))
    return entries


def _derive_compact_envelope_hint(output_hint: str, *, read_only: bool) -> str:
    """Derive a concise ` -> {key1, key2}` envelope hint from DATN-BE's canonical output_hint."""
    hint = (output_hint or "").strip()
    if not hint or hint == "dict[str, Any]" or hint.startswith("{staged"):
        return ""
    if "->" in hint:
        branch_keys: list[str] = []
        for seg in hint.split(";"):
            if "->" not in seg:
                continue
            rhs = seg.split("->", 1)[1].strip()
            if rhs.startswith("{staged"):
                continue
            for key, _ in _split_hint_top_entries(rhs):
                if key not in _COMPACT_ENV_SKIP_KEYS:
                    branch_keys.append(key)
                    break
        if branch_keys:
            uniq = list(dict.fromkeys(branch_keys))
            return " -> {" + "|".join(uniq[:3]) + "}"
        return ""
    if not read_only:
        return ""
    entries = _split_hint_top_entries(hint)
    if not entries:
        return ""
    container_keys = [
        key
        for key, val in entries
        if (val.startswith("[") or val.startswith("{")) and key not in _COMPACT_ENV_SKIP_KEYS
    ]
    if not container_keys:
        return ""
    chosen = list(container_keys[:3])
    if any(key == "nextAfterId" for key, _ in entries) and "nextAfterId" not in chosen:
        chosen.append("nextAfterId")
    return " -> {" + ", ".join(chosen[:4]) + "}"


# Bilingual Vietnamese -> English operational keyword expansion for search_tools & pre-hints.
_VI_SYNONYMS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:nhiệm\s*vụ|công\s*việc|đầu\s*việc|task|bug|story)\b", re.I), ("task", "tasks")),
    (re.compile(r"\b(?:quá\s*hạn|trễ\s*hạn|chậm\s*tiến\s*độ|overdue)\b", re.I), ("task", "summary", "overdue")),
    (re.compile(r"\b(?:tổng\s*quan|thống\s*kê|đếm|bao\s*nhiêu|summary|count)\b", re.I), ("summary", "list")),
    (re.compile(r"\b(?:sprint|chu\s*kỳ|đợt)\b", re.I), ("sprint", "sprints")),
    (re.compile(r"\b(?:thành\s*viên|nhân\s*sự|ai\s*phụ\s*trách|người\s*phụ\s*trách|leader|trưởng\s*nhóm|member)\b", re.I), ("member", "members", "leader")),
    (re.compile(r"\b(?:bàn\s*giao|nghỉ\s*việc|rời\s*dự\s*án|handover|departing)\b", re.I), ("handover", "departing", "preview")),
    (re.compile(r"\b(?:xem\s*trước|preview|chuẩn\s*bị)\b", re.I), ("preview",)),
    (re.compile(r"\b(?:ghi\s*chú|nhật\s*ký|work\s*note|note)\b", re.I), ("work", "note", "notes")),
    (re.compile(r"\b(?:báo\s*cáo|work\s*report|report)\b", re.I), ("work", "report", "reports")),
    (re.compile(r"\b(?:tài\s*liệu|văn\s*bản|doc|document)\b", re.I), ("document", "documents")),
    (re.compile(r"\b(?:thông\s*báo|chưa\s*đọc|notification|unread)\b", re.I), ("notifications", "unread")),
    (re.compile(r"\b(?:bình\s*luận|nhận\s*xét|comment)\b", re.I), ("comment", "task")),
    (re.compile(r"\b(?:chuyển\s*trạng\s*thái|đổi\s*trạng\s*thái|transition|blocked|done)\b", re.I), ("transition", "task")),
    (re.compile(r"\b(?:tạo|thêm|mới|create|add)\b", re.I), ("create", "add")),
    (re.compile(r"\b(?:duyệt|phê\s*duyệt|từ\s*chối|review|approve|reject)\b", re.I), ("review",)),
    (re.compile(r"\b(?:dự\s*án|project)\b", re.I), ("project", "projects")),
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")


def _compact_summary(text: str, max_len: int = 80) -> str:
    first = (text or "").split(".")[0].strip()
    if len(first) <= max_len:
        return first
    return first[: max_len - 1].rstrip() + "…"


_GENERIC_ID_DESC_RE = re.compile(r"^24-character hexadecimal", re.IGNORECASE)


def _scalar_json_type(t: Any) -> str:
    if t == "string":
        return "str"
    if t == "integer":
        return "int"
    if t == "number":
        return "float"
    if t == "boolean":
        return "bool"
    if t == "null":
        return "None"
    return "Any"


def _json_type_to_py(prop: Mapping[str, Any], *, depth: int = 0) -> str:
    if "enum" in prop and isinstance(prop["enum"], list):
        vals = ", ".join(repr(v) for v in prop["enum"])
        return f"Literal[{vals}]"
    for union_key in ("oneOf", "anyOf"):
        branches = prop.get(union_key)
        if isinstance(branches, list) and branches:
            parts: list[str] = []
            for branch in branches:
                if isinstance(branch, Mapping):
                    mapped = _json_type_to_py(branch, depth=depth + 1)
                    if mapped not in parts:
                        parts.append(mapped)
            if parts:
                return " | ".join(parts)
    t = prop.get("type", "Any")
    if isinstance(t, list) and t:
        parts = []
        for elem in t:
            mapped = _scalar_json_type(elem)
            if mapped not in parts:
                parts.append(mapped)
        return " | ".join(parts) if parts else "Any"
    if t in {"string", "integer", "number", "boolean", "null"}:
        return _scalar_json_type(t)
    if t == "array":
        items = prop.get("items")
        inner = _json_type_to_py(items, depth=depth + 1) if isinstance(items, Mapping) else "Any"
        return f"list[{inner}]"
    if t == "object":
        sub_props = prop.get("properties")
        if isinstance(sub_props, Mapping) and sub_props and depth < 2 and len(sub_props) <= 6:
            sub_req = set(prop.get("required") or ())
            fields: list[str] = []
            for sk, sv in sub_props.items():
                st = _json_type_to_py(sv, depth=depth + 1) if isinstance(sv, Mapping) else "Any"
                fields.append(f"{sk}: {st}" if sk in sub_req else f"{sk}?: {st}")
            return "{" + ", ".join(fields) + "}"
        return "dict[str, Any]"
    return "Any"


@dataclass(frozen=True, slots=True)
class OperationalToolSpec:
    name: str
    summary: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool
    destructive: bool
    write_policy: WritePolicy
    output_hint: str
    required_scope: str = "READ_ONLY"


class OperationalCatalog:
    """In-memory view of DATN-BE operational tools with compact indexing & stub rendering."""

    def __init__(self, catalog_hash: str, tools: list[OperationalToolSpec]) -> None:
        self.catalog_hash = catalog_hash
        self.tools: tuple[OperationalToolSpec, ...] = tuple(tools)
        self._by_name: dict[str, OperationalToolSpec] = {t.name: t for t in self.tools}
        self._compact_index_cache: str | None = None

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> OperationalCatalog:
        raw_tools = payload.get("tools") or []
        specs: list[OperationalToolSpec] = []
        for item in raw_tools:
            if not isinstance(item, Mapping):
                continue
            name = str(item.get("name") or "").strip()
            if not name or name in OPERATIONAL_TOOL_DENYLIST:
                continue
            description = str(item.get("description") or item.get("summary") or "").strip()
            summary = str(item.get("summary") or _compact_summary(description)).strip()
            read_only = bool(item.get("read_only", item.get("readOnly", False)))
            destructive = bool(item.get("destructive", False))
            raw_policy = str(item.get("write_policy", item.get("writePolicy", "")) or "").strip()
            if read_only:
                policy: WritePolicy = "read"
            elif raw_policy == "safe_write" and not destructive and name in SAFE_WRITE_ALLOWLIST:
                policy = "safe_write"
            elif not destructive and name in SAFE_WRITE_ALLOWLIST and raw_policy != "confirm":
                policy = "safe_write"
            else:
                policy = "confirm"
            schema = item.get("input_schema", item.get("inputSchema"))
            input_schema = dict(schema) if isinstance(schema, Mapping) else {"type": "object", "properties": {}}
            output_hint = str(
                item.get("output_hint")
                or item.get("outputHint")
                or (
                    "{staged: True, ref: str, tool: str, policy: str, args: dict}"
                    if not read_only
                    else "dict[str, Any]"
                )
            )
            specs.append(
                OperationalToolSpec(
                    name=name,
                    summary=_compact_summary(summary),
                    description=description,
                    input_schema=input_schema,
                    read_only=read_only,
                    destructive=destructive,
                    write_policy=policy,
                    output_hint=output_hint,
                    required_scope=str(item.get("required_scope", item.get("requiredScope", "READ_ONLY"))),
                )
            )
        raw_hash = str(payload.get("hash") or "").strip()
        if not raw_hash:
            canonical = json.dumps([t.name for t in specs], sort_keys=True).encode("utf-8")
            raw_hash = hashlib.sha256(canonical).hexdigest()[:16]
        return cls(catalog_hash=raw_hash, tools=specs)

    def get(self, name: str) -> OperationalToolSpec | None:
        return self._by_name.get(name)

    def effective_write_policy(self, tool_name: str, args: Mapping[str, Any] | None = None) -> WritePolicy:
        """Resolve dynamic read/write policy for dual-mode or escalating-flag tools."""
        spec = self._by_name.get(tool_name)
        if spec is None:
            return "confirm"
        a = args or {}
        if tool_name == "continuum_notifications":
            action = str(a.get("action") or "").upper()
            if action in {"LIST", "UNREAD_COUNT"}:
                return "read"
            return "confirm"
        if tool_name == "continuum_manage_project_members":
            action = str(a.get("action") or "").upper()
            if action in {"LIST_CANDIDATES", "LIST_LEADER_CANDIDATES"}:
                return "read"
            return "confirm"
        if spec.read_only:
            return "read"
        if tool_name == "continuum_save_work_report_draft" and a.get("submit") is True:
            return "confirm"
        return spec.write_policy

    def is_read_invocation(self, tool_name: str, args: Mapping[str, Any] | None = None) -> bool:
        return self.effective_write_policy(tool_name, args) == "read"

    def render_compact_index(self) -> str:
        if self._compact_index_cache is not None:
            return self._compact_index_cache
        lines: list[str] = []
        for t in self.tools:
            if t.read_only:
                tag = "R"
            elif t.name in {"continuum_notifications", "continuum_manage_project_members"}:
                tag = "R/W:confirm"
            elif t.write_policy == "safe_write":
                tag = "W:safe"
            else:
                tag = "W:confirm"
            env_hint = _derive_compact_envelope_hint(t.output_hint, read_only=t.read_only)
            lines.append(f"- {t.name} [{tag}]{env_hint}: {t.summary}")
        self._compact_index_cache = "\n".join(lines)
        return self._compact_index_cache

    def render_type_check_stubs(self) -> str:
        return (
            "from typing import Any\n"
            "async def call_tool(name: str, args: dict[str, Any] | None = None, **kwargs: Any) -> Any: ...\n"
        )

    def render_tool_signature(self, tool: OperationalToolSpec) -> str:
        props = tool.input_schema.get("properties") or {}
        required = set(tool.input_schema.get("required") or ())
        params: list[str] = []
        param_notes: list[str] = []
        for pname, pschema in props.items():
            if isinstance(pschema, Mapping):
                py_t = _json_type_to_py(pschema)
                meta_parts: list[str] = []
                if "default" in pschema:
                    meta_parts.append(f"={pschema['default']!r}")
                if "maximum" in pschema and pschema.get("type") in {"integer", "number"}:
                    meta_parts.append(f"max={pschema['maximum']}")
                suffix = f" ({', '.join(meta_parts)})" if meta_parts else ""
                p_desc = str(pschema.get("description") or "").strip()
                if (
                    p_desc
                    and "enum" not in pschema
                    and not _GENERIC_ID_DESC_RE.match(p_desc)
                    and len(param_notes) < 6
                ):
                    short_desc = p_desc if len(p_desc) <= 95 else p_desc[:94].rstrip() + "…"
                    param_notes.append(f"{pname}: {short_desc}")
            else:
                py_t = "Any"
                suffix = ""
            if pname in required:
                params.append(f"{pname}: {py_t}{suffix}")
            else:
                params.append(f"{pname}?: {py_t}{suffix}")
        policy_tag = (
            "read/confirm"
            if tool.name in {"continuum_notifications", "continuum_manage_project_members"}
            else tool.write_policy
        )
        notes_suffix = f" | Params: {'; '.join(param_notes)}" if param_notes else ""
        if tool.name == "continuum_list_project_members":
            notes_suffix += " | Note: leaders are included in members; deduplicate by userId/id (never add len(members)+len(leaders))."
        elif tool.name == "continuum_get_project_task_summary":
            notes_suffix += " | Note: byStatus, byPriority, byType, byAssignee, openByAssignee are lists of {key, count} dicts (NOT mappings) — iterate or convert via {x['key']: x['count'] for x in ...}."
        return (
            f"- {tool.name}({', '.join(params)}) -> {tool.output_hint} "
            f"[{policy_tag}]: {tool.description}{notes_suffix}"
        )

    def search(self, query: str, *, limit: int = 5) -> list[OperationalToolSpec]:
        q_raw = (query or "").strip()
        if not q_raw:
            return list(self.tools[:limit])

        q_norm = _strip_accents(q_raw)
        tokens = set(_TOKEN_RE.findall(q_norm))
        for pattern, extra in _VI_SYNONYMS:
            if pattern.search(q_raw):
                tokens.update(extra)

        wants_mutation = bool(
            tokens
            & {
                "create",
                "add",
                "transition",
                "review",
                "update",
                "delete",
                "remove",
                "save",
                "submit",
                "assign",
                "revoke",
                "cancel",
                "complete",
                "accept",
                "bundle",
                "archive",
            }
        )
        scored: list[tuple[float, int, OperationalToolSpec]] = []
        for idx, tool in enumerate(self.tools):
            name_l = tool.name.lower()
            name_parts = set(_TOKEN_RE.findall(name_l.replace("_", " ")))
            desc_parts = set(_TOKEN_RE.findall(_strip_accents(tool.description)))
            prop_parts = set(
                _TOKEN_RE.findall(
                    " ".join(str(k).lower() for k in (tool.input_schema.get("properties") or {}).keys())
                )
            )
            score = 0.0
            if q_norm in name_l:
                score += 12.0
            for tok in tokens:
                if len(tok) < 2:
                    continue
                if tok in name_parts:
                    score += 4.5
                elif any(tok in p or p in tok for p in name_parts if len(p) >= 3):
                    score += 2.5
                if tok in desc_parts:
                    score += 1.5
                if tok in prop_parts:
                    score += 1.0
            if score > 0:
                if not wants_mutation and tool.read_only:
                    score += 2.0
                scored.append((score, -idx, tool))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    def select_planning_signatures(
        self,
        query: str,
        *,
        project_scoped: bool = True,
        allow_personal: bool = True,
        limit: int = 10,
    ) -> list[OperationalToolSpec]:
        """Return query-matched signatures merged with core workspace signatures so open-ended queries never fly blind."""
        core_names: tuple[str, ...] = (
            (
                "continuum_get_project",
                "continuum_get_project_task_summary",
                "continuum_list_tasks",
                "continuum_list_project_members",
                "continuum_list_sprints",
                "continuum_list_work_notes",
                "continuum_list_documents",
            )
            if project_scoped
            else (
                "continuum_list_projects",
                "continuum_get_project",
                "continuum_get_project_task_summary",
                "continuum_list_tasks",
            )
        )
        matched = self.search(query, limit=min(6, max(1, limit)))
        out: list[OperationalToolSpec] = []
        seen: set[str] = set()
        for spec in matched:
            if not allow_personal and spec.name == "continuum_notifications":
                continue
            if spec.name not in seen:
                seen.add(spec.name)
                out.append(spec)
        for name in core_names:
            if len(out) >= limit:
                break
            if name in seen:
                continue
            spec = self.get(name)
            if spec is not None:
                seen.add(name)
                out.append(spec)
        return out



class OperationalCatalogCache:
    """Thread/async-safe catalog cache backed by OperationalIpcClient (`catalog.get`)."""

    def __init__(self, client: OperationalIpcClient, *, ttl_seconds: float = 60.0) -> None:
        self._client = client
        self._ttl_seconds = ttl_seconds
        self._catalog: OperationalCatalog | None = None
        self._fetched_at: float = 0.0
        self._lock = asyncio.Lock()

    async def get(self, *, cap: str | None = None, force_refresh: bool = False) -> OperationalCatalog:
        now = time.monotonic()
        if (
            not force_refresh
            and self._catalog is not None
            and (now - self._fetched_at) < self._ttl_seconds
        ):
            return self._catalog
        async with self._lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._catalog is not None
                and (now - self._fetched_at) < self._ttl_seconds
            ):
                return self._catalog
            payload = await self._client.get_catalog(cap=cap)
            remote_hash = str(payload.get("hash") or "").strip()
            if self._catalog is not None and remote_hash and remote_hash == self._catalog.catalog_hash:
                self._fetched_at = time.monotonic()
                return self._catalog
            catalog = OperationalCatalog.from_payload(payload)
            self._catalog = catalog
            self._fetched_at = time.monotonic()
            return catalog

    def invalidate(self) -> None:
        self._catalog = None
        self._fetched_at = 0.0


_GLOBAL_CATALOG_CACHE: OperationalCatalogCache | None = None


def get_operational_catalog_cache() -> OperationalCatalogCache | None:
    return _GLOBAL_CATALOG_CACHE


def set_operational_catalog_cache(cache: OperationalCatalogCache | None) -> None:
    global _GLOBAL_CATALOG_CACHE
    _GLOBAL_CATALOG_CACHE = cache
