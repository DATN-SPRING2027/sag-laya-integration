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

from sag_api.core.logging import get_logger

if TYPE_CHECKING:
    from sag_api.tools.operational_ipc import OperationalIpcClient

log = get_logger("codemode.catalog")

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

# Centralized single-source metadata defaults when the remote catalog payload omits them.
_DEFAULT_ACTOR_PERSONAL_TOOLS: frozenset[str] = frozenset(
    {
        "continuum_get_context",
        "continuum_notifications",
    }
)
_DEFAULT_DUAL_MODE_READ_ACTIONS: Mapping[str, tuple[str, ...]] = {
    "continuum_notifications": ("LIST", "UNREAD_COUNT"),
    "continuum_manage_project_members": ("LIST_CANDIDATES", "LIST_LEADER_CANDIDATES"),
}
_DEFAULT_ESCALATING_CONFIRM_FLAGS: Mapping[str, tuple[str, ...]] = {
    "continuum_save_work_report_draft": ("submit",),
}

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
    norm = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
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
            raw_sub_req = prop.get("required")
            sub_req = (
                {str(item) for item in raw_sub_req}
                if isinstance(raw_sub_req, (list, tuple, set, frozenset))
                else set()
            )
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
    actor_personal: bool = False
    dual_mode_read_actions: tuple[str, ...] = ()
    escalating_confirm_flags: tuple[str, ...] = ()


class OperationalCatalog:
    """In-memory view of DATN-BE operational tools with compact indexing & stub rendering."""

    def __init__(self, catalog_hash: str, tools: list[OperationalToolSpec]) -> None:
        self.catalog_hash = catalog_hash
        self.tools: tuple[OperationalToolSpec, ...] = tuple(tools)
        self._by_name: dict[str, OperationalToolSpec] = {t.name: t for t in self.tools}
        self._compact_index_cache: dict[bool, str] = {}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> OperationalCatalog:
        if not isinstance(payload, Mapping):
            payload = {}
        raw_tools = payload.get("tools")
        if not isinstance(raw_tools, (list, tuple)):
            raw_tools = ()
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
            raw_personal = item.get("actor_personal", item.get("actorPersonal"))
            actor_personal = (
                raw_personal
                if isinstance(raw_personal, bool)
                else (name in _DEFAULT_ACTOR_PERSONAL_TOOLS)
            )
            raw_dual = item.get("dual_mode_read_actions", item.get("dualModeReadActions"))
            if isinstance(raw_dual, (list, tuple)):
                dual_mode_read_actions = tuple(
                    str(act).strip().upper() for act in raw_dual if str(act).strip()
                )
            else:
                dual_mode_read_actions = _DEFAULT_DUAL_MODE_READ_ACTIONS.get(name, ())
            raw_escalating = item.get("escalating_confirm_flags", item.get("escalatingConfirmFlags"))
            if isinstance(raw_escalating, (list, tuple)):
                escalating_confirm_flags = tuple(
                    str(flag).strip() for flag in raw_escalating if str(flag).strip()
                )
            else:
                escalating_confirm_flags = _DEFAULT_ESCALATING_CONFIRM_FLAGS.get(name, ())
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
                    actor_personal=actor_personal,
                    dual_mode_read_actions=dual_mode_read_actions,
                    escalating_confirm_flags=escalating_confirm_flags,
                )
            )
        raw_hash = str(payload.get("hash") or "").strip()
        if not raw_hash:
            canonical = json.dumps([t.name for t in specs], sort_keys=True).encode("utf-8")
            raw_hash = hashlib.sha256(canonical).hexdigest()[:16]
        return cls(catalog_hash=raw_hash, tools=specs)

    def get(self, name: str) -> OperationalToolSpec | None:
        return self._by_name.get(name)

    def is_actor_personal(self, tool_name: str) -> bool:
        spec = self._by_name.get(tool_name)
        if spec is not None:
            return spec.actor_personal
        return tool_name in _DEFAULT_ACTOR_PERSONAL_TOOLS

    def effective_write_policy(self, tool_name: str, args: Mapping[str, Any] | None = None) -> WritePolicy:
        """Resolve dynamic read/write policy from tool metadata for dual-mode or escalating-flag tools."""
        spec = self._by_name.get(tool_name)
        if spec is None:
            return "confirm"
        a = args or {}
        if spec.dual_mode_read_actions:
            action = str(a.get("action") or "").upper()
            if action in spec.dual_mode_read_actions:
                return "read"
            return "confirm"
        if spec.read_only:
            return "read"
        if any(a.get(flag) is True for flag in spec.escalating_confirm_flags):
            return "confirm"
        return spec.write_policy

    def is_read_invocation(self, tool_name: str, args: Mapping[str, Any] | None = None) -> bool:
        return self.effective_write_policy(tool_name, args) == "read"

    def render_compact_index(self, *, allow_personal: bool = True) -> str:
        cached = self._compact_index_cache.get(allow_personal)
        if cached is not None:
            return cached
        lines: list[str] = []
        for t in self.tools:
            if not allow_personal and t.actor_personal:
                continue
            if t.read_only:
                tag = "R"
            elif t.dual_mode_read_actions:
                tag = "R/W:confirm"
            elif t.write_policy == "safe_write":
                tag = "W:safe"
            else:
                tag = "W:confirm"
            env_hint = _derive_compact_envelope_hint(t.output_hint, read_only=t.read_only)
            lines.append(f"- {t.name} [{tag}]{env_hint}: {t.summary}")
        rendered = "\n".join(lines)
        self._compact_index_cache[allow_personal] = rendered
        return rendered

    def render_type_check_stubs(self) -> str:
        return (
            "from typing import Any\n"
            "async def call_tool(name: str, args: dict[str, Any] | None = None, **kwargs: Any) -> Any: ...\n"
        )

    def render_tool_signature(self, tool: OperationalToolSpec) -> str:
        raw_props = (
            tool.input_schema.get("properties")
            if isinstance(tool.input_schema, Mapping)
            else None
        )
        props = raw_props if isinstance(raw_props, Mapping) else {}
        raw_required = (
            tool.input_schema.get("required")
            if isinstance(tool.input_schema, Mapping)
            else None
        )
        required = (
            {str(item) for item in raw_required}
            if isinstance(raw_required, (list, tuple, set, frozenset))
            else set()
        )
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
        policy_tag = "read/confirm" if tool.dual_mode_read_actions else tool.write_policy
        notes_suffix = f" | Params: {'; '.join(param_notes)}" if param_notes else ""
        if tool.name == "continuum_list_project_members":
            notes_suffix += " | Note: leaders are included in members; deduplicate by userId/id (never add len(members)+len(leaders))."
        elif tool.name == "continuum_get_project_task_summary":
            notes_suffix += " | Note: byStatus, byPriority, byType, byAssignee, openByAssignee are lists of {key, count} dicts (NOT mappings) — iterate or convert via {x['key']: x['count'] for x in ...}."
        return (
            f"- {tool.name}({', '.join(params)}) -> {tool.output_hint} "
            f"[{policy_tag}]: {tool.description}{notes_suffix}"
        )

    def search(
        self,
        query: str,
        *,
        limit: int = 12,
        allow_personal: bool = True,
    ) -> list[OperationalToolSpec]:
        permitted = [t for t in self.tools if allow_personal or not t.actor_personal]
        q_raw = (query or "").strip()
        if not q_raw:
            return list(permitted[:limit])

        q_norm = _strip_accents(q_raw)
        tokens = set(_TOKEN_RE.findall(q_norm))
        for pattern, extra in _VI_SYNONYMS:
            if pattern.search(q_raw):
                tokens.update(extra)

        scored: list[tuple[float, int, OperationalToolSpec]] = []
        for idx, tool in enumerate(permitted):
            name_l = tool.name.lower()
            short_name = name_l.removeprefix("continuum_")
            name_parts = {
                p for p in _TOKEN_RE.findall(short_name.replace("_", " ")) if p != "continuum"
            }
            desc_parts = {
                p
                for p in _TOKEN_RE.findall(_strip_accents(tool.description))
                if p != "continuum"
            }
            raw_props = (
                tool.input_schema.get("properties")
                if isinstance(tool.input_schema, Mapping)
                else None
            )
            prop_keys = raw_props.keys() if isinstance(raw_props, Mapping) else ()
            prop_parts = set(
                _TOKEN_RE.findall(
                    " ".join(str(k).lower() for k in prop_keys)
                )
            )
            score = 0.0
            if len(q_norm) >= 4 and (q_norm in short_name or q_norm == name_l):
                score += 12.0
            for tok in tokens:
                if len(tok) < 2 or tok == "continuum":
                    continue
                if tok in name_parts:
                    score += 4.5
                elif len(tok) >= 4 and any(
                    tok in p or p in tok for p in name_parts if len(p) >= 4
                ):
                    score += 2.5
                if tok in desc_parts:
                    score += 1.5
                if tok in prop_parts:
                    score += 1.0
            if score > 0:
                scored.append((score, -idx, tool))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    def select_planning_signatures(
        self,
        query: str = "",
        *,
        project_scoped: bool = True,
        allow_personal: bool = True,
        limit: int | None = None,
    ) -> list[OperationalToolSpec]:
        """Return all permitted operational tool signatures (both read and write) without keyword blindfolding."""
        del project_scoped
        permitted = [t for t in self.tools if allow_personal or not t.actor_personal]
        ordered: list[OperationalToolSpec] = []
        seen: set[str] = set()
        if (query or "").strip():
            for spec in self.search(query, limit=len(permitted), allow_personal=allow_personal):
                if spec.name not in seen:
                    seen.add(spec.name)
                    ordered.append(spec)
        for spec in permitted:
            if spec.name not in seen:
                seen.add(spec.name)
                ordered.append(spec)
        if limit is None:
            return ordered
        return ordered[: max(0, int(limit))]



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
            if not isinstance(payload, Mapping):
                log.warning(
                    "Operational catalog IPC returned non-mapping payload (%s); failing closed",
                    type(payload).__name__,
                )
                return OperationalCatalog.from_payload({})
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
