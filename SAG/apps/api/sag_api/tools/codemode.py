"""Operational CodeMode tools: `execute_code` and `search_tools` with staged writes & [R#] evidence."""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

from sag_api.tools.base import Tool, ToolContext, ToolMeta, ToolResult
from sag_api.tools.operational_catalog import (
    OPERATIONAL_TOOL_DENYLIST,
    OperationalCatalog,
)
from sag_api.tools.operational_ipc import OperationalIpcClient, OperationalIpcError
from sag_api.tools.sandbox import SandboxRunner, redact_secrets

_MAX_RAW_EVIDENCE_SUMMARY_CHARS = 3000
_HEX24_ID_RE = re.compile(r"^[a-fA-F0-9]{24}$")
_ASYNCIO_USAGE_RE = re.compile(r"\basyncio\s*\.")
_ASYNCIO_IMPORT_RE = re.compile(r"(?m)^\s*(?:import\s+asyncio\b|from\s+asyncio\s+import\b)")


def _strip_vi_accents(text: str) -> str:
    norm = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")


class _MontyNextCompatTransformer(ast.NodeTransformer):
    """Rewrite `next(genexp, ...)` into `next(iter([...]), ...)` for pydantic-monty."""

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "next" and node.args:
            first = node.args[0]
            if isinstance(first, ast.GeneratorExp):
                as_list = ast.ListComp(elt=first.elt, generators=first.generators)
                node.args[0] = ast.Call(
                    func=ast.Name(id="iter", ctx=ast.Load()),
                    args=[as_list],
                    keywords=[],
                )
            elif not (
                isinstance(first, ast.Call)
                and isinstance(first.func, ast.Name)
                and first.func.id == "iter"
            ):
                node.args[0] = ast.Call(
                    func=ast.Name(id="iter", ctx=ast.Load()),
                    args=[first],
                    keywords=[],
                )
        return node


_INJECTED_IMPORT_MODULES = frozenset({"tools", "sag_tools", "continuum_tools", "runtime", "sandbox"})


def _has_zero_required_args(fn: ast.AsyncFunctionDef | ast.FunctionDef) -> bool:
    pos_total = len(fn.args.posonlyargs) + len(fn.args.args)
    if pos_total - len(fn.args.defaults) > 0:
        return False
    for default in fn.args.kw_defaults:
        if default is None:
            return False
    return True


def _normalize_monty_code(code: str) -> str:
    """Normalize LLM Python snippets for pydantic-monty:
    1. Strip hallucinated `from tools import call_tool` (already injected).
    2. Rewrite `next(genexp, ...)` into `next(iter([...]), ...)`.
    3. Auto-invoke a dangling top-level `async def main(): ...` / `def main(): ...`
       when the script only defined the entry function without calling it.
    4. Auto-evaluate a dangling final `result = ...` assignment so Monty returns its value.
    5. Auto-import `asyncio` when `asyncio.*` is used without an import.
    """
    normalized = code
    try:
        tree = ast.parse(normalized)
        changed = False

        # 1. Strip hallucinated `from tools import call_tool`
        filtered_body: list[ast.stmt] = []
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.ImportFrom)
                and stmt.module in _INJECTED_IMPORT_MODULES
                and stmt.names
                and all(alias.name == "call_tool" for alias in stmt.names)
            ):
                changed = True
                continue
            filtered_body.append(stmt)
        tree.body = filtered_body

        # 2. Rewrite `next(...)` generator expressions for Monty
        if "next" in normalized:
            transformer = _MontyNextCompatTransformer()
            tree = transformer.visit(tree)
            changed = True

        # 3. Auto-invoke dangling top-level `async def fn(): ...` / `def fn(): ...`
        if tree.body and isinstance(tree.body[-1], (ast.AsyncFunctionDef, ast.FunctionDef)):
            last_fn = tree.body[-1]
            if _has_zero_required_args(last_fn):
                call_node: ast.expr = ast.Call(
                    func=ast.Name(id=last_fn.name, ctx=ast.Load()),
                    args=[],
                    keywords=[],
                )
                if isinstance(last_fn, ast.AsyncFunctionDef):
                    call_node = ast.Await(value=call_node)
                tree.body.append(ast.Expr(value=call_node))
                changed = True

        # 4. Auto-evaluate dangling final assignment `result = ...`
        elif (
            tree.body
            and isinstance(tree.body[-1], ast.Assign)
            and len(tree.body[-1].targets) == 1
            and isinstance(tree.body[-1].targets[0], ast.Name)
        ):
            target_name = tree.body[-1].targets[0].id
            tree.body.append(ast.Expr(value=ast.Name(id=target_name, ctx=ast.Load())))
            changed = True

        if changed:
            ast.fix_missing_locations(tree)
            normalized = ast.unparse(tree)
    except SyntaxError:
        pass

    if _ASYNCIO_USAGE_RE.search(normalized) and not _ASYNCIO_IMPORT_RE.search(normalized):
        return f"import asyncio\n{normalized}"
    return normalized


def _collect_hex24(value: Any, out: set[str]) -> None:
    if isinstance(value, str):
        candidate = value.strip().lower()
        if _HEX24_ID_RE.fullmatch(candidate):
            out.add(candidate)


def _extract_operational_project_ids(
    tool_name: str,
    args: Mapping[str, Any],
    raw: Any,
    default_project_id: str | None = None,
    *,
    actor_personal: bool = False,
) -> list[str]:
    """Collect every Continuum projectId that contributed to an operational tool call."""
    found: set[str] = set()
    _collect_hex24(args.get("projectId"), found)
    if not actor_personal:
        _collect_hex24(default_project_id, found)
    if isinstance(raw, Mapping):
        _collect_hex24(raw.get("projectId"), found)
        if tool_name == "continuum_get_project":
            _collect_hex24(raw.get("id"), found)
        for container_key in ("data", "items", "relatedProjects", "results"):
            seq = raw.get(container_key)
            if isinstance(seq, list):
                for item in seq:
                    if not isinstance(item, Mapping):
                        continue
                    _collect_hex24(item.get("projectId"), found)
                    if tool_name == "continuum_list_projects":
                        _collect_hex24(item.get("id"), found)
                    nested = item.get("data")
                    if isinstance(nested, Mapping):
                        _collect_hex24(nested.get("projectId"), found)
    return sorted(found)

_DEGRADED_IPC_CODES = frozenset(
    {
        "IPC_UNAVAILABLE",
        "IPC_CONNECT_TIMEOUT",
        "IPC_TIMEOUT",
        "IPC_DISCONNECTED",
        "IPC_CLOSED",
        "IPC_UNSUPPORTED_TRANSPORT",
        "IPC_INTERNAL_ERROR",
        "IPC_PROTOCOL_ERROR",
        "CAPABILITY_INVALID",
        "CAPABILITY_EXPIRED",
        "CAPABILITY_REVOKED",
        "CAPABILITY_AUTH_REVOKED",
        "CAPABILITY_IDENTITY_MISMATCH",
    }
)

# Interrogative, deliberative, read-only, or negated framings (matched on accent-stripped text)
# that MUST NEVER auto-commit writes.
_READ_OR_NEGATED_QUERY_RE = re.compile(
    r"(?:"
    r"^\s*(?:ai\s+(?:la|da|tao|viet)|xem|cho\s+(?:toi|minh)\s+xem|liet\s+ke|tim|kiem\s+tra|"
    r"lich\s+su|quy\s+trinh|tom\s+tat|thong\s+ke|co\s+(?:bao\s+nhieu|may|them|nhung)|"
    r"show|list|who|what|when|where|why|how\s+many|view|get|check|find|summarize)\b"
    r"|\b(?:dung|khong\s+(?:duoc\s+)?(?:tao|them|luu|viet|binh\s+luan|comment|create|add|save|post)|"
    r"do\s+not|don't|never\s+(?:create|add|save|post|comment))\b"
    r"|\b(?:co\s+nen|khi\s+nao|lam\s+sao|lam\s+the\s+nao|tai\s+sao|vi\s+sao|bao\s+gio|"
    r"should\s+we|how\s+to|how\s+do\s+i|whether\s+to)\b"
    r")",
    re.IGNORECASE,
)

# Polite request cues that allow a trailing '?' when paired with explicit imperative write intent.
_POLITE_REQUEST_CUE_RE = re.compile(
    r"\b(?:giup\s+(?:toi|minh)|duoc\s+khong|dc\s+khong|duoc\s+k|nhe|nha|vui\s+long|lam\s+on|"
    r"please|can\s+you|could\s+you|would\s+you)\b",
    re.IGNORECASE,
)

# Passive / read-only modifiers that precede a verb when asking about existing state.
_PASSIVE_PREFIX_RE = re.compile(
    r"(?:da|duoc|bi|cho|dang\s+cho|moi|vua|chua|nguoi|lich\s+su|quy\s+trinh|cac|nhung|"
    r"was|were|been|pending|recently|newly|last|latest)\s+$",
    re.IGNORECASE,
)

# Tool-scoped imperative write intent patterns (matched on accent-stripped text) for the 4 allowlisted safe_write tools.
_SAFE_WRITE_INTENT_BY_TOOL: dict[str, re.Pattern[str]] = {
    "continuum_create_task": re.compile(
        r"(?<!\w)(?:tao|them|lap|create|add)\s+(?:giup\s+(?:toi|minh)\s+)?(?:mot\s+|1\s+|a\s+|an\s+)?(?:new\s+)?(?:task|cong\s+viec|nhiem\s+vu|bug|story|subtask)\b",
        re.IGNORECASE,
    ),
    "continuum_add_task_comment": re.compile(
        r"(?<!\w)(?:them\s+binh\s+luan|binh\s+luan|ghi\s+chu\s+binh\s+luan|nhan\s+xet|add\s+(?:a\s+)?comment|post\s+(?:a\s+)?comment|comment\s+on)\b",
        re.IGNORECASE,
    ),
    "continuum_create_work_note": re.compile(
        r"(?<!\w)(?:tao|viet|ghi|luu|create|add|write)\s+(?:giup\s+(?:toi|minh)\s+)?(?:mot\s+|1\s+)?(?:work\s*note|ghi\s+chu\s+cong\s+viec|nhat\s+ky\s+cong\s+viec)\b",
        re.IGNORECASE,
    ),
    "continuum_save_work_report_draft": re.compile(
        r"(?<!\w)(?:luu|tao|viet|save|draft)\s+(?:giup\s+(?:toi|minh)\s+)?(?:nhap\s+)?(?:bao\s+cao|work\s*report)\b",
        re.IGNORECASE,
    ),
}

_ANY_SAFE_WRITE_INTENT_RE = re.compile(
    "|".join(f"(?:{p.pattern})" for p in _SAFE_WRITE_INTENT_BY_TOOL.values()),
    re.IGNORECASE,
)


def has_explicit_write_intent(user_query: str, tool_name: str | None = None) -> bool:
    """Return True only if the literal user message explicitly asks to perform the target safe write.

    Supports both accented and accent-stripped Vietnamese as well as polite trailing '?' requests
    after explicit imperative write intent, while rejecting interrogative/deliberative/read-only
    framing, negations, passive past participles, and cross-tool verb mismatches.
    """
    text = (user_query or "").strip()
    if not text:
        return False
    norm = _strip_vi_accents(text)
    if _READ_OR_NEGATED_QUERY_RE.search(norm):
        return False
    ends_with_question = norm.rstrip().endswith("?")
    if ends_with_question and not _POLITE_REQUEST_CUE_RE.search(norm):
        return False
    pattern = (
        _SAFE_WRITE_INTENT_BY_TOOL.get(tool_name)
        if tool_name is not None
        else _ANY_SAFE_WRITE_INTENT_RE
    )
    if pattern is None:
        return False
    for match in pattern.finditer(norm):
        prefix = norm[max(0, match.start() - 24) : match.start()]
        if _PASSIVE_PREFIX_RE.search(prefix):
            continue
        return True
    return False


def _compact_list_payload_for_summary(value: Mapping[str, Any]) -> dict[str, Any]:
    """Preserve valid compact task/entity rows in evidence summary before hard truncation."""
    compact_keys = ("id", "key", "title", "name", "status", "priority", "dueDate", "assigneeId", "assigneeName")
    out: dict[str, Any] = {}
    for k, v in value.items():
        if k == "items" and isinstance(v, list):
            rows: list[Any] = []
            for item in v[:12]:
                if isinstance(item, Mapping):
                    row = {ck: item[ck] for ck in compact_keys if ck in item and item[ck] is not None}
                    rows.append(row if row else item)
                else:
                    rows.append(item)
            out["items"] = rows
        else:
            out[k] = v
    return out


def _truncate_json(value: Any, max_chars: int = _MAX_RAW_EVIDENCE_SUMMARY_CHARS) -> str:
    try:
        rendered = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        rendered = str(value)
    rendered = redact_secrets(rendered)
    if len(rendered) <= max_chars:
        return rendered
    if isinstance(value, Mapping) and isinstance(value.get("items"), list):
        try:
            compacted = redact_secrets(
                json.dumps(_compact_list_payload_for_summary(value), ensure_ascii=False, default=str)
            )
            if len(compacted) <= max_chars:
                return compacted
        except Exception:  # noqa: BLE001
            pass
    return rendered[: max_chars - 16] + "... [truncated]"


def _build_proposal_summary(staged_writes: list[dict[str, Any]]) -> str:
    parts = []
    for item in staged_writes:
        name = item["name"]
        args = item["args"]
        title = args.get("title") or args.get("toStatus") or args.get("action") or args.get("body") or ""
        snippet = str(title)[:60]
        parts.append(f"{name}({snippet})" if snippet else name)
    return "; ".join(parts)[:300]


class ExecuteCodeTool(Tool):
    """Run sandboxed Python against Continuum operational tools via `await call_tool(name, args)`."""

    def __init__(
        self,
        *,
        catalog: OperationalCatalog,
        ipc_client: OperationalIpcClient,
        sandbox_runner: SandboxRunner,
        allow_personal: bool = True,
    ) -> None:
        self._catalog = catalog
        self._ipc = ipc_client
        self._sandbox = sandbox_runner
        compact_index = catalog.render_compact_index(allow_personal=allow_personal)
        self.meta = ToolMeta(
            name="execute_code",
            description=(
                "Run isolated Python (Monty sandbox) against live Continuum operational tools via "
                "`await call_tool(name, args)` (supports `import asyncio; await asyncio.gather(...)` and keyword args). "
                "Use for live project/task/sprint/member/work-note/document/report/handover/notification "
                "queries and staged writes. Compute ALL derived metrics/counts/overdue-days in Python and end with a concise "
                "dict/list expression (do NOT use top-level `return`). Every read registers an operational citation `[R#]`.\n"
                "Available tools ([R]=read, [W:safe]=staged safe write, [W:confirm]=staged confirm write):\n"
                + compact_index
            ),
            parameters={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": (
                            "Python snippet using `await call_tool(name, args)`. End with a final "
                            "dict/list expression (no top-level `return`)."
                        ),
                    }
                },
                "required": ["code"],
            },
        )

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        ctx.operational_tool_called = True
        default_pids = (
            [ctx.operational_project_id.strip().lower()]
            if isinstance(ctx.operational_project_id, str) and ctx.operational_project_id.strip()
            else []
        )
        code = str(args.get("code") or "").strip()
        if not code:
            err_body = {
                "status": "validation_error",
                "error": "Parameter 'code' must be non-empty.",
            }
            return ToolResult(
                content=json.dumps(err_body, ensure_ascii=False),
                data={
                    **err_body,
                    "project_ids": default_pids,
                    "operational_scope": "no_data",
                },
            )
        if not ctx.run_capability:
            ctx.operational_degraded = True
            ctx.operational_degraded_reason = "missing_run_capability"
            err_body = {
                "status": "degraded",
                "error_code": "MISSING_RUN_CAPABILITY",
                "message": "Operational run capability is missing for this turn; cannot access live operational data.",
            }
            return ToolResult(
                content=json.dumps(err_body, ensure_ascii=False),
                data={
                    **err_body,
                    "project_ids": default_pids,
                    "operational_scope": "no_data",
                },
            )

        cap = ctx.run_capability
        local_staged: list[dict[str, Any]] = []
        local_refs: list[str] = []
        local_project_ids: set[str] = set()
        local_tool_names: set[str] = set()
        local_tool_order: list[str] = []
        ipc_errors: list[OperationalIpcError] = []

        def _scope_meta(extra_pids: Iterable[str] = ()) -> dict[str, Any]:
            pids = set(local_project_ids)
            for pid in extra_pids:
                if isinstance(pid, str) and pid.strip():
                    pids.add(pid.strip().lower())
            if not pids and not local_tool_names:
                return {
                    "project_ids": list(default_pids),
                    "operational_scope": "no_data",
                }
            if not pids and all(self._catalog.is_actor_personal(tn) for tn in local_tool_names):
                return {
                    "project_ids": [],
                    "operational_scope": "actor_personal",
                }
            if not pids and default_pids:
                pids.update(default_pids)
            return {
                "project_ids": sorted(pids),
                "operational_scope": "project",
            }
        # Track unfollowed pagination tokens (non-intrusive: NEVER mutates tool payloads).
        pending_next_after: dict[tuple[str, str], tuple[str, int]] = {}
        pending_next_cursor: dict[tuple[str, str], tuple[str, int]] = {}
        pending_page_trunc: dict[tuple[str, int], tuple[int, int, int | None]] = {}

        async def call_tool(
            name: str, tool_args: dict[str, Any] | None = None, **kwargs: Any
        ) -> Any:
            tool_name = str(name or "").strip()
            if tool_name in OPERATIONAL_TOOL_DENYLIST:
                raise ValueError(f"Tool '{tool_name}' is denied on the operational plane.")
            spec = self._catalog.get(tool_name)
            if spec is None:
                raise ValueError(
                    f"Tool '{tool_name}' is not available. Call search_tools to inspect available operational tools."
                )
            if getattr(ctx, "channel_profile", None) == "meeting_voice" and spec.actor_personal:
                raise PermissionError(
                    f"Tool '{tool_name}' accesses actor-personal data and is restricted in shared ROOM meeting scope; "
                    "ask in Private ('Only you') mode instead."
                )

            merged: dict[str, Any] = dict(tool_args) if isinstance(tool_args, dict) else {}
            if kwargs:
                merged.update(kwargs)

            props = spec.input_schema.get("properties") or {}
            if (
                ctx.operational_project_id
                and "projectId" in props
                and not merged.get("projectId")
            ):
                merged["projectId"] = ctx.operational_project_id

            policy = self._catalog.effective_write_policy(tool_name, merged)
            local_tool_names.add(tool_name)
            if tool_name not in local_tool_order:
                local_tool_order.append(tool_name)
            if policy != "read" and not getattr(ctx, "allow_operational_writes", True):
                raise PermissionError(
                    f"Tool '{tool_name}' is a write operation and is disabled in read-only regeneration mode."
                )
            if policy == "read":
                try:
                    data = await self._ipc.call_read(
                        cap=cap, name=tool_name, args=merged, depth=0
                    )
                except OperationalIpcError as exc:
                    ipc_errors.append(exc)
                    raise RuntimeError(f"[{exc.code}] {exc.message}") from exc

                # Clear any prior pagination token that this call explicitly followed.
                req_after = merged.get("afterId")
                if isinstance(req_after, str) and req_after:
                    pending_next_after.pop((tool_name, req_after), None)
                req_cursor = merged.get("cursor")
                if isinstance(req_cursor, str) and req_cursor:
                    pending_next_cursor.pop((tool_name, req_cursor), None)
                req_page = merged.get("page")
                if isinstance(req_page, int) and req_page > 1:
                    pending_page_trunc.pop((tool_name, req_page - 1), None)

                # Record unfollowed continuation tokens without touching returned payload.
                if isinstance(data, Mapping):
                    items_list = data.get("items") if isinstance(data.get("items"), list) else (
                        data.get("data") if isinstance(data.get("data"), list) else None
                    )
                    returned_n = len(items_list) if items_list is not None else 0
                    next_after = data.get("nextAfterId")
                    if isinstance(next_after, str) and next_after.strip():
                        pending_next_after[(tool_name, next_after.strip())] = (
                            next_after.strip(),
                            returned_n,
                        )
                    next_cur = data.get("nextCursor")
                    if isinstance(next_cur, str) and next_cur.strip():
                        pending_next_cursor[(tool_name, next_cur.strip())] = (
                            next_cur.strip(),
                            returned_n,
                        )
                    pag = data.get("pagination")
                    if isinstance(pag, Mapping):
                        cur_p = pag.get("page")
                        tot_p = pag.get("totalPages")
                        tot_i = pag.get("totalItems")
                        if (
                            isinstance(cur_p, int)
                            and isinstance(tot_p, int)
                            and cur_p < tot_p
                        ):
                            pending_page_trunc[(tool_name, cur_p)] = (
                                cur_p,
                                tot_p,
                                tot_i if isinstance(tot_i, int) else None,
                            )

                ref = f"R{ctx.next_operational_evidence_index}"
                ctx.next_operational_evidence_index += 1
                pids = _extract_operational_project_ids(
                    tool_name,
                    merged,
                    data,
                    ctx.operational_project_id,
                    actor_personal=spec.actor_personal,
                )
                local_project_ids.update(pids)
                op_scope = (
                    "actor_personal"
                    if not pids and spec.actor_personal
                    else "project"
                )
                ctx.operational_evidence[ref] = {
                    "ref": ref,
                    "tool": tool_name,
                    "args": merged,
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "raw": data,
                    "summary": _truncate_json(data),
                    "project_ids": pids,
                    "operational_scope": op_scope,
                }
                local_refs.append(ref)
                return data

            # Write tools are ALWAYS staged until the script exits cleanly.
            stage_ref = f"w{len(local_staged) + 1}"
            staged_item = {
                "ref": stage_ref,
                "name": tool_name,
                "args": merged,
                "policy": policy,
            }
            local_staged.append(staged_item)
            return {
                "staged": True,
                "ref": stage_ref,
                "tool": tool_name,
                "policy": policy,
                "args": merged,
            }

        normalized_code = _normalize_monty_code(code)
        outcome = await self._sandbox.run(
            normalized_code,
            host_functions={"call_tool": call_tool},
            type_check=True,
            type_check_stubs=self._catalog.render_type_check_stubs(),
        )

        # Check for backend transport/auth degradation regardless of sandbox status.
        for exc in ipc_errors:
            if exc.code in _DEGRADED_IPC_CODES:
                ctx.operational_degraded = True
                ctx.operational_degraded_reason = exc.code
                break

        if outcome.status != "ok":
            ctx.escalate_to_gear2 = True
            # Staged writes are discarded automatically when script fails.
            payload: dict[str, Any] = {
                "status": outcome.status,
                "error_type": outcome.error_type,
                "error_message": outcome.error_message,
                "elapsed_ms": round(outcome.elapsed_ms, 2),
                "staged_writes_discarded": len(local_staged),
                "operational_count": len(local_refs),
                "sub_tools": list(local_tool_order),
            }
            if local_refs:
                payload["evidence_refs"] = [f"[{r}]" for r in local_refs]
            if outcome.stdout:
                payload["stdout"] = outcome.stdout
            scope_meta = _scope_meta()
            return ToolResult(
                content=json.dumps(payload, ensure_ascii=False),
                data={**payload, **scope_meta},
            )

        # Attach the verified sandbox output to every [R#] evidence record created in this run
        # so deterministic numeric auditing can verify Python-computed aggregates (e.g. counts).
        for ref in local_refs:
            if ref in ctx.operational_evidence:
                ctx.operational_evidence[ref]["sandbox_output"] = outcome.output

        # Script succeeded cleanly. Resolve any staged writes strictly per Section 3.3 policy.
        write_resolution: dict[str, Any] | None = None
        if local_staged:
            # P0 #4: Enforce run-wide write gate (never let multi-call execute_code bypass >=2 writes
            # confirmation or overwrite an already-open pending proposal).
            if ctx.pending_proposal is not None or len(ctx.committed_writes) > 0:
                blocked_body = {
                    "status": "write_gate_blocked",
                    "writes_executed": 0,
                    "message": (
                        "A write or pending proposal has already been registered in this turn. "
                        "Do not split multiple writes across separate execute_code calls; wait for user confirmation."
                    ),
                }
                return ToolResult(
                    content=json.dumps(blocked_body, ensure_ascii=False),
                    data={**blocked_body, **_scope_meta()},
                )

            had_untrusted_reads = bool(ctx.operational_evidence) or bool(ctx.search_context_called)
            ctx.staged_writes.extend(local_staged)
            write_payloads = [{"name": w["name"], "args": w["args"]} for w in local_staged]
            try:
                preflight = await self._ipc.preflight_writes(
                    cap=cap, writes=write_payloads, depth=0
                )
            except OperationalIpcError as exc:
                if exc.code in _DEGRADED_IPC_CODES:
                    ctx.operational_degraded = True
                    ctx.operational_degraded_reason = exc.code
                pf_err_body = {
                    "status": "preflight_error",
                    "error_code": exc.code,
                    "error_message": exc.message,
                    "writes_executed": 0,
                }
                return ToolResult(
                    content=json.dumps(pf_err_body, ensure_ascii=False),
                    data={**pf_err_body, **_scope_meta()},
                )

            preflight_items = preflight.get("items") if isinstance(preflight, dict) else None
            preflight_ok = (
                bool(preflight.get("ok", True))
                and bool(preflight.get("preflight_ok", True))
                and (
                    not isinstance(preflight_items, list)
                    or all(bool(item.get("ok", False)) for item in preflight_items if isinstance(item, dict))
                )
            )
            if not preflight_ok:
                pf_fail_body = {
                    "status": "preflight_failed",
                    "preflight": preflight,
                    "writes_executed": 0,
                    "message": "Write preflight validation failed; zero records were modified.",
                }
                return ToolResult(
                    content=json.dumps(pf_fail_body, ensure_ascii=False),
                    data={**pf_fail_body, **_scope_meta()},
                )

            # Auto-commit ONLY when ALL conditions hold run-wide:
            # 1) Exactly 1 write staged in this call AND in the entire run
            # 2) Zero prior commits or open proposals in this run
            # 3) Zero untrusted operational/document data fetched before staging (prompt-injection defense)
            # 4) Allowlisted safe_write policy AND explicit tool-matched user intent
            is_meeting_voice = getattr(ctx, "channel_profile", None) == "meeting_voice"
            voice_allows_auto_commit = (
                not is_meeting_voice
                or (
                    local_staged[0]["name"] == "continuum_save_work_report_draft"
                    and local_staged[0]["args"].get("submit") is not True
                )
            )
            can_auto_commit = (
                len(local_staged) == 1
                and len(ctx.staged_writes) == 1
                and len(ctx.committed_writes) == 0
                and ctx.pending_proposal is None
                and not had_untrusted_reads
                and local_staged[0]["policy"] == "safe_write"
                and voice_allows_auto_commit
                and has_explicit_write_intent(ctx.user_query, local_staged[0]["name"])
            )
            summary = _build_proposal_summary(local_staged)
            try:
                proposal_resp = await self._ipc.create_proposal(
                    cap=cap,
                    writes=write_payloads,
                    thread_id=ctx.thread_id or "ephemeral",
                    summary=summary,
                    depth=0,
                )
                proposal_id = str(proposal_resp.get("proposal_id") or "").strip()
                expires_at = str(proposal_resp.get("expires_at") or "").strip()
                if not proposal_id:
                    empty_prop_body = {
                        "status": "write_ipc_error",
                        "error_code": "IPC_PROTOCOL_ERROR",
                        "error_message": "Backend returned empty proposal_id.",
                        "writes_executed": 0,
                    }
                    return ToolResult(
                        content=json.dumps(empty_prop_body, ensure_ascii=False),
                        data={**empty_prop_body, **_scope_meta()},
                    )

                write_project_ids: set[str] = set()
                for w in local_staged:
                    write_project_ids.update(
                        _extract_operational_project_ids(
                            w["name"],
                            w["args"],
                            None,
                            ctx.operational_project_id,
                            actor_personal=self._catalog.is_actor_personal(w["name"]),
                        )
                    )
                local_project_ids.update(write_project_ids)
                if can_auto_commit:
                    commit_resp = await self._ipc.commit_proposal(
                        cap=cap,
                        proposal_id=proposal_id,
                        depth=0,
                    )
                    commit_results = commit_resp.get("results") or []
                    all_succeeded = isinstance(commit_results, list) and bool(commit_results) and all(
                        isinstance(r, dict) and bool(r.get("ok")) for r in commit_results
                    )
                    staged_personal = self._catalog.is_actor_personal(local_staged[0]["name"])
                    commit_pids = sorted(
                        write_project_ids
                        | set(
                            _extract_operational_project_ids(
                                local_staged[0]["name"],
                                local_staged[0]["args"],
                                commit_resp,
                                ctx.operational_project_id,
                                actor_personal=staged_personal,
                            )
                        )
                    )
                    local_project_ids.update(commit_pids)
                    op_scope = (
                        "actor_personal"
                        if not commit_pids and staged_personal
                        else "project"
                    )
                    if all_succeeded:
                        ctx.committed_writes.append(
                            {
                                "proposal_id": proposal_id,
                                "write": local_staged[0],
                                "result": commit_resp,
                                "project_ids": commit_pids,
                                "operational_scope": op_scope,
                            }
                        )
                    ref = f"R{ctx.next_operational_evidence_index}"
                    ctx.next_operational_evidence_index += 1
                    ctx.operational_evidence[ref] = {
                        "ref": ref,
                        "tool": local_staged[0]["name"],
                        "args": local_staged[0]["args"],
                        "fetched_at": datetime.now(UTC).isoformat(),
                        "raw": commit_resp,
                        "sandbox_output": commit_resp,
                        "summary": _truncate_json(commit_resp),
                        "project_ids": commit_pids,
                        "operational_scope": op_scope,
                    }
                    local_refs.append(ref)
                    write_resolution = {
                        "mode": "auto_committed" if all_succeeded else "commit_failed",
                        "proposal_id": proposal_id,
                        "results": commit_results,
                        "evidence_ref": f"[{ref}]",
                    }
                else:
                    prop_pids = sorted(write_project_ids)
                    prop_scope = (
                        "actor_personal"
                        if not prop_pids
                        and all(self._catalog.is_actor_personal(w["name"]) for w in local_staged)
                        else "project"
                    )
                    ctx.pending_proposal_id = proposal_id
                    ctx.pending_proposal = {
                        "proposal_id": proposal_id,
                        "expires_at": expires_at,
                        "summary": summary,
                        "writes": write_payloads,
                        "preflight": preflight_items or [],
                        "project_ids": prop_pids,
                        "operational_scope": prop_scope,
                    }
                    write_resolution = {
                        "mode": "awaiting_user_confirmation",
                        "proposal_id": proposal_id,
                        "expires_at": expires_at,
                        "writes_executed": 0,
                        "summary": summary,
                        "preflight": preflight_items or [],
                        "instruction": (
                            "Zero writes have been executed. Present the exact staged action(s) to the user "
                            "and ask them to reply with an explicit confirmation (e.g. 'xác nhận' or 'đồng ý') "
                            "to execute."
                        ),
                    }
            except OperationalIpcError as exc:
                if exc.code in _DEGRADED_IPC_CODES:
                    ctx.operational_degraded = True
                    ctx.operational_degraded_reason = exc.code
                ipc_err_body = {
                    "status": "write_ipc_error",
                    "error_code": exc.code,
                    "error_message": exc.message,
                    "writes_executed": 0,
                }
                return ToolResult(
                    content=json.dumps(ipc_err_body, ensure_ascii=False),
                    data={**ipc_err_body, **_scope_meta()},
                )

        response_payload: dict[str, Any] = {
            "status": "ok",
            "result": outcome.output,
            "elapsed_ms": round(outcome.elapsed_ms, 2),
        }
        if outcome.stdout:
            response_payload["stdout"] = outcome.stdout
        if outcome.output is None and not local_refs and not outcome.stdout:
            response_payload["hint"] = (
                "Script finished with result=None and invoked 0 tools. "
                "Invoke your async function (e.g. `await main()`) and end with a dict/list expression."
            )
        if local_refs:
            response_payload["evidence_refs"] = [f"[{r}]" for r in local_refs]
            response_payload["citation_instruction"] = (
                f"Cite operational figures/facts from this run using {', '.join(f'[{r}]' for r in local_refs)}."
            )
        if write_resolution is not None:
            response_payload["write_resolution"] = write_resolution

        pagination_warnings: list[str] = []
        for (tname, _tok), (tok, count_n) in pending_next_after.items():
            pagination_warnings.append(
                f"{tname} returned a partial page ({count_n} items, nextAfterId={tok!r} not fetched). "
                "Do NOT report this partial count as a full-project total; paginate with afterId=res['nextAfterId'] or use summary totals."
            )
        for (tname, _tok), (tok, count_n) in pending_next_cursor.items():
            pagination_warnings.append(
                f"{tname} returned a partial page ({count_n} items, nextCursor={tok!r} not fetched). "
                "Do NOT report this partial count as a full-project total; paginate with cursor=res['nextCursor']."
            )
        for (tname, _page), (cur_p, tot_p, tot_i) in pending_page_trunc.items():
            tot_hint = f", totalItems={tot_i}" if tot_i is not None else ""
            pagination_warnings.append(
                f"{tname} returned page {cur_p}/{tot_p}{tot_hint}. "
                "Paginate with page=page+1 or use pagination['totalItems'] before claiming full counts."
            )
        if pagination_warnings:
            ctx.escalate_to_gear2 = True
            response_payload["pagination_warnings"] = pagination_warnings[:6]

        citations_meta = [
            {
                "ref": r,
                "provenance": "operational_live",
                "tool": ctx.operational_evidence[r]["tool"],
                "fetched_at": ctx.operational_evidence[r]["fetched_at"],
                "project_ids": list(ctx.operational_evidence[r].get("project_ids") or []),
                "operational_scope": ctx.operational_evidence[r].get("operational_scope") or "project",
            }
            for r in local_refs
            if r in ctx.operational_evidence
        ]
        scope_meta = _scope_meta()
        return ToolResult(
            content=json.dumps(response_payload, ensure_ascii=False, default=str),
            citations=[],
            data={
                "operational_citations": citations_meta,
                "operational_count": len(citations_meta),
                "sub_tools": list(local_tool_order),
                **scope_meta,
                **response_payload,
            },
        )


class SearchToolsTool(Tool):
    """Discover exact parameter schemas & return-shape hints for Continuum operational tools."""

    def __init__(self, *, catalog: OperationalCatalog) -> None:
        self._catalog = catalog
        self.meta = ToolMeta(
            name="search_tools",
            description=(
                "Search Continuum operational tools by Vietnamese or English keywords and return "
                "full typed parameter signatures and return-shape hints for up to 12 matching tools "
                "(configurable up to 30 via `limit`)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords or tool name fragment (e.g. 'task overdue', 'bàn giao', 'work note').",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 30,
                        "default": 12,
                        "description": "Maximum number of tool signatures to return (default 12, max 30).",
                    },
                },
                "required": ["query"],
            },
        )

    async def invoke(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(args.get("query") or "").strip()
        raw_limit = args.get("limit")
        try:
            limit = max(1, min(30, int(raw_limit))) if raw_limit is not None else 12
        except (TypeError, ValueError):
            limit = 12
        allow_personal = getattr(ctx, "channel_profile", None) != "meeting_voice"
        matches = self._catalog.search(query, limit=limit, allow_personal=allow_personal)
        if not matches:
            return ToolResult(
                content=f"No operational tools matched query {query!r}. Review the compact index in execute_code.",
                data={"matched_tools": []},
            )
        lines = [self._catalog.render_tool_signature(spec) for spec in matches]
        return ToolResult(
            content="Matched operational tools:\n" + "\n".join(lines),
            data={"matched_tools": [m.name for m in matches]},
        )
