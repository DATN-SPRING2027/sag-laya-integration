"""Shared AST normalization helpers for LLM-generated Python executed in pydantic-monty."""

from __future__ import annotations

import ast
import re
from collections.abc import Set as AbstractSet

_ASYNCIO_USAGE_RE = re.compile(r"\basyncio\s*\.")
_ASYNCIO_IMPORT_RE = re.compile(r"(?m)^\s*(?:import\s+asyncio\b|from\s+asyncio\s+import\b)")

INJECTED_IMPORT_MODULES = frozenset({"tools", "sag_tools", "continuum_tools", "runtime", "sandbox"})
DEFAULT_INJECTED_NAMES = frozenset({"call_tool"})


class MontyNextCompatTransformer(ast.NodeTransformer):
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


def has_zero_required_args(fn: ast.AsyncFunctionDef | ast.FunctionDef) -> bool:
    """Return True when a top-level entry function can be invoked with no arguments."""
    pos_total = len(fn.args.posonlyargs) + len(fn.args.args)
    if pos_total - len(fn.args.defaults) > 0:
        return False
    for default in fn.args.kw_defaults:
        if default is None:
            return False
    return True


def normalize_monty_code(
    code: str,
    *,
    injected_names: AbstractSet[str] = DEFAULT_INJECTED_NAMES,
) -> str:
    """Normalize LLM Python snippets for pydantic-monty execution."""
    normalized = code
    try:
        tree = ast.parse(normalized)
        changed = False

        # 1. Strip hallucinated imports of pre-injected host functions
        filtered_body: list[ast.stmt] = []
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.ImportFrom)
                and stmt.module in INJECTED_IMPORT_MODULES
                and stmt.names
                and all(alias.name in injected_names and alias.asname is None for alias in stmt.names)
            ):
                changed = True
                continue
            filtered_body.append(stmt)
        if len(filtered_body) != len(tree.body):
            tree.body = filtered_body

        # 2. Rewrite `next(...)` generator expressions for Monty
        if "next" in normalized:
            transformer = MontyNextCompatTransformer()
            tree = transformer.visit(tree)
            changed = True

        # 3. Auto-invoke dangling top-level `async def fn(): ...` / `def fn(): ...`
        if tree.body and isinstance(tree.body[-1], (ast.AsyncFunctionDef, ast.FunctionDef)):
            last_fn = tree.body[-1]
            if has_zero_required_args(last_fn):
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


__all__ = [
    "DEFAULT_INJECTED_NAMES",
    "INJECTED_IMPORT_MODULES",
    "MontyNextCompatTransformer",
    "has_zero_required_args",
    "normalize_monty_code",
]
