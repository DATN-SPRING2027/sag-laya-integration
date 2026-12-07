"""OpenAI 兼容对话端点——把任意 Agent 当作一个「带引用的模型」调用。

    POST /api/v1/openai/{agent_id}/chat/completions
    Authorization: Bearer <sag JWT>

支持 stream / 非流两种；请求体沿用 OpenAI Chat Completions 结构。
检索、系统提示、防幻觉短路与站内对话完全一致，便于外部系统无缝接入。
"""

from __future__ import annotations

import json
import re
import time

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from sag_agent import AgentRuntime, EventType
from sag_api.core.config import settings
from sag_api.core.conversation_ownership import get_conversation_owner
from sag_api.core.db import SessionLocal, get_session
from sag_api.core.deps import (
    get_agent_runtime,
    get_current_user,
    get_engine_manager,
    get_llm,
    get_tool_registry,
)
from sag_api.core.errors import ConfigurationError, UpstreamError, ValidationError
from sag_api.core.principal_assertion import VerifiedPrincipal, require_principal_assertion
from sag_api.db.models import User
from sag_api.generation import LLMClient
from sag_api.sag import EngineManager
from sag_api.services import agent_domain as svc
from sag_api.services import agent_service
from sag_api.services.agent_domain import KNOWLEDGE_TOOL_NAMES
from sag_api.services.decision_router import route_query_async
from sag_api.tools import ToolRegistry

router = APIRouter(prefix="/openai", tags=["openai"])
_GROUNDED_TOOL_NAMES: frozenset[str] = KNOWLEDGE_TOOL_NAMES | {"execute_code"}


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    model: str | None = None
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)


def _split_query(messages: list[ChatMessage]) -> tuple[str, list[dict[str, str]]]:
    """取最后一条 user 消息为本轮问题，其余 user/assistant 作为历史。"""
    last_user = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].role == "user"), None)
    if last_user is None:
        raise ValidationError("messages 中缺少 user 消息")
    query = messages[last_user].content
    history = [
        {"role": m.role, "content": m.content}
        for idx, m in enumerate(messages)
        if idx != last_user and m.role in ("user", "assistant")
    ]
    return query, history


_ASCII_IDENT_CHAR_RE = re.compile(r"[A-Za-z0-9_$]")
_COMPLETE_CITATION_BRACKET_RE = re.compile(
    r"(?<![A-Za-z0-9_$])\[(\s*+[rRsS]?\d++(?:\s*+[,;、]\s*+[rRsS]?\d++)*+\s*+)\](?!\(\s*+(?:https?:|mailto:)|:\s*+(?:https?:|mailto:))",
    re.IGNORECASE,
)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"(?<![ \t])[ \t]++([，。！？；：,.!?;:])")
_PUNCT_CHARS = "，。！？；：,.!?;:"


def _is_zero_math_bracket(inner: str) -> bool:
    items = [part.strip() for part in re.split(r"[,;、]", inner) if part.strip()]
    if not items:
        return False
    if any(item[:1].upper() in {"R", "S"} and item[1:].isdigit() for item in items):
        return False
    if any(item.isdigit() and int(item) == 0 for item in items):
        return True
    # Ignore 4-digit prose years like [2026] or [2025, 2026].
    return all(len(item) == 4 and item.isdigit() and 1000 <= int(item) <= 2999 for item in items)


def _find_incomplete_citation_tail_start(
    segment: str,
    *,
    prev_ends_ascii_ident: bool = False,
) -> int | None:
    """Linear O(N) scan for an unclosed trailing citation prefix (e.g. ' [1, ', ' [S1', ' [R1')."""
    bracket_idx = segment.rfind("[")
    if bracket_idx == -1:
        return None
    # ASCII identifier-attached indexing like items[1 / arr[0 is not a prose citation marker,
    # whereas CJK/Vietnamese non-ASCII characters (e.g. 根据报告[1, 500 tỷ[1) remain valid prose citations.
    if (bracket_idx > 0 and _ASCII_IDENT_CHAR_RE.match(segment[bracket_idx - 1])) or (
        bracket_idx == 0 and prev_ends_ascii_ident
    ):
        return None
    # States: 0 = expect item (optional ws, then R/S or digit), 1 = after R/S (expect digit),
    # 2 = inside digits, 3 = whitespace after digits (expect separator).
    state = 0
    for ch in segment[bracket_idx + 1 :]:
        if state == 0:
            if ch.isspace():
                continue
            if ch in "rRsS":
                state = 1
            elif ch.isdigit():
                state = 2
            else:
                return None
        elif state == 1:
            if ch.isdigit():
                state = 2
            else:
                return None
        elif state == 2:
            if ch.isdigit():
                continue
            if ch.isspace():
                state = 3
            elif ch in ",;、":
                state = 0
            else:
                return None
        else:
            if ch.isspace():
                continue
            if ch in ",;、":
                state = 0
            else:
                return None
    start = bracket_idx
    while start > 0 and segment[start - 1] in " \t":
        start -= 1
    return start


def _prose_segments(
    text: str,
    *,
    at_line_start: bool = True,
    code_fence: str | None = None,
    hold_incomplete: bool = True,
) -> tuple[list[tuple[int, int]], int | None, str | None]:
    """Return ``(prose_segments, unclosed_code_start, end_code_fence)``.

    Delegates directly to ``agent_service._scan_markdown_prose_segments`` so SSE streaming,
    cross-chunk state advancement, and final citation rewriting share one single CommonMark scanner.
    """
    return agent_service._scan_markdown_prose_segments(
        text,
        at_line_start=at_line_start,
        code_fence=code_fence,
        hold_incomplete=hold_incomplete,
    )


def _split_unbuffered_citation_tail_stateful(
    text: str,
    *,
    at_line_start: bool = True,
    code_fence: str | None = None,
    prev_ends_ascii_ident: bool = False,
) -> tuple[str, str, bool, str | None]:
    """Hold syntactic prose citation brackets or split fence headers while advancing markdown state."""
    if not text:
        return "", "", at_line_start, code_fence

    segments, unclosed_code_start, end_fence = _prose_segments(
        text,
        at_line_start=at_line_start,
        code_fence=code_fence,
    )
    split_pos: int | None = None
    split_in_prose = False
    for seg_start, seg_end in segments:
        segment = text[seg_start:seg_end]
        for match in _COMPLETE_CITATION_BRACKET_RE.finditer(segment):
            if _is_zero_math_bracket(match.group(1)):
                continue
            if match.start() == 0 and seg_start == 0 and prev_ends_ascii_ident:
                continue
            abs_start = seg_start + match.start()
            while abs_start > seg_start and text[abs_start - 1] in " \t":
                abs_start -= 1
            split_pos = abs_start
            split_in_prose = True
            break
        if split_pos is not None:
            break

    if split_pos is None and unclosed_code_start is not None:
        split_pos = unclosed_code_start

    if split_pos is None and segments and segments[-1][1] == len(text):
        seg_start, seg_end = segments[-1]
        incomplete_rel = _find_incomplete_citation_tail_start(
            text[seg_start:seg_end],
            prev_ends_ascii_ident=(seg_start == 0 and prev_ends_ascii_ident),
        )
        if incomplete_rel is not None:
            split_pos = seg_start + incomplete_rel
            split_in_prose = True

    if split_pos is None:
        stripped = text.rstrip(" \t")
        if len(stripped) < len(text):
            split_pos = len(stripped)
        else:
            split_pos = len(text)

    flushed = text[:split_pos]
    pending = text[split_pos:]
    if not flushed:
        next_line_start, next_fence = at_line_start, code_fence
    elif split_in_prose:
        next_line_start, next_fence = flushed.endswith("\n"), None
    else:
        next_line_start, next_fence = flushed.endswith("\n"), end_fence
    return flushed, pending, next_line_start, next_fence


def _split_unbuffered_citation_tail(text: str) -> tuple[str, str]:
    """Hold syntactic prose citation brackets (or incomplete prefixes) until RUN_COMPLETED resolves them."""
    flushed, pending, _, _ = _split_unbuffered_citation_tail_stateful(text)
    return flushed, pending


def _starts_with_opening_fence(text: str) -> bool:
    """Return True if ``text`` starts at column 0 with a CommonMark §4.5 opening code fence."""
    match = agent_service._FENCE_OPEN_RE.match(text)
    if not match:
        return False
    if match.group(2)[0] != "`":
        return True
    nl_idx = text.find("\n", match.end())
    line_end = len(text) if nl_idx == -1 else nl_idx
    return text.find("`", match.end(), line_end) == -1


def _resolve_turn_eof_pending(
    pending: str,
    *,
    at_line_start: bool,
    code_fence: str | None,
    has_prior_turn_text: bool = True,
    prior_ends_non_ws: bool = False,
    prev_ends_ascii_ident: bool = False,
) -> str:
    """Resolve a held tail at turn EOF without leaking unverified prose citations or dropping code."""
    if not pending:
        return ""
    segments, _, _ = _prose_segments(
        pending,
        at_line_start=at_line_start,
        code_fence=code_fence,
        hold_incomplete=False,
    )
    if not segments:
        return pending
    out: list[str] = []
    cursor = 0
    stripped_any = False

    for seg_start, seg_end in segments:
        if seg_start > cursor:
            out.append(pending[cursor:seg_start])
        seg = pending[seg_start:seg_end]
        # Each cluster is (cluster_start, cluster_end, first_nonempty_inner_ws)
        clusters: list[tuple[int, int, str]] = []
        for match in _COMPLETE_CITATION_BRACKET_RE.finditer(seg):
            if _is_zero_math_bracket(match.group(1)):
                continue
            if match.start() == 0 and seg_start == 0 and prev_ends_ascii_ident:
                continue
            m_start, m_end = match.start(), match.end()
            if clusters:
                gap = seg[clusters[-1][1] : m_start]
                if not gap.strip(" \t"):
                    clusters[-1] = (clusters[-1][0], m_end, clusters[-1][2] or gap)
                    continue
            clusters.append((m_start, m_end, ""))

        seg_parts: list[str] = []
        pos = 0
        for c_start, c_end, inner_ws in clusters:
            stripped_any = True
            before = seg[pos:c_start]
            # Trim horizontal space at the deleted citation cluster ONLY when followed by whitespace,
            # punctuation, or EOF (never gluing adjacent tokens like "Use [99]`code`" or "A [99]B"),
            # and swallow space immediately after the cluster if it precedes punctuation ("Code [99] :").
            after_seg_idx = c_end
            ws_end = after_seg_idx
            while ws_end < len(seg) and seg[ws_end] in " \t":
                ws_end += 1
            if ws_end > after_seg_idx and ws_end < len(seg) and seg[ws_end] in _PUNCT_CHARS:
                after_seg_idx = ws_end
            after_abs = seg_start + after_seg_idx
            next_ch = pending[after_abs] if after_abs < len(pending) else ""
            if not next_ch or next_ch in " \t\r\n" or next_ch in _PUNCT_CHARS:
                seg_parts.append(before.rstrip(" \t"))
            else:
                has_preceding_non_ws = (
                    (bool(before) and not before[-1].isspace())
                    or (not before and pos > 0 and not seg[pos - 1].isspace())
                    or (not before and pos == 0 and seg_start > 0 and not pending[seg_start - 1].isspace())
                    or (not before and pos == 0 and seg_start == 0 and prior_ends_non_ws)
                )
                if inner_ws and has_preceding_non_ws:
                    seg_parts.append(before + inner_ws)
                else:
                    seg_parts.append(before)
            pos = after_seg_idx
        seg_parts.append(seg[pos:])
        out.append("".join(seg_parts))
        cursor = seg_end
    if cursor < len(pending):
        out.append(pending[cursor:])
    resolved = "".join(out)
    if stripped_any:
        resolved = resolved.rstrip(" \t")
        if not has_prior_turn_text:
            resolved = resolved.lstrip(" \t")
        if not resolved.strip():
            return ""
    return resolved


def _match_post_tool_turn_suffix(streamed: str, canonical: str) -> str | None:
    """Return unstreamed suffix if ``canonical`` extends or equals ``streamed``, else ``None``."""
    if not streamed or not canonical:
        return None
    if canonical.startswith(streamed):
        return canonical[len(streamed) :]
    norm_streamed = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", streamed.lstrip())
    if norm_streamed and canonical.startswith(norm_streamed):
        return canonical[len(norm_streamed) :]
    if norm_streamed.rstrip() == canonical:
        return ""
    return None


def _compute_unstreamed_suffix(
    streamed: str,
    canonical: str,
    *,
    post_tool_turn: bool = False,
) -> str:
    """Return only the unstreamed remainder of canonical output without duplicating or corrupting text."""
    if not canonical:
        return ""
    if not streamed:
        return canonical
    matched = _match_post_tool_turn_suffix(streamed, canonical)
    if matched is not None:
        return matched
    norm_streamed = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", streamed.lstrip())
    if not post_tool_turn:
        norm_trimmed = norm_streamed.rstrip()
        if norm_trimmed and canonical.startswith(norm_trimmed):
            tail = canonical[len(norm_trimmed) :]
            if not tail or not tail[0].isalnum():
                return tail
    if streamed.endswith("\n") or (
        not post_tool_turn
        and not norm_streamed
        and not _starts_with_opening_fence(canonical)
    ):
        return canonical
    return f"\n\n{canonical}"


@router.post("/{agent_id}/chat/completions")
async def chat_completions(
    agent_id: str,
    body: ChatCompletionRequest,
    _user: User = Depends(get_current_user),
    owner_key: str = Depends(get_conversation_owner),
    principal: VerifiedPrincipal = Depends(require_principal_assertion),
    session: AsyncSession = Depends(get_session),
    engine_manager: EngineManager = Depends(get_engine_manager),
    llm: LLMClient = Depends(get_llm),
    tool_registry: ToolRegistry = Depends(get_tool_registry),
    agent_runtime: AgentRuntime = Depends(get_agent_runtime),
):
    agent = await svc.get_agent(session, agent_id, owner_key=owner_key)
    query, history = _split_query(body.messages)

    plan = svc.build_ask_context(agent=agent, query=query, history=history, user_name=_user.name)
    if not llm.configured:
        raise ConfigurationError("尚未配置 LLM，无法生成回答")

    persona = getattr(agent, "persona", None) or {}
    agent_knowledge_only = bool(
        getattr(agent, "knowledge_only", False)
        or (isinstance(persona, dict) and persona.get("knowledge_only") is True)
        or (isinstance(persona, dict) and persona.get("web_enabled") is False)
    )
    resolved_sources = await svc.resolve_sources(
        session,
        agent,
        plan.source_ids,
        principal=principal,
        include_project_sources=True,
    )

    if plan.route_decision is None:
        routed = await route_query_async(
            query,
            prior_turns=history,
            has_thread_history=bool(history),
            has_sources=bool(resolved_sources),
            web_enabled=not agent_knowledge_only,
            scoped=bool(plan.source_ids),
            llm_client=llm if settings.decision_provider == "llm" else None,
        )
        plan.route_decision = routed.to_dict()

    initial_degraded = bool((plan.route_decision or {}).get("degraded", False))
    initial_degraded_reason = (plan.route_decision or {}).get("degraded_reason")

    created = int(time.time())
    model = body.model or f"sag:{agent.name}"
    cid = f"chatcmpl-{agent_id[:12]}-{created}"

    def _events():
        # 无状态：thread_id=None → 不落库；复用同一 Agent 循环
        return agent_service.generate_stream(
            SessionLocal,
            plan=plan,
            agent=agent,
            thread_id=None,
            engine_manager=engine_manager,
            llm=llm,
            tool_registry=tool_registry,
            runtime=agent_runtime,
            knowledge_only=agent_knowledge_only,
            principal=principal,
            temperature=body.temperature,
            max_tokens=body.max_tokens,
        )

    if body.stream:

        async def gen():
            prior_streamed_parts: list[str] = []
            last_rotated_turn = ""
            streamed_parts: list[str] = []
            buffered_parts: list[str] = []
            pending_bracket = ""
            stream_at_line_start = True
            stream_code_fence: str | None = None
            stream_ends_ascii_ident = False
            should_buffer = bool(plan.citations or plan.session_citations)
            streamed_before_tool = False
            need_turn_separator = False
            errored = False
            final_degraded = initial_degraded
            final_degraded_reason = initial_degraded_reason
            final_citations: list[dict] = list(plan.citations)

            def _rotate_streamed_turn() -> str | None:
                nonlocal pending_bracket, streamed_before_tool, need_turn_separator
                nonlocal stream_at_line_start, stream_code_fence, stream_ends_ascii_ident, last_rotated_turn
                flushed_eof: str | None = None
                if not should_buffer:
                    if pending_bracket:
                        if pending_bracket.isspace():
                            eof_tail = pending_bracket if streamed_parts else ""
                        else:
                            eof_tail = _resolve_turn_eof_pending(
                                pending_bracket,
                                at_line_start=stream_at_line_start,
                                code_fence=stream_code_fence,
                                has_prior_turn_text=bool(streamed_parts),
                                prior_ends_non_ws=bool(streamed_parts) and not streamed_parts[-1][-1].isspace(),
                                prev_ends_ascii_ident=stream_ends_ascii_ident,
                            )
                        pending_bracket = ""
                        if eof_tail:
                            streamed_parts.append(eof_tail)
                            if need_turn_separator:
                                need_turn_separator = False
                                flushed_eof = eof_tail if eof_tail.startswith("\n") else f"\n\n{eof_tail}"
                            else:
                                flushed_eof = eof_tail
                    if streamed_parts:
                        streamed_before_tool = True
                        last_rotated_turn = "".join(streamed_parts)
                        need_turn_separator = not streamed_parts[-1].endswith("\n")
                        prior_streamed_parts.extend(streamed_parts)
                        streamed_parts.clear()
                    stream_at_line_start = True
                    stream_code_fence = None
                    stream_ends_ascii_ident = False
                return flushed_eof

            def chunk(delta: dict, finish: str | None = None, *, sag_meta: dict | None = None) -> str:
                payload: dict = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                if sag_meta is not None:
                    payload["sag"] = sag_meta
                return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            yield chunk({"role": "assistant"})
            async for event in _events():
                payload = event.data.get("payload") or {}
                if event.type == EventType.RUN_STARTED.value:
                    if "degraded" in payload:
                        final_degraded = bool(payload.get("degraded"))
                        final_degraded_reason = payload.get("degraded_reason") or final_degraded_reason
                    if payload.get("grounding_required"):
                        should_buffer = True
                        if pending_bracket:
                            buffered_parts.append(pending_bracket)
                            pending_bracket = ""
                elif event.type == EventType.TURN_STARTED.value:
                    if not should_buffer and (streamed_parts or pending_bracket):
                        flushed_eof = _rotate_streamed_turn()
                        if flushed_eof:
                            yield chunk({"content": flushed_eof})
                elif event.type == EventType.TOOL_STARTED.value:
                    flushed_eof = _rotate_streamed_turn()
                    if flushed_eof:
                        yield chunk({"content": flushed_eof})
                    if payload.get("name") in _GROUNDED_TOOL_NAMES:
                        should_buffer = True
                elif event.type == EventType.TOOL_FAILED.value:
                    flushed_eof = _rotate_streamed_turn()
                    if flushed_eof:
                        yield chunk({"content": flushed_eof})
                elif event.type == EventType.MESSAGE_DELTA.value:
                    delta = str(payload.get("delta") or "")
                    if not delta:
                        continue
                    if should_buffer:
                        buffered_parts.append(delta)
                    else:
                        (
                            flush_text,
                            pending_bracket,
                            stream_at_line_start,
                            stream_code_fence,
                        ) = _split_unbuffered_citation_tail_stateful(
                            pending_bracket + delta,
                            at_line_start=stream_at_line_start,
                            code_fence=stream_code_fence,
                            prev_ends_ascii_ident=stream_ends_ascii_ident,
                        )
                        if flush_text:
                            stream_ends_ascii_ident = bool(_ASCII_IDENT_CHAR_RE.match(flush_text[-1]))
                            streamed_parts.append(flush_text)
                            if need_turn_separator:
                                need_turn_separator = False
                                out_text = flush_text if flush_text.startswith("\n") else f"\n\n{flush_text}"
                            else:
                                out_text = flush_text
                            yield chunk({"content": out_text})
                elif event.type == EventType.RUN_COMPLETED.value:
                    canonical = str(payload.get("output") or "")
                    turn_streamed = "".join(streamed_parts)
                    all_streamed = "".join(prior_streamed_parts) + turn_streamed
                    pending_bracket = ""
                    if "degraded" in payload:
                        final_degraded = bool(payload.get("degraded"))
                        final_degraded_reason = payload.get("degraded_reason") or final_degraded_reason
                    if "citations" in payload and payload["citations"] is not None:
                        final_citations = list(payload["citations"])
                    if turn_streamed:
                        suffix = _compute_unstreamed_suffix(
                            turn_streamed,
                            canonical,
                            post_tool_turn=False,
                        )
                    elif (
                        last_rotated_turn
                        and (matched_last := _match_post_tool_turn_suffix(last_rotated_turn, canonical)) is not None
                    ):
                        suffix = matched_last
                    else:
                        suffix = _compute_unstreamed_suffix(
                            all_streamed,
                            canonical,
                            post_tool_turn=streamed_before_tool,
                        )
                    if suffix:
                        yield chunk({"content": suffix})
                elif event.type in (EventType.RUN_FAILED.value, EventType.RUN_CANCELLED.value):
                    pending_bracket = ""
                    error = payload.get("error") or {}
                    err_msg = str(error.get("message") or "Generation failed")
                    err_code = str(error.get("code") or "stream_error")
                    yield chunk({}, finish="error")
                    yield (
                        "data: "
                        + json.dumps(
                            {
                                "error": {
                                    "message": err_msg,
                                    "type": "server_error",
                                    "code": err_code,
                                }
                            },
                            ensure_ascii=False,
                        )
                        + "\n\n"
                    )
                    errored = True
            if not errored:
                yield chunk(
                    {},
                    finish="stop",
                    sag_meta={
                        "citations": final_citations,
                        "sources": len(final_citations),
                        "degraded": final_degraded,
                        "degraded_reason": final_degraded_reason,
                    },
                )
            yield "data: [DONE]\n\n"

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        if initial_degraded:
            headers["X-SAG-Degraded"] = "true"
        return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)

    # 非流式：消费同一事件流，聚合为最终答案
    parts: list[str] = []
    final_output = ""
    completed_seen = False
    grounding_active = bool(plan.citations or plan.session_citations)
    citations = plan.citations
    usage: dict = {}
    final_degraded = initial_degraded
    final_degraded_reason = initial_degraded_reason
    async for event in _events():
        payload = event.data.get("payload") or {}
        if event.type == EventType.RUN_STARTED.value:
            if "degraded" in payload:
                final_degraded = bool(payload.get("degraded"))
                final_degraded_reason = payload.get("degraded_reason") or final_degraded_reason
            if payload.get("grounding_required"):
                grounding_active = True
        elif event.type == EventType.TOOL_STARTED.value:
            if payload.get("name") in _GROUNDED_TOOL_NAMES:
                grounding_active = True
        elif event.type == EventType.MESSAGE_DELTA.value:
            parts.append(payload["delta"])
        elif event.type == EventType.RUN_COMPLETED.value:
            completed_seen = True
            final_output = str(payload.get("output") or "")
            if "citations" in payload:
                citations = payload["citations"] if payload["citations"] is not None else []
            if "degraded" in payload:
                final_degraded = bool(payload.get("degraded"))
                final_degraded_reason = payload.get("degraded_reason") or final_degraded_reason
            usage = payload.get("usage") or {}
        elif event.type in (EventType.RUN_FAILED.value, EventType.RUN_CANCELLED.value):
            error = payload.get("error") or {}
            raise UpstreamError(error.get("message", "Generation failed"))
    return {
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": (
                        final_output
                        if completed_seen
                        else ("" if grounding_active else "".join(parts))
                    ),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
        # sag 扩展：引用溯源与降级状态（标准客户端忽略未知字段）
        "sag": {
            "citations": citations,
            "sources": len(citations),
            "degraded": final_degraded,
            "degraded_reason": final_degraded_reason,
        },
    }
