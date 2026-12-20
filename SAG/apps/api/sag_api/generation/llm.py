"""Unified LLM client for generation, streaming, and Agent tool calls.

Every configured provider uses the same LiteLLM boundary. Provider-specific
model routing and capability rules live in ``core.model_providers``; this
adapter only translates the normalized response into sag_agent events.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable

from sag_agent import CancellationToken, ModelChunk, ModelRequest, Usage
from sag_agent import ToolCall as RuntimeToolCall
from sag_api.core.config import Settings
from sag_api.core.error_taxonomy import ErrorCode, ErrorLayer, ErrorStage
from sag_api.core.errors import (
    ApiError,
    ConfigurationError,
    ServiceUnavailableError,
    UpstreamError,
)
from sag_api.core.litellm_policy import (
    _with_json_object,
    apply_litellm_completion_policy,
    omit_stream_options_scope,
    policy_settings_scope,
    should_downgrade_json_schema,
    supports_interleaved_thinking,
)
from sag_api.core.logging import get_logger
from sag_api.core.token_usage import extract_chat_usage, record_llm_usage

log = get_logger("generation")

Message = dict[str, Any]


@runtime_checkable
class StructuredLLMClient(Protocol):
    """Unified protocol for any LLM client or test double supporting structured output."""

    @property
    def configured(self) -> bool: ...

    async def complete(
        self,
        messages: list[Message],
        *,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str: ...


@runtime_checkable
class StreamingStructuredLLMClient(StructuredLLMClient, Protocol):
    """Extended protocol for clients that also support streaming structured completions."""

    def stream_complete(
        self,
        messages: list[Message],
        *,
        response_format: dict[str, Any] | None = None,
        enable_thinking: bool | None = None,
        thinking_budget: int | None = None,
    ) -> AsyncIterator[str]: ...


async def _litellm_completion(**kwargs: Any) -> Any:
    """Import lazily so an unconfigured server can still start without provider work."""
    from litellm import acompletion

    return await acompletion(**kwargs)


def _attr(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


_URL_CRED_RE = re.compile(
    r"(?<![a-zA-Z0-9+.-])([a-zA-Z][a-zA-Z0-9+.-]{0,31}+://)([^:@/\s]*+):([^@/\s]++)@"
)
_AUTH_HEADER_RE = re.compile(r"(?ia)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}")
_JWT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}(?![A-Za-z0-9_-])"
)
_CTM_MCP_RE = re.compile(r"\bctm_mcp_[A-Za-z0-9_-]{12,}\b")
_PREFIX_DASH_KEY_RE = re.compile(r"(?ia)\b(?:sk|pk|rk)-[A-Za-z0-9_-]{8,}\b")
_PREFIX_SEP_KEY_RE = re.compile(r"(?ia)\b(?:sk|pk|rk|api|token)[_-][A-Za-z0-9_-]{12,}\b")

_KV_SECRET_NAMES = (
    r"api[_-]?key|secret[_-]?key|access[_-]?token|refresh[_-]?token"
    r"|authorization|token|password|passwd|secret"
)
_KV_DOUBLE_ESCAPED_JSON_RE = re.compile(
    rf'(?ia)\\\\"({_KV_SECRET_NAMES})\\\\"\s*+[=:]\s*+\\\\"'
    r'(?!(?:\[REDACTED\]|(?:bearer|basic|token)\s++\[REDACTED\])\\\\")'
    r'(?:\\\\\\\\\\\\\\\\|\\\\\\\\\\\\"|\\{1,7}+[^"\\]|[^"\\])*+(?:\\\\"|\\*+(?="|$))'
)
_KV_SINGLE_ESCAPED_JSON_RE = re.compile(
    rf'(?ia)(?<!\\)\\"({_KV_SECRET_NAMES})\\"\s*+[=:]\s*+\\"'
    r'(?!(?:\[REDACTED\]|(?:bearer|basic|token)\s++\[REDACTED\])\\")'
    r'(?:\\\\\\\\|\\\\\\"|\\{1,3}+[^"\\]|[^"\\])*+(?:\\"|\\*+(?="|$))'
)
_KV_QUOTED_RE = re.compile(
    rf"""(?ia)(['"]?)\b({_KV_SECRET_NAMES})\1\s*+[=:]\s*+"""
    r"""(?:"(?!\[REDACTED\]"|(?:bearer|basic|token)\s++\[REDACTED\]")(?:\\[\s\S]|[^"\\])*+(?:"|\\?$)"""
    r"""|'(?!\[REDACTED\]'|(?:bearer|basic|token)\s++\[REDACTED\]')(?:\\[\s\S]|[^'\\])*+(?:'|\\?$))"""
)
_KV_UNQUOTED_RE = re.compile(
    rf"""(?ia)(['"]?)\b({_KV_SECRET_NAMES})\1\s*+[=:]\s*+"""
    r"""(?![{"'\\]|\[(?!REDACTED\])|(?:\[REDACTED\]|(?:bearer|basic|token)\s++\[REDACTED\])(?=$|[\s,'";}\]]))"""
    r"""(?:(?:bearer|basic|token)[ \t]++)?(?:\[REDACTED\]|[^\s,'";}\]])++"""
)

_SECRET_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # 1. Credentials embedded in URLs (http/https/postgresql/redis/etc., including empty-user ACL URLs)
    (_URL_CRED_RE, r"\1[REDACTED]:[REDACTED]@"),
    # 2. Bearer / Basic auth headers
    (_AUTH_HEADER_RE, r"\1 [REDACTED]"),
    # 3. Standalone JWTs (3-part base64url starting with eyJ)
    (_JWT_RE, "[REDACTED]"),
    # 4. Continuum MCP service tokens
    (_CTM_MCP_RE, "[REDACTED]"),
    # 5. Prefixed API / secret keys (sk-, pk-, rk-, api_, token_)
    (_PREFIX_DASH_KEY_RE, "[REDACTED]"),
    (_PREFIX_SEP_KEY_RE, "[REDACTED]"),
    # 6a. Double- & single-escaped JSON key-value secret assignments
    (_KV_DOUBLE_ESCAPED_JSON_RE, r"\1=[REDACTED]"),
    (_KV_SINGLE_ESCAPED_JSON_RE, r"\1=[REDACTED]"),
    # 6b. Quoted key-value secret assignments (closed or truncated, supporting escaped inner quotes & multiline)
    (_KV_QUOTED_RE, r"\2=[REDACTED]"),
    # 6c. Unquoted single-token or auth-scheme secret assignments (skip nested JSON objects/arrays)
    (_KV_UNQUOTED_RE, r"\2=[REDACTED]"),
)

_PREFIX_KEY_HINTS: tuple[str, ...] = (
    "sk-",
    "pk-",
    "rk-",
    "sk_",
    "pk_",
    "rk_",
    "api_",
    "api-",
    "token_",
    "token-",
)
_KV_KEY_HINTS: tuple[str, ...] = ("key", "token", "authorization", "pass", "secret")


def redact_secrets(text: str) -> str:
    """Canonical secret redaction for LLM error messages, sandbox stdout/errors, and traces."""
    if not text:
        return ""
    cleaned = text
    # Necessary-condition C-speed substring pre-filters keep benign/non-matching payloads
    # strictly O(N) at <0.2ms for 20KB+ buffers without changing any match semantics.
    if "://" in cleaned and "@" in cleaned:
        cleaned = _URL_CRED_RE.sub(r"\1[REDACTED]:[REDACTED]@", cleaned)
    low = cleaned.lower()
    if "bearer" in low or "basic" in low:
        cleaned = _AUTH_HEADER_RE.sub(r"\1 [REDACTED]", cleaned)
    if "eyJ" in cleaned and "." in cleaned:
        cleaned = _JWT_RE.sub("[REDACTED]", cleaned)
    if "ctm_mcp_" in cleaned:
        cleaned = _CTM_MCP_RE.sub("[REDACTED]", cleaned)
    if ("-" in cleaned or "_" in cleaned) and any(h in low for h in _PREFIX_KEY_HINTS):
        cleaned = _PREFIX_DASH_KEY_RE.sub("[REDACTED]", cleaned)
        cleaned = _PREFIX_SEP_KEY_RE.sub("[REDACTED]", cleaned)
    if ("=" in cleaned or ":" in cleaned) and any(h in low for h in _KV_KEY_HINTS):
        if '\\"' in cleaned:
            if '\\\\"' in cleaned:
                cleaned = _KV_DOUBLE_ESCAPED_JSON_RE.sub(r"\1=[REDACTED]", cleaned)
            cleaned = _KV_SINGLE_ESCAPED_JSON_RE.sub(r"\1=[REDACTED]", cleaned)
        if '"' in cleaned or "'" in cleaned:
            cleaned = _KV_QUOTED_RE.sub(r"\2=[REDACTED]", cleaned)
        cleaned = _KV_UNQUOTED_RE.sub(r"\2=[REDACTED]", cleaned)
    return cleaned


def sanitize_llm_error_message(error: object, *, max_length: int = 320) -> str:
    """Redact credentials, internal URLs/passwords, and control chars from upstream LLM errors (SAG-CHAT-003)."""
    text = str(error or "").replace("\r", " ").replace("\n", " ")
    text = " ".join(text.split())
    text = redact_secrets(text)
    if len(text) > max_length:
        text = text[: max_length - 1].rstrip() + "…"
    return text


def _classify_llm_error(e: Exception, *, stage: ErrorStage) -> ApiError:
    """把 LiteLLM 的裸异常拆分为带 layer/stage 的领域异常。

    历史上所有厂商错误都塌缩成一个 ``UpstreamError``，研发无法区分
    「超时/限流（可重试）」与「鉴权/请求非法（改配置才行）」。这里按
    LiteLLM 的异常类型名与 status_code 做粗分类，全部归到 LLM 层。
    """
    name = type(e).__name__
    status = getattr(e, "status_code", None)
    safe_text = sanitize_llm_error_message(e)
    detail = f"{name}: {safe_text}" if safe_text else name
    # 超时 / 限流 / 连接失败 / 5xx 服务暂不可用 —— 可安全重试
    _retryable_names = {
        "Timeout",
        "TimeoutError",
        "APITimeoutError",
        "APIConnectionError",
        "RateLimitError",
        "ServiceUnavailableError",
        "InternalServerError",
        "BadGatewayError",
        "GatewayTimeoutError",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "RemoteProtocolError",
    }
    is_retryable_status = status in {408, 429} or (
        isinstance(status, int) and not isinstance(status, bool) and 500 <= status < 600
    )
    if name in _retryable_names or isinstance(e, (TimeoutError, ConnectionError)) or is_retryable_status:
        return ServiceUnavailableError(
            f"模型调用暂时失败（{name}），请稍后重试：{safe_text}",
            code=ErrorCode.LLM_UNAVAILABLE,
            layer=ErrorLayer.LLM,
            stage=stage,
        )
    # 鉴权失败 —— API key / 权限问题，需改配置
    if name in {"AuthenticationError", "PermissionDeniedError"} or status in {401, 403}:
        return ConfigurationError(
            f"模型鉴权失败（{name}），请检查 API Key 配置",
            code=ErrorCode.LLM_AUTH_ERROR,
            layer=ErrorLayer.LLM,
            stage=ErrorStage.CONFIG,
        )
    # 请求非法 / 上下文超限 —— 请求本身的问题
    if name in {"BadRequestError", "ContextWindowExceededError", "UnprocessableEntityError"} or status in {400, 422}:
        return UpstreamError(
            f"模型拒绝请求（{name}）：{safe_text}",
            code=ErrorCode.LLM_BAD_REQUEST,
            layer=ErrorLayer.LLM,
            stage=stage,
        )
    # 其它一律归为通用生成失败
    return UpstreamError(f"生成失败：{detail}", layer=ErrorLayer.LLM, stage=stage)


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def configured(self) -> bool:
        return self._settings.llm_configured

    def _ensure_configured(self) -> None:
        if not self.configured:
            raise ConfigurationError("尚未配置 LLM（SAG_LLM_PROVIDER / SAG_LLM_API_KEY / SAG_LLM_MODEL）")

    async def _create_completion(
        self,
        messages: list[Message],
        *,
        stream: bool = False,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model_override: str | None = None,
        extra_body_override: dict[str, Any] | None = None,
        thinking_override: tuple[bool, int | None] | None = None,
    ) -> Any:
        from sag_api.core.model_providers import get_model_provider

        provider = get_model_provider(self._settings.llm_provider)
        resolved_temperature = (
            provider.resolve_temperature(float(temperature))
            if temperature is not None
            else self._settings.effective_llm_temperature
        )
        resolved_max_tokens = (
            max(1, min(int(max_tokens), int(self._settings.effective_llm_context_window)))
            if max_tokens is not None
            else self._settings.llm_max_tokens
        )
        routed_model = (
            provider.route_model(model_override)
            if model_override and model_override.strip()
            else self._settings.routed_llm_model
        )
        request: dict[str, Any] = {
            "model": routed_model,
            "api_key": self._settings.llm_api_key,
            "timeout": self._settings.llm_timeout_ms / 1000,
            "num_retries": self._settings.llm_max_retries,
            "messages": messages,
            "temperature": resolved_temperature,
            "max_tokens": resolved_max_tokens,
            "stream": stream,
        }
        if tools:
            request["tools"] = tools
            if tool_choice is not None:
                request["tool_choice"] = tool_choice
        if response_format is not None:
            structured_mode = self._settings.llm_structured_output_mode
            if structured_mode == "prompt_only":
                pass  # Honor prompt_only consistently by omitting response_format before LiteLLM calls.
            elif structured_mode == "json_object" and response_format.get("type") == "json_schema":
                request["response_format"] = {"type": "json_object"}
            else:
                request["response_format"] = response_format
                # SAG-CHAT-003: avoid multiplicative retries across structured-output fallback tiers
                if structured_mode == "auto":
                    request["num_retries"] = 0
        if extra_body_override:
            merged_extra = dict(self._settings.llm_extra_body or {})
            merged_extra.update(extra_body_override)
            request["extra_body"] = merged_extra
        if thinking_override is not None:
            request["_sag_thinking_override"] = thinking_override
        if self._settings.llm_base_url:
            request["api_base"] = self._settings.llm_base_url
        normalized = apply_litellm_completion_policy(self._settings, request)
        with policy_settings_scope(self._settings):
            try:
                return await _litellm_completion(**normalized)
            except Exception as err:
                if stream and "stream_options" in normalized and "stream_options" in str(err).casefold():
                    fallback_request = dict(request)
                    fallback_request["stream_options"] = None
                    fallback_request["num_retries"] = 0
                    with omit_stream_options_scope(True):
                        return await _litellm_completion(
                            **apply_litellm_completion_policy(self._settings, fallback_request)
                        )
                if not stream and should_downgrade_json_schema(err, normalized, self._settings):
                    json_obj_req = _with_json_object(normalized)
                    json_obj_req["num_retries"] = 0
                    try:
                        return await _litellm_completion(**json_obj_req)
                    except Exception as inner_err:
                        status = getattr(inner_err, "status_code", None)
                        if (
                            self._settings.llm_structured_output_mode == "auto"
                            and status in {400, 422}
                            and "response_format" in str(inner_err).casefold()
                        ):
                            plain_req = dict(json_obj_req)
                            plain_req.pop("response_format", None)
                            plain_req["num_retries"] = 0
                            return await _litellm_completion(**plain_req)
                        raise
                if (
                    self._settings.llm_structured_output_mode == "auto"
                    and not stream
                    and "response_format" in normalized
                    and getattr(err, "status_code", None) in {400, 422}
                    and "response_format" in str(err).casefold()
                ):
                    plain_req = dict(normalized)
                    plain_req.pop("response_format", None)
                    plain_req["num_retries"] = 0
                    return await _litellm_completion(**plain_req)
                raise

    @staticmethod
    async def _close_stream(stream: Any) -> None:
        close = getattr(stream, "close", None) or getattr(stream, "aclose", None)
        if close is None:
            return
        result = close()
        if inspect.isawaitable(result):
            await result

    async def stream_turn(
        self,
        request: ModelRequest,
        cancellation: CancellationToken,
    ) -> AsyncIterator[ModelChunk]:
        """Stream one provider turn, including native function calls.

        A direct answer and a tool decision now share one provider request. This is
        the adapter required by sag_agent.ModelProvider.
        """

        self._ensure_configured()
        keep_reasoning = supports_interleaved_thinking(self._settings.routed_llm_model)
        serialized_messages = [
            message.to_model_dict(include_reasoning=keep_reasoning)
            for message in request.messages
        ]
        tool_parts: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        latest_raw_usage: Any = None
        collected_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage_recorded = False
        stream = None
        req_meta = getattr(request, "metadata", None) or {}
        req_temperature = req_meta.get("temperature")
        req_max_tokens = req_meta.get("max_tokens")
        req_enable_thinking = req_meta.get("enable_thinking")
        req_thinking_budget = req_meta.get("thinking_budget")
        thinking_override: tuple[bool, int | None] | None = None
        if req_enable_thinking is not None:
            thinking_override = (
                bool(req_enable_thinking),
                int(req_thinking_budget) if req_thinking_budget is not None else None,
            )
        _TRANSIENT_STREAM_ERRORS = {
            "MidStreamFallbackError",
            "APIConnectionError",
            "APITimeoutError",
            "Timeout",
            "TimeoutError",
            "ReadTimeout",
            "RemoteProtocolError",
            "ServiceUnavailableError",
            "BadGatewayError",
            "GatewayTimeoutError",
            "InternalServerError",
        }
        first_chunk_timeout = min(45.0, max(10.0, self._settings.llm_timeout_ms / 1000))
        max_attempts = 2
        try:
            for attempt in range(max_attempts):
                try:
                    stream = await self._create_completion(
                        serialized_messages,
                        tools=list(request.tools) or None,
                        tool_choice=request.tool_choice if request.tools else None,
                        stream=True,
                        temperature=(float(req_temperature) if req_temperature is not None else None),
                        max_tokens=(int(req_max_tokens) if req_max_tokens is not None else None),
                        thinking_override=thinking_override,
                    )
                    stream_iter = stream.__aiter__()
                    received_any_chunk = False
                    while True:
                        cancellation.raise_if_cancelled()
                        try:
                            if not received_any_chunk and attempt + 1 < max_attempts:
                                chunk = await asyncio.wait_for(
                                    stream_iter.__anext__(),
                                    timeout=first_chunk_timeout,
                                )
                            else:
                                chunk = await stream_iter.__anext__()
                        except StopAsyncIteration:
                            break
                        received_any_chunk = True
                        cancellation.raise_if_cancelled()
                        choices = _attr(chunk, "choices", []) or []
                        if choices:
                            choice = choices[0]
                            finish_reason = _attr(choice, "finish_reason") or finish_reason
                            delta = _attr(choice, "delta", {})
                            reasoning_tok = _attr(delta, "reasoning_content")
                            if reasoning_tok:
                                reasoning_str = str(reasoning_tok)
                                reasoning_parts.append(reasoning_str)
                                yield ModelChunk(reasoning_delta=reasoning_str)
                            token = _attr(delta, "content")
                            if token:
                                collected_parts.append(token)
                                yield ModelChunk(text_delta=token)
                            for fallback_index, tool_delta in enumerate(_attr(delta, "tool_calls") or []):
                                index = _attr(tool_delta, "index")
                                index = fallback_index if index is None else int(index)
                                part = tool_parts.setdefault(
                                    index, {"id": "", "name": "", "arguments": ""}
                                )
                                tool_id = _attr(tool_delta, "id")
                                if tool_id:
                                    part["id"] += str(tool_id)
                                function = _attr(tool_delta, "function")
                                if function is not None:
                                    name = _attr(function, "name")
                                    arguments = _attr(function, "arguments")
                                    if name:
                                        part["name"] += str(name)
                                    if arguments:
                                        part["arguments"] += (
                                            arguments
                                            if isinstance(arguments, str)
                                            else json.dumps(arguments, ensure_ascii=False)
                                        )
                        raw_usage = _attr(chunk, "usage")
                        if raw_usage is not None:
                            latest_raw_usage = raw_usage
                            prompt_details = _attr(raw_usage, "prompt_tokens_details")
                            completion_details = _attr(raw_usage, "completion_tokens_details")
                            raw_reasoning_tokens = int(
                                _attr(completion_details, "reasoning_tokens", 0) or 0
                            )
                            if raw_reasoning_tokens == 0 and reasoning_parts:
                                from sag_api.core.text_utils import estimate_tokens

                                raw_reasoning_tokens = estimate_tokens("".join(reasoning_parts))
                            yield ModelChunk(
                                usage=Usage(
                                    input_tokens=int(_attr(raw_usage, "prompt_tokens", 0) or 0),
                                    output_tokens=int(_attr(raw_usage, "completion_tokens", 0) or 0),
                                    cached_tokens=int(_attr(prompt_details, "cached_tokens", 0) or 0),
                                    reasoning_tokens=raw_reasoning_tokens,
                                )
                            )
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as stream_err:  # noqa: BLE001
                    can_retry = (
                        attempt + 1 < max_attempts
                        and not collected_parts
                        and not reasoning_parts
                        and not tool_parts
                        and (
                            type(stream_err).__name__ in _TRANSIENT_STREAM_ERRORS
                            or isinstance(stream_err, (TimeoutError, ConnectionError))
                        )
                    )
                    if not can_retry:
                        raise
                    log.warning(
                        "LLM stream_turn stalled/failed before first output (%s); retrying once on fresh connection.",
                        type(stream_err).__name__,
                    )
                    if stream is not None:
                        try:
                            await self._close_stream(stream)
                        except Exception:  # noqa: BLE001
                            pass
                        stream = None
                    finish_reason = None
                    latest_raw_usage = None

            if latest_raw_usage is not None or collected_parts or reasoning_parts or tool_parts:
                tool_completion_text = (
                    "".join(reasoning_parts)
                    + "".join(collected_parts)
                    + "".join(
                        p.get("name", "") + p.get("arguments", "") for p in tool_parts.values()
                    )
                )
                record_llm_usage(
                    model=self._settings.llm_model,
                    usage=extract_chat_usage(latest_raw_usage, serialized_messages, tool_completion_text),
                    component="agent_turn",
                )
                usage_recorded = True

            calls: list[RuntimeToolCall] = []
            for index in sorted(tool_parts):
                part = tool_parts[index]
                raw_arguments = part["arguments"] or "{}"
                parse_error = None
                arguments: dict = {}
                try:
                    candidate = json.loads(raw_arguments)
                    if isinstance(candidate, dict):
                        arguments = candidate
                    else:
                        parse_error = "tool arguments must decode to an object"
                except (json.JSONDecodeError, TypeError) as exc:
                    parse_error = str(exc)
                calls.append(
                    RuntimeToolCall(
                        id=part["id"] or f"tool-{request.turn}-{index}",
                        name=part["name"],
                        arguments=arguments,
                        raw_arguments=raw_arguments,
                        parse_error=parse_error,
                    )
                )
            if calls or finish_reason:
                yield ModelChunk(tool_calls=tuple(calls), finish_reason=finish_reason)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            log.warning("LLM 轮次流式调用失败：%s: %s", type(e).__name__, sanitize_llm_error_message(e))
            raise _classify_llm_error(e, stage=ErrorStage.GENERATE) from e
        finally:
            if not usage_recorded and (
                latest_raw_usage is not None or collected_parts or reasoning_parts or tool_parts
            ):
                tool_completion_text = (
                    "".join(reasoning_parts)
                    + "".join(collected_parts)
                    + "".join(
                        p.get("name", "") + p.get("arguments", "") for p in tool_parts.values()
                    )
                )
                record_llm_usage(
                    model=self._settings.llm_model,
                    usage=extract_chat_usage(latest_raw_usage, serialized_messages, tool_completion_text),
                    component="agent_turn",
                )
                usage_recorded = True
            if stream is not None:
                try:
                    await self._close_stream(stream)
                except Exception as e:  # noqa: BLE001
                    log.debug("LLM 轮次流关闭失败：%s", e)

    async def complete(
        self,
        messages: list[Message],
        *,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self._ensure_configured()
        try:
            resp = await self._create_completion(
                messages,
                response_format=response_format,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            choices = _attr(resp, "choices", []) or []
            if not choices:
                raise UpstreamError(
                    "模型未返回候选答案",
                    code=ErrorCode.LLM_EMPTY_RESPONSE,
                    layer=ErrorLayer.LLM,
                    stage=ErrorStage.GENERATE,
                )
            content = _attr(_attr(choices[0], "message", {}), "content", "") or ""
            record_llm_usage(
                model=self._settings.llm_model,
                usage=extract_chat_usage(_attr(resp, "usage"), messages, content),
            )
            return content
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001
            raise _classify_llm_error(e, stage=ErrorStage.GENERATE) from e

    async def complete_with_options(
        self,
        messages: list[Message],
        *,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model_override: str | None = None,
        enable_thinking: bool | None = None,
        thinking_budget: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> str:
        """Completion with optional role-specific model override and bounded thinking controls."""
        self._ensure_configured()
        thinking_override: tuple[bool, int | None] | None = None
        if enable_thinking is not None:
            thinking_override = (
                bool(enable_thinking),
                int(thinking_budget) if thinking_budget is not None else None,
            )
        effective_model = (model_override or "").strip() or self._settings.llm_model
        try:
            resp = await self._create_completion(
                messages,
                response_format=response_format,
                temperature=temperature,
                max_tokens=max_tokens,
                model_override=model_override,
                extra_body_override=extra_body,
                thinking_override=thinking_override,
            )
            choices = _attr(resp, "choices", []) or []
            if not choices:
                raise UpstreamError(
                    "模型未返回候选答案",
                    code=ErrorCode.LLM_EMPTY_RESPONSE,
                    layer=ErrorLayer.LLM,
                    stage=ErrorStage.GENERATE,
                )
            content = _attr(_attr(choices[0], "message", {}), "content", "") or ""
            record_llm_usage(
                model=effective_model,
                usage=extract_chat_usage(_attr(resp, "usage"), messages, content),
            )
            return content
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001
            raise _classify_llm_error(e, stage=ErrorStage.GENERATE) from e

    async def stream_complete(
        self,
        messages: list[Message],
        *,
        response_format: dict[str, Any] | None = None,
        enable_thinking: bool | None = None,
        thinking_budget: int | None = None,
    ) -> AsyncIterator[str]:
        """Stream plain text completion deltas without the Agent/tool protocol."""

        self._ensure_configured()
        thinking_override: tuple[bool, int | None] | None = None
        if enable_thinking is not None:
            thinking_override = (
                bool(enable_thinking),
                int(thinking_budget) if thinking_budget is not None else None,
            )
        stream = None
        latest_raw_usage: Any = None
        collected_parts: list[str] = []
        usage_recorded = False
        try:
            stream = await self._create_completion(
                messages,
                stream=True,
                response_format=response_format,
                thinking_override=thinking_override,
            )
            async for chunk in stream:
                raw_usage = _attr(chunk, "usage")
                if raw_usage is not None:
                    latest_raw_usage = raw_usage
                choices = _attr(chunk, "choices", []) or []
                if not choices:
                    continue
                token = _attr(_attr(choices[0], "delta", {}), "content")
                if token:
                    collected_parts.append(token)
                    yield token
            if latest_raw_usage is not None or collected_parts:
                record_llm_usage(
                    model=self._settings.llm_model,
                    usage=extract_chat_usage(latest_raw_usage, messages, "".join(collected_parts)),
                )
                usage_recorded = True
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            raise _classify_llm_error(e, stage=ErrorStage.GENERATE) from e
        finally:
            if not usage_recorded and (latest_raw_usage is not None or collected_parts):
                record_llm_usage(
                    model=self._settings.llm_model,
                    usage=extract_chat_usage(latest_raw_usage, messages, "".join(collected_parts)),
                )
                usage_recorded = True
            # Closing explicitly makes browser aborts release the upstream HTTP
            # connection immediately, even when the stream is only partly read.
            if stream is not None:
                try:
                    await self._close_stream(stream)
                except Exception as e:  # noqa: BLE001
                    log.debug("LLM 流关闭失败：%s", e)
