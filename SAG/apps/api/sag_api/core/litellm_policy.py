"""Muse-wide LiteLLM request policy.

Generation calls can apply this policy directly.  zleap-sag calls LiteLLM
inside the dependency, so the application lifespan also installs the same
policy as a LiteLLM pre-call hook.  This keeps provider quirks in Muse without
patching ``site-packages``.
"""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from sag_api.core.config import Settings

_ACTIVE_POLICY_SETTINGS: contextvars.ContextVar[Settings | None] = contextvars.ContextVar(
    "sag_active_policy_settings",
    default=None,
)
_OMIT_STREAM_OPTIONS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "sag_omit_stream_options",
    default=False,
)
_INSTALLED_POLICY_STACK: list[Any] = []


class _PolicyRequest(dict):
    """Normalized LiteLLM request dict that remembers explicit stream_options opt-out idempotently."""

    def __init__(self, *args: Any, omit_stream_options: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._sag_omit_stream_options = omit_stream_options


@contextmanager
def policy_settings_scope(active_settings: Settings) -> Iterator[None]:
    """Bind the calling LLMClient's Settings for LiteLLM policy hooks."""
    token = _ACTIVE_POLICY_SETTINGS.set(active_settings)
    try:
        yield
    finally:
        _ACTIVE_POLICY_SETTINGS.reset(token)


@contextmanager
def omit_stream_options_scope(enabled: bool = True) -> Iterator[None]:
    """Suppress stream_options injection across nested LiteLLM policy hooks for the current task."""
    token = _OMIT_STREAM_OPTIONS.set(enabled)
    try:
        yield
    finally:
        _OMIT_STREAM_OPTIONS.reset(token)

_COMPLETION_CALL_TYPES = {"completion", "acompletion"}
_DEEPSEEK_V4_MODELS = {"deepseek-v4-flash", "deepseek-v4-pro"}
_ENABLE_THINKING_BODY_FAMILIES = (
    "qwen",
    "qwq",
    "deepseek",
    "glm-4.5",
    "glm-z1",
    "glm-5",
    "kimi-k2",
    "kimi-thinking",
    "minimax-m1",
    "minimax-m2",
)
_NATIVE_THINKING_FAMILIES = (
    "claude-3-7",
    "claude-3.7",
    "claude-sonnet-4",
    "claude-opus-4",
    "claude-haiku-4",
    "claude-4",
    "gemini-2.5",
    "gemini-3",
)


@dataclass(frozen=True)
class CapabilityKey:
    provider: str
    base_url: str
    model: str


class StructuredOutputCapabilityCache:
    def __init__(self) -> None:
        self._modes: dict[CapabilityKey, str] = {}
        self._locks: dict[CapabilityKey, asyncio.Lock] = {}

    def get(self, key: CapabilityKey) -> str | None:
        return self._modes.get(key)

    def mark(self, key: CapabilityKey, mode: str) -> None:
        self._modes[key] = mode

    def probe_lock(self, key: CapabilityKey) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock


def _capability_key(request: Mapping[str, Any], settings: Settings) -> CapabilityKey:
    model = str(request.get("model") or settings.routed_llm_model)
    explicit_provider = request.get("custom_llm_provider")
    provider = str(
        explicit_provider
        or (model.split("/", 1)[0] if "/" in model else settings.llm_provider)
    ).casefold()
    base_url = str(
        request.get("api_base")
        or request.get("base_url")
        or settings.llm_base_url
        or ""
    ).rstrip("/").casefold()
    return CapabilityKey(provider, base_url, model.casefold())


def _json_schema_request(request: Mapping[str, Any]) -> bool:
    response_format = request.get("response_format")
    return (
        isinstance(response_format, Mapping)
        and response_format.get("type") == "json_schema"
    )


def _with_json_object(request: Mapping[str, Any]) -> dict[str, Any]:
    changed = dict(request)
    changed["response_format"] = {"type": "json_object"}
    return changed


def _status_code(error: Exception) -> int | None:
    direct = getattr(error, "status_code", None)
    response = getattr(error, "response", None)
    value = direct if direct is not None else getattr(response, "status_code", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def should_downgrade_json_schema(
    error: Exception,
    request: Mapping[str, Any],
    settings: Settings,
) -> bool:
    if settings.llm_structured_output_mode != "auto":
        return False
    if not _json_schema_request(request) or _status_code(error) not in {400, 422}:
        return False
    summary = str(error).casefold()
    # The request check above already proves the rejected format was
    # ``json_schema``.  Some OpenAI-compatible gateways (including DeepSeek
    # v4 Flash) only report that the response_format *type* is unavailable,
    # without echoing the concrete type name.
    names_structured_output = "json_schema" in summary or "response_format" in summary
    unsupported = any(
        phrase in summary
        for phrase in (
            "not supported",
            "unsupported",
            "does not support",
            "isn't supported",
            "not support",
            "unavailable",
        )
    )
    return names_structured_output and unsupported


def _thinking_override(extra_body: object) -> bool | None:
    if not isinstance(extra_body, Mapping):
        return None
    direct = extra_body.get("enable_thinking")
    if isinstance(direct, bool):
        return direct
    thinking_cfg = extra_body.get("thinking")
    if isinstance(thinking_cfg, Mapping):
        thinking_type = str(thinking_cfg.get("type") or "").strip().lower()
        if thinking_type == "enabled":
            return True
        if thinking_type == "disabled":
            return False
    template_kwargs = extra_body.get("chat_template_kwargs")
    if isinstance(template_kwargs, Mapping):
        nested = template_kwargs.get("enable_thinking")
        if isinstance(nested, bool):
            return nested
    return None


def _is_openai_route(model: str, settings: Settings) -> bool:
    if "/" in model:
        return model.split("/", 1)[0].casefold() == "openai"
    return settings.llm_provider == "openai"


def _is_deepseek_v4(model: str) -> bool:
    model_id = model.rsplit("/", 1)[-1].casefold()
    return model_id in _DEEPSEEK_V4_MODELS


def _uses_enable_thinking_body(model: str) -> bool:
    lowered = (model or "").casefold()
    return any(token in lowered for token in _ENABLE_THINKING_BODY_FAMILIES)


def supports_interleaved_thinking(model: str) -> bool:
    """Return True for thinking-capable model families that support interleaved reasoning overrides."""
    lowered = (model or "").casefold()
    return any(
        token in lowered
        for token in (*_ENABLE_THINKING_BODY_FAMILIES, *_NATIVE_THINKING_FAMILIES)
    )


def _with_allowed_openai_param(request: dict[str, Any], name: str) -> None:
    configured = request.get("allowed_openai_params")
    if configured is None:
        allowed: list[str] = []
    elif isinstance(configured, str):
        allowed = [configured]
    else:
        allowed = list(configured)
    if name not in allowed:
        allowed.append(name)
    request["allowed_openai_params"] = allowed


def apply_litellm_completion_policy(
    settings: Settings,
    request: Mapping[str, Any],
) -> dict[str, Any]:
    """Return one normalized LiteLLM completion request.

    Honors explicit per-turn ``_sag_thinking_override=(enabled, budget)`` for all
    thinking-capable model families, falls back to ``settings.llm_default_thinking``
    (default False for background non-chat calls) when unspecified, and never injects
    ``reasoning_effort="none"`` onto non-reasoning OpenAI models such as ``gpt-4o``.
    """

    explicit_omit_stream_options = bool(
        getattr(request, "_sag_omit_stream_options", False)
        or _OMIT_STREAM_OPTIONS.get()
        or ("stream_options" in request and request.get("stream_options") is None)
    )
    normalized = _PolicyRequest(request, omit_stream_options=explicit_omit_stream_options)
    sag_thinking_override = normalized.pop("_sag_thinking_override", None)
    if "extra_body" not in normalized and settings.llm_extra_body:
        normalized["extra_body"] = dict(settings.llm_extra_body)

    model = str(normalized.get("model") or settings.routed_llm_model)
    thinking_capable = supports_interleaved_thinking(model)
    uses_enable_body = _uses_enable_thinking_body(model)

    if (
        isinstance(sag_thinking_override, tuple)
        and len(sag_thinking_override) == 2
        and thinking_capable
    ):
        req_enabled, req_budget = sag_thinking_override
        extra_body = dict(normalized.get("extra_body") or {})
        tmpl_kwargs = extra_body.get("chat_template_kwargs")
        if isinstance(tmpl_kwargs, Mapping) and "enable_thinking" in tmpl_kwargs:
            cleaned_tmpl = dict(tmpl_kwargs)
            cleaned_tmpl.pop("enable_thinking", None)
            if cleaned_tmpl:
                extra_body["chat_template_kwargs"] = cleaned_tmpl
            else:
                extra_body.pop("chat_template_kwargs", None)
        if _is_deepseek_v4(model):
            extra_body.pop("enable_thinking", None)
            extra_body.pop("thinking_budget", None)
            extra_body["thinking"] = {"type": "enabled" if req_enabled else "disabled"}
        elif uses_enable_body:
            extra_body.pop("thinking", None)
            extra_body["enable_thinking"] = bool(req_enabled)
            if req_enabled and req_budget is not None and int(req_budget) > 0:
                extra_body["thinking_budget"] = int(req_budget)
            else:
                extra_body.pop("thinking_budget", None)
        else:
            extra_body.pop("enable_thinking", None)
            extra_body.pop("thinking_budget", None)
            if req_enabled:
                thinking_payload: dict[str, Any] = {"type": "enabled"}
                if req_budget is not None and int(req_budget) > 0:
                    thinking_payload["budget_tokens"] = int(req_budget)
                extra_body["thinking"] = thinking_payload
            else:
                extra_body["thinking"] = {"type": "disabled"}
        normalized["extra_body"] = extra_body
        if req_enabled and normalized.get("reasoning_effort") == "none":
            normalized.pop("reasoning_effort", None)
        elif not req_enabled:
            normalized["reasoning_effort"] = "none"

    thinking = _thinking_override(normalized.get("extra_body"))
    default_thinking = bool(getattr(settings, "llm_default_thinking", False))

    if thinking is None and thinking_capable:
        if _is_deepseek_v4(model):
            extra_body = dict(normalized.get("extra_body") or {})
            extra_body["thinking"] = {"type": "enabled" if default_thinking else "disabled"}
            normalized["extra_body"] = extra_body
            thinking = default_thinking
        elif uses_enable_body:
            extra_body = dict(normalized.get("extra_body") or {})
            extra_body["enable_thinking"] = default_thinking
            normalized["extra_body"] = extra_body
            thinking = default_thinking

    if thinking is False and thinking_capable and "reasoning_effort" not in normalized:
        normalized["reasoning_effort"] = "none"

    if "reasoning_effort" in normalized and _is_openai_route(model, settings):
        _with_allowed_openai_param(normalized, "reasoning_effort")
    if normalized.get("stream") is True:
        if explicit_omit_stream_options:
            normalized.pop("stream_options", None)
        elif "stream_options" not in normalized:
            normalized["stream_options"] = {"include_usage": True}
    return normalized


def install_litellm_policy(settings: Settings) -> Any:
    """Install the Muse policy for dependency-owned LiteLLM calls."""

    import litellm
    from litellm.integrations.custom_logger import CustomLogger

    class MuseLiteLLMPolicy(CustomLogger):
        async def async_pre_call_deployment_hook(
            self,
            kwargs: dict[str, Any],
            call_type: Any,
        ) -> dict[str, Any]:
            kind = getattr(call_type, "value", call_type)
            if kind is not None and kind not in _COMPLETION_CALL_TYPES:
                return kwargs
            active_settings = _ACTIVE_POLICY_SETTINGS.get() or settings
            return apply_litellm_completion_policy(active_settings, kwargs)

    callback = MuseLiteLLMPolicy()
    litellm.callbacks.append(callback)
    original_acompletion = litellm.acompletion
    next_acompletion = [original_acompletion]
    cache = StructuredOutputCapabilityCache()

    async def sag_acompletion(*args: Any, **kwargs: Any) -> Any:
        active_settings = _ACTIVE_POLICY_SETTINGS.get() or settings
        omit_stream = bool(
            _OMIT_STREAM_OPTIONS.get()
            or ("stream_options" in kwargs and kwargs.get("stream_options") is None)
        )
        with omit_stream_options_scope(omit_stream):
            kwargs = apply_litellm_completion_policy(active_settings, kwargs)
            target = next_acompletion[0]
            if active_settings.llm_structured_output_mode != "auto" or not _json_schema_request(
                kwargs
            ):
                return await target(*args, **kwargs)
            key = _capability_key(kwargs, active_settings)
            known = cache.get(key)
            if known == "json_object":
                return await target(*args, **_with_json_object(kwargs))
            if known == "json_schema":
                return await target(*args, **kwargs)

            async with cache.probe_lock(key):
                known = cache.get(key)
                if known == "json_object":
                    return await target(*args, **_with_json_object(kwargs))
                if known == "json_schema":
                    return await target(*args, **kwargs)
                try:
                    result = await target(*args, **kwargs)
                except Exception as error:
                    if not should_downgrade_json_schema(error, kwargs, active_settings):
                        raise
                    cache.mark(key, "json_object")
                    return await target(*args, **_with_json_object(kwargs))
                cache.mark(key, "json_schema")
                return result

    callback._sag_original_acompletion = original_acompletion
    callback._sag_next_acompletion = next_acompletion
    callback._sag_acompletion = sag_acompletion
    callback._sag_structured_output_cache = cache
    _INSTALLED_POLICY_STACK.append(callback)
    litellm.acompletion = sag_acompletion
    return callback


def uninstall_litellm_policy(callback: Any) -> None:
    """Remove a policy installed by :func:`install_litellm_policy`, supporting any uninstall order."""

    import litellm

    wrapper = getattr(callback, "_sag_acompletion", None)
    next_ref = getattr(callback, "_sag_next_acompletion", None)
    fallback_target = next_ref[0] if isinstance(next_ref, list) and next_ref else getattr(
        callback, "_sag_original_acompletion", None
    )

    if callback in _INSTALLED_POLICY_STACK:
        idx = _INSTALLED_POLICY_STACK.index(callback)
        if litellm.acompletion is wrapper and fallback_target is not None:
            litellm.acompletion = fallback_target
        else:
            for upper in _INSTALLED_POLICY_STACK[idx + 1 :]:
                upper_next = getattr(upper, "_sag_next_acompletion", None)
                if isinstance(upper_next, list) and upper_next and upper_next[0] is wrapper:
                    upper_next[0] = fallback_target
                    break
        _INSTALLED_POLICY_STACK.pop(idx)
    elif wrapper is not None and fallback_target is not None and litellm.acompletion is wrapper:
        litellm.acompletion = fallback_target

    if callback in litellm.callbacks:
        litellm.callbacks.remove(callback)
