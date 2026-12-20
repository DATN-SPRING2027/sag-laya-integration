"""SiliconFlow / OpenAI-compatible cross-encoder Reranker client for Cortex.

Lives inside the brain (v1): reranks top-N candidates per AnswerSlot without
altering SAG's core retrieval fusion for MCP, REST search, or benchmarks.
Always reports explicit degraded status on unconfigured/failed calls (zero silent fail-open).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from sag_api.core.config import settings
from sag_api.core.logging import get_logger

log = get_logger("cortex.reranker")


@dataclass(frozen=True, slots=True)
class RerankResult:
    """Per-index relevance scores in [0.0, 1.0] aligned to input documents."""

    scores: tuple[float, ...]
    model: str
    latency_ms: int
    used_reranker: bool
    degraded: bool = False
    degraded_reason: str | None = None


class RerankerProtocol(Protocol):
    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        fallback_scores: Sequence[float] | None = None,
        top_n: int | None = None,
    ) -> RerankResult: ...


def _clamp01(value: float) -> float:
    if value != value:  # NaN guard
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _normalized_fallback(
    count: int,
    fallback_scores: Sequence[float] | None,
) -> tuple[float, ...]:
    if not count:
        return ()
    if fallback_scores is not None and len(fallback_scores) == count:
        return tuple(_clamp01(float(s or 0.0)) for s in fallback_scores)
    return tuple(0.5 for _ in range(count))


_UNSET: Any = object()


class SiliconFlowReranker:
    """Async HTTP client for SiliconFlow `/rerank` (and compatible endpoints)."""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        base_url: str | None = _UNSET,
        api_key: str | None = _UNSET,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_candidates: int | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._enabled = (
            bool(enabled) if enabled is not None else bool(getattr(settings, "reranker_enabled", False))
        )
        self._base_url = (
            getattr(settings, "effective_reranker_base_url", None)
            if base_url is _UNSET
            else base_url
        )
        self._api_key = (
            getattr(settings, "effective_reranker_api_key", None)
            if api_key is _UNSET
            else api_key
        )
        self._model = (
            (model or "").strip()
            or str(getattr(settings, "reranker_model", "Qwen/Qwen3-Reranker-0.6B"))
        )
        self._timeout = float(
            timeout_seconds
            if timeout_seconds is not None
            else getattr(settings, "reranker_timeout_seconds", 8.0)
        )
        self._max_candidates = max(
            1,
            min(
                100,
                int(
                    max_candidates
                    if max_candidates is not None
                    else getattr(settings, "reranker_max_candidates", 30)
                ),
            ),
        )
        self._injected_client = http_client

    @property
    def configured(self) -> bool:
        return bool(self._enabled and self._base_url and self._api_key)

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        fallback_scores: Sequence[float] | None = None,
        top_n: int | None = None,
    ) -> RerankResult:
        docs = [str(d or "")[:4000] for d in documents]
        if not docs:
            return RerankResult(scores=(), model=self._model, latency_ms=0, used_reranker=False)
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return RerankResult(
                scores=_normalized_fallback(len(docs), fallback_scores),
                model=self._model,
                latency_ms=0,
                used_reranker=False,
                degraded=True,
                degraded_reason="reranker_empty_query",
            )
        if not self._enabled:
            return RerankResult(
                scores=_normalized_fallback(len(docs), fallback_scores),
                model=self._model,
                latency_ms=0,
                used_reranker=False,
                degraded=False,
                degraded_reason=None,
            )
        if not self._base_url or not self._api_key:
            log.warning("Reranker enabled but base_url/api_key is missing; falling back to retrieval scores")
            return RerankResult(
                scores=_normalized_fallback(len(docs), fallback_scores),
                model=self._model,
                latency_ms=0,
                used_reranker=False,
                degraded=True,
                degraded_reason="reranker_not_configured",
            )

        capped_count = min(len(docs), self._max_candidates)
        candidate_docs = docs[:capped_count]
        req_top_n = min(capped_count, max(1, int(top_n))) if top_n is not None else capped_count
        url = f"{self._base_url.rstrip('/')}/rerank"
        payload: dict[str, Any] = {
            "model": self._model,
            "query": cleaned_query,
            "documents": candidate_docs,
            "top_n": req_top_n,
            "return_documents": False,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        t0 = time.perf_counter()
        try:
            if self._injected_client is not None:
                resp = await self._injected_client.post(
                    url, json=payload, headers=headers, timeout=self._timeout
                )
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    resp = await client.post(url, json=payload, headers=headers)
            latency_ms = round((time.perf_counter() - t0) * 1000)
            if resp.status_code >= 400:
                log.warning(
                    "Reranker HTTP error status=%d model=%s", resp.status_code, self._model
                )
                return RerankResult(
                    scores=_normalized_fallback(len(docs), fallback_scores),
                    model=self._model,
                    latency_ms=latency_ms,
                    used_reranker=False,
                    degraded=True,
                    degraded_reason=f"reranker_http_{resp.status_code}",
                )
            data = resp.json()
            results = data.get("results") if isinstance(data, dict) else None
            if not isinstance(results, list):
                log.warning("Reranker returned invalid JSON schema (missing results list)")
                return RerankResult(
                    scores=_normalized_fallback(len(docs), fallback_scores),
                    model=self._model,
                    latency_ms=latency_ms,
                    used_reranker=False,
                    degraded=True,
                    degraded_reason="reranker_invalid_payload",
                )
            scores_list = list(_normalized_fallback(len(docs), fallback_scores))
            scored_any = False
            for row in results:
                if not isinstance(row, dict):
                    continue
                idx = row.get("index")
                rel = row.get("relevance_score")
                if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < capped_count:
                    try:
                        scores_list[idx] = _clamp01(float(rel))
                        scored_any = True
                    except (TypeError, ValueError):
                        continue
            if not scored_any:
                return RerankResult(
                    scores=_normalized_fallback(len(docs), fallback_scores),
                    model=self._model,
                    latency_ms=latency_ms,
                    used_reranker=False,
                    degraded=True,
                    degraded_reason="reranker_empty_results",
                )
            return RerankResult(
                scores=tuple(scores_list),
                model=self._model,
                latency_ms=latency_ms,
                used_reranker=True,
                degraded=False,
                degraded_reason=None,
            )
        except Exception as exc:  # noqa: BLE001
            latency_ms = round((time.perf_counter() - t0) * 1000)
            log.warning("Reranker call failed (%s); using degraded retrieval fallback", type(exc).__name__)
            return RerankResult(
                scores=_normalized_fallback(len(docs), fallback_scores),
                model=self._model,
                latency_ms=latency_ms,
                used_reranker=False,
                degraded=True,
                degraded_reason=f"reranker_error:{type(exc).__name__}",
            )
