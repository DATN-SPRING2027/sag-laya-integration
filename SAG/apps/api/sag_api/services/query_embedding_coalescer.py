"""Principal-safe singleflight + adaptive micro-batching coalescer for SAG embeddings.

Security & Isolation Invariant:
- Keys ONLY on ``(model_signature, exact_text)`` — the pure deterministic embedding
  function ``f(text) -> R^d``.
- NEVER stores, shares, or references ``VerifiedPrincipal``, ``organization_id``,
  ``project_id``, Qdrant candidate hits, document metadata, or ACL state.
- Every returned vector is a fresh ``list[float]`` copy so callers cannot mutate
  shared cached vectors.

Concurrency Guarantees:
- **Singleflight deduplication**: Concurrent requests for the same uncached text
  attach independent per-caller ``asyncio.Future`` waiters to one upstream call.
- **Adaptive micro-batching**: Concurrent distinct queries arriving within a tiny
  coalescing window (default ``8ms``) or queuing behind an active upstream batch
  merge into a single ``batch_generate`` call up to ``max_batch_size`` (default 16).
  This collapses ``N x 1`` serialized forward passes / HTTP round-trips into ``1 x N``.
- **Interactive-over-background priority**: Interactive ``query_embedding`` callers
  (``priority=0``) drain ahead of background indexing batches (``priority=1``).
- **Cancellation safety**: Cancelling one caller cancels only its own waiter Future
  without aborting siblings sharing the same text or batch; items whose waiters all
  cancel prior to dispatch are pruned before hitting the embedding upstream.
- **Bounded backpressure**: Caps both in-flight upstream batches and pending queue size.
"""

from __future__ import annotations

import asyncio
import contextvars
import math
import threading
import weakref
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any


class EmbeddingBackpressureError(RuntimeError):
    """Raised when the embedding coalescer pending queue reaches its hard bound."""


@dataclass
class _InflightItem:
    text: str
    priority: int
    caller_ctx: contextvars.Context
    waiters: list[asyncio.Future[list[float]]] = field(default_factory=list)
    dispatched: bool = False


class _LoopState:
    __slots__ = (
        "loop",
        "inflight",
        "pending_high",
        "pending_low",
        "in_flight_batches",
        "flush_handle",
        "active_tasks",
    )

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.inflight: dict[str, _InflightItem] = {}
        self.pending_high: deque[str] = deque()
        self.pending_low: deque[str] = deque()
        self.in_flight_batches: int = 0
        self.flush_handle: asyncio.TimerHandle | None = None
        self.active_tasks: set[asyncio.Task[None]] = set()

    def pending_queued_count(self) -> int:
        return sum(1 for item in self.inflight.values() if not item.dispatched)


class QueryEmbeddingCoalescer:
    """Per-embedder async singleflight + micro-batching coordinator."""

    def __init__(
        self,
        *,
        batch_fn: Callable[[list[str]], Awaitable[list[list[float]]]],
        model_signature: str,
        cache_get: Callable[[str], list[float] | None],
        cache_put: Callable[[str, Sequence[float]], None],
        on_cache_hit: Callable[[int], None] | None = None,
        on_upstream_batch: Callable[[list[str]], None] | None = None,
        max_batch_size: int = 16,
        window_ms: float = 8.0,
        max_inflight_batches: int = 2,
        max_queue_size: int = 512,
    ) -> None:
        self._batch_fn = batch_fn
        self._model_signature = model_signature
        self._cache_get = cache_get
        self._cache_put = cache_put
        self._on_cache_hit = on_cache_hit
        self._on_upstream_batch = on_upstream_batch
        self.max_batch_size = max(1, int(max_batch_size))
        self.window_seconds = max(0.0, float(window_ms) / 1000.0)
        self.max_inflight_batches = max(1, int(max_inflight_batches))
        self.max_queue_size = max(self.max_batch_size, int(max_queue_size))

        self._loop_states: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopState] = (
            weakref.WeakKeyDictionary()
        )
        self._stats_lock = threading.Lock()
        self._stats: dict[str, int] = {
            "cache_hits": 0,
            "singleflight_hits": 0,
            "batches_dispatched": 0,
            "texts_dispatched": 0,
            "pruned_cancelled": 0,
            "backpressure_rejections": 0,
            "max_batch_observed": 0,
        }

    def stats(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self._stats)

    def _inc_stat(self, key: str, delta: int = 1) -> None:
        if delta <= 0:
            return
        with self._stats_lock:
            self._stats[key] = self._stats.get(key, 0) + delta

    def _record_batch_size(self, size: int) -> None:
        with self._stats_lock:
            self._stats["batches_dispatched"] += 1
            self._stats["texts_dispatched"] += size
            if size > self._stats["max_batch_observed"]:
                self._stats["max_batch_observed"] = size

    def _state_for_running_loop(self) -> _LoopState:
        loop = asyncio.get_running_loop()
        state = self._loop_states.get(loop)
        if state is None:
            state = _LoopState(loop)
            self._loop_states[loop] = state
        return state

    async def embed_one(self, text: str, *, priority: int = 0) -> list[float]:
        vectors = await self.embed_many([text], priority=priority)
        return vectors[0] if vectors else []

    async def embed_many(
        self,
        texts: Sequence[str],
        *,
        priority: int = 0,
    ) -> list[list[float]]:
        if not texts:
            return []

        results: list[list[float] | None] = [None] * len(texts)
        missing_by_text: dict[str, list[int]] = {}
        cache_hits = 0

        for idx, txt in enumerate(texts):
            cached = self._cache_get(txt)
            if cached is not None:
                results[idx] = list(cached)
                cache_hits += 1
            else:
                missing_by_text.setdefault(txt, []).append(idx)

        if cache_hits:
            self._inc_stat("cache_hits", cache_hits)
            if self._on_cache_hit is not None:
                self._on_cache_hit(cache_hits)

        if not missing_by_text:
            return [vec or [] for vec in results]

        state = self._state_for_running_loop()
        unique_missing = list(missing_by_text.keys())

        # Check bounded backpressure BEFORE mutating queue state so partial
        # admission never occurs on a rejected caller.
        new_unique_count = sum(1 for txt in unique_missing if txt not in state.inflight)
        if new_unique_count > 0 and state.pending_queued_count() + new_unique_count > self.max_queue_size:
            self._inc_stat("backpressure_rejections", 1)
            raise EmbeddingBackpressureError(
                f"Embedding coalescer queue capacity exceeded ({self.max_queue_size})"
            )

        waiters_by_text: dict[str, asyncio.Future[list[float]]] = {}
        singleflight_hits = 0

        for txt in unique_missing:
            waiter: asyncio.Future[list[float]] = state.loop.create_future()
            existing = state.inflight.get(txt)
            if existing is not None:
                existing.waiters.append(waiter)
                singleflight_hits += 1
                # Promote queued background item if an interactive caller needs it.
                if priority < existing.priority and not existing.dispatched:
                    existing.priority = priority
                    state.pending_high.append(txt)
            else:
                item = _InflightItem(
                    text=txt,
                    priority=priority,
                    caller_ctx=contextvars.copy_context(),
                    waiters=[waiter],
                    dispatched=False,
                )
                state.inflight[txt] = item
                if priority <= 0:
                    state.pending_high.append(txt)
                else:
                    state.pending_low.append(txt)
            waiters_by_text[txt] = waiter

        if singleflight_hits:
            self._inc_stat("singleflight_hits", singleflight_hits)

        self._schedule_flush(state)

        waiter_texts = list(waiters_by_text.keys())
        waiter_futs = [waiters_by_text[t] for t in waiter_texts]
        try:
            resolved_vecs = await asyncio.gather(*waiter_futs)
        except asyncio.CancelledError:
            for txt, fut in zip(waiter_texts, waiter_futs, strict=True):
                if not fut.done():
                    fut.cancel()
                item = state.inflight.get(txt)
                if item is not None:
                    item.waiters = [w for w in item.waiters if w is not fut and not w.cancelled()]
            raise

        for txt, vec in zip(waiter_texts, resolved_vecs, strict=True):
            for idx in missing_by_text[txt]:
                results[idx] = list(vec)

        return [vec or [] for vec in results]

    def _schedule_flush(self, state: _LoopState) -> None:
        if state.in_flight_batches >= self.max_inflight_batches:
            return
        queued = state.pending_queued_count()
        if queued <= 0:
            return
        if queued >= self.max_batch_size or self.window_seconds <= 0.0:
            if state.flush_handle is not None:
                state.flush_handle.cancel()
                state.flush_handle = None
            self._dispatch_available_batches(state)
            return
        if state.flush_handle is None:
            state.flush_handle = state.loop.call_later(
                self.window_seconds,
                self._on_flush_timer,
                state,
            )

    def _on_flush_timer(self, state: _LoopState) -> None:
        state.flush_handle = None
        self._dispatch_available_batches(state)

    def _pop_next_batch(self, state: _LoopState) -> list[_InflightItem]:
        batch: list[_InflightItem] = []
        seen_in_batch: set[str] = set()

        def _drain(q: deque[str]) -> None:
            while q and len(batch) < self.max_batch_size:
                txt = q.popleft()
                if txt in seen_in_batch:
                    continue
                item = state.inflight.get(txt)
                if item is None or item.dispatched:
                    continue
                live_waiters = [w for w in item.waiters if not w.done()]
                item.waiters = live_waiters
                if not live_waiters:
                    # All callers cancelled before dispatch -> prune cleanly.
                    state.inflight.pop(txt, None)
                    self._inc_stat("pruned_cancelled", 1)
                    continue
                item.dispatched = True
                seen_in_batch.add(txt)
                batch.append(item)

        # Always drain high-priority (interactive query) before low-priority (background indexing).
        _drain(state.pending_high)
        if len(batch) < self.max_batch_size:
            _drain(state.pending_low)
        return batch

    def _dispatch_available_batches(self, state: _LoopState) -> None:
        while state.in_flight_batches < self.max_inflight_batches:
            batch = self._pop_next_batch(state)
            if not batch:
                break
            state.in_flight_batches += 1
            self._record_batch_size(len(batch))
            task = state.loop.create_task(
                self._execute_batch(state, batch),
                context=batch[0].caller_ctx,
            )
            state.active_tasks.add(task)
            task.add_done_callback(state.active_tasks.discard)

    async def _execute_batch(self, state: _LoopState, batch: list[_InflightItem]) -> None:
        texts = [item.text for item in batch]
        try:
            vectors = await self._batch_fn(texts)
            if self._on_upstream_batch is not None:
                self._on_upstream_batch(texts)
            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"Embedding upstream returned {len(vectors)} vectors for {len(batch)} inputs"
                )
            for item, raw_vec in zip(batch, vectors, strict=True):
                cleaned = [float(v) for v in raw_vec]
                if cleaned and all(math.isfinite(v) for v in cleaned):
                    self._cache_put(item.text, cleaned)
                for waiter in item.waiters:
                    if not waiter.done():
                        waiter.set_result(list(cleaned))
        except BaseException as exc:  # noqa: BLE001
            for item in batch:
                for waiter in item.waiters:
                    if not waiter.done():
                        waiter.set_exception(exc)
        finally:
            for item in batch:
                if state.inflight.get(item.text) is item:
                    state.inflight.pop(item.text, None)
            state.in_flight_batches = max(0, state.in_flight_batches - 1)
            # If more items queued while this batch was in flight, dispatch right away
            # (or coalesce within the tiny window if still below max_batch_size).
            if state.pending_high or state.pending_low:
                queued = state.pending_queued_count()
                if queued >= self.max_batch_size:
                    self._dispatch_available_batches(state)
                elif queued > 0:
                    # Waiters already waited while a batch ran: dispatch immediately so
                    # back-to-back waves don't pay an extra window delay!
                    if state.flush_handle is not None:
                        state.flush_handle.cancel()
                        state.flush_handle = None
                    self._dispatch_available_batches(state)


def resolve_embedding_priority_from_component(component: str | None) -> int:
    """Interactive query embeddings get priority 0; background indexing gets priority 1."""
    comp = (component or "").strip().lower()
    if comp in {"query_embedding", "search_request", "agent_turn", "handover_assist"}:
        return 0
    if comp in {
        "search_index_embedding",
        "knowledge_foundation_embedding",
        "legacy_event_extraction",
    }:
        return 1
    return 0


def attach_coalescer_to_embedding_client(
    emb: Any,
    *,
    orig_generate: Callable[[str], Awaitable[list[float]]],
    orig_batch_generate: Callable[[list[str]], Awaitable[list[list[float]]]] | None,
    model_signature: str,
    cache_get: Callable[[str], list[float] | None],
    cache_put: Callable[[str, Sequence[float]], None],
    on_cache_hit: Callable[[int], None] | None = None,
    on_upstream_batch: Callable[[list[str]], None] | None = None,
    get_component: Callable[[], str | None] | None = None,
    max_batch_size: int = 16,
    window_ms: float = 8.0,
    max_inflight_batches: int = 2,
    max_queue_size: int = 512,
) -> QueryEmbeddingCoalescer:
    """Attach a ``QueryEmbeddingCoalescer`` to an embedding client's generate/batch_generate."""

    async def _batch_call(texts: list[str]) -> list[list[float]]:
        if orig_batch_generate is not None:
            return await orig_batch_generate(texts)
        return [await orig_generate(t) for t in texts]

    coalescer = QueryEmbeddingCoalescer(
        batch_fn=_batch_call,
        model_signature=model_signature,
        cache_get=cache_get,
        cache_put=cache_put,
        on_cache_hit=on_cache_hit,
        on_upstream_batch=on_upstream_batch,
        max_batch_size=max_batch_size,
        window_ms=window_ms,
        max_inflight_batches=max_inflight_batches,
        max_queue_size=max_queue_size,
    )

    async def _coalesced_generate(text: str) -> list[float]:
        priority = resolve_embedding_priority_from_component(
            get_component() if get_component is not None else None
        )
        return await coalescer.embed_one(text, priority=priority)

    async def _coalesced_batch_generate(texts: list[str]) -> list[list[float]]:
        priority = resolve_embedding_priority_from_component(
            get_component() if get_component is not None else None
        )
        return await coalescer.embed_many(texts, priority=priority)

    emb.generate = _coalesced_generate
    emb.batch_generate = _coalesced_batch_generate
    emb._sag_embedding_coalescer = coalescer
    return coalescer
