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
import contextlib
import contextvars
import math
import threading
import time
import weakref
from collections import deque
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

_COALESCER_CALL_EVENTS: contextvars.ContextVar[list[dict[str, Any]] | None] = (
    contextvars.ContextVar("sag_embedding_coalescer_events", default=None)
)


@contextlib.contextmanager
def embedding_coalescer_telemetry_scope() -> Iterator[list[dict[str, Any]]]:
    """Capture per-request embedding coalescer wait/upstream timings in the active task context."""
    events: list[dict[str, Any]] = []
    token = _COALESCER_CALL_EVENTS.set(events)
    try:
        yield events
    finally:
        _COALESCER_CALL_EVENTS.reset(token)


def summarize_coalescer_telemetry(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-call coalescer telemetry into stable stage metrics."""
    if not events:
        return {
            "calls": 0,
            "cache_hits": 0,
            "singleflight_hits": 0,
            "queue_wait_ms": 0.0,
            "upstream_ms": 0.0,
            "total_ms": 0.0,
            "batch_size_max": 0,
            "queue_depth_max": 0,
            "inflight_batches_max": 0,
        }
    return {
        "calls": len(events),
        "cache_hits": sum(int(ev.get("cache_hits", 0)) for ev in events),
        "singleflight_hits": sum(int(ev.get("singleflight_hits", 0)) for ev in events),
        "queue_wait_ms": round(sum(float(ev.get("queue_wait_ms", 0.0)) for ev in events), 2),
        "upstream_ms": round(sum(float(ev.get("upstream_ms", 0.0)) for ev in events), 2),
        "total_ms": round(sum(float(ev.get("total_ms", 0.0)) for ev in events), 2),
        "batch_size_max": max(int(ev.get("batch_size", 0)) for ev in events),
        "queue_depth_max": max(int(ev.get("queue_depth_at_enqueue", 0)) for ev in events),
        "inflight_batches_max": max(int(ev.get("inflight_batches_at_enqueue", 0)) for ev in events),
    }


class EmbeddingBackpressureError(RuntimeError):
    """Raised when the embedding coalescer pending queue reaches its hard bound."""


@dataclass
class _InflightItem:
    text: str
    priority: int
    caller_contexts: list[contextvars.Context] = field(default_factory=list)
    waiters: list[asyncio.Future[list[float]]] = field(default_factory=list)
    dispatched: bool = False
    enqueued_at: float = field(default_factory=time.perf_counter)
    dispatched_at: float | None = None
    upstream_ms: float = 0.0
    batch_size: int = 0
    batch_task: asyncio.Task[None] | None = None
    batch_items: list[_InflightItem] | None = None


class _LoopState:
    __slots__ = (
        "_loop_ref",
        "inflight",
        "pending_high",
        "pending_low",
        "in_flight_batches",
        "flush_handle",
        "active_tasks",
    )

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        # S02: Hold ONLY a weak reference to the event loop inside the value so
        # WeakKeyDictionary[loop, _LoopState] releases closed loops on GC.
        self._loop_ref: weakref.ref[asyncio.AbstractEventLoop] = weakref.ref(loop)
        self.inflight: dict[str, _InflightItem] = {}
        self.pending_high: deque[str] = deque()
        self.pending_low: deque[str] = deque()
        self.in_flight_batches: int = 0
        self.flush_handle: asyncio.TimerHandle | None = None
        self.active_tasks: set[asyncio.Task[None]] = set()

    @property
    def loop(self) -> asyncio.AbstractEventLoop | None:
        return self._loop_ref()

    def pending_queued_count(self) -> int:
        return sum(1 for item in self.inflight.values() if not item.dispatched)

    def pending_background_count(self) -> int:
        return sum(
            1 for item in self.inflight.values() if not item.dispatched and item.priority > 0
        )

    def active_waiter_count(self) -> int:
        return sum(
            sum(1 for w in item.waiters if not w.done()) for item in self.inflight.values()
        )

    def clear_idle(self) -> None:
        if self.flush_handle is not None:
            self.flush_handle.cancel()
            self.flush_handle = None
        self.inflight.clear()
        self.pending_high.clear()
        self.pending_low.clear()
        self.active_tasks.clear()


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
        batch_runner: Callable[
            [
                list[str],
                list[list[contextvars.Context]],
                Callable[[list[str]], Awaitable[list[list[float]]]],
            ],
            Awaitable[list[list[float]]],
        ]
        | None = None,
        max_batch_size: int = 16,
        window_ms: float = 8.0,
        max_inflight_batches: int = 2,
        max_queue_size: int = 512,
        max_background_queue_size: int | None = None,
        max_total_waiters: int | None = None,
        batch_timeout_seconds: float | None = None,
    ) -> None:
        self._batch_fn = batch_fn
        self._batch_runner = batch_runner
        self._model_signature = model_signature
        self._cache_get = cache_get
        self._cache_put = cache_put
        self._on_cache_hit = on_cache_hit
        self._on_upstream_batch = on_upstream_batch
        self.max_batch_size = max(1, int(max_batch_size))
        self.window_seconds = max(0.0, float(window_ms) / 1000.0)
        self.max_inflight_batches = max(1, int(max_inflight_batches))
        self.max_queue_size = max(self.max_batch_size, int(max_queue_size))
        default_bg_cap = max(self.max_batch_size, self.max_queue_size // 2)
        self.max_background_queue_size = min(
            self.max_queue_size,
            max(1, int(max_background_queue_size)) if max_background_queue_size is not None else default_bg_cap,
        )
        default_waiter_cap = max(2048, self.max_queue_size * 4)
        self.max_total_waiters = max(
            self.max_queue_size,
            int(max_total_waiters) if max_total_waiters is not None else default_waiter_cap,
        )
        self.batch_timeout_seconds = (
            float(batch_timeout_seconds)
            if batch_timeout_seconds is not None and float(batch_timeout_seconds) > 0.0
            else None
        )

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
            "abandoned_batches_cancelled": 0,
            "backpressure_rejections": 0,
            "max_batch_observed": 0,
        }

    async def aclose(self) -> None:
        """Cancel pending timers and active batch tasks across tracked event loops."""
        tasks_to_cancel: list[asyncio.Task[None]] = []
        for state in list(self._loop_states.values()):
            if state.flush_handle is not None:
                state.flush_handle.cancel()
                state.flush_handle = None
            for task in list(state.active_tasks):
                if not task.done():
                    task.cancel()
                    tasks_to_cancel.append(task)
            state.clear_idle()
        self._loop_states.clear()
        if tasks_to_cancel:
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)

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

    def _state_for_running_loop(self) -> tuple[asyncio.AbstractEventLoop, _LoopState]:
        loop = asyncio.get_running_loop()
        # S02: Opportunistically prune any already-closed loops before creating/fetching state.
        closed_loops = [
            existing_loop
            for existing_loop in list(self._loop_states.keys())
            if existing_loop is not loop and existing_loop.is_closed()
        ]
        for closed_loop in closed_loops:
            stale = self._loop_states.pop(closed_loop, None)
            if stale is not None:
                stale.clear_idle()

        state = self._loop_states.get(loop)
        if state is None:
            state = _LoopState(loop)
            self._loop_states[loop] = state
        return loop, state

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

        call_started = time.perf_counter()
        telemetry_events = _COALESCER_CALL_EVENTS.get()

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
            if telemetry_events is not None:
                telemetry_events.append(
                    {
                        "cache_hits": cache_hits,
                        "singleflight_hits": 0,
                        "queue_wait_ms": 0.0,
                        "upstream_ms": 0.0,
                        "batch_size": 0,
                        "queue_depth_at_enqueue": 0,
                        "inflight_batches_at_enqueue": 0,
                        "priority": priority,
                        "total_ms": round((time.perf_counter() - call_started) * 1000.0, 2),
                    }
                )
            return [vec or [] for vec in results]

        loop, state = self._state_for_running_loop()
        unique_missing = list(missing_by_text.keys())

        # Check bounded backpressure BEFORE mutating queue state so partial
        # admission never occurs on a rejected caller. Background indexing has a
        # dedicated lower bound so ingestion bursts cannot starve interactive queries.
        pending_now = state.pending_queued_count()
        inflight_now = state.in_flight_batches
        new_unique_count = sum(1 for txt in unique_missing if txt not in state.inflight)
        if priority > 0 and new_unique_count > 0:
            if state.pending_background_count() + new_unique_count > self.max_background_queue_size:
                self._inc_stat("backpressure_rejections", 1)
                raise EmbeddingBackpressureError(
                    f"Embedding background queue capacity exceeded ({self.max_background_queue_size})"
                )
        if new_unique_count > 0 and pending_now + new_unique_count > self.max_queue_size:
            self._inc_stat("backpressure_rejections", 1)
            raise EmbeddingBackpressureError(
                f"Embedding coalescer queue capacity exceeded ({self.max_queue_size})"
            )
        if state.active_waiter_count() + len(unique_missing) > self.max_total_waiters:
            self._inc_stat("backpressure_rejections", 1)
            raise EmbeddingBackpressureError(
                f"Embedding coalescer waiter capacity exceeded ({self.max_total_waiters})"
            )

        waiters_by_text: dict[str, asyncio.Future[list[float]]] = {}
        tracked_items: list[_InflightItem] = []
        singleflight_hits = 0
        caller_ctx = contextvars.copy_context()
        enqueue_ts = time.perf_counter()

        for txt in unique_missing:
            waiter: asyncio.Future[list[float]] = loop.create_future()
            existing = state.inflight.get(txt)
            if existing is not None:
                existing.waiters.append(waiter)
                existing.caller_contexts.append(caller_ctx)
                singleflight_hits += 1
                tracked_items.append(existing)
                # Promote queued background item if an interactive caller needs it.
                if priority < existing.priority and not existing.dispatched:
                    existing.priority = priority
                    state.pending_high.append(txt)
            else:
                item = _InflightItem(
                    text=txt,
                    priority=priority,
                    caller_contexts=[caller_ctx],
                    waiters=[waiter],
                    dispatched=False,
                    enqueued_at=enqueue_ts,
                )
                state.inflight[txt] = item
                tracked_items.append(item)
                if priority <= 0:
                    state.pending_high.append(txt)
                else:
                    state.pending_low.append(txt)
            waiters_by_text[txt] = waiter

        if singleflight_hits:
            self._inc_stat("singleflight_hits", singleflight_hits)

        self._schedule_flush(loop, state)

        waiter_texts = list(waiters_by_text.keys())
        waiter_futs = [waiters_by_text[t] for t in waiter_texts]
        try:
            resolved_vecs = await asyncio.gather(*waiter_futs)
        except asyncio.CancelledError:
            batches_to_check: list[tuple[asyncio.Task[None], list[_InflightItem]]] = []
            seen_task_ids: set[int] = set()
            for txt, fut in zip(waiter_texts, waiter_futs, strict=True):
                if not fut.done():
                    fut.cancel()
                item = state.inflight.get(txt)
                if item is not None:
                    item.waiters = [w for w in item.waiters if w is not fut and not w.cancelled()]
                    if (
                        item.dispatched
                        and item.batch_task is not None
                        and not item.batch_task.done()
                        and item.batch_items is not None
                        and id(item.batch_task) not in seen_task_ids
                    ):
                        seen_task_ids.add(id(item.batch_task))
                        batches_to_check.append((item.batch_task, item.batch_items))
            # S04: If EVERY waiter in an in-flight batch has been cancelled, cancel the
            # orphaned upstream batch task so timed-out waves cannot spill into later warm waves.
            for batch_task, batch_items in batches_to_check:
                has_live_waiter = any(
                    not w.done() for it in batch_items for w in it.waiters
                )
                if not has_live_waiter:
                    batch_task.cancel()
                    self._inc_stat("abandoned_batches_cancelled", 1)
            raise

        if telemetry_events is not None:
            queue_wait_ms = max(
                (
                    max(0.0, (it.dispatched_at - enqueue_ts) * 1000.0)
                    if it.dispatched_at is not None
                    else 0.0
                    for it in tracked_items
                ),
                default=0.0,
            )
            upstream_ms = max((it.upstream_ms for it in tracked_items), default=0.0)
            batch_size = max((it.batch_size for it in tracked_items), default=0)
            telemetry_events.append(
                {
                    "cache_hits": cache_hits,
                    "singleflight_hits": singleflight_hits,
                    "queue_wait_ms": round(queue_wait_ms, 2),
                    "upstream_ms": round(upstream_ms, 2),
                    "batch_size": batch_size,
                    "queue_depth_at_enqueue": pending_now,
                    "inflight_batches_at_enqueue": inflight_now,
                    "priority": priority,
                    "total_ms": round((time.perf_counter() - call_started) * 1000.0, 2),
                }
            )

        for txt, vec in zip(waiter_texts, resolved_vecs, strict=True):
            for idx in missing_by_text[txt]:
                results[idx] = list(vec)

        return [vec or [] for vec in results]

    def _schedule_flush(
        self, loop: asyncio.AbstractEventLoop, state: _LoopState
    ) -> None:
        if state.in_flight_batches >= self.max_inflight_batches:
            return
        queued = state.pending_queued_count()
        if queued <= 0:
            return
        if queued >= self.max_batch_size or self.window_seconds <= 0.0:
            if state.flush_handle is not None:
                state.flush_handle.cancel()
                state.flush_handle = None
            self._dispatch_available_batches(loop, state)
            return
        if state.flush_handle is None:
            state.flush_handle = loop.call_later(
                self.window_seconds,
                self._on_flush_timer,
                state,
            )

    def _on_flush_timer(self, state: _LoopState) -> None:
        state.flush_handle = None
        loop = state.loop
        if loop is None or loop.is_closed():
            state.clear_idle()
            return
        self._dispatch_available_batches(loop, state)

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

    def _dispatch_available_batches(
        self, loop: asyncio.AbstractEventLoop, state: _LoopState
    ) -> None:
        while state.in_flight_batches < self.max_inflight_batches:
            batch = self._pop_next_batch(state)
            if not batch:
                break
            state.in_flight_batches += 1
            self._record_batch_size(len(batch))
            dispatched_at = time.perf_counter()
            for item in batch:
                item.dispatched_at = dispatched_at
                item.batch_size = len(batch)
                item.batch_items = batch
            # S01: Run batch in a clean context so provider usage is NEVER
            # attributed solely to batch[0]'s project context.
            task = loop.create_task(
                self._execute_batch(state, batch),
                context=contextvars.Context(),
            )
            for item in batch:
                item.batch_task = task
            state.active_tasks.add(task)
            task.add_done_callback(state.active_tasks.discard)

    async def _execute_batch(self, state: _LoopState, batch: list[_InflightItem]) -> None:
        texts = [item.text for item in batch]
        item_contexts = [list(item.caller_contexts) for item in batch]
        upstream_started = time.perf_counter()
        try:
            async def _invoke() -> list[list[float]]:
                if self._batch_runner is not None:
                    return await self._batch_runner(texts, item_contexts, self._batch_fn)
                return await self._batch_fn(texts)

            if self.batch_timeout_seconds is not None:
                async with asyncio.timeout(self.batch_timeout_seconds):
                    vectors = await _invoke()
            else:
                vectors = await _invoke()
            upstream_ms = round((time.perf_counter() - upstream_started) * 1000.0, 2)
            for item in batch:
                item.upstream_ms = upstream_ms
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
            upstream_ms = round((time.perf_counter() - upstream_started) * 1000.0, 2)
            for item in batch:
                item.upstream_ms = upstream_ms
            for item in batch:
                for waiter in item.waiters:
                    if not waiter.done():
                        waiter.set_exception(exc)
        finally:
            for item in batch:
                if state.inflight.get(item.text) is item:
                    state.inflight.pop(item.text, None)
                item.waiters.clear()
                item.caller_contexts.clear()
                item.batch_task = None
                item.batch_items = None
            state.in_flight_batches = max(0, state.in_flight_batches - 1)
            # If more items queued while this batch was in flight, dispatch right away
            # (or coalesce within the tiny window if still below max_batch_size).
            loop = state.loop
            if loop is not None and not loop.is_closed() and (state.pending_high or state.pending_low):
                queued = state.pending_queued_count()
                if queued >= self.max_batch_size:
                    self._dispatch_available_batches(loop, state)
                elif queued > 0:
                    # Waiters already waited while a batch ran: dispatch immediately so
                    # back-to-back waves don't pay an extra window delay!
                    if state.flush_handle is not None:
                        state.flush_handle.cancel()
                        state.flush_handle = None
                    self._dispatch_available_batches(loop, state)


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
    batch_runner: Callable[
        [
            list[str],
            list[list[contextvars.Context]],
            Callable[[list[str]], Awaitable[list[list[float]]]],
        ],
        Awaitable[list[list[float]]],
    ]
    | None = None,
    get_component: Callable[[], str | None] | None = None,
    max_batch_size: int = 16,
    window_ms: float = 8.0,
    max_inflight_batches: int = 2,
    max_queue_size: int = 512,
    max_background_queue_size: int | None = None,
    max_total_waiters: int | None = None,
    batch_timeout_seconds: float | None = None,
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
        batch_runner=batch_runner,
        max_batch_size=max_batch_size,
        window_ms=window_ms,
        max_inflight_batches=max_inflight_batches,
        max_queue_size=max_queue_size,
        max_background_queue_size=max_background_queue_size,
        max_total_waiters=max_total_waiters,
        batch_timeout_seconds=batch_timeout_seconds,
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
