"""Unit tests for Wave 4 QueryEmbeddingCoalescer & LRU cache concurrency guarantees."""

from __future__ import annotations

import asyncio
from collections import OrderedDict

import pytest

from sag_api.services.query_embedding_coalescer import (
    EmbeddingBackpressureError,
    QueryEmbeddingCoalescer,
    attach_coalescer_to_embedding_client,
    resolve_embedding_priority_from_component,
)


class _MemLruCache:
    def __init__(self, max_size: int = 128) -> None:
        self.store: OrderedDict[str, list[float]] = OrderedDict()
        self.max_size = max_size

    def get(self, text: str) -> list[float] | None:
        vec = self.store.get(text)
        if vec is None:
            return None
        self.store.move_to_end(text)
        return list(vec)

    def put(self, text: str, vec: list[float]) -> None:
        self.store[text] = [float(x) for x in vec]
        self.store.move_to_end(text)
        while len(self.store) > self.max_size:
            self.store.popitem(last=False)


def _deterministic_vec(text: str) -> list[float]:
    h = sum((idx + 1) * ord(ch) for idx, ch in enumerate(text)) % 997
    return [round((h + i) / 1000.0, 6) for i in range(4)]


@pytest.mark.asyncio
async def test_singleflight_coalesces_10_concurrent_identical_queries_into_1_call() -> None:
    cache = _MemLruCache()
    calls: list[list[str]] = []

    async def batch_fn(texts: list[str]) -> list[list[float]]:
        calls.append(list(texts))
        await asyncio.sleep(0.03)
        return [_deterministic_vec(t) for t in texts]

    coalescer = QueryEmbeddingCoalescer(
        batch_fn=batch_fn,
        model_signature="emb:local|qwen3|1024",
        cache_get=cache.get,
        cache_put=cache.put,
        max_batch_size=16,
        window_ms=8.0,
    )

    results = await asyncio.gather(*(coalescer.embed_one("same hot query") for _ in range(10)))
    assert len(calls) == 1
    assert calls[0] == ["same hot query"]
    expected = _deterministic_vec("same hot query")
    assert all(r == expected for r in results)
    # Returned lists must be independent copies (mutating one never mutates cache or sibling)
    results[0][0] = -999.0
    assert results[1][0] == expected[0]
    assert cache.get("same hot query") == expected
    st = coalescer.stats()
    assert st["batches_dispatched"] == 1
    assert st["texts_dispatched"] == 1
    assert st["singleflight_hits"] == 9


@pytest.mark.asyncio
async def test_microbatching_merges_10_concurrent_distinct_queries_into_1_upstream_batch() -> None:
    cache = _MemLruCache()
    calls: list[list[str]] = []

    async def batch_fn(texts: list[str]) -> list[list[float]]:
        calls.append(list(texts))
        await asyncio.sleep(0.02)
        return [_deterministic_vec(t) for t in texts]

    coalescer = QueryEmbeddingCoalescer(
        batch_fn=batch_fn,
        model_signature="emb:local|qwen3|1024",
        cache_get=cache.get,
        cache_put=cache.put,
        max_batch_size=16,
        window_ms=10.0,
    )

    queries = [f"distinct query #{i}" for i in range(10)]
    results = await asyncio.gather(*(coalescer.embed_one(q) for q in queries))
    assert len(calls) == 1
    assert sorted(calls[0]) == sorted(queries)
    for q, vec in zip(queries, results, strict=True):
        assert vec == _deterministic_vec(q)
    st = coalescer.stats()
    assert st["batches_dispatched"] == 1
    assert st["max_batch_observed"] == 10

    # Follow-up calls hit warm LRU cache with 0 upstream calls
    warm = await asyncio.gather(*(coalescer.embed_one(q) for q in queries))
    assert len(calls) == 1
    assert warm == results
    assert coalescer.stats()["cache_hits"] == 10


@pytest.mark.asyncio
async def test_cancellation_of_one_caller_does_not_break_siblings_and_prunes_orphaned_items() -> None:
    cache = _MemLruCache()
    calls: list[list[str]] = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def batch_fn(texts: list[str]) -> list[list[float]]:
        calls.append(list(texts))
        started.set()
        await release.wait()
        return [_deterministic_vec(t) for t in texts]

    coalescer = QueryEmbeddingCoalescer(
        batch_fn=batch_fn,
        model_signature="emb:local|qwen3|1024",
        cache_get=cache.get,
        cache_put=cache.put,
        max_batch_size=16,
        window_ms=15.0,
        max_inflight_batches=1,
    )

    # 1) Orphan item cancelled BEFORE window flush is pruned without calling upstream
    orphan_task = asyncio.create_task(coalescer.embed_one("cancelled before dispatch"))
    await asyncio.sleep(0.002)
    orphan_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await orphan_task

    # 2) Two callers share same query; cancel caller A while in-flight, caller B must still succeed
    t_a = asyncio.create_task(coalescer.embed_one("shared inflight"))
    t_b = asyncio.create_task(coalescer.embed_one("shared inflight"))
    await started.wait()
    t_a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_a
    release.set()
    vec_b = await t_b
    assert vec_b == _deterministic_vec("shared inflight")
    assert len(calls) == 1
    assert calls[0] == ["shared inflight"]
    assert coalescer.stats()["pruned_cancelled"] == 1


@pytest.mark.asyncio
async def test_interactive_query_jumps_ahead_of_queued_background_indexing() -> None:
    cache = _MemLruCache()
    calls: list[list[str]] = []
    first_started = asyncio.Event()
    first_release = asyncio.Event()

    async def batch_fn(texts: list[str]) -> list[list[float]]:
        calls.append(list(texts))
        if len(calls) == 1:
            first_started.set()
            await first_release.wait()
        return [_deterministic_vec(t) for t in texts]

    coalescer = QueryEmbeddingCoalescer(
        batch_fn=batch_fn,
        model_signature="emb:local|qwen3|1024",
        cache_get=cache.get,
        cache_put=cache.put,
        max_batch_size=2,
        window_ms=0.0,
        max_inflight_batches=1,
    )

    # Fill the single active batch slot with background items
    bg1 = asyncio.create_task(coalescer.embed_many(["bg-1", "bg-2"], priority=1))
    await first_started.wait()
    # Queue more background items behind it, then submit interactive query
    bg2 = asyncio.create_task(coalescer.embed_many(["bg-3", "bg-4"], priority=1))
    await asyncio.sleep(0)
    interactive = asyncio.create_task(coalescer.embed_one("interactive-q", priority=0))
    await asyncio.sleep(0)

    first_release.set()
    await asyncio.gather(bg1, bg2, interactive)
    # Second dispatched batch must contain interactive-q ahead of bg-4
    assert len(calls) >= 2
    assert "interactive-q" in calls[1]
    assert resolve_embedding_priority_from_component("query_embedding") == 0
    assert resolve_embedding_priority_from_component("search_index_embedding") == 1


@pytest.mark.asyncio
async def test_bounded_backpressure_rejects_excess_queue_fail_fast() -> None:
    cache = _MemLruCache()
    gate = asyncio.Event()

    async def batch_fn(texts: list[str]) -> list[list[float]]:
        await gate.wait()
        return [_deterministic_vec(t) for t in texts]

    coalescer = QueryEmbeddingCoalescer(
        batch_fn=batch_fn,
        model_signature="emb:local|qwen3|1024",
        cache_get=cache.get,
        cache_put=cache.put,
        max_batch_size=2,
        window_ms=0.0,
        max_inflight_batches=1,
        max_queue_size=3,
    )

    t1 = asyncio.create_task(coalescer.embed_many(["a", "b"], priority=0))
    await asyncio.sleep(0)  # a,b now in-flight
    t2 = asyncio.create_task(coalescer.embed_many(["c", "d", "e"], priority=0))
    await asyncio.sleep(0)  # c,d,e queued (queue=3 == max_queue_size)

    with pytest.raises(EmbeddingBackpressureError):
        await coalescer.embed_one("overflow-f", priority=0)
    assert coalescer.stats()["backpressure_rejections"] == 1

    gate.set()
    await asyncio.gather(t1, t2)


@pytest.mark.asyncio
async def test_attach_coalescer_wrapper_is_principal_agnostic_and_reuses_batch_generate() -> None:
    cache = _MemLruCache()
    calls: list[list[str]] = []

    class _FakeEmb:
        async def generate(self, text: str) -> list[float]:
            calls.append([text])
            return _deterministic_vec(text)

        async def batch_generate(self, texts: list[str]) -> list[list[float]]:
            calls.append(list(texts))
            await asyncio.sleep(0.01)
            return [_deterministic_vec(t) for t in texts]

    emb = _FakeEmb()
    coalescer = attach_coalescer_to_embedding_client(
        emb,
        orig_generate=emb.generate,
        orig_batch_generate=emb.batch_generate,
        model_signature="emb:local|qwen3|1024",
        cache_get=cache.get,
        cache_put=cache.put,
        window_ms=8.0,
    )

    v1, v2, v3 = await asyncio.gather(
        emb.generate("principal A query"),
        emb.generate("principal B query"),
        emb.generate("principal A query"),
    )
    assert len(calls) == 1
    assert sorted(calls[0]) == ["principal A query", "principal B query"]
    assert v1 == v3 == _deterministic_vec("principal A query")
    assert v2 == _deterministic_vec("principal B query")
    assert coalescer.stats()["singleflight_hits"] == 1


@pytest.mark.asyncio
async def test_s01_coalesced_batch_attributes_tokens_per_project_for_ab_ba_and_same_text() -> None:
    """S01 regression: cross-project micro-batches & singleflight dedup attribute tokens deterministically."""
    from types import SimpleNamespace

    from sag_api.core.token_usage import (
        get_runtime_token_usage,
        reset_runtime_token_usage,
        token_usage_scope,
        wrap_embedding_client_with_cache_and_metering,
    )

    class _FakeEmb:
        def __init__(self) -> None:
            self.model = "Qwen/Qwen3-Embedding-0.6B"
            self.calls = 0

        async def _create_embeddings(self, input_data: str | list[str], *, label: str):
            texts = [input_data] if isinstance(input_data, str) else list(input_data)
            total = 10 * len(texts)
            return SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=total, total_tokens=total),
                data=[SimpleNamespace(embedding=_deterministic_vec(t)) for t in texts],
            )

        async def generate(self, text: str) -> list[float]:
            self.calls += 1
            res = await self._create_embeddings(text, label="single")
            return list(res.data[0].embedding)

        async def batch_generate(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            res = await self._create_embeddings(texts, label="batch")
            return [list(item.embedding) for item in res.data]

    async def _run_order(order: tuple[str, str], same_text: bool = False) -> tuple[dict[str | None, int], int]:
        reset_runtime_token_usage()
        emb = _FakeEmb()
        settings_stub = SimpleNamespace(
            embedding_coalescer_enabled=True,
            embedding_microbatch_max_size=16,
            embedding_microbatch_window_ms=15.0,
            embedding_coalescer_max_inflight_batches=1,
            embedding_coalescer_max_queue_size=64,
            embedding_timeout=10.0,
        )
        wrap_embedding_client_with_cache_and_metering(
            emb,
            model_signature=f"s01-unit-{order[0]}-{order[1]}-{same_text}",
            settings_obj=settings_stub,
        )

        async def _call(proj: str, text: str) -> list[float]:
            with token_usage_scope(project_id=proj, tenant_id="tenant-1", component="query_embedding"):
                return await emb.generate(text)

        t0 = "shared s01 prompt" if same_text else f"prompt-{order[0]}-1"
        t1 = "shared s01 prompt" if same_text else f"prompt-{order[1]}-2"
        await asyncio.gather(_call(order[0], t0), _call(order[1], t1))
        out: dict[str | None, int] = {}
        for proj in ("A", "B", None):
            snap = get_runtime_token_usage(proj)
            out[proj] = int(snap["totals"]["embedding_input_tokens"])
        return out, emb.calls

    ab_totals, ab_calls = await _run_order(("A", "B"), same_text=False)
    ba_totals, ba_calls = await _run_order(("B", "A"), same_text=False)
    same_ab, same_ab_calls = await _run_order(("A", "B"), same_text=True)
    same_aa, same_aa_calls = await _run_order(("A", "A"), same_text=True)

    assert ab_calls == 1 and ab_totals == {"A": 10, "B": 10, None: 20}
    assert ba_calls == 1 and ba_totals == {"A": 10, "B": 10, None: 20}
    assert same_ab_calls == 1 and same_ab == {"A": 5, "B": 5, None: 10}
    assert same_aa_calls == 1 and same_aa == {"A": 10, "B": 0, None: 10}


def test_s02_coalescer_releases_closed_event_loops_on_gc() -> None:
    """S02 regression: _LoopState holds only weakref to loop so closed loops are GC'd."""
    import gc
    import weakref

    cache = _MemLruCache()

    async def batch_fn(texts: list[str]) -> list[list[float]]:
        return [_deterministic_vec(t) for t in texts]

    coalescer = QueryEmbeddingCoalescer(
        batch_fn=batch_fn,
        model_signature="emb:s02|gc|4",
        cache_get=cache.get,
        cache_put=cache.put,
        window_ms=0.0,
    )
    loop_refs: list[weakref.ref[asyncio.AbstractEventLoop]] = []

    async def _one_shot(idx: int) -> None:
        loop_refs.append(weakref.ref(asyncio.get_running_loop()))
        await coalescer.embed_one(f"s02-loop-query-{idx}")

    for i in range(8):
        asyncio.run(_one_shot(i))

    gc.collect()
    alive = sum(1 for ref in loop_refs if ref() is not None)
    assert alive == 0
    assert len(coalescer._loop_states) == 0


@pytest.mark.asyncio
async def test_s04_telemetry_separate_bg_queue_abandoned_cancel_and_batch_timeout() -> None:
    """S04 regression: per-call stage timings, separated bg queue cap, abandoned batch cancel, timeout & aclose."""
    from sag_api.services.query_embedding_coalescer import (
        embedding_coalescer_telemetry_scope,
        summarize_coalescer_telemetry,
    )

    cache = _MemLruCache()
    started = asyncio.Event()
    release = asyncio.Event()
    cancelled_upstream = asyncio.Event()

    async def batch_fn(texts: list[str]) -> list[list[float]]:
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled_upstream.set()
            raise
        return [_deterministic_vec(t) for t in texts]

    coalescer = QueryEmbeddingCoalescer(
        batch_fn=batch_fn,
        model_signature="emb:s04|test|4",
        cache_get=cache.get,
        cache_put=cache.put,
        max_batch_size=2,
        window_ms=0.0,
        max_inflight_batches=1,
        max_queue_size=4,
        max_background_queue_size=2,
        max_total_waiters=8,
    )

    # 1) Abandoned in-flight batch is cancelled when its sole waiter cancels (zero spillover).
    t_abandon = asyncio.create_task(coalescer.embed_one("orphan-inflight", priority=0))
    await started.wait()
    t_abandon.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_abandon
    await asyncio.wait_for(cancelled_upstream.wait(), timeout=1.0)
    assert coalescer.stats()["abandoned_batches_cancelled"] == 1

    # 2) Background queue cap (2) rejects background overflow while preserving interactive headroom.
    started.clear()
    release.clear()
    t_active = asyncio.create_task(coalescer.embed_many(["act-1", "act-2"], priority=0))
    await started.wait()
    t_bg = asyncio.create_task(coalescer.embed_many(["bg-1", "bg-2"], priority=1))
    await asyncio.sleep(0)
    with pytest.raises(EmbeddingBackpressureError):
        await coalescer.embed_one("bg-overflow", priority=1)
    # Interactive query STILL admitted cleanly into reserved headroom!
    with embedding_coalescer_telemetry_scope() as events:
        t_int = asyncio.create_task(coalescer.embed_one("interactive-ok", priority=0))
        await asyncio.sleep(0.01)
        release.set()
        await asyncio.gather(t_active, t_bg, t_int)
    summary = summarize_coalescer_telemetry(events)
    assert summary["calls"] == 1
    assert summary["queue_wait_ms"] >= 0.0
    assert summary["batch_size_max"] >= 1
    assert summary["queue_depth_max"] >= 2

    # 3) Per-batch timeout prevents indefinite hang on stuck provider.
    async def stuck_batch_fn(_texts: list[str]) -> list[list[float]]:
        await asyncio.sleep(5.0)
        return []

    timeout_coalescer = QueryEmbeddingCoalescer(
        batch_fn=stuck_batch_fn,
        model_signature="emb:s04|timeout|4",
        cache_get=lambda _t: None,
        cache_put=lambda _t, _v: None,
        window_ms=0.0,
        batch_timeout_seconds=0.05,
    )
    with pytest.raises(TimeoutError):
        await timeout_coalescer.embed_one("hang-me")
    await coalescer.aclose()
    await timeout_coalescer.aclose()
