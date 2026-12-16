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
