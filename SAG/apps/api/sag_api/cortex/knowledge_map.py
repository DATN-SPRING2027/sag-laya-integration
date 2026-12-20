"""Lazy, ACL-partition-keyed KnowledgeMap cache for Cortex Orient phase (R3 & I2).

Cache key strictly includes (project_id, partition_fingerprint, manifest_version)
so principals with different security partitions NEVER share catalog/conflict entries.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import OrderedDict
from collections.abc import Sequence
from threading import RLock
from typing import Any

from sag_api.core.config import settings
from sag_api.core.principal_assertion import VerifiedPrincipal
from sag_api.cortex.probes import ProbeAPI
from sag_api.cortex.state import (
    CardinalityKind,
    KnowledgeMap,
    Plane,
    QuestionFrame,
    RiskLevel,
)

_MAX_CACHE_ENTRIES = 128
_CACHE_LOCK = RLock()
_MAP_CACHE: OrderedDict[tuple[str, str, str], KnowledgeMap] = OrderedDict()


def compute_partition_fingerprint(
    principal: VerifiedPrincipal | None,
    source_ids: Sequence[str],
) -> str:
    """Deterministic hash of tenant + allowed security partitions + authorized source IDs (R3)."""
    tenant = str(getattr(principal, "tenant_id", "") or "")
    org = str(getattr(principal, "organization_id", "") or "")
    parts = sorted(str(p) for p in (getattr(principal, "allowed_partition_ids", ()) or ()) if str(p))
    srcs = sorted(str(s) for s in source_ids if str(s))
    raw = f"t={tenant}|o={org}|p={','.join(parts)}|s={','.join(srcs)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def clear_knowledge_map_cache(project_id: str | None = None) -> None:
    """Invalidate entire KnowledgeMap cache or all entries belonging to one project."""
    with _CACHE_LOCK:
        if project_id is None:
            _MAP_CACHE.clear()
            return
        for key in [k for k in _MAP_CACHE if k[0] == project_id]:
            _MAP_CACHE.pop(key, None)


def _get_cached_map(
    key: tuple[str, str, str],
    *,
    ttl_seconds: float,
) -> KnowledgeMap | None:
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _MAP_CACHE.get(key)
        if entry is None:
            return None
        if now - entry.cached_at > ttl_seconds:
            _MAP_CACHE.pop(key, None)
            return None
        _MAP_CACHE.move_to_end(key)
        return entry.model_copy(deep=True)


def _put_cached_map(key: tuple[str, str, str], kmap: KnowledgeMap) -> None:
    with _CACHE_LOCK:
        _MAP_CACHE[key] = kmap.model_copy(deep=True)
        _MAP_CACHE.move_to_end(key)
        while len(_MAP_CACHE) > _MAX_CACHE_ENTRIES:
            _MAP_CACHE.popitem(last=False)


def needed_orient_parts(frame: QuestionFrame) -> set[str]:
    """Lazy Orient policy (I2): fetch ONLY the map slices justified by the AnswerContract."""
    if Plane.DOCS not in frame.planes:
        return set()
    parts: set[str] = set()
    shape = frame.contract.shape
    if (
        shape in {"document_list", "exhaustive_count", "multi_facet_compare", "change_lineage", "causal"}
        or frame.contract.cardinality == CardinalityKind.EXHAUSTIVE
        or len(frame.contract.slots) > 1
    ):
        parts.add("catalog")
    if (
        frame.risk == RiskLevel.POLICY
        or frame.time_anchor.mode in {"current_effective", "change_lineage", "past_point"}
        or shape in {"change_lineage", "multi_facet_compare"}
    ):
        parts.add("known_conflicts")
    return parts


async def build_knowledge_map(
    *,
    frame: QuestionFrame,
    probe_api: ProbeAPI,
    principal: VerifiedPrincipal | None,
    project_id: str | None,
    manifest_version: str = "v1",
    timeout_seconds: float = 4.0,
) -> tuple[KnowledgeMap, list[str]]:
    """Populate only the needed slices of KnowledgeMap with strict ACL-partition cache isolation."""
    source_ids = [str(getattr(s, "id", "")) for s in probe_api.ctx.sources if getattr(s, "id", None)]
    part_fp = compute_partition_fingerprint(principal, source_ids)
    proj_key = str(project_id or "global")
    cache_key = (proj_key, part_fp, str(manifest_version or "v1"))
    ttl = float(getattr(settings, "cortex_knowledge_map_ttl_seconds", 300))

    needed = needed_orient_parts(frame)
    cached = _get_cached_map(cache_key, ttl_seconds=ttl)
    kmap = cached or KnowledgeMap(
        project_id=project_id,
        partition_fingerprint=part_fp,
        manifest_version=str(manifest_version or "v1"),
        cached_at=time.monotonic(),
    )
    missing = needed - set(kmap.populated_parts)
    if not missing:
        return kmap, []

    degraded_reasons: list[str] = []
    tasks: dict[str, Any] = {}
    if "catalog" in missing:
        tasks["catalog"] = asyncio.wait_for(probe_api.catalog(limit=100), timeout=timeout_seconds)
    if "known_conflicts" in missing and project_id:
        tasks["known_conflicts"] = asyncio.wait_for(
            probe_api.known_conflicts(project_id=project_id),
            timeout=timeout_seconds,
        )

    if tasks:
        names = list(tasks)
        results = await asyncio.gather(*(tasks[n] for n in names), return_exceptions=True)
        for name, res in zip(names, results, strict=False):
            if isinstance(res, Exception):
                degraded_reasons.append(f"orient_{name}_failed:{type(res).__name__}")
                continue
            if getattr(res, "degraded", False) and getattr(res, "degraded_reason", None):
                degraded_reasons.append(str(res.degraded_reason))
            if name == "catalog":
                kmap.documents = list(res.catalog_items)
                if "catalog" not in kmap.populated_parts:
                    kmap.populated_parts.append("catalog")
            elif name == "known_conflicts":
                kmap.known_conflicts = list(res.known_conflicts)
                if "known_conflicts" not in kmap.populated_parts:
                    kmap.populated_parts.append("known_conflicts")
        kmap.cached_at = time.monotonic()
        _put_cached_map(cache_key, kmap)

    return kmap, degraded_reasons
