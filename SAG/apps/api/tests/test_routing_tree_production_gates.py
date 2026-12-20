"""TDD regression tests for production routing tree quality gates (giant_ratio, cluster_constraints, dense probe routing)."""

from __future__ import annotations

import hashlib
import math
import random
from types import SimpleNamespace

from sag_api.services.knowledge_candidate_service import benchmark_routes
from sag_api.services.query_routing_service import RoutingPolicy
from sag_api.services.routing_tree_service import (
    KnowledgeEdgeInput,
    KnowledgeUnitInput,
    _partition,
    _walk,
    build_routing_snapshot,
)
from sag_api.services.universe_tree_service import (
    _build_production_tree_config,
    _build_synthetic_probe_queries,
)


def _unit_vec(cluster_id: int, dim: int, rng: random.Random) -> tuple[float, ...]:
    # Anisotropic baseline (similar to Qwen3-Embedding where all docs share positive cosine ~0.45)
    # plus strong per-cluster directional signal.
    base = [0.22 for _ in range(dim)]
    base[cluster_id % dim] += 1.4
    base[(cluster_id * 3 + 1) % dim] += 0.9
    vec = [v + rng.uniform(-0.08, 0.08) for v in base]
    norm = math.sqrt(sum(x * x for x in vec))
    return tuple(round(x / norm, 6) for x in vec)


def test_partition_singleton_repair_never_collapses_oversized_node_into_illegal_leaf() -> None:
    """34 clique nodes + 1 isolate (> max_cluster_size=32) must not collapse back into a 35-unit leaf."""
    uids = tuple(sorted(hashlib.sha256(f"iso-{i}".encode()).hexdigest()[:16] for i in range(35)))
    clique = uids[:34]
    edges: dict[tuple[str, str], float] = {}
    edge_inputs: list[KnowledgeEdgeInput] = []
    for i in range(len(clique)):
        for j in range(i + 1, len(clique)):
            a, b = (clique[i], clique[j]) if clique[i] < clique[j] else (clique[j], clique[i])
            edges[(a, b)] = 0.95
            edge_inputs.append(KnowledgeEdgeInput(a, b, 0.95))

    cfg = _build_production_tree_config(35)
    parts = _partition(uids, edges, cfg, remaining_levels=cfg.max_depth - 1)
    assert len(parts) >= 2
    assert all(len(p) >= cfg.min_cluster_size for p in parts)
    assert max(len(p) for p in parts) / len(uids) <= cfg.max_giant_ratio

    units = [
        KnowledgeUnitInput(
            unit_id=u,
            tenant_id="t1",
            project_id="p1",
            security_partition_id="part1",
            sparse=((f"tok_{idx}", 1.0),),
        )
        for idx, u in enumerate(uids)
    ]
    snap = build_routing_snapshot(units, edge_inputs, config=cfg)
    assert snap.quality_gates["cluster_constraints"] is True
    assert snap.quality_gates["giant_ratio"] is True
    assert snap.quality_gates["tree_integrity"] is True
    assert all(len(n.unit_ids) <= cfg.max_cluster_size for n in _walk(snap.roots) if not n.children)


def test_partition_enforces_max_giant_ratio_across_boundary_sizes() -> None:
    """Every split node >= 9 units must satisfy max_giant_ratio=0.55 and min_cluster_size=2."""
    cfg = _build_production_tree_config(100)
    assert cfg.max_giant_ratio <= 0.55
    for n in (9, 10, 11, 14, 16, 36, 41):
        uids = tuple(sorted(f"u-{n:02d}-{i:02d}" for i in range(n)))
        edges: dict[tuple[str, str], float] = {}
        # Uneven two-clique structure that naturally tries to split 60/40
        split_at = int(n * 0.6)
        for group in (uids[:split_at], uids[split_at:]):
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    edges[(group[i], group[j])] = 0.9
        parts = _partition(uids, edges, cfg, remaining_levels=cfg.max_depth - 1)
        assert len(parts) >= 2
        assert all(len(p) >= cfg.min_cluster_size for p in parts)
        ratio = max(len(p) for p in parts) / n
        assert ratio <= cfg.max_giant_ratio, f"N={n}: ratio={ratio:.4f} > {cfg.max_giant_ratio} parts={[len(p) for p in parts]}"


def test_production_tree_large_dense_corpus_passes_all_ten_quality_gates() -> None:
    """A 2,592-unit dense enterprise corpus (81 docs x 32 chunks) must pass ALL production quality gates."""
    rng = random.Random(42)
    n_docs = 81
    chunks_per_doc = 32
    dim = 16
    units_in: list[KnowledgeUnitInput] = []
    fake_db_units: list[SimpleNamespace] = []

    for doc_i in range(n_docs):
        topic = doc_i % 12
        for chunk_i in range(chunks_per_doc):
            uid = f"u-{doc_i:02d}-{chunk_i:02d}"
            vec = _unit_vec(topic, dim, rng)
            sparse = [
                (f"doc{doc_i}_tok{chunk_i}", 2.5),
                (f"topic{topic}_key", 1.8),
                (f"shared{rng.randrange(150)}", 0.9),
            ]
            ents = [f"Service{topic}"]
            units_in.append(
                KnowledgeUnitInput(
                    uid,
                    "t1",
                    "p1",
                    "part1",
                    dense=vec,
                    sparse=tuple(sparse),
                    entities=tuple(ents),
                )
            )
            fake_db_units.append(
                SimpleNamespace(
                    id=uid,
                    tenant_id="t1",
                    project_id="p1",
                    source_id="s1",
                    document_version_id=f"v{doc_i}",
                    security_partition_id="part1",
                    features_json={"sparse": sparse, "entities": ents, "dense": list(vec)},
                    valid_from=None,
                    valid_to=None,
                )
            )

    edges: list[KnowledgeEdgeInput] = []
    by_topic: dict[int, list[str]] = {}
    for doc_i in range(n_docs):
        by_topic.setdefault(doc_i % 12, []).extend(
            f"u-{doc_i:02d}-{c:02d}" for c in range(chunks_per_doc)
        )
    for members in by_topic.values():
        for idx, uid in enumerate(members):
            for step in range(1, 6):
                other = members[(idx + step) % len(members)]
                if uid < other:
                    edges.append(KnowledgeEdgeInput(uid, other, 0.85))
    # Cross-topic bridges (realistic semantic kNN)
    for i in range(0, len(units_in), 5):
        other = units_in[(i + 97) % len(units_in)]
        if units_in[i].unit_id < other.unit_id:
            edges.append(KnowledgeEdgeInput(units_in[i].unit_id, other.unit_id, 0.65))

    cfg = _build_production_tree_config(len(units_in))
    topo = build_routing_snapshot(units_in, edges, config=cfg)
    probes = _build_synthetic_probe_queries(fake_db_units)
    assert probes and all(p.query_vector is not None for p in probes)

    cases, evidence = benchmark_routes(topo, fake_db_units, probes, RoutingPolicy())
    snap = build_routing_snapshot(units_in, edges, config=cfg, benchmark=cases, precomputed=topo)

    failed = [k for k, ok in snap.quality_gates.items() if not ok]
    assert snap.publishable is True, f"Failed gates={failed}, metrics={dict(snap.metrics)}, ev={evidence[:3]}"
    assert float(snap.metrics["giant_ratio"] or 0.0) <= cfg.max_giant_ratio
    assert float(snap.metrics["acl_blackhole_rate"] or 0.0) == 0.0
    assert float(snap.metrics["acl_routing_leakage_rate"] or 0.0) == 0.0
    assert float(snap.metrics["routing_recall_at_k"] or 0.0) >= cfg.min_routing_recall_at_k


def test_benchmark_routes_partial_source_acl_recomputes_dense_medoid_without_leakage() -> None:
    """When one source is unauthorized, benchmark_routes recomputes dense_medoid over authorized members only."""
    rng = random.Random(7)
    dim = 8
    units_in: list[KnowledgeUnitInput] = []
    fake_db_units: list[SimpleNamespace] = []
    for i in range(24):
        src = "src-allowed" if i < 16 else "src-revoked"
        uid = f"u-{i:02d}"
        vec = _unit_vec(0 if i < 16 else 3, dim, rng)
        sparse = [(f"alpha_{i}" if src == "src-allowed" else f"secret_{i}", 2.0), ("common", 0.5)]
        units_in.append(KnowledgeUnitInput(uid, "t1", "p1", "part1", dense=vec, sparse=tuple(sparse)))
        fake_db_units.append(
            SimpleNamespace(
                id=uid,
                tenant_id="t1",
                project_id="p1",
                source_id=src,
                document_version_id=f"v-{src}",
                security_partition_id="part1",
                features_json={"sparse": sparse, "entities": [], "dense": list(vec)},
                valid_from=None,
                valid_to=None,
            )
        )

    cfg = _build_production_tree_config(len(units_in))
    topo = build_routing_snapshot(units_in, (), config=cfg)
    allowed_units = [u for u in fake_db_units if u.source_id == "src-allowed"]
    probes = _build_synthetic_probe_queries(allowed_units)
    cases, _ = benchmark_routes(topo, fake_db_units, probes, RoutingPolicy())
    assert cases
    revoked_ids = {u.id for u in fake_db_units if u.source_id == "src-revoked"}
    for case in cases:
        assert not (set(case.routed_unit_ids) & revoked_ids)


def test_hierarchical_beam_descent_prevents_membership_limit_blackhole_at_5000_units() -> None:
    """On a 5,000-unit corpus (~700 leaves), uncertain depth-1 routing descends beam instead of crashing into TREE_MEMBERSHIP_LIMIT."""
    rng = random.Random(42)
    n_units = 5000
    dim = 16
    units_in: list[KnowledgeUnitInput] = []
    fake_db_units: list[SimpleNamespace] = []
    for i in range(n_units):
        uid = f"u-{i:04d}"
        doc_i = i // 62
        topic = doc_i % 16
        vec = _unit_vec(topic, dim, rng)
        sparse = [
            (f"doc{doc_i}_tok{i % 62}", 2.5),
            (f"topic{topic}_key", 1.8),
            (f"term{rng.randrange(200)}", 1.2),
        ]
        ents = [f"Entity{topic}"]
        units_in.append(KnowledgeUnitInput(uid, "t1", "p1", "part1", dense=vec, sparse=tuple(sparse), entities=tuple(ents)))
        fake_db_units.append(
            SimpleNamespace(
                id=uid,
                tenant_id="t1",
                project_id="p1",
                source_id="s1",
                document_version_id=f"v{doc_i}",
                security_partition_id="part1",
                features_json={"sparse": sparse, "entities": ents, "dense": list(vec)},
                valid_from=None,
                valid_to=None,
            )
        )

    edges: list[KnowledgeEdgeInput] = []
    for i in range(n_units):
        for j in range(1, 8):
            if i + j < n_units:
                edges.append(KnowledgeEdgeInput(units_in[i].unit_id, units_in[i + j].unit_id, 0.82))
        if i % 3 == 0:
            for _ in range(5):
                k = rng.randrange(n_units)
                if k != i:
                    edges.append(KnowledgeEdgeInput(units_in[i].unit_id, units_in[k].unit_id, 0.75))

    cfg = _build_production_tree_config(n_units)
    topo = build_routing_snapshot(units_in, edges, config=cfg)
    probes = _build_synthetic_probe_queries(fake_db_units)
    cases, evidence = benchmark_routes(topo, fake_db_units, probes, RoutingPolicy())
    snap = build_routing_snapshot(units_in, edges, config=cfg, benchmark=cases, precomputed=topo)
    failed = [k for k, ok in snap.quality_gates.items() if not ok]
    assert snap.publishable is True, f"5000-unit tree failed gates={failed}, metrics={dict(snap.metrics)}, ev={evidence[:3]}"
    assert float(snap.metrics["acl_blackhole_rate"] or 0.0) == 0.0
    assert float(snap.metrics["routing_recall_at_k"] or 0.0) >= cfg.min_routing_recall_at_k
