"""Match-graph partitioning, Tarjan weak-bridge cutting, and spectral cluster splitting."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Mapping, Sequence

import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class GraphPartitionResult:
    """Result of decomposing an unstructured image set into scene clusters."""

    clusters: list[list[str]]
    outliers: list[str]
    kept_edges: int
    dropped_edges: int
    pruned_weak_bridges: int


def _find_bridges(nodes: Sequence[str], adj: Mapping[str, set[str]]) -> set[tuple[str, str]]:
    """Iterative Tarjan's bridge-finding algorithm (safe for arbitrarily deep graphs)."""
    disc: dict[str, int] = {}
    low: dict[str, int] = {}
    parent: dict[str, str | None] = {}
    bridges: set[tuple[str, str]] = set()
    timer = 0

    for start in sorted(nodes):
        if start in disc:
            continue
        parent[start] = None
        timer += 1
        disc[start] = low[start] = timer
        stack: list[tuple[str, Any]] = [(start, iter(sorted(adj.get(start, ()))))]
        while stack:
            u, it = stack[-1]
            try:
                v = next(it)
            except StopIteration:
                stack.pop()
                p = parent[u]
                if p is not None:
                    low[p] = min(low[p], low[u])
                    if low[u] > disc[p]:
                        edge = (p, u) if p < u else (u, p)
                        bridges.add(edge)
                continue
            if v == parent[u]:
                continue
            if v not in disc:
                parent[v] = u
                timer += 1
                disc[v] = low[v] = timer
                stack.append((v, iter(sorted(adj.get(v, ())))))
            else:
                low[u] = min(low[u], disc[v])
    return bridges


def _split_oversized_component_spectrally(
    comp: list[str],
    edge_score_map: Mapping[tuple[str, str], float],
    max_cluster_size: int,
    min_cluster_size: int,
) -> list[list[str]]:
    """Split an oversized cluster via recursive Fiedler Normalized-Cut (preserves spatial locality)."""
    if len(comp) <= max_cluster_size:
        return [comp]

    from spatial_imc.foundation.cgrsb import fiedler_normalized_cut_bisect

    min_side = max(1, min(min_cluster_size, len(comp) // 2))
    n = len(comp)
    idx_map = {name: i for i, name in enumerate(comp)}
    aff = np.zeros((n, n), dtype=np.float64)
    for (u, v), sc in edge_score_map.items():
        if u in idx_map and v in idx_map and u != v:
            i, j = idx_map[u], idx_map[v]
            w = max(0.0, float(sc))
            aff[i, j] = w
            aff[j, i] = w

    split = fiedler_normalized_cut_bisect(comp, aff, min_side=min_side)
    if split is None:
        mid = len(comp) // 2
        left, right = comp[:mid], comp[mid:]
    else:
        left, right, _ = split
        if not left or not right or len(left) == len(comp) or len(right) == len(comp):
            mid = len(comp) // 2
            left, right = comp[:mid], comp[mid:]

    return _split_oversized_component_spectrally(
        left, edge_score_map, max_cluster_size, min_cluster_size
    ) + _split_oversized_component_spectrally(
        right, edge_score_map, max_cluster_size, min_cluster_size
    )


def split_cluster_with_overlap(
    comp: list[str],
    edge_score_map: Mapping[tuple[str, str], float],
    *,
    max_cluster_size: int = 64,
    overlap_size: int = 6,
    min_cluster_size: int = 3,
) -> list[list[str]]:
    """Spectrally partition a large single-scene cluster WITH boundary halo overlap for Sim(3) fusion."""
    if len(comp) <= max_cluster_size:
        return [sorted(comp)]

    base_chunks = _split_oversized_component_spectrally(
        sorted(comp),
        edge_score_map,
        max_cluster_size=max(min_cluster_size, max_cluster_size - overlap_size),
        min_cluster_size=min_cluster_size,
    )
    if len(base_chunks) <= 1 or overlap_size <= 0:
        return [sorted(c) for c in base_chunks]

    augmented: list[list[str]] = []
    for chunk in base_chunks:
        chunk_set = set(chunk)
        ext_scores: dict[str, float] = defaultdict(float)
        for (u, v), sc in edge_score_map.items():
            if u in chunk_set and v not in chunk_set:
                ext_scores[v] += float(sc)
            elif v in chunk_set and u not in chunk_set:
                ext_scores[u] += float(sc)
        budget = min(overlap_size, max(0, max_cluster_size - len(chunk)))
        halo = [n for n, _ in sorted(ext_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:budget]]
        augmented.append(sorted(chunk_set | set(halo)))
    return augmented


def partition_match_graph_to_clusters(
    image_names: Sequence[str],
    edges: Sequence[tuple[str, str]],
    edge_scores: Sequence[float] | None = None,
    *,
    score_threshold: float = 0.50,
    min_cluster_size: int = 3,
    prune_weak_bridges: bool = True,
    weak_bridge_threshold: float = 0.78,
    max_cluster_size: int | None = None,
    use_overlap: bool = False,
    overlap_size: int = 6,
) -> GraphPartitionResult:
    """Partition an unstructured image graph into pure scene clusters + outliers."""
    node_set = set(image_names)
    scores = list(edge_scores) if edge_scores is not None else [1.0] * len(edges)
    if len(scores) != len(edges):
        raise ValueError("edges and edge_scores length mismatch")

    adj: dict[str, set[str]] = defaultdict(set)
    edge_score_map: dict[tuple[str, str], float] = {}
    kept_edges = 0
    dropped_edges = 0

    for (u, v), sc in zip(edges, scores):
        if u == v or u not in node_set or v not in node_set:
            continue
        key = (u, v) if u < v else (v, u)
        prev = edge_score_map.get(key)
        if prev is None or sc > prev:
            edge_score_map[key] = float(sc)

    for (u, v), sc in edge_score_map.items():
        if sc >= score_threshold:
            adj[u].add(v)
            adj[v].add(u)
            kept_edges += 1
        else:
            dropped_edges += 1

    pruned_weak_bridges = 0
    if prune_weak_bridges and kept_edges > 0:
        bridges = _find_bridges(sorted(node_set), adj)
        for u, v in bridges:
            sc = edge_score_map.get((u, v), 0.0)
            if sc < weak_bridge_threshold:
                adj[u].discard(v)
                adj[v].discard(u)
                kept_edges -= 1
                dropped_edges += 1
                pruned_weak_bridges += 1

    visited: set[str] = set()
    components: list[list[str]] = []
    for node in sorted(node_set):
        if node in visited:
            continue
        comp: list[str] = []
        stack = [node]
        visited.add(node)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in sorted(adj.get(cur, ())):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        components.append(sorted(comp))

    clusters: list[list[str]] = []
    outliers: list[str] = []
    for comp in sorted(components, key=lambda c: (-len(c), c[0])):
        if len(comp) < min_cluster_size:
            outliers.extend(comp)
            continue
        if max_cluster_size is not None and len(comp) > max_cluster_size:
            if use_overlap and overlap_size > 0:
                sub_chunks = split_cluster_with_overlap(
                    comp,
                    edge_score_map,
                    max_cluster_size=max_cluster_size,
                    overlap_size=overlap_size,
                    min_cluster_size=min_cluster_size,
                )
            else:
                sub_chunks = _split_oversized_component_spectrally(
                    comp, edge_score_map, max_cluster_size, min_cluster_size
                )
            for chunk in sorted(sub_chunks, key=lambda c: (-len(c), c[0])):
                if len(chunk) >= min_cluster_size:
                    clusters.append(chunk)
                else:
                    outliers.extend(chunk)
        else:
            clusters.append(comp)

    return GraphPartitionResult(
        clusters=clusters,
        outliers=sorted(outliers),
        kept_edges=kept_edges,
        dropped_edges=dropped_edges,
        pruned_weak_bridges=pruned_weak_bridges,
    )


def list_scene_images(image_dir: Path) -> list[Path]:
    """Return sorted image files in ``image_dir``."""
    return sorted(
        p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
