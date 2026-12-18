"""Graph-Partitioned Feed-Forward 3D Foundation SfM (2026 Hybrid Pipeline).

Why this module exists:
    Feed-forward 3D foundation models (VGGT, Depth Anything 3, Pi3, MapAnything)
    assume every input image belongs to ONE consistent 3D scene. On unstructured
    multi-scene photo dumps with doppelgangers and distractors (IMC25), feeding
    all images directly into a foundation transformer causes catastrophic
    cross-scene hallucination collapse and OOM on large collections.

Our 2026 hybrid solution:
    1. Use DINOv2 retrieval + learned sparse geometric verification + our LODO
       Match-Graph Edge Pruner to score every candidate image pair.
    2. Partition the pruned match graph into pure, outlier-rejected scene
       clusters (with weak-bridge cutting to stop doppelganger over-merging).
    3. Reconstruct each clean cluster independently via Depth Anything 3
       (ICLR 2026) to obtain dense colored 3D point clouds + camera poses in
       seconds, even on repetitive/textureless scenes where classical SfM fails.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from spatial_imc.foundation.da3_reconstructor import (
    DA3Config,
    DA3ReconstructionResult,
    reconstruct_cluster_da3,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class GraphPartitionResult:
    """Result of decomposing an unstructured image set into scene clusters."""

    clusters: list[list[str]]
    outliers: list[str]
    kept_edges: int
    dropped_edges: int
    pruned_weak_bridges: int


@dataclass
class FoundationSceneBenchmark:
    """Benchmark output for either Naive or Graph-Partitioned DA3 on a dataset."""

    dataset: str
    mode: str  # "naive_da3" | "graph_partitioned_da3"
    model_id: str
    num_images: int
    num_clusters: int
    cluster_sizes: list[int]
    num_outliers: int
    total_points3d: int
    elapsed_seconds: float
    peak_vram_gb: float | None = None
    imc25_score: float | None = None
    imc25_maa: float | None = None
    imc25_clust: float | None = None
    cluster_results: list[dict[str, Any]] = field(default_factory=list)


def _find_bridges(nodes: Sequence[str], adj: Mapping[str, set[str]]) -> set[tuple[str, str]]:
    """Tarjan's bridge-finding algorithm (iterative-safe recursion depth for <= 5k nodes)."""
    disc: dict[str, int] = {}
    low: dict[str, int] = {}
    bridges: set[tuple[str, str]] = set()
    timer = [0]

    def _dfs(u: str, parent: str | None) -> None:
        timer[0] += 1
        disc[u] = low[u] = timer[0]
        for v in sorted(adj.get(u, ())):
            if v == parent:
                continue
            if v not in disc:
                _dfs(v, u)
                low[u] = min(low[u], low[v])
                if low[v] > disc[u]:
                    edge = (u, v) if u < v else (v, u)
                    bridges.add(edge)
            else:
                low[u] = min(low[u], disc[v])

    for node in sorted(nodes):
        if node not in disc:
            _dfs(node, None)
    return bridges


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
) -> GraphPartitionResult:
    """Partition an unstructured image graph into pure scene clusters + outliers.

    Args:
        image_names: All image filenames in the dataset.
        edges: Undirected candidate pairs ``(img_a, img_b)``.
        edge_scores: Optional probability/confidence score per edge in ``[0, 1]``.
            If omitted, every supplied edge is treated as score ``1.0``.
        score_threshold: Minimum score for an edge to survive initial pruning.
        min_cluster_size: Minimum images needed to form a valid 3D scene cluster.
            Smaller components are routed to ``outliers``.
        prune_weak_bridges: If True, cut single-edge topological bridges whose
            score falls below ``weak_bridge_threshold`` (guards against weak
            doppelganger bridges merging two distinct scenes).
        weak_bridge_threshold: Confidence threshold required for a topological
            bridge edge to survive.
        max_cluster_size: Optional chunk cap if a huge cluster must be split for
            consumer GPU VRAM budgets.
    """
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
            for start in range(0, len(comp), max_cluster_size):
                chunk = comp[start : start + max_cluster_size]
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


def run_naive_foundation_3d(
    dataset_name: str,
    image_dir: Path,
    out_dir: Path,
    cfg: DA3Config | None = None,
    *,
    device: str | None = None,
) -> tuple[FoundationSceneBenchmark, dict[str, tuple[str, np.ndarray | None, np.ndarray | None]]]:
    """Gen 3 baseline: feed ALL images unpartitioned into Depth Anything 3."""
    images = list_scene_images(image_dir)
    res: DA3ReconstructionResult = reconstruct_cluster_da3(
        images, out_dir / "cluster_0", cfg=cfg, device=device
    )
    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {}
    for img_path in images:
        r_mat, t_vec = res.poses_w2c[img_path.name]
        preds[img_path.name] = ("cluster_0", r_mat, t_vec)

    bench = FoundationSceneBenchmark(
        dataset=dataset_name,
        mode="naive_da3",
        model_id=res.model_id,
        num_images=len(images),
        num_clusters=1,
        cluster_sizes=[len(images)],
        num_outliers=0,
        total_points3d=res.num_points3d,
        elapsed_seconds=res.elapsed_seconds,
        peak_vram_gb=res.peak_vram_gb,
        cluster_results=[
            {
                "cluster": "cluster_0",
                "num_images": res.num_images,
                "num_points3d": res.num_points3d,
                "mean_confidence": res.mean_confidence,
                "elapsed_seconds": res.elapsed_seconds,
                "ply_path": res.ply_path,
                "pointcloud_path": res.pointcloud_path,
            }
        ],
    )
    return bench, preds


def run_graph_partitioned_foundation_3d(
    dataset_name: str,
    image_dir: Path,
    partition: GraphPartitionResult,
    out_dir: Path,
    cfg: DA3Config | None = None,
    *,
    device: str | None = None,
) -> tuple[FoundationSceneBenchmark, dict[str, tuple[str, np.ndarray | None, np.ndarray | None]]]:
    """Gen 4 (Ours): reconstruct each graph-pruned scene cluster via Depth Anything 3."""
    cfg = cfg or DA3Config()
    images = list_scene_images(image_dir)
    by_name = {p.name: p for p in images}

    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {}
    cluster_results: list[dict[str, Any]] = []
    total_pts = 0
    total_elapsed = 0.0
    max_vram: float | None = None

    for c_idx, cluster_names in enumerate(partition.clusters):
        cname = f"cluster_{c_idx}"
        c_paths = [by_name[n] for n in cluster_names if n in by_name]
        if len(c_paths) < 2:
            for n in cluster_names:
                preds[n] = ("outliers", None, None)
            continue
        res = reconstruct_cluster_da3(c_paths, out_dir / cname, cfg=cfg, device=device)
        total_pts += res.num_points3d
        total_elapsed += res.elapsed_seconds
        if res.peak_vram_gb is not None:
            max_vram = max(max_vram or 0.0, res.peak_vram_gb)
        for img_name, (r_mat, t_vec) in res.poses_w2c.items():
            preds[img_name] = (cname, r_mat, t_vec)
        cluster_results.append(
            {
                "cluster": cname,
                "num_images": res.num_images,
                "num_points3d": res.num_points3d,
                "mean_confidence": res.mean_confidence,
                "elapsed_seconds": res.elapsed_seconds,
                "ply_path": res.ply_path,
                "pointcloud_path": res.pointcloud_path,
            }
        )

    for out_name in partition.outliers:
        preds[out_name] = ("outliers", None, None)
    for img_path in images:
        preds.setdefault(img_path.name, ("outliers", None, None))

    bench = FoundationSceneBenchmark(
        dataset=dataset_name,
        mode="graph_partitioned_da3",
        model_id=cfg.model_id,
        num_images=len(images),
        num_clusters=len(cluster_results),
        cluster_sizes=[int(r["num_images"]) for r in cluster_results],
        num_outliers=len(images) - sum(int(r["num_images"]) for r in cluster_results),
        total_points3d=total_pts,
        elapsed_seconds=round(total_elapsed, 3),
        peak_vram_gb=max_vram,
        cluster_results=cluster_results,
    )
    return bench, preds
