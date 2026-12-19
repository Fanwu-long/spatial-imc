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


@dataclass
class RoutingPolicy:
    """Explicit quantitative decision rule for the Topology Router."""

    min_registered_ratio: float = 0.40
    min_sparse_points3d: int = 200
    use_cgrsb: bool = True


def should_route_pose_conditioned(
    registered_images: int,
    cluster_size: int,
    sparse_points3d: int,
    policy: RoutingPolicy | None = None,
) -> bool:
    """Return True if sparse BA is stable enough for Path A (pose-conditioned DA3)."""
    pol = policy or RoutingPolicy()
    if cluster_size <= 0:
        return False
    ratio = registered_images / float(cluster_size)
    return ratio >= pol.min_registered_ratio and sparse_points3d >= pol.min_sparse_points3d


def run_routed_hybrid_3d(
    dataset_name: str,
    image_dir: Path,
    partition: GraphPartitionResult,
    out_dir: Path,
    *,
    edge_weights: Mapping[tuple[str, str], float] | None = None,
    ba_poses_by_image: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] | None = None,
    ba_model_id_by_image: Mapping[str, str] | None = None,
    ba_sparse_points: int = 0,
    cfg: DA3Config | None = None,
    policy: RoutingPolicy | None = None,
    device: str | None = None,
    reconstruct_fn: Any | None = None,
) -> tuple[FoundationSceneBenchmark, dict[str, tuple[str, np.ndarray | None, np.ndarray | None]]]:
    """Run the full Spatial-IMC Topology-Routed Hybrid + CGRSB 3D pipeline.

    Pipeline:
      1. Optional CGRSB refinement on each match-graph cluster when ``edge_weights``
         are available and ``policy.use_cgrsb`` is enabled.
      2. Explicit Topology Router per cluster:
         - Path A (``ba_pose_conditioned_da3``): when BA covers >= 40% of cluster views
           with >= 200 sparse 3D points, passes ``input_extrinsics`` (and optional
           ``input_intrinsics``) into ``reconstruct_cluster_da3`` to preserve BA poses
           while lifting dense colored geometry.
         - Path B (``unposed_da3_rescue``): when sparse BA collapsed (e.g. textureless
           ``stairs``), runs unposed feed-forward DA3 directly.
    """
    from spatial_imc.foundation.cgrsb import confidence_guided_spectral_bisect

    cfg = cfg or DA3Config()
    pol = policy or RoutingPolicy()
    recon_call = reconstruct_fn or reconstruct_cluster_da3
    images = list_scene_images(image_dir)
    by_name = {p.name: p for p in images}

    refined_clusters: list[list[str]] = []
    for cl_idx, cl in enumerate(partition.clusters):
        if pol.use_cgrsb and edge_weights and len(cl) >= 10:
            n_cl = len(cl)
            idx_map = {name: i for i, name in enumerate(cl)}
            aff = np.zeros((n_cl, n_cl), dtype=np.float64)
            for (u, v), w in edge_weights.items():
                if u in idx_map and v in idx_map and u != v:
                    i, j = idx_map[u], idx_map[v]
                    val = max(0.0, float(w))
                    if val > aff[i, j]:
                        aff[i, j] = val
                        aff[j, i] = val

            def _cgrsb_recon(sub_paths: Sequence[Path], sub_out: Path) -> DA3ReconstructionResult:
                return recon_call(sub_paths, sub_out, cfg=cfg, device=device)

            cgrsb_out = confidence_guided_spectral_bisect(
                image_dir=image_dir,
                names=cl,
                affinity=aff,
                out_dir=out_dir / f"_cgrsb_cl{cl_idx}",
                cfg=cfg,
                device=device,
                reconstructor=_cgrsb_recon,
            )
            refined_clusters.extend([c.image_names for c in cgrsb_out])
        else:
            refined_clusters.append(list(cl))

    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {}
    cluster_results: list[dict[str, Any]] = []
    total_pts = 0
    total_raw_pts = 0
    total_elapsed = 0.0
    max_vram: float | None = None

    for c_idx, cluster_names in enumerate(refined_clusters):
        cname = f"cluster_{c_idx}"
        c_paths = [by_name[n] for n in cluster_names if n in by_name]
        if len(c_paths) < 2:
            for n in cluster_names:
                preds[n] = ("outliers", None, None)
            continue

        # Only allow Path A using poses from ONE single coherent BA sub-model
        # (never mix extrinsics across separate unaligned COLMAP coordinate frames).
        ba_present = [p for p in c_paths if ba_poses_by_image and p.name in ba_poses_by_image]
        if ba_present and ba_model_id_by_image:
            by_model: dict[str, list[Path]] = {}
            for p in ba_present:
                mid = ba_model_id_by_image.get(p.name, "model_0")
                by_model.setdefault(mid, []).append(p)
            ba_present = max(by_model.values(), key=len)

        use_path_a = should_route_pose_conditioned(
            registered_images=len(ba_present),
            cluster_size=len(c_paths),
            sparse_points3d=ba_sparse_points,
            policy=pol,
        )

        if use_path_a and len(ba_present) >= 2:
            route = "ba_pose_conditioned_da3"
            active_paths = ba_present
            ext_arr = np.zeros((len(active_paths), 4, 4), dtype=np.float64)
            ext_arr[:, 3, 3] = 1.0
            ixt_list: list[np.ndarray] = []
            for idx, p in enumerate(active_paths):
                r_m, t_v, k_m = ba_poses_by_image[p.name]  # type: ignore[index]
                ext_arr[idx, :3, :3] = np.asarray(r_m, dtype=np.float64)
                ext_arr[idx, :3, 3] = np.asarray(t_v, dtype=np.float64).reshape(3)
                if k_m is not None:
                    ixt_list.append(np.asarray(k_m, dtype=np.float64))
            ixt_arr = np.stack(ixt_list, axis=0) if len(ixt_list) == len(active_paths) else None
            res = recon_call(
                active_paths,
                out_dir / cname,
                cfg=cfg,
                device=device,
                input_extrinsics=ext_arr,
                input_intrinsics=ixt_arr,
            )
            # Preserve exact BA poses in output predictions
            for p in active_paths:
                r_m, t_v, _ = ba_poses_by_image[p.name]  # type: ignore[index]
                preds[p.name] = (cname, np.asarray(r_m, dtype=np.float64), np.asarray(t_v, dtype=np.float64))
        else:
            route = "unposed_da3_rescue"
            res = recon_call(c_paths, out_dir / cname, cfg=cfg, device=device)
            for img_name, (r_mat, t_vec) in res.poses_w2c.items():
                preds[img_name] = (cname, r_mat, t_vec)

        total_pts += res.num_points3d
        total_raw_pts += int(getattr(res, "raw_valid_points3d", res.num_points3d))
        total_elapsed += res.elapsed_seconds
        if res.peak_vram_gb is not None:
            max_vram = max(max_vram or 0.0, res.peak_vram_gb)
        cluster_results.append(
            {
                "cluster": cname,
                "route": route,
                "num_images": res.num_images,
                "exported_points3d": res.num_points3d,
                "raw_valid_points3d": int(getattr(res, "raw_valid_points3d", res.num_points3d)),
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
        mode="routed_hybrid",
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
