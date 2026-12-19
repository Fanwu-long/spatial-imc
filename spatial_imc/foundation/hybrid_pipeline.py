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


def umeyama_sim3_align(
    src_points: np.ndarray,
    dst_points: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve ``dst ≈ scale * (src @ R.T) + t`` via Umeyama Sim(3) SVD with det(R)=+1."""
    src = np.asarray(src_points, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst_points, dtype=np.float64).reshape(-1, 3)
    if len(src) != len(dst) or len(src) < 3:
        raise ValueError("Umeyama Sim(3) alignment requires >= 3 corresponding 3D points")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    x_src = src - mu_src
    x_dst = dst - mu_dst
    var_src = float(np.sum(x_src**2)) / float(len(src))
    if var_src < 1e-12:
        raise ValueError("Degenerate source point configuration (zero variance)")

    cov = (x_dst.T @ x_src) / float(len(src))
    u, s, vt = np.linalg.svd(cov)
    sign = 1.0 if np.linalg.det(u @ vt) >= 0.0 else -1.0
    d = np.array([1.0, 1.0, sign], dtype=np.float64)
    r_mat = u @ np.diag(d) @ vt
    scale = float(np.sum(s * d)) / var_src
    t_vec = mu_dst - scale * (r_mat @ mu_src)
    return float(scale), r_mat, t_vec


def transform_points_sim3(
    points: np.ndarray,
    scale: float,
    r_mat: np.ndarray,
    t_vec: np.ndarray,
) -> np.ndarray:
    """Apply Sim(3) transform ``p' = scale * (R @ p) + t`` to an ``(N, 3)`` array."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return float(scale) * (pts @ np.asarray(r_mat, dtype=np.float64).T) + np.asarray(t_vec, dtype=np.float64).reshape(1, 3)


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
    for idx, chunk in enumerate(base_chunks):
        chunk_set = set(chunk)
        # Rank external nodes from other chunks by total affinity to this chunk
        ext_scores: dict[str, float] = defaultdict(float)
        for (u, v), sc in edge_score_map.items():
            if u in chunk_set and v not in chunk_set:
                ext_scores[v] += float(sc)
            elif v in chunk_set and u not in chunk_set:
                ext_scores[u] += float(sc)
        # Pick top boundary halo nodes up to overlap_size (respecting max_cluster_size)
        budget = min(overlap_size, max(0, max_cluster_size - len(chunk)))
        halo = [n for n, _ in sorted(ext_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:budget]]
        augmented.append(sorted(chunk_set | set(halo)))
    return augmented


def umeyama_sim3_align_robust(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    *,
    min_scale: float = 0.05,
    max_scale: float = 20.0,
    max_ransac_iters: int = 64,
    inlier_thresh: float | None = None,
    seed: int = 42,
) -> tuple[float, np.ndarray, np.ndarray, int, float]:
    """Robust RANSAC + Umeyama Sim(3) alignment with scale sanity gating.

    Returns ``(scale, R, t, num_inliers, inlier_rmse)``.
    """
    src = np.asarray(src_points, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst_points, dtype=np.float64).reshape(-1, 3)
    n = len(src)
    if n != len(dst) or n < 3:
        raise ValueError("Robust Umeyama Sim(3) requires >= 3 corresponding 3D points")

    # Estimate adaptive inlier threshold relative to destination scene diameter
    if inlier_thresh is None:
        dst_span = float(np.linalg.norm(dst.max(axis=0) - dst.min(axis=0)))
        thresh = max(1e-3, 0.08 * dst_span)
    else:
        thresh = max(1e-6, float(inlier_thresh))

    # Fast exact path when overlap has exactly 3 points
    if n == 3:
        s, r, t = umeyama_sim3_align(src, dst)
        if not np.isfinite(s) or s < min_scale or s > max_scale:
            raise ValueError(f"Sim(3) scale {s:.4f} outside valid range [{min_scale}, {max_scale}]")
        err = np.linalg.norm(transform_points_sim3(src, s, r, t) - dst, axis=1)
        return s, r, t, int(n), float(np.sqrt(np.mean(err**2)))

    rng = np.random.default_rng(seed)
    best_inliers: np.ndarray | None = None
    best_rmse = float("inf")
    best_count = 0

    # Also test full-set fit as first hypothesis (optimal in clean overlap regimes)
    hypotheses: list[np.ndarray] = [np.arange(n)]
    for _ in range(max_ransac_iters):
        hypotheses.append(rng.choice(n, size=3, replace=False))

    for idx in hypotheses:
        try:
            s_cand, r_cand, t_cand = umeyama_sim3_align(src[idx], dst[idx])
        except ValueError:
            continue
        if not np.isfinite(s_cand) or s_cand < min_scale or s_cand > max_scale:
            continue
        errs = np.linalg.norm(transform_points_sim3(src, s_cand, r_cand, t_cand) - dst, axis=1)
        inliers = errs <= thresh
        cnt = int(inliers.sum())
        if cnt < 3:
            continue
        rmse = float(np.sqrt(np.mean(errs[inliers] ** 2)))
        if cnt > best_count or (cnt == best_count and rmse < best_rmse):
            best_count = cnt
            best_rmse = rmse
            best_inliers = inliers

    if best_inliers is None or best_count < 3:
        raise ValueError("Robust Umeyama Sim(3) found no valid consensus inlier set")

    s_refit, r_refit, t_refit = umeyama_sim3_align(src[best_inliers], dst[best_inliers])
    if not np.isfinite(s_refit) or s_refit < min_scale or s_refit > max_scale:
        raise ValueError(f"Refit Sim(3) scale {s_refit:.4f} outside valid range [{min_scale}, {max_scale}]")
    final_errs = np.linalg.norm(transform_points_sim3(src[best_inliers], s_refit, r_refit, t_refit) - dst[best_inliers], axis=1)
    final_rmse = float(np.sqrt(np.mean(final_errs**2)))
    return float(s_refit), r_refit, t_refit, best_count, final_rmse


def fuse_submap_pointclouds_sim3(
    submap_ply_paths: Sequence[Path],
    sim3_transforms: Sequence[tuple[float, np.ndarray, np.ndarray] | None],
    out_ply_path: Path,
    *,
    max_points: int = 120_000,
) -> int:
    """Fuse aligned submap binary PLY point clouds into one voxel-uniform global Binary PLY."""
    from spatial_imc.reconstruction.ply_exporter import voxel_downsample_pointcloud, write_binary_ply

    all_pts: list[np.ndarray] = []
    all_cols: list[np.ndarray] = []
    all_nrms: list[np.ndarray] = []

    for ply_p, sim3 in zip(submap_ply_paths, sim3_transforms):
        if sim3 is None or not Path(ply_p).is_file():
            continue
        raw = Path(ply_p).read_bytes()
        marker = b"end_header\n"
        pos = raw.find(marker)
        if pos < 0:
            continue
        header_txt = raw[:pos].decode("ascii", errors="ignore")
        if "format binary_little_endian 1.0" not in header_txt:
            continue
        n_verts = 0
        has_nrm = "property float nx" in header_txt
        for line in header_txt.splitlines():
            if line.startswith("element vertex "):
                n_verts = int(line.split()[-1])
        if n_verts <= 0:
            continue
        if has_nrm:
            dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        else:
            dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        body = raw[pos + len(marker) :]
        if len(body) < n_verts * dt.itemsize:
            continue
        arr = np.frombuffer(body[: n_verts * dt.itemsize], dtype=dt)
        pts = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
        cols = np.stack([arr["r"], arr["g"], arr["b"]], axis=1).astype(np.uint8)
        scale, r_sim, t_sim = sim3
        pts_w = transform_points_sim3(pts, scale, r_sim, t_sim).astype(np.float32)
        all_pts.append(pts_w)
        all_cols.append(cols)
        if has_nrm:
            nrm = np.stack([arr["nx"], arr["ny"], arr["nz"]], axis=1).astype(np.float64)
            nrm_w = (nrm @ np.asarray(r_sim, dtype=np.float64).T).astype(np.float32)
            norms = np.linalg.norm(nrm_w, axis=1, keepdims=True)
            nrm_w = np.where(norms > 1e-6, nrm_w / np.maximum(norms, 1e-6), np.array([[0.0, 0.0, 1.0]], dtype=np.float32))
            all_nrms.append(nrm_w)

    if not all_pts:
        return 0
    pts_m = np.vstack(all_pts)
    cols_m = np.vstack(all_cols)
    nrms_m = np.vstack(all_nrms) if len(all_nrms) == len(all_pts) else None
    pts_ds, cols_ds, nrms_ds = voxel_downsample_pointcloud(pts_m, cols_m, nrms_m, max_points=max_points)
    return write_binary_ply(out_ply_path, pts_ds, cols_ds, normals=nrms_ds)


def merge_overlapping_submap_poses(
    submap_poses_list: Sequence[Mapping[str, tuple[np.ndarray, np.ndarray]]],
    *,
    min_scale: float = 0.05,
    max_scale: float = 20.0,
    max_rmse_rel: float = 0.25,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    """Register overlapping submap w2c camera poses into Submap 0's frame via robust RANSAC Umeyama Sim(3)."""
    if not submap_poses_list:
        return {}, []

    merged: dict[str, tuple[np.ndarray, np.ndarray]] = {
        k: (np.asarray(r, dtype=np.float64).copy(), np.asarray(t, dtype=np.float64).reshape(3).copy())
        for k, (r, t) in submap_poses_list[0].items()
    }
    reports: list[dict[str, Any]] = [
        {
            "submap_index": 0,
            "aligned": True,
            "overlap_views": len(merged),
            "inliers": len(merged),
            "scale": 1.0,
            "rmse": 0.0,
            "rejected_reason": None,
            "sim3": (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)),
        }
    ]

    remaining = list(enumerate(submap_poses_list[1:], start=1))
    progressed = True
    while remaining and progressed:
        progressed = False
        next_remaining = []
        for idx, sub_poses in remaining:
            shared = sorted(set(merged.keys()) & set(sub_poses.keys()))
            if len(shared) < 3:
                next_remaining.append((idx, sub_poses))
                continue
            src_centers = np.array(
                [-np.asarray(sub_poses[n][0], dtype=np.float64).T @ np.asarray(sub_poses[n][1], dtype=np.float64).reshape(3) for n in shared],
                dtype=np.float64,
            )
            dst_centers = np.array(
                [-merged[n][0].T @ merged[n][1] for n in shared],
                dtype=np.float64,
            )
            try:
                scale, r_sim, t_sim, n_inliers, rmse = umeyama_sim3_align_robust(
                    src_centers,
                    dst_centers,
                    min_scale=min_scale,
                    max_scale=max_scale,
                )
            except ValueError as exc:
                next_remaining.append((idx, sub_poses))
                continue

            dst_span = max(1e-6, float(np.linalg.norm(dst_centers.max(axis=0) - dst_centers.min(axis=0))))
            if rmse / dst_span > max_rmse_rel:
                reports.append(
                    {
                        "submap_index": idx,
                        "aligned": False,
                        "overlap_views": len(shared),
                        "inliers": n_inliers,
                        "scale": round(scale, 6),
                        "rmse": round(rmse, 6),
                        "rejected_reason": f"rmse_too_high ({rmse / dst_span:.3f} > {max_rmse_rel})",
                        "sim3": None,
                    }
                )
                continue

            for name, (r_w2c, t_w2c) in sub_poses.items():
                if name in merged:
                    continue
                r_arr = np.asarray(r_w2c, dtype=np.float64)
                t_arr = np.asarray(t_w2c, dtype=np.float64).reshape(3)
                c_src = -r_arr.T @ t_arr
                c_dst = scale * (r_sim @ c_src) + t_sim
                r_dst = r_arr @ r_sim.T
                t_dst = -r_dst @ c_dst
                merged[name] = (r_dst, t_dst)

            reports.append(
                {
                    "submap_index": idx,
                    "aligned": True,
                    "overlap_views": len(shared),
                    "inliers": n_inliers,
                    "scale": round(scale, 6),
                    "rmse": round(rmse, 6),
                    "rejected_reason": None,
                    "sim3": (scale, r_sim, t_sim),
                }
            )
            progressed = True
        remaining = next_remaining

    for idx, sub_poses in remaining:
        reports.append(
            {
                "submap_index": idx,
                "aligned": False,
                "overlap_views": len(set(merged.keys()) & set(sub_poses.keys())),
                "inliers": 0,
                "scale": None,
                "rmse": None,
                "rejected_reason": "insufficient_overlap_or_degenerate",
                "sim3": None,
            }
        )
    return merged, reports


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
    ba_sparse_points_by_model: Mapping[str, int] | None = None,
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

    def _group_coherent_ba_models(c_paths: list[Path]) -> list[tuple[list[Path], int]]:
        """Return all coherent COLMAP BA sub-models inside ``c_paths`` sorted largest-first."""
        ba_present = [p for p in c_paths if ba_poses_by_image and p.name in ba_poses_by_image]
        if not ba_present:
            return []
        if ba_model_id_by_image:
            by_model: dict[str, list[Path]] = {}
            for p in ba_present:
                mid = ba_model_id_by_image.get(p.name, "model_0")
                by_model.setdefault(mid, []).append(p)
            groups = [
                (
                    views,
                    int(ba_sparse_points_by_model[mid])
                    if (ba_sparse_points_by_model and mid in ba_sparse_points_by_model)
                    else int(ba_sparse_points),
                )
                for mid, views in by_model.items()
            ]
            groups.sort(key=lambda item: (-len(item[0]), -item[1]))
            return groups
        return [(ba_present, int(ba_sparse_points))]

    # Route BA-coherent clusters directly to Path A BEFORE invoking CGRSB so
    # well-reconstructed textured clusters do not waste GPU forward passes or get
    # over-split by unposed DA3 probes; when a match-graph component accidentally
    # merges multiple distinct scenes (e.g. doppelgangers in `ETs`), emit EVERY
    # valid disjoint BA sub-model as its own Path A cluster instead of dropping the rest!
    work_items: list[tuple[list[str], str, list[Path], DA3ReconstructionResult | None]] = []
    for cl_idx, cl in enumerate(partition.clusters):
        c_paths = [by_name[n] for n in cl if n in by_name]
        if len(c_paths) < 2:
            work_items.append((list(cl), "outliers", [], None))
            continue

        model_groups = _group_coherent_ba_models(c_paths)
        valid_ba_groups = [
            (views, m_pts)
            for views, m_pts in model_groups
            if len(views) >= 2 and m_pts >= pol.min_sparse_points3d
        ]
        total_valid_ba_views = sum(len(views) for views, _ in valid_ba_groups)
        if valid_ba_groups and (total_valid_ba_views / float(len(c_paths))) >= pol.min_registered_ratio:
            used_names: set[str] = set()
            for views, _ in valid_ba_groups:
                v_names = [p.name for p in views]
                used_names.update(v_names)
                work_items.append((v_names, "ba_pose_conditioned_da3", views, None))
            leftover = [n for n in cl if n not in used_names]
            for n in leftover:
                work_items.append(([n], "outliers", [], None))
            continue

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
            for c_item in cgrsb_out:
                sub_paths = [by_name[n] for n in c_item.image_names if n in by_name]
                sub_groups = _group_coherent_ba_models(sub_paths)
                sub_ba, sub_sparse_pts = sub_groups[0] if sub_groups else ([], 0)
                sub_path_a = should_route_pose_conditioned(
                    registered_images=len(sub_ba),
                    cluster_size=len(sub_paths),
                    sparse_points3d=sub_sparse_pts,
                    policy=pol,
                )
                if sub_path_a and len(sub_ba) >= 2:
                    work_items.append((c_item.image_names, "ba_pose_conditioned_da3", sub_ba, None))
                else:
                    work_items.append((c_item.image_names, "unposed_da3_rescue", sub_paths, c_item.result))
        else:
            work_items.append((list(cl), "unposed_da3_rescue", c_paths, None))

    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {}
    cluster_results: list[dict[str, Any]] = []
    total_pts = 0
    total_raw_pts = 0
    total_elapsed = 0.0
    max_vram: float | None = None

    c_counter = 0
    for cluster_names, route, active_paths, precomputed_res in work_items:
        if route == "outliers" or len(active_paths) < 2:
            for n in cluster_names:
                preds[n] = ("outliers", None, None)
            continue

        cname = f"cluster_{c_counter}"
        c_counter += 1

        if route == "ba_pose_conditioned_da3":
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
            if precomputed_res is not None and precomputed_res.ply_path and Path(precomputed_res.ply_path).is_file():
                # Reuse the CGRSB-computed DA3 reconstruction directly (saves an extra GPU forward pass!)
                res = precomputed_res
            else:
                res = recon_call(active_paths, out_dir / cname, cfg=cfg, device=device)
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
                "cameras_path": getattr(res, "cameras_path", None),
                "transforms_path": getattr(res, "transforms_path", None),
                "colmap_txt_dir": getattr(res, "colmap_txt_dir", None),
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
