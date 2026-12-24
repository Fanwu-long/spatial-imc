"""Verified 3D-3D RANSAC Sim(3) cluster re-merging for over-fragmented match-graph partitions.

Given a disjoint partition ``clusters = [C_0, ..., C_{k-1}]``, a COLMAP SQLite match
database (containing verified ``two_view_geometries`` keypoint correspondences), and
per-cluster (or shared) sparse BA reconstructions, this module tests every cluster pair
``(i, j)`` connected by at least one cross-cluster verified edge:

  1. Collect 3D-3D point correspondences ``(X_i, Y_j)`` via:
     - Shared registered images (if clusters overlap)
     - Verified cross-cluster 2D-2D keypoint inliers lifted into each cluster's BA 3D points
  2. Estimate ``Sim(3) = (s, R, t)`` mapping cluster ``i`` into cluster ``j`` via
     deterministic RANSAC Umeyama alignment (with adaptive residual threshold
     ``rel_tol * median_scene_radius``).
  3. Approve merging ``(i, j)`` iff ``n_inliers >= min_inliers`` AND
     ``inlier_ratio >= min_inlier_ratio`` (both thresholds selected via LODO).
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Any
from collections.abc import Mapping, Sequence

import numpy as np

from spatial_imc.foundation.hybrid_pipeline import umeyama_sim3_align

COLMAP_PAIR_ID_STRIDE = 2147483647


@dataclass(frozen=True)
class ClusterPairSim3Evidence:
    """Geometric Sim(3) verification statistics for one cross-cluster pair ``(i, j)``."""

    cluster_i: int
    cluster_j: int
    n_cross_edges: int
    n_correspondences: int
    n_inliers: int
    inlier_ratio: float
    rmse_norm: float | None
    scale: float | None
    same_ba_model: bool
    n_shared_images: int = 0
    edge_keys: tuple[tuple[str, str], ...] = ()
    rot: np.ndarray | None = None
    trans: np.ndarray | None = None
    model_i: str | None = None
    model_j: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_i": self.cluster_i,
            "cluster_j": self.cluster_j,
            "n_cross_edges": self.n_cross_edges,
            "n_correspondences": self.n_correspondences,
            "n_inliers": self.n_inliers,
            "inlier_ratio": round(self.inlier_ratio, 4),
            "rmse_norm": round(self.rmse_norm, 5) if self.rmse_norm is not None else None,
            "scale": round(self.scale, 4) if self.scale is not None else None,
            "same_ba_model": self.same_ba_model,
            "n_shared_images": self.n_shared_images,
        }


@dataclass(frozen=True)
class ClusterMergeResult:
    """Result of applying ``(min_inlier_ratio, min_inliers)`` to cluster pair evidence."""

    merged_clusters: list[list[str]]
    groups: list[list[int]]
    cluster_remap: dict[int, int]
    merged_pairs: list[tuple[int, int]]
    rescued_edges: set[tuple[str, str]]
    n_clusters_before: int
    n_clusters_after: int


def ransac_sim3_fit(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    *,
    rel_tol: float = 0.08,
    max_iters: int = 250,
    seed: int = 42,
    min_scale: float = 0.05,
    max_scale: float = 20.0,
) -> tuple[int, float, float | None, float | None, np.ndarray | None, np.ndarray | None]:
    """Deterministic RANSAC Umeyama Sim(3) fit mapping ``src_pts`` into ``dst_pts`` frame.

    Returns ``(n_inliers, inlier_ratio, rmse_norm, scale, R, t)`` such that
    ``dst ~= scale * (R @ src.T).T + t``.
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    n = len(src)
    if n < 3 or len(dst) != n:
        return 0, 0.0, None, None, None, None

    center = np.median(dst, axis=0)
    radii = np.linalg.norm(dst - center, axis=1)
    dst_scale = float(max(np.median(radii), 1e-6))
    tol = float(rel_tol) * dst_scale

    # Fast check: already identical frame (e.g., same COLMAP sub-model)
    raw_err = np.linalg.norm(src - dst, axis=1)
    if float(np.median(raw_err)) < 1e-4 * dst_scale:
        inl = raw_err <= max(tol, 1e-4 * dst_scale)
        ni = int(np.sum(inl))
        rmse = float(np.sqrt(np.mean(raw_err[inl] ** 2)) / dst_scale) if ni > 0 else 0.0
        return ni, float(ni) / float(n), rmse, 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    # Cap correspondence count deterministically for speed on huge clusters
    if n > 2000:
        rng_sub = np.random.default_rng(seed)
        idx_sub = np.sort(rng_sub.choice(n, size=2000, replace=False))
        src_fit, dst_fit = src[idx_sub], dst[idx_sub]
    else:
        src_fit, dst_fit = src, dst
    nf = len(src_fit)

    rng = np.random.default_rng(seed)
    best_mask: np.ndarray | None = None
    best_count = 0
    best_scale = 1.0
    best_rot: np.ndarray | None = None
    best_trans: np.ndarray | None = None

    for _ in range(max_iters):
        sample = rng.choice(nf, size=3, replace=False)
        p = src_fit[sample]
        if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) < 1e-9:
            continue
        try:
            scale, rot, trans = umeyama_sim3_align(p, dst_fit[sample])
        except Exception:
            continue
        if not np.isfinite(scale) or scale < min_scale or scale > max_scale:
            continue
        pred = (scale * (rot @ src_fit.T)).T + trans
        err = np.linalg.norm(pred - dst_fit, axis=1)
        mask = err <= tol
        cnt = int(np.sum(mask))
        if cnt > best_count:
            best_count = cnt
            best_mask = mask
            best_scale = float(scale)
            best_rot = rot
            best_trans = trans

    if best_mask is None or best_count < 3:
        return 0, 0.0, None, None, None, None

    try:
        scale, rot, trans = umeyama_sim3_align(src_fit[best_mask], dst_fit[best_mask])
    except Exception:
        return best_count, float(best_count) / float(nf), None, best_scale, best_rot, best_trans
    if not np.isfinite(scale) or scale < min_scale or scale > max_scale:
        return 0, 0.0, None, None, None, None
    pred_all = (scale * (rot @ src.T)).T + trans
    err_all = np.linalg.norm(pred_all - dst, axis=1)
    inl_all = err_all <= tol
    n_inl = int(np.sum(inl_all))
    rmse_norm = float(np.sqrt(np.mean(err_all[inl_all] ** 2)) / dst_scale) if n_inl > 0 else None
    return (
        n_inl,
        float(n_inl) / float(n),
        rmse_norm,
        float(scale),
        np.asarray(rot, dtype=np.float64),
        np.asarray(trans, dtype=np.float64),
    )


def ransac_sim3_verify(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    *,
    rel_tol: float = 0.08,
    max_iters: int = 250,
    seed: int = 42,
    min_scale: float = 0.05,
    max_scale: float = 20.0,
) -> tuple[int, float, float | None, float | None]:
    """Deterministic RANSAC Umeyama Sim(3) verification on 3D-3D point pairs ``(src, dst)``.

    Returns ``(n_inliers, inlier_ratio, rmse_norm, scale)``.
    """
    n_inl, ratio, rmse_n, scale, _, _ = ransac_sim3_fit(
        src_pts,
        dst_pts,
        rel_tol=rel_tol,
        max_iters=max_iters,
        seed=seed,
        min_scale=min_scale,
        max_scale=max_scale,
    )
    return n_inl, ratio, rmse_n, scale


def invert_sim3(
    scale: float,
    rot: np.ndarray,
    trans: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return the exact inverse Sim(3) transform ``(s_inv, R_inv, t_inv)``."""
    s_inv = 1.0 / float(scale)
    r_inv = np.asarray(rot, dtype=np.float64).T
    t_inv = -s_inv * (r_inv @ np.asarray(trans, dtype=np.float64))
    return s_inv, r_inv, t_inv


def compose_sim3(
    outer: tuple[float, np.ndarray, np.ndarray],
    inner: tuple[float, np.ndarray, np.ndarray],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compose ``outer(inner(X))`` for two Sim(3) transforms ``(s, R, t)``."""
    s2, r2, t2 = outer
    s1, r1, t1 = inner
    return float(s2) * float(s1), r2 @ r1, float(s2) * (r2 @ t1) + t2


def transform_w2c_pose_by_sim3(
    r_w2c: np.ndarray,
    t_w2c: np.ndarray,
    scale: float,
    rot_sim: np.ndarray,
    trans_sim: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform a COLMAP world-to-camera pose ``(R_w2c, t_w2c)`` under ``X' = s R_sim X + t_sim``."""
    r = np.asarray(r_w2c, dtype=np.float64)
    t = np.asarray(t_w2c, dtype=np.float64).reshape(3)
    rs = np.asarray(rot_sim, dtype=np.float64)
    ts = np.asarray(trans_sim, dtype=np.float64).reshape(3)
    cam_center = -r.T @ t
    cam_center_new = float(scale) * (rs @ cam_center) + ts
    r_new = r @ rs.T
    t_new = -r_new @ cam_center_new
    return r_new, t_new


def align_submodels_sim3(
    model_sizes: Mapping[str, int],
    edges: Sequence[tuple[str, str, int, float, np.ndarray, np.ndarray]],
) -> dict[str, tuple[float, np.ndarray, np.ndarray]]:
    """Compute Sim(3) transforms mapping sub-models into the largest model's frame.

    Each edge is ``(src_model, dst_model, n_inliers, scale, R, t)`` mapping ``src -> dst``.
    Uses a deterministic maximum-weight spanning forest rooted at the largest model per component.
    """
    nodes = set(model_sizes.keys())
    adj: dict[str, list[tuple[int, str, tuple[float, np.ndarray, np.ndarray]]]] = {}
    for m_src, m_dst, w, scale, rot, trans in edges:
        if m_src == m_dst:
            continue
        nodes.add(m_src)
        nodes.add(m_dst)
        tf = (float(scale), np.asarray(rot, dtype=np.float64), np.asarray(trans, dtype=np.float64))
        adj.setdefault(m_src, []).append((int(w), m_dst, tf))
        adj.setdefault(m_dst, []).append((int(w), m_src, invert_sim3(*tf)))

    # Order roots largest-first (lexicographic tie-break)
    ordered = sorted(nodes, key=lambda m: (-int(model_sizes.get(m, 0)), m))
    transforms: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
    import heapq

    for root in ordered:
        if root in transforms:
            continue
        transforms[root] = (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
        heap: list[tuple[int, str, str, tuple[float, np.ndarray, np.ndarray]]] = []
        for w, nxt, tf in adj.get(root, []):
            # tf maps root -> nxt; we want nxt -> root
            heapq.heappush(heap, (-w, nxt, root, invert_sim3(*tf)))
        while heap:
            _nw, node, parent, tf_node_to_parent = heapq.heappop(heap)
            if node in transforms:
                continue
            transforms[node] = compose_sim3(transforms[parent], tf_node_to_parent)
            for w, nxt, tf in adj.get(node, []):
                if nxt not in transforms:
                    heapq.heappush(heap, (-w, nxt, node, invert_sim3(*tf)))
    return transforms


def load_cross_cluster_matches(
    db_path: Path,
    img_to_cluster: Mapping[str, int],
) -> dict[tuple[int, int], list[tuple[str, str, np.ndarray]]]:
    """Load verified keypoint index pairs for cross-cluster edges from a COLMAP SQLite DB."""
    grouped: dict[tuple[int, int], list[tuple[str, str, np.ndarray]]] = {}
    with closing(sqlite3.connect(str(db_path))) as con:
        id2n = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        rows = con.execute(
            "SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows > 0 AND data IS NOT NULL"
        ).fetchall()
    for pid, nrows, ncols, blob in rows:
        pid = int(pid)
        id0, id1 = pid // COLMAP_PAIR_ID_STRIDE, pid % COLMAP_PAIR_ID_STRIDE
        n0, n1 = id2n.get(id0), id2n.get(id1)
        if not n0 or not n1:
            continue
        c0, c1 = img_to_cluster.get(n0), img_to_cluster.get(n1)
        if c0 is None or c1 is None or c0 == c1:
            continue
        arr = np.frombuffer(blob, dtype=np.uint32).reshape(int(nrows), int(ncols))
        if ncols < 2:
            continue
        if c0 < c1:
            grouped.setdefault((c0, c1), []).append((n0, n1, arr[:, :2]))
        else:
            grouped.setdefault((c1, c0), []).append((n1, n0, arr[:, [1, 0]]))
    return grouped


def load_ba_image_points3d(models_dir: Path) -> tuple[dict[str, tuple[str, dict[int, np.ndarray]]], dict[str, int]]:
    """Index per-image ``{kp_idx: xyz}`` and ``model_id`` across COLMAP sub-models.

    Returns ``(img_pts, model_sizes)`` where ``img_pts[image_name] = (model_id, {kp_idx: xyz})``.
    If an image appears in multiple models, keeps the entry from the largest model.
    """
    import pycolmap

    img_pts: dict[str, tuple[str, dict[int, np.ndarray]]] = {}
    model_sizes: dict[str, int] = {}
    if not models_dir.is_dir():
        return img_pts, model_sizes
    for sub in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        try:
            rec = pycolmap.Reconstruction(str(sub))
        except Exception:
            continue
        mid = sub.name
        n_reg = int(rec.num_reg_images())
        model_sizes[mid] = n_reg
        for img in rec.images.values():
            prev = img_pts.get(img.name)
            if prev is not None and model_sizes.get(prev[0], 0) >= n_reg:
                continue
            kp_map: dict[int, np.ndarray] = {}
            for k_idx, p2d in enumerate(img.points2D):
                if p2d.has_point3D():
                    pt = rec.points3D[p2d.point3D_id]
                    kp_map[k_idx] = np.asarray(pt.xyz, dtype=np.float64)
            img_pts[img.name] = (mid, kp_map)
    return img_pts, model_sizes


def compute_cluster_pair_evidence(
    clusters: Sequence[Sequence[str]],
    db_path: Path,
    models_dir: Path,
    *,
    rel_tol: float = 0.08,
    max_iters: int = 250,
    seed: int = 42,
) -> list[ClusterPairSim3Evidence]:
    """Compute RANSAC Sim(3) 3D-3D verification evidence for every linked cluster pair."""
    img_to_c: dict[str, int] = {}
    shared_counts: dict[tuple[int, int], int] = {}
    seen_clusters: dict[str, list[int]] = {}
    for ci, cl in enumerate(clusters):
        for name in cl:
            seen_clusters.setdefault(name, []).append(ci)
            img_to_c.setdefault(name, ci)
    for _name, cids in seen_clusters.items():
        if len(cids) > 1:
            for a_i in range(len(cids)):
                for b_i in range(a_i + 1, len(cids)):
                    pk = (min(cids[a_i], cids[b_i]), max(cids[a_i], cids[b_i]))
                    shared_counts[pk] = shared_counts.get(pk, 0) + 1

    cross = load_cross_cluster_matches(db_path, img_to_c)
    img_pts, _ = load_ba_image_points3d(models_dir)

    evidences: list[ClusterPairSim3Evidence] = []
    for (ci, cj), edge_list in sorted(cross.items()):
        src_list: list[np.ndarray] = []
        dst_list: list[np.ndarray] = []
        models_i: set[str] = set()
        models_j: set[str] = set()
        ekeys: list[tuple[str, str]] = []
        for n0, n1, pairs in edge_list:
            ekeys.append((n0, n1) if n0 < n1 else (n1, n0))
            rec0 = img_pts.get(n0)
            rec1 = img_pts.get(n1)
            if rec0 is None or rec1 is None:
                continue
            mid0, kp0 = rec0
            mid1, kp1 = rec1
            models_i.add(mid0)
            models_j.add(mid1)
            for k0, k1 in pairs:
                p0 = kp0.get(int(k0))
                p1 = kp1.get(int(k1))
                if p0 is not None and p1 is not None:
                    src_list.append(p0)
                    dst_list.append(p1)
        same_model = bool(models_i and models_j and len(models_i & models_j) > 0)
        top_mi = sorted(models_i)[0] if len(models_i) == 1 else (sorted(models_i & models_j)[0] if same_model else (sorted(models_i)[0] if models_i else None))
        top_mj = sorted(models_j)[0] if len(models_j) == 1 else (sorted(models_i & models_j)[0] if same_model else (sorted(models_j)[0] if models_j else None))
        if len(src_list) >= 3:
            src_arr = np.asarray(src_list, dtype=np.float64)
            dst_arr = np.asarray(dst_list, dtype=np.float64)
            n_inl, ratio, rmse_n, scale, rot, trans = ransac_sim3_fit(
                src_arr, dst_arr, rel_tol=rel_tol, max_iters=max_iters, seed=seed + ci * 997 + cj
            )
        else:
            n_inl, ratio, rmse_n, scale, rot, trans = 0, 0.0, None, None, None, None
        evidences.append(
            ClusterPairSim3Evidence(
                cluster_i=ci,
                cluster_j=cj,
                n_cross_edges=len(edge_list),
                n_correspondences=len(src_list),
                n_inliers=n_inl,
                inlier_ratio=ratio,
                rmse_norm=rmse_n,
                scale=scale,
                same_ba_model=same_model,
                n_shared_images=shared_counts.get((ci, cj), 0),
                edge_keys=tuple(sorted(set(ekeys))),
                rot=rot,
                trans=trans,
                model_i=top_mi,
                model_j=top_mj,
            )
        )
    return evidences


def merge_clusters_with_sim3(
    clusters: Sequence[Sequence[str]],
    evidences: Sequence[ClusterPairSim3Evidence],
    *,
    min_inlier_ratio: float,
    min_inliers: int,
) -> ClusterMergeResult:
    """Apply Union-Find merging on pairs passing ``inlier_ratio >= tau`` and ``n_inliers >= m``."""
    k = len(clusters)
    parent = list(range(k))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    merged_pairs: list[tuple[int, int]] = []
    rescued_edges: set[tuple[str, str]] = set()
    for ev in evidences:
        if ev.n_inliers >= int(min_inliers) and ev.inlier_ratio >= float(min_inlier_ratio):
            union(ev.cluster_i, ev.cluster_j)
            merged_pairs.append((ev.cluster_i, ev.cluster_j))
            rescued_edges.update(ev.edge_keys)

    groups_map: dict[int, list[int]] = {}
    for ci in range(k):
        groups_map.setdefault(find(ci), []).append(ci)
    groups = [groups_map[r] for r in sorted(groups_map)]
    cluster_remap: dict[int, int] = {}
    merged_clusters: list[list[str]] = []
    for gi, g in enumerate(groups):
        names: list[str] = []
        seen: set[str] = set()
        for ci in g:
            cluster_remap[ci] = gi
            for n in clusters[ci]:
                if n not in seen:
                    seen.add(n)
                    names.append(n)
        merged_clusters.append(names)

    return ClusterMergeResult(
        merged_clusters=merged_clusters,
        groups=groups,
        cluster_remap=cluster_remap,
        merged_pairs=merged_pairs,
        rescued_edges=rescued_edges,
        n_clusters_before=k,
        n_clusters_after=len(merged_clusters),
    )
