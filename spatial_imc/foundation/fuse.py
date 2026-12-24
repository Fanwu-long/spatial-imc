"""Sim(3) alignment (Umeyama + RANSAC) and overlapping submap pose / PLY fusion."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from collections.abc import Mapping, Sequence

import numpy as np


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

    if inlier_thresh is None:
        dst_span = float(np.linalg.norm(dst.max(axis=0) - dst.min(axis=0)))
        thresh = max(1e-3, 0.08 * dst_span)
    else:
        thresh = max(1e-6, float(inlier_thresh))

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
            except ValueError:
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
