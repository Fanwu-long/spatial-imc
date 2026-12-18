"""Depth Anything 3 (ICLR 2026, ByteDance-Seed) feed-forward 3D reconstructor.

Provides:
- Clean PyTorch / HuggingFace Hub loading for ``depth-anything/DA3-SMALL`` and
  ``depth-anything/DA3-BASE`` (Apache-2.0) with optional ``DA3_SRC_PATH`` support.
- Vectorized multi-view depth unprojection into world-space dense RGB point clouds.
- Direct export to standard ``.ply``, ``cameras.json``, and Web 3D Studio
  ``pointcloud.json`` formats, plus exact COLMAP ``cam_from_world`` ``(R, t)``
  camera poses for official IMC25 ``mAA`` evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
import time
import types
from typing import Any, Sequence

import numpy as np

from spatial_imc.reconstruction.ply_exporter import write_ascii_ply

_DA3_MODEL_CACHE: dict[tuple[str, str], Any] = {}


@dataclass
class DA3Config:
    """Configuration for Depth Anything 3 multi-view feed-forward inference."""

    model_id: str = "depth-anything/DA3-SMALL"
    process_res: int = 504
    process_res_method: str = "upper_bound_resize"
    conf_thresh_percentile: float = 40.0
    max_points: int = 60_000
    web_max_points: int = 12_000
    use_ray_pose: bool = False
    ref_view_strategy: str = "saddle_balanced"
    da3_src_path: str | None = None


@dataclass
class DA3ReconstructionResult:
    """Outputs of a feed-forward Depth Anything 3 cluster reconstruction."""

    model_id: str
    num_images: int
    registered_images: int
    num_points3d: int
    elapsed_seconds: float
    raw_valid_points3d: int = 0
    mean_confidence: float | None = None
    peak_vram_gb: float | None = None
    ply_path: str | None = None
    cameras_path: str | None = None
    pointcloud_path: str | None = None
    poses_w2c: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


def _ensure_da3_importable(da3_src_path: str | None = None) -> None:
    """Ensure ``depth_anything_3`` can be imported without bloated video deps."""
    # Optional video-only dependency imported eagerly by DA3's GS video exporter.
    if "moviepy" not in sys.modules:
        try:
            __import__("moviepy.editor")
        except Exception:
            mpy = types.ModuleType("moviepy")
            mpy_ed = types.ModuleType("moviepy.editor")
            mpy.editor = mpy_ed  # type: ignore[attr-defined]
            sys.modules["moviepy"] = mpy
            sys.modules["moviepy.editor"] = mpy_ed

    candidates = [
        da3_src_path,
        os.environ.get("DA3_SRC_PATH"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


def load_da3_model(
    model_id: str = "depth-anything/DA3-SMALL",
    device: str | None = None,
    da3_src_path: str | None = None,
) -> tuple[Any, str]:
    """Load and cache a Depth Anything 3 model on the requested device."""
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (model_id, dev)
    if key in _DA3_MODEL_CACHE:
        return _DA3_MODEL_CACHE[key], dev

    _ensure_da3_importable(da3_src_path)
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(model_id)
    model = model.to(device=torch.device(dev)).eval()
    _DA3_MODEL_CACHE[key] = model
    return model, dev


def unproject_depth_to_world_points(
    depths: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics_w2c: np.ndarray,
    images_rgb: np.ndarray | None = None,
    conf: np.ndarray | None = None,
    *,
    conf_thresh_percentile: float = 40.0,
    max_points: int = 60_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift multi-view depth maps to a world-space ``(M, 3)`` RGB point cloud.

    Args:
        depths: ``(N, H, W)`` predicted depth maps.
        intrinsics: ``(N, 3, 3)`` pinhole intrinsic matrices matching ``(H, W)``.
        extrinsics_w2c: ``(N, 3, 4)`` or ``(N, 4, 4)`` world-to-camera matrices
            in OpenCV/COLMAP convention (``p_cam = R @ p_world + t``).
        images_rgb: Optional ``(N, H, W, 3)`` uint8 RGB images.
        conf: Optional ``(N, H, W)`` per-pixel confidence maps.
        conf_thresh_percentile: Drop pixels below this global confidence percentile.
        max_points: Deterministic uniform cap on exported 3D points.

    Returns:
        ``(points_xyz, colors_rgb)`` with shapes ``(M, 3)`` float64 and ``(M, 3)`` uint8.
    """
    depths_arr = np.asarray(depths, dtype=np.float64)
    if depths_arr.ndim != 3:
        raise ValueError(f"Expected depths shape (N, H, W), got {depths_arr.shape}")
    n_views, height, width = depths_arr.shape
    ixts = np.asarray(intrinsics, dtype=np.float64)
    exts = np.asarray(extrinsics_w2c, dtype=np.float64)
    if ixts.shape[0] != n_views or exts.shape[0] != n_views:
        raise ValueError("View count mismatch across depths, intrinsics, and extrinsics")

    conf_arr = np.asarray(conf, dtype=np.float64) if conf is not None else None
    conf_thresh = (
        float(np.percentile(conf_arr[np.isfinite(conf_arr)], conf_thresh_percentile))
        if conf_arr is not None and np.isfinite(conf_arr).any()
        else -np.inf
    )

    xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    all_pts: list[np.ndarray] = []
    all_cols: list[np.ndarray] = []

    for i in range(n_views):
        d = depths_arr[i]
        valid = np.isfinite(d) & (d > 1e-4)
        if conf_arr is not None:
            valid &= np.isfinite(conf_arr[i]) & (conf_arr[i] >= conf_thresh)
        if not np.any(valid):
            continue

        k = ixts[i]
        fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
        if abs(fx) < 1e-8 or abs(fy) < 1e-8:
            continue

        u = xs[valid]
        v = ys[valid]
        z = d[valid]
        x_cam = (u - cx) * z / fx
        y_cam = (v - cy) * z / fy
        p_cam = np.stack([x_cam, y_cam, z], axis=1)  # (K, 3)

        r_w2c = exts[i, :3, :3]
        t_w2c = exts[i, :3, 3]
        # p_world = R^T (p_cam - t)
        p_world = (p_cam - t_w2c[None, :]) @ r_w2c

        finite_mask = np.isfinite(p_world).all(axis=1)
        p_world = p_world[finite_mask]
        if len(p_world) == 0:
            continue

        if images_rgb is not None:
            rgb = np.asarray(images_rgb[i], dtype=np.uint8)[valid][finite_mask]
        else:
            rgb = np.full((len(p_world), 3), 210, dtype=np.uint8)

        all_pts.append(p_world)
        all_cols.append(rgb)

    if not all_pts:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.uint8)

    pts = np.vstack(all_pts)
    cols = np.vstack(all_cols)

    # Remove extreme statistical outliers so PLY & 3D studio views stay crisp.
    median = np.median(pts, axis=0)
    dists = np.linalg.norm(pts - median, axis=1)
    p95 = float(np.percentile(dists, 95)) if len(dists) else 1.0
    if np.isfinite(p95) and p95 > 1e-6:
        keep = dists <= p95 * 2.5
        pts = pts[keep]
        cols = cols[keep]

    if max_points > 0 and len(pts) > max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(pts), size=max_points, replace=False)
        idx.sort()
        pts = pts[idx]
        cols = cols[idx]

    return pts, cols


def _build_web_pointcloud_payload(
    pts: np.ndarray,
    cols: np.ndarray,
    camera_centers: list[tuple[str, np.ndarray]],
    *,
    max_points: int = 12_000,
) -> dict[str, Any]:
    """Normalize world points and camera centers for the Web 3D Studio."""
    if len(pts) > 0:
        median = np.median(pts, axis=0)
        dists = np.linalg.norm(pts - median, axis=1)
        scale = float(np.percentile(dists, 90)) if len(dists) else 1.0
        if not np.isfinite(scale) or scale < 1e-6:
            scale = 1.0
        norm_pts = (pts - median) / scale
        if len(norm_pts) > max_points:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(norm_pts), size=max_points, replace=False)
            idx.sort()
            norm_pts = norm_pts[idx]
            norm_cols = cols[idx]
        else:
            norm_cols = cols
    else:
        median = np.zeros(3, dtype=np.float64)
        scale = 1.0
        norm_pts = np.empty((0, 3), dtype=np.float64)
        norm_cols = np.empty((0, 3), dtype=np.uint8)

    cams = []
    for name, center in camera_centers:
        if np.isfinite(center).all():
            nc = ((center - median) / scale).tolist()
            cams.append({"name": name, "center": [round(float(v), 4) for v in nc]})

    return {
        "num_points_total": int(len(pts)),
        "num_points_sampled": int(len(norm_pts)),
        "num_cameras": len(cams),
        "points": [[round(float(v), 4) for v in row] for row in norm_pts],
        "colors": [[int(c) for c in row] for row in norm_cols],
        "cameras": cams,
    }


def reconstruct_cluster_da3(
    image_paths: Sequence[Path],
    out_dir: Path,
    cfg: DA3Config | None = None,
    *,
    device: str | None = None,
    input_extrinsics: np.ndarray | None = None,
    input_intrinsics: np.ndarray | None = None,
) -> DA3ReconstructionResult:
    """Run Depth Anything 3 feed-forward 3D reconstruction on a cluster of images.

    Supports both:
    - **Unposed Feed-Forward Mode** (``input_extrinsics=None``): predicts both
      camera poses and dense 3D point clouds from raw unposed images.
    - **Pose-Conditioned Hybrid Mode** (``input_extrinsics`` supplied from
      Bundle-Adjusted SfM): conditions DA3's cross-view attention on exact BA
      camera poses to lift sparse SfM skeletons into dense colored 3D models.
    """
    import torch

    cfg = cfg or DA3Config()
    paths = [Path(p) for p in image_paths]
    if len(paths) < 2:
        raise ValueError("Depth Anything 3 multi-view reconstruction requires at least 2 images")

    out_dir.mkdir(parents=True, exist_ok=True)
    model, dev = load_da3_model(cfg.model_id, device=device, da3_src_path=cfg.da3_src_path)

    if dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    prediction = model.inference(
        [str(p) for p in paths],
        extrinsics=input_extrinsics,
        intrinsics=input_intrinsics,
        align_to_input_ext_scale=input_extrinsics is not None,
        process_res=cfg.process_res,
        process_res_method=cfg.process_res_method,
        use_ray_pose=cfg.use_ray_pose,
        ref_view_strategy=cfg.ref_view_strategy,
    )
    elapsed = time.perf_counter() - t0

    peak_vram_gb = None
    if dev.startswith("cuda") and torch.cuda.is_available():
        peak_vram_gb = round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3)

    exts = np.asarray(prediction.extrinsics, dtype=np.float64)
    ixts = np.asarray(prediction.intrinsics, dtype=np.float64)
    depths = np.asarray(prediction.depth, dtype=np.float64)
    conf = np.asarray(prediction.conf, dtype=np.float64) if prediction.conf is not None else None
    proc_imgs = prediction.processed_images

    # Compute pre-cap raw valid 3D point count before uniform random PLY downsampling
    raw_pts, raw_cols = unproject_depth_to_world_points(
        depths=depths,
        intrinsics=ixts,
        extrinsics_w2c=exts,
        images_rgb=proc_imgs,
        conf=conf,
        conf_thresh_percentile=cfg.conf_thresh_percentile,
        max_points=0,
    )
    raw_valid_points3d = int(len(raw_pts))
    if cfg.max_points > 0 and raw_valid_points3d > cfg.max_points:
        rng = np.random.default_rng(42)
        sel = rng.choice(raw_valid_points3d, size=cfg.max_points, replace=False)
        sel.sort()
        pts, cols = raw_pts[sel], raw_cols[sel]
    else:
        pts, cols = raw_pts, raw_cols

    ply_path = out_dir / "model.ply"
    cameras_path = out_dir / "cameras.json"
    pointcloud_path = out_dir / "pointcloud.json"
    n_written = write_ascii_ply(ply_path, pts, cols)

    poses_w2c: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    camera_records: list[dict[str, Any]] = []
    camera_centers: list[tuple[str, np.ndarray]] = []
    for idx, p in enumerate(paths):
        r_mat = exts[idx, :3, :3].astype(np.float64)
        t_vec = exts[idx, :3, 3].astype(np.float64)
        poses_w2c[p.name] = (r_mat, t_vec)
        center = -r_mat.T @ t_vec
        camera_centers.append((p.name, center))
        camera_records.append(
            {
                "image": p.name,
                "center": [round(float(v), 6) for v in center],
                "rotation_matrix": [round(float(v), 6) for v in r_mat.reshape(-1)],
                "translation_vector": [round(float(v), 6) for v in t_vec.reshape(-1)],
            }
        )

    mean_conf = round(float(np.nanmean(conf)), 4) if conf is not None else None
    summary = {
        "backend": "depth_anything_3",
        "model_id": cfg.model_id,
        "pose_conditioned": input_extrinsics is not None,
        "ply_path": str(ply_path),
        "raw_valid_points3d": raw_valid_points3d,
        "exported_points3d": n_written,
        "num_points3d": n_written,
        "export_cap": int(cfg.max_points),
        "num_cameras": len(camera_records),
        "mean_confidence": mean_conf,
        "elapsed_seconds": round(elapsed, 3),
        "peak_vram_gb": peak_vram_gb,
    }
    cameras_path.write_text(json.dumps({"summary": summary, "cameras": camera_records}, indent=2), encoding="utf-8")

    web_pc = _build_web_pointcloud_payload(pts, cols, camera_centers, max_points=cfg.web_max_points)
    pointcloud_path.write_text(json.dumps(web_pc), encoding="utf-8")

    return DA3ReconstructionResult(
        model_id=cfg.model_id,
        num_images=len(paths),
        registered_images=len(poses_w2c),
        num_points3d=n_written,
        raw_valid_points3d=raw_valid_points3d,
        elapsed_seconds=round(elapsed, 3),
        mean_confidence=mean_conf,
        peak_vram_gb=peak_vram_gb,
        ply_path=str(ply_path),
        cameras_path=str(cameras_path),
        pointcloud_path=str(pointcloud_path),
        poses_w2c=poses_w2c,
    )
