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
import threading
import time
import types
from typing import Any
from collections.abc import Sequence

import numpy as np

from spatial_imc.reconstruction.ply_exporter import (
    compute_da3_batch_preprocess_params,
    export_colmap_text_model,
    export_nerfstudio_transforms,
    invert_da3_intrinsics_to_source,
    rescale_camera_record,
    voxel_downsample_pointcloud,
    write_ascii_ply,
    write_binary_ply,
)

_DA3_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_DA3_CACHE_LOCK = threading.Lock()
_DA3_CACHE_MAX = max(1, int(os.environ.get("SPATIAL_IMC_DA3_CACHE_SIZE", "1")))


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
    binary_ply: bool = True
    sampling_method: str = "voxel"  # "voxel" | "random"
    normal_mode: str = "surface"  # "surface" (depth-gradient cross product) | "view_ray"
    rescale_intrinsics_to_source: bool = True
    export_3dgs: bool = True
    oom_fallback_resolutions: tuple[int, ...] = (392, 280)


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
    transforms_path: str | None = None
    colmap_txt_dir: str | None = None
    effective_process_res: int | None = None
    poses_w2c: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.num_images < 0:
            raise ValueError(f"num_images must be >= 0, got {self.num_images}")
        if self.registered_images < 0 or self.registered_images > self.num_images:
            raise ValueError(
                f"registered_images ({self.registered_images}) must be in [0, num_images={self.num_images}]"
            )
        if self.num_points3d < 0:
            raise ValueError(f"num_points3d must be >= 0, got {self.num_points3d}")
        if self.raw_valid_points3d < 0:
            raise ValueError(f"raw_valid_points3d must be >= 0, got {self.raw_valid_points3d}")
        if self.elapsed_seconds < 0:
            raise ValueError(f"elapsed_seconds must be >= 0, got {self.elapsed_seconds}")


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
    """Load and cache a Depth Anything 3 model with thread safety and bounded VRAM cache."""
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (model_id, dev)
    with _DA3_CACHE_LOCK:
        if key in _DA3_MODEL_CACHE:
            model = _DA3_MODEL_CACHE.pop(key)
            _DA3_MODEL_CACHE[key] = model  # LRU refresh
            return model, dev

    _ensure_da3_importable(da3_src_path)
    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as exc:
        raise ImportError(
            "Depth Anything 3 (`depth_anything_3`) is not installed. Install it via:\n"
            "  pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3.git\n"
            "or point DA3_SRC_PATH=/path/to/Depth-Anything-3/src."
        ) from exc

    model = DepthAnything3.from_pretrained(model_id)
    model = model.to(device=torch.device(dev)).eval()
    with _DA3_CACHE_LOCK:
        while len(_DA3_MODEL_CACHE) >= _DA3_CACHE_MAX:
            evict_key = next(iter(_DA3_MODEL_CACHE))
            _DA3_MODEL_CACHE.pop(evict_key, None)
            if dev.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        _DA3_MODEL_CACHE[key] = model
    return model, dev


def _compute_depth_surface_normals_cam(
    z_map: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    *,
    discontinuity_rel: float = 0.10,
) -> np.ndarray:
    """Compute true camera-space surface unit normals from depth finite differences.

    Uses ``dP/dv x dP/du`` oriented toward the camera center (negative Z for a
    fronto-parallel plane). Pixels on steep depth discontinuities fall back cleanly
    to the unit view ray pointing toward the camera origin.
    """
    h, w = z_map.shape
    z32 = z_map.astype(np.float32, copy=False)
    x_cam = (xs - np.float32(cx)) * z32 / np.float32(fx)
    y_cam = (ys - np.float32(cy)) * z32 / np.float32(fy)
    p_cam = np.stack([x_cam, y_cam, z32], axis=-1)  # (H, W, 3)

    # View ray fallback (pointing from surface back to camera origin)
    view_ray = -p_cam
    v_norm = np.linalg.norm(view_ray, axis=-1, keepdims=True)
    view_unit = np.where(v_norm > 1e-6, view_ray / np.maximum(v_norm, 1e-6), np.array([0.0, 0.0, -1.0], dtype=np.float32))

    if h < 3 or w < 3:
        return view_unit

    dp_du = np.empty_like(p_cam)
    dp_dv = np.empty_like(p_cam)
    # Central differences inside; one-sided at borders
    dp_du[:, 1:-1, :] = (p_cam[:, 2:, :] - p_cam[:, :-2, :]) * 0.5
    dp_du[:, 0, :] = p_cam[:, 1, :] - p_cam[:, 0, :]
    dp_du[:, -1, :] = p_cam[:, -1, :] - p_cam[:, -2, :]

    dp_dv[1:-1, :, :] = (p_cam[2:, :, :] - p_cam[:-2, :, :]) * 0.5
    dp_dv[0, :, :] = p_cam[1, :, :] - p_cam[0, :, :]
    dp_dv[-1, :, :] = p_cam[-1, :, :] - p_cam[-2, :, :]

    # Detect depth discontinuities (edges where finite diff jumps > discontinuity_rel * z)
    valid_z = np.isfinite(z32) & (z32 > 1e-4)
    z_thresh = np.maximum(z32 * np.float32(discontinuity_rel), np.float32(1e-3))
    jump_u = np.abs(dp_du[:, :, 2]) > z_thresh
    jump_v = np.abs(dp_dv[:, :, 2]) > z_thresh
    bad_grad = jump_u | jump_v | (~valid_z)

    # Right-handed cross product: dP/dv x dP/du -> (0,0,-1) for fronto-parallel plane
    n_cam = np.cross(dp_dv, dp_du)
    n_norm = np.linalg.norm(n_cam, axis=-1, keepdims=True)
    deg = (n_norm[..., 0] < 1e-8) | (~np.isfinite(n_norm[..., 0])) | bad_grad
    n_unit = np.where(n_norm > 1e-8, n_cam / np.maximum(n_norm, 1e-8), view_unit)
    # Ensure normal faces the observing camera (positive dot product with view_unit)
    flip = (np.sum(n_unit * view_unit, axis=-1, keepdims=True) < 0.0)
    n_unit = np.where(flip, -n_unit, n_unit)
    n_unit[deg] = view_unit[deg]
    return n_unit.astype(np.float32, copy=False)


def unproject_depth_to_world_points_with_normals(
    depths: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics_w2c: np.ndarray,
    images_rgb: np.ndarray | None = None,
    conf: np.ndarray | None = None,
    *,
    conf_thresh_percentile: float = 40.0,
    max_points: int = 60_000,
    sampling_method: str = "voxel",
    normal_mode: str = "surface",
    return_raw_count: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Lift multi-view depth maps to world-space ``(M, 3)`` RGB points + unit normals.

    Optimized in ``float32`` with direct mask counting and proportional pre-cap
    sampling before stacking, avoiding multi-million-point CPU allocation spikes.
    """
    depths_arr = np.asarray(depths, dtype=np.float32)
    if depths_arr.ndim != 3:
        raise ValueError(f"Expected depths shape (N, H, W), got {depths_arr.shape}")
    n_views, height, width = depths_arr.shape
    ixts = np.asarray(intrinsics, dtype=np.float32)
    exts = np.asarray(extrinsics_w2c, dtype=np.float32)
    if ixts.shape[0] != n_views or exts.shape[0] != n_views:
        raise ValueError("View count mismatch across depths, intrinsics, and extrinsics")

    conf_arr = np.asarray(conf, dtype=np.float32) if conf is not None else None
    if conf_arr is not None:
        # Fast strided percentile estimate when total pixels > 512K (eliminates slow full sort)
        flat_c = conf_arr.ravel()
        stride = max(1, flat_c.size // 262_144)
        sample_c = flat_c[::stride]
        fin_c = sample_c[np.isfinite(sample_c)]
        conf_thresh = float(np.percentile(fin_c, conf_thresh_percentile)) if fin_c.size > 0 else -np.inf
    else:
        conf_thresh = -np.inf

    # Fast vectorized valid mask counting across all views before unprojection
    valid_masks: list[np.ndarray] = []
    view_counts: list[int] = []
    for i in range(n_views):
        d = depths_arr[i]
        valid = np.isfinite(d) & (d > 1e-4)
        if conf_arr is not None:
            valid &= np.isfinite(conf_arr[i]) & (conf_arr[i] >= conf_thresh)
        valid_masks.append(valid)
        view_counts.append(int(np.count_nonzero(valid)))
    raw_valid_count = int(sum(view_counts))

    if raw_valid_count == 0:
        empty_res = (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
            np.empty((0, 3), dtype=np.float32),
        )
        return (*empty_res, 0) if return_raw_count else empty_res

    # Pre-cap per-view samples proportionally when max_points > 0 (3.5x headroom for
    # outlier rejection + spatially uniform voxel downsampling).
    precap_total = int(max_points * 3.5) if (max_points > 0 and raw_valid_count > int(max_points * 3.5)) else 0
    rng = np.random.default_rng(42)

    xs, ys = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    all_pts: list[np.ndarray] = []
    all_cols: list[np.ndarray] = []
    all_nrms: list[np.ndarray] = []

    for i in range(n_views):
        cnt = view_counts[i]
        if cnt == 0:
            continue
        k = ixts[i]
        fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
        if abs(fx) < 1e-8 or abs(fy) < 1e-8:
            continue

        valid = valid_masks[i]
        d = depths_arr[i]
        r_w2c = exts[i, :3, :3]
        t_w2c = exts[i, :3, 3]

        # Select indices (optionally pre-capped before building dense world arrays)
        flat_idx = np.flatnonzero(valid)
        if precap_total > 0:
            quota = max(1, int(round(precap_total * (cnt / float(raw_valid_count)))))
            if flat_idx.size > quota:
                sel_pos = rng.choice(flat_idx.size, size=quota, replace=False)
                sel_pos.sort()
                flat_idx = flat_idx[sel_pos]

        if normal_mode == "surface":
            n_cam_map = _compute_depth_surface_normals_cam(d, xs, ys, fx, fy, cx, cy)
            n_cam = n_cam_map.reshape(-1, 3)[flat_idx]
            nrm = (n_cam @ r_w2c).astype(np.float32, copy=False)
        else:
            nrm = None

        u = xs.ravel()[flat_idx]
        v = ys.ravel()[flat_idx]
        z = d.ravel()[flat_idx]
        x_cam = (u - np.float32(cx)) * z / np.float32(fx)
        y_cam = (v - np.float32(cy)) * z / np.float32(fy)
        p_cam = np.stack([x_cam, y_cam, z], axis=1)

        # p_world = R^T (p_cam - t)
        p_world = (p_cam - t_w2c[None, :]) @ r_w2c
        finite_mask = np.isfinite(p_world).all(axis=1)
        if not np.all(finite_mask):
            p_world = p_world[finite_mask]
            flat_idx = flat_idx[finite_mask]
            if nrm is not None:
                nrm = nrm[finite_mask]
        if p_world.shape[0] == 0:
            continue

        if nrm is None:
            cam_center = -r_w2c.T @ t_w2c
            view_vecs = cam_center[None, :] - p_world
            vnorm = np.linalg.norm(view_vecs, axis=1, keepdims=True)
            nrm = np.where(
                vnorm > 1e-6,
                view_vecs / np.maximum(vnorm, 1e-6),
                np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
            ).astype(np.float32, copy=False)

        if images_rgb is not None:
            rgb = np.asarray(images_rgb[i], dtype=np.uint8).reshape(-1, 3)[flat_idx]
        else:
            rgb = np.full((p_world.shape[0], 3), 210, dtype=np.uint8)

        all_pts.append(p_world)
        all_cols.append(rgb)
        all_nrms.append(nrm)

    if not all_pts:
        empty_res = (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
            np.empty((0, 3), dtype=np.float32),
        )
        return (*empty_res, raw_valid_count) if return_raw_count else empty_res

    pts = np.vstack(all_pts)
    cols = np.vstack(all_cols)
    nrms = np.vstack(all_nrms)

    # Fast statistical outlier rejection (strided median/p95 estimate on large clouds)
    o_stride = max(1, len(pts) // 100_000)
    pts_sub = pts[::o_stride]
    median = np.median(pts_sub, axis=0)
    dists_sub = np.linalg.norm(pts_sub - median, axis=1)
    p95 = float(np.percentile(dists_sub, 95)) if dists_sub.size else 1.0
    if np.isfinite(p95) and p95 > 1e-6:
        dists = np.linalg.norm(pts - median, axis=1)
        keep = dists <= np.float32(p95 * 2.5)
        pts = pts[keep]
        cols = cols[keep]
        nrms = nrms[keep]

    if max_points > 0 and len(pts) > max_points:
        if sampling_method == "voxel":
            pts, cols_ds, nrms_ds = voxel_downsample_pointcloud(
                pts, cols, nrms, max_points=max_points
            )
            assert cols_ds is not None and nrms_ds is not None
            cols, nrms = cols_ds, nrms_ds
        else:
            idx = rng.choice(len(pts), size=max_points, replace=False)
            idx.sort()
            pts = pts[idx]
            cols = cols[idx]
            nrms = nrms[idx]

    if return_raw_count:
        return pts, cols, nrms, raw_valid_count
    return pts, cols, nrms


def unproject_depth_to_world_points(
    depths: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics_w2c: np.ndarray,
    images_rgb: np.ndarray | None = None,
    conf: np.ndarray | None = None,
    *,
    conf_thresh_percentile: float = 40.0,
    max_points: int = 60_000,
    sampling_method: str = "voxel",
) -> tuple[np.ndarray, np.ndarray]:
    """Lift multi-view depth maps to a world-space ``(M, 3)`` RGB point cloud."""
    pts, cols, _ = unproject_depth_to_world_points_with_normals(
        depths=depths,
        intrinsics=intrinsics,
        extrinsics_w2c=extrinsics_w2c,
        images_rgb=images_rgb,
        conf=conf,
        conf_thresh_percentile=conf_thresh_percentile,
        max_points=max_points,
        sampling_method=sampling_method,
    )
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

    candidate_res = [int(cfg.process_res)] + [
        int(r) for r in cfg.oom_fallback_resolutions if int(r) < int(cfg.process_res)
    ]
    prediction = None
    effective_res = candidate_res[0]
    t0 = time.perf_counter()
    for r_idx, res_px in enumerate(candidate_res):
        effective_res = res_px
        try:
            prediction = model.inference(
                [str(p) for p in paths],
                extrinsics=input_extrinsics,
                intrinsics=input_intrinsics,
                align_to_input_ext_scale=input_extrinsics is not None,
                process_res=res_px,
                process_res_method=cfg.process_res_method,
                use_ray_pose=cfg.use_ray_pose,
                ref_view_strategy=cfg.ref_view_strategy,
            )
            break
        except RuntimeError as exc:
            is_oom = "out of memory" in str(exc).lower()
            if is_oom and dev.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
                if r_idx + 1 < len(candidate_res):
                    continue
            raise
    assert prediction is not None
    elapsed = time.perf_counter() - t0

    peak_vram_gb = None
    if dev.startswith("cuda") and torch.cuda.is_available():
        peak_vram_gb = round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3)
        torch.cuda.empty_cache()

    exts = np.asarray(prediction.extrinsics, dtype=np.float64)
    ixts = np.asarray(prediction.intrinsics, dtype=np.float64)
    depths = np.asarray(prediction.depth, dtype=np.float64)
    conf = np.asarray(prediction.conf, dtype=np.float64) if prediction.conf is not None else None
    proc_imgs = prediction.processed_images

    # Single-pass float32 pre-capped unprojection + exact valid mask count (eliminates
    # redundant multi-million-point CPU allocation spikes!)
    pts, cols, nrms, raw_valid_points3d = unproject_depth_to_world_points_with_normals(
        depths=depths,
        intrinsics=ixts,
        extrinsics_w2c=exts,
        images_rgb=proc_imgs,
        conf=conf,
        conf_thresh_percentile=cfg.conf_thresh_percentile,
        max_points=cfg.max_points,
        sampling_method=cfg.sampling_method,
        normal_mode=cfg.normal_mode,
        return_raw_count=True,
    )

    ply_path = out_dir / "model.ply"
    cameras_path = out_dir / "cameras.json"
    pointcloud_path = out_dir / "pointcloud.json"
    if cfg.binary_ply:
        n_written = write_binary_ply(ply_path, pts, cols, normals=nrms)
    else:
        n_written = write_ascii_ply(ply_path, pts, cols)

    _, depth_h, depth_w = depths.shape
    poses_w2c: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    camera_records: list[dict[str, Any]] = []
    camera_centers: list[tuple[str, np.ndarray]] = []
    source_sizes: list[tuple[int, int] | None] = []
    if cfg.rescale_intrinsics_to_source:
        from PIL import Image

        for p in paths:
            try:
                with Image.open(p) as im:
                    source_sizes.append(im.size)
            except Exception:
                source_sizes.append(None)
    else:
        source_sizes = [None] * len(paths)

    preproc_params: list[dict[str, int]] | None = None
    mixed_aspect_crop_applied = False
    if cfg.rescale_intrinsics_to_source and all(sz is not None for sz in source_sizes):
        preproc_params = compute_da3_batch_preprocess_params(
            [sz for sz in source_sizes if sz is not None],
            process_res=effective_res,
            process_res_method=cfg.process_res_method,
        )
        # Only use exact crop-offset inversion when the predicted depth shape matches DA3's batch shape
        if preproc_params and (
            preproc_params[0]["batch_w"] == depth_w and preproc_params[0]["batch_h"] == depth_h
        ):
            mixed_aspect_crop_applied = any(
                item["crop_left"] > 0 or item["crop_top"] > 0 for item in preproc_params
            )
        else:
            preproc_params = None

    for idx, p in enumerate(paths):
        r_mat = exts[idx, :3, :3].astype(np.float64)
        t_vec = exts[idx, :3, 3].astype(np.float64)
        k_mat = ixts[idx]
        poses_w2c[p.name] = (r_mat, t_vec)
        center = -r_mat.T @ t_vec
        camera_centers.append((p.name, center))
        rec_cam: dict[str, Any] = {
            "image": p.name,
            "w": int(depth_w),
            "h": int(depth_h),
            "fl_x": round(float(k_mat[0, 0]), 4),
            "fl_y": round(float(k_mat[1, 1]), 4),
            "cx": round(float(k_mat[0, 2]), 4),
            "cy": round(float(k_mat[1, 2]), 4),
            "center": [round(float(v), 6) for v in center],
            "rotation_matrix": [round(float(v), 6) for v in r_mat.reshape(-1)],
            "translation_vector": [round(float(v), 6) for v in t_vec.reshape(-1)],
        }
        if preproc_params is not None:
            rec_cam = invert_da3_intrinsics_to_source(rec_cam, preproc_params[idx])
        elif source_sizes[idx] is not None:
            rec_cam = rescale_camera_record(rec_cam, source_sizes[idx][0], source_sizes[idx][1])
        camera_records.append(rec_cam)

    transforms_path: Path | None = None
    colmap_txt_dir: Path | None = None
    if cfg.export_3dgs:
        transforms_path = out_dir / "transforms.json"
        export_nerfstudio_transforms(camera_records, transforms_path)
        colmap_txt_dir = out_dir / "sparse_txt"
        export_colmap_text_model(camera_records, pts, cols, colmap_txt_dir)

    mean_conf = round(float(np.nanmean(conf)), 4) if conf is not None else None
    summary = {
        "backend": "depth_anything_3",
        "model_id": cfg.model_id,
        "pose_conditioned": input_extrinsics is not None,
        "effective_process_res": effective_res,
        "mixed_aspect_crop_compensated": mixed_aspect_crop_applied,
        "normal_mode": cfg.normal_mode,
        "ply_format": "binary_little_endian" if cfg.binary_ply else "ascii",
        "sampling_method": cfg.sampling_method,
        "ply_path": str(ply_path),
        "transforms_path": str(transforms_path) if transforms_path else None,
        "colmap_txt_dir": str(colmap_txt_dir) if colmap_txt_dir else None,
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
        transforms_path=str(transforms_path) if transforms_path else None,
        colmap_txt_dir=str(colmap_txt_dir) if colmap_txt_dir else None,
        effective_process_res=effective_res,
        poses_w2c=poses_w2c,
    )
