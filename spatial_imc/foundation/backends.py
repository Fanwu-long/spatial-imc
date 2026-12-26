"""Unified feed-forward 3D foundation model backend interface (DA3, Pi3, optional VGGT) + BA refinement.

All heavy ML/SfM imports (``torch``, ``pycolmap``, ``pi3``, ``depth_anything_3``, ``vggt``)
remain strictly lazy inside methods to preserve the repository's lightweight import contract.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import importlib.util
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any
from collections.abc import Mapping

import numpy as np

from spatial_imc.config import get_settings

PoseMap = dict[str, tuple[np.ndarray, np.ndarray]]


def compute_pi3_canvas_size(
    sizes: list[tuple[int, int]],
    pixel_limit: int = 255_000,
    *,
    patch_size: int = 14,
) -> tuple[int, int]:
    """Compute a patch-aligned Pi3 canvas ``(tw, th)`` bounded by ``pixel_limit``.

    Uses a square canvas whenever a window mixes landscape (``w > h``) and
    portrait (``h > w``) photos so both orientations retain balanced pixel area
    under aspect-preserving letterboxing; otherwise tracks the median aspect ratio.
    """
    p = max(1, int(patch_size))
    if not sizes:
        return p, p
    has_landscape = any(w > h for w, h in sizes)
    has_portrait = any(h > w for w, h in sizes)
    if has_landscape and has_portrait:
        side_patches = max(1, int(math.floor(math.sqrt(float(max(1, pixel_limit))) / float(p))))
        side = side_patches * p
        return side, side

    ar = float(np.median([float(max(1, w)) / float(max(1, h)) for w, h in sizes]))
    ht = math.sqrt(float(max(1, pixel_limit)) / max(1e-6, ar))
    wt = ht * ar
    k = max(1, int(round(wt / float(p))))
    m = max(1, int(round(ht / float(p))))
    while (k * p) * (m * p) > pixel_limit and (k > 1 or m > 1):
        if k / max(1, m) > wt / max(1e-6, ht):
            k -= 1
        else:
            m -= 1
    return max(1, k) * p, max(1, m) * p


def prepare_pi3_letterbox_image(
    image: Any,
    target_w: int,
    target_h: int,
) -> tuple[Any, dict[str, Any]]:
    """Resize ``image`` isotropically and center-pad onto ``(target_w, target_h)``.

    Never performs anisotropic stretching across mixed landscape/portrait images.
    Uses exact reduced-ratio integer scaling when it retains >=85% of maximal fill
    so pixel aspect-ratio distortion ``|scale_x / scale_y - 1|`` is exactly 0.0
    on standard camera aspect ratios (4:3, 3:2, 16:9, 1:1).
    """
    from PIL import Image

    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    ow, oh = max(1, int(orig_w)), max(1, int(orig_h))
    tw, th = max(1, int(target_w)), max(1, int(target_h))

    scale = min(float(tw) / float(ow), float(th) / float(oh))
    max_w = max(1, min(tw, int(round(ow * scale))))
    max_h = max(1, min(th, int(round(oh * scale))))

    g = math.gcd(ow, oh)
    rw, rh = ow // g, oh // g
    mult = min(tw // rw, th // rh)
    if mult >= 1 and (mult * rw) >= 0.85 * max_w and (mult * rh) >= 0.85 * max_h:
        new_w, new_h = mult * rw, mult * rh
    else:
        new_w, new_h = max_w, max_h

    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), (0, 0, 0))
    pad_left = (tw - new_w) // 2
    pad_top = (th - new_h) // 2
    canvas.paste(resized, (pad_left, pad_top))

    sx = float(new_w) / float(ow)
    sy = float(new_h) / float(oh)
    meta: dict[str, Any] = {
        "orig_w": ow,
        "orig_h": oh,
        "target_w": tw,
        "target_h": th,
        "resized_w": new_w,
        "resized_h": new_h,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "scale_x": sx,
        "scale_y": sy,
        "aspect_distortion": abs((sx / max(sy, 1e-12)) - 1.0),
    }
    return canvas, meta


def _estimate_view_ray_normals(
    pts: np.ndarray,
    camera_centers: list[tuple[str, np.ndarray]],
) -> np.ndarray:
    """Estimate unit normals oriented toward the mean camera center."""
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float32)
    ref = (
        np.mean(np.stack([c for _, c in camera_centers], axis=0), axis=0)
        if camera_centers
        else np.zeros(3, dtype=np.float64)
    )
    vecs = ref[None, :] - pts.astype(np.float64, copy=False)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    out = np.where(norms > 1e-6, vecs / np.maximum(norms, 1e-6), np.array([[0.0, 0.0, 1.0]]))
    return out.astype(np.float32, copy=False)


def export_feedforward_cluster_artifacts(
    *,
    out_dir: Path,
    backend_name: str,
    image_paths: list[Path],
    poses_w2c: PoseMap,
    intrinsics_by_image: Mapping[str, Mapping[str, Any]] | None = None,
    points3d: np.ndarray | None = None,
    colors_rgb: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    raw_valid_points3d: int = 0,
    max_points: int = 60_000,
    web_max_points: int = 12_000,
    binary_ply: bool = True,
    sampling_method: str = "voxel",
    export_3dgs: bool = True,
    elapsed_seconds: float = 0.0,
    peak_vram_gb: float = 0.0,
    status: str = "ok",
    extra_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export Binary/ASCII PLY, cameras.json, transforms.json, sparse_txt/, and pointcloud.json."""
    from spatial_imc.foundation.da3_reconstructor import _build_web_pointcloud_payload
    from spatial_imc.reconstruction.ply_exporter import (
        export_colmap_text_model,
        export_nerfstudio_transforms,
        voxel_downsample_pointcloud,
        write_ascii_ply,
        write_binary_ply,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pts = (
        np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
        if points3d is not None and len(points3d) > 0
        else np.empty((0, 3), dtype=np.float64)
    )
    cols = (
        np.asarray(colors_rgb, dtype=np.uint8).reshape(-1, 3)
        if colors_rgb is not None and len(colors_rgb) == len(pts)
        else np.full((len(pts), 3), 210, dtype=np.uint8)
    )
    nrms = (
        np.asarray(normals, dtype=np.float32).reshape(-1, 3)
        if normals is not None and len(normals) == len(pts)
        else None
    )

    if len(pts) > 0:
        fin = np.isfinite(pts).all(axis=1)
        pts = pts[fin]
        cols = cols[fin]
        if nrms is not None:
            nrms = nrms[fin]
    raw_cnt = max(int(raw_valid_points3d), int(len(pts)))

    if len(pts) > max_points > 0:
        if sampling_method == "voxel":
            pts, cols_ds, nrms_ds = voxel_downsample_pointcloud(
                pts, cols, nrms, max_points=int(max_points)
            )
            cols = cols_ds if cols_ds is not None else np.full((len(pts), 3), 210, dtype=np.uint8)
            nrms = nrms_ds
        else:
            rng = np.random.default_rng(42)
            sel = np.sort(rng.choice(len(pts), size=int(max_points), replace=False))
            pts = pts[sel]
            cols = cols[sel]
            if nrms is not None:
                nrms = nrms[sel]

    path_by_name = {p.name: p for p in image_paths}
    ordered_names = [p.name for p in image_paths if p.name in poses_w2c]
    for extra_n in sorted(poses_w2c.keys()):
        if extra_n not in path_by_name:
            ordered_names.append(extra_n)

    camera_records: list[dict[str, Any]] = []
    camera_centers: list[tuple[str, np.ndarray]] = []
    for nm in ordered_names:
        r_m, t_v = poses_w2c[nm]
        r_arr = np.asarray(r_m, dtype=np.float64).reshape(3, 3)
        t_arr = np.asarray(t_v, dtype=np.float64).reshape(3)
        center = -r_arr.T @ t_arr
        camera_centers.append((nm, center))

        intr = dict((intrinsics_by_image or {}).get(nm, {}))
        w_val = int(intr.get("w") or 0)
        h_val = int(intr.get("h") or 0)
        if (w_val <= 0 or h_val <= 0) and nm in path_by_name and path_by_name[nm].is_file():
            try:
                from PIL import Image

                with Image.open(path_by_name[nm]) as im:
                    w_val, h_val = im.size
            except Exception:
                w_val, h_val = 504, 504
        if w_val <= 0 or h_val <= 0:
            w_val, h_val = 504, 504
        fl_x = float(intr.get("fl_x") or (1.1 * max(w_val, h_val)))
        fl_y = float(intr.get("fl_y") or fl_x)
        cx = float(intr.get("cx") if intr.get("cx") is not None else (w_val * 0.5))
        cy = float(intr.get("cy") if intr.get("cy") is not None else (h_val * 0.5))
        camera_records.append(
            {
                "image": nm,
                "w": w_val,
                "h": h_val,
                "fl_x": round(fl_x, 4),
                "fl_y": round(fl_y, 4),
                "cx": round(cx, 4),
                "cy": round(cy, 4),
                "center": [round(float(v), 6) for v in center],
                "rotation_matrix": [round(float(v), 6) for v in r_arr.reshape(-1)],
                "translation_vector": [round(float(v), 6) for v in t_arr.reshape(-1)],
            }
        )

    if nrms is None and len(pts) > 0:
        nrms = _estimate_view_ray_normals(pts, camera_centers)

    ply_path = out_dir / "model.ply"
    cameras_path = out_dir / "cameras.json"
    pointcloud_path = out_dir / "pointcloud.json"
    if binary_ply:
        n_written = write_binary_ply(ply_path, pts, cols, normals=nrms)
    else:
        n_written = write_ascii_ply(ply_path, pts, cols)

    transforms_path: Path | None = None
    colmap_txt_dir: Path | None = None
    if export_3dgs:
        transforms_path = out_dir / "transforms.json"
        export_nerfstudio_transforms(camera_records, transforms_path)
        colmap_txt_dir = out_dir / "sparse_txt"
        export_colmap_text_model(camera_records, pts, cols, colmap_txt_dir)

    summary: dict[str, Any] = {
        "backend": backend_name,
        "status": status,
        "ply_format": "binary_little_endian" if binary_ply else "ascii",
        "sampling_method": sampling_method,
        "ply_path": str(ply_path),
        "transforms_path": str(transforms_path) if transforms_path else None,
        "colmap_txt_dir": str(colmap_txt_dir) if colmap_txt_dir else None,
        "raw_valid_points3d": raw_cnt,
        "exported_points3d": int(n_written),
        "num_points3d": int(n_written),
        "num_cameras": len(camera_records),
        "elapsed_seconds": round(float(elapsed_seconds), 3),
        "peak_vram_gb": round(float(peak_vram_gb), 3),
        **dict(extra_summary or {}),
    }
    cameras_path.write_text(
        json.dumps({"backend": backend_name, "status": status, "summary": summary, "cameras": camera_records}, indent=2),
        encoding="utf-8",
    )
    web_pc = _build_web_pointcloud_payload(pts, cols, camera_centers, max_points=web_max_points)
    pointcloud_path.write_text(json.dumps(web_pc), encoding="utf-8")

    return {
        "ply_path": str(ply_path),
        "cameras_path": str(cameras_path),
        "transforms_path": str(transforms_path) if transforms_path else None,
        "pointcloud_path": str(pointcloud_path),
        "colmap_txt_dir": str(colmap_txt_dir) if colmap_txt_dir else None,
        "exported_points3d": int(n_written),
        "raw_valid_points3d": raw_cnt,
    }


@dataclass
class FeedForwardClusterResult:
    """Standardized output returned by any ``FeedForwardBackend`` on one image cluster."""

    backend: str
    poses_w2c: PoseMap = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    peak_vram_gb: float = 0.0
    status: str = "ok"  # ok | skipped | oom | error
    error: str | None = None
    n_windows: int = 1
    intrinsics_by_image: dict[str, dict[str, Any]] = field(default_factory=dict)
    points3d: np.ndarray | None = None
    colors_rgb: np.ndarray | None = None
    raw_valid_points3d: int = 0
    exported_points3d: int = 0
    ply_path: str | None = None
    cameras_path: str | None = None
    transforms_path: str | None = None
    pointcloud_path: str | None = None
    colmap_txt_dir: str | None = None


class FeedForwardBackend(ABC):
    """Unified interface for feed-forward multi-view 3D reconstruction backends."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True iff runtime dependencies and weights are available locally."""

    @abstractmethod
    def unavailable_reason(self) -> str | None:
        """Human-readable explanation when ``is_available()`` is False."""

    @abstractmethod
    def reconstruct_cluster(
        self,
        image_paths: list[Path],
        work_dir: Path,
        *,
        device: str = "cuda",
    ) -> FeedForwardClusterResult:
        """Predict camera-from-world (R, t) poses for a single image cluster."""


class DA3Backend(FeedForwardBackend):
    """Depth Anything 3 (DA3-BASE / DA3-LARGE) feed-forward backend."""

    name = "DA3"

    def __init__(
        self,
        *,
        model_id: str = "depth-anything/DA3-BASE",
        process_res: int = 504,
        da3_src_path: Path | None = None,
    ) -> None:
        s = get_settings()
        self.model_id = model_id
        self.process_res = int(process_res)
        self.da3_src_path = da3_src_path or s.da3_src_path

    def is_available(self) -> bool:
        if importlib.util.find_spec("torch") is None:
            return False
        if importlib.util.find_spec("depth_anything_3") is not None:
            return True
        return bool(self.da3_src_path and Path(self.da3_src_path).is_dir())

    def unavailable_reason(self) -> str | None:
        if importlib.util.find_spec("torch") is None:
            return "torch not installed"
        if not self.is_available():
            return "depth_anything_3 package not installed and SPATIAL_IMC_DA3_SRC_PATH not configured"
        return None

    def reconstruct_cluster(
        self,
        image_paths: list[Path],
        work_dir: Path,
        *,
        device: str = "cuda",
    ) -> FeedForwardClusterResult:
        if not self.is_available():
            return FeedForwardClusterResult(
                backend=self.name, status="skipped", error=self.unavailable_reason()
            )
        from spatial_imc.foundation.da3_reconstructor import DA3Config, reconstruct_cluster_da3

        t0 = time.perf_counter()
        cfg = DA3Config(
            model_id=self.model_id,
            process_res=self.process_res,
            conf_thresh_percentile=20.0,
            max_points=20_000,
            web_max_points=2_000,
            binary_ply=True,
            sampling_method="random",
            normal_mode="view_ray",
            rescale_intrinsics_to_source=True,
            da3_src_path=str(self.da3_src_path) if self.da3_src_path else None,
            export_3dgs=False,
        )
        try:
            cres = reconstruct_cluster_da3(image_paths, work_dir, cfg=cfg, device=device)
            return FeedForwardClusterResult(
                backend=self.name,
                poses_w2c=dict(cres.poses_w2c),
                elapsed_seconds=round(time.perf_counter() - t0, 3),
                peak_vram_gb=float(getattr(cres, "peak_vram_gb", 0.0) or 0.0),
                status="ok",
                n_windows=1,
                raw_valid_points3d=int(getattr(cres, "raw_valid_points3d", cres.num_points3d)),
                exported_points3d=int(cres.num_points3d),
                ply_path=cres.ply_path,
                cameras_path=cres.cameras_path,
                transforms_path=cres.transforms_path,
                pointcloud_path=cres.pointcloud_path,
                colmap_txt_dir=cres.colmap_txt_dir,
            )
        except Exception as exc:
            status = "oom" if "out of memory" in str(exc).lower() else "error"
            return FeedForwardClusterResult(
                backend=self.name,
                elapsed_seconds=round(time.perf_counter() - t0, 3),
                status=status,
                error=f"{type(exc).__name__}: {str(exc)[:180]}",
            )


class Pi3Backend(FeedForwardBackend):
    """Permutation-Equivariant Pi3 (yyfz233/Pi3) feed-forward backend with Sim(3) chunking."""

    name = "Pi3"

    def __init__(
        self,
        *,
        pi3_src_path: Path | None = None,
        pi3_ckpt_path: Path | None = None,
        pixel_limit: int = 255_000,
        max_window_views: int = 64,
        window_overlap: int = 8,
    ) -> None:
        s = get_settings()
        self.pi3_src_path = pi3_src_path or s.pi3_src_path
        self.pi3_ckpt_path = pi3_ckpt_path or s.pi3_ckpt_path
        self.pixel_limit = int(pixel_limit)
        self.max_window_views = int(max_window_views)
        self.window_overlap = int(window_overlap)
        self._model: Any = None
        self._device: str | None = None

    def is_available(self) -> bool:
        if importlib.util.find_spec("torch") is None:
            return False
        if importlib.util.find_spec("safetensors") is None:
            return False
        has_src = importlib.util.find_spec("pi3") is not None or bool(
            self.pi3_src_path and Path(self.pi3_src_path).is_dir()
        )
        has_ckpt = bool(self.pi3_ckpt_path and Path(self.pi3_ckpt_path).is_file())
        return has_src and has_ckpt

    def unavailable_reason(self) -> str | None:
        if importlib.util.find_spec("torch") is None:
            return "torch not installed"
        if importlib.util.find_spec("safetensors") is None:
            return "safetensors not installed"
        if not (
            importlib.util.find_spec("pi3") is not None
            or (self.pi3_src_path and Path(self.pi3_src_path).is_dir())
        ):
            return "pi3 package not installed and SPATIAL_IMC_PI3_SRC_PATH not configured"
        if not (self.pi3_ckpt_path and Path(self.pi3_ckpt_path).is_file()):
            return "SPATIAL_IMC_PI3_CKPT_PATH weight file missing"
        return None

    def _ensure_model(self, device: str) -> Any:
        if self._model is not None and self._device == device:
            return self._model
        import sys

        if self.pi3_src_path and str(self.pi3_src_path) not in sys.path:
            sys.path.insert(0, str(self.pi3_src_path))
        from pi3.models.pi3 import Pi3
        from safetensors.torch import load_file

        model = Pi3().eval()
        model.load_state_dict(load_file(str(self.pi3_ckpt_path)))
        self._model = model.to(device)
        self._device = device
        return self._model

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            self._device = None
            try:
                import gc
                import torch

                torch.cuda.empty_cache()
                gc.collect()
            except Exception:
                pass

    def _run_window_full(
        self,
        model: Any,
        paths: list[Path],
        device: str,
        *,
        extract_points: bool = True,
        conf_thresh_percentile: float = 20.0,
        max_window_points: int = 120_000,
    ) -> dict[str, Any]:
        from PIL import Image
        import torch
        from torchvision import transforms

        if not paths:
            return {
                "poses": {},
                "intrinsics": {},
                "points3d": np.empty((0, 3), dtype=np.float32),
                "colors_rgb": np.empty((0, 3), dtype=np.uint8),
                "raw_valid": 0,
                "preprocess_meta": [],
            }
        sizes: list[tuple[int, int]] = []
        for p in paths:
            with Image.open(p) as im:
                sizes.append(im.size)
        tw, th = compute_pi3_canvas_size(sizes, self.pixel_limit, patch_size=14)
        to_t = transforms.ToTensor()
        tensors = []
        meta_list: list[dict[str, Any]] = []
        for p in paths:
            with Image.open(p) as im:
                canvas, meta = prepare_pi3_letterbox_image(im, tw, th)
                tensors.append(to_t(canvas))
                meta_list.append(meta)
        imgs = torch.stack(tensors, dim=0).unsqueeze(0).to(device)
        dtype = torch.float16
        with torch.no_grad():
            if device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=dtype):
                    out = model(imgs)
            else:
                out = model(imgs)

        c2w = out["camera_poses"][0].detach().float().cpu().numpy()
        poses: PoseMap = {}
        intrinsics_by_image: dict[str, dict[str, Any]] = {}
        local_pts_np = (
            out["local_points"][0].detach().float().cpu().numpy()
            if (isinstance(out, Mapping) and out.get("local_points") is not None)
            else None
        )
        for idx, (p, mat, meta) in enumerate(zip(paths, c2w, meta_list)):
            r_c2w = np.asarray(mat[:3, :3], dtype=np.float64)
            t_c2w = np.asarray(mat[:3, 3], dtype=np.float64)
            r_w2c = r_c2w.T
            t_w2c = -(r_w2c @ t_c2w)
            poses[p.name] = (r_w2c, t_w2c)

            ow, oh = int(meta["orig_w"]), int(meta["orig_h"])
            fl_est = 1.1 * float(max(ow, oh))
            if local_pts_np is not None and local_pts_np.ndim == 4:
                pl, pt = int(meta["pad_left"]), int(meta["pad_top"])
                rw, rh = int(meta["resized_w"]), int(meta["resized_h"])
                lp = local_pts_np[idx, pt : pt + rh, pl : pl + rw]
                if lp.shape[0] > 0 and lp.shape[1] > 0:
                    xs, ys = np.meshgrid(
                        np.arange(lp.shape[1], dtype=np.float64) - (lp.shape[1] * 0.5),
                        np.arange(lp.shape[0], dtype=np.float64) - (lp.shape[0] * 0.5),
                    )
                    z = lp[..., 2].astype(np.float64)
                    x = lp[..., 0].astype(np.float64)
                    y = lp[..., 1].astype(np.float64)
                    m_x = np.isfinite(z) & (z > 1e-3) & (np.abs(x) > 0.05 * z)
                    m_y = np.isfinite(z) & (z > 1e-3) & (np.abs(y) > 0.05 * z)
                    f_vals = []
                    if np.count_nonzero(m_x) >= 16:
                        fx_c = float(np.median(xs[m_x] * z[m_x] / x[m_x]))
                        if np.isfinite(fx_c) and fx_c > 10.0:
                            f_vals.append(fx_c / max(float(meta["scale_x"]), 1e-6))
                    if np.count_nonzero(m_y) >= 16:
                        fy_c = float(np.median(ys[m_y] * z[m_y] / y[m_y]))
                        if np.isfinite(fy_c) and fy_c > 10.0:
                            f_vals.append(fy_c / max(float(meta["scale_y"]), 1e-6))
                    if f_vals:
                        fl_est = float(np.median(f_vals))
            intrinsics_by_image[p.name] = {
                "w": ow,
                "h": oh,
                "fl_x": fl_est,
                "fl_y": fl_est,
                "cx": ow * 0.5,
                "cy": oh * 0.5,
            }

        pts_out = np.empty((0, 3), dtype=np.float32)
        cols_out = np.empty((0, 3), dtype=np.uint8)
        raw_valid = 0
        if extract_points and isinstance(out, Mapping) and out.get("points") is not None:
            pts_world = out["points"][0].detach().float().cpu().numpy()  # (N, H, W, 3)
            conf_arr = (
                out["conf"][0].detach().float().cpu().numpy().squeeze(-1)
                if out.get("conf") is not None
                else None
            )
            rgb_imgs = (
                (imgs[0].detach().float().cpu().numpy().transpose(0, 2, 3, 1) * 255.0)
                .clip(0.0, 255.0)
                .astype(np.uint8)
            )
            n_v, hh, ww = pts_world.shape[:3]
            valid_masks: list[np.ndarray] = []
            conf_vals_sample: list[np.ndarray] = []
            for i, meta in enumerate(meta_list[:n_v]):
                pl, pt = int(meta["pad_left"]), int(meta["pad_top"])
                rw, rh = int(meta["resized_w"]), int(meta["resized_h"])
                vm = np.zeros((hh, ww), dtype=bool)
                vm[pt : min(hh, pt + rh), pl : min(ww, pl + rw)] = True
                vm &= np.isfinite(pts_world[i]).all(axis=-1)
                valid_masks.append(vm)
                if conf_arr is not None:
                    cv = conf_arr[i][vm]
                    if cv.size > 0:
                        stride = max(1, cv.size // 8192)
                        conf_vals_sample.append(cv[::stride])
            conf_th = -np.inf
            if conf_vals_sample:
                all_c = np.concatenate(conf_vals_sample)
                fin_c = all_c[np.isfinite(all_c)]
                if fin_c.size > 0:
                    conf_th = float(np.percentile(fin_c, conf_thresh_percentile))

            sel_pts: list[np.ndarray] = []
            sel_cols: list[np.ndarray] = []
            counts = []
            for i in range(n_v):
                vm = valid_masks[i]
                if conf_arr is not None:
                    vm = vm & np.isfinite(conf_arr[i]) & (conf_arr[i] >= conf_th)
                valid_masks[i] = vm
                counts.append(int(np.count_nonzero(vm)))
            raw_valid = int(sum(counts))
            if raw_valid > 0:
                rng = np.random.default_rng(42)
                for i, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    flat_idx = np.flatnonzero(valid_masks[i])
                    if max_window_points > 0 and raw_valid > max_window_points:
                        quota = max(1, int(round(max_window_points * (cnt / float(raw_valid)))))
                        if flat_idx.size > quota:
                            pick = np.sort(rng.choice(flat_idx.size, size=quota, replace=False))
                            flat_idx = flat_idx[pick]
                    sel_pts.append(pts_world[i].reshape(-1, 3)[flat_idx].astype(np.float32, copy=False))
                    sel_cols.append(rgb_imgs[i].reshape(-1, 3)[flat_idx])
                if sel_pts:
                    pts_out = np.concatenate(sel_pts, axis=0)
                    cols_out = np.concatenate(sel_cols, axis=0)

        del imgs, out
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "poses": poses,
            "intrinsics": intrinsics_by_image,
            "points3d": pts_out,
            "colors_rgb": cols_out,
            "raw_valid": raw_valid,
            "preprocess_meta": meta_list,
        }

    def _run_window(self, model: Any, paths: list[Path], device: str) -> PoseMap:
        return self._run_window_full(model, paths, device, extract_points=False)["poses"]

    def reconstruct_cluster(
        self,
        image_paths: list[Path],
        work_dir: Path,
        *,
        device: str = "cuda",
        max_window_views: int | None = None,
        window_overlap: int | None = None,
        export_artifacts: bool = True,
        max_points: int = 60_000,
        binary_ply: bool = True,
        sampling_method: str = "voxel",
        export_3dgs: bool = True,
    ) -> FeedForwardClusterResult:
        if not self.is_available():
            return FeedForwardClusterResult(
                backend=self.name, status="skipped", error=self.unavailable_reason()
            )
        import torch

        from spatial_imc.diagnostics.fold import align_poses_to_reference_sim3, apply_sim3_to_w2c_poses

        win_views = int(max_window_views) if max_window_views is not None else self.max_window_views
        win_ov = int(window_overlap) if window_overlap is not None else self.window_overlap
        t0 = time.perf_counter()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            model = self._ensure_model(device)
            n = len(image_paths)
            merged_intr: dict[str, dict[str, Any]] = {}
            all_pts: list[np.ndarray] = []
            all_cols: list[np.ndarray] = []
            raw_total = 0
            if n <= win_views:
                wout = self._run_window_full(
                    model,
                    image_paths,
                    device,
                    extract_points=export_artifacts,
                    max_window_points=max(max_points * 2, 120_000),
                )
                poses = wout["poses"]
                merged_intr.update(wout["intrinsics"])
                if len(wout["points3d"]) > 0:
                    all_pts.append(wout["points3d"])
                    all_cols.append(wout["colors_rgb"])
                raw_total = int(wout["raw_valid"])
                n_win = 1
            else:
                step = max(1, win_views - win_ov)
                merged: PoseMap = {}
                n_win = 0
                per_win_cap = max(20_000, int((max_points * 2) / max(1, math.ceil(n / float(step)))))
                for start in range(0, n, step):
                    end = min(n, start + win_views)
                    win_paths = image_paths[start:end]
                    if len(win_paths) < 2:
                        break
                    wout = self._run_window_full(
                        model,
                        win_paths,
                        device,
                        extract_points=export_artifacts,
                        max_window_points=per_win_cap,
                    )
                    w_poses = wout["poses"]
                    w_pts = wout["points3d"]
                    w_cols = wout["colors_rgb"]
                    raw_total += int(wout["raw_valid"])
                    for k, v in wout["intrinsics"].items():
                        merged_intr.setdefault(k, v)
                    n_win += 1
                    if not merged:
                        merged.update(w_poses)
                        if len(w_pts) > 0:
                            all_pts.append(w_pts)
                            all_cols.append(w_cols)
                    else:
                        sim3 = align_poses_to_reference_sim3(w_poses, merged)
                        if sim3 and sim3.get("ok"):
                            s_val = float(sim3["scale"])
                            r_mat = np.asarray(sim3["rotation"], dtype=np.float64)
                            t_vec = np.asarray(sim3["translation"], dtype=np.float64)
                            aligned = apply_sim3_to_w2c_poses(w_poses, s_val, r_mat, t_vec)
                            for k, v in aligned.items():
                                merged.setdefault(k, v)
                            if len(w_pts) > 0:
                                pts_tr = (s_val * (w_pts.astype(np.float64) @ r_mat.T) + t_vec[None, :]).astype(
                                    np.float32
                                )
                                all_pts.append(pts_tr)
                                all_cols.append(w_cols)
                        else:
                            for k, v in w_poses.items():
                                merged.setdefault(k, v)
                            if len(w_pts) > 0:
                                all_pts.append(w_pts)
                                all_cols.append(w_cols)
                    if end >= n:
                        break
                poses = merged

            pts_cat = np.concatenate(all_pts, axis=0) if all_pts else np.empty((0, 3), dtype=np.float32)
            cols_cat = np.concatenate(all_cols, axis=0) if all_cols else np.empty((0, 3), dtype=np.uint8)
            elapsed_s = round(time.perf_counter() - t0, 3)
            peak_gb = (
                round(float(torch.cuda.max_memory_allocated()) / (1024.0**3), 3)
                if (device.startswith("cuda") and torch.cuda.is_available())
                else 0.0
            )
            art: dict[str, Any] = {}
            if export_artifacts and work_dir is not None:
                art = export_feedforward_cluster_artifacts(
                    out_dir=Path(work_dir),
                    backend_name=self.name,
                    image_paths=image_paths,
                    poses_w2c=poses,
                    intrinsics_by_image=merged_intr,
                    points3d=pts_cat,
                    colors_rgb=cols_cat,
                    raw_valid_points3d=raw_total,
                    max_points=max_points,
                    binary_ply=binary_ply,
                    sampling_method=sampling_method,
                    export_3dgs=export_3dgs,
                    elapsed_seconds=elapsed_s,
                    peak_vram_gb=peak_gb,
                    status="ok",
                )
            return FeedForwardClusterResult(
                backend=self.name,
                poses_w2c=poses,
                elapsed_seconds=elapsed_s,
                peak_vram_gb=peak_gb,
                status="ok",
                n_windows=n_win,
                intrinsics_by_image=merged_intr,
                points3d=pts_cat if len(pts_cat) > 0 else None,
                colors_rgb=cols_cat if len(cols_cat) > 0 else None,
                raw_valid_points3d=int(art.get("raw_valid_points3d", raw_total)),
                exported_points3d=int(art.get("exported_points3d", len(pts_cat))),
                ply_path=art.get("ply_path"),
                cameras_path=art.get("cameras_path"),
                transforms_path=art.get("transforms_path"),
                pointcloud_path=art.get("pointcloud_path"),
                colmap_txt_dir=art.get("colmap_txt_dir"),
            )
        except Exception as exc:
            status = "oom" if "out of memory" in str(exc).lower() else "error"
            return FeedForwardClusterResult(
                backend=self.name,
                elapsed_seconds=round(time.perf_counter() - t0, 3),
                status=status,
                error=f"{type(exc).__name__}: {str(exc)[:180]}",
            )


class VGGTBackend(FeedForwardBackend):
    """VGGT-1B (CVPR 2025) feed-forward backend with Sim(3) window chunking.

    Cleanly returns ``status='skipped'`` with an explicit reason when ``torch``,
    ``vggt`` source/package, or local/configured weights are unavailable.
    """

    name = "VGGT"

    def __init__(
        self,
        *,
        vggt_src_path: Path | None = None,
        vggt_ckpt_path: Path | None = None,
        model_id: str = "facebook/VGGT-1B",
        allow_hf_download: bool = False,
        max_window_views: int = 48,
        window_overlap: int = 6,
    ) -> None:
        s = get_settings()
        self.vggt_src_path = vggt_src_path or s.vggt_src_path
        self.vggt_ckpt_path = vggt_ckpt_path or s.vggt_ckpt_path
        self.model_id = model_id
        self.allow_hf_download = bool(allow_hf_download)
        self.max_window_views = int(max_window_views)
        self.window_overlap = int(window_overlap)
        self._model: Any = None
        self._device: str | None = None

    def is_available(self) -> bool:
        if importlib.util.find_spec("torch") is None:
            return False
        has_src = importlib.util.find_spec("vggt") is not None or bool(
            self.vggt_src_path and Path(self.vggt_src_path).is_dir()
        )
        if not has_src:
            return False
        has_ckpt = bool(self.vggt_ckpt_path and Path(self.vggt_ckpt_path).is_file())
        return has_ckpt or self.allow_hf_download

    def unavailable_reason(self) -> str | None:
        if importlib.util.find_spec("torch") is None:
            return "torch not installed"
        has_src = importlib.util.find_spec("vggt") is not None or bool(
            self.vggt_src_path and Path(self.vggt_src_path).is_dir()
        )
        if not has_src:
            return "vggt package not installed and SPATIAL_IMC_VGGT_SRC_PATH not configured"
        if not (self.vggt_ckpt_path and Path(self.vggt_ckpt_path).is_file()) and not self.allow_hf_download:
            return "SPATIAL_IMC_VGGT_CKPT_PATH weight file missing (set allow_hf_download=True to fetch facebook/VGGT-1B)"
        return None

    def _ensure_model(self, device: str) -> Any:
        if self._model is not None and self._device == device:
            return self._model
        import sys

        import torch

        if self.vggt_src_path and str(self.vggt_src_path) not in sys.path:
            sys.path.insert(0, str(self.vggt_src_path))
        from vggt.models.vggt import VGGT

        state = None
        if self.vggt_ckpt_path and Path(self.vggt_ckpt_path).is_file():
            model = VGGT().eval()
            try:
                state = torch.load(str(self.vggt_ckpt_path), map_location="cpu", weights_only=True, mmap=True)
                model.load_state_dict(state, assign=True)
            except TypeError:
                state = torch.load(str(self.vggt_ckpt_path), map_location="cpu", weights_only=True)
                model.load_state_dict(state)
        else:
            model = VGGT.from_pretrained(self.model_id).eval()
        self._model = model.to(device)
        if state is not None:
            del state
        self._device = device
        return self._model

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            self._device = None
            try:
                import gc
                import torch

                torch.cuda.empty_cache()
                gc.collect()
            except Exception:
                pass

    def _run_window_full(
        self,
        model: Any,
        paths: list[Path],
        device: str,
        *,
        extract_points: bool = True,
        conf_thresh_percentile: float = 20.0,
        max_window_points: int = 120_000,
    ) -> dict[str, Any]:
        from PIL import Image
        import torch
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        if not paths:
            return {
                "poses": {},
                "intrinsics": {},
                "points3d": np.empty((0, 3), dtype=np.float32),
                "colors_rgb": np.empty((0, 3), dtype=np.uint8),
                "raw_valid": 0,
            }
        images = load_and_preprocess_images([str(p) for p in paths]).to(device)
        dtype = (
            torch.bfloat16
            if (device.startswith("cuda") and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        pts_t = None
        pts_conf_t = None
        depth_t = None
        depth_conf_t = None
        with torch.no_grad():
            if device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=dtype):
                    agg, patch_start_idx = model.aggregator(images[None])
                pose_enc = model.camera_head(agg)[-1]
            else:
                agg, patch_start_idx = model.aggregator(images[None])
                pose_enc = model.camera_head(agg)[-1]

            if extract_points:
                if getattr(model, "point_head", None) is not None:
                    pts_t, pts_conf_t = model.point_head(
                        agg, images=images[None], patch_start_idx=patch_start_idx
                    )
                elif getattr(model, "depth_head", None) is not None:
                    depth_t, depth_conf_t = model.depth_head(
                        agg, images=images[None], patch_start_idx=patch_start_idx
                    )

        img_h, img_w = int(images.shape[-2]), int(images.shape[-1])
        extrinsics, intrinsics = pose_encoding_to_extri_intri(
            pose_enc, (img_h, img_w), build_intrinsics=True
        )
        ext_np = extrinsics[0].detach().float().cpu().numpy()  # (N, 3, 4) w2c OpenCV
        int_np = intrinsics[0].detach().float().cpu().numpy() if intrinsics is not None else None
        poses: PoseMap = {}
        intrinsics_by_image: dict[str, dict[str, Any]] = {}
        for idx, (p, mat) in enumerate(zip(paths, ext_np)):
            poses[p.name] = (
                np.asarray(mat[:3, :3], dtype=np.float64),
                np.asarray(mat[:3, 3], dtype=np.float64),
            )
            ow, oh = img_w, img_h
            try:
                with Image.open(p) as im:
                    ow, oh = im.size
            except Exception:
                pass
            if int_np is not None:
                sx = float(ow) / float(max(1, img_w))
                sy = float(oh) / float(max(1, img_h))
                k = int_np[idx]
                intrinsics_by_image[p.name] = {
                    "w": ow,
                    "h": oh,
                    "fl_x": float(k[0, 0]) * sx,
                    "fl_y": float(k[1, 1]) * sy,
                    "cx": float(k[0, 2]) * sx,
                    "cy": float(k[1, 2]) * sy,
                }
            else:
                intrinsics_by_image[p.name] = {
                    "w": ow,
                    "h": oh,
                    "fl_x": 1.1 * float(max(ow, oh)),
                    "fl_y": 1.1 * float(max(ow, oh)),
                    "cx": ow * 0.5,
                    "cy": oh * 0.5,
                }

        pts_out = np.empty((0, 3), dtype=np.float32)
        cols_out = np.empty((0, 3), dtype=np.uint8)
        raw_valid = 0
        if extract_points:
            rgb_imgs = (
                (images.detach().float().cpu().numpy().transpose(0, 2, 3, 1) * 255.0)
                .clip(0.0, 255.0)
                .astype(np.uint8)
            )
            if pts_t is not None:
                pts_world = pts_t[0].detach().float().cpu().numpy()  # (N, H, W, 3)
                conf_arr = (
                    pts_conf_t[0].detach().float().cpu().numpy()
                    if pts_conf_t is not None
                    else None
                )
                if conf_arr is not None and conf_arr.ndim == 4:
                    conf_arr = conf_arr.squeeze(-1)
                valid_all = np.isfinite(pts_world).all(axis=-1)
                if conf_arr is not None:
                    fin_c = conf_arr[valid_all & np.isfinite(conf_arr)]
                    if fin_c.size > 0:
                        stride = max(1, fin_c.size // 65536)
                        c_th = float(np.percentile(fin_c[::stride], conf_thresh_percentile))
                        valid_all &= np.isfinite(conf_arr) & (conf_arr >= c_th)
                flat_idx = np.flatnonzero(valid_all)
                raw_valid = int(flat_idx.size)
                if raw_valid > 0:
                    if max_window_points > 0 and raw_valid > max_window_points:
                        rng = np.random.default_rng(42)
                        pick = np.sort(rng.choice(raw_valid, size=max_window_points, replace=False))
                        flat_idx = flat_idx[pick]
                    pts_out = pts_world.reshape(-1, 3)[flat_idx].astype(np.float32, copy=False)
                    cols_out = rgb_imgs.reshape(-1, 3)[flat_idx]
            elif depth_t is not None and int_np is not None:
                from spatial_imc.foundation.da3_reconstructor import unproject_depth_to_world_points_with_normals

                depths_np = depth_t[0].detach().float().cpu().numpy()
                if depths_np.ndim == 4:
                    depths_np = depths_np.squeeze(-1)
                dconf_np = (
                    depth_conf_t[0].detach().float().cpu().numpy()
                    if depth_conf_t is not None
                    else None
                )
                if dconf_np is not None and dconf_np.ndim == 4:
                    dconf_np = dconf_np.squeeze(-1)
                ext4 = np.zeros((len(paths), 4, 4), dtype=np.float32)
                ext4[:, 3, 3] = 1.0
                ext4[:, :3, :4] = ext_np
                pts_u, cols_u, _, raw_valid = unproject_depth_to_world_points_with_normals(
                    depths=depths_np,
                    intrinsics=int_np,
                    extrinsics_w2c=ext4,
                    images_rgb=rgb_imgs,
                    conf=dconf_np,
                    conf_thresh_percentile=conf_thresh_percentile,
                    max_points=max_window_points,
                    sampling_method="random",
                    normal_mode="view_ray",
                    return_raw_count=True,
                )
                pts_out = pts_u.astype(np.float32, copy=False)
                cols_out = cols_u

        del images, agg, pose_enc, extrinsics, intrinsics, pts_t, pts_conf_t, depth_t, depth_conf_t
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "poses": poses,
            "intrinsics": intrinsics_by_image,
            "points3d": pts_out,
            "colors_rgb": cols_out,
            "raw_valid": raw_valid,
        }

    def _run_window(self, model: Any, paths: list[Path], device: str) -> PoseMap:
        return self._run_window_full(model, paths, device, extract_points=False)["poses"]

    def reconstruct_cluster(
        self,
        image_paths: list[Path],
        work_dir: Path,
        *,
        device: str = "cuda",
        max_window_views: int | None = None,
        window_overlap: int | None = None,
        export_artifacts: bool = True,
        max_points: int = 60_000,
        binary_ply: bool = True,
        sampling_method: str = "voxel",
        export_3dgs: bool = True,
    ) -> FeedForwardClusterResult:
        if not self.is_available():
            return FeedForwardClusterResult(
                backend=self.name, status="skipped", error=self.unavailable_reason()
            )
        import torch

        from spatial_imc.diagnostics.fold import align_poses_to_reference_sim3, apply_sim3_to_w2c_poses

        win_views = int(max_window_views) if max_window_views is not None else self.max_window_views
        win_ov = int(window_overlap) if window_overlap is not None else self.window_overlap
        t0 = time.perf_counter()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            model = self._ensure_model(device)
            n = len(image_paths)
            merged_intr: dict[str, dict[str, Any]] = {}
            all_pts: list[np.ndarray] = []
            all_cols: list[np.ndarray] = []
            raw_total = 0
            if n <= win_views:
                wout = self._run_window_full(
                    model,
                    image_paths,
                    device,
                    extract_points=export_artifacts,
                    max_window_points=max(max_points * 2, 120_000),
                )
                poses = wout["poses"]
                merged_intr.update(wout["intrinsics"])
                if len(wout["points3d"]) > 0:
                    all_pts.append(wout["points3d"])
                    all_cols.append(wout["colors_rgb"])
                raw_total = int(wout["raw_valid"])
                n_win = 1
            else:
                step = max(1, win_views - win_ov)
                merged: PoseMap = {}
                n_win = 0
                per_win_cap = max(20_000, int((max_points * 2) / max(1, math.ceil(n / float(step)))))
                for start in range(0, n, step):
                    end = min(n, start + win_views)
                    win_paths = image_paths[start:end]
                    if len(win_paths) < 2:
                        break
                    wout = self._run_window_full(
                        model,
                        win_paths,
                        device,
                        extract_points=export_artifacts,
                        max_window_points=per_win_cap,
                    )
                    w_poses = wout["poses"]
                    w_pts = wout["points3d"]
                    w_cols = wout["colors_rgb"]
                    raw_total += int(wout["raw_valid"])
                    for k, v in wout["intrinsics"].items():
                        merged_intr.setdefault(k, v)
                    n_win += 1
                    if not merged:
                        merged.update(w_poses)
                        if len(w_pts) > 0:
                            all_pts.append(w_pts)
                            all_cols.append(w_cols)
                    else:
                        sim3 = align_poses_to_reference_sim3(w_poses, merged)
                        if sim3 and sim3.get("ok"):
                            s_val = float(sim3["scale"])
                            r_mat = np.asarray(sim3["rotation"], dtype=np.float64)
                            t_vec = np.asarray(sim3["translation"], dtype=np.float64)
                            aligned = apply_sim3_to_w2c_poses(w_poses, s_val, r_mat, t_vec)
                            for k, v in aligned.items():
                                merged.setdefault(k, v)
                            if len(w_pts) > 0:
                                pts_tr = (s_val * (w_pts.astype(np.float64) @ r_mat.T) + t_vec[None, :]).astype(
                                    np.float32
                                )
                                all_pts.append(pts_tr)
                                all_cols.append(w_cols)
                        else:
                            for k, v in w_poses.items():
                                merged.setdefault(k, v)
                            if len(w_pts) > 0:
                                all_pts.append(w_pts)
                                all_cols.append(w_cols)
                    if end >= n:
                        break
                poses = merged

            pts_cat = np.concatenate(all_pts, axis=0) if all_pts else np.empty((0, 3), dtype=np.float32)
            cols_cat = np.concatenate(all_cols, axis=0) if all_cols else np.empty((0, 3), dtype=np.uint8)
            elapsed_s = round(time.perf_counter() - t0, 3)
            peak_gb = (
                round(float(torch.cuda.max_memory_allocated()) / (1024.0**3), 3)
                if (device.startswith("cuda") and torch.cuda.is_available())
                else 0.0
            )
            art: dict[str, Any] = {}
            if export_artifacts and work_dir is not None:
                art = export_feedforward_cluster_artifacts(
                    out_dir=Path(work_dir),
                    backend_name=self.name,
                    image_paths=image_paths,
                    poses_w2c=poses,
                    intrinsics_by_image=merged_intr,
                    points3d=pts_cat,
                    colors_rgb=cols_cat,
                    raw_valid_points3d=raw_total,
                    max_points=max_points,
                    binary_ply=binary_ply,
                    sampling_method=sampling_method,
                    export_3dgs=export_3dgs,
                    elapsed_seconds=elapsed_s,
                    peak_vram_gb=peak_gb,
                    status="ok",
                )
            return FeedForwardClusterResult(
                backend=self.name,
                poses_w2c=poses,
                elapsed_seconds=elapsed_s,
                peak_vram_gb=peak_gb,
                status="ok",
                n_windows=n_win,
                intrinsics_by_image=merged_intr,
                points3d=pts_cat if len(pts_cat) > 0 else None,
                colors_rgb=cols_cat if len(cols_cat) > 0 else None,
                raw_valid_points3d=int(art.get("raw_valid_points3d", raw_total)),
                exported_points3d=int(art.get("exported_points3d", len(pts_cat))),
                ply_path=art.get("ply_path"),
                cameras_path=art.get("cameras_path"),
                transforms_path=art.get("transforms_path"),
                pointcloud_path=art.get("pointcloud_path"),
                colmap_txt_dir=art.get("colmap_txt_dir"),
            )
        except Exception as exc:
            status = "oom" if "out of memory" in str(exc).lower() else "error"
            return FeedForwardClusterResult(
                backend=self.name,
                elapsed_seconds=round(time.perf_counter() - t0, 3),
                status=status,
                error=f"{type(exc).__name__}: {str(exc)[:180]}",
            )


def list_feedforward_backends(**kwargs: Any) -> dict[str, FeedForwardBackend]:
    """Instantiate all registered feed-forward backends (DA3, Pi3, optional VGGT)."""
    return {
        "DA3": DA3Backend(
            model_id=kwargs.get("da3_model_id", "depth-anything/DA3-BASE"),
            process_res=int(kwargs.get("da3_process_res", 504)),
            da3_src_path=kwargs.get("da3_src_path"),
        ),
        "Pi3": Pi3Backend(
            pi3_src_path=kwargs.get("pi3_src_path"),
            pi3_ckpt_path=kwargs.get("pi3_ckpt_path"),
            pixel_limit=int(kwargs.get("pi3_pixel_limit", 255_000)),
            max_window_views=int(kwargs.get("pi3_max_window_views", 64)),
            window_overlap=int(kwargs.get("pi3_window_overlap", 8)),
        ),
        "VGGT": VGGTBackend(
            vggt_src_path=kwargs.get("vggt_src_path"),
            vggt_ckpt_path=kwargs.get("vggt_ckpt_path"),
            allow_hf_download=bool(kwargs.get("vggt_allow_hf_download", False)),
        ),
    }


def refine_poses_with_ba(
    init_poses_w2c: PoseMap,
    database_path: Path,
    image_dir: Path,
    work_dir: Path,
    *,
    min_triangulated_points: int = 100,
    max_ba_iterations: int = 50,
) -> dict[str, Any]:
    """Optional BA refinement initialized from feed-forward (e.g., Pi3) camera poses.

    Populates a ``pycolmap.Reconstruction`` from ``database_path`` cameras + ``init_poses_w2c``,
    triangulates 3D tracks from verified 2D matches, and runs single-threaded bundle adjustment.
    Falls back cleanly to ``init_poses_w2c`` if triangulation yields fewer than
    ``min_triangulated_points`` 3D points.
    """
    t0 = time.perf_counter()
    if len(init_poses_w2c) < 3 or not database_path.is_file():
        return {
            "poses_w2c": dict(init_poses_w2c),
            "refined": False,
            "num_points3d": 0,
            "median_reproj_px": 99.0,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "reason": "insufficient_init_views_or_missing_db",
        }
    try:
        from contextlib import closing
        import sqlite3

        import pycolmap

        rec = pycolmap.Reconstruction()
        with closing(sqlite3.connect(str(database_path))) as con:
            cams = con.execute(
                "SELECT camera_id, model, width, height, params, prior_focal_length FROM cameras"
            ).fetchall()
            imgs = con.execute("SELECT image_id, name, camera_id FROM images").fetchall()
        cam_by_id = {int(r[0]): r for r in cams}
        added_cams: set[int] = set()
        n_reg = 0
        for iid, name, cid in imgs:
            name_s = str(name)
            if name_s not in init_poses_w2c:
                continue
            cid_i = int(cid)
            iid_i = int(iid)
            if cid_i not in added_cams:
                _, model_id, w, h, p_blob, prior = cam_by_id[cid_i]
                params = np.frombuffer(p_blob, dtype=np.float64)
                cam = pycolmap.Camera(
                    camera_id=cid_i,
                    model=pycolmap.CameraModelId(int(model_id)),
                    width=int(w),
                    height=int(h),
                    params=params,
                    has_prior_focal_length=bool(prior),
                )
                rec.add_camera(cam)
                if hasattr(pycolmap, "Rig") and hasattr(rec, "add_rig"):
                    rig = pycolmap.Rig()
                    rig.rig_id = cid_i
                    rig.add_ref_sensor(
                        pycolmap.sensor_t(type=pycolmap.SensorType.CAMERA, id=cid_i)
                    )
                    rec.add_rig(rig)
                added_cams.add(cid_i)
            r_mat, t_vec = init_poses_w2c[name_s]
            pose = pycolmap.Rigid3d(
                pycolmap.Rotation3d(np.asarray(r_mat, dtype=np.float64)),
                np.asarray(t_vec, dtype=np.float64),
            )
            im_obj = pycolmap.Image(image_id=iid_i, name=name_s, camera_id=cid_i)
            if hasattr(pycolmap, "Frame") and hasattr(rec, "add_frame"):
                frame = pycolmap.Frame()
                frame.frame_id = iid_i
                frame.rig_id = cid_i
                frame.rig_from_world = pose
                frame.add_data_id(
                    pycolmap.data_t(
                        sensor_id=pycolmap.sensor_t(
                            type=pycolmap.SensorType.CAMERA, id=cid_i
                        ),
                        id=iid_i,
                    )
                )
                rec.add_frame(frame)
                im_obj.frame_id = iid_i
                rec.add_image(im_obj)
                rec.register_frame(iid_i)
            else:
                if hasattr(im_obj, "cam_from_world"):
                    im_obj.cam_from_world = pose
                rec.add_image(im_obj)
                if hasattr(rec, "register_image"):
                    rec.register_image(iid_i)
            n_reg += 1

        if n_reg < 3:
            return {
                "poses_w2c": dict(init_poses_w2c),
                "refined": False,
                "num_points3d": 0,
                "median_reproj_px": 99.0,
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "reason": "fewer_than_3_matched_db_images",
            }

        out_dir = work_dir / "ba_refine_out"
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        pipe_opts = pycolmap.IncrementalPipelineOptions()
        pipe_opts.num_threads = 1
        tri_rec = pycolmap.triangulate_points(
            rec, str(database_path), str(image_dir), str(out_dir), clear_points=True, options=pipe_opts
        )
        n_pts = int(tri_rec.num_points3D())
        if n_pts < int(min_triangulated_points):
            shutil.rmtree(out_dir, ignore_errors=True)
            return {
                "poses_w2c": dict(init_poses_w2c),
                "refined": False,
                "num_points3d": n_pts,
                "median_reproj_px": 99.0,
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "reason": f"triangulated_pts_{n_pts}_below_{min_triangulated_points}",
            }

        ba_opts = pycolmap.BundleAdjustmentOptions()
        ba_opts.solver_options.max_num_iterations = int(max_ba_iterations)
        ba_opts.solver_options.num_threads = 1
        pycolmap.bundle_adjustment(tri_rec, ba_opts)

        errs = [float(p.error) for p in tri_rec.points3D.values() if p.error >= 0]
        med_err = float(np.median(errs)) if errs else 99.0
        refined_poses: PoseMap = dict(init_poses_w2c)
        for im in tri_rec.images.values():
            if not im.has_pose:
                continue
            cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
            refined_poses[im.name] = (
                np.asarray(cfw.rotation.matrix(), dtype=np.float64),
                np.asarray(cfw.translation, dtype=np.float64),
            )
        shutil.rmtree(out_dir, ignore_errors=True)
        return {
            "poses_w2c": refined_poses,
            "refined": True,
            "num_points3d": int(tri_rec.num_points3D()),
            "median_reproj_px": round(med_err, 4),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "reason": "ok",
        }
    except Exception as exc:
        return {
            "poses_w2c": dict(init_poses_w2c),
            "refined": False,
            "num_points3d": 0,
            "median_reproj_px": 99.0,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "reason": f"{type(exc).__name__}: {str(exc)[:140]}",
        }
