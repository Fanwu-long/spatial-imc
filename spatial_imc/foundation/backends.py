"""Unified feed-forward 3D foundation model backend interface (DA3, Pi3, optional VGGT) + BA refinement.

All heavy ML/SfM imports (``torch``, ``pycolmap``, ``pi3``, ``depth_anything_3``, ``vggt``)
remain strictly lazy inside methods to preserve the repository's lightweight import contract.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np

from spatial_imc.config import get_settings

PoseMap = dict[str, tuple[np.ndarray, np.ndarray]]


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

    def _run_window(self, model: Any, paths: list[Path], device: str) -> PoseMap:
        import math
        from PIL import Image
        import torch
        from torchvision import transforms

        if not paths:
            return {}
        with Image.open(paths[0]) as im0:
            w0, h0 = im0.size
        scale = math.sqrt(float(self.pixel_limit) / float(max(1, w0 * h0)))
        wt, ht = w0 * scale, h0 * scale
        k, m = round(wt / 14.0), round(ht / 14.0)
        while (k * 14) * (m * 14) > self.pixel_limit and (k > 1 or m > 1):
            if k / max(1, m) > wt / max(1e-6, ht):
                k -= 1
            else:
                m -= 1
        tw, th = max(1, k) * 14, max(1, m) * 14
        to_t = transforms.ToTensor()
        tensors = []
        for p in paths:
            with Image.open(p) as im:
                rgb = im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
                tensors.append(to_t(rgb))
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
        for p, mat in zip(paths, c2w):
            r_c2w = np.asarray(mat[:3, :3], dtype=np.float64)
            t_c2w = np.asarray(mat[:3, 3], dtype=np.float64)
            r_w2c = r_c2w.T
            t_w2c = -(r_w2c @ t_c2w)
            poses[p.name] = (r_w2c, t_w2c)
        del imgs, out
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return poses

    def reconstruct_cluster(
        self,
        image_paths: list[Path],
        work_dir: Path,
        *,
        device: str = "cuda",
        max_window_views: int | None = None,
        window_overlap: int | None = None,
    ) -> FeedForwardClusterResult:
        del work_dir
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
            if n <= win_views:
                poses = self._run_window(model, image_paths, device)
                n_win = 1
            else:
                step = max(1, win_views - win_ov)
                merged: PoseMap = {}
                n_win = 0
                for start in range(0, n, step):
                    end = min(n, start + win_views)
                    win_paths = image_paths[start:end]
                    if len(win_paths) < 2:
                        break
                    w_poses = self._run_window(model, win_paths, device)
                    n_win += 1
                    if not merged:
                        merged.update(w_poses)
                    else:
                        sim3 = align_poses_to_reference_sim3(w_poses, merged)
                        if sim3 and sim3.get("ok"):
                            s_val = float(sim3["scale"])
                            r_mat = sim3["rotation"]
                            t_vec = sim3["translation"]
                            aligned = apply_sim3_to_w2c_poses(w_poses, s_val, r_mat, t_vec)
                            for k, v in aligned.items():
                                merged.setdefault(k, v)
                        else:
                            for k, v in w_poses.items():
                                merged.setdefault(k, v)
                    if end >= n:
                        break
                poses = merged
            peak_gb = (
                float(torch.cuda.max_memory_allocated()) / (1024.0**3)
                if (device.startswith("cuda") and torch.cuda.is_available())
                else 0.0
            )
            return FeedForwardClusterResult(
                backend=self.name,
                poses_w2c=poses,
                elapsed_seconds=round(time.perf_counter() - t0, 3),
                peak_vram_gb=round(peak_gb, 3),
                status="ok",
                n_windows=n_win,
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

    def _run_window(self, model: Any, paths: list[Path], device: str) -> PoseMap:
        import torch
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        if not paths:
            return {}
        images = load_and_preprocess_images([str(p) for p in paths]).to(device)
        dtype = (
            torch.bfloat16
            if (device.startswith("cuda") and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        with torch.no_grad():
            if device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=dtype):
                    agg, _ = model.aggregator(images[None])
                pose_enc = model.camera_head(agg)[-1]
            else:
                agg, _ = model.aggregator(images[None])
                pose_enc = model.camera_head(agg)[-1]
        extrinsics, _ = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:], build_intrinsics=False)
        ext_np = extrinsics[0].detach().float().cpu().numpy()  # (N, 3, 4) w2c OpenCV
        poses: PoseMap = {}
        for p, mat in zip(paths, ext_np):
            poses[p.name] = (
                np.asarray(mat[:3, :3], dtype=np.float64),
                np.asarray(mat[:3, 3], dtype=np.float64),
            )
        del images, agg, pose_enc, extrinsics
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return poses

    def reconstruct_cluster(
        self,
        image_paths: list[Path],
        work_dir: Path,
        *,
        device: str = "cuda",
        max_window_views: int | None = None,
        window_overlap: int | None = None,
    ) -> FeedForwardClusterResult:
        del work_dir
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
            if n <= win_views:
                poses = self._run_window(model, image_paths, device)
                n_win = 1
            else:
                step = max(1, win_views - win_ov)
                merged: PoseMap = {}
                n_win = 0
                for start in range(0, n, step):
                    end = min(n, start + win_views)
                    win_paths = image_paths[start:end]
                    if len(win_paths) < 2:
                        break
                    w_poses = self._run_window(model, win_paths, device)
                    n_win += 1
                    if not merged:
                        merged.update(w_poses)
                    else:
                        sim3 = align_poses_to_reference_sim3(w_poses, merged)
                        if sim3 and sim3.get("ok"):
                            aligned = apply_sim3_to_w2c_poses(
                                w_poses, float(sim3["scale"]), sim3["rotation"], sim3["translation"]
                            )
                            for k, v in aligned.items():
                                merged.setdefault(k, v)
                        else:
                            for k, v in w_poses.items():
                                merged.setdefault(k, v)
                    if end >= n:
                        break
                poses = merged
            peak_gb = (
                float(torch.cuda.max_memory_allocated()) / (1024.0**3)
                if (device.startswith("cuda") and torch.cuda.is_available())
                else 0.0
            )
            return FeedForwardClusterResult(
                backend=self.name,
                poses_w2c=poses,
                elapsed_seconds=round(time.perf_counter() - t0, 3),
                peak_vram_gb=round(peak_gb, 3),
                status="ok",
                n_windows=n_win,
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
