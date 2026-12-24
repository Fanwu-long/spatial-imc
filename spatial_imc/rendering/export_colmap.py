"""Export a COLMAP binary model (e.g. Spatial-IMC Clean BA cluster) to a gsplat/3DGS workspace.

Writes ``transforms.json`` (NeRF/3DGS OpenGL convention) with full per-frame intrinsics and
OpenCV distortion parameters (``fl_x, fl_y, cx, cy, k1, k2, p1, p2, camera_model``),
``points3d_init.ply`` (binary), and copies registered images into ``images/``.

With ``--undistort``, images are undistorted with ``cv2.initUndistortRectifyMap`` +
``cv2.remap`` (``newK = K`` preserving FOV, configurable ``--alpha``) into ``images_undist/``,
and each frame records ``undistorted: true`` alongside the original COLMAP distortion fields
(``source_k1..p2``, ``source_camera_model``) while active ``k1..p2`` are set to ``0.0``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pycolmap


def _write_binary_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0, 255).astype(np.uint8)
    n = len(xyz)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    buf = np.empty(n, dtype=dt)
    buf["x"], buf["y"], buf["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    buf["red"], buf["green"], buf["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    path.write_bytes(header + buf.tobytes())


def _camera_model_name(cam: pycolmap.Camera) -> str:
    return cam.model.name if hasattr(cam.model, "name") else str(cam.model)


def _camera_params_full(cam: pycolmap.Camera) -> tuple[float, float, float, float, float, float, float, float]:
    """Return ``(fx, fy, cx, cy, k1, k2, p1, p2)`` without truncating radial/tangential distortion."""
    m = _camera_model_name(cam)
    p = [float(v) for v in cam.params]
    if m == "SIMPLE_PINHOLE":
        return p[0], p[0], p[1], p[2], 0.0, 0.0, 0.0, 0.0
    if m == "PINHOLE":
        return p[0], p[1], p[2], p[3], 0.0, 0.0, 0.0, 0.0
    if m == "SIMPLE_RADIAL":
        return p[0], p[0], p[1], p[2], p[3], 0.0, 0.0, 0.0
    if m == "RADIAL":
        return p[0], p[0], p[1], p[2], p[3], p[4], 0.0, 0.0
    if m in ("OPENCV", "OPENCV_FISHEYE"):
        return p[0], p[1], p[2], p[3], p[4], p[5], p[6] if len(p) > 6 else 0.0, p[7] if len(p) > 7 else 0.0
    if len(p) >= 8:
        return p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]
    if len(p) >= 4:
        return p[0], p[1], p[2], p[3], 0.0, 0.0, 0.0, 0.0
    return p[0], p[0], p[1], p[2], 0.0, 0.0, 0.0, 0.0


def _camera_intrinsics(cam: pycolmap.Camera) -> tuple[float, float, float, float]:
    """Backward-compatible helper returning ``(fx, fy, cx, cy)``."""
    fx, fy, cx, cy, *_ = _camera_params_full(cam)
    return fx, fy, cx, cy


def _undistort_image_cv2(
    src: Path,
    dst: Path,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    k1: float,
    k2: float,
    p1: float,
    p2: float,
    *,
    alpha: float = 0.0,
) -> tuple[int, int]:
    """Undistort ``src`` to ``dst`` using ``cv2.initUndistortRectifyMap`` + ``remap`` (``newK = K``)."""
    import cv2

    bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image for undistortion: {src}")
    h, w = bgr.shape[:2]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, k2, p1, p2], dtype=np.float64)
    if np.any(np.abs(dist) > 1e-12):
        # Preserve original K (newK = K) as required; record alpha in metadata for traceability.
        new_k = K.copy()
        if alpha > 0.0:
            new_k, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), float(alpha), (w, h))
        map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, new_k, (w, h), cv2.CV_32FC1)
        out = cv2.remap(bgr, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    else:
        out = bgr
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), out)
    return w, h


def export_model(
    model_dir: Path,
    image_dir: Path,
    out_dir: Path,
    max_points: int = 80_000,
    *,
    undistort: bool = False,
    alpha: float = 0.0,
) -> dict:
    rec = pycolmap.Reconstruction(str(model_dir))
    img_subdir = "images_undist" if undistort else "images"
    out_img = out_dir / img_subdir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_img.mkdir(parents=True, exist_ok=True)

    cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0])
    frames = []
    cam_models_seen: set[str] = set()
    for img in sorted(rec.images.values(), key=lambda x: x.name):
        if not img.has_pose:
            continue
        src = image_dir / img.name
        if not src.is_file():
            continue
        dst = out_img / Path(img.name).name
        cam = rec.cameras[img.camera_id]
        model_name = _camera_model_name(cam)
        cam_models_seen.add(model_name)
        fx, fy, cx, cy, k1, k2, p1, p2 = _camera_params_full(cam)

        if undistort:
            w, h = _undistort_image_cv2(src, dst, fx, fy, cx, cy, k1, k2, p1, p2, alpha=alpha)
            active_k1 = active_k2 = active_p1 = active_p2 = 0.0
            undist_flag = True
        else:
            shutil.copy2(src, dst)
            w, h = int(cam.width), int(cam.height)
            active_k1, active_k2, active_p1, active_p2 = k1, k2, p1, p2
            undist_flag = False

        cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = cfw.rotation.matrix()
        w2c[:3, 3] = cfw.translation
        c2w_gl = np.linalg.inv(w2c) @ cv_to_gl
        fr = {
            "file_path": f"{img_subdir}/{dst.name}",
            "w": int(w),
            "h": int(h),
            "fl_x": fx,
            "fl_y": fy,
            "cx": cx,
            "cy": cy,
            "k1": active_k1,
            "k2": active_k2,
            "p1": active_p1,
            "p2": active_p2,
            "camera_model": model_name,
            "undistorted": undist_flag,
            "transform_matrix": c2w_gl.tolist(),
        }
        if undistort:
            fr["alpha"] = float(alpha)
            fr["source_camera_model"] = model_name
            fr["source_k1"] = k1
            fr["source_k2"] = k2
            fr["source_p1"] = p1
            fr["source_p2"] = p2
        frames.append(fr)

    pts = list(rec.points3D.values())
    if pts:
        xyz = np.array([p.xyz for p in pts], dtype=np.float32)
        rgb = np.array([p.color for p in pts], dtype=np.float32)
        if len(xyz) > max_points:
            rng = np.random.default_rng(42)
            idx = np.sort(rng.choice(len(xyz), size=max_points, replace=False))
            xyz, rgb = xyz[idx], rgb[idx]
    else:
        xyz = np.zeros((100, 3), dtype=np.float32)
        rgb = np.full((100, 3), 180, dtype=np.float32)

    _write_binary_ply(out_dir / "points3d_init.ply", xyz, rgb)
    top_model = sorted(cam_models_seen)[0] if len(cam_models_seen) == 1 else "MIXED"
    tr = {
        "camera_model": "PINHOLE" if undistort else top_model,
        "source_camera_models": sorted(cam_models_seen),
        "undistorted": bool(undistort),
        "undistort_alpha": float(alpha) if undistort else None,
        "ply_file_path": "points3d_init.ply",
        "frames": frames,
    }
    (out_dir / "transforms.json").write_text(json.dumps(tr, indent=2), encoding="utf-8")
    meta = {
        "n_views": len(frames),
        "n_points": int(len(xyz)),
        "undistorted": bool(undistort),
        "camera_models": sorted(cam_models_seen),
        "model_dir": str(model_dir),
    }
    print("Exported COLMAP 3DGS workspace:", json.dumps(meta))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--image-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-points", type=int, default=80_000)
    ap.add_argument("--undistort", action="store_true", help="Undistort images into images_undist/ via cv2.remap (newK=K).")
    ap.add_argument("--alpha", type=float, default=0.0, help="cv2 optimal camera matrix alpha when --undistort is set (0 keeps K).")
    args = ap.parse_args()
    export_model(
        args.model_dir,
        args.image_dir,
        args.out_dir,
        max_points=args.max_points,
        undistort=bool(args.undistort),
        alpha=float(args.alpha),
    )


if __name__ == "__main__":
    main()
