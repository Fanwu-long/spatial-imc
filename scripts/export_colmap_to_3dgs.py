"""Export a COLMAP binary model (e.g. Spatial-IMC Clean BA cluster) to a gsplat/3DGS workspace.

Writes ``transforms.json`` (NeRF/3DGS OpenGL convention), ``points3d_init.ply`` (binary), and
copies (or hardlinks) only the registered images into ``images/``.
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


def _camera_intrinsics(cam: pycolmap.Camera) -> tuple[float, float, float, float]:
    m = cam.model.name if hasattr(cam.model, "name") else str(cam.model)
    p = list(cam.params)
    if m in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        return float(p[0]), float(p[0]), float(p[1]), float(p[2])
    return float(p[0]), float(p[1]), float(p[2]), float(p[3])


def export_model(model_dir: Path, image_dir: Path, out_dir: Path, max_points: int = 80_000) -> dict:
    rec = pycolmap.Reconstruction(str(model_dir))
    out_img = out_dir / "images"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_img.mkdir(parents=True, exist_ok=True)

    cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0])
    frames = []
    for img in sorted(rec.images.values(), key=lambda x: x.name):
        if not img.has_pose:
            continue
        src = image_dir / img.name
        if not src.is_file():
            continue
        dst = out_img / Path(img.name).name
        shutil.copy2(src, dst)
        cam = rec.cameras[img.camera_id]
        fx, fy, cx, cy = _camera_intrinsics(cam)
        cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = cfw.rotation.matrix()
        w2c[:3, 3] = cfw.translation
        c2w_gl = np.linalg.inv(w2c) @ cv_to_gl
        frames.append(
            {
                "file_path": f"images/{dst.name}",
                "w": int(cam.width),
                "h": int(cam.height),
                "fl_x": fx,
                "fl_y": fy,
                "cx": cx,
                "cy": cy,
                "transform_matrix": c2w_gl.tolist(),
            }
        )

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
    tr = {"camera_model": "OPENCV", "ply_file_path": "points3d_init.ply", "frames": frames}
    (out_dir / "transforms.json").write_text(json.dumps(tr, indent=2), encoding="utf-8")
    meta = {"n_views": len(frames), "n_points": int(len(xyz)), "model_dir": str(model_dir)}
    print("Exported COLMAP 3DGS workspace:", json.dumps(meta))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--image-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-points", type=int, default=80_000)
    args = ap.parse_args()
    export_model(args.model_dir, args.image_dir, args.out_dir, max_points=args.max_points)


if __name__ == "__main__":
    main()
