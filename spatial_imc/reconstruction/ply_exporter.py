"""Export COLMAP 3D reconstructions to standard PLY point clouds & cameras JSON."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def write_ascii_ply(path: Path, points: np.ndarray, colors: np.ndarray | None = None) -> int:
    """Write ``(N, 3)`` XYZ points and optional ``(N, 3)`` uint8 RGB colors to a standard PLY file."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if colors is not None:
        cols = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
        if len(cols) != len(pts):
            raise ValueError("points and colors length mismatch")
    else:
        cols = np.full((len(pts), 3), 220, dtype=np.uint8)

    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(pts)}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "end_header",
    ]
    lines = header + [
        f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}"
        for (x, y, z), (r, g, b) in zip(pts, cols)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(pts)


def export_colmap_model_to_ply(model_dir: Path, ply_path: Path, cameras_json_path: Path | None = None) -> dict[str, Any]:
    """Export a pycolmap Reconstruction directory to ``.ply`` and optional ``cameras.json``."""
    import pycolmap

    rec = pycolmap.Reconstruction(str(model_dir))
    pts = []
    cols = []
    for p in rec.points3D.values():
        xyz = np.asarray(p.xyz, dtype=np.float64)
        if np.isfinite(xyz).all():
            pts.append(xyz)
            cols.append(np.asarray(p.color, dtype=np.uint8))

    pts_arr = np.vstack(pts) if pts else np.empty((0, 3), dtype=np.float64)
    cols_arr = np.vstack(cols) if cols else np.empty((0, 3), dtype=np.uint8)
    n_written = write_ascii_ply(ply_path, pts_arr, cols_arr)

    cameras = []
    for img in rec.images.values():
        try:
            cfw = img.cam_from_world()
            center = np.asarray(img.projection_center(), dtype=np.float64)
            cameras.append(
                {
                    "image": img.name,
                    "center": [round(float(v), 6) for v in center],
                    "rotation_matrix": [round(float(v), 6) for v in cfw.rotation.matrix().reshape(-1)],
                    "translation_vector": [round(float(v), 6) for v in cfw.translation.reshape(-1)],
                }
            )
        except Exception:
            continue

    summary = {
        "ply_path": str(ply_path),
        "num_points3d": n_written,
        "num_cameras": len(cameras),
        "mean_reprojection_error": round(float(rec.compute_mean_reprojection_error()), 4)
        if rec.num_points3D() > 0
        else None,
    }
    if cameras_json_path is not None:
        cameras_json_path.parent.mkdir(parents=True, exist_ok=True)
        cameras_json_path.write_text(json.dumps({"summary": summary, "cameras": cameras}, indent=2), encoding="utf-8")
    return summary
