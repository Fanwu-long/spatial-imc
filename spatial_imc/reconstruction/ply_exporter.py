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


def write_binary_ply(
    path: Path,
    points: np.ndarray,
    colors: np.ndarray | None = None,
    normals: np.ndarray | None = None,
) -> int:
    """Write ``(N, 3)`` XYZ points, optional RGB colors, and optional normals to binary little-endian PLY."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    n = len(pts)
    if colors is not None:
        cols = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
        if len(cols) != n:
            raise ValueError("points and colors length mismatch")
    else:
        cols = np.full((n, 3), 220, dtype=np.uint8)

    has_normals = normals is not None
    if has_normals:
        nrm = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
        if len(nrm) != n:
            raise ValueError("points and normals length mismatch")

    path.parent.mkdir(parents=True, exist_ok=True)
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_normals:
        header_lines.extend(["property float nx", "property float ny", "property float nz"])
    header_lines.extend(
        [
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header\n",
        ]
    )
    header_bytes = "\n".join(header_lines).encode("ascii")

    if has_normals:
        dtype = np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("nx", "<f4"),
                ("ny", "<f4"),
                ("nz", "<f4"),
                ("r", "u1"),
                ("g", "u1"),
                ("b", "u1"),
            ]
        )
        buf = np.empty(n, dtype=dtype)
        buf["x"], buf["y"], buf["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        buf["nx"], buf["ny"], buf["nz"] = nrm[:, 0], nrm[:, 1], nrm[:, 2]
        buf["r"], buf["g"], buf["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
    else:
        dtype = np.dtype(
            [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
        )
        buf = np.empty(n, dtype=dtype)
        buf["x"], buf["y"], buf["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        buf["r"], buf["g"], buf["b"] = cols[:, 0], cols[:, 1], cols[:, 2]

    with path.open("wb") as fh:
        fh.write(header_bytes)
        if n > 0:
            fh.write(buf.tobytes())
    return n


def export_colmap_model_to_ply(
    model_dir: Path,
    ply_path: Path,
    cameras_json_path: Path | None = None,
    *,
    binary: bool = False,
) -> dict[str, Any]:
    """Export a pycolmap Reconstruction directory to ``.ply`` (ASCII or Binary + normals) and optional ``cameras.json``."""
    import pycolmap

    rec = pycolmap.Reconstruction(str(model_dir))
    cam_centers: dict[int, np.ndarray] = {}
    for img_id, img in rec.images.items():
        try:
            cam_centers[int(img_id)] = np.asarray(img.projection_center(), dtype=np.float64)
        except Exception:
            continue

    pts = []
    cols = []
    nrms = []
    for p in rec.points3D.values():
        xyz = np.asarray(p.xyz, dtype=np.float64)
        if not np.isfinite(xyz).all():
            continue
        pts.append(xyz)
        cols.append(np.asarray(p.color, dtype=np.uint8))
        # Estimate view-consistent normal pointing toward mean observing camera center
        obs_dirs = []
        for el in getattr(p.track, "elements", []):
            cc = cam_centers.get(int(el.image_id))
            if cc is not None:
                v = cc - xyz
                norm = float(np.linalg.norm(v))
                if norm > 1e-8:
                    obs_dirs.append(v / norm)
        if obs_dirs:
            mean_v = np.mean(obs_dirs, axis=0)
            nv = float(np.linalg.norm(mean_v))
            nrms.append(mean_v / nv if nv > 1e-8 else np.array([0.0, 0.0, 1.0]))
        else:
            nrms.append(np.array([0.0, 0.0, 1.0]))

    pts_arr = np.vstack(pts) if pts else np.empty((0, 3), dtype=np.float64)
    cols_arr = np.vstack(cols) if cols else np.empty((0, 3), dtype=np.uint8)
    nrms_arr = np.vstack(nrms) if nrms else np.empty((0, 3), dtype=np.float32)
    if binary:
        n_written = write_binary_ply(ply_path, pts_arr, cols_arr, normals=nrms_arr)
    else:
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
