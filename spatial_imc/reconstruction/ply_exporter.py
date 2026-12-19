"""Export COLMAP 3D reconstructions to standard PLY point clouds & cameras JSON."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def voxel_downsample_pointcloud(
    points: np.ndarray,
    colors: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    *,
    max_points: int = 60_000,
    voxel_size: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Spatially uniform NumPy voxel-grid downsampling preserving geometry & normals.

    Avoids the near-camera oversampling / far-field holes caused by uniform random
    subsampling. When ``voxel_size`` is omitted and ``len(points) > max_points``,
    adaptively estimates a grid pitch from the robust scene bounding box so the
    output density stays spatially uniform within the target point budget.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    cols = np.asarray(colors, dtype=np.uint8).reshape(-1, 3) if colors is not None else None
    nrms = np.asarray(normals, dtype=np.float32).reshape(-1, 3) if normals is not None else None
    if n == 0 or (voxel_size is None and (max_points <= 0 or n <= max_points)):
        return pts, cols, nrms

    if voxel_size is None:
        lo = np.percentile(pts, 1, axis=0)
        hi = np.percentile(pts, 99, axis=0)
        extent = np.maximum(hi - lo, 1e-6)
        # Estimate surface pitch from 2D-manifold scaling (points lie mainly on surfaces)
        area_proxy = float(
            extent[0] * extent[1] + extent[1] * extent[2] + extent[0] * extent[2]
        )
        pitch = float(np.sqrt(max(area_proxy, 1e-9) / max(float(max_points), 1.0))) * 0.45
        pitch = max(pitch, float(np.max(extent)) / 4096.0, 1e-6)
    else:
        pitch = max(float(voxel_size), 1e-9)

    origin = pts.min(axis=0)
    idx_out: np.ndarray | None = None
    for _ in range(6):
        q = np.floor((pts - origin) / pitch).astype(np.int64)
        # Hash 3D integer voxel keys deterministically via structured view
        q_contig = np.ascontiguousarray(q)
        view = q_contig.view(np.dtype((np.void, q_contig.dtype.itemsize * 3))).ravel()
        _, first_idx = np.unique(view, return_index=True)
        if max_points <= 0 or len(first_idx) <= max_points or voxel_size is not None:
            idx_out = np.sort(first_idx)
            break
        # Gently widen voxel pitch proportional to sqrt(overshoot) for 2D surface density
        ratio = float(len(first_idx)) / float(max_points)
        pitch *= max(1.15, float(np.sqrt(ratio)))
        idx_out = np.sort(first_idx)

    assert idx_out is not None
    if max_points > 0 and len(idx_out) > max_points:
        rng = np.random.default_rng(42)
        pick = np.sort(rng.choice(len(idx_out), size=max_points, replace=False))
        idx_out = idx_out[pick]

    pts_out = pts[idx_out]
    cols_out = cols[idx_out] if cols is not None else None
    nrms_out = nrms[idx_out] if nrms is not None else None
    return pts_out, cols_out, nrms_out


def _nearest_multiple(x: int, p: int) -> int:
    down = (x // p) * p
    up = down + p
    return up if abs(up - x) <= abs(x - down) else down


def compute_da3_batch_preprocess_params(
    source_sizes: list[tuple[int, int]],
    *,
    process_res: int = 504,
    process_res_method: str = "upper_bound_resize",
    patch_size: int = 14,
) -> list[dict[str, int]]:
    """Mirror DA3 ``InputProcessor`` per-view resize + batch center-crop geometry exactly.

    When a batch mixes landscape and portrait images (e.g. ``504x378`` and ``378x504``),
    DA3 center-crops every view to ``(min_w, min_h) = (378, 378)``. Recording the exact
    pre-crop size ``(pre_crop_w, pre_crop_h)`` and offsets ``(crop_left, crop_top)`` lets
    us invert predicted intrinsics back to the original uncropped photo coordinates with
    zero aspect-ratio distortion.
    """
    intermediate: list[dict[str, int]] = []
    for orig_w, orig_h in source_sizes:
        w0, h0 = max(1, int(orig_w)), max(1, int(orig_h))
        if process_res_method in ("upper_bound_resize", "upper_bound_crop"):
            denom = float(max(w0, h0))
            scale = process_res / denom if max(w0, h0) != process_res else 1.0
        elif process_res_method in ("lower_bound_resize", "lower_bound_crop"):
            denom = float(min(w0, h0))
            scale = process_res / denom if min(w0, h0) != process_res else 1.0
        else:
            denom = float(max(w0, h0))
            scale = process_res / denom if max(w0, h0) != process_res else 1.0

        r1_w = max(1, int(round(w0 * scale)))
        r1_h = max(1, int(round(h0 * scale)))

        if process_res_method.endswith("crop"):
            r2_w = max(patch_size, (r1_w // patch_size) * patch_size)
            r2_h = max(patch_size, (r1_h // patch_size) * patch_size)
            crop_l1 = (r1_w - r2_w) // 2
            crop_t1 = (r1_h - r2_h) // 2
            scale_ref_w, scale_ref_h = r1_w, r1_h
        else:
            r2_w = max(patch_size, _nearest_multiple(r1_w, patch_size))
            r2_h = max(patch_size, _nearest_multiple(r1_h, patch_size))
            crop_l1 = 0
            crop_t1 = 0
            scale_ref_w, scale_ref_h = r2_w, r2_h

        intermediate.append(
            {
                "orig_w": w0,
                "orig_h": h0,
                "scale_ref_w": scale_ref_w,
                "scale_ref_h": scale_ref_h,
                "post_patch_w": r2_w,
                "post_patch_h": r2_h,
                "crop_left_1": crop_l1,
                "crop_top_1": crop_t1,
            }
        )

    if not intermediate:
        return []
    min_w = min(item["post_patch_w"] for item in intermediate)
    min_h = min(item["post_patch_h"] for item in intermediate)
    for item in intermediate:
        crop_l2 = max(0, (item["post_patch_w"] - min_w) // 2)
        crop_t2 = max(0, (item["post_patch_h"] - min_h) // 2)
        item["batch_w"] = min_w
        item["batch_h"] = min_h
        item["crop_left"] = item["crop_left_1"] + crop_l2
        item["crop_top"] = item["crop_top_1"] + crop_t2
    return intermediate


def invert_da3_intrinsics_to_source(
    cam: dict[str, Any],
    preproc: dict[str, int],
) -> dict[str, Any]:
    """Invert DA3 predicted intrinsics (after resize + batch center-crop) to source photo coords."""
    out = dict(cam)
    orig_w = preproc["orig_w"]
    orig_h = preproc["orig_h"]
    ref_w = float(max(1, preproc["scale_ref_w"]))
    ref_h = float(max(1, preproc["scale_ref_h"]))
    crop_l = float(preproc["crop_left"])
    crop_t = float(preproc["crop_top"])
    sx = float(orig_w) / ref_w
    sy = float(orig_h) / ref_h

    out["inference_w"] = int(preproc["batch_w"])
    out["inference_h"] = int(preproc["batch_h"])
    out["batch_crop_left"] = int(preproc["crop_left"])
    out["batch_crop_top"] = int(preproc["crop_top"])
    out["w"] = int(orig_w)
    out["h"] = int(orig_h)
    if cam.get("fl_x") is not None:
        out["fl_x"] = round(float(cam["fl_x"]) * sx, 4)
    if cam.get("fl_y") is not None:
        out["fl_y"] = round(float(cam["fl_y"]) * sy, 4)
    if cam.get("cx") is not None:
        out["cx"] = round((float(cam["cx"]) + crop_l) * sx, 4)
    if cam.get("cy") is not None:
        out["cy"] = round((float(cam["cy"]) + crop_t) * sy, 4)
    return out


def rescale_camera_record(
    cam: dict[str, Any],
    target_w: int,
    target_h: int,
) -> dict[str, Any]:
    """Rescale camera intrinsics ``(fl_x, fl_y, cx, cy, w, h)`` to ``(target_w, target_h)``.

    Preserves exact field-of-view consistency when feed-forward models (e.g. DA3)
    predict intrinsics at an internal resized resolution while downstream 3DGS /
    Nerfstudio trainers read the original full-resolution photos.
    """
    out = dict(cam)
    src_w = float(cam.get("w") or target_w)
    src_h = float(cam.get("h") or target_h)
    if target_w <= 0 or target_h <= 0 or src_w <= 0 or src_h <= 0:
        return out
    if int(round(src_w)) == int(target_w) and int(round(src_h)) == int(target_h):
        return out
    sx = float(target_w) / src_w
    sy = float(target_h) / src_h
    out["inference_w"] = int(round(src_w))
    out["inference_h"] = int(round(src_h))
    out["w"] = int(target_w)
    out["h"] = int(target_h)
    if cam.get("fl_x") is not None:
        out["fl_x"] = round(float(cam["fl_x"]) * sx, 4)
    if cam.get("fl_y") is not None:
        out["fl_y"] = round(float(cam["fl_y"]) * sy, 4)
    if cam.get("cx") is not None:
        out["cx"] = round(float(cam["cx"]) * sx, 4)
    if cam.get("cy") is not None:
        out["cy"] = round(float(cam["cy"]) * sy, 4)
    return out


def export_nerfstudio_transforms(
    cameras: list[dict[str, Any]],
    out_path: Path,
    *,
    image_prefix: str = "images",
    camera_model: str | None = None,
) -> dict[str, Any]:
    """Export camera poses in Nerfstudio / 3DGS ``transforms.json`` convention (OpenGL c2w).

    Converts OpenCV/COLMAP world-to-camera ``(R_w2c, t_w2c)`` matrices to
    camera-to-world 4x4 matrices with Y/Z axis flip (``diag(1, -1, -1, 1)``)
    expected by Nerfstudio, gsplat, and Blender importers.
    """
    cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0])
    has_distortion = any(
        any(cam.get(dk) is not None for dk in ("k1", "k2", "p1", "p2"))
        for cam in cameras
    )
    resolved_model = camera_model or ("OPENCV" if has_distortion else "PINHOLE")

    frames: list[dict[str, Any]] = []
    for cam in cameras:
        r_w2c = np.asarray(cam["rotation_matrix"], dtype=np.float64).reshape(3, 3)
        t_w2c = np.asarray(cam["translation_vector"], dtype=np.float64).reshape(3)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = r_w2c.T
        c2w[:3, 3] = -r_w2c.T @ t_w2c
        c2w_gl = c2w @ cv_to_gl
        frame: dict[str, Any] = {
            "file_path": f"{image_prefix}/{cam['image']}" if image_prefix else str(cam["image"]),
            "transform_matrix": [[round(float(v), 6) for v in row] for row in c2w_gl],
        }
        for key in ("fl_x", "fl_y", "cx", "cy", "w", "h", "k1", "k2", "p1", "p2"):
            if key in cam and cam[key] is not None:
                frame[key] = cam[key]
        frames.append(frame)

    payload: dict[str, Any] = {
        "camera_model": resolved_model,
        "frames": frames,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _rotmat_to_qvec(r_mat: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to COLMAP Hamilton quaternion ``[qw, qx, qy, qz]``."""
    r = np.asarray(r_mat, dtype=np.float64).reshape(3, 3)
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    if q[0] < 0:
        q = -q
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def export_colmap_text_model(
    cameras: list[dict[str, Any]],
    points: np.ndarray,
    colors: np.ndarray | None,
    out_dir: Path,
) -> dict[str, str]:
    """Export cameras & points into standard COLMAP text format (3DGS / Nerfstudio ready)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_lines = ["# Camera list with one line of data per camera:", "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
    img_lines = ["# Image list with two lines of data per image:", "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME"]

    for idx, cam in enumerate(cameras, start=1):
        w = int(cam.get("w") or 504)
        h = int(cam.get("h") or 504)
        fx = float(cam.get("fl_x") or max(w, h) * 1.1)
        fy = float(cam.get("fl_y") or fx)
        cx = float(cam.get("cx") if cam.get("cx") is not None else w / 2.0)
        cy = float(cam.get("cy") if cam.get("cy") is not None else h / 2.0)
        cam_lines.append(f"{idx} PINHOLE {w} {h} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}")

        r_w2c = np.asarray(cam["rotation_matrix"], dtype=np.float64).reshape(3, 3)
        t_w2c = np.asarray(cam["translation_vector"], dtype=np.float64).reshape(3)
        qw, qx, qy, qz = _rotmat_to_qvec(r_w2c)
        img_lines.append(
            f"{idx} {qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f} "
            f"{t_w2c[0]:.8f} {t_w2c[1]:.8f} {t_w2c[2]:.8f} {idx} {cam['image']}"
        )
        img_lines.append("")

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cols = (
        np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
        if colors is not None and len(colors) == len(pts)
        else np.full((len(pts), 3), 220, dtype=np.uint8)
    )
    pt_lines = ["# 3D point list with one line of data per point:", "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]"]
    for idx, ((x, y, z), (r, g, b)) in enumerate(zip(pts, cols), start=1):
        pt_lines.append(f"{idx} {x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)} 0.0")

    cameras_txt = out_dir / "cameras.txt"
    images_txt = out_dir / "images.txt"
    points_txt = out_dir / "points3D.txt"
    cameras_txt.write_text("\n".join(cam_lines) + "\n", encoding="utf-8")
    images_txt.write_text("\n".join(img_lines) + "\n", encoding="utf-8")
    points_txt.write_text("\n".join(pt_lines) + "\n", encoding="utf-8")
    return {
        "cameras_txt": str(cameras_txt),
        "images_txt": str(images_txt),
        "points3d_txt": str(points_txt),
    }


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
