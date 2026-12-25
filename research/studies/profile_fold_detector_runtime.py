"""Profile GT-free rotational fold detector runtime, loop counts, and peak memory at N=50/100/200.

Runs the exact production ``detect_fold_for_model`` pipeline on controlled synthetic
COLMAP binary reconstructions + SQLite databases at N in {50, 100, 200} (mean degree 18,
matching IMC25's empirical 18.4) and, when available locally, on real IMC25 sub-models
(church N=47, dioscuri N=49, pt_stpeters N=100).
"""
from __future__ import annotations

import argparse
from contextlib import closing
import gc
import json
from pathlib import Path
import sqlite3
import tempfile
import time
import tracemalloc
from typing import Any

import numpy as np

from spatial_imc.config import get_settings
from spatial_imc.diagnostics.fold import COLMAP_PAIR_ID_STRIDE, detect_fold_for_model

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "fold_runtime_profile.json"


def _build_synthetic_colmap_fold(
    work_dir: Path,
    n_views: int,
    *,
    mean_degree: int = 18,
    matches_per_edge: int = 40,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Create a real COLMAP SQLite DB + binary Reconstruction with N views and a 180-deg fold."""
    import pycolmap

    rng = np.random.default_rng(seed + n_views)
    model_dir = work_dir / f"model_n{n_views}"
    model_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / f"db_n{n_views}.db"
    if db_path.exists():
        db_path.unlink()

    # Build a shared 120-point 3D scene visible across neighboring cameras so mean degree stays ~18 at all N
    n_pts3d = 120
    ang = rng.uniform(0.0, 2.0 * np.pi, size=n_pts3d)
    rad = rng.uniform(0.4, 1.2, size=n_pts3d)
    z_h = rng.uniform(-0.7, 0.7, size=n_pts3d)
    pts3d = np.stack([rad * np.cos(ang), z_h, rad * np.sin(ang)], axis=1)

    w, h, fx = 800, 600, 700.0
    cx, cy = 400.0, 300.0
    r_fold = np.diag([-1.0, 1.0, -1.0])  # 180-deg Y-axis SO(3) fold, det = +1

    rec = pycolmap.Reconstruction()
    cam = pycolmap.Camera(
        camera_id=1,
        model=pycolmap.CameraModelId.SIMPLE_PINHOLE,
        width=w,
        height=h,
        params=np.array([fx, cx, cy], dtype=np.float64),
        has_prior_focal_length=True,
    )
    rec.add_camera(cam)
    if hasattr(pycolmap, "Rig") and hasattr(rec, "add_rig"):
        rig = pycolmap.Rig()
        rig.rig_id = 1
        rig.add_ref_sensor(pycolmap.sensor_t(type=pycolmap.SensorType.CAMERA, id=1))
        rec.add_rig(rig)

    true_poses: list[tuple[np.ndarray, np.ndarray]] = []
    ba_poses: list[tuple[np.ndarray, np.ndarray]] = []
    half = n_views // 2

    for i in range(n_views):
        theta = 2.0 * np.pi * i / float(n_views)
        c_pos = np.array([4.0 * np.cos(theta), 0.1 * np.sin(2 * theta), 4.0 * np.sin(theta)], dtype=np.float64)
        z_ax = -c_pos / np.linalg.norm(c_pos)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_ax = np.cross(up, z_ax)
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        r_true = np.stack([x_ax, y_ax, z_ax], axis=0)
        t_true = -r_true @ c_pos
        true_poses.append((r_true, t_true))
        if i >= half:
            r_ba = r_true @ r_fold.T
            c_ba = r_fold @ c_pos
            t_ba = -r_ba @ c_ba
        else:
            r_ba, t_ba = r_true, t_true
        ba_poses.append((r_ba, t_ba))

    # Project 3D points into each camera to produce realistic 2D keypoints & tracks
    kps_per_img: list[np.ndarray] = []
    vis_per_img: list[dict[int, int]] = []
    pt_tracks: dict[int, list[tuple[int, int]]] = {pid: [] for pid in range(1, n_pts3d + 1)}

    for idx in range(n_views):
        iid = idx + 1
        r_true, t_true = true_poses[idx]
        p_cam = (r_true @ pts3d.T).T + t_true[None, :]
        valid = p_cam[:, 2] > 0.5
        u = fx * (p_cam[:, 0] / np.where(valid, p_cam[:, 2], 1.0)) + cx
        v = fx * (p_cam[:, 1] / np.where(valid, p_cam[:, 2], 1.0)) + cy
        in_frame = valid & (u >= 10) & (u <= w - 10) & (v >= 10) & (v <= h - 10)
        pids = np.where(in_frame)[0]
        if len(pids) > 120:
            pids = rng.choice(pids, size=120, replace=False)
        pts2d_xy = np.stack([u[pids], v[pids]], axis=1).astype(np.float32)
        kps_per_img.append(pts2d_xy)
        vis_map = {int(pid) + 1: int(k) for k, pid in enumerate(pids)}
        vis_per_img.append(vis_map)

        r_ba, t_ba = ba_poses[idx]
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(r_ba), t_ba)
        p2d_list = pycolmap.Point2DList([pycolmap.Point2D(xy=xy.astype(np.float64)) for xy in pts2d_xy])
        im_obj = pycolmap.Image(image_id=iid, name=f"img_{iid:04d}.jpg", camera_id=1, points2D=p2d_list)
        if hasattr(pycolmap, "Frame") and hasattr(rec, "add_frame"):
            frame = pycolmap.Frame()
            frame.frame_id = iid
            frame.rig_id = 1
            frame.rig_from_world = pose
            frame.add_data_id(
                pycolmap.data_t(sensor_id=pycolmap.sensor_t(type=pycolmap.SensorType.CAMERA, id=1), id=iid)
            )
            rec.add_frame(frame)
            im_obj.frame_id = iid
            rec.add_image(im_obj)
            rec.register_frame(iid)
        else:
            im_obj.cam_from_world = pose
            rec.add_image(im_obj)
            rec.register_image(iid)
        for pid_1, kp_idx in vis_map.items():
            pt_tracks[pid_1].append((iid, kp_idx))

    for pid_1, trk_items in pt_tracks.items():
        if len(trk_items) < 2:
            continue
        trk = pycolmap.Track([pycolmap.TrackElement(iid, kp_i) for iid, kp_i in trk_items])
        new_pid = rec.add_point3D(pts3d[pid_1 - 1], trk, np.array([128, 128, 128], dtype=np.uint8))
        rec.points3D[new_pid].error = 0.45

    rec.write_binary(str(model_dir))

    # Build COLMAP SQLite database with ring-window + cross-half edges (~mean_degree)
    with closing(sqlite3.connect(str(db_path))) as con:
        con.executescript(
            """
            CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER);
            CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER);
            CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
            CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB);
            """
        )
        con.execute(
            "INSERT INTO cameras VALUES (?, ?, ?, ?, ?, ?)",
            (1, 0, w, h, np.array([fx, cx, cy], dtype=np.float64).tobytes(), 1),
        )
        for idx in range(n_views):
            iid = idx + 1
            con.execute("INSERT INTO images VALUES (?, ?, ?)", (iid, f"img_{iid:04d}.jpg", 1))
            kp6 = np.zeros((len(kps_per_img[idx]), 6), dtype=np.float32)
            kp6[:, :2] = kps_per_img[idx]
            con.execute("INSERT INTO keypoints VALUES (?, ?, ?, ?)", (iid, len(kp6), 6, kp6.tobytes()))

        half_deg = max(3, mean_degree // 2)
        pair_set: set[tuple[int, int]] = set()
        for i in range(n_views):
            for off in range(1, half_deg + 1):
                j = (i + off) % n_views
                a, b = (i, j) if i < j else (j, i)
                pair_set.add((a, b))
        for a, b in sorted(pair_set):
            shared = sorted(set(vis_per_img[a].keys()) & set(vis_per_img[b].keys()))
            if len(shared) < 16:
                continue
            shared = shared[:matches_per_edge]
            m_arr = np.array([[vis_per_img[a][p], vis_per_img[b][p]] for p in shared], dtype=np.uint32)
            pid = (a + 1) * COLMAP_PAIR_ID_STRIDE + (b + 1)
            con.execute(
                "INSERT INTO two_view_geometries VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL)",
                (pid, len(m_arr), 2, m_arr.tobytes(), 2),
            )
        con.commit()
    return model_dir, db_path


def _measure_once(model_dir: Path, db_path: Path, repeats: int = 3) -> dict[str, Any]:
    times: list[float] = []
    peaks_mb: list[float] = []
    last_out: dict[str, Any] = {}
    for _ in range(repeats):
        gc.collect()
        tracemalloc.start()
        t0 = time.perf_counter()
        last_out = detect_fold_for_model(db_path, model_dir)
        dt = time.perf_counter() - t0
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times.append(dt)
        peaks_mb.append(peak_b / (1024.0 * 1024.0))
    return {
        "n_images": int(last_out.get("n_images", 0)),
        "n_edges_checked": int(last_out.get("n_edges_checked", 0)),
        "n_loops_total": int(last_out.get("n_loops_total", 0)),
        "max_loop_residual_deg": round(float(last_out.get("max_loop_residual_deg", 0.0)), 2),
        "fold_detected": bool(last_out.get("fold_detected", False)),
        "median_seconds": round(float(np.median(times)), 3),
        "min_seconds": round(float(np.min(times)), 3),
        "max_seconds": round(float(np.max(times)), 3),
        "peak_py_mem_mb": round(float(np.median(peaks_mb)), 2),
    }


def main(argv: list[str] | None = None) -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--e09-root", type=Path, default=s.e09_root or (s.runs_root / "e09"))
    args = ap.parse_args(argv)

    synthetic_rows: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for n in (50, 100, 200):
            mdir, dbp = _build_synthetic_colmap_fold(td_p, n_views=n, mean_degree=18, matches_per_edge=40, seed=42)
            row = _measure_once(mdir, dbp, repeats=args.repeats)
            synthetic_rows[f"N={n}"] = row
            print(f"[Runtime synth N={n:3d}] {row}", flush=True)

    real_rows: dict[str, Any] = {}
    for ds in ("imc2023_theather_imc2024_church", "imc2024_dioscuri_baalshamin", "pt_stpeters_stpauls"):
        mdir = args.e09_root / ds / "clean_ba" / "models" / "0"
        dbp = args.e09_root / ds / "clean_ba" / "database.db"
        if (mdir / "images.bin").is_file() and dbp.is_file():
            row = _measure_once(mdir, dbp, repeats=1)
            real_rows[ds] = row
            print(f"[Runtime real  {ds:32s}] {row}", flush=True)

    payload = {
        "schema_version": "1.0",
        "method": "detect_fold_for_model (single-threaded CPU, tracemalloc peak Python heap)",
        "repeats": int(args.repeats),
        "synthetic_scaling": synthetic_rows,
        "real_imc25_reference": real_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
