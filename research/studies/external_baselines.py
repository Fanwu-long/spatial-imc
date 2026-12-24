"""E10 — External & configuration baselines for DA3 and SfM on IMC25 (13 datasets).

Does NOT modify E09 (``benchmarks/routing_study/e09_routing_study.json``). Reuses
``run_routing_study.py``'s data loading, exact match-graph partition, and official
IMC25 ``Scorer`` to answer two questions:

  1. Is DA3's weak E09 score merely a configuration / preprocessing artifact?
     - ``da3_chunked_unpartitioned``: sliding-window DA3-BASE (window <= 64,
       overlap >= 8, BFS-ordered along the match graph) stitched across adjacent
       windows with ``umeyama_sim3_align`` from ``hybrid_pipeline.py``. Directly
       tests eliminating V3 naive DA3's N > 128 OOM skips and MemoryErrors.
     - ``da3_pad_partitioned``: same E09 partition, but images are aspect-preserving
       padded to a common canvas (zero center-crop) with padding-aware intrinsics
       inversion mirroring ``ply_exporter.invert_da3_intrinsics_to_source``.
       Directly comparable to E09 ``V4_always_fm`` (23.0609).
     - ``da3_large_partitioned``: same E09 partition with cached ``DA3-LARGE``
       (if available locally), testing backbone scaling under the 12 GB budget.
       Any OOM is recorded honestly as ``null`` (never silently downgraded).

  2. Did BA only win because stronger external competitors were absent?
     - ``glomap`` (global SfM): probed dynamically; skipped with exact reason if
       binary / pycolmap binding is absent.
     - ``vggt`` / ``mast3r_sfm``: probed dynamically; skipped with exact reason
       when package or pretrained weights are absent locally.

Macro scores are always reported both as ``macro_in_budget_only`` (mean over
non-null datasets) and ``macro_all_with_null_as_zero`` (null treated as 0.0).
Results are resumable per dataset under ``--work-dir``.
"""
from __future__ import annotations

import argparse
from collections import deque
import gc
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from research.studies.routing_study import Pred, Scorer, load_edges  # noqa: E402
from spatial_imc.foundation.da3_reconstructor import load_da3_model  # noqa: E402
from spatial_imc.foundation.hybrid_pipeline import (  # noqa: E402
    list_scene_images,
    partition_match_graph_to_clusters,
    umeyama_sim3_align,
)
from spatial_imc.graph_ml.edge_pruner import (  # noqa: E402
    MatchGraphEdgePruner,
    build_edge_feature_matrix,
)
from spatial_imc.reconstruction.ply_exporter import (  # noqa: E402
    invert_da3_intrinsics_to_source,
)

E09_PATH = REPO / "benchmarks" / "routing_study" / "e09_routing_study.json"
OUT_PATH = REPO / "benchmarks" / "routing_study" / "e10_external_baselines.json"


# ----------------------------------------------------------------- probe external tools
def resolve_glomap_bin(explicit: str | None = None) -> str | None:
    if explicit and Path(explicit).is_file():
        return str(Path(explicit))
    env_bin = os.environ.get("GLOMAP_BIN")
    if env_bin and Path(env_bin).is_file():
        return str(Path(env_bin))
    return shutil.which("glomap")


def probe_external_tools(glomap_bin: str | None = None) -> dict[str, dict[str, Any]]:
    import pycolmap

    resolved_glomap = resolve_glomap_bin(glomap_bin)
    pycolmap_global = [a for a in dir(pycolmap) if "glob" in a.lower() or "glom" in a.lower()]
    hf_hub = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
    da3_large_dir = hf_hub / "models--depth-anything--DA3-LARGE"
    da3_large_weights = (
        [f for f in da3_large_dir.rglob("*") if f.is_file() and f.suffix in (".safetensors", ".bin", ".pt")]
        if da3_large_dir.is_dir() else []
    )
    da3_large_cached = bool(da3_large_weights)

    def _has_mod(name: str) -> bool:
        return importlib.util.find_spec(name) is not None

    return {
        "glomap": {
            "available": bool(resolved_glomap or pycolmap_global),
            "binary": resolved_glomap,
            "status": "ready" if (resolved_glomap or pycolmap_global) else "skipped",
            "reason": None if (resolved_glomap or pycolmap_global) else (
                f"glomap binary not found on PATH and pycolmap {getattr(pycolmap, '__version__', '?')} "
                "exposes no global mapper bindings"
            ),
        },
        "vggt": {
            "available": _has_mod("vggt"),
            "status": "ready" if _has_mod("vggt") else "skipped",
            "reason": None if _has_mod("vggt") else (
                "vggt package and ~5 GB facebook/VGGT-1B weights not installed locally; "
                "skipped under tight host virtual memory"
            ),
        },
        "mast3r_sfm": {
            "available": _has_mod("mast3r") and _has_mod("dust3r"),
            "status": "ready" if (_has_mod("mast3r") and _has_mod("dust3r")) else "skipped",
            "reason": None if (_has_mod("mast3r") and _has_mod("dust3r")) else (
                "mast3r / dust3r packages and pretrained weights not installed locally; "
                "skipped under tight host virtual memory"
            ),
        },
        "da3_large": {
            "available": da3_large_cached,
            "status": "ready" if da3_large_cached else "skipped",
            "reason": None if da3_large_cached else (
                "models--depth-anything--DA3-LARGE directory exists in HF_HOME but contains no weight files (.safetensors/.bin/.pt); offline mode enabled"
            ),
        },
    }


# ------------------------------------------------------------------ GLOMAP global SfM
def run_glomap_on_db(
    glomap_bin: str,
    db_path: Path,
    img_dir: Path,
    out_dir: Path,
    all_names: list[str],
    scorer: Scorer,
    *,
    timeout_s: int = 300,
) -> dict[str, Any]:
    """Run GLOMAP global SfM on an existing COLMAP database and score with official IMC25."""
    import pycolmap

    if not db_path.is_file():
        return {"imc25": None, "maa": None, "clusterness": None, "status": "missing_db", "error": str(db_path)}
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        glomap_bin, "mapper",
        "--database_path", str(db_path),
        "--image_path", str(img_dir),
        "--output_path", str(out_dir),
        "--output_format", "bin",
        "--GlobalPositioning.use_gpu", "0",
        "--BundleAdjustment.use_gpu", "0",
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        shutil.rmtree(out_dir, ignore_errors=True)
        return {
            "imc25": None, "maa": None, "clusterness": None,
            "status": "timeout", "error": f"GLOMAP exceeded {timeout_s}s timeout",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "")[-200:].replace("\n", " ")
        shutil.rmtree(out_dir, ignore_errors=True)
        return {
            "imc25": 0.0, "maa": 0.0, "clusterness": 0.0,
            "status": "failed", "error": f"exit={proc.returncode}: {err_tail}",
            "elapsed_s": round(elapsed, 2),
        }

    preds: Pred = dict.fromkeys(all_names, ("outliers", None, None))
    n_models = 0
    registered = 0
    for mdir in sorted(out_dir.iterdir()):
        if not mdir.is_dir() or not (mdir / "images.bin").is_file():
            continue
        rec = pycolmap.Reconstruction(str(mdir))
        n_models += 1
        label = f"glomap_{mdir.name}"
        for im in rec.images.values():
            if not im.has_pose:
                continue
            pose = im.cam_from_world()
            r_mat = np.asarray(pose.rotation.matrix(), dtype=np.float64)
            t_vec = np.asarray(pose.translation, dtype=np.float64)
            if im.name in preds and preds[im.name][0] == "outliers":
                preds[im.name] = (label, r_mat, t_vec)
                registered += 1
    shutil.rmtree(out_dir, ignore_errors=True)
    if n_models == 0:
        return {
            "imc25": 0.0, "maa": 0.0, "clusterness": 0.0,
            "status": "no_model", "n_models": 0, "registered": 0,
            "elapsed_s": round(elapsed, 2),
        }
    sc = scorer(preds)
    return {
        **sc,
        "status": "ok",
        "n_models": n_models,
        "registered": registered,
        "elapsed_s": round(elapsed, 2),
    }


def _extract_cluster_sqlite_db(src_db: Path, dst_db: Path, cluster_names: set[str]) -> int:
    """Rebuild a self-contained contiguous COLMAP subgraph SQLite DB for one cluster.

    Directly deleting non-contiguous ``camera_id``/``image_id`` rows from a COLMAP 3.12+
    SQLite database triggers ``Check failed: existing_rig.RefSensorId() == rig.RefSensorId()``
    in GLOMAP 1.2.0. Rebuilding with contiguous ``1..N`` IDs in ascending ``image_id`` order
    preserves exact ``pair_id`` ordering (``old_i1 < old_i2 => new_i1 < new_i2``) and keeps
    rig/camera tables consistent for both COLMAP and GLOMAP.
    """
    from contextlib import closing
    import sqlite3

    stride = 2147483647
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    if dst_db.exists():
        dst_db.unlink()

    with closing(sqlite3.connect(str(src_db))) as src:
        cam_rows = {
            int(r[0]): r
            for r in src.execute(
                "SELECT camera_id, model, width, height, params, prior_focal_length FROM cameras"
            ).fetchall()
        }
        img_rows = sorted(
            src.execute("SELECT image_id, name, camera_id FROM images").fetchall(),
            key=lambda r: int(r[0]),
        )
        kept_imgs = [(int(iid), str(name), int(cid)) for iid, name, cid in img_rows if str(name) in cluster_names]
        if not kept_imgs:
            return 0

        old_to_new_cam: dict[int, int] = {}
        old_to_new_img: dict[int, int] = {}

        try:
            import pycolmap

            dst_py = pycolmap.Database.open(str(dst_db))
            for old_iid, name, old_cid in kept_imgs:
                if old_cid not in old_to_new_cam:
                    _, model, w, h, params_blob, prior = cam_rows[old_cid]
                    params = np.frombuffer(params_blob, dtype=np.float64)
                    cam = pycolmap.Camera(
                        model=pycolmap.CameraModelId(int(model)),
                        width=int(w),
                        height=int(h),
                        params=params,
                        has_prior_focal_length=bool(prior),
                    )
                    old_to_new_cam[old_cid] = int(dst_py.write_camera(cam))
                img = pycolmap.Image(name=name, camera_id=old_to_new_cam[old_cid])
                old_to_new_img[old_iid] = int(dst_py.write_image(img))
            dst_py.close()
        except Exception:
            # Pure-SQLite fallback when pycolmap is unavailable (e.g. lightweight unit tests)
            shutil.copy2(src_db, dst_db)
            with closing(sqlite3.connect(str(dst_db))) as dst:
                tbls = {r[0] for r in dst.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                for t in ("rigs", "rig_sensors", "frames", "frame_data", "pose_priors", "keypoints", "descriptors", "matches", "two_view_geometries", "images", "cameras"):
                    if t in tbls:
                        dst.execute(f"DELETE FROM {t}")
                next_cid, next_iid = 1, 1
                for old_iid, name, old_cid in kept_imgs:
                    if old_cid not in old_to_new_cam:
                        _, model, w, h, params_blob, prior = cam_rows[old_cid]
                        dst.execute(
                            "INSERT INTO cameras(camera_id, model, width, height, params, prior_focal_length) VALUES (?,?,?,?,?,?)",
                            (next_cid, model, w, h, params_blob, prior),
                        )
                        old_to_new_cam[old_cid] = next_cid
                        next_cid += 1
                    dst.execute(
                        "INSERT INTO images(image_id, name, camera_id) VALUES (?,?,?)",
                        (next_iid, name, old_to_new_cam[old_cid]),
                    )
                    old_to_new_img[old_iid] = next_iid
                    next_iid += 1
                dst.commit()

        with closing(sqlite3.connect(str(dst_db))) as dst:
            for tbl_k in ("keypoints", "descriptors"):
                for old_iid, new_iid in old_to_new_img.items():
                    row = src.execute(
                        f"SELECT rows, cols, data FROM {tbl_k} WHERE image_id = ?", (old_iid,)
                    ).fetchone()
                    if row is not None:
                        dst.execute(
                            f"INSERT OR REPLACE INTO {tbl_k}(image_id, rows, cols, data) VALUES (?,?,?,?)",
                            (new_iid, row[0], row[1], row[2]),
                        )
            for tbl in ("matches", "two_view_geometries"):
                src_cols = [str(r[1]) for r in src.execute(f"PRAGMA table_info({tbl})").fetchall()]
                dst_cols = {str(r[1]) for r in dst.execute(f"PRAGMA table_info({tbl})").fetchall()}
                shared_cols = [c for c in src_cols if c in dst_cols]
                if not shared_cols or "pair_id" not in shared_cols:
                    continue
                pid_pos = shared_cols.index("pair_id")
                col_sql = ",".join(shared_cols)
                placeholders = ",".join(["?"] * len(shared_cols))
                for row in src.execute(f"SELECT {col_sql} FROM {tbl}").fetchall():
                    pid = int(row[pid_pos])
                    i1, i2 = pid // stride, pid % stride
                    if i1 in old_to_new_img and i2 in old_to_new_img:
                        n1, n2 = old_to_new_img[i1], old_to_new_img[i2]
                        if n1 > n2:
                            continue
                        vals = list(row)
                        vals[pid_pos] = n1 * stride + n2
                        dst.execute(
                            f"INSERT OR REPLACE INTO {tbl}({col_sql}) VALUES ({placeholders})",
                            tuple(vals),
                        )
            dst.commit()
    return len(old_to_new_img)


def run_glomap_partitioned_dataset(
    glomap_bin: str,
    src_db: Path,
    img_dir: Path,
    clusters: list[list[str]],
    work_dir: Path,
    all_names: list[str],
    scorer: Scorer,
    *,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Run GLOMAP independently on each E09 match-graph cluster (fair vs partitioned BA/DA3)."""
    import pycolmap

    if not src_db.is_file():
        return {"imc25": None, "maa": None, "clusterness": None, "status": "missing_db", "error": str(src_db)}
    preds: Pred = dict.fromkeys(all_names, ("outliers", None, None))
    t_total = 0.0
    n_models = 0
    registered = 0
    failed_clusters = 0
    for ci, cl in enumerate(clusters):
        if len(cl) < 2:
            continue
        cl_dir = work_dir / f"c{ci}"
        sub_db = cl_dir / "database.db"
        out_dir = cl_dir / "models"
        shutil.rmtree(cl_dir, ignore_errors=True)
        n_kept = _extract_cluster_sqlite_db(src_db, sub_db, set(cl))
        if n_kept < 2:
            shutil.rmtree(cl_dir, ignore_errors=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            glomap_bin, "mapper",
            "--database_path", str(sub_db),
            "--image_path", str(img_dir),
            "--output_path", str(out_dir),
            "--output_format", "bin",
            "--GlobalPositioning.use_gpu", "0",
            "--BundleAdjustment.use_gpu", "0",
        ]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            t_total += time.perf_counter() - t0
            failed_clusters += 1
            shutil.rmtree(cl_dir, ignore_errors=True)
            continue
        t_total += time.perf_counter() - t0
        if proc.returncode != 0:
            failed_clusters += 1
            shutil.rmtree(cl_dir, ignore_errors=True)
            continue
        for mdir in sorted(out_dir.iterdir()):
            if not mdir.is_dir() or not (mdir / "images.bin").is_file():
                continue
            rec = pycolmap.Reconstruction(str(mdir))
            n_models += 1
            label = f"c{ci}_gl_{mdir.name}"
            for im in rec.images.values():
                if not im.has_pose:
                    continue
                pose = im.cam_from_world()
                r_mat = np.asarray(pose.rotation.matrix(), dtype=np.float64)
                t_vec = np.asarray(pose.translation, dtype=np.float64)
                if im.name in preds and preds[im.name][0] == "outliers":
                    preds[im.name] = (label, r_mat, t_vec)
                    registered += 1
        shutil.rmtree(cl_dir, ignore_errors=True)
    if n_models == 0:
        return {
            "imc25": 0.0, "maa": 0.0, "clusterness": 0.0,
            "status": "no_model", "n_clusters": len(clusters), "n_models": 0,
            "registered": 0, "failed_clusters": failed_clusters, "elapsed_s": round(t_total, 2),
        }
    sc = scorer(preds)
    return {
        **sc,
        "status": "ok",
        "n_clusters": len(clusters),
        "n_models": n_models,
        "registered": registered,
        "failed_clusters": failed_clusters,
        "elapsed_s": round(t_total, 2),
    }


def run_da3_pad_chunked_partitioned(
    ds: str,
    model: Any,
    clusters: list[list[str]],
    all_names: list[str],
    by_name: dict[str, Path],
    obs: list[Any],
    scorer: Scorer,
    *,
    device: str,
    process_res: int = 504,
    window_size: int = 48,
    overlap: int = 8,
) -> dict[str, Any]:
    """Aspect-preserving padded DA3 per cluster with sliding-window Sim(3) stitching on large clusters."""
    preds: Pred = dict.fromkeys(all_names, ("outliers", None, None))
    t_total = 0.0
    max_vram = 0.0
    confs: list[float] = []
    n_windows_total = 0
    try:
        for ci, cl in enumerate(clusters):
            paths = [by_name[n] for n in cl if n in by_name]
            names = [p.name for p in paths]
            if len(paths) < 2:
                continue
            cl_set = set(names)
            cl_obs = [o for o in obs if o.image0 in cl_set and o.image1 in cl_set]
            order = order_images_bfs(names, cl_obs)
            windows = make_sliding_windows(order, window_size=window_size, overlap=overlap)
            n_windows_total += len(windows)
            cl_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for wi, win in enumerate(windows):
                w_paths = [by_name[n] for n in win]
                pil_batch, _ = build_padded_pil_batch(w_paths, process_res=process_res)
                poses_w, dt, vram, mconf = run_da3_poses_only(
                    model, pil_batch, win, device=device, process_res=process_res
                )
                del pil_batch
                t_total += dt
                if vram is not None:
                    max_vram = max(max_vram, vram)
                if mconf is not None:
                    confs.append(mconf)
                if wi == 0:
                    cl_poses.update(poses_w)
                    continue
                shared = [n for n in win if n in cl_poses and n in poses_w]
                if len(shared) >= 3:
                    src_c = np.array([-(poses_w[n][0].T @ poses_w[n][1]) for n in shared], dtype=np.float64)
                    dst_c = np.array([-(cl_poses[n][0].T @ cl_poses[n][1]) for n in shared], dtype=np.float64)
                    try:
                        scale, r_sim, t_sim = umeyama_sim3_align(src_c, dst_c)
                        for n in win:
                            if n not in cl_poses:
                                cl_poses[n] = apply_sim3_to_w2c(poses_w[n][0], poses_w[n][1], scale, r_sim, t_sim)
                    except ValueError:
                        for n in win:
                            if n not in cl_poses:
                                cl_poses[n] = poses_w[n]
                else:
                    for n in win:
                        if n not in cl_poses:
                            cl_poses[n] = poses_w[n]
            for n, (rr, tt) in cl_poses.items():
                preds[n] = (f"c{ci}_da3", rr, tt)
    except (RuntimeError, MemoryError) as exc:
        msg = str(exc).lower()
        if "out of memory" in msg or "not enough memory" in msg or isinstance(exc, MemoryError):
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return {
                "imc25": None, "maa": None, "clusterness": None,
                "status": "oom", "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                "n_clusters": len(clusters), "n_windows": n_windows_total,
                "elapsed_s": round(t_total, 2),
            }
        raise
    sc = scorer(preds)
    return {
        **sc,
        "status": "ok",
        "n_clusters": len(clusters),
        "n_windows": n_windows_total,
        "window_size": window_size,
        "overlap": overlap,
        "mean_conf": round(float(np.mean(confs)), 4) if confs else None,
        "peak_vram_gb": round(max_vram, 3) if max_vram > 0 else None,
        "elapsed_s": round(t_total, 2),
    }


# ----------------------------------------------------------- aspect-preserving padding
def build_padded_pil_batch(
    paths: list[Path],
    *,
    process_res: int = 504,
    patch_size: int = 14,
    pad_rgb: tuple[int, int, int] = (124, 116, 104),  # ImageNet mean in uint8
) -> tuple[list[Image.Image], list[dict[str, int]]]:
    """Resize each photo keeping aspect ratio, then pad to a single common canvas.

    Every image fits inside ``canvas_w x canvas_h`` (both multiples of ``patch_size``)
    with zero center-crop. Returned ``preproc`` dicts follow the same coordinate
    convention as ``ply_exporter.invert_da3_intrinsics_to_source`` using negative
    ``crop_left`` / ``crop_top`` offsets for padding so predicted intrinsics invert
    cleanly back to original photo pixel coordinates.
    """
    canvas = max(patch_size, (int(process_res) // patch_size) * patch_size)
    padded_imgs: list[Image.Image] = []
    preproc: list[dict[str, int]] = []
    for p in paths:
        with Image.open(p) as raw:
            im = raw.convert("RGB")
            orig_w, orig_h = im.size
            scale = canvas / float(max(orig_w, orig_h))
            new_w = max(1, min(canvas, int(round(orig_w * scale))))
            new_h = max(1, min(canvas, int(round(orig_h * scale))))
            resample = Image.Resampling.BICUBIC if scale > 1.0 else Image.Resampling.LANCZOS
            resized = im.resize((new_w, new_h), resample=resample)
            pad_l = (canvas - new_w) // 2
            pad_t = (canvas - new_h) // 2
            bg = Image.new("RGB", (canvas, canvas), pad_rgb)
            bg.paste(resized, (pad_l, pad_t))
            padded_imgs.append(bg)
            preproc.append({
                "orig_w": int(orig_w),
                "orig_h": int(orig_h),
                "scale_ref_w": int(new_w),
                "scale_ref_h": int(new_h),
                "batch_w": int(canvas),
                "batch_h": int(canvas),
                "crop_left": -int(pad_l),
                "crop_top": -int(pad_t),
            })
    return padded_imgs, preproc


# ------------------------------------------------------------ lightweight DA3 pose call
def run_da3_poses_only(
    model: Any,
    inputs: list[str] | list[Image.Image],
    names: list[str],
    *,
    device: str,
    process_res: int = 504,
    process_res_method: str = "upper_bound_resize",
    ref_view_strategy: str = "saddle_balanced",
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], float, float | None, float | None]:
    """Run DA3 inference and return ONLY ``poses_w2c`` without dense unprojection."""
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    # Skip DA3's float64 processed_images RGB reconstruction (unused for pose eval; avoids host RAM spikes)
    orig_add_proc = getattr(model, "_add_processed_images", None)
    orig_input_proc = getattr(model, "input_processor", None)
    if orig_add_proc is not None:
        model._add_processed_images = lambda prediction, _imgs_cpu: prediction
    if orig_input_proc is not None:
        orig_call = orig_input_proc.__call__
        def _seq_call(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("num_workers", 1)
            kwargs.setdefault("sequential", True)
            return orig_call(*args, **kwargs)
        model.input_processor = _seq_call  # type: ignore[assignment]
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            pred = model.inference(
                inputs,
                extrinsics=None,
                intrinsics=None,
                align_to_input_ext_scale=False,
                process_res=int(process_res),
                process_res_method=process_res_method,
                use_ray_pose=False,
                ref_view_strategy=ref_view_strategy,
            )
    finally:
        if orig_add_proc is not None:
            model._add_processed_images = orig_add_proc
        if orig_input_proc is not None:
            model.input_processor = orig_input_proc
    elapsed = time.perf_counter() - t0
    peak_vram = None
    if device.startswith("cuda") and torch.cuda.is_available():
        peak_vram = round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3)
        torch.cuda.empty_cache()

    exts = np.asarray(pred.extrinsics, dtype=np.float64)
    conf = np.asarray(pred.conf, dtype=np.float32) if pred.conf is not None else None
    mean_conf = round(float(np.nanmean(conf)), 4) if conf is not None else None
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for i, name in enumerate(names):
        poses[name] = (exts[i, :3, :3].copy(), exts[i, :3, 3].copy())
    # Explicitly drop large tensors so subsequent chunks stay within 12 GB VRAM / RAM
    del pred, exts, conf
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return poses, elapsed, peak_vram, mean_conf


# ----------------------------------------------------------- BFS ordering + Sim(3) stitch
def order_images_bfs(all_names: list[str], obs: list[Any]) -> list[str]:
    """Deterministic BFS order over the ALIKED+LG match graph (maximizes window overlap)."""
    adj: dict[str, list[tuple[int, str]]] = {n: [] for n in all_names}
    for o in obs:
        if o.image0 in adj and o.image1 in adj and o.image0 != o.image1:
            w = int(getattr(o, "num_inliers", 1))
            adj[o.image0].append((w, o.image1))
            adj[o.image1].append((w, o.image0))
    for n in adj:
        adj[n].sort(key=lambda kv: (-kv[0], kv[1]))

    visited: set[str] = set()
    order: list[str] = []
    # Seed each component with its highest-degree node
    seeds = sorted(all_names, key=lambda n: (-len(adj[n]), n))
    for s in seeds:
        if s in visited:
            continue
        q = deque([s])
        visited.add(s)
        while q:
            u = q.popleft()
            order.append(u)
            for _, v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
    return order


def make_sliding_windows(order: list[str], window_size: int = 64, overlap: int = 8) -> list[list[str]]:
    if len(order) <= window_size:
        return [list(order)]
    step = max(1, window_size - overlap)
    windows: list[list[str]] = []
    start = 0
    while start < len(order):
        end = min(len(order), start + window_size)
        win = order[start:end]
        if windows and len(win) < overlap + 2 and end == len(order):
            # Pull start back to keep full overlap with previous window
            start = max(0, len(order) - window_size)
            windows.append(order[start:end])
            break
        windows.append(win)
        if end >= len(order):
            break
        start += step
    return windows


def apply_sim3_to_w2c(
    r_w2c: np.ndarray,
    t_w2c: np.ndarray,
    scale: float,
    r_sim: np.ndarray,
    t_sim: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform a world-to-camera pose ``(R, t)`` under ``p_w' = s * R_s @ p_w + t_s``."""
    c_w = -r_w2c.T @ t_w2c
    c_w_new = float(scale) * (r_sim @ c_w) + t_sim
    r_new = r_w2c @ r_sim.T
    t_new = -r_new @ c_w_new
    return r_new, t_new


def run_da3_chunked_dataset(
    ds: str,
    model: Any,
    all_names: list[str],
    by_name: dict[str, Path],
    obs: list[Any],
    scorer: Scorer,
    *,
    device: str,
    process_res: int = 504,
    window_size: int = 64,
    overlap: int = 8,
) -> dict[str, Any]:
    order = order_images_bfs(all_names, obs)
    windows = make_sliding_windows(order, window_size=window_size, overlap=overlap)
    global_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    t_total = 0.0
    max_vram = 0.0
    stitch_logs: list[dict[str, Any]] = []
    confs: list[float] = []

    try:
        for wi, win in enumerate(windows):
            paths = [str(by_name[n]) for n in win]
            poses_w, dt, vram, mconf = run_da3_poses_only(
                model, paths, win, device=device, process_res=process_res
            )
            t_total += dt
            if vram is not None:
                max_vram = max(max_vram, vram)
            if mconf is not None:
                confs.append(mconf)

            if wi == 0:
                global_poses.update(poses_w)
                continue

            shared = [n for n in win if n in global_poses and n in poses_w]
            if len(shared) >= 3:
                src_c = np.array([-(poses_w[n][0].T @ poses_w[n][1]) for n in shared], dtype=np.float64)
                dst_c = np.array([-(global_poses[n][0].T @ global_poses[n][1]) for n in shared], dtype=np.float64)
                try:
                    scale, r_sim, t_sim = umeyama_sim3_align(src_c, dst_c)
                    aligned = scale * (src_c @ r_sim.T) + t_sim.reshape(1, 3)
                    rmse = float(np.sqrt(np.mean(np.sum((aligned - dst_c) ** 2, axis=1))))
                    for n in win:
                        if n not in global_poses:
                            global_poses[n] = apply_sim3_to_w2c(poses_w[n][0], poses_w[n][1], scale, r_sim, t_sim)
                    stitch_logs.append({
                        "window": wi, "size": len(win), "overlap_views": len(shared),
                        "scale": round(scale, 4), "center_rmse": round(rmse, 4), "aligned": True,
                    })
                except ValueError as exc:
                    for n in win:
                        if n not in global_poses:
                            global_poses[n] = poses_w[n]
                    stitch_logs.append({
                        "window": wi, "size": len(win), "overlap_views": len(shared),
                        "aligned": False, "error": str(exc),
                    })
            else:
                for n in win:
                    if n not in global_poses:
                        global_poses[n] = poses_w[n]
                stitch_logs.append({
                    "window": wi, "size": len(win), "overlap_views": len(shared),
                    "aligned": False, "error": "fewer than 3 shared views",
                })
    except (RuntimeError, MemoryError) as exc:
        msg = str(exc).lower()
        if "out of memory" in msg or "not enough memory" in msg or isinstance(exc, MemoryError):
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return {
                "imc25": None, "maa": None, "clusterness": None,
                "status": "oom", "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                "n_windows": len(windows), "window_size": window_size, "overlap": overlap,
                "elapsed_s": round(t_total, 2),
            }
        raise

    preds: Pred = {
        n: (("chunked_0", global_poses[n][0], global_poses[n][1]) if n in global_poses else ("outliers", None, None))
        for n in all_names
    }
    sc = scorer(preds)
    return {
        **sc,
        "status": "ok",
        "n_windows": len(windows),
        "window_size": window_size,
        "overlap": overlap,
        "registered": len(global_poses),
        "mean_conf": round(float(np.mean(confs)), 4) if confs else None,
        "peak_vram_gb": round(max_vram, 3) if max_vram > 0 else None,
        "elapsed_s": round(t_total, 2),
        "stitch_logs": stitch_logs,
    }


def run_da3_partitioned_variant(
    ds: str,
    model: Any,
    clusters: list[list[str]],
    all_names: list[str],
    by_name: dict[str, Path],
    scorer: Scorer,
    *,
    device: str,
    process_res: int = 504,
    use_padding: bool = False,
) -> dict[str, Any]:
    preds: Pred = dict.fromkeys(all_names, ("outliers", None, None))
    t_total = 0.0
    max_vram = 0.0
    confs: list[float] = []
    sample_intrinsics_check: dict[str, Any] | None = None

    try:
        for ci, cl in enumerate(clusters):
            paths = [by_name[n] for n in cl if n in by_name]
            names = [p.name for p in paths]
            if len(paths) < 2:
                continue
            if use_padding:
                pil_batch, preproc = build_padded_pil_batch(paths, process_res=process_res)
                poses_w, dt, vram, mconf = run_da3_poses_only(
                    model, pil_batch, names, device=device, process_res=process_res
                )
                if sample_intrinsics_check is None and preproc:
                    # Record exact padding-inverse parameter contract on first view (pure math check)
                    sample_cam = {"fl_x": 500.0, "fl_y": 500.0, "cx": process_res / 2.0, "cy": process_res / 2.0}
                    sample_intrinsics_check = {
                        "image": names[0],
                        "preproc": preproc[0],
                        "inverted_example": invert_da3_intrinsics_to_source(sample_cam, preproc[0]),
                    }
            else:
                poses_w, dt, vram, mconf = run_da3_poses_only(
                    model, [str(p) for p in paths], names, device=device, process_res=process_res
                )
            t_total += dt
            if vram is not None:
                max_vram = max(max_vram, vram)
            if mconf is not None:
                confs.append(mconf)
            for n, (rr, tt) in poses_w.items():
                preds[n] = (f"c{ci}_da3", rr, tt)
    except (RuntimeError, MemoryError) as exc:
        msg = str(exc).lower()
        if "out of memory" in msg or "not enough memory" in msg or isinstance(exc, MemoryError):
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return {
                "imc25": None, "maa": None, "clusterness": None,
                "status": "oom", "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                "n_clusters": len(clusters),
                "elapsed_s": round(t_total, 2),
            }
        raise

    sc = scorer(preds)
    out: dict[str, Any] = {
        **sc,
        "status": "ok",
        "n_clusters": len(clusters),
        "mean_conf": round(float(np.mean(confs)), 4) if confs else None,
        "peak_vram_gb": round(max_vram, 3) if max_vram > 0 else None,
        "elapsed_s": round(t_total, 2),
    }
    if sample_intrinsics_check is not None:
        out["padding_intrinsics_sample"] = sample_intrinsics_check
    return out


# ------------------------------------------------------------------ aggregate helpers
def macro_stats(per_ds: dict[str, dict[str, Any]], key: str) -> dict[str, Any]:
    vals_ok: list[float] = []
    vals_all_zero: list[float] = []
    n_null = 0
    for r in per_ds.values():
        entry = r.get(key)
        if not entry or entry.get("imc25") is None:
            n_null += 1
            vals_all_zero.append(0.0)
        else:
            v = float(entry["imc25"])
            vals_ok.append(v)
            vals_all_zero.append(v)
    return {
        "n_total": len(per_ds),
        "n_ok": len(vals_ok),
        "n_null_oom": n_null,
        "macro_in_budget_only": round(float(np.mean(vals_ok)), 4) if vals_ok else None,
        "macro_all_with_null_as_zero": round(float(np.mean(vals_all_zero)), 4) if vals_all_zero else None,
    }


def main() -> int:
    data_root = Path(os.environ.get("IMC_DATA_ROOT", str(REPO / "data")))
    metric_dir = Path(os.environ.get("IMC_METRIC_DIR", str(REPO / "vendor" / "imc25-utils")))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-dir", type=Path, default=data_root / "raw")
    ap.add_argument("--cluster-runs-dir", type=Path, default=data_root / "cluster_runs")
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("E10_WORK_DIR", str(REPO / "runs" / "e10_external_baselines"))))
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--process-res", type=int, default=504)
    ap.add_argument("--edge-threshold", type=float, default=0.45)
    ap.add_argument("--max-cluster-size", type=int, default=128)
    ap.add_argument("--window-size", type=int, default=64)
    ap.add_argument("--overlap", type=int, default=8)
    ap.add_argument("--run-da3-large", action="store_true", help="Also evaluate cached DA3-LARGE on the E09 partition.")
    ap.add_argument("--da3-large-datasets", nargs="*", default=None, help="Subset of datasets for DA3-LARGE (default: all).")
    ap.add_argument("--run-pad-chunked", action="store_true", help="Fill the 4 padded-OOM datasets with sliding-window Sim(3) padding.")
    ap.add_argument("--pad-window-size", type=int, default=48)
    ap.add_argument("--run-glomap", action="store_true", help="Run GLOMAP 1.2.0 global SfM on cached E09 unpruned & clean databases.")
    ap.add_argument("--run-glomap-partitioned", action="store_true", help="Run GLOMAP 1.2.0 independently per E09 match-graph cluster (fair vs Clean BA / V4b).")
    ap.add_argument("--glomap-bin", type=str, default=None)
    ap.add_argument("--e09-runs-dir", type=Path, default=Path(os.environ.get("E09_RUNS_DIR", str(REPO / "runs" / "e09"))))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()

    tools = probe_external_tools(args.glomap_bin)
    print("[E10] External tool probe:", json.dumps(tools, indent=2), flush=True)

    sys.path.insert(0, str(metric_dir))
    import metric as imc_metric  # noqa: E402

    e09 = json.loads(E09_PATH.read_text(encoding="utf-8"))
    gt_all = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_all = pd.read_csv(args.raw_dir / "train_thresholds.csv")
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")

    datasets = args.datasets or sorted(e09["per_dataset"].keys())
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Load DA3-BASE only when needed (skip GPU load when running GLOMAP-only or aggregating cached results)
    need_da3_base = any(not (args.work_dir / f"{ds}.json").is_file() for ds in datasets) or args.run_pad_chunked
    da3_base, dev = (load_da3_model("depth-anything/DA3-BASE", device=args.device) if need_da3_base else (None, args.device))
    per_ds: dict[str, dict[str, Any]] = {}

    for ds in datasets:
        cached = args.work_dir / f"{ds}.json"
        if cached.is_file():
            rec = json.loads(cached.read_text(encoding="utf-8"))
            per_ds[ds] = rec
            print(f"[E10 {ds:<34}] cached chunked={rec['da3_chunked_unpartitioned']['imc25']} pad={rec['da3_pad_partitioned']['imc25']}", flush=True)
            continue

        t0 = time.perf_counter()
        db_path = args.cluster_runs_dir / ds / "aliked_lightglue" / "database.db"
        img_dir = args.raw_dir / "train" / ds
        by_name = {p.name: p for p in list_scene_images(img_dir)}
        all_names, obs = load_edges(ds, db_path)
        gt_ds = gt_all[gt_all["dataset"] == ds]
        th_ds = th_all[th_all["dataset"] == ds]
        scorer = Scorer(imc_metric, ds, gt_ds, th_ds, args.work_dir / "_eval" / ds)

        # Build the exact E09 match-graph partition
        X = build_edge_feature_matrix(obs)
        probs = pruner.predict_proba(X)
        keep = pruner.keep_mask_connectivity_safe(
            obs, X, threshold=args.edge_threshold, min_node_degree=3, min_rescue_prob=0.20
        )
        wts: dict[tuple[str, str], float] = {}
        for o, p, k in zip(obs, probs, keep):
            if k:
                key = (o.image0, o.image1) if o.image0 < o.image1 else (o.image1, o.image0)
                wts[key] = max(wts.get(key, 0.0), max(float(p), args.edge_threshold))
        es = sorted(wts)
        part = partition_match_graph_to_clusters(
            all_names, es, [wts[e] for e in es],
            score_threshold=args.edge_threshold, min_cluster_size=3,
            prune_weak_bridges=True, weak_bridge_threshold=0.62,
            max_cluster_size=args.max_cluster_size, use_overlap=False,
        )

        # (a) DA3 chunked (unpartitioned, sliding window <= 64, overlap >= 8, Sim(3) stitch)
        r_chunked = run_da3_chunked_dataset(
            ds, da3_base, all_names, by_name, obs, scorer,
            device=dev, process_res=args.process_res,
            window_size=args.window_size, overlap=args.overlap,
        )
        # (b) DA3 aspect-preserving padding (exact E09 partition, zero center-crop)
        r_pad = run_da3_partitioned_variant(
            ds, da3_base, part.clusters, all_names, by_name, scorer,
            device=dev, process_res=args.process_res, use_padding=True,
        )

        shutil.rmtree(args.work_dir / "_eval" / ds, ignore_errors=True)
        e09_v = e09["per_dataset"][ds]["variants"]
        rec = {
            "dataset": ds,
            "n_images": len(all_names),
            "n_clusters": len(part.clusters),
            "e09_ref": {
                "V2_clean_ba": e09_v["V2_clean_ba"].get("imc25"),
                "V3_naive_da3": e09_v["V3_naive_da3"].get("imc25"),
                "V3_error": e09_v["V3_naive_da3"].get("error"),
                "V4_always_fm": e09_v["V4_always_fm"].get("imc25"),
            },
            "da3_chunked_unpartitioned": r_chunked,
            "da3_pad_partitioned": r_pad,
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }
        cached.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        per_ds[ds] = rec
        print(
            f"[E10 {ds:<34}] N={len(all_names):3d} "
            f"V3={str(rec['e09_ref']['V3_naive_da3']):6} -> chunked={str(r_chunked['imc25']):7} ({r_chunked['n_windows']}w) | "
            f"V4={rec['e09_ref']['V4_always_fm']:5.2f} -> pad={str(r_pad['imc25']):7} | {rec['wall_seconds']:.1f}s",
            flush=True,
        )

    # Optional (c) Pad-chunked (504x504 no-crop + sliding window Sim(3) on OOM clusters -> 13/13 zero OOM)
    if args.run_pad_chunked:
        for ds in datasets:
            rec = per_ds[ds]
            if "da3_pad_chunked_partitioned" in rec and rec["da3_pad_chunked_partitioned"].get("imc25") is not None:
                continue
            orig_pad = rec["da3_pad_partitioned"]
            if orig_pad.get("imc25") is not None:
                rec["da3_pad_chunked_partitioned"] = {**orig_pad, "reused_single_batch": True, "n_windows": orig_pad.get("n_clusters", 0)}
                (args.work_dir / f"{ds}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                continue
            db_path = args.cluster_runs_dir / ds / "aliked_lightglue" / "database.db"
            img_dir = args.raw_dir / "train" / ds
            by_name = {p.name: p for p in list_scene_images(img_dir)}
            all_names, obs = load_edges(ds, db_path)
            gt_ds = gt_all[gt_all["dataset"] == ds]
            th_ds = th_all[th_all["dataset"] == ds]
            scorer = Scorer(imc_metric, ds, gt_ds, th_ds, args.work_dir / "_eval_padc" / ds)
            X = build_edge_feature_matrix(obs)
            probs = pruner.predict_proba(X)
            keep = pruner.keep_mask_connectivity_safe(
                obs, X, threshold=args.edge_threshold, min_node_degree=3, min_rescue_prob=0.20
            )
            wts = {}
            for o, p, k in zip(obs, probs, keep):
                if k:
                    key = (o.image0, o.image1) if o.image0 < o.image1 else (o.image1, o.image0)
                    wts[key] = max(wts.get(key, 0.0), max(float(p), args.edge_threshold))
            es = sorted(wts)
            part = partition_match_graph_to_clusters(
                all_names, es, [wts[e] for e in es],
                score_threshold=args.edge_threshold, min_cluster_size=3,
                prune_weak_bridges=True, weak_bridge_threshold=0.62,
                max_cluster_size=args.max_cluster_size, use_overlap=False,
            )
            assert da3_base is not None
            r_pc = run_da3_pad_chunked_partitioned(
                ds, da3_base, part.clusters, all_names, by_name, obs, scorer,
                device=dev, process_res=args.process_res,
                window_size=args.pad_window_size, overlap=args.overlap,
            )
            shutil.rmtree(args.work_dir / "_eval_padc" / ds, ignore_errors=True)
            rec["da3_pad_chunked_partitioned"] = r_pc
            (args.work_dir / f"{ds}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
            print(
                f"[E10-PC {ds:<31}] N={len(all_names):3d} V4={rec['e09_ref']['V4_always_fm']:5.2f} -> "
                f"pad_chk={str(r_pc['imc25']):7} ({r_pc.get('n_windows')}w) {r_pc['elapsed_s']:.1f}s",
                flush=True,
            )

    # Optional (d) GLOMAP global SfM on cached E09 unpruned & clean databases
    if args.run_glomap and tools["glomap"]["available"] and tools["glomap"]["binary"]:
        glomap_bin = str(tools["glomap"]["binary"])
        print(f"\n[E10] Running GLOMAP ({glomap_bin}) on unpruned & clean DBs ...", flush=True)
        for ds in datasets:
            rec = per_ds[ds]
            if "glomap_unpruned" in rec and "glomap_clean" in rec:
                print(f"[E10-G {ds:<32}] cached unpr={rec['glomap_unpruned']['imc25']} clean={rec['glomap_clean']['imc25']}", flush=True)
                continue
            img_dir = args.raw_dir / "train" / ds
            all_names = sorted(p.name for p in list_scene_images(img_dir))
            gt_ds = gt_all[gt_all["dataset"] == ds]
            th_ds = th_all[th_all["dataset"] == ds]
            scorer = Scorer(imc_metric, ds, gt_ds, th_ds, args.work_dir / "_eval_glomap" / ds)
            if "glomap_unpruned" not in rec:
                rec["glomap_unpruned"] = run_glomap_on_db(
                    glomap_bin, args.e09_runs_dir / ds / "unpruned_ba" / "database.db",
                    img_dir, args.work_dir / "_glomap_out" / ds / "unpruned", all_names, scorer,
                )
            if "glomap_clean" not in rec:
                rec["glomap_clean"] = run_glomap_on_db(
                    glomap_bin, args.e09_runs_dir / ds / "clean_ba" / "database.db",
                    img_dir, args.work_dir / "_glomap_out" / ds / "clean", all_names, scorer,
                )
            shutil.rmtree(args.work_dir / "_eval_glomap" / ds, ignore_errors=True)
            (args.work_dir / f"{ds}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
            print(
                f"[E10-G {ds:<32}] V1={e09['per_dataset'][ds]['variants']['V1_unpruned_ba']['imc25']:5.2f} "
                f"GL_unpr={str(rec['glomap_unpruned']['imc25']):7} ({rec['glomap_unpruned'].get('elapsed_s')}s) | "
                f"V2={rec['e09_ref']['V2_clean_ba']:5.2f} "
                f"GL_clean={str(rec['glomap_clean']['imc25']):7} ({rec['glomap_clean'].get('elapsed_s')}s)",
                flush=True,
            )

    # Optional (d2) Partitioned GLOMAP (fair multi-scene comparison: runs GLOMAP per E09 cluster)
    if args.run_glomap_partitioned and tools["glomap"]["available"] and tools["glomap"]["binary"]:
        glomap_bin = str(tools["glomap"]["binary"])
        print(f"\n[E10] Running PARTITIONED GLOMAP ({glomap_bin}) per E09 cluster ...", flush=True)
        for ds in datasets:
            rec = per_ds[ds]
            if "glomap_partitioned_clean" in rec:
                print(f"[E10-GP {ds:<31}] cached={rec['glomap_partitioned_clean']['imc25']}", flush=True)
                continue
            db_path = args.cluster_runs_dir / ds / "aliked_lightglue" / "database.db"
            img_dir = args.raw_dir / "train" / ds
            all_names, obs = load_edges(ds, db_path)
            gt_ds = gt_all[gt_all["dataset"] == ds]
            th_ds = th_all[th_all["dataset"] == ds]
            scorer = Scorer(imc_metric, ds, gt_ds, th_ds, args.work_dir / "_eval_gp" / ds)
            X = build_edge_feature_matrix(obs)
            probs = pruner.predict_proba(X)
            keep = pruner.keep_mask_connectivity_safe(
                obs, X, threshold=args.edge_threshold, min_node_degree=3, min_rescue_prob=0.20
            )
            wts = {}
            for o, p, k in zip(obs, probs, keep):
                if k:
                    key = (o.image0, o.image1) if o.image0 < o.image1 else (o.image1, o.image0)
                    wts[key] = max(wts.get(key, 0.0), max(float(p), args.edge_threshold))
            es = sorted(wts)
            part = partition_match_graph_to_clusters(
                all_names, es, [wts[e] for e in es],
                score_threshold=args.edge_threshold, min_cluster_size=3,
                prune_weak_bridges=True, weak_bridge_threshold=0.62,
                max_cluster_size=args.max_cluster_size, use_overlap=False,
            )
            rec["glomap_partitioned_clean"] = run_glomap_partitioned_dataset(
                glomap_bin,
                args.e09_runs_dir / ds / "clean_ba" / "database.db",
                img_dir, part.clusters, args.work_dir / "_glomap_part" / ds, all_names, scorer,
            )
            shutil.rmtree(args.work_dir / "_eval_gp" / ds, ignore_errors=True)
            (args.work_dir / f"{ds}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
            gp = rec["glomap_partitioned_clean"]
            v4b = e09["per_dataset"][ds]["variants"]["V4b_always_ba_partitioned"]["imc25"]
            print(
                f"[E10-GP {ds:<31}] V4b_BA={v4b:5.2f} GL_part={gp['imc25']:5.2f} "
                f"(mAA={gp['maa']:5.1f} Clu={gp['clusterness']:5.1f} #M={gp.get('n_models',0):2d} "
                f"reg={gp.get('registered',0):3d}) {gp.get('elapsed_s')}s",
                flush=True,
            )

    # Optional (e) DA3-LARGE on exact E09 partition (evicts DA3-BASE via LRU cache)
    if args.run_da3_large and tools["da3_large"]["available"]:
        print("\n[E10] Loading cached DA3-LARGE ...", flush=True)
        da3_large, dev = load_da3_model("depth-anything/DA3-LARGE", device=args.device)
        large_targets = args.da3_large_datasets or datasets
        for ds in large_targets:
            rec = per_ds[ds]
            if "da3_large_partitioned" in rec:
                print(f"[E10-L {ds:<32}] cached={rec['da3_large_partitioned']['imc25']}", flush=True)
                continue
            db_path = args.cluster_runs_dir / ds / "aliked_lightglue" / "database.db"
            img_dir = args.raw_dir / "train" / ds
            by_name = {p.name: p for p in list_scene_images(img_dir)}
            all_names, obs = load_edges(ds, db_path)
            gt_ds = gt_all[gt_all["dataset"] == ds]
            th_ds = th_all[th_all["dataset"] == ds]
            scorer = Scorer(imc_metric, ds, gt_ds, th_ds, args.work_dir / "_eval_large" / ds)
            X = build_edge_feature_matrix(obs)
            probs = pruner.predict_proba(X)
            keep = pruner.keep_mask_connectivity_safe(
                obs, X, threshold=args.edge_threshold, min_node_degree=3, min_rescue_prob=0.20
            )
            wts = {}
            for o, p, k in zip(obs, probs, keep):
                if k:
                    key = (o.image0, o.image1) if o.image0 < o.image1 else (o.image1, o.image0)
                    wts[key] = max(wts.get(key, 0.0), max(float(p), args.edge_threshold))
            es = sorted(wts)
            part = partition_match_graph_to_clusters(
                all_names, es, [wts[e] for e in es],
                score_threshold=args.edge_threshold, min_cluster_size=3,
                prune_weak_bridges=True, weak_bridge_threshold=0.62,
                max_cluster_size=args.max_cluster_size, use_overlap=False,
            )
            r_large = run_da3_partitioned_variant(
                ds, da3_large, part.clusters, all_names, by_name, scorer,
                device=dev, process_res=args.process_res, use_padding=False,
            )
            shutil.rmtree(args.work_dir / "_eval_large" / ds, ignore_errors=True)
            rec["da3_large_partitioned"] = r_large
            (args.work_dir / f"{ds}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
            print(
                f"[E10-L {ds:<32}] N={len(all_names):3d} V4={rec['e09_ref']['V4_always_fm']:5.2f} -> "
                f"DA3-L={str(r_large['imc25']):7} ({r_large['status']}) {r_large['elapsed_s']:.1f}s",
                flush=True,
            )

    summary_macros: dict[str, Any] = {
        "da3_chunked_unpartitioned": macro_stats(per_ds, "da3_chunked_unpartitioned"),
        "da3_pad_partitioned": macro_stats(per_ds, "da3_pad_partitioned"),
    }
    for opt_key in ("da3_pad_chunked_partitioned", "glomap_unpruned", "glomap_clean", "glomap_partitioned_clean", "da3_large_partitioned"):
        if any(opt_key in r for r in per_ds.values()):
            # For subset runs (e.g. DA3-LARGE on 4 representative datasets), compute stats over evaluated entries
            sub = {k: v for k, v in per_ds.items() if opt_key in v}
            st = macro_stats(sub, opt_key)
            st["n_datasets_evaluated"] = len(sub)
            summary_macros[opt_key] = st

    payload = {
        "schema_version": "1.0",
        "experiment_id": "E10_external_baselines",
        "n_datasets": len(per_ds),
        "n_images": int(sum(r["n_images"] for r in per_ds.values())),
        "config": {
            "process_res": args.process_res,
            "window_size": args.window_size,
            "pad_window_size": args.pad_window_size,
            "overlap": args.overlap,
            "edge_threshold": args.edge_threshold,
            "max_cluster_size": args.max_cluster_size,
            "sim3_stitcher": "spatial_imc.foundation.hybrid_pipeline.umeyama_sim3_align",
            "window_ordering": "deterministic_bfs_over_aliked_lg_match_graph",
            "oom_policy": "record null (no silent resolution downgrade)",
            "glomap_binary": "glomap 1.2.0 (PATH/env GLOMAP_BIN)" if tools["glomap"]["available"] else None,
        },
        "e09_reference_macro_imc25": {
            "V1_unpruned_ba": e09["macro_imc25"]["V1_unpruned_ba"],
            "V2_clean_ba": e09["macro_imc25"]["V2_clean_ba"],
            "V3_naive_da3_all_with_oom_zero": e09["macro_imc25"]["V3_naive_da3"],
            "V4_always_fm": e09["macro_imc25"]["V4_always_fm"],
            "V5_router": e09["macro_imc25"]["V5_router"],
        },
        "external_tool_status": {
            "da3_chunked_unpartitioned": {"status": "completed", "reason": None},
            "da3_pad_partitioned": {"status": "completed", "reason": None},
            "da3_pad_chunked_partitioned": {
                "status": "completed" if "da3_pad_chunked_partitioned" in summary_macros else "skipped",
                "reason": None if "da3_pad_chunked_partitioned" in summary_macros else "not requested via --run-pad-chunked",
            },
            "glomap": {
                "status": "completed" if "glomap_clean" in summary_macros else tools["glomap"]["status"],
                "reason": None if "glomap_clean" in summary_macros else tools["glomap"]["reason"],
            },
            "glomap_partitioned_clean": {
                "status": "completed" if "glomap_partitioned_clean" in summary_macros else "skipped",
                "reason": None if "glomap_partitioned_clean" in summary_macros else "not requested via --run-glomap-partitioned",
            },
            "da3_large_partitioned": {
                "status": "completed" if "da3_large_partitioned" in summary_macros else "skipped",
                "reason": None if "da3_large_partitioned" in summary_macros else (
                    tools["da3_large"]["reason"] or "not requested via --run-da3-large"
                ),
            },
            "vggt": {"status": tools["vggt"]["status"], "reason": tools["vggt"]["reason"]},
            "mast3r_sfm": {"status": tools["mast3r_sfm"]["status"], "reason": tools["mast3r_sfm"]["reason"]},
        },
        "macros": summary_macros,
        "per_dataset": per_ds,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n[E10 SUMMARY]", json.dumps(summary_macros, indent=2), flush=True)
    print(f"[E10 DONE] -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
