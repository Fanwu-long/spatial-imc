"""E29: Pre-registered Pure Hardware-GT Multi-Scene External Validation & VGGT-1B Completion.

Zero COLMAP pseudo-GT: all 12 physical scenes across 4 mutually disjoint collections derive
strictly from optical motion-capture (TUM RGB-D Vicon/MotionAnalysis) or RGB-D KinectFusion
hardware tracking (Microsoft 7-Scenes), with 12 singleton multi-source OOD distractors per
collection (0% overlap with IMC25, E21 ETH3D, or E24).

Also completes VGGT-1B unpartitioned vs. partitioned evaluation across ETH3D (3) + E24 (5)
so all 12 external collections (ETH3D 3 + E24 5 + E29 4 = 1,142 images) have complete
VGGT-1B numbers alongside DA3, Pi3, GLOMAP 1.2.0, and BA baselines.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import gc
import io
import json
from pathlib import Path
import random
import shutil
import sqlite3
import sys
import tarfile
import tempfile
from typing import Any
import zipfile

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.transform import Rotation

from research.studies.e24_external import _models_dir_to_preds, _score_preds
from research.studies.e28_glomap_fix_and_sensitivity import _recover_clusters_from_clean_db
from research.studies.external_baselines import run_glomap_on_db, run_glomap_partitioned_dataset
from spatial_imc.config import get_settings
from spatial_imc.diagnostics.fold import detect_fold_for_model
from spatial_imc.diagnostics.pose_audit import _load_model_rots, audit_rotations
from spatial_imc.foundation.backends import DA3Backend, Pi3Backend, PoseMap, VGGTBackend
from spatial_imc.graph_ml.edge_pruner import (
    EdgeObservation,
    MatchGraphEdgePruner,
    build_edge_feature_matrix,
)
from spatial_imc.reconstruction.cluster_benchmark import (
    run_aliked_lightglue_scene,
    run_colmap_sift_scene,
    run_pruned_sfm_from_db,
)
from spatial_imc.retrieval.dinov2_retriever import VisualRetriever

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PREREG = REPO / "experiments" / "E29.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e29_hardware_gt.json"
STRIDE = 2147483647

SCENE_ARCHIVE_MAP: dict[str, tuple[str, str]] = {
    "tum_fr1_desk": ("tum", "freiburg1_desk.tgz"),
    "tum_fr2_pioneer_360": ("tum", "freiburg2_pioneer_360.tgz"),
    "tum_fr3_cabinet": ("tum", "freiburg3_cabinet.tgz"),
    "tum_fr3_long_office": ("tum", "freiburg3_long_office_household.tgz"),
    "tum_fr2_desk": ("tum", "freiburg2_desk.tgz"),
    "tum_fr1_room": ("tum", "freiburg1_room.tgz"),
    "tum_fr3_teddy": ("tum", "freiburg3_teddy.tgz"),
    "7s_stairs": ("7scenes", "stairs.zip"),
    "7s_chess": ("7scenes", "chess.zip"),
    "7s_fire": ("7scenes", "fire.zip"),
    "7s_heads": ("7scenes", "heads.zip"),
    "7s_pumpkin": ("7scenes", "pumpkin.zip"),
}

SINGLETON_OOD_SCENE_DIRS: tuple[str, ...] = (
    "eth3d_electro",
    "eth3d_facade",
    "eth3d_playground",
    "mip360_bicycle",
    "mip360_bonsai",
    "mip360_counter",
    "mip360_flowers",
    "mip360_garden",
    "mip360_kitchen",
    "mip360_room",
    "mip360_stump",
    "mip360_treehill",
)


def _extract_tum_rgb_and_txt(tgz_path: Path, out_dir: Path) -> Path:
    with tarfile.open(tgz_path, "r:gz") as tf:
        members = tf.getmembers()
        top = members[0].name.split("/")[0]
        target = out_dir / top
        if (target / "groundtruth.txt").is_file() and (target / "rgb.txt").is_file():
            return target
        keep = [
            m
            for m in members
            if m.isfile() and (m.name.endswith(("rgb.txt", "groundtruth.txt")) or "/rgb/" in m.name)
        ]
        out_dir.mkdir(parents=True, exist_ok=True)
        for m in keep:
            tf.extract(m, path=out_dir, filter="data")
        return target


def _parse_tum_txt(path: Path) -> list[tuple[float, list[str]]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        rows.append((float(parts[0]), parts[1:]))
    rows.sort(key=lambda x: x[0])
    return rows


def _select_tum_keyframes(seq_dir: Path, n_views: int = 28, max_dt: float = 0.02) -> list[dict[str, Any]]:
    rgb_rows = _parse_tum_txt(seq_dir / "rgb.txt")
    gt_rows = _parse_tum_txt(seq_dir / "groundtruth.txt")
    gt_ts = np.array([t for t, _ in gt_rows], dtype=np.float64)
    matched: list[dict[str, Any]] = []
    for ts, rest in rgb_rows:
        idx = int(np.searchsorted(gt_ts, ts))
        best_i, best_dt = None, 1e9
        for cand in (idx - 1, idx):
            if 0 <= cand < len(gt_ts):
                dt = abs(float(gt_ts[cand]) - ts)
                if dt < best_dt:
                    best_dt, best_i = dt, cand
        if best_i is None or best_dt > max_dt:
            continue
        img_p = seq_dir / rest[0]
        if not img_p.is_file():
            continue
        vals = [float(v) for v in gt_rows[best_i][1]]
        t_c2w = np.array(vals[:3], dtype=np.float64)
        q_xyzw = np.array(vals[3:7], dtype=np.float64)
        if not (np.isfinite(t_c2w).all() and np.isfinite(q_xyzw).all() and np.linalg.norm(q_xyzw) > 1e-6):
            continue
        r_c2w = Rotation.from_quat(q_xyzw).as_matrix()
        r_w2c = r_c2w.T
        t_w2c = -(r_w2c @ t_c2w)
        matched.append({"path": img_p, "R_w2c": r_w2c, "t_w2c": t_w2c, "C_w": t_c2w})

    assert len(matched) >= n_views, f"Only {len(matched)} matched frames in {seq_dir}"
    selected: list[dict[str, Any]] = []
    for b in np.array_split(np.arange(len(matched)), n_views):
        best_m, best_sharp = None, -1.0
        step = max(1, len(b) // 6)
        for i in b[::step]:
            m = matched[int(i)]
            gray = cv2.imread(str(m["path"]), cv2.IMREAD_GRAYSCALE)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray is not None else 0.0
            if sharp > best_sharp:
                best_sharp, best_m = sharp, m
        assert best_m is not None
        selected.append(best_m)
    return selected


def _extract_7scenes_seq01(outer_zip: Path, out_dir: Path, scene_tag: str) -> Path:
    """Extract only seq-01 *.color.png and *.pose.txt from a Microsoft 7-Scenes archive."""
    target = out_dir / scene_tag / "seq-01"
    if target.is_dir() and len(list(target.glob("*.color.png"))) >= 50:
        return target
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(outer_zip, "r") as zf:
        names = zf.namelist()
        seq_zips = [n for n in names if n.lower().endswith("seq-01.zip")]
        if seq_zips:
            inner_bytes = zf.read(seq_zips[0])
            with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as izf:
                for m in izf.infolist():
                    bn = Path(m.filename).name
                    if bn.endswith((".color.png", ".pose.txt")):
                        (target / bn).write_bytes(izf.read(m.filename))
        else:
            for m in zf.infolist():
                if "seq-01" in m.filename.lower():
                    bn = Path(m.filename).name
                    if bn.endswith((".color.png", ".pose.txt")):
                        (target / bn).write_bytes(zf.read(m.filename))
    return target


def _select_7scenes_keyframes(seq_dir: Path, n_views: int = 28) -> list[dict[str, Any]]:
    color_files = sorted(seq_dir.glob("*.color.png"))
    matched: list[dict[str, Any]] = []
    for cp in color_files:
        pp = cp.with_name(cp.name.replace(".color.png", ".pose.txt"))
        if not pp.is_file():
            continue
        try:
            mat = np.loadtxt(str(pp), dtype=np.float64).reshape(4, 4)
        except Exception:
            continue
        if not np.isfinite(mat).all():
            continue
        r_c2w = mat[:3, :3]
        t_c2w = mat[:3, 3]
        # Reject invalid/degenerate 7-Scenes sentinel frames (-1.#IND / zero rotation)
        det = float(np.linalg.det(r_c2w))
        if abs(det - 1.0) > 5e-2 or float(np.linalg.norm(t_c2w)) > 1e4:
            continue
        # Orthonormalize tiny numerical drift via SVD
        u, _, vt = np.linalg.svd(r_c2w)
        r_c2w = u @ vt
        if np.linalg.det(r_c2w) < 0:
            r_c2w = -r_c2w
        r_w2c = r_c2w.T
        t_w2c = -(r_w2c @ t_c2w)
        matched.append({"path": cp, "R_w2c": r_w2c, "t_w2c": t_w2c, "C_w": t_c2w})

    assert len(matched) >= n_views, f"Only {len(matched)} valid 7-Scenes frames in {seq_dir}"
    selected: list[dict[str, Any]] = []
    for b in np.array_split(np.arange(len(matched)), n_views):
        best_m, best_sharp = None, -1.0
        step = max(1, len(b) // 6)
        for i in b[::step]:
            m = matched[int(i)]
            gray = cv2.imread(str(m["path"]), cv2.IMREAD_GRAYSCALE)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray is not None else 0.0
            if sharp > best_sharp:
                best_sharp, best_m = sharp, m
        assert best_m is not None
        selected.append(best_m)
    return selected


def _pick_singleton_ood_images(raw_scenes_dir: Path, col_idx: int, count: int = 12) -> list[Path]:
    """Pick 1 image each from `count` distinct external scenes (zero self-matching cluster)."""
    chosen: list[Path] = []
    for s_idx, sdir_name in enumerate(SINGLETON_OOD_SCENE_DIRS[:count]):
        base = raw_scenes_dir / sdir_name
        imgs = sorted(
            p
            for p in base.rglob("*")
            if p.is_file()
            and p.suffix.lower() in (".jpg", ".jpeg", ".png")
            and "images_4" not in str(p)
            and "images_8" not in str(p)
        )
        assert imgs, f"No images found in singleton OOD dir {base}"
        pick_i = (col_idx * 17 + s_idx * 3 + 5) % len(imgs)
        chosen.append(imgs[pick_i])
    return chosen


def _build_e29_collection(
    col_name: str,
    col_idx: int,
    scene_keys: list[str],
    dl_dir: Path,
    ext_dir: Path,
    raw_scenes_dir: Path,
    dump_dir: Path,
    fp: dict[str, Any],
) -> tuple[Path, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, tuple[np.ndarray, str]], dict[str, Any]]:
    img_out = dump_dir / "images"
    gt_csv = dump_dir / "gt_labels.csv"
    th_csv = dump_dir / "thresholds.csv"
    th_sens_csv = dump_dir / "thresholds_sensitivity.csv"
    meta_json = dump_dir / "dump_meta.json"

    if gt_csv.is_file() and th_csv.is_file() and th_sens_csv.is_file() and meta_json.is_file():
        gt_df = pd.read_csv(gt_csv)
        th_df = pd.read_csv(th_csv)
        th_sens_df = pd.read_csv(th_sens_csv)
        gt_rots: dict[str, tuple[np.ndarray, str]] = {}
        for _, r in gt_df.iterrows():
            raw = str(r["rotation_matrix"]).strip()
            if raw and raw.lower() != "nan" and str(r["scene"]) != "outliers":
                gt_rots[str(r["image"])] = (
                    np.asarray([float(v) for v in raw.split(";")], dtype=np.float64).reshape(3, 3),
                    str(r["scene"]),
                )
        return img_out, gt_df, th_df, th_sens_df, gt_rots, json.loads(meta_json.read_text(encoding="utf-8"))

    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    img_out.mkdir(parents=True, exist_ok=True)

    kf_cfg = fp["keyframe_selection"]
    n_v = int(kf_cfg["views_per_scene"])
    max_side = int(kf_cfg["max_image_side_px"])
    th_primary = [float(v) for v in fp["thresholds"]["primary_physical_metric_m"]]
    th_sens = [float(v) for v in fp["thresholds"]["sensitivity_physical_metric_m"]]

    records: list[dict[str, Any]] = []
    th_rows: list[dict[str, Any]] = []
    th_sens_rows: list[dict[str, Any]] = []
    scene_stats: dict[str, Any] = {}

    for skey in scene_keys:
        kind, fname = SCENE_ARCHIVE_MAP[skey]
        arch = dl_dir / fname
        assert arch.is_file(), f"Missing archive {arch}"
        if kind == "tum":
            sdir = _extract_tum_rgb_and_txt(arch, ext_dir)
            kfs = _select_tum_keyframes(sdir, n_views=n_v, max_dt=float(kf_cfg["tum_max_timestamp_diff_s"]))
        else:
            sdir = _extract_7scenes_seq01(arch, ext_dir, skey)
            kfs = _select_7scenes_keyframes(sdir, n_views=n_v)
        centers = np.stack([k["C_w"] for k in kfs], axis=0)
        dists = [float(np.linalg.norm(centers[i] - centers[j])) for i in range(len(centers)) for j in range(i + 1, len(centers))]
        med_bl = float(np.median(dists)) if dists else 1.0
        scene_stats[skey] = {"kind": kind, "n_views": len(kfs), "median_baseline_m": round(med_bl, 4)}
        th_rows.append({"dataset": col_name, "scene": skey, "thresholds": ";".join(f"{v:.6f}" for v in th_primary)})
        th_sens_rows.append({"dataset": col_name, "scene": skey, "thresholds": ";".join(f"{v:.6f}" for v in th_sens)})
        for kf in kfs:
            records.append({"src": kf["path"], "scene": skey, "R_w2c": kf["R_w2c"], "t_w2c": kf["t_w2c"]})

    ood_paths = _pick_singleton_ood_images(raw_scenes_dir, col_idx, count=12)
    for p in ood_paths:
        records.append({"src": p, "scene": "outliers", "R_w2c": None, "t_w2c": None})

    rng = random.Random(int(kf_cfg["shuffle_seed"]) + col_idx)
    rng.shuffle(records)

    gt_rows = []
    gt_rots = {}
    for idx, rec in enumerate(records):
        out_name = f"view_{idx:03d}.png"
        with Image.open(rec["src"]) as raw_im:
            im = raw_im.convert("RGB")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            im.save(img_out / out_name, format="PNG")
        if rec["R_w2c"] is not None:
            r_str = ";".join(f"{v:.10f}" for v in rec["R_w2c"].reshape(-1))
            t_str = ";".join(f"{v:.10f}" for v in rec["t_w2c"].reshape(-1))
            gt_rots[out_name] = (rec["R_w2c"], rec["scene"])
        else:
            r_str = "nan;nan;nan;nan;nan;nan;nan;nan;nan"
            t_str = "nan;nan;nan"
        gt_rows.append({
            "dataset": col_name,
            "scene": rec["scene"],
            "image": out_name,
            "rotation_matrix": r_str,
            "translation_vector": t_str,
        })

    gt_df = pd.DataFrame(gt_rows)
    th_df = pd.DataFrame(th_rows)
    th_sens_df = pd.DataFrame(th_sens_rows)
    gt_df.to_csv(gt_csv, index=False)
    th_df.to_csv(th_csv, index=False)
    th_sens_df.to_csv(th_sens_csv, index=False)
    meta = {
        "collection": col_name,
        "n_images": len(gt_rows),
        "n_scenes": len(scene_keys),
        "n_singleton_ood": len(ood_paths),
        "scenes": scene_stats,
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return img_out, gt_df, th_df, th_sens_df, gt_rots, meta


def _poses_to_preds(
    clusters: list[list[str]],
    poses_by_cluster: list[PoseMap],
    all_names: list[str],
) -> dict[str, tuple[str, np.ndarray | None, np.ndarray | None]]:
    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {}
    for ci, (cl, pmap) in enumerate(zip(clusters, poses_by_cluster)):
        cname = f"cluster_{ci}"
        for nm in cl:
            if nm in pmap and nm not in preds:
                preds[nm] = (cname, pmap[nm][0], pmap[nm][1])
    for nm in all_names:
        preds.setdefault(nm, ("outliers", None, None))
    return preds


def _load_db_obs(db_path: Path, dataset_name: str) -> tuple[list[EdgeObservation], int]:
    with closing(sqlite3.connect(str(db_path))) as con:
        imgs = {int(i): str(n) for i, n in con.execute("SELECT image_id, name FROM images").fetchall()}
        raw_m = {int(p): int(r) for p, r in con.execute("SELECT pair_id, rows FROM matches").fetchall()}
        tvg = con.execute("SELECT pair_id, rows, config FROM two_view_geometries WHERE rows > 0").fetchall()
    obs: list[EdgeObservation] = []
    for pid, inl, cfg in tvg:
        p = int(pid)
        i1, i2 = p // STRIDE, p % STRIDE
        if i1 not in imgs or i2 not in imgs:
            continue
        n1, n2 = (imgs[i1], imgs[i2]) if imgs[i1] < imgs[i2] else (imgs[i2], imgs[i1])
        rm = max(int(raw_m.get(p, int(inl))), int(inl), 1)
        obs.append(
            EdgeObservation(
                dataset=dataset_name,
                image0=n1,
                image1=n2,
                raw_matches=rm,
                inliers=int(inl),
                conf_mean=0.5,
                conf_median=0.5,
                conf_p90=0.8,
                conf_std=0.1,
                spatial_spread_0=0.5,
                spatial_spread_1=0.5,
                visual_cosine=0.5,
                geom_config=int(cfg or 2),
            )
        )
    return obs, len(imgs)


def _save_pose_cache(path: Path, poses: PoseMap) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(poses.keys())
    if not names:
        np.savez(path, names=np.array([], dtype=object), R=np.zeros((0, 3, 3)), t=np.zeros((0, 3)))
        return
    np.savez(
        path,
        names=np.array(names, dtype=object),
        R=np.stack([poses[n][0] for n in names], axis=0),
        t=np.stack([poses[n][1] for n in names], axis=0),
    )


def _load_pose_cache(path: Path) -> PoseMap:
    if not path.is_file():
        return {}
    d = np.load(path, allow_pickle=True)
    names = list(d["names"].tolist())
    r_arr, t_arr = d["R"], d["t"]
    return {str(nm): (np.asarray(r_arr[i], dtype=np.float64), np.asarray(t_arr[i], dtype=np.float64)) for i, nm in enumerate(names)}


def _run_vggt_ext8(
    vggt: VGGTBackend,
    e21_work: Path,
    e24_work: Path,
    cache_root: Path,
    imc_metric: Any,
) -> dict[str, Any]:
    """Run VGGT-1B unpartitioned vs partitioned across ETH3D (3) + E24 (5) = 8 existing external sets."""
    e21 = json.loads((REPO / "benchmarks/routing_study/e21_eth3d_ood.json").read_text(encoding="utf-8"))
    e24 = json.loads((REPO / "benchmarks/routing_study/e24_external_validation.json").read_text(encoding="utf-8"))
    fp_part = {"edge_threshold": 0.45, "partition_min_cluster_size": 3, "partition_max_cluster_size": 64}

    ext_items: list[dict[str, Any]] = []
    for col in sorted(e21["per_collection"].keys()):
        base = e21_work / col
        ext_items.append({"suite": "eth3d", "name": col, "base": base})
    for col in list(e24["per_collection"].keys()):
        base = e24_work / col
        ext_items.append({"suite": "e24", "name": col, "base": base})

    out_path = cache_root / "vggt_ext8_summary.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}

    for it in ext_items:
        col = it["name"]
        if col in existing and existing[col].get("vggt_partitioned") is not None:
            print(f"[VGGT ext8 cache] {col}: unpart={existing[col]['vggt_unpartitioned']['imc25']:.2f} part={existing[col]['vggt_partitioned']['imc25']:.2f}", flush=True)
            continue
        base = it["base"]
        img_dir = base / "dump" / "images"
        gt_df = pd.read_csv(base / "dump" / "gt_labels.csv")
        th_df = pd.read_csv(base / "dump" / "thresholds.csv")
        all_names = sorted(str(x) for x in gt_df["image"].tolist())
        all_paths = [img_dir / nm for nm in all_names]
        clusters = _recover_clusters_from_clean_db(base / "v2_clean_ba" / "database.db", all_names, fp_part)

        u_cache = cache_root / "ext8" / col / "vggt_unpart.npz"
        if u_cache.is_file():
            u_poses = _load_pose_cache(u_cache)
            u_status, u_err, u_s, u_vram = "ok", None, 0.0, 0.0
        else:
            r_u = vggt.reconstruct_cluster(all_paths, cache_root / "tmp_u", device="cuda")
            u_poses = r_u.poses_w2c if r_u.status == "ok" else {}
            if u_poses:
                _save_pose_cache(u_cache, u_poses)
            u_status, u_err, u_s, u_vram = r_u.status, r_u.error, r_u.elapsed_seconds, r_u.peak_vram_gb
        sc_u = _score_preds(_poses_to_preds([all_names], [u_poses], all_names), col, gt_df, th_df, imc_metric) if u_poses else {"imc25": 0.0, "maa": 0.0, "clusterness": 0.0, "n_reg": 0}

        p_poses_list: list[PoseMap] = []
        p_secs = 0.0
        p_max_vram = 0.0
        for ci, cl in enumerate(clusters):
            p_cache = cache_root / "ext8" / col / f"vggt_c{ci}.npz"
            if p_cache.is_file():
                p_poses_list.append(_load_pose_cache(p_cache))
            else:
                r_c = vggt.reconstruct_cluster([img_dir / nm for nm in cl], cache_root / f"tmp_p_{ci}", device="cuda")
                pm = r_c.poses_w2c if r_c.status == "ok" else {}
                if pm:
                    _save_pose_cache(p_cache, pm)
                p_poses_list.append(pm)
                p_secs += r_c.elapsed_seconds
                p_max_vram = max(p_max_vram, r_c.peak_vram_gb)
        sc_p = _score_preds(_poses_to_preds(clusters, p_poses_list, all_names), col, gt_df, th_df, imc_metric)

        existing[col] = {
            "suite": it["suite"],
            "n_images": len(all_names),
            "cluster_sizes": [len(c) for c in clusters],
            "vggt_unpartitioned": {**sc_u, "status": u_status, "error": u_err, "elapsed_s": round(u_s, 2), "peak_vram_gb": round(u_vram, 3)},
            "vggt_partitioned": {**sc_p, "elapsed_s": round(p_secs, 2), "max_peak_vram_gb": round(p_max_vram, 3)},
            "delta": round(sc_p["imc25"] - sc_u["imc25"], 4),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"[VGGT ext8] {col} ({it['suite']}): unpart={sc_u['imc25']:.2f} -> part={sc_p['imc25']:.2f} (delta={sc_p['imc25']-sc_u['imc25']:+.2f})", flush=True)
    return existing


def main(argv: list[str] | None = None) -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    ap.add_argument("--work-root", type=Path, default=s.runs_root / "e29_hwgt")
    ap.add_argument("--e21-work", type=Path, default=s.e21_root or (s.runs_root / "e21_eth3d_ood" / "runs"))
    ap.add_argument("--e24-work", type=Path, default=s.e24_work_root or (s.runs_root / "e24_external" / "runs"))
    ap.add_argument("--e24-raw-scenes", type=Path, default=s.resolved_e24_raw_scenes())
    ap.add_argument("--metric-dir", type=Path, default=s.resolved_metric_dir())
    ap.add_argument("--glomap-bin", type=str, default=s.glomap_bin)
    ap.add_argument("--da3-src", type=Path, default=s.resolved_da3_src())
    ap.add_argument("--pi3-src", type=Path, default=s.resolved_pi3_src())
    ap.add_argument("--pi3-ckpt", type=Path, default=s.resolved_pi3_ckpt())
    ap.add_argument("--vggt-src", type=Path, default=s.vggt_src_path)
    ap.add_argument("--vggt-ckpt", type=Path, default=s.vggt_ckpt_path)
    ap.add_argument("--only-vggt-ext8", action="store_true", help="Only run VGGT-1B on ETH3D (3) + E24 (5) and exit")
    ap.add_argument("--collections", nargs="+", default=None, help="Optional subset of E29 collections to pre-warm/cache")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    prereg = json.loads(args.prereg.read_text(encoding="utf-8"))
    fp = prereg["frozen_parameters"]
    if str(args.metric_dir) not in sys.path:
        sys.path.insert(0, str(args.metric_dir))
    import metric as imc_metric

    cache_root = args.work_root / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    vggt = VGGTBackend(
        vggt_src_path=args.vggt_src,
        vggt_ckpt_path=args.vggt_ckpt,
        max_window_views=int(fp["backends"]["VGGT"]["max_window_views"]),
        window_overlap=int(fp["backends"]["VGGT"]["window_overlap"]),
    )
    assert vggt.is_available(), f"VGGT unavailable: {vggt.unavailable_reason()}"

    print("=== [E29 Phase A] VGGT-1B completion across ETH3D (3) + E24 (5) ===", flush=True)
    ext8_vggt = _run_vggt_ext8(vggt, args.e21_work, args.e24_work, cache_root, imc_metric)
    if args.only_vggt_ext8:
        vggt.unload()
        print("[E29] --only-vggt-ext8 complete.", flush=True)
        return 0

    vggt.unload()
    gc.collect()

    dl_dir = args.work_root / "downloads"
    ext_dir = args.work_root / "extracted"
    runs_dir = args.work_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
    ood_cfg = fp["backends"]["OOD_safe_pruner"]
    fp_part = {
        "edge_threshold": float(fp["partition"]["edge_threshold"]),
        "partition_min_cluster_size": int(fp["partition"]["min_cluster_size"]),
        "partition_max_cluster_size": int(fp["partition"]["max_cluster_size"]),
    }

    col_order = list(args.collections) if args.collections else list(fp["collections"].keys())
    built: dict[str, dict[str, Any]] = {}
    retriever = VisualRetriever(device="cuda")

    # Stage 1: Build 4 collections + run SIFT, V1 BA, V2 Clean BA, OOD-Safe BA, Fold Detector, GLOMAP
    for col_idx, col_name in enumerate(col_order):
        scene_keys = list(fp["collections"][col_name]["scenes"])
        cdir = runs_dir / col_name
        print(f"\n=== [E29 Stage 1] {col_name} ({scene_keys}) ===", flush=True)
        img_dir, gt_df, th_df, th_sens_df, gt_rots, meta = _build_e29_collection(
            col_name, col_idx, scene_keys, dl_dir, ext_dir, args.e24_raw_scenes, cdir / "dump", fp
        )
        all_names = sorted(str(x) for x in gt_df["image"].tolist())

        # Hard invariant: GT vs GT == 100.00
        gt_preds = {}
        for nm in all_names:
            if nm in gt_rots:
                row = gt_df[gt_df["image"] == nm].iloc[0]
                t_vec = np.asarray([float(v) for v in str(row["translation_vector"]).split(";")], dtype=np.float64)
                gt_preds[nm] = (gt_rots[nm][1], gt_rots[nm][0], t_vec)
            else:
                gt_preds[nm] = ("outliers", None, None)
        gt_self = _score_preds(gt_preds, col_name, gt_df, th_df, imc_metric)
        assert abs(gt_self["imc25"] - 100.0) < 1e-4, f"GT self-check failed for {col_name}: {gt_self}"

        # V0 COLMAP SIFT
        v0_dir = cdir / "v0_sift"
        if not (v0_dir / "models").is_dir():
            v0_models, _ = run_colmap_sift_scene(img_dir, all_names, v0_dir, num_threads=1)
        else:
            v0_models = v0_dir / "models"
        sc_v0 = _score_preds(_models_dir_to_preds(v0_models, all_names), col_name, gt_df, th_df, imc_metric)

        # V1 Unpruned ALIKED+LG BA
        v1_dir = cdir / "v1_unpruned_ba"
        v1_db = v1_dir / "database.db"
        v1_models = v1_dir / "models"
        if not (v1_db.is_file() and v1_models.is_dir()):
            v1_models, v1_db, _, _ = run_aliked_lightglue_scene(
                col_name,
                img_dir,
                all_names,
                v1_dir,
                retriever=retriever,
                gt_scene_by_image={},
                min_score=float(fp["backends"]["ALIKED_LG_BA"]["min_score"]),
                device="cuda",
                num_threads=1,
            )
        preds_v1 = _models_dir_to_preds(v1_models, all_names)
        sc_v1 = _score_preds(preds_v1, col_name, gt_df, th_df, imc_metric)
        sc_v1_sens = _score_preds(preds_v1, col_name, gt_df, th_sens_df, imc_metric)

        # Coordinate-frame parity audit (V1 BA vs Hardware GT)
        v1_audits = []
        for d in sorted(p for p in v1_models.iterdir() if p.is_dir() and (p / "images.bin").is_file()):
            pr = _load_model_rots(d)
            scs = [gt_rots[n][1] for n in pr if n in gt_rots]
            maj = max(set(scs), key=scs.count) if scs else None
            aud = audit_rotations(pr, gt_rots, filter_scene=maj)
            v1_audits.append({
                "model": d.name,
                "n_reg": len(pr),
                "majority_scene": maj,
                "median_deg": aud.get("median_deg"),
                "frac_lt_5deg": aud.get("frac_lt_5deg"),
                "n_bad": aud.get("n_bad_images"),
                "bimodal_folded": aud.get("bimodal_folded"),
            })
        print(f"  [Coord Audit V1 vs HW-GT] {v1_audits[:4]}", flush=True)

        # V2 Clean BA (shipped 5-D pruner @ tau=0.45)
        obs, n_db_imgs = _load_db_obs(v1_db, col_name)
        X_obs = build_edge_feature_matrix(obs) if obs else np.zeros((0, 14), dtype=np.float32)
        probs = pruner.predict_proba(X_obs) if len(obs) else np.zeros((0,), dtype=np.float32)
        drop_v2 = {
            (e.image0, e.image1) if e.image0 < e.image1 else (e.image1, e.image0)
            for e, prb in zip(obs, probs)
            if float(prb) < float(fp["backends"]["V2_monotone_pruner"]["edge_threshold"])
        }
        v2_dir = cdir / "v2_clean_ba"
        v2_db = v2_dir / "database.db"
        v2_models = v2_dir / "models"
        if not (v2_db.is_file() and v2_models.is_dir()):
            v2_models, _ = run_pruned_sfm_from_db(v1_db, img_dir, all_names, v2_dir, drop_pairs=drop_v2, num_threads=1)
        preds_v2 = _models_dir_to_preds(v2_models, all_names)
        sc_v2 = _score_preds(preds_v2, col_name, gt_df, th_df, imc_metric)
        sc_v2_sens = _score_preds(preds_v2, col_name, gt_df, th_sens_df, imc_metric)

        # OOD-Safe Pruner BA (strictly GT-free)
        mask_ood, info_ood = pruner.keep_mask_ood_safe(
            obs,
            X_obs,
            num_images=max(n_db_imgs, len(all_names)),
            base_threshold=float(ood_cfg["base_threshold"]),
            relaxed_threshold=float(ood_cfg["relaxed_threshold"]),
            z_relax=float(ood_cfg["z_relax"]),
            z_skip=float(ood_cfg["z_skip"]),
            min_node_degree=int(ood_cfg["min_node_degree"]),
            min_rescue_prob=float(ood_cfg["min_rescue_prob"]),
        )
        ood_mode = str(info_ood["ood_mode"])
        if ood_mode == "skip_ood":
            ood_db, ood_models, sc_ood, sc_ood_sens = v1_db, v1_models, sc_v1, sc_v1_sens
        elif ood_mode == "standard":
            ood_db, ood_models, sc_ood, sc_ood_sens = v2_db, v2_models, sc_v2, sc_v2_sens
        else:
            drop_ood = {
                (e.image0, e.image1) if e.image0 < e.image1 else (e.image1, e.image0)
                for e, keep in zip(obs, mask_ood)
                if not keep
            }
            ood_dir = cdir / "ood_safe_ba"
            ood_db = ood_dir / "database.db"
            ood_models = ood_dir / "models"
            if not (ood_db.is_file() and ood_models.is_dir()):
                ood_models, _ = run_pruned_sfm_from_db(v1_db, img_dir, all_names, ood_dir, drop_pairs=drop_ood, num_threads=1)
            preds_ood = _models_dir_to_preds(ood_models, all_names)
            sc_ood = _score_preds(preds_ood, col_name, gt_df, th_df, imc_metric)
            sc_ood_sens = _score_preds(preds_ood, col_name, gt_df, th_sens_df, imc_metric)

        # GT-free fold detector on OOD-safe BA models/0 & V2 models/0
        fold_info = {}
        for tag, dbp, mdir in (("ood_safe_m0", ood_db, ood_models / "0"), ("v2_m0", v2_db, v2_models / "0")):
            if (mdir / "images.bin").is_file():
                fd = detect_fold_for_model(dbp, mdir)
                fold_info[tag] = {
                    "fold_detected": bool(fd.get("fold_detected")),
                    "max_loop_residual_deg": fd.get("max_loop_residual_deg"),
                    "n_folded_pred": fd.get("n_folded_pred"),
                    "elapsed_seconds": fd.get("elapsed_seconds"),
                }

        # Partition graph from OOD-safe DB (strictly GT-free!)
        clusters = _recover_clusters_from_clean_db(ood_db, all_names, fp_part)
        in_cl = {nm for cl in clusters for nm in cl}
        ood_names = [nm for nm in all_names if nm not in gt_rots]
        ood_rej = sum(1 for nm in ood_names if nm not in in_cl)

        # GLOMAP 1.2.0 unpartitioned & partitioned (with contiguous 1..N DB reindex!)
        gl_cache_path = cdir / "glomap_cache.json"
        if gl_cache_path.is_file():
            gl_cached = json.loads(gl_cache_path.read_text(encoding="utf-8"))
            sc_gl_u = gl_cached["unpart"]
            sc_gl_p = gl_cached["part"]
            gl_p_diag = gl_cached["part_diag"]
        else:
            def _gl_scorer(
                preds_in: dict[str, tuple[str, Any, Any]],
                _col: str = col_name,
                _gt: pd.DataFrame = gt_df,
                _th: pd.DataFrame = th_df,
            ) -> dict[str, Any]:
                return _score_preds(preds_in, _col, _gt, _th, imc_metric)

            gl_u_dir = cdir / "glomap_unpart"
            gl_u_res = run_glomap_on_db(args.glomap_bin, ood_db, img_dir, gl_u_dir, all_names, _gl_scorer)
            sc_gl_u = {
                "imc25": round(float(gl_u_res.get("imc25") or 0.0), 4),
                "maa": round(float(gl_u_res.get("maa") or 0.0), 4),
                "clusterness": round(float(gl_u_res.get("clusterness") or 0.0), 4),
                "n_reg": int(gl_u_res.get("registered", 0)),
            }
            gl_p_dir = cdir / "glomap_part"
            gl_p_res = run_glomap_partitioned_dataset(
                args.glomap_bin, ood_db, img_dir, clusters, gl_p_dir, all_names, _gl_scorer
            )
            sc_gl_p = {
                "imc25": round(float(gl_p_res.get("imc25") or 0.0), 4),
                "maa": round(float(gl_p_res.get("maa") or 0.0), 4),
                "clusterness": round(float(gl_p_res.get("clusterness") or 0.0), 4),
                "n_reg": int(gl_p_res.get("registered", 0)),
            }
            gl_p_diag = {k: v for k, v in gl_p_res.items() if k not in ("imc25", "maa", "clusterness")}
            gl_cache_path.write_text(
                json.dumps({"unpart": sc_gl_u, "part": sc_gl_p, "part_diag": gl_p_diag}, indent=2),
                encoding="utf-8",
            )

        print(
            f"  [BA/GLOMAP] V0={sc_v0['imc25']:.2f} V1={sc_v1['imc25']:.2f} V2={sc_v2['imc25']:.2f} "
            f"OOD_Safe({ood_mode})={sc_ood['imc25']:.2f} GLOMAP={sc_gl_u['imc25']:.2f}->{sc_gl_p['imc25']:.2f} "
            f"clusters={[len(c) for c in clusters]} ood_rej={ood_rej}/{len(ood_names)}",
            flush=True,
        )

        built[col_name] = {
            "meta": meta,
            "img_dir": img_dir,
            "gt_df": gt_df,
            "th_df": th_df,
            "th_sens_df": th_sens_df,
            "all_names": all_names,
            "clusters": clusters,
            "ood_mode": ood_mode,
            "ood_info": info_ood,
            "ood_rejected": f"{ood_rej}/{len(ood_names)}",
            "ood_rejected_count": ood_rej,
            "ood_total_count": len(ood_names),
            "gt_self_check": gt_self,
            "v1_vs_hwgt_audit": v1_audits,
            "fold_detector": fold_info,
            "scores": {
                "V0_colmap_sift": sc_v0,
                "V1_unpruned_ba": sc_v1,
                "V2_clean_ba": sc_v2,
                "OOD_safe_ba": sc_ood,
                "GLOMAP_unpartitioned": sc_gl_u,
                "GLOMAP_partitioned": sc_gl_p,
            },
            "sensitivity_005_050": {
                "V1_unpruned_ba": sc_v1_sens["imc25"],
                "V2_clean_ba": sc_v2_sens["imc25"],
                "OOD_safe_ba": sc_ood_sens["imc25"],
            },
            "glomap_part_diag": gl_p_diag,
        }

    del retriever
    gc.collect()

    # Stage 2: Feed-forward backends sequentially (1 model in VRAM at a time -> 0 OOM!)
    backend_specs = [
        (
            "DA3",
            DA3Backend(
                model_id=str(fp["backends"]["DA3"]["model_id"]),
                process_res=int(fp["backends"]["DA3"]["process_res"]),
                da3_src_path=args.da3_src,
            ),
        ),
        (
            "Pi3",
            Pi3Backend(
                pi3_src_path=args.pi3_src,
                pi3_ckpt_path=args.pi3_ckpt,
                pixel_limit=int(fp["backends"]["Pi3"]["pixel_limit"]),
                max_window_views=int(fp["backends"]["Pi3"]["max_window_views"]),
                window_overlap=int(fp["backends"]["Pi3"]["window_overlap"]),
            ),
        ),
        (
            "VGGT",
            VGGTBackend(
                vggt_src_path=args.vggt_src,
                vggt_ckpt_path=args.vggt_ckpt,
                max_window_views=int(fp["backends"]["VGGT"]["max_window_views"]),
                window_overlap=int(fp["backends"]["VGGT"]["window_overlap"]),
            ),
        ),
    ]

    for bname, be in backend_specs:
        print(f"\n=== [E29 Stage 2] Feed-forward backend: {bname} ===", flush=True)
        assert be.is_available(), f"{bname} unavailable: {be.unavailable_reason()}"
        for col_name in col_order:
            st = built[col_name]
            img_dir: Path = st["img_dir"]
            all_names: list[str] = st["all_names"]
            clusters: list[list[str]] = st["clusters"]
            gt_df, th_df, th_sens_df = st["gt_df"], st["th_df"], st["th_sens_df"]

            # Unpartitioned
            u_cache = cache_root / "hwgt" / col_name / f"{bname}_unpart.npz"
            if u_cache.is_file():
                u_poses = _load_pose_cache(u_cache)
            else:
                with tempfile.TemporaryDirectory() as td:
                    r_u = be.reconstruct_cluster([img_dir / n for n in all_names], Path(td), device="cuda")
                u_poses = r_u.poses_w2c if r_u.status == "ok" else {}
                if u_poses:
                    _save_pose_cache(u_cache, u_poses)
            preds_u = _poses_to_preds([all_names], [u_poses], all_names)
            sc_u = _score_preds(preds_u, col_name, gt_df, th_df, imc_metric) if u_poses else {"imc25": 0.0, "maa": 0.0, "clusterness": 0.0, "n_reg": 0}

            # Partitioned (OOD-safe clean graph clusters)
            p_poses: list[PoseMap] = []
            for ci, cl in enumerate(clusters):
                p_cache = cache_root / "hwgt" / col_name / f"{bname}_c{ci}.npz"
                if p_cache.is_file():
                    p_poses.append(_load_pose_cache(p_cache))
                else:
                    with tempfile.TemporaryDirectory() as td:
                        r_c = be.reconstruct_cluster([img_dir / n for n in cl], Path(td), device="cuda")
                    pm = r_c.poses_w2c if r_c.status == "ok" else {}
                    if pm:
                        _save_pose_cache(p_cache, pm)
                    p_poses.append(pm)
            preds_p = _poses_to_preds(clusters, p_poses, all_names)
            sc_p = _score_preds(preds_p, col_name, gt_df, th_df, imc_metric)
            sc_p_sens = _score_preds(preds_p, col_name, gt_df, th_sens_df, imc_metric)

            st["scores"][f"{bname}_unpartitioned"] = sc_u
            st["scores"][f"{bname}_partitioned"] = sc_p
            st["sensitivity_005_050"][f"{bname}_partitioned"] = sc_p_sens["imc25"]
            print(
                f"  [{bname}] {col_name}: unpart={sc_u['imc25']:.2f} -> part={sc_p['imc25']:.2f} "
                f"(delta={sc_p['imc25'] - sc_u['imc25']:+.2f}, mAA={sc_p['maa']:.2f}, clust={sc_p['clusterness']:.2f})",
                flush=True,
            )
        if hasattr(be, "unload"):
            be.unload()
        elif hasattr(be, "_model"):
            be._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # Aggregate macros & evaluate pre-registered acceptance gates
    method_keys = [
        "V0_colmap_sift",
        "V1_unpruned_ba",
        "V2_clean_ba",
        "OOD_safe_ba",
        "GLOMAP_unpartitioned",
        "GLOMAP_partitioned",
        "DA3_unpartitioned",
        "DA3_partitioned",
        "Pi3_unpartitioned",
        "Pi3_partitioned",
        "VGGT_unpartitioned",
        "VGGT_partitioned",
    ]
    hwgt_macros = {
        mk: round(float(np.mean([built[c]["scores"][mk]["imc25"] for c in col_order])), 4)
        for mk in method_keys
    }
    sens_keys = ["V1_unpruned_ba", "V2_clean_ba", "OOD_safe_ba", "DA3_partitioned", "Pi3_partitioned", "VGGT_partitioned"]
    hwgt_sens_macros = {
        sk: round(float(np.mean([built[c]["sensitivity_005_050"][sk] for c in col_order])), 4)
        for sk in sens_keys
    }

    # Combine VGGT across all 12 external collections (ETH3D 3 + E24 5 + E29 4)
    eth3d_cols = [c for c, v in ext8_vggt.items() if v["suite"] == "eth3d"]
    e24_cols = [c for c, v in ext8_vggt.items() if v["suite"] == "e24"]
    eth3d_vg_u = float(np.mean([ext8_vggt[c]["vggt_unpartitioned"]["imc25"] for c in eth3d_cols]))
    eth3d_vg_p = float(np.mean([ext8_vggt[c]["vggt_partitioned"]["imc25"] for c in eth3d_cols]))
    e24_vg_u = float(np.mean([ext8_vggt[c]["vggt_unpartitioned"]["imc25"] for c in e24_cols]))
    e24_vg_p = float(np.mean([ext8_vggt[c]["vggt_partitioned"]["imc25"] for c in e24_cols]))
    all12_u = [ext8_vggt[c]["vggt_unpartitioned"]["imc25"] for c in [*eth3d_cols, *e24_cols]] + [
        built[c]["scores"]["VGGT_unpartitioned"]["imc25"] for c in col_order
    ]
    all12_p = [ext8_vggt[c]["vggt_partitioned"]["imc25"] for c in [*eth3d_cols, *e24_cols]] + [
        built[c]["scores"]["VGGT_partitioned"]["imc25"] for c in col_order
    ]
    ext12_vg_u = round(float(np.mean(all12_u)), 4)
    ext12_vg_p = round(float(np.mean(all12_p)), 4)

    gate_metrics = {
        "hwgt_pi3_part_minus_unpart_macro": round(hwgt_macros["Pi3_partitioned"] - hwgt_macros["Pi3_unpartitioned"], 4),
        "hwgt_vggt_part_minus_unpart_macro": round(hwgt_macros["VGGT_partitioned"] - hwgt_macros["VGGT_unpartitioned"], 4),
        "hwgt_da3_part_minus_unpart_macro": round(hwgt_macros["DA3_partitioned"] - hwgt_macros["DA3_unpartitioned"], 4),
        "hwgt_glomap_part_minus_unpart_macro": round(hwgt_macros["GLOMAP_partitioned"] - hwgt_macros["GLOMAP_unpartitioned"], 4),
        "hwgt_ood_safe_ba_minus_v2_clean_ba": round(hwgt_macros["OOD_safe_ba"] - hwgt_macros["V2_clean_ba"], 4),
        "external12_vggt_part_minus_unpart_macro": round(ext12_vg_p - ext12_vg_u, 4),
    }

    gate_checks = {
        "hwgt_pi3_part_minus_unpart_macro > 15.0": gate_metrics["hwgt_pi3_part_minus_unpart_macro"] > 15.0,
        "hwgt_vggt_part_minus_unpart_macro > 15.0": gate_metrics["hwgt_vggt_part_minus_unpart_macro"] > 15.0,
        "hwgt_ood_safe_ba_minus_v2_clean_ba > 0.0": gate_metrics["hwgt_ood_safe_ba_minus_v2_clean_ba"] > 0.0,
        "external12_vggt_part_minus_unpart_macro > 25.0": gate_metrics["external12_vggt_part_minus_unpart_macro"] > 25.0,
    }
    decision = "accepted" if all(gate_checks.values()) else "rejected"

    per_col_out = {}
    for col_name in col_order:
        st = built[col_name]
        per_col_out[col_name] = {
            "meta": st["meta"],
            "cluster_sizes": [len(c) for c in st["clusters"]],
            "ood_mode": st["ood_mode"],
            "ood_rejected": st["ood_rejected"],
            "ood_rejected_count": st["ood_rejected_count"],
            "ood_total_count": st["ood_total_count"],
            "gt_self_check": st["gt_self_check"],
            "v1_vs_hwgt_audit": st["v1_vs_hwgt_audit"],
            "fold_detector": st["fold_detector"],
            "scores": st["scores"],
            "sensitivity_005_050": st["sensitivity_005_050"],
        }

    payload = {
        "schema_version": "1.0",
        "experiment_id": prereg["id"],
        "preregistration_release_url": "https://github.com/Fanwu-long/spatial-imc/releases/tag/e29-prereg",
        "decision": decision,
        "n_hwgt_collections": len(col_order),
        "n_hwgt_scenes": sum(len(fp["collections"][c]["scenes"]) for c in col_order),
        "n_hwgt_images": sum(built[c]["meta"]["n_images"] for c in col_order),
        "total_ood_rejected": sum(built[c]["ood_rejected_count"] for c in col_order),
        "total_ood_distractors": sum(built[c]["ood_total_count"] for c in col_order),
        "hwgt_macros": hwgt_macros,
        "hwgt_sensitivity_005_050_macros": hwgt_sens_macros,
        "vggt_external_summary": {
            "eth3d_3_unpart_macro": round(eth3d_vg_u, 4),
            "eth3d_3_part_macro": round(eth3d_vg_p, 4),
            "eth3d_3_delta": round(eth3d_vg_p - eth3d_vg_u, 4),
            "e24_5_unpart_macro": round(e24_vg_u, 4),
            "e24_5_part_macro": round(e24_vg_p, 4),
            "e24_5_delta": round(e24_vg_p - e24_vg_u, 4),
            "hwgt_4_unpart_macro": hwgt_macros["VGGT_unpartitioned"],
            "hwgt_4_part_macro": hwgt_macros["VGGT_partitioned"],
            "hwgt_4_delta": gate_metrics["hwgt_vggt_part_minus_unpart_macro"],
            "external_12_unpart_macro": ext12_vg_u,
            "external_12_part_macro": ext12_vg_p,
            "external_12_delta": gate_metrics["external12_vggt_part_minus_unpart_macro"],
        },
        "gate_metrics": gate_metrics,
        "gate_checks": gate_checks,
        "per_collection_hwgt": per_col_out,
        "per_collection_vggt_ext8": ext8_vggt,
    }
    if args.collections:
        print(f"[E29] Pre-warmed subset {col_order} into cache cleanly (full 4-set JSON not overwritten).", flush=True)
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== [E29 SUMMARY] ===", flush=True)
    print(json.dumps({"decision": decision, "hwgt_macros": hwgt_macros, "gate_metrics": gate_metrics, "vggt_external_summary": payload["vggt_external_summary"]}, indent=2), flush=True)
    print(f"[E29] Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
