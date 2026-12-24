"""E21 — Unseen Non-IMC25 Multi-Collection OOD Benchmark (ETH3D, 10 scenes, exact GT poses).

Tests Spatial-IMC's unmodified, IMC25-trained pipeline (ZERO retraining, ZERO threshold
retuning) on three completely unseen multi-scene collections built from 10 real ETH3D
DSLR scenes (Schops et al., CVPR 2017; CC BY-NC-SA 4.0) with millimeter-accurate
laser-scanned ground-truth camera poses (``dslr_calibration_jpg/images.txt``):

  1. ``eth3d_doppelganger_relief`` (96 imgs):
       relief (28) + relief_2 (28) + kicker (28) + 12 genuine cross-scene OOD distractors
       (tests real-world visual aliasing between two near-identical carved stone reliefs).
  2. ``eth3d_architecture_courtyard`` (99 imgs):
       courtyard (32) + terrace (23) + delivery_area (32) + 12 genuine cross-scene OOD distractors
       (outdoor architectural & semi-indoor multi-scene reconstruction).
  3. ``eth3d_indoor_outdoor_4scene`` (99 imgs):
       office (26) + pipes (14) + meadow (15) + terrains (32) + 12 genuine cross-scene OOD distractors
       (4-scene heterogeneous indoor + outdoor mix).

All distractors are real singletons drawn from disjoint ETH3D scenes NOT in the target
collection (0% same-scene distractor leakage), EXIF metadata is stripped (0 bytes),
max side is capped at 1600 px, portrait crops are mixed with native landscape frames,
and filenames are shuffled and anonymized.

Evaluates 6 variants per collection with the exact official IMC25 metric (``metric.py``):
  - V0_colmap_sift      (COLMAP SIFT + exhaustive matching + deterministic t=1 BA)
  - V1_unpruned_ba      (ALIKED+LightGlue without monotone pruner, deterministic t=1 BA)
  - V2_clean_ba         (Spatial-IMC shipped 5-D monotone pruner + deterministic t=1 BA)
  - V3_naive_da3        (Unpartitioned DA3-BASE over the full shuffled collection)
  - V4_partition_da3    (Spatial-IMC match-graph partition + DA3-BASE per cluster)
  - V5_router           (Spatial-IMC Router: BA if reg_ratio>=0.40 & pts>=200 else DA3)

Also runs the E19 GT-free rotational fold detector on every reconstructed V2_clean_ba
sub-model (testing OOD false-positive rate) and computes exact per-scene pairwise GT
rotation errors.

Outputs: ``benchmarks/routing_study/e21_eth3d_ood.json``.
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e21_eth3d_ood.json"
DEFAULT_THRESHOLDS = "0.025;0.05;0.1;0.2;0.5;1.0"

COLLECTIONS: dict[str, dict[str, Any]] = {
    "eth3d_doppelganger_relief": {
        "label": "ETH3D Doppelganger Relief (relief + relief_2 + kicker)",
        "targets": {"relief": 28, "relief_2": 28, "kicker": 28},
        "distractor_sources": ["meadow", "pipes", "terrains", "office", "terrace", "courtyard"],
        "n_distractors": 12,
        "seed": 101,
    },
    "eth3d_architecture_courtyard": {
        "label": "ETH3D Architecture (courtyard + terrace + delivery_area)",
        "targets": {"courtyard": 32, "terrace": 23, "delivery_area": 32},
        "distractor_sources": ["pipes", "office", "meadow", "kicker", "relief", "terrains"],
        "n_distractors": 12,
        "seed": 202,
    },
    "eth3d_indoor_outdoor_4scene": {
        "label": "ETH3D 4-Scene Mix (office + pipes + meadow + terrains)",
        "targets": {"office": 26, "pipes": 14, "meadow": 15, "terrains": 32},
        "distractor_sources": ["courtyard", "terrace", "delivery_area", "kicker", "relief", "relief_2"],
        "n_distractors": 12,
        "seed": 303,
    },
}


def _qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert COLMAP quaternion (qw, qx, qy, qz) to 3x3 world-to-camera rotation matrix."""
    qw, qx, qy, qz = [float(v) for v in qvec]
    return np.array(
        [
            [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
            [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
            [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
        ],
        dtype=np.float64,
    )


def _locate_scene_dir(scene: str, roots: list[Path]) -> Path:
    for r in roots:
        for cand in [r / scene / scene, r / scene]:
            if (cand / "dslr_calibration_jpg" / "images.txt").is_file():
                return cand
    raise FileNotFoundError(f"ETH3D scene '{scene}' not found in {[str(r) for r in roots]}")


def _load_eth3d_gt_poses(scene_dir: Path) -> dict[str, tuple[Path, np.ndarray, np.ndarray]]:
    """Parse ``dslr_calibration_jpg/images.txt`` -> {basename: (img_path, R_w2c, t_w2c)}."""
    img_txt = scene_dir / "dslr_calibration_jpg" / "images.txt"
    img_root = scene_dir / "images"
    out: dict[str, tuple[Path, np.ndarray, np.ndarray]] = {}
    lines = img_txt.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        i += 1
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) < 10:
            continue
        qvec = np.array([float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])], dtype=np.float64)
        tvec = np.array([float(parts[5]), float(parts[6]), float(parts[7])], dtype=np.float64)
        rel_name = " ".join(parts[9:])
        img_p = img_root / rel_name
        if not img_p.is_file():
            img_p = scene_dir / "images" / "dslr_images" / Path(rel_name).name
        if img_p.is_file():
            out[Path(rel_name).name] = (img_p, _qvec_to_rotmat(qvec), tvec)
        # Skip the second line (2D observations)
        if i < len(lines):
            i += 1
    return out


def _strip_resize_save(
    src_path: Path, out_path: Path, *, portrait_crop: bool = False, max_side: int = 1600, quality: int = 92
) -> tuple[int, int]:
    im = Image.open(src_path).convert("RGB")
    if portrait_crop:
        w, h = im.size
        cw = min(w, int(h * 0.72))
        x0 = (w - cw) // 2
        im = im.crop((x0, 0, x0 + cw, h))
    w, h = im.size
    if max(w, h) > max_side:
        sc = float(max_side) / float(max(w, h))
        w = max(16, int(round(w * sc)))
        h = max(16, int(round(h * sc)))
        im = im.resize((w, h), Image.Resampling.LANCZOS)
    clean = Image.new("RGB", im.size)
    clean.paste(im)
    clean.save(out_path, format="JPEG", quality=quality)
    return w, h


def build_ood_collection(
    col_name: str,
    spec: dict[str, Any],
    scene_roots: list[Path],
    out_dir: Path,
    *,
    n_portrait_per_scene: int = 4,
    max_side: int = 1600,
) -> tuple[Path, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build shuffled, EXIF-stripped OOD collection + exact GT CSV & thresholds CSV."""
    import pandas as pd

    img_dir = out_dir / "images"
    gt_csv = out_dir / "gt_labels.csv"
    th_csv = out_dir / "thresholds.csv"
    meta_json = out_dir / "dump_meta.json"

    if img_dir.is_dir() and gt_csv.is_file() and th_csv.is_file() and meta_json.is_file():
        return (
            img_dir,
            pd.read_csv(gt_csv),
            pd.read_csv(th_csv),
            json.loads(meta_json.read_text(encoding="utf-8")),
        )

    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(spec["seed"]))

    # Items: (tag, src_path, gt_scene, R_w2c | None, t_w2c | None, portrait_crop, orig_scene)
    items: list[tuple[str, Path, str, np.ndarray | None, np.ndarray | None, bool, str]] = []
    for scene, max_n in spec["targets"].items():
        sdir = _locate_scene_dir(scene, scene_roots)
        poses = _load_eth3d_gt_poses(sdir)
        names = sorted(poses.keys())
        if len(names) > max_n:
            idx = np.linspace(0, len(names) - 1, num=max_n, dtype=int)
            chosen = [names[int(i)] for i in sorted(set(int(k) for k in idx))]
        else:
            chosen = names
        for k, bn in enumerate(chosen):
            p, R, t = poses[bn]
            tag = hashlib.sha256(f"{col_name}:{scene}:{bn}".encode()).hexdigest()[:10]
            items.append((tag, p, scene, R, t, k < n_portrait_per_scene, scene))

    # Genuine cross-scene OOD distractors: 2 far-apart frames per unrelated ETH3D scene
    d_sources = list(spec["distractor_sources"])
    n_dist = int(spec["n_distractors"])
    dist_picked = 0
    for si, dscene in enumerate(d_sources):
        if dist_picked >= n_dist:
            break
        sdir = _locate_scene_dir(dscene, scene_roots)
        poses = _load_eth3d_gt_poses(sdir)
        names = sorted(poses.keys())
        need = min(2, n_dist - dist_picked)
        picks = [names[0], names[-1]] if need == 2 and len(names) >= 2 else [names[len(names) // 2]]
        for bn in picks[:need]:
            p, _, _ = poses[bn]
            tag = hashlib.sha256(f"{col_name}:ood:{dscene}:{bn}".encode()).hexdigest()[:10]
            items.append((tag, p, "outliers", None, None, (si % 2 == 0), dscene))
            dist_picked += 1

    rng.shuffle(items)
    gt_rows: list[dict[str, Any]] = []
    n_portrait = 0
    n_landscape = 0
    exif_bytes = 0
    manifest: dict[str, dict[str, Any]] = {}

    for idx, (tag, src_p, gt_scene, R, t, pcrop, orig_sc) in enumerate(items):
        fname = f"ood_{idx:04d}_{tag[:6]}.jpg"
        dst = img_dir / fname
        w, h = _strip_resize_save(src_p, dst, portrait_crop=pcrop, max_side=max_side)
        with Image.open(dst) as cim:
            exif_bytes += len(cim.info.get("exif", b""))
        if h > w:
            n_portrait += 1
        else:
            n_landscape += 1
        if gt_scene != "outliers" and R is not None and t is not None:
            r_str = ";".join(f"{float(v):.8f}" for v in R.reshape(-1))
            t_str = ";".join(f"{float(v):.8f}" for v in t.reshape(-1))
        else:
            r_str = ";".join(["nan"] * 9)
            t_str = ";".join(["nan"] * 3)
        gt_rows.append(
            {
                "dataset": col_name,
                "scene": gt_scene,
                "image": fname,
                "rotation_matrix": r_str,
                "translation_vector": t_str,
            }
        )
        manifest[fname] = {
            "gt_scene": gt_scene,
            "source_scene": orig_sc,
            "source_name": src_p.name,
            "portrait_crop": pcrop,
            "width": w,
            "height": h,
        }

    gt_df = pd.DataFrame(gt_rows)
    th_rows = [
        {"dataset": col_name, "scene": sc, "thresholds": DEFAULT_THRESHOLDS}
        for sc in sorted(spec["targets"].keys())
    ]
    th_df = pd.DataFrame(th_rows)
    gt_df.to_csv(gt_csv, index=False)
    th_df.to_csv(th_csv, index=False)

    meta = {
        "collection": col_name,
        "label": spec["label"],
        "total_images": len(gt_rows),
        "n_gt_scenes": len(spec["targets"]),
        "per_scene_counts": {s: int((gt_df["scene"] == s).sum()) for s in sorted(spec["targets"])},
        "n_gt_outliers": int((gt_df["scene"] == "outliers").sum()),
        "same_scene_distractor_leakage": 0,
        "distractor_source_scenes": d_sources,
        "n_portrait": n_portrait,
        "n_landscape": n_landscape,
        "exif_bytes_remaining": exif_bytes,
        "max_side_px": max_side,
        "thresholds_m": DEFAULT_THRESHOLDS,
        "manifest": manifest,
    }
    meta_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return img_dir, gt_df, th_df, meta


def _score_preds(
    preds: dict[str, tuple[str, Any, Any]],
    col_name: str,
    gt_df: pd.DataFrame,
    th_df: pd.DataFrame,
    imc_metric: Any,
    tmp_dir: Path,
) -> dict[str, float]:
    import pandas as pd

    tmp_dir.mkdir(parents=True, exist_ok=True)
    gt_p = tmp_dir / f"{col_name}_gt.csv"
    th_p = tmp_dir / f"{col_name}_th.csv"
    pr_p = tmp_dir / f"{col_name}_pr.csv"
    gt_df.to_csv(gt_p, index=False)
    th_df.to_csv(th_p, index=False)
    rows = []
    for img in gt_df["image"]:
        sc, R, t = preds.get(img, ("outliers", None, None))
        if sc != "outliers" and R is not None and t is not None:
            rs = ";".join(f"{float(v):.8f}" for v in np.asarray(R).reshape(-1))
            ts = ";".join(f"{float(v):.8f}" for v in np.asarray(t).reshape(-1))
        else:
            sc, rs, ts = "outliers", ";".join(["nan"] * 9), ";".join(["nan"] * 3)
        rows.append(
            {
                "dataset": col_name,
                "scene": sc,
                "image": img,
                "rotation_matrix": rs,
                "translation_vector": ts,
            }
        )
    pd.DataFrame(rows).to_csv(pr_p, index=False)
    buf = io.StringIO()
    with redirect_stdout(buf):
        res = imc_metric.score(gt_csv=str(gt_p), user_csv=str(pr_p), thresholds_csv=str(th_p), verbose=True)
    txt = buf.getvalue()
    val = float(res[0][0]) if isinstance(res, tuple) and isinstance(res[0], (tuple, list)) else float(res)
    mm = re.search(r"mAA=([0-9.]+)%,\s*clusterness=([0-9.]+)%", txt)
    return {
        "imc25": round(val, 4),
        "maa": round(float(mm.group(1)), 4) if mm else 0.0,
        "clusterness": round(float(mm.group(2)), 4) if mm else 0.0,
    }


def _run_colmap_sift_t1(image_dir: Path, work_dir: Path) -> Path:
    import pycolmap

    models_dir = work_dir / "models"
    if models_dir.is_dir() and any(models_dir.iterdir()):
        return models_dir
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "database.db"

    ext_opts = pycolmap.FeatureExtractionOptions()
    ext_opts.num_threads = 8
    pycolmap.extract_features(str(db_path), str(image_dir), extraction_options=ext_opts)
    match_opts = pycolmap.FeatureMatchingOptions()
    match_opts.num_threads = 8
    pycolmap.match_exhaustive(str(db_path), matching_options=match_opts)
    map_opts = pycolmap.IncrementalPipelineOptions()
    map_opts.num_threads = 1
    recs = pycolmap.incremental_mapping(str(db_path), str(image_dir), str(models_dir), options=map_opts)
    for k, rec in recs.items():
        out_m = models_dir / str(k)
        out_m.mkdir(parents=True, exist_ok=True)
        rec.write(str(out_m))
    return models_dir


def _pairwise_rot_audit_vs_gt(
    poses: dict[str, tuple[np.ndarray, np.ndarray, Any]],
    gt_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute per-GT-scene pairwise relative rotation errors (diagnostic only)."""
    out: dict[str, Any] = {}
    for sc, grp in gt_df.groupby("scene"):
        if sc == "outliers":
            continue
        common = []
        for _, row in grp.iterrows():
            n = str(row["image"])
            if n in poses:
                R_gt = np.array([float(x) for x in str(row["rotation_matrix"]).split(";")], dtype=np.float64).reshape(3, 3)
                R_pr = np.asarray(poses[n][0], dtype=np.float64).reshape(3, 3)
                common.append((n, R_pr, R_gt))
        if len(common) < 2:
            out[str(sc)] = {"n_reg": len(common), "n_gt": len(grp), "median_deg": None, "frac_lt_1deg": None, "frac_lt_5deg": None}
            continue
        errs = []
        for i in range(len(common)):
            _, Rpi, Rgi = common[i]
            for j in range(i + 1, len(common)):
                _, Rpj, Rgj = common[j]
                R_rel_p = Rpj @ Rpi.T
                R_rel_g = Rgj @ Rgi.T
                tr = float(np.clip((np.trace(R_rel_p.T @ R_rel_g) - 1.0) * 0.5, -1.0, 1.0))
                errs.append(float(np.degrees(np.arccos(tr))))
        arr = np.asarray(errs, dtype=np.float64)
        out[str(sc)] = {
            "n_reg": len(common),
            "n_gt": len(grp),
            "median_deg": round(float(np.median(arr)), 4),
            "p90_deg": round(float(np.percentile(arr, 90)), 4),
            "frac_lt_1deg": round(float(np.mean(arr < 1.0)), 4),
            "frac_lt_5deg": round(float(np.mean(arr < 5.0)), 4),
        }
    return out


def run_collection(
    col_name: str,
    spec: dict[str, Any],
    scene_roots: list[Path],
    work_root: Path,
    imc_metric: Any,
    *,
    da3_src: str,
    device: str,
) -> dict[str, Any]:
    from scripts.detect_pose_fold import detect_fold_for_model
    from scripts.run_external_validity import partition_diagnostics
    from spatial_imc.foundation.da3_reconstructor import DA3Config, reconstruct_cluster_da3
    from spatial_imc.foundation.hybrid_pipeline import partition_match_graph_to_clusters
    from spatial_imc.foundation.orchestrator import (
        DEFAULT_PRUNER_PATH,
        extract_ba_poses_with_model_counts,
    )
    from spatial_imc.graph_ml.edge_pruner import MatchGraphEdgePruner, build_edge_feature_matrix
    from spatial_imc.reconstruction.cluster_benchmark import (
        build_aliked_lightglue_match_db,
        run_pruned_sfm_from_db,
    )
    from spatial_imc.retrieval.dinov2_retriever import VisualRetriever

    col_dir = work_root / "runs" / col_name
    res_cache = col_dir / "collection_result.json"
    if res_cache.is_file():
        print(f"[E21 cache] {col_name} -> {res_cache}", flush=True)
        return json.loads(res_cache.read_text(encoding="utf-8"))

    t_start = time.perf_counter()
    img_dir, gt_df, th_df, dump_meta = build_ood_collection(
        col_name, spec, scene_roots, col_dir / "dump"
    )
    image_names = sorted(gt_df["image"].tolist())
    gt_map = dict(zip(gt_df["image"], gt_df["scene"]))
    tmp_score = col_dir / "_score_tmp"
    timings: dict[str, float] = {}

    # 1. V0: COLMAP SIFT (t=1)
    t0 = time.perf_counter()
    sift_models = _run_colmap_sift_t1(img_dir, col_dir / "v0_colmap_sift")
    timings["v0_colmap_sift_s"] = round(time.perf_counter() - t0, 2)
    sift_poses, sift_mids, _, _ = extract_ba_poses_with_model_counts(sift_models)
    v0_preds = {n: ((sift_mids[n], sift_poses[n][0], sift_poses[n][1]) if n in sift_poses else ("outliers", None, None)) for n in image_names}
    v0_score = _score_preds(v0_preds, col_name, gt_df, th_df, imc_metric, tmp_score)
    print(f"[{col_name}] V0 SIFT: {v0_score}", flush=True)

    # 2. Match graph: DINOv2 + ALIKED + LightGlue (cached if already built)
    t0 = time.perf_counter()
    db_dir = col_dir / "aliked_lg_db"
    db_path = db_dir / "database.db"
    if db_path.is_file():
        from scripts.run_routing_study import load_edges
        _, edge_obs = load_edges(col_name, db_path)
    else:
        retriever = VisualRetriever(device=device, allow_fallback=False)
        db_path, edge_obs, _ = build_aliked_lightglue_match_db(
            dataset_name=col_name,
            scene_dir=img_dir,
            image_names=image_names,
            work_dir=db_dir,
            retriever=retriever,
            gt_scene_by_image={},
            top_k=min(25, len(image_names) - 1),
            min_score=0.25,
            device=device,
        )
    timings["aliked_lg_match_s"] = round(time.perf_counter() - t0, 2)

    # 3. V1: Unpruned ALIKED+LG BA (t=1)
    t0 = time.perf_counter()
    v1_models = col_dir / "v1_unpruned_ba" / "models"
    if not (v1_models.is_dir() and any(v1_models.iterdir())):
        v1_models, _ = run_pruned_sfm_from_db(
            source_db_path=db_path,
            scene_dir=img_dir,
            image_names=image_names,
            pruned_work_dir=col_dir / "v1_unpruned_ba",
            drop_pairs=set(),
            num_threads=1,
        )
    timings["v1_unpruned_ba_s"] = round(time.perf_counter() - t0, 2)
    v1_poses, v1_mids, _, _ = extract_ba_poses_with_model_counts(v1_models)
    v1_preds = {n: ((v1_mids[n], v1_poses[n][0], v1_poses[n][1]) if n in v1_poses else ("outliers", None, None)) for n in image_names}
    v1_score = _score_preds(v1_preds, col_name, gt_df, th_df, imc_metric, tmp_score)
    print(f"[{col_name}] V1 Unpruned BA: {v1_score}", flush=True)

    # 4. V2: Shipped IMC25 Monotone 5-D Pruner (ZERO retuning!) + Clean BA (t=1)
    t0 = time.perf_counter()
    pruner = MatchGraphEdgePruner.load(DEFAULT_PRUNER_PATH)
    X = build_edge_feature_matrix(edge_obs)
    probs = pruner.predict_proba(X)
    keep_mask = pruner.keep_mask_connectivity_safe(
        edge_obs, X, threshold=0.45, min_node_degree=3, min_rescue_prob=0.20
    )
    drop_pairs: set[tuple[str, str]] = set()
    kept_weights: dict[tuple[str, str], float] = {}
    for obs, prob, kept in zip(edge_obs, probs, keep_mask):
        key = (obs.image0, obs.image1) if obs.image0 < obs.image1 else (obs.image1, obs.image0)
        if not kept:
            drop_pairs.add(key)
        else:
            eff = max(float(prob), 0.45)
            if key not in kept_weights or eff > kept_weights[key]:
                kept_weights[key] = eff

    v2_models = col_dir / "v2_clean_ba" / "models"
    if not (v2_models.is_dir() and any(v2_models.iterdir())):
        v2_models, _ = run_pruned_sfm_from_db(
            source_db_path=db_path,
            scene_dir=img_dir,
            image_names=image_names,
            pruned_work_dir=col_dir / "v2_clean_ba",
            drop_pairs=drop_pairs,
            num_threads=1,
        )
    timings["v2_clean_ba_s"] = round(time.perf_counter() - t0, 2)
    v2_poses, v2_mids, _, v2_mpts = extract_ba_poses_with_model_counts(v2_models)
    v2_preds = {n: ((v2_mids[n], v2_poses[n][0], v2_poses[n][1]) if n in v2_poses else ("outliers", None, None)) for n in image_names}
    v2_score = _score_preds(v2_preds, col_name, gt_df, th_df, imc_metric, tmp_score)
    v2_rot_audit = _pairwise_rot_audit_vs_gt(v2_poses, gt_df)
    print(f"[{col_name}] V2 Clean BA: {v2_score} (dropped {len(drop_pairs)}/{len(edge_obs)} edges)", flush=True)

    # 5. E19 GT-free Fold Detector Audit on every V2_clean_ba sub-model (>=10 imgs)
    clean_db = col_dir / "v2_clean_ba" / "database.db"
    fold_checks: list[dict[str, Any]] = []
    if v2_models.is_dir():
        for mdir in sorted(p for p in v2_models.iterdir() if p.is_dir()):
            try:
                fres = detect_fold_for_model(clean_db, mdir)
                fold_checks.append(
                    {
                        "model_id": mdir.name,
                        "n_images": int(fres.get("n_images", 0)),
                        "fold_detected": bool(fres.get("fold_detected", False)),
                        "n_folded_pred": int(fres.get("n_folded_pred", 0)),
                        "max_loop_residual_deg": fres.get("max_loop_residual_deg"),
                    }
                )
            except Exception as exc:
                fold_checks.append({"model_id": mdir.name, "error": f"{type(exc).__name__}: {exc}"})

    # 6. Match-graph partition (identical to E09)
    e_sorted = sorted(kept_weights.keys())
    part = partition_match_graph_to_clusters(
        image_names,
        e_sorted,
        [kept_weights[e] for e in e_sorted],
        score_threshold=0.45,
        min_cluster_size=3,
        prune_weak_bridges=True,
        weak_bridge_threshold=0.62,
        max_cluster_size=128,
        use_overlap=False,
    )
    pdiag = partition_diagnostics(part.clusters, list(part.outliers), gt_map)
    print(
        f"[{col_name}] Partition: k={pdiag['n_clusters']} (gt={pdiag['n_gt_scenes']}), "
        f"purity={pdiag['weighted_purity']}, frag={pdiag['fragmented_gt_fraction']}, "
        f"out_rej={pdiag['gt_outliers_rejected']}/{pdiag['gt_outliers']}",
        flush=True,
    )

    # 7. V3: Naive DA3 (whole shuffled collection, unpartitioned)
    t0 = time.perf_counter()
    da3_cfg = DA3Config(
        model_id="depth-anything/DA3-BASE",
        process_res=504,
        conf_thresh_percentile=20.0,
        max_points=20_000,
        web_max_points=2_000,
        binary_ply=True,
        sampling_method="random",
        normal_mode="view_ray",
        rescale_intrinsics_to_source=True,
        da3_src_path=da3_src,
        export_3dgs=False,
    )
    v3_error: str | None = None
    v3_score: dict[str, Any] = {"imc25": 0.0, "maa": 0.0, "clusterness": 0.0}
    try:
        v3_res = reconstruct_cluster_da3(
            [img_dir / n for n in image_names],
            col_dir / "v3_naive_da3",
            cfg=da3_cfg,
            device=device,
        )
        v3_preds: dict[str, tuple[str, Any, Any]] = {
            n: ("cluster_0", R, t) for n, (R, t) in v3_res.poses_w2c.items()
        }
        v3_score = _score_preds(v3_preds, col_name, gt_df, th_df, imc_metric, tmp_score)
    except Exception as exc:
        v3_error = f"{type(exc).__name__}: {str(exc)[:180]}"
    shutil.rmtree(col_dir / "v3_naive_da3", ignore_errors=True)
    timings["v3_naive_da3_s"] = round(time.perf_counter() - t0, 2)
    print(f"[{col_name}] V3 Naive DA3: {v3_score} err={v3_error}", flush=True)

    # 8. V4 (Partition + DA3) & V5 (Router: BA if reg_ratio>=0.40 & pts>=200 else DA3)
    t0 = time.perf_counter()
    v4_preds: dict[str, tuple[str, Any, Any]] = {}
    v5_preds: dict[str, tuple[str, Any, Any]] = {}
    cluster_routing: list[dict[str, Any]] = []

    for ci, cl in enumerate(part.clusters):
        cid = f"cluster_{ci}"
        # DA3 candidate on cluster
        c_res = reconstruct_cluster_da3(
            [img_dir / n for n in cl],
            col_dir / "v4_part_da3" / cid,
            cfg=da3_cfg,
            device=device,
        )
        da3_c_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, (R, t) in c_res.poses_w2c.items():
            da3_c_poses[name] = (R, t)
            v4_preds[name] = (cid, R, t)
        shutil.rmtree(col_dir / "v4_part_da3" / cid, ignore_errors=True)

        # Router decision (exact E09 rule: reg_ratio >= 0.40 and best_model_pts >= 200)
        reg_in_cl = [n for n in cl if n in v2_poses]
        reg_ratio = len(reg_in_cl) / float(max(1, len(cl)))
        dom_mid = None
        best_pts = 0
        if reg_in_cl:
            mc: dict[str, int] = {}
            for n in reg_in_cl:
                mc[v2_mids[n]] = mc.get(v2_mids[n], 0) + 1
            dom_mid = max(mc, key=mc.get)
            best_pts = int(v2_mpts.get(dom_mid, 0))
        use_ba = (reg_ratio >= 0.40) and (best_pts >= 200)
        if use_ba:
            for n in reg_in_cl:
                v5_preds[n] = (f"{cid}_{v2_mids[n]}", v2_poses[n][0], v2_poses[n][1])
        else:
            for n, (R, t) in da3_c_poses.items():
                v5_preds[n] = (cid, R, t)

        cluster_routing.append(
            {
                "cluster": cid,
                "size": len(cl),
                "ba_reg_ratio": round(reg_ratio, 4),
                "ba_best_model_pts": best_pts,
                "routed_to": "ba" if use_ba else "da3",
                "da3_mean_conf": round(float(c_res.mean_confidence), 4),
            }
        )

    timings["v4_part_da3_s"] = round(time.perf_counter() - t0, 2)
    v4_score = _score_preds(v4_preds, col_name, gt_df, th_df, imc_metric, tmp_score)
    v5_score = _score_preds(v5_preds, col_name, gt_df, th_df, imc_metric, tmp_score)
    timings["total_wall_s"] = round(time.perf_counter() - t_start, 2)
    print(f"[{col_name}] V4 Part+DA3: {v4_score} | V5 Router: {v5_score}", flush=True)

    result = {
        "collection": col_name,
        "label": spec["label"],
        "dump_stats": {k: v for k, v in dump_meta.items() if k != "manifest"},
        "edge_pruner": {
            "total_verified_edges": len(edge_obs),
            "dropped_edges": len(drop_pairs),
            "kept_edges": len(kept_weights),
            "drop_ratio": round(len(drop_pairs) / float(max(1, len(edge_obs))), 4),
        },
        "partition": pdiag,
        "variants": {
            "V0_colmap_sift": v0_score,
            "V1_unpruned_ba": v1_score,
            "V2_clean_ba": v2_score,
            "V3_naive_da3": {**v3_score, "error": v3_error},
            "V4_partition_da3": v4_score,
            "V5_router": v5_score,
        },
        "v2_clean_ba_gt_rot_audit": v2_rot_audit,
        "e19_fold_detector_audit": {
            "models_checked": fold_checks,
            "any_fold_flagged": any(bool(x.get("fold_detected")) for x in fold_checks),
        },
        "cluster_routing": cluster_routing,
        "timings": timings,
    }
    res_cache.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work-root", type=Path, default=get_settings().resolved_e21_root())
    ap.add_argument(
        "--extra-scene-root", type=Path, default=get_settings().runs_root / "e14_eth3d" / "extracted"
    )
    ap.add_argument(
        "--metric-dir",
        type=Path,
        default=get_settings().resolved_metric_dir(),
    )
    ap.add_argument("--da3-src", default=str(get_settings().resolved_da3_src()))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    da3_p = Path(args.da3_src)
    for cand in (da3_p, da3_p / "src"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))

    sys.path.insert(0, str(args.metric_dir))
    import metric as imc_metric  # noqa: E402

    scene_roots = [args.work_root / "extracted", args.extra_scene_root]
    per_col: dict[str, Any] = {}
    for col_name, spec in COLLECTIONS.items():
        per_col[col_name] = run_collection(
            col_name,
            spec,
            scene_roots,
            args.work_root,
            imc_metric,
            da3_src=args.da3_src,
            device=args.device,
        )

    variants = ["V0_colmap_sift", "V1_unpruned_ba", "V2_clean_ba", "V3_naive_da3", "V4_partition_da3", "V5_router"]
    macro_imc25 = {
        v: round(float(np.mean([per_col[c]["variants"][v]["imc25"] for c in per_col])), 4)
        for v in variants
    }
    macro_maa = {
        v: round(float(np.mean([per_col[c]["variants"][v]["maa"] for c in per_col])), 4)
        for v in variants
    }
    macro_clusterness = {
        v: round(float(np.mean([per_col[c]["variants"][v]["clusterness"] for c in per_col])), 4)
        for v in variants
    }
    mean_purity = round(float(np.mean([per_col[c]["partition"]["weighted_purity"] for c in per_col])), 4)
    mean_frag = round(float(np.mean([per_col[c]["partition"]["fragmented_gt_fraction"] for c in per_col])), 4)
    total_out = sum(int(per_col[c]["partition"]["gt_outliers"]) for c in per_col)
    total_out_rej = sum(int(per_col[c]["partition"]["gt_outliers_rejected"]) for c in per_col)
    fold_fp_cols = sum(1 for c in per_col if per_col[c]["e19_fold_detector_audit"]["any_fold_flagged"])
    total_exif = sum(int(per_col[c]["dump_stats"]["exif_bytes_remaining"]) for c in per_col)

    payload = {
        "schema_version": "1.0",
        "experiment_id": "E21_eth3d_unseen_ood_benchmark",
        "dataset_source": {
            "name": "ETH3D Multi-View Training DSLR JPG (Schops et al., CVPR 2017)",
            "url": "https://www.eth3d.net/datasets",
            "license": "CC BY-NC-SA 4.0 (original images NOT committed to repo)",
            "is_imc25": False,
            "zero_shot_transfer": True,
            "n_unique_scenes": 10,
            "n_collections": len(per_col),
            "total_images": sum(int(per_col[c]["dump_stats"]["total_images"]) for c in per_col),
            "same_scene_distractor_leakage": 0,
            "gt_pose_source": "dslr_calibration_jpg/images.txt (laser-scanned millimeter GT)",
            "thresholds_m": DEFAULT_THRESHOLDS,
        },
        "macro_imc25": macro_imc25,
        "macro_maa": macro_maa,
        "macro_clusterness": macro_clusterness,
        "summary": {
            "mean_weighted_purity": mean_purity,
            "mean_fragmented_gt_fraction": mean_frag,
            "total_ood_outliers": total_out,
            "total_ood_outliers_rejected": total_out_rej,
            "ood_outlier_rejection_rate": round(total_out_rej / float(max(1, total_out)), 4),
            "e19_fold_detector_flagged_collections": fold_fp_cols,
            "exif_bytes_remaining": total_exif,
            "v4_minus_v3_partition_unlocks_da3": round(macro_imc25["V4_partition_da3"] - macro_imc25["V3_naive_da3"], 4),
            "v2_minus_v0_clean_ba_vs_sift": round(macro_imc25["V2_clean_ba"] - macro_imc25["V0_colmap_sift"], 4),
            "v2_minus_v1_pruner_transfer": round(macro_imc25["V2_clean_ba"] - macro_imc25["V1_unpruned_ba"], 4),
        },
        "per_collection": per_col,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n=== E21 UNSEEN ETH3D OOD MACRO SUMMARY ===")
    print(json.dumps({"macro_imc25": macro_imc25, "summary": payload["summary"]}, indent=2))
    print(f"[E21 DONE] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
