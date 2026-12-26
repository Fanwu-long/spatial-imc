"""E32: Pre-registered Strictly Blind Tanks & Temples 6-Scene 3D-GT Multi-Scene Benchmark.

Zero overlap with all 25 prior collections (IMC25 13, ETH3D 3, E24 5 incl. TnT Train/Truck, E29 4).
Constructs 3 multi-scene blind collections from 6 untouched Tanks & Temples scenes
(Church, Courthouse, Meeting Room, Barn, Caterpillar, Ignatius; 36 sharpest equispaced views
per scene + 12 disjoint non-TnT singleton OOD distractors = 84 images/collection, 252 total)
using official Tanks & Temples COLMAP_SfM.log 3D poses, and evaluates zero-shot:
  - V0 COLMAP SIFT (t=1), V1 Unpruned ALIKED+LG BA (t=1), V2 Clean BA (tau=0.45, t=1)
  - Clique-Guard BA (E31 frozen zero-shot: tau_clq=0.45, min_drop=0.10, j=0.25, t=3)
  - Stage-1 CPU loop-and-spectral fold detector + Stage-2 Surgical DPP (th=0.5 & 0.8) + Naive DPP
  - Partition-first 4 solver families: GLOMAP 1.2.0, DA3-BASE, Pi3, and VGGT-1B
"""
from __future__ import annotations

import argparse
import gc
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any
import zipfile

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from research.studies.e24_external import _models_dir_to_preds, _score_preds
from research.studies.e28_glomap_fix_and_sensitivity import _recover_clusters_from_clean_db
from research.studies.e29_hardware_gt import (
    _load_db_obs,
    _load_pose_cache,
    _poses_to_preds,
    _save_pose_cache,
)
from research.studies.e30_loop_triggered_dpp import (
    _audit_models_pose_vs_gt,
    _list_submodel_dirs_largest_first,
)
from research.studies.external_baselines import run_glomap_on_db, run_glomap_partitioned_dataset
from spatial_imc.config import get_settings
from spatial_imc.diagnostics._fold.dpp_disambiguator import (
    DoppelgangersPPDisambiguator,
    collect_verified_pairs,
    filter_db_by_pair_probs,
)
from spatial_imc.diagnostics._fold.repair import run_deterministic_ba
from spatial_imc.diagnostics.fold import detect_fold_for_model
from spatial_imc.diagnostics.pose_audit import _load_model_rots, audit_rotations
from spatial_imc.foundation.backends import DA3Backend, Pi3Backend, PoseMap, VGGTBackend
from spatial_imc.graph_ml.edge_pruner import MatchGraphEdgePruner, build_edge_feature_matrix
from spatial_imc.reconstruction.cluster_benchmark import (
    run_aliked_lightglue_scene,
    run_colmap_sift_scene,
    run_pruned_sfm_from_db,
)
from spatial_imc.retrieval.dinov2_retriever import VisualRetriever

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PREREG = REPO / "experiments" / "E32_blind_tnt_symmetric_3dgt.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e32_blind_tnt_symmetric.json"

SCENE_FILES: dict[str, tuple[str, str]] = {
    "Church": ("Church.zip", "Church_official/Church_COLMAP_SfM.log"),
    "Courthouse": ("Courthouse.zip", "TNT_GOF/TrainingSet/Courthouse/Courthouse_COLMAP_SfM.log"),
    "Meeting Room": ("Meeting Room.zip", "TNT_GOF/TrainingSet/Meetingroom/Meetingroom_COLMAP_SfM.log"),
    "Barn": ("Barn.zip", "TNT_GOF/TrainingSet/Barn/Barn_COLMAP_SfM.log"),
    "Caterpillar": ("Caterpillar.zip", "TNT_GOF/TrainingSet/Caterpillar/Caterpillar_COLMAP_SfM.log"),
    "Ignatius": ("Ignatius.zip", "TNT_GOF/TrainingSet/Ignatius/Ignatius_COLMAP_SfM.log"),
}


def _parse_redwood_log(log_path: Path) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Parse Tanks & Temples Redwood .log (4x4 c2w) -> list of (R_w2c, t_w2c, C_w)."""
    lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    poses: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    i = 0
    while i + 4 < len(lines):
        # Header line: id0 id1 frame_idx
        mat = np.array(
            [[float(v) for v in lines[i + 1 + r].split()] for r in range(4)],
            dtype=np.float64,
        )
        i += 5
        r_c2w = mat[:3, :3]
        t_c2w = mat[:3, 3]
        # SVD orthonormalize small numerical drift
        u, _, vt = np.linalg.svd(r_c2w)
        r_c2w = u @ vt
        if np.linalg.det(r_c2w) < 0:
            r_c2w = -r_c2w
        r_w2c = r_c2w.T
        t_w2c = -(r_w2c @ t_c2w)
        poses.append((r_w2c, t_w2c, t_c2w))
    return poses


def _select_tnt_scene_frames(
    zip_path: Path, log_path: Path, n_views: int = 36
) -> list[dict[str, Any]]:
    """Select n_views sharpest equispaced frames directly from zip + Redwood pose log."""
    poses = _parse_redwood_log(log_path)
    matched: list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        img_entries = sorted(
            n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")) and not n.endswith("/")
        )
        exact_1to1 = len(img_entries) == len(poses)
        for pos_idx, entry in enumerate(img_entries):
            if exact_1to1:
                p_idx = pos_idx
            else:
                # Church: numeric stem NNN (1-based) -> entry NNN - 1 in 644-pose log
                stem = Path(entry).stem
                digits = "".join(ch for ch in stem if ch.isdigit())
                p_idx = int(digits) - 1 if digits else -1
            if 0 <= p_idx < len(poses):
                r_w2c, t_w2c, c_w = poses[p_idx]
                if np.isfinite(r_w2c).all() and np.isfinite(t_w2c).all():
                    matched.append((entry, (r_w2c, t_w2c, c_w)))

        assert len(matched) >= n_views, f"Only {len(matched)} matched frames in {zip_path.name}"
        selected: list[dict[str, Any]] = []
        for b in np.array_split(np.arange(len(matched)), n_views):
            best_item = None
            best_sharp = -1.0
            step = max(1, len(b) // 5)
            for idx in b[::step]:
                entry, pose_t = matched[int(idx)]
                raw = zf.read(entry)
                arr = np.frombuffer(raw, dtype=np.uint8)
                gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray is not None else 0.0
                if sharp > best_sharp:
                    best_sharp = sharp
                    best_item = (entry, raw, pose_t)
            assert best_item is not None
            entry, raw, (r_w2c, t_w2c, c_w) = best_item
            selected.append(
                {
                    "entry": entry,
                    "bytes": raw,
                    "R_w2c": r_w2c,
                    "t_w2c": t_w2c,
                    "C_w": c_w,
                }
            )
    return selected


def _collect_disjoint_non_tnt_ood_pool(e21_runs: Path, e24_runs: Path) -> list[tuple[str, list[Path]]]:
    """Build list of (scene_name, [img_paths]) from 12+ strictly non-TnT scenes on disk."""
    by_scene: dict[str, list[Path]] = {}
    sources = [
        e21_runs / "eth3d_indoor_outdoor_4scene" / "dump",
        e21_runs / "eth3d_architecture_courtyard" / "dump",
        e21_runs / "eth3d_doppelganger_relief" / "dump",
        e24_runs / "e24_mip360_tabletop_interior" / "dump",
        e24_runs / "e24_mip360_botanical_foliage" / "dump",
        e24_runs / "e24_deepblending_mip360_indoor" / "dump",
    ]
    for d in sources:
        gt_p = d / "gt_labels.csv"
        img_d = d / "images"
        if not (gt_p.is_file() and img_d.is_dir()):
            continue
        df = pd.read_csv(gt_p)
        for _, row in df.iterrows():
            sc = str(row["scene"])
            if sc == "outliers" or "tnt" in sc.lower():
                continue
            p = img_d / str(row["image"])
            if p.is_file():
                by_scene.setdefault(sc, []).append(p)
    return sorted((sc, sorted(paths)) for sc, paths in by_scene.items() if len(paths) >= 3)


def _strip_resize_save_bytes(raw: bytes, dst: Path, max_side: int = 1600) -> int:
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dst, format="JPEG", quality=92, exif=b"")
    with Image.open(dst) as chk:
        return len(chk.info.get("exif", b""))


def _build_e32_collection(
    col_name: str,
    col_idx: int,
    scene_names: list[str],
    zips_dir: Path,
    poses_dir: Path,
    ood_pool: list[tuple[str, list[Path]]],
    dump_dir: Path,
    n_views: int = 36,
    n_ood: int = 12,
    seed: int = 2026,
) -> tuple[Path, pd.DataFrame, pd.DataFrame, dict[str, tuple[np.ndarray, str]], dict[str, Any]]:
    img_dir = dump_dir / "images"
    gt_csv = dump_dir / "gt_labels.csv"
    th_csv = dump_dir / "thresholds.csv"
    meta_p = dump_dir / "meta.json"
    if gt_csv.is_file() and th_csv.is_file() and meta_p.is_file():
        gt_df = pd.read_csv(gt_csv)
        th_df = pd.read_csv(th_csv)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        gt_rots: dict[str, tuple[np.ndarray, str]] = {}
        for _, row in gt_df.iterrows():
            raw = str(row["rotation_matrix"]).strip()
            if raw and raw.lower() != "nan" and str(row["scene"]) != "outliers":
                gt_rots[str(row["image"])] = (
                    np.asarray([float(v) for v in raw.split(";")], dtype=np.float64).reshape(3, 3),
                    str(row["scene"]),
                )
        return img_dir, gt_df, th_df, gt_rots, meta

    img_dir.mkdir(parents=True, exist_ok=True)
    items: list[tuple[str, bytes, str, np.ndarray | None, np.ndarray | None, str]] = []
    th_rows: list[dict[str, Any]] = []
    scene_meta: dict[str, Any] = {}

    for sc in scene_names:
        z_name, log_rel = SCENE_FILES[sc]
        sc_tag = "tnt_" + sc.lower().replace(" ", "_")
        frames = _select_tnt_scene_frames(zips_dir / z_name, poses_dir / log_rel, n_views=n_views)
        centers = np.stack([f["C_w"] for f in frames], axis=0)
        dists = []
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                dists.append(float(np.linalg.norm(centers[i] - centers[j])))
        med_base = float(np.median(dists)) if dists else 1.0
        # Custom relative thresholds: 0.5%, 1%, 2%, 5%, 10%, 20% of median baseline (matching E24)
        ths = [med_base * f for f in (0.005, 0.01, 0.02, 0.05, 0.10, 0.20)]
        th_rows.append({"dataset": col_name, "scene": sc_tag, "thresholds": ";".join(f"{x:.6f}" for x in ths)})
        scene_meta[sc_tag] = {"source_scene": sc, "n_views": len(frames), "median_baseline": round(med_base, 4)}
        for f in frames:
            items.append((f"{sc_tag}__{Path(f['entry']).name}", f["bytes"], sc_tag, f["R_w2c"], f["t_w2c"], sc))

    # 12 disjoint non-TnT singleton OOD distractors (1 image per distinct scene)
    assert len(ood_pool) >= n_ood, f"Need >= {n_ood} disjoint non-TnT scenes, found {len(ood_pool)}"
    ood_sources = []
    for s_idx, (ood_sc, paths) in enumerate(ood_pool[:n_ood]):
        pick = paths[(col_idx * 5 + s_idx) % len(paths)]
        items.append((f"ood_{ood_sc}__{pick.name}", pick.read_bytes(), "outliers", None, None, ood_sc))
        ood_sources.append(ood_sc)

    rng = random.Random(seed + sum(ord(c) for c in col_name))
    rng.shuffle(items)

    gt_rows = []
    gt_rots = {}
    exif_bytes = 0
    for idx, (_tag, raw_b, gt_sc, r_m, t_v, _src) in enumerate(items):
        anon = f"img_{idx:04d}.jpg"
        exif_bytes += _strip_resize_save_bytes(raw_b, img_dir / anon, max_side=1600)
        if r_m is not None and t_v is not None:
            rs = ";".join(f"{float(v):.8f}" for v in r_m.reshape(-1))
            ts = ";".join(f"{float(v):.8f}" for v in t_v.reshape(-1))
            gt_rots[anon] = (r_m, gt_sc)
        else:
            rs = ";".join(["nan"] * 9)
            ts = ";".join(["nan"] * 3)
        gt_rows.append({"dataset": col_name, "scene": gt_sc, "image": anon, "rotation_matrix": rs, "translation_vector": ts})

    gt_df = pd.DataFrame(gt_rows)
    th_df = pd.DataFrame(th_rows)
    gt_df.to_csv(gt_csv, index=False)
    th_df.to_csv(th_csv, index=False)
    meta = {
        "collection": col_name,
        "n_images": len(items),
        "n_scenes": len(scene_names),
        "n_singleton_ood": n_ood,
        "ood_sources": ood_sources,
        "exif_bytes_remaining": int(exif_bytes),
        "scenes": scene_meta,
    }
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return img_dir, gt_df, th_df, gt_rots, meta


def main(argv: list[str] | None = None) -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    ap.add_argument("--work-root", type=Path, default=s.runs_root / "e32_blind_tnt")
    ap.add_argument("--e21-work", type=Path, default=s.e21_root or (s.runs_root / "e21_eth3d_ood" / "runs"))
    ap.add_argument("--e24-work", type=Path, default=s.e24_work_root or (s.runs_root / "e24_external" / "runs"))
    ap.add_argument("--metric-dir", type=Path, default=s.resolved_metric_dir())
    ap.add_argument("--glomap-bin", type=str, default=s.glomap_bin)
    ap.add_argument("--da3-src", type=Path, default=s.resolved_da3_src())
    ap.add_argument("--pi3-src", type=Path, default=s.resolved_pi3_src())
    ap.add_argument("--pi3-ckpt", type=Path, default=s.resolved_pi3_ckpt())
    ap.add_argument("--vggt-src", type=Path, default=s.vggt_src_path)
    ap.add_argument("--vggt-ckpt", type=Path, default=s.vggt_ckpt_path)
    ap.add_argument("--dpp-src", type=Path, default=s.dpp_src_path)
    ap.add_argument("--dpp-ckpt", type=Path, default=s.dpp_ckpt_path)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    prereg = json.loads(args.prereg.read_text(encoding="utf-8"))
    fc = prereg["frozen_collections"]
    fp = prereg["frozen_parameters"]
    cg_cfg = fp["clique_guard"]

    if str(args.metric_dir) not in sys.path:
        sys.path.insert(0, str(args.metric_dir))
    import metric as imc_metric

    zips_dir = args.work_root / "raw_zips"
    poses_dir = args.work_root / "tnt_gof_poses"
    runs_dir = args.work_root / "runs"
    cache_root = args.work_root / "cache"
    runs_dir.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    ood_pool = _collect_disjoint_non_tnt_ood_pool(args.e21_work, args.e24_work)
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
    fp_part = {
        "edge_threshold": float(fp["edge_threshold"]),
        "partition_min_cluster_size": 3,
        "partition_max_cluster_size": 128,
    }

    col_order = list(fc["collections"].keys())
    built: dict[str, dict[str, Any]] = {}
    retriever: VisualRetriever | None = None

    # ── Stage 1: Build dumps + V0 SIFT, V1 Unpruned BA, V2 Clean BA, E31 Clique-Guard BA, Stage-1 Fold Detector, GLOMAP ──
    for col_idx, col_name in enumerate(col_order):
        scene_names = list(fc["collections"][col_name])
        cdir = runs_dir / col_name
        print(f"\n=== [E32 Stage 1] {col_name} ({scene_names}) ===", flush=True)
        img_dir, gt_df, th_df, gt_rots, meta = _build_e32_collection(
            col_name,
            col_idx,
            scene_names,
            zips_dir,
            poses_dir,
            ood_pool,
            cdir / "dump",
            n_views=int(fc["views_per_scene"]),
            n_ood=int(fc["singleton_ood_per_collection"]),
            seed=int(fc["shuffle_seed"]),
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

        # V0 COLMAP SIFT (multi-thread deterministic SIFT extract/match + single-thread deterministic BA)
        v0_dir = cdir / "v0_sift"
        if not ((v0_dir / "models").is_dir() and any((v0_dir / "models").glob("*/images.bin"))):
            v0_models, _ = run_colmap_sift_scene(img_dir, all_names, v0_dir, num_threads=1, match_threads=8)
        else:
            v0_models = v0_dir / "models"
        sc_v0 = _score_preds(_models_dir_to_preds(v0_models, all_names), col_name, gt_df, th_df, imc_metric)

        # V1 Unpruned ALIKED+LG BA
        v1_dir = cdir / "v1_unpruned_ba"
        v1_db = v1_dir / "database.db"
        v1_models = v1_dir / "models"
        if not (v1_db.is_file() and v1_models.is_dir() and any(v1_models.glob("*/images.bin"))):
            if retriever is None:
                retriever = VisualRetriever(device="cuda")
            v1_models, v1_db, _, _ = run_aliked_lightglue_scene(
                col_name,
                img_dir,
                all_names,
                v1_dir,
                retriever=retriever,
                gt_scene_by_image={},
                min_score=0.20,
                device="cuda",
                num_threads=1,
            )
        sc_v1 = _score_preds(_models_dir_to_preds(v1_models, all_names), col_name, gt_df, th_df, imc_metric)

        # Coordinate-frame & fold GT pose audit on every sub-model (n_reg >= 10)
        def _audit_all_submodels(md: Path, gt_map: dict[str, Any] = gt_rots) -> list[dict[str, Any]]:
            out_a = []
            if not md.is_dir():
                return out_a
            for d in sorted(p for p in md.iterdir() if p.is_dir() and (p / "images.bin").is_file()):
                pr = _load_model_rots(d)
                if len(pr) < 10:
                    continue
                scs = [gt_map[n][1] for n in pr if n in gt_map]
                maj = max(set(scs), key=scs.count) if scs else None
                aud = audit_rotations(pr, gt_map, filter_scene=maj)
                out_a.append({
                    "model": d.name,
                    "n_reg": len(pr),
                    "majority_scene": maj,
                    "median_deg": aud.get("median_deg"),
                    "frac_lt_5deg": aud.get("frac_lt_5deg"),
                    "n_bad": aud.get("n_bad_images"),
                    "bimodal_folded": bool(aud.get("bimodal_folded")),
                })
            return out_a

        v1_audits = _audit_all_submodels(v1_models)
        print(f"  [Coord Audit V1 vs TnT GT] {v1_audits}", flush=True)

        # V2 Clean BA (shipped 5-D pruner @ tau=0.45, connectivity-safe)
        obs, _ = _load_db_obs(v1_db, col_name)
        X_obs = build_edge_feature_matrix(obs) if obs else np.zeros((0, 14), dtype=np.float64)
        keep_v2 = pruner.keep_mask_connectivity_safe(
            obs, X_obs, threshold=float(fp["edge_threshold"]), min_node_degree=3, min_rescue_prob=0.20
        ) if obs else np.empty((0,), dtype=bool)
        drop_v2 = {
            (e.image0, e.image1) if e.image0 < e.image1 else (e.image1, e.image0)
            for e, k in zip(obs, keep_v2)
            if not k
        }
        v2_dir = cdir / "v2_clean_ba"
        v2_db = v2_dir / "database.db"
        v2_models = v2_dir / "models"
        if not (v2_db.is_file() and v2_models.is_dir() and any(v2_models.glob("*/images.bin"))):
            v2_models, _ = run_pruned_sfm_from_db(v1_db, img_dir, all_names, v2_dir, drop_pairs=drop_v2, num_threads=1)
        sc_v2 = _score_preds(_models_dir_to_preds(v2_models, all_names), col_name, gt_df, th_df, imc_metric)
        v2_audits = _audit_all_submodels(v2_models)

        # E31 Clique-Guard BA (strictly blind zero-shot!)
        t_cg = time.perf_counter()
        _keep_cg, cg_meta = pruner.keep_mask_clique_guarded(
            obs,
            X_obs,
            base_threshold=float(fp["edge_threshold"]),
            min_node_degree=3,
            min_rescue_prob=0.20,
            min_drop_frac=float(cg_cfg["min_drop_frac"]),
            max_clique_contamination=float(cg_cfg["max_clique_contamination"]),
            clique_min_jaccard=float(cg_cfg["clique_min_jaccard"]),
            clique_min_common_neighbors=int(cg_cfg["clique_min_common_neighbors"]),
        )
        cg_meta["guard_overhead_ms"] = round((time.perf_counter() - t_cg) * 1000.0, 3)
        if cg_meta["guard_mode"] == "skip_clique_contaminated":
            cg_db, cg_models, sc_cg, cg_audits = v1_db, v1_models, sc_v1, v1_audits
        else:
            cg_db, cg_models, sc_cg, cg_audits = v2_db, v2_models, sc_v2, v2_audits

        # Stage-1 Vectorized CPU Fold Detector on ALL sub-models (n_reg >= 10) of Clique-Guard BA (and V2 if distinct)
        stage1_submodels = []
        flagged_views: set[str] = set()
        stage1_cpu_s = 0.0
        gt_by_m = {a["model"]: a for a in cg_audits}
        for mdir, m_views in _list_submodel_dirs_largest_first(cg_models):
            fd = detect_fold_for_model(cg_db, mdir)
            stage1_cpu_s += float(fd.get("elapsed_seconds") or 0.0)
            gt_m = gt_by_m.get(mdir.name, {})
            entry = {
                "model": mdir.name,
                "n_reg": len(m_views),
                "fold_detected": bool(fd.get("fold_detected")),
                "max_loop_residual_deg": fd.get("max_loop_residual_deg"),
                "n_folded_pred": fd.get("n_folded_pred"),
                "ang_gap_deg": fd.get("spectral", {}).get("ang_gap_deg"),
                "elapsed_s": fd.get("elapsed_seconds"),
                "gt_bimodal_folded": bool(gt_m.get("bimodal_folded", False)),
                "gt_n_bad": int(gt_m.get("n_bad") or 0),
                "gt_median_deg": gt_m.get("median_deg"),
            }
            stage1_submodels.append(entry)
            if entry["fold_detected"]:
                flagged_views.update(m_views)

        # Partition graph from Clique-Guard DB (strictly GT-free!)
        clusters = _recover_clusters_from_clean_db(cg_db, all_names, fp_part)
        in_cl = {nm for cl in clusters for nm in cl}
        ood_names = [nm for nm in all_names if nm not in gt_rots]
        ood_rej = sum(1 for nm in ood_names if nm not in in_cl)

        # GLOMAP 1.2.0 unpartitioned vs partitioned (contiguous DB fix)
        gl_cache = cdir / "glomap_cache.json"
        if gl_cache.is_file():
            gl_c = json.loads(gl_cache.read_text(encoding="utf-8"))
            sc_gl_u, sc_gl_p = gl_c["unpart"], gl_c["part"]
        else:
            def _gl_sc(preds_in: dict, _c: str = col_name, _g: pd.DataFrame = gt_df, _t: pd.DataFrame = th_df) -> dict:
                return _score_preds(preds_in, _c, _g, _t, imc_metric)

            gl_u = run_glomap_on_db(args.glomap_bin, cg_db, img_dir, cdir / "glomap_unpart", all_names, _gl_sc)
            sc_gl_u = {"imc25": round(float(gl_u.get("imc25") or 0.0), 4), "maa": round(float(gl_u.get("maa") or 0.0), 4), "clusterness": round(float(gl_u.get("clusterness") or 0.0), 4), "n_reg": int(gl_u.get("registered", 0))}
            gl_p = run_glomap_partitioned_dataset(args.glomap_bin, cg_db, img_dir, clusters, cdir / "glomap_part", all_names, _gl_sc)
            sc_gl_p = {"imc25": round(float(gl_p.get("imc25") or 0.0), 4), "maa": round(float(gl_p.get("maa") or 0.0), 4), "clusterness": round(float(gl_p.get("clusterness") or 0.0), 4), "n_reg": int(gl_p.get("registered", 0))}
            gl_cache.write_text(json.dumps({"unpart": sc_gl_u, "part": sc_gl_p}, indent=2), encoding="utf-8")

        print(
            f"  [Stage 1] V0={sc_v0['imc25']:.2f} V1={sc_v1['imc25']:.2f} V2={sc_v2['imc25']:.2f} "
            f"CliqueGuard({cg_meta['guard_mode']}, fClq={cg_meta['clique_contamination']:.2f})={sc_cg['imc25']:.2f} "
            f"GLOMAP={sc_gl_u['imc25']:.2f}->{sc_gl_p['imc25']:.2f} ood={ood_rej}/{len(ood_names)} "
            f"fold_flagged={bool(flagged_views)} clusters={[len(c) for c in clusters]}",
            flush=True,
        )

        built[col_name] = {
            "meta": meta,
            "img_dir": img_dir,
            "gt_df": gt_df,
            "th_df": th_df,
            "gt_rots": gt_rots,
            "all_names": all_names,
            "clusters": clusters,
            "cg_db": cg_db,
            "cg_models": cg_models,
            "cg_meta": cg_meta,
            "ood_rejected": ood_rej,
            "ood_total": len(ood_names),
            "gt_self_check": gt_self,
            "v1_audits": v1_audits,
            "v2_audits": v2_audits,
            "cg_audits": cg_audits,
            "stage1_submodels": stage1_submodels,
            "stage1_cpu_s": round(stage1_cpu_s, 3),
            "flagged_views": flagged_views,
            "scores": {
                "V0_colmap_sift": sc_v0,
                "V1_unpruned_ba": sc_v1,
                "V2_clean_ba": sc_v2,
                "Clique_Guard_BA": sc_cg,
                "GLOMAP_unpartitioned": sc_gl_u,
                "GLOMAP_partitioned": sc_gl_p,
            },
        }

    del retriever
    gc.collect()

    # ── Stage 2A: Loop-Triggered Surgical DPP + Head-to-Head Naive Exhaustive DPP ──
    print("\n=== [E32 Stage 2A] Surgical & Naive Doppelgangers++ ===", flush=True)
    dpp: DoppelgangersPPDisambiguator | None = None
    for col_name in col_order:
        st = built[col_name]
        cdir = runs_dir / col_name
        dpp_cache = cdir / "dpp_cache.json"
        if dpp_cache.is_file():
            st["dpp"] = json.loads(dpp_cache.read_text(encoding="utf-8"))
            st["scores"]["Loop_Triggered_Surgical_DPP_th05"] = st["dpp"]["loop_th05"]
            st["scores"]["Loop_Triggered_Surgical_DPP_th08"] = st["dpp"]["loop_th08"]
            st["scores"]["Naive_Exhaustive_DPP_th05"] = st["dpp"]["naive_th05"]
            st["scores"]["Naive_Exhaustive_DPP_th08"] = st["dpp"]["naive_th08"]
            continue

        if dpp is None:
            dpp = DoppelgangersPPDisambiguator(dpp_src_path=args.dpp_src, dpp_ckpt_path=args.dpp_ckpt)
        all_pairs = collect_verified_pairs(st["cg_db"])
        all_probs, naive_gpu_s = dpp.score_pairs(st["img_dir"], all_pairs)

        naive_res = {}
        for th_lbl, th_val in (("naive_th05", 0.5), ("naive_th08", 0.8)):
            out_dir = cdir / f"dpp_{th_lbl}"
            db_f = out_dir / "database.db"
            m_f = out_dir / "models"
            n_rm = filter_db_by_pair_probs(st["cg_db"], db_f, all_probs, threshold=th_val)
            run_deterministic_ba(db_f, st["img_dir"], m_f, seed=42)
            sc = _score_preds(_models_dir_to_preds(m_f, st["all_names"]), col_name, st["gt_df"], st["th_df"], imc_metric)
            gt_aft = _audit_models_pose_vs_gt(m_f, st["gt_rots"])
            naive_res[th_lbl] = {**sc, "n_edges_removed": n_rm, "gt_pose_audit_after": gt_aft}

        flagged_views = st["flagged_views"]
        if flagged_views:
            surg_pairs = [(a, b) for (a, b) in all_pairs if a in flagged_views and b in flagged_views]
            surg_probs = {p: all_probs[p] for p in surg_pairs if p in all_probs}
            surg_gpu_s = round(naive_gpu_s * (len(surg_pairs) / max(1, len(all_pairs))), 3)
            loop_res = {}
            for th_lbl, th_val in (("loop_th05", 0.5), ("loop_th08", 0.8)):
                out_dir = cdir / f"dpp_{th_lbl}"
                db_f = out_dir / "database.db"
                m_f = out_dir / "models"
                n_rm = filter_db_by_pair_probs(st["cg_db"], db_f, surg_probs, threshold=th_val)
                run_deterministic_ba(db_f, st["img_dir"], m_f, seed=42)
                sc = _score_preds(_models_dir_to_preds(m_f, st["all_names"]), col_name, st["gt_df"], st["th_df"], imc_metric)
                gt_aft = _audit_models_pose_vs_gt(m_f, st["gt_rots"])
                loop_res[th_lbl] = {**sc, "n_edges_removed": n_rm, "gt_pose_audit_after": gt_aft}
        else:
            surg_pairs = []
            surg_gpu_s = 0.0
            loop_res = {
                "loop_th05": dict(st["scores"]["Clique_Guard_BA"]),
                "loop_th08": dict(st["scores"]["Clique_Guard_BA"]),
            }

        dpp_doc = {
            "n_verified_edges_total": len(all_pairs),
            "n_verified_edges_surgical": len(surg_pairs),
            "stage1_cpu_s": st["stage1_cpu_s"],
            "surgical_gpu_s": surg_gpu_s,
            "naive_gpu_s": naive_gpu_s,
            "loop_triggered": bool(flagged_views),
            **loop_res,
            **naive_res,
        }
        dpp_cache.write_text(json.dumps(dpp_doc, indent=2), encoding="utf-8")
        st["dpp"] = dpp_doc
        st["scores"]["Loop_Triggered_Surgical_DPP_th05"] = dpp_doc["loop_th05"]
        st["scores"]["Loop_Triggered_Surgical_DPP_th08"] = dpp_doc["loop_th08"]
        st["scores"]["Naive_Exhaustive_DPP_th05"] = dpp_doc["naive_th05"]
        st["scores"]["Naive_Exhaustive_DPP_th08"] = dpp_doc["naive_th08"]
        print(
            f"  [DPP] {col_name}: trig={bool(flagged_views)} loop@0.5={dpp_doc['loop_th05']['imc25']:.2f} "
            f"naive@0.5={dpp_doc['naive_th05']['imc25']:.2f} naive@0.8={dpp_doc['naive_th08']['imc25']:.2f} "
            f"gpu={naive_gpu_s:.1f}s (surg={surg_gpu_s:.1f}s)",
            flush=True,
        )
    if dpp is not None:
        dpp.unload()
    gc.collect()

    # ── Stage 2B: Feed-forward backends sequentially (DA3, Pi3, VGGT-1B) ──
    backend_specs = [
        ("DA3", DA3Backend(model_id="depth-anything/DA3-BASE", process_res=504, da3_src_path=args.da3_src)),
        ("Pi3", Pi3Backend(pi3_src_path=args.pi3_src, pi3_ckpt_path=args.pi3_ckpt, pixel_limit=255000, max_window_views=48, window_overlap=8)),
        ("VGGT", VGGTBackend(vggt_src_path=args.vggt_src, vggt_ckpt_path=args.vggt_ckpt, max_window_views=32, window_overlap=8)),
    ]
    for bname, be in backend_specs:
        print(f"\n=== [E32 Stage 2B] Feed-forward backend: {bname} ===", flush=True)
        assert be.is_available(), f"{bname} unavailable: {be.unavailable_reason()}"
        for col_name in col_order:
            st = built[col_name]
            img_dir: Path = st["img_dir"]
            all_names: list[str] = st["all_names"]
            clusters: list[list[str]] = st["clusters"]
            gt_df, th_df = st["gt_df"], st["th_df"]

            u_cache = cache_root / col_name / f"{bname}_unpart.npz"
            if u_cache.is_file():
                u_poses = _load_pose_cache(u_cache)
            else:
                with tempfile.TemporaryDirectory() as td:
                    r_u = be.reconstruct_cluster([img_dir / n for n in all_names], Path(td), device="cuda")
                u_poses = r_u.poses_w2c if r_u.status == "ok" else {}
                if u_poses:
                    _save_pose_cache(u_cache, u_poses)
            sc_u = _score_preds(_poses_to_preds([all_names], [u_poses], all_names), col_name, gt_df, th_df, imc_metric) if u_poses else {"imc25": 0.0, "maa": 0.0, "clusterness": 0.0, "n_reg": 0}

            p_poses: list[PoseMap] = []
            for ci, cl in enumerate(clusters):
                p_cache = cache_root / col_name / f"{bname}_c{ci}.npz"
                if p_cache.is_file():
                    p_poses.append(_load_pose_cache(p_cache))
                else:
                    with tempfile.TemporaryDirectory() as td:
                        r_c = be.reconstruct_cluster([img_dir / n for n in cl], Path(td), device="cuda")
                    pm = r_c.poses_w2c if r_c.status == "ok" else {}
                    if pm:
                        _save_pose_cache(p_cache, pm)
                    p_poses.append(pm)
            sc_p = _score_preds(_poses_to_preds(clusters, p_poses, all_names), col_name, gt_df, th_df, imc_metric)
            st["scores"][f"{bname}_unpartitioned"] = sc_u
            st["scores"][f"{bname}_partitioned"] = sc_p
            print(f"  [{bname}] {col_name}: unpart={sc_u['imc25']:.2f} -> part={sc_p['imc25']:.2f} (delta={sc_p['imc25']-sc_u['imc25']:+.2f})", flush=True)
        if hasattr(be, "unload"):
            be.unload()
        gc.collect()

    # ── Aggregate & Pre-Registered Acceptance Gates ──
    solver_keys = [
        "V0_colmap_sift",
        "V1_unpruned_ba",
        "V2_clean_ba",
        "Clique_Guard_BA",
        "Loop_Triggered_Surgical_DPP_th05",
        "Loop_Triggered_Surgical_DPP_th08",
        "Naive_Exhaustive_DPP_th05",
        "Naive_Exhaustive_DPP_th08",
        "GLOMAP_unpartitioned",
        "GLOMAP_partitioned",
        "DA3_unpartitioned",
        "DA3_partitioned",
        "Pi3_unpartitioned",
        "Pi3_partitioned",
        "VGGT_unpartitioned",
        "VGGT_partitioned",
    ]
    macros = {
        k: round(float(np.mean([built[c]["scores"][k]["imc25"] for c in col_order])), 4)
        for k in solver_keys
    }

    n_clean_models = 0
    n_false_triggers = 0
    n_gt_folded_models = 0
    n_true_triggers = 0
    for c in col_order:
        for m in built[c]["stage1_submodels"]:
            if m["gt_bimodal_folded"]:
                n_gt_folded_models += 1
                if m["fold_detected"]:
                    n_true_triggers += 1
            else:
                n_clean_models += 1
                if m["fold_detected"]:
                    n_false_triggers += 1

    tot_ood_rej = sum(built[c]["ood_rejected"] for c in col_order)
    tot_ood = sum(built[c]["ood_total"] for c in col_order)

    gate_metrics = {
        "blind_clique_guard_delta_vs_v2": round(macros["Clique_Guard_BA"] - macros["V2_clean_ba"], 4),
        "blind_clique_guard_delta_vs_v1": round(macros["Clique_Guard_BA"] - macros["V1_unpruned_ba"], 4),
        "blind_glomap_part_minus_unpart": round(macros["GLOMAP_partitioned"] - macros["GLOMAP_unpartitioned"], 4),
        "blind_da3_part_minus_unpart": round(macros["DA3_partitioned"] - macros["DA3_unpartitioned"], 4),
        "blind_pi3_part_minus_unpart": round(macros["Pi3_partitioned"] - macros["Pi3_unpartitioned"], 4),
        "blind_vggt_part_minus_unpart": round(macros["VGGT_partitioned"] - macros["VGGT_unpartitioned"], 4),
        "blind_stage1_false_triggers_on_clean_models": int(n_false_triggers),
        "blind_stage1_clean_models_audited": int(n_clean_models),
        "blind_stage1_gt_folded_models": int(n_gt_folded_models),
        "blind_stage1_true_triggers": int(n_true_triggers),
        "blind_ood_rejected": int(tot_ood_rej),
        "blind_ood_total": int(tot_ood),
    }

    gate_checks = {
        "blind_clique_guard_delta_vs_v2 >= 0.0": gate_metrics["blind_clique_guard_delta_vs_v2"] >= 0.0,
        "blind_pi3_part_minus_unpart > 15.0": gate_metrics["blind_pi3_part_minus_unpart"] > 15.0,
        "blind_vggt_part_minus_unpart > 15.0": gate_metrics["blind_vggt_part_minus_unpart"] > 15.0,
        "blind_glomap_part_minus_unpart > 15.0": gate_metrics["blind_glomap_part_minus_unpart"] > 15.0,
        "blind_stage1_false_triggers_on_clean_models == 0": gate_metrics["blind_stage1_false_triggers_on_clean_models"] == 0,
    }
    decision = "accepted" if all(gate_checks.values()) else "rejected"

    per_col_out = {}
    for c in col_order:
        st = built[c]
        per_col_out[c] = {
            "meta": st["meta"],
            "cluster_sizes": [len(cl) for cl in st["clusters"]],
            "ood_rejected": f"{st['ood_rejected']}/{st['ood_total']}",
            "gt_self_check": st["gt_self_check"],
            "clique_guard_meta": st["cg_meta"],
            "v1_gt_pose_audits": st["v1_audits"],
            "v2_gt_pose_audits": st["v2_audits"],
            "cg_gt_pose_audits": st["cg_audits"],
            "stage1_fold_audit": st["stage1_submodels"],
            "dpp_ablation": st["dpp"],
            "scores": st["scores"],
        }

    out_doc = {
        "schema_version": "1.0",
        "experiment_id": "E32_blind_tnt_symmetric_3dgt",
        "preregistration_release_url": "https://github.com/Fanwu-long/spatial-imc/releases/tag/e32-prereg",
        "decision": decision,
        "n_collections": len(col_order),
        "n_scenes": sum(len(fc["collections"][c]) for c in col_order),
        "n_images": sum(built[c]["meta"]["n_images"] for c in col_order),
        "macros": macros,
        "gate_metrics": gate_metrics,
        "gate_checks": gate_checks,
        "per_collection": per_col_out,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    print(f"\n[E32] DONE -> {args.out} | decision={decision}")
    print("  Macros:", json.dumps(macros, indent=2))
    print("  Gate metrics:", json.dumps(gate_metrics, indent=2))
    print("  Gate checks:", json.dumps(gate_checks, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
