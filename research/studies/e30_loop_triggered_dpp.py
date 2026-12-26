"""E30: Pre-registered Loop-Triggered Surgical Disambiguation study.

Evaluates two-stage GT-free fold repair:
  Stage 1: Vectorized CPU short-cycle rotation-loop + error-weighted n-cut detector (~0.05-2s).
  Stage 2: Zero-shot Doppelgangers++ (checkpoint-dg+visym.pth) restricted STRICTLY to
           verified edges incident to Stage-1 flagged folded sub-models (V_fold).

Parts executed:
  A. 25-collection multi-scene trigger audit (IMC25 13 + ETH3D 3 + E24 5 + E29 4 = 3,087 imgs).
  B. Head-to-head Naive DPP vs Loop-Triggered DPP on 4 clean non-folded collections
     (ETs, imc2023_haiper, eth3d_architecture_courtyard, e24_tnt_vehicles_outdoor) at th=0.5 & 0.8.
  C. Surgical DPP at th=0.5 & 0.8 on the 3 previously observed folds (explicitly labeled
     observed_in_prior_audits=True: church, amy_gardens, eth3d_doppelganger_relief),
     plus GT pose audit (n_bad_after, frac_lt_5deg) and K=all cross-cut comparison.
  D. Blind unseen symmetric architectural scenes (VisymScenes test split, optional --blind-root).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from research.studies.e24_external import _models_dir_to_preds, _score_preds
from spatial_imc.config import get_settings
from spatial_imc.diagnostics._fold.dpp_disambiguator import (
    DoppelgangersPPDisambiguator,
    collect_verified_pairs,
    filter_db_by_pair_probs,
)
from spatial_imc.diagnostics._fold.repair import (
    repair_fold_blacklist_all,
    run_deterministic_ba,
)
from spatial_imc.diagnostics.fold import detect_fold_for_model

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PREREG = REPO / "experiments" / "E30.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e30_loop_triggered_dpp.json"

IMC25_DATASETS = [
    "ETs",
    "amy_gardens",
    "fbk_vineyard",
    "imc2023_haiper",
    "imc2023_heritage",
    "imc2023_theather_imc2024_church",
    "imc2024_dioscuri_baalshamin",
    "imc2024_lizard_pond",
    "pt_brandenburg_british_buckingham",
    "pt_piazzasanmarco_grandplace",
    "pt_sacrecoeur_trevi_tajmahal",
    "pt_stpeters_stpauls",
    "stairs",
]

ETH3D_COLLECTIONS = [
    "eth3d_architecture_courtyard",
    "eth3d_doppelganger_relief",
    "eth3d_indoor_outdoor_4scene",
]

E24_COLLECTIONS = [
    "e24_tnt_vehicles_outdoor",
    "e24_deepblending_mip360_indoor",
    "e24_mip360_tabletop_interior",
    "e24_mip360_botanical_foliage",
    "e24_eth3d_unused_laser_gt",
]

E29_COLLECTIONS = [
    "e29_hwgt_tum_vicon_3lab",
    "e29_hwgt_7scenes_stairs_chess_fire",
    "e29_hwgt_cross_sensor_a",
    "e29_hwgt_cross_sensor_b",
]


@dataclass(frozen=True)
class CollectionSpec:
    suite: str
    name: str
    db_path: Path
    models_dir: Path
    img_dir: Path
    gt_csv: Path
    th_csv: Path
    dataset_key: str


def _rot_err_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    tr = float(np.trace(r1 @ r2.T))
    return float(np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))))


def _load_gt_and_thresholds(spec: CollectionSpec) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[np.ndarray, str]]]:
    gt_all = pd.read_csv(spec.gt_csv)
    th_all = pd.read_csv(spec.th_csv)
    gt_df = gt_all[gt_all["dataset"] == spec.dataset_key].copy()
    th_df = th_all[th_all["dataset"] == spec.dataset_key].copy()
    gt_rots: dict[str, tuple[np.ndarray, str]] = {}
    for _, row in gt_df.iterrows():
        raw = str(row["rotation_matrix"]).strip()
        if raw and raw.lower() != "nan" and str(row["scene"]) != "outliers":
            gt_rots[str(row["image"])] = (
                np.asarray([float(v) for v in raw.split(";")], dtype=np.float64).reshape(3, 3),
                str(row["scene"]),
            )
    return gt_df, th_df, gt_rots


def _audit_models_pose_vs_gt(models_dir: Path, gt_rots: dict[str, tuple[np.ndarray, str]]) -> dict[str, Any]:
    """Audit ALL sub-models (n_reg >= 10) vs GT and report the worst (highest n_bad) sub-model."""
    import pycolmap

    if not models_dir.is_dir():
        return {"n_reg": 0, "n_gt_matched": 0, "n_bad": 0, "median_deg": None, "frac_lt_5deg": None, "bimodal_folded": False}
    candidates: list[dict[str, Any]] = []
    for d in sorted(models_dir.iterdir()):
        if not d.is_dir() or not (d / "images.bin").is_file():
            continue
        try:
            rec = pycolmap.Reconstruction(str(d))
        except Exception:
            continue
        if rec.num_reg_images() < 10:
            continue
        by_scene: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
        for im in rec.images.values():
            if not im.has_pose or im.name not in gt_rots:
                continue
            r_gt, sc = gt_rots[im.name]
            r_pr = np.asarray(im.cam_from_world().rotation.matrix(), dtype=np.float64)
            by_scene.setdefault(sc, []).append((im.name, r_pr, r_gt))
        if not by_scene:
            continue
        maj_sc, items = max(by_scene.items(), key=lambda kv: len(kv[1]))
        n = len(items)
        if n < 3:
            continue
        errs_mat = np.zeros((n, n), dtype=np.float64)
        all_errs: list[float] = []
        for i in range(n):
            _, ri_p, ri_g = items[i]
            for j in range(i + 1, n):
                _, rj_p, rj_g = items[j]
                e = _rot_err_deg(rj_p @ ri_p.T, rj_g @ ri_g.T)
                errs_mat[i, j] = errs_mat[j, i] = e
                all_errs.append(e)
        per_img_med = [float(np.median([errs_mat[i, j] for j in range(n) if j != i])) for i in range(n)]
        n_bad = int(sum(1 for e in per_img_med if e > 90.0))
        n_bad_min = min(n_bad, n - n_bad)
        candidates.append(
            {
                "model": d.name,
                "n_reg": int(rec.num_reg_images()),
                "majority_scene": maj_sc,
                "n_gt_matched": n,
                "n_bad": int(n_bad_min),
                "median_deg": round(float(np.median(all_errs)), 3),
                "frac_lt_5deg": round(float(np.mean([e < 5.0 for e in all_errs])), 4),
                "bimodal_folded": bool(n_bad_min >= 5),
            }
        )
    if not candidates:
        return {"n_reg": 0, "n_gt_matched": 0, "n_bad": 0, "median_deg": None, "frac_lt_5deg": None, "bimodal_folded": False}
    # Return the sub-model with the highest n_bad (breaking ties by largest n_reg)
    return max(candidates, key=lambda c: (c["n_bad"], c["n_reg"]))


def _list_submodel_dirs_largest_first(models_dir: Path) -> list[tuple[Path, set[str]]]:
    import pycolmap

    out: list[tuple[int, int, Path, set[str]]] = []
    if not models_dir.is_dir():
        return []
    for d in sorted(models_dir.iterdir()):
        if not d.is_dir() or not (d / "images.bin").is_file():
            continue
        try:
            r = pycolmap.Reconstruction(str(d))
            names = {im.name for im in r.images.values() if im.has_pose}
            if len(names) >= 10:
                out.append((len(names), int(r.num_points3D()), d, names))
        except Exception:
            continue
    out.sort(key=lambda x: (-x[0], -x[1], x[2].name))
    return [(d, names) for _, _, d, names in out]


def _build_all_25_specs(
    e09_root: Path,
    raw_dir: Path,
    e21_work: Path,
    e24_work: Path,
    e29_work: Path,
) -> list[CollectionSpec]:
    specs: list[CollectionSpec] = []
    for ds in IMC25_DATASETS:
        specs.append(
            CollectionSpec(
                suite="imc25",
                name=ds,
                db_path=e09_root / ds / "clean_ba" / "database.db",
                models_dir=e09_root / ds / "clean_ba" / "models",
                img_dir=raw_dir / "train" / ds,
                gt_csv=raw_dir / "train_labels.csv",
                th_csv=raw_dir / "train_thresholds.csv",
                dataset_key=ds,
            )
        )
    for col in ETH3D_COLLECTIONS:
        base = e21_work / col
        specs.append(
            CollectionSpec(
                suite="eth3d",
                name=col,
                db_path=base / "v2_clean_ba" / "database.db",
                models_dir=base / "v2_clean_ba" / "models",
                img_dir=base / "dump" / "images",
                gt_csv=base / "dump" / "gt_labels.csv",
                th_csv=base / "dump" / "thresholds.csv",
                dataset_key=col,
            )
        )
    for col in E24_COLLECTIONS:
        base = e24_work / col
        specs.append(
            CollectionSpec(
                suite="e24",
                name=col,
                db_path=base / "v2_clean_ba" / "database.db",
                models_dir=base / "v2_clean_ba" / "models",
                img_dir=base / "dump" / "images",
                gt_csv=base / "dump" / "gt_labels.csv",
                th_csv=base / "dump" / "thresholds.csv",
                dataset_key=col,
            )
        )
    for col in E29_COLLECTIONS:
        base = e29_work / col
        specs.append(
            CollectionSpec(
                suite="e29_hwgt",
                name=col,
                db_path=base / "v2_clean_ba" / "database.db",
                models_dir=base / "v2_clean_ba" / "models",
                img_dir=base / "dump" / "images",
                gt_csv=base / "dump" / "gt_labels.csv",
                th_csv=base / "dump" / "thresholds.csv",
                dataset_key=col,
            )
        )
    return specs


def _load_or_score_dpp(
    cache_path: Path,
    img_dir: Path,
    pairs: list[tuple[str, str]],
    dpp: DoppelgangersPPDisambiguator,
) -> tuple[dict[tuple[str, str], float], float]:
    if cache_path.is_file():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        probs = {(str(k.split("||")[0]), str(k.split("||")[1])): float(v) for k, v in data["probs"].items()}
        return probs, float(data["elapsed_s"])
    probs, elapsed_s = dpp.score_pairs(img_dir, pairs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_pairs": len(pairs),
        "elapsed_s": elapsed_s,
        "probs": {f"{u}||{v}": p for (u, v), p in sorted(probs.items())},
    }
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return probs, elapsed_s


def _run_blind_visym_eval(
    blind_root: Path,
    work_root: Path,
    dpp: DoppelgangersPPDisambiguator,
) -> dict[str, Any]:
    """Evaluate Stage-1 loop detector + Stage-2 surgical DPP on blind VisymScenes test scenes."""
    from spatial_imc.reconstruction.cluster_benchmark import run_aliked_lightglue_scene
    from spatial_imc.retrieval.dinov2_retriever import VisualRetriever

    meta_path = blind_root / "blind_scenes_manifest.json"
    if not meta_path.is_file():
        return {"status": "skipped", "reason": f"No blind manifest at {meta_path}", "scenes": {}}
    manifest = json.loads(meta_path.read_text(encoding="utf-8"))
    scenes = manifest.get("scenes", {})
    if not scenes:
        return {"status": "skipped", "reason": "Empty blind manifest", "scenes": {}}

    retriever = VisualRetriever(device="cuda")
    out_scenes: dict[str, Any] = {}
    n_flagged = 0
    n_gt_folded = 0
    n_tp = 0
    n_fp = 0

    for sname, sinfo in sorted(scenes.items()):
        img_dir = Path(sinfo["image_dir"])
        all_names = sorted(p.name for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        s_work = work_root / "blind_visym" / sname
        ba_dir = s_work / "v1_ba"
        db_path = ba_dir / "database.db"
        models_dir = ba_dir / "models"
        if not (db_path.is_file() and models_dir.is_dir()):
            models_dir, db_path, _, _ = run_aliked_lightglue_scene(
                sname, img_dir, all_names, ba_dir, retriever=retriever, gt_scene_by_image={}, top_k=min(25, len(all_names) - 1), min_score=0.25, num_threads=1
            )

        # Stage-1 GT-free loop detector on largest sub-model
        sub_dirs = _list_submodel_dirs_largest_first(models_dir)
        m0_dir, m0_nodes = sub_dirs[0] if sub_dirs else (None, set())
        t0 = time.perf_counter()
        fd = detect_fold_for_model(db_path, m0_dir) if m0_dir is not None else {"fold_detected": False, "n_folded_pred": 0, "max_loop_residual_deg": 0.0}
        s1_s = round(time.perf_counter() - t0, 3)
        flagged = bool(fd.get("fold_detected"))

        # Check pair-level GT labels if provided in manifest (positive=same place, negative=doppelganger!)
        gt_neg_pairs = {
            tuple(sorted((str(a), str(b))))
            for a, b in sinfo.get("gt_negative_pairs", [])
        }
        gt_pos_pairs = {
            tuple(sorted((str(a), str(b))))
            for a, b in sinfo.get("gt_positive_pairs", [])
        }
        ver_pairs = set(collect_verified_pairs(db_path))
        ver_in_m0 = set(collect_verified_pairs(db_path, node_subset=m0_nodes)) if m0_nodes else set()
        gt_neg_verified_in_m0 = len(ver_in_m0 & gt_neg_pairs)
        gt_pos_verified_in_m0 = len(ver_in_m0 & gt_pos_pairs)

        # Also check whether m0 has a bimodal 180-deg loop residual > 140 deg on verified edges
        entry: dict[str, Any] = {
            "n_images": len(all_names),
            "n_reg_m0": len(m0_nodes),
            "n_verified_total": len(ver_pairs),
            "n_verified_in_m0": len(ver_in_m0),
            "gt_neg_pairs_in_manifest": len(gt_neg_pairs),
            "gt_pos_pairs_in_manifest": len(gt_pos_pairs),
            "gt_neg_verified_in_m0": gt_neg_verified_in_m0,
            "gt_pos_verified_in_m0": gt_pos_verified_in_m0,
            "stage1_flagged": flagged,
            "stage1_n_folded_pred": int(fd.get("n_folded_pred", 0)),
            "stage1_max_loop_res_deg": fd.get("max_loop_residual_deg"),
            "stage1_cpu_s": s1_s,
        }

        if flagged and m0_nodes:
            n_flagged += 1
            if gt_neg_verified_in_m0 > 0:
                n_tp += 1
                n_gt_folded += 1
            else:
                n_fp += 1
            cand_pairs = sorted(ver_in_m0)
            probs, gpu_s = _load_or_score_dpp(work_root / "cache" / f"blind_{sname}_surgical_probs.json", img_dir, cand_pairs, dpp)
            entry["stage2_surgical_gpu_s"] = gpu_s
            entry["stage2_n_pairs_scored"] = len(cand_pairs)
            for th_tag, th_val in (("th05", 0.5), ("th08", 0.8)):
                rep_dir = s_work / f"surgical_dpp_{th_tag}"
                rep_db = rep_dir / "database.db"
                rep_models = rep_dir / "models"
                n_rm = filter_db_by_pair_probs(db_path, rep_db, probs, threshold=th_val)
                if not rep_models.is_dir():
                    run_deterministic_ba(rep_db, img_dir, rep_models, num_threads=1)
                r_subs = _list_submodel_dirs_largest_first(rep_models)
                rm0_dir, rm0_nodes = r_subs[0] if r_subs else (None, set())
                fd_after = detect_fold_for_model(rep_db, rm0_dir) if rm0_dir is not None else {"fold_detected": False, "n_folded_pred": 0, "max_loop_residual_deg": 0.0}
                ver_after = set(collect_verified_pairs(rep_db, node_subset=rm0_nodes)) if rm0_nodes else set()
                entry[f"surgical_dpp_{th_tag}"] = {
                    "threshold": th_val,
                    "n_edges_removed": n_rm,
                    "n_reg_m0_after": len(rm0_nodes),
                    "fold_detected_after": bool(fd_after.get("fold_detected")),
                    "n_folded_pred_after": int(fd_after.get("n_folded_pred", 0)),
                    "gt_neg_verified_in_m0_after": len(ver_after & gt_neg_pairs),
                    "gt_pos_verified_in_m0_after": len(ver_after & gt_pos_pairs),
                }
        else:
            if gt_neg_verified_in_m0 >= 5 and float(fd.get("max_loop_residual_deg") or 0.0) >= 140.0:
                n_gt_folded += 1

        out_scenes[sname] = entry
        print(
            f"  [Blind Visym] {sname}: n={len(all_names)} m0={len(m0_nodes)} "
            f"flagged={flagged} gt_neg_in_m0={gt_neg_verified_in_m0} s1={s1_s:.2f}s",
            flush=True,
        )

    del retriever
    return {
        "status": "ok",
        "source": manifest.get("source", "doppelgangers25/VisymScenes"),
        "n_scenes": len(out_scenes),
        "n_flagged": n_flagged,
        "n_gt_neg_backed_flags": n_tp,
        "n_unbacked_flags": n_fp,
        "scenes": out_scenes,
    }


def main(argv: list[str] | None = None) -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    ap.add_argument("--work-root", type=Path, default=s.runs_root / "e30_dpp")
    ap.add_argument("--e09-root", type=Path, default=s.e09_root or (s.runs_root / "e09"))
    ap.add_argument("--raw-dir", type=Path, default=s.raw_dir or (s.data_root / "raw"))
    ap.add_argument("--e21-work", type=Path, default=s.e21_root or (s.runs_root / "e21_eth3d_ood" / "runs"))
    ap.add_argument("--e24-work", type=Path, default=s.e24_work_root or (s.runs_root / "e24_external" / "runs"))
    ap.add_argument("--e29-work", type=Path, default=s.runs_root / "e29_hwgt" / "runs")
    ap.add_argument("--metric-dir", type=Path, default=s.resolved_metric_dir())
    ap.add_argument("--dpp-src", type=Path, default=s.dpp_src_path)
    ap.add_argument("--dpp-ckpt", type=Path, default=s.dpp_ckpt_path)
    ap.add_argument("--blind-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    prereg = json.loads(args.prereg.read_text(encoding="utf-8"))
    if str(args.metric_dir) not in sys.path:
        sys.path.insert(0, str(args.metric_dir))
    import metric as imc_metric

    all_specs = _build_all_25_specs(args.e09_root, args.raw_dir, args.e21_work, args.e24_work, args.e29_work)
    spec_by_name = {sp.name: sp for sp in all_specs}
    cache_dir = args.work_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # ── Part A: 25-Collection Vectorized Stage-1 Trigger Audit ──
    print("=== [E30 Part A] 25-Collection Stage-1 Loop Detector Trigger Audit ===", flush=True)
    part_a_cache = cache_dir / "part_a_audit_25.json"
    if part_a_cache.is_file():
        cached_a = json.loads(part_a_cache.read_text(encoding="utf-8"))
        audit_25 = cached_a["audit_25"]
        flagged_info_by_col = cached_a["flagged_info_by_col"]
        print(f"  [Part A cache] Loaded {len(audit_25)} collections from {part_a_cache}", flush=True)
    else:
        audit_25 = {}
        flagged_info_by_col = {}
        for sp in all_specs:
            sub_dirs = _list_submodel_dirs_largest_first(sp.models_dir)
            t0 = time.perf_counter()
            flagged_models: list[dict[str, Any]] = []
            max_loop = 0.0
            for mdir, mnodes in sub_dirs[:3]:
                fd = detect_fold_for_model(sp.db_path, mdir)
                ml = float(fd.get("max_loop_residual_deg") or 0.0)
                if ml > max_loop:
                    max_loop = ml
                if fd.get("fold_detected"):
                    flagged_models.append(
                        {
                            "model": mdir.name,
                            "n_nodes": len(mnodes),
                            "nodes": sorted(mnodes),
                            "n_folded_pred": int(fd.get("n_folded_pred", 0)),
                            "good_images": sorted(fd.get("good_images", [])),
                            "folded_images": sorted(fd.get("folded_images", [])),
                            "max_loop_residual_deg": ml,
                        }
                    )
            s1_s = round(time.perf_counter() - t0, 3)
            n_ver_tot = len(collect_verified_pairs(sp.db_path))
            v_fold_nodes = sorted({u for fm in flagged_models for u in fm["nodes"]})
            n_ver_fold = len(collect_verified_pairs(sp.db_path, node_subset=set(v_fold_nodes))) if v_fold_nodes else 0
            is_flagged = len(flagged_models) > 0
            audit_25[sp.name] = {
                "suite": sp.suite,
                "fold_detected": is_flagged,
                "n_flagged_models": len(flagged_models),
                "n_folded_pred_total": sum(fm["n_folded_pred"] for fm in flagged_models),
                "max_loop_residual_deg": round(max_loop, 3),
                "stage1_cpu_s": s1_s,
                "n_verified_edges_total": n_ver_tot,
                "n_verified_edges_surgical": n_ver_fold,
            }
            flagged_info_by_col[sp.name] = {"flagged_models": flagged_models, "v_fold_nodes": v_fold_nodes, "stage1_cpu_s": s1_s}
            print(
                f"  [Part A] {sp.suite:8s} {sp.name:36s}: flagged={str(is_flagged):5s} "
                f"s1={s1_s:5.3f}s edges={n_ver_tot:5d} surgical={n_ver_fold:4d}",
                flush=True,
            )
        part_a_cache.write_text(
            json.dumps({"audit_25": audit_25, "flagged_info_by_col": flagged_info_by_col}, indent=2),
            encoding="utf-8",
        )

    dpp = DoppelgangersPPDisambiguator(dpp_src_path=args.dpp_src, dpp_ckpt_path=args.dpp_ckpt, batch_size=16, device="cuda")
    assert dpp.is_available(), f"Doppelgangers++ unavailable: {dpp.unavailable_reason()}"

    # ── Part B: 4 Clean Collections Head-to-Head (Naive DPP vs Loop-Triggered DPP) ──
    print("\n=== [E30 Part B] 4 Clean Collections: Naive DPP vs Loop-Triggered DPP ===", flush=True)
    clean_cols = list(prereg["frozen_parameters"]["clean_head_to_head_collections"])
    clean4_out: dict[str, Any] = {}
    tot_naive_gpu_s = 0.0
    tot_s1_cpu_s = 0.0
    for col in clean_cols:
        sp = spec_by_name[col]
        gt_df, th_df, _ = _load_gt_and_thresholds(sp)
        all_names = sorted(str(x) for x in gt_df["image"].tolist())
        sc_v2 = _score_preds(_models_dir_to_preds(sp.models_dir, all_names), sp.dataset_key, gt_df, th_df, imc_metric)
        all_pairs = collect_verified_pairs(sp.db_path)
        probs, gpu_s = _load_or_score_dpp(cache_dir / f"clean_{col}_naive_probs.json", sp.img_dir, all_pairs, dpp)
        tot_naive_gpu_s += gpu_s
        s1_s = float(audit_25[col]["stage1_cpu_s"])
        tot_s1_cpu_s += s1_s

        naive_res: dict[str, Any] = {}
        for th_tag, th_val in (("th05", 0.5), ("th08", 0.8)):
            out_dir = args.work_root / "clean4" / col / f"naive_dpp_{th_tag}"
            rep_db = out_dir / "database.db"
            rep_models = out_dir / "models"
            n_rm = filter_db_by_pair_probs(sp.db_path, rep_db, probs, threshold=th_val)
            if not rep_models.is_dir():
                run_deterministic_ba(rep_db, sp.img_dir, rep_models, num_threads=1)
            sc = _score_preds(_models_dir_to_preds(rep_models, all_names), sp.dataset_key, gt_df, th_df, imc_metric)
            naive_res[th_tag] = {
                "threshold": th_val,
                "n_edges_removed": n_rm,
                "frac_edges_removed": round(n_rm / max(1, len(all_pairs)), 4),
                **sc,
                "delta_vs_v2": round(sc["imc25"] - sc_v2["imc25"], 4),
            }

        is_trig = bool(audit_25[col]["fold_detected"])
        clean4_out[col] = {
            "suite": sp.suite,
            "n_verified_edges": len(all_pairs),
            "v2_clean_ba": sc_v2,
            "naive_dpp_gpu_s": gpu_s,
            "naive_dpp_th05": naive_res["th05"],
            "naive_dpp_th08": naive_res["th08"],
            "loop_triggered": is_trig,
            "loop_stage1_cpu_s": s1_s,
            "loop_stage2_gpu_s": 0.0 if not is_trig else gpu_s,
            "loop_triggered_imc25": sc_v2["imc25"] if not is_trig else naive_res["th05"]["imc25"],
            "loop_triggered_delta_vs_v2": 0.0 if not is_trig else naive_res["th05"]["delta_vs_v2"],
            "speedup_vs_naive": round(gpu_s / max(1e-3, s1_s), 1) if not is_trig else 1.0,
        }
        print(
            f"  [Clean4] {col:30s}: V2={sc_v2['imc25']:.2f} | "
            f"Naive@0.5={naive_res['th05']['imc25']:.2f} ({naive_res['th05']['delta_vs_v2']:+.2f}) | "
            f"Naive@0.8={naive_res['th08']['imc25']:.2f} ({naive_res['th08']['delta_vs_v2']:+.2f}) | "
            f"LoopTrig={clean4_out[col]['loop_triggered_imc25']:.2f} (gpu={gpu_s:.1f}s vs cpu={s1_s:.3f}s, {clean4_out[col]['speedup_vs_naive']}x)",
            flush=True,
        )

    # ── Part C: 3 Previously Observed Folds (Explicitly Labeled) ──
    print("\n=== [E30 Part C] 3 Previously Observed Folds: Surgical DPP (th=0.5 & 0.8) vs K=all ===", flush=True)
    obs3_cols = list(prereg["frozen_parameters"]["previously_observed_folds_explicitly_labeled"])
    obs3_out: dict[str, Any] = {}
    for col in obs3_cols:
        sp = spec_by_name[col]
        gt_df, th_df, gt_rots = _load_gt_and_thresholds(sp)
        all_names = sorted(str(x) for x in gt_df["image"].tolist())
        sc_v2 = _score_preds(_models_dir_to_preds(sp.models_dir, all_names), sp.dataset_key, gt_df, th_df, imc_metric)
        gt_before = _audit_models_pose_vs_gt(sp.models_dir, gt_rots)

        finfo = flagged_info_by_col[col]
        v_fold = set(finfo["v_fold_nodes"])
        n_total_edges = len(collect_verified_pairs(sp.db_path))
        surg_pairs = collect_verified_pairs(sp.db_path, node_subset=v_fold)
        probs, gpu_s = _load_or_score_dpp(cache_dir / f"obs3_{col}_surgical_probs.json", sp.img_dir, surg_pairs, dpp)

        # K=all cross-cut baseline for direct comparison
        cuts = [(set(fm["good_images"]), set(fm["folded_images"])) for fm in finfo["flagged_models"]]
        kall_dir = args.work_root / "obs3" / col / "kall_crosscut"
        kall_models = kall_dir / "models"
        if not kall_models.is_dir():
            kall_models, kall_rm, _ = repair_fold_blacklist_all(sp.db_path, sp.img_dir, kall_dir, cuts, num_threads=1)
        else:
            kall_rm = -1
        sc_kall = _score_preds(_models_dir_to_preds(kall_models, all_names), sp.dataset_key, gt_df, th_df, imc_metric)
        gt_kall = _audit_models_pose_vs_gt(kall_models, gt_rots)

        surg_res: dict[str, Any] = {}
        for th_tag, th_val in (("th05", 0.5), ("th08", 0.8)):
            out_dir = args.work_root / "obs3" / col / f"surgical_dpp_{th_tag}"
            rep_db = out_dir / "database.db"
            rep_models = out_dir / "models"
            n_rm = filter_db_by_pair_probs(sp.db_path, rep_db, probs, threshold=th_val)
            if not rep_models.is_dir():
                run_deterministic_ba(rep_db, sp.img_dir, rep_models, num_threads=1)
            sc = _score_preds(_models_dir_to_preds(rep_models, all_names), sp.dataset_key, gt_df, th_df, imc_metric)
            gt_after = _audit_models_pose_vs_gt(rep_models, gt_rots)
            surg_res[th_tag] = {
                "threshold": th_val,
                "n_edges_removed": n_rm,
                "frac_surgical_edges_removed": round(n_rm / max(1, len(surg_pairs)), 4),
                **sc,
                "delta_vs_v2": round(sc["imc25"] - sc_v2["imc25"], 4),
                "gt_pose_audit_after": gt_after,
            }

        obs3_out[col] = {
            "suite": sp.suite,
            "observed_in_prior_audits": True,
            "n_verified_edges_total": n_total_edges,
            "n_verified_edges_surgical": len(surg_pairs),
            "surgical_edge_fraction": round(len(surg_pairs) / max(1, n_total_edges), 4),
            "stage1_cpu_s": finfo["stage1_cpu_s"],
            "stage2_surgical_gpu_s": gpu_s,
            "v2_clean_ba": sc_v2,
            "gt_pose_audit_before": gt_before,
            "kall_crosscut": {**sc_kall, "delta_vs_v2": round(sc_kall["imc25"] - sc_v2["imc25"], 4), "n_edges_removed": kall_rm, "gt_pose_audit_after": gt_kall},
            "surgical_dpp_th05": surg_res["th05"],
            "surgical_dpp_th08": surg_res["th08"],
        }
        print(
            f"  [Obs3] {col:32s}: V2={sc_v2['imc25']:.2f} (n_bad={gt_before['n_bad']}) | "
            f"K=all={sc_kall['imc25']:.2f} ({sc_kall['imc25']-sc_v2['imc25']:+.2f}) | "
            f"Surg@0.5={surg_res['th05']['imc25']:.2f} ({surg_res['th05']['delta_vs_v2']:+.2f}, n_bad={surg_res['th05']['gt_pose_audit_after']['n_bad']}) | "
            f"Surg@0.8={surg_res['th08']['imc25']:.2f} ({surg_res['th08']['delta_vs_v2']:+.2f}, n_bad={surg_res['th08']['gt_pose_audit_after']['n_bad']}) | "
            f"edges={len(surg_pairs)}/{n_total_edges} gpu={gpu_s:.1f}s",
            flush=True,
        )

    # ── Part D: Blind Unseen Symmetric Scenes (if prepared) ──
    blind_out = (
        _run_blind_visym_eval(args.blind_root, args.work_root, dpp)
        if args.blind_root is not None
        else {"status": "not_provided", "scenes": {}}
    )
    dpp.unload()

    # ── Summary & Pre-Registered Acceptance Gates ──
    clean4_speedup = round(tot_naive_gpu_s / max(1e-3, tot_s1_cpu_s), 2)
    clean4_loop_drop = round(float(np.mean([clean4_out[c]["loop_triggered_delta_vs_v2"] for c in clean_cols])), 4)
    clean4_naive_delta_05 = round(float(np.mean([clean4_out[c]["naive_dpp_th05"]["delta_vs_v2"] for c in clean_cols])), 4)
    clean4_naive_delta_08 = round(float(np.mean([clean4_out[c]["naive_dpp_th08"]["delta_vs_v2"] for c in clean_cols])), 4)

    obs3_mean_delta_05 = round(float(np.mean([obs3_out[c]["surgical_dpp_th05"]["delta_vs_v2"] for c in obs3_cols])), 4)
    obs3_mean_delta_08 = round(float(np.mean([obs3_out[c]["surgical_dpp_th08"]["delta_vs_v2"] for c in obs3_cols])), 4)
    obs3_mean_delta_kall = round(float(np.mean([obs3_out[c]["kall_crosscut"]["delta_vs_v2"] for c in obs3_cols])), 4)
    obs3_max_nbad_05 = int(max(obs3_out[c]["surgical_dpp_th05"]["gt_pose_audit_after"]["n_bad"] for c in obs3_cols))
    obs3_max_nbad_08 = int(max(obs3_out[c]["surgical_dpp_th08"]["gt_pose_audit_after"]["n_bad"] for c in obs3_cols))

    # IMC25 13-set macro with Loop-Triggered Surgical DPP
    imc25_base_scores = {}
    e09_json = json.loads((REPO / "benchmarks" / "routing_study" / "e09_routing_study.json").read_text(encoding="utf-8"))
    for ds in IMC25_DATASETS:
        imc25_base_scores[ds] = float(e09_json["per_dataset"][ds]["variants"]["V2_clean_ba"]["imc25"])
    imc25_surg05 = {ds: obs3_out[ds]["surgical_dpp_th05"]["imc25"] if ds in obs3_out else imc25_base_scores[ds] for ds in IMC25_DATASETS}
    imc25_surg08 = {ds: obs3_out[ds]["surgical_dpp_th08"]["imc25"] if ds in obs3_out else imc25_base_scores[ds] for ds in IMC25_DATASETS}
    imc25_v2_macro = round(float(np.mean(list(imc25_base_scores.values()))), 4)
    imc25_surg05_macro = round(float(np.mean(list(imc25_surg05.values()))), 4)
    imc25_surg08_macro = round(float(np.mean(list(imc25_surg08.values()))), 4)

    gate_metrics = {
        "clean4_gpu_speedup_loop_vs_naive": clean4_speedup,
        "clean4_loop_triggered_overpruning_drop": clean4_loop_drop,
        "clean4_naive_dpp_mean_delta_th05": clean4_naive_delta_05,
        "clean4_naive_dpp_mean_delta_th08": clean4_naive_delta_08,
        "observed3_fold_mean_delta_th05": obs3_mean_delta_05,
        "observed3_fold_mean_delta_th08": obs3_mean_delta_08,
        "observed3_fold_mean_delta_kall": obs3_mean_delta_kall,
        "observed3_fold_max_nbad_after_th05": obs3_max_nbad_05,
        "observed3_fold_max_nbad_after_th08": obs3_max_nbad_08,
        "all25_n_flagged": sum(1 for v in audit_25.values() if v["fold_detected"]),
        "all25_n_false_triggers_on_clean22": sum(1 for k, v in audit_25.items() if k not in obs3_cols and v["fold_detected"]),
        "imc25_13_v2_clean_ba_macro": imc25_v2_macro,
        "imc25_13_loop_triggered_dpp_th05_macro": imc25_surg05_macro,
        "imc25_13_loop_triggered_dpp_th08_macro": imc25_surg08_macro,
        "imc25_13_delta_th05_vs_v2": round(imc25_surg05_macro - imc25_v2_macro, 4),
    }
    gate_checks = {
        "clean4_gpu_speedup_loop_vs_naive > 20.0": clean4_speedup > 20.0,
        "clean4_loop_triggered_overpruning_drop == 0.0": clean4_loop_drop == 0.0,
        "observed3_fold_mean_delta_th05 > 5.0": obs3_mean_delta_05 > 5.0,
        "observed3_fold_max_nbad_after_th05 <= 2": obs3_max_nbad_05 <= 2,
    }
    decision = "accepted" if all(gate_checks.values()) else "rejected"

    payload = {
        "schema_version": "1.0",
        "experiment_id": prereg["id"],
        "preregistration_release_url": "https://github.com/Fanwu-long/spatial-imc/releases/tag/e30-prereg",
        "decision": decision,
        "gate_metrics": gate_metrics,
        "gate_checks": gate_checks,
        "all_25_trigger_audit": audit_25,
        "clean4_head_to_head": {
            "total_naive_gpu_s": round(tot_naive_gpu_s, 2),
            "total_stage1_cpu_s": round(tot_s1_cpu_s, 3),
            "speedup_loop_vs_naive": clean4_speedup,
            "collections": clean4_out,
        },
        "observed3_fold_repair": obs3_out,
        "blind_symmetric_eval": blind_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== [E30 SUMMARY] ===", flush=True)
    print(json.dumps({"decision": decision, "gate_metrics": gate_metrics, "gate_checks": gate_checks}, indent=2), flush=True)
    print(f"[E30] Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
