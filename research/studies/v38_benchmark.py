"""Reproducible Full v3.8.0 End-to-End Benchmark Runner (E07).

Runs on real IMC25 multi-scene datasets comparing:
  1. Unpruned ALIKED+LightGlue BA vs Two-Pass Clean BA (monotone non-negative LODO pruner,
     connectivity-safe degree floor ``min_node_degree=3``, ``min_rescue_prob=0.20``).
  2. Unified ``run_routed_hybrid_3d`` (v3.8.0) at ``DA3-BASE 504px`` with:
     - True depth-gradient surface normals
     - Exact mixed-aspect resize + batch center-crop intrinsics inversion
     - Per-model sparse-point routing (no global-sum leakage)
     - CGRSB NCut pre-filter & model/res-aware confidence trigger
  3. Real Sim(3) overlapping submap pose + point-cloud fusion on ``imc2023_theather_imc2024_church``.

Scores exact predictions with official IMC25 ``metric.py`` and standard foundation metrics.
"""
from __future__ import annotations

import argparse
from contextlib import closing, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from spatial_imc.foundation.da3_reconstructor import DA3Config, reconstruct_cluster_da3
from spatial_imc.foundation.hybrid_pipeline import (
    RoutingPolicy,
    fuse_submap_pointclouds_sim3,
    merge_overlapping_submap_poses,
    partition_match_graph_to_clusters,
    run_routed_hybrid_3d,
)
from spatial_imc.foundation.orchestrator import extract_ba_poses_with_model_counts
from spatial_imc.graph_ml.edge_pruner import (
    EdgeObservation,
    MatchGraphEdgePruner,
    build_edge_feature_matrix,
)
from spatial_imc.reconstruction.cluster_benchmark import run_pruned_sfm_from_db

COLMAP_PAIR_ID_STRIDE = 2147483647


def _load_edges_from_db(dataset_name: str, db_path: Path) -> tuple[list[str], list[EdgeObservation]]:
    with closing(sqlite3.connect(str(db_path))) as con:
        id2n = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        raw_m = {int(p): int(r or 0) for p, r in con.execute("SELECT pair_id, rows FROM matches")}
        tvg = list(con.execute("SELECT pair_id, rows, config FROM two_view_geometries"))
    obs: list[EdgeObservation] = []
    for pid, inl, cfg_id in tvg:
        if not inl or inl <= 0:
            continue
        pid = int(pid)
        i0 = pid // COLMAP_PAIR_ID_STRIDE
        i1 = pid % COLMAP_PAIR_ID_STRIDE
        n0, n1 = id2n.get(i0), id2n.get(i1)
        if not n0 or not n1:
            continue
        rm = max(raw_m.get(pid, int(inl)), int(inl))
        obs.append(
            EdgeObservation(
                dataset=dataset_name,
                image0=n0,
                image1=n1,
                raw_matches=rm,
                inliers=int(inl),
                conf_mean=0.0,
                conf_median=0.0,
                conf_p90=0.0,
                conf_std=0.0,
                spatial_spread_0=0.0,
                spatial_spread_1=0.0,
                visual_cosine=0.0,
                geom_config=int(cfg_id),
            )
        )
    return sorted(id2n.values()), obs


def _parse_pose_str(r_str: str, t_str: str) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        r = np.array([float(x) for x in str(r_str).split(";")], dtype=np.float64).reshape(3, 3)
        t = np.array([float(x) for x in str(t_str).split(";")], dtype=np.float64).reshape(3)
        return (r, t) if (np.isfinite(r).all() and np.isfinite(t).all()) else None
    except Exception:
        return None


def _score_imc25(
    imc_metric: Any,
    dataset_name: str,
    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]],
    gt_ds: pd.DataFrame,
    th_ds: pd.DataFrame,
    tmp_dir: Path,
) -> dict[str, float]:
    rows = []
    for _, row in gt_ds.iterrows():
        img = row["image"]
        sc, r_mat, t_vec = preds.get(img, ("outliers", None, None))
        if sc != "outliers" and r_mat is not None and t_vec is not None:
            r_str = ";".join(f"{float(v):.8f}" for v in np.asarray(r_mat).reshape(-1))
            t_str = ";".join(f"{float(v):.8f}" for v in np.asarray(t_vec).reshape(-1))
        else:
            sc = "outliers"
            r_str = ";".join(["nan"] * 9)
            t_str = ";".join(["nan"] * 3)
        rows.append(
            {"dataset": dataset_name, "scene": sc, "image": img, "rotation_matrix": r_str, "translation_vector": t_str}
        )
    tmp_dir.mkdir(parents=True, exist_ok=True)
    gt_p = tmp_dir / f"{dataset_name}_gt.csv"
    pr_p = tmp_dir / f"{dataset_name}_pred.csv"
    th_p = tmp_dir / f"{dataset_name}_th.csv"
    gt_ds.to_csv(gt_p, index=False)
    pd.DataFrame(rows).to_csv(pr_p, index=False)
    th_ds.to_csv(th_p, index=False)

    buf = io.StringIO()
    with redirect_stdout(buf):
        res = imc_metric.score(gt_csv=str(gt_p), user_csv=str(pr_p), thresholds_csv=str(th_p), verbose=True)
    out_txt = buf.getvalue()
    score_val = float(res[0][0]) if isinstance(res, tuple) and isinstance(res[0], (tuple, list)) else float(res)
    m_re = re.search(r"mAA=([0-9.]+)%,\s*clusterness=([0-9.]+)%", out_txt)
    return {
        "imc25_score": round(score_val, 4),
        "imc25_maa": round(float(m_re.group(1)), 4) if m_re else 0.0,
        "imc25_clust": round(float(m_re.group(2)), 4) if m_re else 0.0,
    }


def _compute_pose_metrics(
    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]],
    gt_ds: pd.DataFrame,
) -> dict[str, float | None]:
    rot_errs: list[float] = []
    cam_errs: list[float] = []
    total_gt_pairs = 0
    for gt_scene, grp in gt_ds.groupby("scene"):
        if gt_scene == "outliers":
            continue
        gt_items = []
        for _, row in grp.iterrows():
            parsed = _parse_pose_str(row["rotation_matrix"], row["translation_vector"])
            if parsed is not None:
                gt_items.append((row["image"], parsed[0], parsed[1]))
        n_gt = len(gt_items)
        if n_gt < 2:
            continue
        total_gt_pairs += n_gt * (n_gt - 1) // 2
        buckets: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
        for img, rg, tg in gt_items:
            sc, rp, tp = preds.get(img, ("outliers", None, None))
            if sc != "outliers" and rp is not None and tp is not None:
                buckets.setdefault(sc, []).append((rg, tg, rp, tp))
        if not buckets:
            continue
        best = max(buckets.values(), key=len)
        m = len(best)
        if m < 2:
            continue
        for i in range(m):
            rg_i, _, rp_i, _ = best[i]
            for j in range(i + 1, m):
                rg_j, _, rp_j, _ = best[j]
                dr_g = rg_j @ rg_i.T
                dr_p = rp_j @ rp_i.T
                ang = float(np.degrees(np.arccos(np.clip((np.trace(dr_p @ dr_g.T) - 1.0) / 2.0, -1.0, 1.0))))
                rot_errs.append(ang)
        if m >= 3:
            cg = np.array([-rg.T @ tg for rg, tg, _, _ in best])
            cp = np.array([-rp.T @ tp for _, _, rp, tp in best])
            mu_p, mu_g = cp.mean(0), cg.mean(0)
            xp, xg = cp - mu_p, cg - mu_g
            denom = float(np.sum(xp**2)) / m
            if denom > 1e-12:
                u, s, vt = np.linalg.svd((xg.T @ xp) / m)
                d = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
                r_al = u @ np.diag([1.0, 1.0, d]) @ vt
                scale = float(np.sum(s * np.array([1.0, 1.0, d]))) / denom
                t_al = mu_g - scale * (r_al @ mu_p)
                cp_al = scale * (cp @ r_al.T) + t_al
                cam_errs.extend(np.linalg.norm(cp_al - cg, axis=1).tolist())
    if total_gt_pairs == 0:
        return {"rra_5": 0.0, "rra_15": 0.0, "median_rot_err_deg": None, "median_cam_err_m": None}
    return {
        "rra_5": round(100.0 * sum(1 for e in rot_errs if e <= 5.0) / float(total_gt_pairs), 2),
        "rra_15": round(100.0 * sum(1 for e in rot_errs if e <= 15.0) / float(total_gt_pairs), 2),
        "median_rot_err_deg": round(float(np.median(rot_errs)), 2) if rot_errs else None,
        "median_cam_err_m": round(float(np.median(cam_errs)), 4) if cam_errs else None,
    }


def main() -> None:
    data_root = Path(os.environ.get("IMC_DATA_ROOT", str(REPO / "data")))
    metric_dir = Path(os.environ.get("IMC_METRIC_DIR", str(REPO / "vendor" / "imc25-utils")))
    da3_src = os.environ.get("DA3_SRC_PATH", "")
    if "HF_HOME" in os.environ:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    ap = argparse.ArgumentParser(description="Run full v3.8.0 end-to-end benchmark (E07).")
    ap.add_argument("--raw-dir", type=Path, default=data_root / "raw")
    ap.add_argument("--cluster-runs-dir", type=Path, default=data_root / "cluster_runs")
    ap.add_argument("--work-dir", type=Path, default=REPO / "runs" / "v38_full_bench")
    ap.add_argument("--datasets", nargs="+", default=["ETs", "stairs", "imc2023_haiper", "imc2023_theather_imc2024_church"])
    ap.add_argument("--process-res", type=int, default=504)
    ap.add_argument("--edge-threshold", type=float, default=0.45)
    ap.add_argument("--ba-threads", type=int, default=1, help="COLMAP BA threads (default=1 for deterministic canonical eval).")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    sys.path.insert(0, str(metric_dir))
    import metric as imc_metric

    gt_all = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_all = pd.read_csv(args.raw_dir / "train_thresholds.csv")
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
    da3_cfg = DA3Config(
        model_id="depth-anything/DA3-BASE",
        process_res=args.process_res,
        conf_thresh_percentile=40.0,
        max_points=60_000,
        web_max_points=8_000,
        binary_ply=True,
        sampling_method="voxel",
        normal_mode="surface",
        rescale_intrinsics_to_source=True,
        export_3dgs=True,
        da3_src_path=da3_src if Path(da3_src).is_dir() else None,
    )
    policy = RoutingPolicy(min_registered_ratio=0.40, min_sparse_points3d=200, use_cgrsb=True)
    tmp_eval = args.work_dir / "_eval_tmp"

    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment_id": "E07_v38_monotone_clean_ba_and_crop",
        "model_id": da3_cfg.model_id,
        "process_res": da3_cfg.process_res,
        "pruner_family": pruner.metadata.get("model_family"),
        "pruner_lodo_oof_roc_auc": pruner.metadata.get("lodo_oof_roc_auc"),
        "pruner_lodo_macro_ds_roc_auc": pruner.metadata.get("lodo_macro_dataset_roc_auc"),
        "edge_threshold": args.edge_threshold,
        "normal_mode": da3_cfg.normal_mode,
        "datasets": {},
    }

    unpruned_scores = []
    clean_ba_scores = []
    v38_scores = []

    for ds in args.datasets:
        t0 = time.perf_counter()
        img_dir = args.raw_dir / "train" / ds
        db_path = args.cluster_runs_dir / ds / "aliked_lightglue" / "database.db"
        unpruned_models_dir = args.cluster_runs_dir / ds / "aliked_lightglue" / "models"
        gt_ds = gt_all[gt_all["dataset"] == ds].copy()
        th_ds = th_all[th_all["dataset"] == ds].copy()

        # 0. Score unpruned BA baseline
        up_poses, up_mids, _, _ = extract_ba_poses_with_model_counts(unpruned_models_dir)
        up_preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {
            img: ((up_mids[img], up_poses[img][0], up_poses[img][1]) if img in up_poses else ("outliers", None, None))
            for img in gt_ds["image"]
        }
        up_imc = _score_imc25(imc_metric, ds, up_preds, gt_ds, th_ds, tmp_eval)

        # 1. Monotone LODO connectivity-safe pruning + Two-Pass Clean BA (REAL COLMAP incremental BA!)
        image_names, edge_obs = _load_edges_from_db(ds, db_path)
        X = build_edge_feature_matrix(edge_obs)
        probs = pruner.predict_proba(X)
        keep_mask = pruner.keep_mask_connectivity_safe(
            edge_obs, X, threshold=args.edge_threshold, min_node_degree=3, min_rescue_prob=0.20
        )
        drop_pairs: set[tuple[str, str]] = set()
        pruned_weights: dict[tuple[str, str], float] = {}
        for obs, prob, kept in zip(edge_obs, probs, keep_mask):
            key = (obs.image0, obs.image1) if obs.image0 < obs.image1 else (obs.image1, obs.image0)
            if not kept:
                drop_pairs.add(key)
            else:
                eff = max(float(prob), float(args.edge_threshold))
                if key not in pruned_weights or eff > pruned_weights[key]:
                    pruned_weights[key] = eff

        clean_work = args.work_dir / ds / "clean_ba"
        clean_models_dir, clean_ba_sec = run_pruned_sfm_from_db(
            source_db_path=db_path,
            scene_dir=img_dir,
            image_names=image_names,
            pruned_work_dir=clean_work,
            drop_pairs=drop_pairs,
        )
        cl_poses, cl_mids, cl_total_pts, cl_pts_by_model = extract_ba_poses_with_model_counts(clean_models_dir)
        cl_preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {
            img: ((cl_mids[img], cl_poses[img][0], cl_poses[img][1]) if img in cl_poses else ("outliers", None, None))
            for img in gt_ds["image"]
        }
        cl_imc = _score_imc25(imc_metric, ds, cl_preds, gt_ds, th_ds, tmp_eval)

        # 2. Partition + v3.8.0 Routed Hybrid (DA3-BASE 504px, true surface normals, exact crop-aware intrinsics, CGRSB NCut pre-filter)
        p_edges = sorted(pruned_weights.keys())
        p_scores = [pruned_weights[e] for e in p_edges]
        part = partition_match_graph_to_clusters(
            image_names,
            p_edges,
            p_scores,
            score_threshold=args.edge_threshold,
            min_cluster_size=3,
            prune_weak_bridges=True,
            weak_bridge_threshold=0.62,
            max_cluster_size=64,
            use_overlap=True,
            overlap_size=6,
        )
        ds_out = args.work_dir / ds / "routed_v38"
        if ds_out.exists():
            shutil.rmtree(ds_out)
        bench, preds = run_routed_hybrid_3d(
            ds,
            img_dir,
            part,
            ds_out,
            edge_weights=pruned_weights,
            ba_poses_by_image=cl_poses,
            ba_model_id_by_image=cl_mids,
            ba_sparse_points=cl_total_pts,
            ba_sparse_points_by_model=cl_pts_by_model,
            cfg=da3_cfg,
            policy=policy,
            device=args.device,
        )
        for img in gt_ds["image"]:
            preds.setdefault(img, ("outliers", None, None))
        v38_imc = _score_imc25(imc_metric, ds, preds, gt_ds, th_ds, tmp_eval)
        pose_m = _compute_pose_metrics(preds, gt_ds)
        raw_pts_total = int(sum(int(c.get("raw_valid_points3d") or 0) for c in bench.cluster_results))
        mixed_crop_count = 0
        for c in bench.cluster_results:
            cp = c.get("cameras_path")
            if cp and Path(str(cp)).is_file():
                cm = json.loads(Path(str(cp)).read_text(encoding="utf-8"))
                if cm.get("summary", {}).get("mixed_aspect_crop_compensated"):
                    mixed_crop_count += 1

        unpruned_scores.append(up_imc["imc25_score"])
        clean_ba_scores.append(cl_imc["imc25_score"])
        v38_scores.append(v38_imc["imc25_score"])

        entry = {
            "dataset": ds,
            "total_images": len(gt_ds),
            "edges_total": len(edge_obs),
            "edges_kept": len(edge_obs) - len(drop_pairs),
            "edges_dropped": len(drop_pairs),
            "unpruned_ba_imc25": up_imc["imc25_score"],
            "clean_ba_imc25": cl_imc["imc25_score"],
            "clean_ba_delta_vs_unpruned": round(cl_imc["imc25_score"] - up_imc["imc25_score"], 4),
            "clean_ba_seconds": clean_ba_sec,
            "v38_routed_imc25": v38_imc["imc25_score"],
            "v38_maa": v38_imc["imc25_maa"],
            "v38_clust": v38_imc["imc25_clust"],
            "routes_selected": [c.get("route") for c in bench.cluster_results],
            "cluster_sizes": bench.cluster_sizes,
            "raw_valid_points3d": raw_pts_total,
            "exported_points3d": bench.total_points3d,
            "da3_forward_seconds": bench.elapsed_seconds,
            "peak_vram_gb": bench.peak_vram_gb,
            "mixed_aspect_crop_clusters": mixed_crop_count,
            "wall_seconds": round(time.perf_counter() - t0, 3),
            **pose_m,
        }
        summary["datasets"][ds] = entry
        print(
            f"[E07 {ds:<31}] BA={up_imc['imc25_score']:5.2f} -> CleanBA={cl_imc['imc25_score']:5.2f} "
            f"({entry['clean_ba_delta_vs_unpruned']:+.2f}) -> v38={v38_imc['imc25_score']:5.2f} | "
            f"routes={entry['routes_selected']} | raw={raw_pts_total:,} | "
            f"da3={bench.elapsed_seconds:.2f}s vram={bench.peak_vram_gb}GB crop_fix={mixed_crop_count}",
            flush=True,
        )

    # 3. Real Sim(3) overlapping submap fusion proof on theater+church (2x24, 6 overlap views)
    tc_dir = args.raw_dir / "train" / "imc2023_theather_imc2024_church"
    tc_imgs = sorted(p for p in tc_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    sim3_t0 = time.perf_counter()
    r0 = reconstruct_cluster_da3(tc_imgs[:24], args.work_dir / "sim3_demo" / "sub0", cfg=da3_cfg, device=args.device)
    r1 = reconstruct_cluster_da3(tc_imgs[18:42], args.work_dir / "sim3_demo" / "sub1", cfg=da3_cfg, device=args.device)
    merged_p, reps = merge_overlapping_submap_poses([r0.poses_w2c, r1.poses_w2c])
    fused_ply = args.work_dir / "sim3_demo" / "fused.ply"
    n_fused = fuse_submap_pointclouds_sim3(
        [Path(r0.ply_path), Path(r1.ply_path)],
        [r.get("sim3") for r in reps],
        fused_ply,
        max_points=100_000,
    )
    summary["sim3_submap_fusion_real"] = {
        "dataset": "imc2023_theather_imc2024_church",
        "submap_sizes": [24, 24],
        "overlap_views": reps[1]["overlap_views"],
        "ransac_inliers": reps[1]["inliers"],
        "aligned": reps[1]["aligned"],
        "scale": reps[1]["scale"],
        "rmse": reps[1]["rmse"],
        "merged_cameras": len(merged_p),
        "fused_points3d": n_fused,
        "elapsed_seconds": round(time.perf_counter() - sim3_t0, 3),
    }

    summary["macro_unpruned_ba_imc25"] = round(float(np.mean(unpruned_scores)), 4)
    summary["macro_clean_ba_imc25"] = round(float(np.mean(clean_ba_scores)), 4)
    summary["macro_v38_routed_imc25"] = round(float(np.mean(v38_scores)), 4)

    out_path = REPO / "benchmarks" / "foundation_4gen" / "v38_full_benchmark.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[E07 DONE] Macro Unpruned BA={summary['macro_unpruned_ba_imc25']:.2f} -> "
        f"Clean BA={summary['macro_clean_ba_imc25']:.2f} -> v3.8 Routed={summary['macro_v38_routed_imc25']:.2f} | "
        f"Sim(3) aligned={reps[1]['aligned']} rmse={reps[1]['rmse']} -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
