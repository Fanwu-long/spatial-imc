"""Reproducible 13-Dataset Multi-Scene Benchmark for the Shipped Monotone 5-D LODO Pruner.

Loads all 13 IMC25 ALIKED+LightGlue verified match databases (1,945 images, 19,986 edges),
evaluates strict 13-fold Leave-One-Dataset-Out Cross-Validation using the exact
monotone non-negative 5-D logistic pruner shipped in ``models/edge_pruner_lodo.json``
(active dims: ``log_inliers``, ``inlier_ratio``, ``deg_min_norm``, ``deg_max_norm``,
``common_neighbors_jaccard``; remaining 9 schema dims intentionally zeroed), and
optionally re-runs real COLMAP Incremental BA (``run_pruned_sfm_from_db``) on pruned
graphs to compare IMC25 scores directly against unpruned ALIKED+LightGlue baselines.
"""
from __future__ import annotations

import argparse
from contextlib import closing, redirect_stdout
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from spatial_imc.foundation.orchestrator import extract_ba_poses_from_models
from spatial_imc.graph_ml.edge_pruner import (
    EDGE_FEATURE_NAMES,
    EdgeObservation,
    MatchGraphEdgePruner,
    build_edge_feature_matrix,
)
from spatial_imc.reconstruction.cluster_benchmark import run_pruned_sfm_from_db

COLMAP_PAIR_ID_STRIDE = 2147483647
ACTIVE_5D = {"log_inliers", "inlier_ratio", "deg_min_norm", "deg_max_norm", "common_neighbors_jaccard"}


def load_dataset_edges(dataset_name: str, db_path: Path, gt_map: dict[str, str]) -> tuple[list[str], list[EdgeObservation], int]:
    """Load verified match-graph edges with clean 3-class labeling (same=1, cross=0, unknown=dropped)."""
    with closing(sqlite3.connect(str(db_path))) as con:
        id2n = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        raw_m = {int(p): int(r or 0) for p, r in con.execute("SELECT pair_id, rows FROM matches")}
        tvg = list(con.execute("SELECT pair_id, rows, config FROM two_view_geometries"))
    obs: list[EdgeObservation] = []
    n_unknown = 0
    for pid, inl, cfg_id in tvg:
        if not inl or inl <= 0:
            continue
        pid = int(pid)
        n0, n1 = id2n.get(pid // COLMAP_PAIR_ID_STRIDE), id2n.get(pid % COLMAP_PAIR_ID_STRIDE)
        if not n0 or not n1:
            continue
        # Three-class labeling: unknown/missing-GT/outlier-outlier edges are DROPPED rather than coerced to negative!
        sc0 = gt_map.get(n0)
        sc1 = gt_map.get(n1)
        if sc0 is None or sc1 is None or sc0 == "outliers" or sc1 == "outliers":
            n_unknown += 1
            continue
        same = 1 if sc0 == sc1 else 0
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
                same_scene=same,
            )
        )
    return sorted(id2n.values()), obs, n_unknown


def _bootstrap_roc_ci(y_true: np.ndarray, y_score: np.ndarray, *, n_boot: int = 1000, seed: int = 42) -> list[float] | None:
    if len(np.unique(y_true)) < 2:
        return None
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(float(roc_auc_score(yt, y_score[idx])))
    if len(vals) < 100:
        return None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def score_poses_imc25(
    imc_metric: Any,
    dataset_name: str,
    poses: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    model_ids: dict[str, str],
    gt_ds: pd.DataFrame,
    th_ds: pd.DataFrame,
    tmp_dir: Path,
) -> float:
    rows = []
    for _, row in gt_ds.iterrows():
        img = row["image"]
        if img in poses:
            r_mat, t_vec, _ = poses[img]
            sc = model_ids[img]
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
        res = imc_metric.score(gt_csv=str(gt_p), user_csv=str(pr_p), thresholds_csv=str(th_p), verbose=False)
    return round(float(res[0][0]) if isinstance(res, tuple) and isinstance(res[0], (tuple, list)) else float(res), 4)


def main() -> None:
    data_root = Path(os.environ.get("IMC_DATA_ROOT", str(REPO / "data")))
    metric_dir = Path(os.environ.get("IMC_METRIC_DIR", str(REPO / "vendor" / "imc25-utils")))
    ap = argparse.ArgumentParser(description="Run reproducible 13-dataset monotone 5-D LODO pruner benchmark (3-class labels + bootstrap CIs).")
    ap.add_argument("--raw-dir", type=Path, default=data_root / "raw")
    ap.add_argument("--cluster-runs-dir", type=Path, default=data_root / "cluster_runs")
    ap.add_argument("--work-dir", type=Path, default=REPO / "runs" / "monotone_13s")
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--min-node-degree", type=int, default=3)
    ap.add_argument("--min-rescue-prob", type=float, default=0.20)
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--ba-threads", type=int, default=1, help="COLMAP BA threads (default=1 for deterministic canonical eval).")
    ap.add_argument("--bootstrap-iters", type=int, default=1000)
    ap.add_argument("--eval-sfm", action="store_true", help="Re-run real COLMAP BA on selected/all pruned datasets.")
    ap.add_argument(
        "--sfm-datasets",
        nargs="*",
        default=["ETs", "fbk_vineyard", "imc2023_theather_imc2024_church", "imc2024_lizard_pond"],
        help="Subsets to re-run COLMAP BA on when --eval-sfm is set (pass 'all' for all 13).",
    )
    args = ap.parse_args()

    gt_all = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_all = pd.read_csv(args.raw_dir / "train_thresholds.csv")
    ds_dirs = sorted(
        p for p in args.cluster_runs_dir.iterdir() if p.is_dir() and (p / "aliked_lightglue" / "database.db").is_file()
    )

    all_obs: list[EdgeObservation] = []
    obs_by_ds: dict[str, tuple[list[str], list[EdgeObservation]]] = {}
    unknown_by_ds: dict[str, int] = {}
    total_unknown = 0
    for d in ds_dirs:
        ds = d.name
        gt_ds = gt_all[gt_all["dataset"] == ds]
        gt_map = dict(zip(gt_ds["image"], gt_ds["scene"]))
        names, obs, n_unk = load_dataset_edges(ds, d / "aliked_lightglue" / "database.db", gt_map)
        obs_by_ds[ds] = (names, obs)
        unknown_by_ds[ds] = n_unk
        total_unknown += n_unk
        all_obs.extend(obs)

    X = build_edge_feature_matrix(all_obs)
    y = np.asarray([int(e.same_scene or 0) for e in all_obs], dtype=np.int64)
    dss = np.asarray([e.dataset for e in all_obs])
    mask = np.asarray([f in ACTIVE_5D for f in EDGE_FEATURE_NAMES], dtype=bool)

    oof = np.zeros(len(y), dtype=np.float64)
    per_ds_cv: dict[str, dict[str, Any]] = {}
    rocs: list[float] = []
    rocs_min30: list[float] = []
    for holdout in sorted(set(dss.tolist())):
        va = dss == holdout
        tr = ~va
        m = MatchGraphEdgePruner().fit_monotone(X[tr], y[tr], feature_mask=mask, lam=args.lam)
        p = m.predict_proba(X[va])
        oof[va] = p
        neg_cnt = int((y[va] == 0).sum())
        entry: dict[str, Any] = {
            "n_edges": int(va.sum()),
            "pos_edges": int(y[va].sum()),
            "neg_edges": neg_cnt,
            "n_unknown_dropped": unknown_by_ds.get(holdout, 0),
        }
        if len(np.unique(y[va])) == 2:
            r = round(float(roc_auc_score(y[va], p)), 4)
            entry["roc_auc"] = r
            entry["roc_auc_ci95"] = _bootstrap_roc_ci(y[va], p, n_boot=args.bootstrap_iters)
            entry["pr_auc"] = round(float(average_precision_score(y[va], p)), 4)
            entry["f1_at_050"] = round(float(f1_score(y[va], p >= 0.5)), 4)
            rocs.append(r)
            if neg_cnt >= 30:
                rocs_min30.append(r)
        else:
            entry["recall_at_threshold"] = round(float((p >= args.threshold).mean()), 4)
        per_ds_cv[holdout] = entry

    pos_s, neg_s = oof[y == 1], oof[y == 0]
    summary: dict[str, Any] = {
        "schema_version": "2.0",
        "label_policy": "3-class (same_scene=1, cross_scene=0, unknown/outlier/missing_gt=dropped)",
        "model_family": "monotone_nonneg_logreg_l2",
        "active_features": sorted(ACTIVE_5D),
        "zeroed_features": sorted(set(EDGE_FEATURE_NAMES) - ACTIVE_5D),
        "threshold": args.threshold,
        "n_unknown_edges_dropped": total_unknown,
        "unknown_edge_rate": round(total_unknown / max(1, total_unknown + len(all_obs)), 4),
        "macro_ds_roc_auc_min30neg": round(float(np.mean(rocs_min30)), 4) if rocs_min30 else None,
        "n_datasets_min30neg": len(rocs_min30),
        "pooled_roc_auc_ci95": _bootstrap_roc_ci(y, oof, n_boot=args.bootstrap_iters),
        "min_node_degree": args.min_node_degree,
        "min_rescue_prob": args.min_rescue_prob,
        "n_datasets": len(obs_by_ds),
        "n_edges": int(len(y)),
        "pos_edges": int(y.sum()),
        "neg_edges": int((y == 0).sum()),
        "lodo_oof_roc_auc": round(float(roc_auc_score(y, oof)), 4),
        "lodo_macro_dataset_roc_auc": round(float(np.mean(rocs)), 4),
        "lodo_oof_pr_auc": round(float(average_precision_score(y, oof)), 4),
        "lodo_recall_at_fpr20": round(float((pos_s >= np.quantile(neg_s, 0.80)).mean()), 4),
        "per_dataset_cv": per_ds_cv,
    }

    if args.eval_sfm:
        sys.path.insert(0, str(metric_dir))
        import metric as imc_metric

        shipped = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
        targets = sorted(obs_by_ds.keys()) if (args.sfm_datasets == ["all"]) else args.sfm_datasets
        sfm_results: dict[str, Any] = {}
        tmp_eval = args.work_dir / "_eval"
        for ds in targets:
            if ds not in obs_by_ds:
                continue
            names, obs = obs_by_ds[ds]
            X_ds = build_edge_feature_matrix(obs)
            keep_safe = shipped.keep_mask_connectivity_safe(
                obs, X_ds, threshold=args.threshold, min_node_degree=args.min_node_degree, min_rescue_prob=args.min_rescue_prob
            )
            drop_pairs = {
                ((o.image0, o.image1) if o.image0 < o.image1 else (o.image1, o.image0))
                for o, k in zip(obs, keep_safe)
                if not k
            }
            gt_ds = gt_all[gt_all["dataset"] == ds]
            th_ds = th_all[th_all["dataset"] == ds]
            up_dir = args.cluster_runs_dir / ds / "aliked_lightglue" / "models"
            up_poses, up_mids, _ = extract_ba_poses_from_models(up_dir)
            up_score = score_poses_imc25(imc_metric, ds, up_poses, up_mids, gt_ds, th_ds, tmp_eval)

            t0 = time.perf_counter()
            pr_dir, _ = run_pruned_sfm_from_db(
                source_db_path=args.cluster_runs_dir / ds / "aliked_lightglue" / "database.db",
                scene_dir=args.raw_dir / "train" / ds,
                image_names=names,
                pruned_work_dir=args.work_dir / ds / "pruned_sfm",
                drop_pairs=drop_pairs,
                num_threads=args.ba_threads,
            )
            pr_poses, pr_mids, _ = extract_ba_poses_from_models(pr_dir)
            pr_score = score_poses_imc25(imc_metric, ds, pr_poses, pr_mids, gt_ds, th_ds, tmp_eval)
            sfm_results[ds] = {
                "unpruned_imc25": up_score,
                "monotone_safe_pruned_imc25": pr_score,
                "delta": round(pr_score - up_score, 4),
                "edges_total": len(obs),
                "edges_kept": int(keep_safe.sum()),
                "edges_dropped": len(drop_pairs),
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            }
            print(
                f"[13S-SFM {ds:<31}] {up_score:5.2f} -> {pr_score:5.2f} ({pr_score-up_score:+.2f}) "
                f"| kept={int(keep_safe.sum())}/{len(obs)} | {sfm_results[ds]['elapsed_seconds']:.1f}s",
                flush=True,
            )
        summary["monotone_safe_sfm_eval"] = sfm_results

    out_p = REPO / "benchmarks" / "cluster_13scenes" / "monotone_13scenes_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[DONE] 13-scene monotone 5-D LODO: pooled_ROC={summary['lodo_oof_roc_auc']} "
        f"macro_ds_ROC={summary['lodo_macro_dataset_roc_auc']} Rec@FPR20%={summary['lodo_recall_at_fpr20']} -> {out_p}",
        flush=True,
    )


if __name__ == "__main__":
    main()
