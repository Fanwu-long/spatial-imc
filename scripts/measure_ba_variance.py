"""Measure COLMAP Clean BA determinism & variance (num_threads=1 vs multithreaded n=5).

Directly quantifies the stochastic noise floor of Two-Pass Clean BA so headline IMC25
deltas can be compared honestly against measured BA variance rather than single runs.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from spatial_imc.foundation.orchestrator import extract_ba_poses_from_models
from spatial_imc.reconstruction.cluster_benchmark import run_pruned_sfm_from_db
from spatial_imc.graph_ml.edge_pruner import (
    EdgeObservation,
    MatchGraphEdgePruner,
    build_edge_feature_matrix,
)

COLMAP_PAIR_ID_STRIDE = 2147483647


def _load_edges_and_drops(ds: str, db_path: Path, pruner: MatchGraphEdgePruner, threshold: float) -> tuple[list[str], set[tuple[str, str]]]:
    with closing(sqlite3.connect(str(db_path))) as con:
        id2n = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        raw_m = {int(p): int(r or 0) for p, r in con.execute("SELECT pair_id, rows FROM matches")}
        tvg = list(con.execute("SELECT pair_id, rows, config FROM two_view_geometries"))
    obs: list[EdgeObservation] = []
    for pid, inl, cfg_id in tvg:
        if not inl or inl <= 0:
            continue
        pid = int(pid)
        n0, n1 = id2n.get(pid // COLMAP_PAIR_ID_STRIDE), id2n.get(pid % COLMAP_PAIR_ID_STRIDE)
        if not n0 or not n1:
            continue
        rm = max(raw_m.get(pid, int(inl)), int(inl))
        obs.append(EdgeObservation(ds, n0, n1, rm, int(inl), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, int(cfg_id)))
    X = build_edge_feature_matrix(obs)
    keep = pruner.keep_mask_connectivity_safe(obs, X, threshold=threshold, min_node_degree=3, min_rescue_prob=0.20)
    drops = {
        ((o.image0, o.image1) if o.image0 < o.image1 else (o.image1, o.image0))
        for o, k in zip(obs, keep)
        if not k
    }
    return sorted(id2n.values()), drops


def _score_imc25(imc_metric: Any, ds: str, poses: dict[str, Any], mids: dict[str, str], gt_ds: pd.DataFrame, th_ds: pd.DataFrame, tmp: Path) -> float:
    rows = []
    for _, row in gt_ds.iterrows():
        img = row["image"]
        if img in poses:
            r_mat, t_vec, _ = poses[img]
            sc = mids[img]
            r_s = ";".join(f"{float(v):.8f}" for v in np.asarray(r_mat).reshape(-1))
            t_s = ";".join(f"{float(v):.8f}" for v in np.asarray(t_vec).reshape(-1))
        else:
            sc = "outliers"
            r_s = ";".join(["nan"] * 9)
            t_s = ";".join(["nan"] * 3)
        rows.append({"dataset": ds, "scene": sc, "image": img, "rotation_matrix": r_s, "translation_vector": t_s})
    tmp.mkdir(parents=True, exist_ok=True)
    gt_p, pr_p, th_p = tmp / "gt.csv", tmp / "pr.csv", tmp / "th.csv"
    gt_ds.to_csv(gt_p, index=False)
    th_ds.to_csv(th_p, index=False)
    pd.DataFrame(rows).to_csv(pr_p, index=False)
    res = imc_metric.score(gt_csv=str(gt_p), user_csv=str(pr_p), thresholds_csv=str(th_p), verbose=False)
    return round(float(res[0][0]) if isinstance(res, tuple) and isinstance(res[0], (tuple, list)) else float(res), 4)


def main() -> None:
    data_root = Path(os.environ.get("IMC_DATA_ROOT", str(REPO / "data")))
    metric_dir = Path(os.environ.get("IMC_METRIC_DIR", str(REPO / "vendor" / "imc25-utils")))

    ap = argparse.ArgumentParser(description="Quantify Clean BA variance (num_threads=1 vs multithreaded).")
    ap.add_argument("--raw-dir", type=Path, default=data_root / "raw")
    ap.add_argument("--cluster-runs-dir", type=Path, default=data_root / "cluster_runs")
    ap.add_argument("--work-dir", type=Path, default=REPO / "runs" / "ba_variance")
    ap.add_argument("--datasets", nargs="+", default=["ETs", "imc2023_haiper"])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--fast-threads", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.45)
    args = ap.parse_args()

    sys.path.insert(0, str(metric_dir))
    import metric as imc_metric

    gt_all = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_all = pd.read_csv(args.raw_dir / "train_thresholds.csv")
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
    tmp_eval = args.work_dir / "_eval"

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "repeats_per_mode": args.repeats,
        "fast_threads": args.fast_threads,
        "threshold": args.threshold,
        "datasets": {},
    }

    for ds in args.datasets:
        db_p = args.cluster_runs_dir / ds / "aliked_lightglue" / "database.db"
        img_d = args.raw_dir / "train" / ds
        gt_ds = gt_all[gt_all["dataset"] == ds]
        th_ds = th_all[th_all["dataset"] == ds]
        names, drops = _load_edges_and_drops(ds, db_p, pruner, args.threshold)
        up_poses, up_mids, _ = extract_ba_poses_from_models(args.cluster_runs_dir / ds / "aliked_lightglue" / "models")
        up_score = _score_imc25(imc_metric, ds, up_poses, up_mids, gt_ds, th_ds, tmp_eval)

        ds_res: dict[str, Any] = {"unpruned_imc25": up_score, "dropped_edges": len(drops), "modes": {}}
        for mode_name, n_threads in [("deterministic_t1", 1), (f"multithread_t{args.fast_threads}", args.fast_threads)]:
            scores: list[float] = []
            times: list[float] = []
            for r in range(args.repeats):
                t0 = time.perf_counter()
                wdir = args.work_dir / ds / mode_name / f"run_{r}"
                # Note: run_pruned_sfm_from_db accepts num_threads if added, else we call pycolmap directly below
                models_dir, _ = run_pruned_sfm_from_db(
                    source_db_path=db_p,
                    scene_dir=img_d,
                    image_names=names,
                    pruned_work_dir=wdir,
                    drop_pairs=drops,
                    num_threads=n_threads,
                )
                poses, mids, _ = extract_ba_poses_from_models(models_dir)
                sc = _score_imc25(imc_metric, ds, poses, mids, gt_ds, th_ds, tmp_eval)
                scores.append(sc)
                times.append(round(time.perf_counter() - t0, 2))
            arr = np.asarray(scores, dtype=np.float64)
            ds_res["modes"][mode_name] = {
                "num_threads": n_threads,
                "scores": scores,
                "mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
                "min": round(float(arr.min()), 4),
                "max": round(float(arr.max()), 4),
                "range": round(float(arr.max() - arr.min()), 4),
                "mean_delta_vs_unpruned": round(float(arr.mean() - up_score), 4),
                "elapsed_seconds": times,
            }
            print(
                f"[VAR {ds:<15} {mode_name:<16}] unpruned={up_score:.2f} | "
                f"mean={arr.mean():.2f}±{arr.std(ddof=1):.2f} range=[{arr.min():.2f}, {arr.max():.2f}] "
                f"scores={scores}",
                flush=True,
            )
        report["datasets"][ds] = ds_res

    out_p = REPO / "benchmarks" / "foundation_4gen" / "ba_variance_audit.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved variance audit -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
