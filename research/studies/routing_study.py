"""E09 — When to trust Bundle Adjustment vs. a feed-forward 3D foundation model?

A controlled 13-dataset routing study on unordered multi-scene IMC25 collections
(1,945 images). For every dataset we build the SAME match-graph partition and, for
every cluster, compute BOTH candidate pose hypotheses:

  * BA candidate  : deterministic (``num_threads=1``) Two-Pass Clean BA poses restricted
                    to the cluster, labelled per coherent COLMAP sub-model.
  * DA3 candidate : unposed Depth Anything 3 (DA3-BASE) feed-forward poses on the cluster.

Because both candidates are cached per cluster, every routing policy can be scored
exactly and cheaply with the official IMC25 metric:

  V0  COLMAP SIFT                  (legacy E05 reference, 8 threads)
  V1  Unpruned ALIKED+LG BA        (deterministic re-run, t=1)
  V2  Clean BA (monotone pruner)   (deterministic, t=1)
  V3  Naive DA3 (whole collection, no partition)
  V4  Always-FM  (partition + DA3 on every cluster)
  V5  Router     (partition + rule: BA if reg_ratio>=0.40 and sparse_pts>=200, else DA3)
  V6  Oracle     (partition + per-cluster best choice; exhaustive search <= 2^10)

It also records per-cluster router features + oracle labels (for routing regret and
threshold-sweep analysis) and partition purity/fragmentation vs. GT (failure taxonomy).
Results are resumable: each dataset writes ``<work_dir>/<ds>/result.json``.
"""
from __future__ import annotations

import argparse
from contextlib import closing, redirect_stdout
import io
import itertools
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
from spatial_imc.foundation.hybrid_pipeline import list_scene_images, partition_match_graph_to_clusters
from spatial_imc.foundation.orchestrator import extract_ba_poses_with_model_counts
from spatial_imc.graph_ml.edge_pruner import EdgeObservation, MatchGraphEdgePruner, build_edge_feature_matrix
from spatial_imc.reconstruction.cluster_benchmark import run_pruned_sfm_from_db

STRIDE = 2147483647
Pred = dict[str, tuple[str, Any, Any]]


# ----------------------------------------------------------------------------- io
def load_edges(ds: str, db_path: Path) -> tuple[list[str], list[EdgeObservation]]:
    with closing(sqlite3.connect(str(db_path))) as con:
        id2n = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        raw_m = {int(p): int(r or 0) for p, r in con.execute("SELECT pair_id, rows FROM matches")}
        tvg = list(con.execute("SELECT pair_id, rows, config FROM two_view_geometries"))
    obs: list[EdgeObservation] = []
    for pid, inl, cfg_id in tvg:
        if not inl or inl <= 0:
            continue
        pid = int(pid)
        n0, n1 = id2n.get(pid // STRIDE), id2n.get(pid % STRIDE)
        if not n0 or not n1:
            continue
        rm = max(raw_m.get(pid, int(inl)), int(inl))
        obs.append(EdgeObservation(ds, n0, n1, rm, int(inl), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, int(cfg_id)))
    return sorted(id2n.values()), obs


class Scorer:
    """Thin wrapper around the official IMC25 metric with a small result cache."""

    def __init__(self, imc_metric: Any, ds: str, gt_ds: pd.DataFrame, th_ds: pd.DataFrame, tmp: Path) -> None:
        self.m, self.ds, self.gt, self.th, self.tmp = imc_metric, ds, gt_ds, th_ds, tmp
        tmp.mkdir(parents=True, exist_ok=True)
        self.gt_p, self.th_p, self.pr_p = tmp / f"{ds}_gt.csv", tmp / f"{ds}_th.csv", tmp / f"{ds}_pr.csv"
        gt_ds.to_csv(self.gt_p, index=False)
        th_ds.to_csv(self.th_p, index=False)
        self.n_calls = 0

    def __call__(self, preds: Pred) -> dict[str, float]:
        rows = []
        for img in self.gt["image"]:
            sc, r, t = preds.get(img, ("outliers", None, None))
            if sc != "outliers" and r is not None and t is not None:
                rs = ";".join(f"{float(v):.8f}" for v in np.asarray(r).reshape(-1))
                ts = ";".join(f"{float(v):.8f}" for v in np.asarray(t).reshape(-1))
            else:
                sc, rs, ts = "outliers", ";".join(["nan"] * 9), ";".join(["nan"] * 3)
            rows.append({"dataset": self.ds, "scene": sc, "image": img, "rotation_matrix": rs, "translation_vector": ts})
        pd.DataFrame(rows).to_csv(self.pr_p, index=False)
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = self.m.score(gt_csv=str(self.gt_p), user_csv=str(self.pr_p), thresholds_csv=str(self.th_p), verbose=True)
        self.n_calls += 1
        txt = buf.getvalue()
        val = float(res[0][0]) if isinstance(res, tuple) and isinstance(res[0], (tuple, list)) else float(res)
        mm = re.search(r"mAA=([0-9.]+)%,\s*clusterness=([0-9.]+)%", txt)
        return {
            "imc25": round(val, 4),
            "maa": round(float(mm.group(1)), 4) if mm else 0.0,
            "clusterness": round(float(mm.group(2)), 4) if mm else 0.0,
        }


# ------------------------------------------------------------------------ helpers
def ba_preds(poses: dict, mids: dict, names: list[str]) -> Pred:
    return {n: ((mids[n], poses[n][0], poses[n][1]) if n in poses else ("outliers", None, None)) for n in names}


def partition_diagnostics(clusters: list[list[str]], outliers: list[str], gt_map: dict[str, str]) -> dict[str, Any]:
    """Cluster purity (vs GT scene), scene fragmentation and outlier recall."""
    purities, sizes = [], []
    scene_to_clusters: dict[str, set[int]] = {}
    for ci, cl in enumerate(clusters):
        labels = [gt_map.get(n, "outliers") for n in cl]
        non_out = [l for l in labels if l != "outliers"]
        if non_out:
            top = max(set(non_out), key=non_out.count)
            purities.append(non_out.count(top) / len(cl))
            sizes.append(len(cl))
        for l in non_out:
            scene_to_clusters.setdefault(l, set()).add(ci)
    gt_scenes = sorted({v for v in gt_map.values() if v != "outliers"})
    gt_out = {n for n, v in gt_map.items() if v == "outliers"}
    return {
        "n_clusters": len(clusters),
        "n_gt_scenes": len(gt_scenes),
        "weighted_purity": round(float(np.average(purities, weights=sizes)), 4) if purities else None,
        "min_purity": round(float(min(purities)), 4) if purities else None,
        "fragmented_scenes": sorted(s for s in gt_scenes if len(scene_to_clusters.get(s, ())) > 1),
        "missing_scenes": sorted(s for s in gt_scenes if s not in scene_to_clusters),
        "gt_outliers": len(gt_out),
        "gt_outliers_rejected": len(gt_out & set(outliers)),
    }


def compose(choices: list[str], cands: list[dict[str, Pred]], all_names: list[str]) -> Pred:
    preds: Pred = dict.fromkeys(all_names, ("outliers", None, None))
    for ch, cand in zip(choices, cands):
        for n, v in cand[ch].items():
            if v[0] != "outliers":
                preds[n] = v
    return preds


# ---------------------------------------------------------------------------- main
def run_dataset(ds: str, args: argparse.Namespace, imc_metric: Any, gt_all: pd.DataFrame, th_all: pd.DataFrame,
                pruner: MatchGraphEdgePruner, legacy: dict[str, Any]) -> dict[str, Any]:
    t_ds = time.perf_counter()
    img_dir = args.raw_dir / "train" / ds
    db = args.cluster_runs_dir / ds / "aliked_lightglue" / "database.db"
    work = args.work_dir / ds
    work.mkdir(parents=True, exist_ok=True)
    gt_ds = gt_all[gt_all["dataset"] == ds].copy()
    th_ds = th_all[th_all["dataset"] == ds].copy()
    gt_map = dict(zip(gt_ds["image"], gt_ds["scene"]))
    all_names = list(gt_ds["image"])
    score = Scorer(imc_metric, ds, gt_ds, th_ds, work / "_eval")
    timings: dict[str, float] = {}

    # --- V1 unpruned BA (deterministic re-run, cached) -------------------------
    names, obs = load_edges(ds, db)
    t0 = time.perf_counter()
    up_models = work / "unpruned_ba" / "models"
    if not (up_models.is_dir() and any(up_models.iterdir())):
        run_pruned_sfm_from_db(db, img_dir, names, work / "unpruned_ba", drop_pairs=set(), num_threads=args.ba_threads)
    timings["unpruned_ba_s"] = round(time.perf_counter() - t0, 2)
    up_poses, up_mids, _, _ = extract_ba_poses_with_model_counts(up_models)
    v1 = score(ba_preds(up_poses, up_mids, all_names))

    # --- V2 clean BA -------------------------------------------------------------
    X = build_edge_feature_matrix(obs)
    probs = pruner.predict_proba(X)
    keep = pruner.keep_mask_connectivity_safe(obs, X, threshold=args.edge_threshold, min_node_degree=3, min_rescue_prob=0.20)
    drops: set[tuple[str, str]] = set()
    weights: dict[tuple[str, str], float] = {}
    for o, p, k in zip(obs, probs, keep):
        key = (o.image0, o.image1) if o.image0 < o.image1 else (o.image1, o.image0)
        if not k:
            drops.add(key)
        else:
            weights[key] = max(weights.get(key, 0.0), max(float(p), args.edge_threshold))
    t0 = time.perf_counter()
    cl_models = work / "clean_ba" / "models"
    if not (cl_models.is_dir() and any(cl_models.iterdir())):
        run_pruned_sfm_from_db(db, img_dir, names, work / "clean_ba", drop_pairs=drops, num_threads=args.ba_threads)
    timings["clean_ba_s"] = round(time.perf_counter() - t0, 2)
    cl_poses, cl_mids, _cl_total, cl_pts_by_model = extract_ba_poses_with_model_counts(cl_models)
    v2 = score(ba_preds(cl_poses, cl_mids, all_names))

    # --- partition -------------------------------------------------------------------
    e_sorted = sorted(weights)
    part = partition_match_graph_to_clusters(
        names, e_sorted, [weights[e] for e in e_sorted], score_threshold=args.edge_threshold,
        min_cluster_size=3, prune_weak_bridges=True, weak_bridge_threshold=0.62,
        max_cluster_size=args.max_cluster_size, use_overlap=False,
    )
    diag = partition_diagnostics(part.clusters, list(part.outliers), gt_map)

    cfg = DA3Config(
        model_id="depth-anything/DA3-BASE", process_res=args.process_res, conf_thresh_percentile=20.0,
        max_points=20_000, web_max_points=2_000, binary_ply=True, sampling_method="random",
        normal_mode="view_ray", rescale_intrinsics_to_source=True, export_3dgs=False,
        da3_src_path=os.environ.get("DA3_SRC_PATH") or None,
    )
    by_name = {p.name: p for p in list_scene_images(img_dir)}

    # --- V3 naive DA3 on the whole collection ---------------------------------------
    t0 = time.perf_counter()
    v3: dict[str, Any]
    if len(by_name) > args.max_naive_views:
        v3 = {
            "imc25": 0.0, "maa": 0.0, "clusterness": 0.0,
            "error": f"skipped: N={len(by_name)} > max_naive_views={args.max_naive_views} (single-batch 12 GB VRAM budget)",
        }
        print(f"  [E09 {ds}] naive_da3 skipped (N={len(by_name)} > {args.max_naive_views})", flush=True)
    else:
        try:
            res = reconstruct_cluster_da3(list(by_name.values()), work / "naive_da3", cfg=cfg, device=args.device)
            v3 = score({n: ("naive_0", r, t) for n, (r, t) in res.poses_w2c.items()})
            v3.update({"peak_vram_gb": res.peak_vram_gb, "effective_res": res.effective_process_res})
        except Exception as exc:  # OOM etc. is itself a finding
            v3 = {"imc25": 0.0, "maa": 0.0, "clusterness": 0.0, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}
    timings["naive_da3_s"] = round(time.perf_counter() - t0, 2)
    shutil.rmtree(work / "naive_da3", ignore_errors=True)

    # --- per-cluster candidates -------------------------------------------------------
    cands: list[dict[str, Pred]] = []
    feats: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for ci, cl in enumerate(part.clusters):
        paths = [by_name[n] for n in cl if n in by_name]
        if len(paths) < 2:
            continue
        # BA candidate: every coherent sub-model with >= min_sparse pts
        groups: dict[str, list[str]] = {}
        for n in cl:
            if n in cl_poses:
                groups.setdefault(cl_mids[n], []).append(n)
        ba_c: Pred = {}
        valid_views, best_pts = 0, 0
        for mid, views in groups.items():
            pts = int(cl_pts_by_model.get(mid, 0))
            best_pts = max(best_pts, pts)
            if len(views) >= 2 and pts >= args.min_sparse:
                valid_views += len(views)
                for n in views:
                    ba_c[n] = (f"c{ci}_{mid}", cl_poses[n][0], cl_poses[n][1])
        # DA3 candidate
        try:
            r = reconstruct_cluster_da3(paths, work / "da3" / f"c{ci}", cfg=cfg, device=args.device)
            da3_c: Pred = {n: (f"c{ci}_da3", rr, tt) for n, (rr, tt) in r.poses_w2c.items()}
            conf, vram = r.mean_confidence, r.peak_vram_gb
        except Exception as exc:
            da3_c, conf, vram = {}, None, None
            print(f"  [warn] DA3 failed on {ds} c{ci}: {exc}", flush=True)
        shutil.rmtree(work / "da3" / f"c{ci}", ignore_errors=True)
        cands.append({"ba": ba_c, "da3": da3_c})
        gt_lbl = [gt_map.get(n, "outliers") for n in cl]
        non_out = [l for l in gt_lbl if l != "outliers"]
        feats.append({
            "cluster": ci, "size": len(paths),
            "ba_reg_ratio": round(valid_views / len(paths), 4),
            "ba_any_reg_ratio": round(sum(len(v) for v in groups.values()) / len(paths), 4),
            "ba_best_model_pts": best_pts, "ba_n_models": len(groups),
            "da3_mean_conf": conf, "da3_peak_vram_gb": vram,
            "gt_purity": round(max(non_out.count(x) for x in set(non_out)) / len(cl), 4) if non_out else 0.0,
            "gt_top_scene": max(set(non_out), key=non_out.count) if non_out else "outliers",
        })
    timings["da3_candidates_s"] = round(time.perf_counter() - t0, 2)

    def rule(f: dict[str, Any], ratio: float, pts: int) -> str:
        return "ba" if (f["ba_reg_ratio"] >= ratio and f["ba_best_model_pts"] >= pts) else "da3"

    # Memoize score(choice_tuple) so oracle + threshold sweep never re-score identical assignments
    choice_cache: dict[tuple[str, ...], dict[str, float]] = {}

    def score_choice(ch: list[str]) -> dict[str, float]:
        key = tuple(ch)
        if key not in choice_cache:
            choice_cache[key] = score(compose(ch, cands, all_names))
        return choice_cache[key]

    k = len(cands)
    v4 = score_choice(["da3"] * k) if k else dict(v2)
    rule_choice = [rule(f, args.min_ratio, args.min_sparse) for f in feats]
    v5 = score_choice(rule_choice) if k else dict(v2)
    always_ba = score_choice(["ba"] * k) if k else dict(v2)

    # --- V6 oracle -------------------------------------------------------------------
    best_choice, best_val = list(rule_choice), v5["imc25"]
    if 0 < k <= args.oracle_max_exhaustive:
        for combo in itertools.product(("ba", "da3"), repeat=k):
            s = score_choice(list(combo))["imc25"]
            if s > best_val + 1e-9:
                best_val, best_choice = s, list(combo)
        oracle_mode = "exhaustive"
    else:
        improved = True
        while improved:
            improved = False
            for i in range(k):
                trial = list(best_choice)
                trial[i] = "da3" if trial[i] == "ba" else "ba"
                s = score_choice(trial)["imc25"]
                if s > best_val + 1e-9:
                    best_val, best_choice, improved = s, trial, True
        oracle_mode = "greedy"
    v6 = score_choice(best_choice) if k else dict(v2)
    for f, rc, oc in zip(feats, rule_choice, best_choice):
        f["rule_choice"], f["oracle_choice"] = rc, oc

    # --- threshold sweep (cheap rescoring of cached candidates) -------------------
    sweep = []
    for ratio in args.sweep_ratios:
        for pts in args.sweep_pts:
            ch = [rule(f, ratio, pts) for f in feats]
            sweep.append({"min_ratio": ratio, "min_pts": pts,
                          "imc25": score_choice(ch)["imc25"] if k else v2["imc25"]})

    leg = legacy.get(ds, {})
    result = {
        "dataset": ds,
        "n_images": len(all_names),
        "n_gt_scenes": diag["n_gt_scenes"],
        "edges_total": len(obs), "edges_dropped": len(drops),
        "partition": diag,
        "variants": {
            "V0_colmap_sift": {"imc25": leg.get("colmap_sift", {}).get("imc25_score")},
            "V1_unpruned_ba": v1,
            "V2_clean_ba": v2,
            "V3_naive_da3": v3,
            "V4_always_fm": v4,
            "V4b_always_ba_partitioned": always_ba,
            "V5_router": v5,
            "V6_oracle": v6,
        },
        "oracle_mode": oracle_mode,
        "clusters": feats,
        "threshold_sweep": sweep,
        "timings": timings,
        "scorer_calls": score.n_calls,
        "wall_seconds": round(time.perf_counter() - t_ds, 2),
    }
    (work / "result.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    shutil.rmtree(work / "_eval", ignore_errors=True)
    return result


def aggregate(results: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    keys = list(results[0]["variants"].keys())
    macro = {}
    for k in keys:
        vals = [r["variants"][k].get("imc25") for r in results]
        vals = [v for v in vals if v is not None]
        macro[k] = round(float(np.mean(vals)), 4) if len(vals) == len(results) else None
    # Routing analysis
    clusters = [dict(c, dataset=r["dataset"]) for r in results for c in r["clusters"]]
    agree = [c["rule_choice"] == c["oracle_choice"] for c in clusters]
    regret = [r["variants"]["V6_oracle"]["imc25"] - r["variants"]["V5_router"]["imc25"] for r in results]
    sweep_tbl: dict[tuple[float, int], list[float]] = {}
    for r in results:
        for s in r["threshold_sweep"]:
            sweep_tbl.setdefault((s["min_ratio"], s["min_pts"]), []).append(s["imc25"])
    sweep = [{"min_ratio": a, "min_pts": b, "macro_imc25": round(float(np.mean(v)), 4)} for (a, b), v in sorted(sweep_tbl.items())]
    # Paired bootstrap of router vs best single-paradigm baseline
    rng = np.random.default_rng(0)
    d_v5_v2 = np.array([r["variants"]["V5_router"]["imc25"] - r["variants"]["V2_clean_ba"]["imc25"] for r in results])
    d_v5_v1 = np.array([r["variants"]["V5_router"]["imc25"] - r["variants"]["V1_unpruned_ba"]["imc25"] for r in results])

    def boot(d: np.ndarray) -> list[float]:
        bs = [float(np.mean(d[rng.integers(0, len(d), len(d))])) for _ in range(5000)]
        return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]

    return {
        "schema_version": "1.0",
        "experiment_id": "E09_routing_study_13scenes",
        "n_datasets": len(results),
        "n_images": int(sum(r["n_images"] for r in results)),
        "ba_threads": args.ba_threads,
        "process_res": args.process_res,
        "router_rule": {"min_ratio": args.min_ratio, "min_sparse_pts": args.min_sparse},
        "macro_imc25": macro,
        "router_vs_clean_ba_delta_mean": round(float(d_v5_v2.mean()), 4),
        "router_vs_clean_ba_delta_ci95": boot(d_v5_v2),
        "router_vs_unpruned_ba_delta_mean": round(float(d_v5_v1.mean()), 4),
        "router_vs_unpruned_ba_delta_ci95": boot(d_v5_v1),
        "routing": {
            "n_clusters": len(clusters),
            "rule_oracle_agreement": round(float(np.mean(agree)), 4) if agree else None,
            "mean_regret_imc25": round(float(np.mean(regret)), 4),
            "max_regret_imc25": round(float(np.max(regret)), 4),
            "oracle_da3_share": round(float(np.mean([c["oracle_choice"] == "da3" for c in clusters])), 4) if clusters else None,
        },
        "threshold_sweep_macro": sweep,
        "per_dataset": {r["dataset"]: r for r in results},
    }


def compute_threshold_lodo(summary: dict[str, Any]) -> dict[str, Any]:
    """Leave-one-dataset-out (LODO) out-of-sample router threshold selection.

    Uses the cached per-dataset ``threshold_sweep`` entries already stored in
    ``e09_routing_study.json``. Primary tie-breaking picks the lexicographically
    smallest ``(min_ratio, min_pts)`` among exact training optima (no peeking at
    the default ``(0.4, 200)`` rule); sensitivity across alternative unbiased
    tie-break conventions is recorded in ``tie_break_sensitivity``.
    """
    per = summary["per_dataset"]
    dss = sorted(per.keys())
    in_sample_macro = float(summary["macro_imc25"]["V5_router"])
    clean_ba_macro = float(summary["macro_imc25"]["V2_clean_ba"])

    def _eval_mode(mode: str) -> tuple[float, dict[str, dict[str, Any]], dict[str, int]]:
        fold_rows: dict[str, dict[str, Any]] = {}
        counts: dict[str, int] = {}
        for hold in dss:
            train = [d for d in dss if d != hold]
            grid: dict[tuple[float, int], list[float]] = {}
            for d in train:
                for s in per[d]["threshold_sweep"]:
                    grid.setdefault((float(s["min_ratio"]), int(s["min_pts"])), []).append(float(s["imc25"]))
            cands = [(float(np.mean(v)), k[0], k[1]) for k, v in grid.items() if len(v) == len(train)]
            best_train = max(c[0] for c in cands)
            tied = sorted((r, p) for val, r, p in cands if abs(val - best_train) < 1e-9)
            hold_map = {
                (float(s["min_ratio"]), int(s["min_pts"])): float(s["imc25"])
                for s in per[hold]["threshold_sweep"]
            }
            if mode == "smallest":
                chosen = tied[0]
                hold_score = hold_map[chosen]
            elif mode == "largest":
                chosen = tied[-1]
                hold_score = hold_map[chosen]
            elif mode == "median":
                chosen = tied[len(tied) // 2]
                hold_score = hold_map[chosen]
            elif mode == "uniform_tie_average":
                chosen = tied[0]
                hold_score = float(np.mean([hold_map[t] for t in tied]))
            else:
                raise ValueError(f"Unknown tie-break mode: {mode}")
            key_str = f"({chosen[0]}, {chosen[1]})"
            counts[key_str] = counts.get(key_str, 0) + 1
            in_score = float(per[hold]["variants"]["V5_router"]["imc25"])
            fold_rows[hold] = {
                "selected_min_ratio": chosen[0],
                "selected_min_pts": chosen[1],
                "n_tied_train_optima": len(tied),
                "tied_train_optima": [[r, p] for r, p in tied],
                "train12_best_macro": round(best_train, 4),
                "holdout_imc25": round(hold_score, 4),
                "in_sample_imc25": round(in_score, 4),
                "delta_vs_in_sample": round(hold_score - in_score, 4),
            }
        macro = float(np.mean([r["holdout_imc25"] for r in fold_rows.values()]))
        # Use unrounded mean across exact lookup scores for consistency
        return macro, fold_rows, dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    macro_small, per_ds, counts = _eval_mode("smallest")
    macro_uni, _, _ = _eval_mode("uniform_tie_average")
    macro_med, _, _ = _eval_mode("median")
    macro_large, _, _ = _eval_mode("largest")

    return {
        "method": "leave_one_dataset_out",
        "tie_break": "lexicographic_smallest_among_exact_ties",
        "n_folds": len(dss),
        "macro_imc25": round(macro_small, 4),
        "in_sample_macro_imc25": round(in_sample_macro, 4),
        "clean_ba_macro_imc25": round(clean_ba_macro, 4),
        "delta_vs_in_sample": round(macro_small - in_sample_macro, 4),
        "delta_vs_clean_ba": round(macro_small - clean_ba_macro, 4),
        "selected_threshold_counts": counts,
        "tie_break_sensitivity": {
            "smallest": round(macro_small, 4),
            "uniform_tie_average": round(macro_uni, 4),
            "median": round(macro_med, 4),
            "largest": round(macro_large, 4),
        },
        "per_dataset": per_ds,
    }


def main() -> None:
    data_root = Path(os.environ.get("IMC_DATA_ROOT", str(REPO / "data")))
    metric_dir = Path(os.environ.get("IMC_METRIC_DIR", str(REPO / "vendor" / "imc25-utils")))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-dir", type=Path, default=data_root / "raw")
    ap.add_argument("--cluster-runs-dir", type=Path, default=data_root / "cluster_runs")
    ap.add_argument("--work-dir", type=Path, default=REPO / "runs" / "e09_routing_study")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--ba-threads", type=int, default=1)
    ap.add_argument("--process-res", type=int, default=504)
    ap.add_argument("--edge-threshold", type=float, default=0.45)
    ap.add_argument("--max-cluster-size", type=int, default=128)
    ap.add_argument("--max-naive-views", type=int, default=128)
    ap.add_argument("--min-ratio", type=float, default=0.40)
    ap.add_argument("--min-sparse", type=int, default=200)
    ap.add_argument("--oracle-max-exhaustive", type=int, default=10)
    ap.add_argument("--sweep-ratios", type=float, nargs="*", default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.01])
    ap.add_argument("--sweep-pts", type=int, nargs="*", default=[0, 200, 1000, 5000])
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--threshold-lodo",
        action="store_true",
        help="Compute LODO out-of-sample router thresholds from existing e09_routing_study.json and add 'router_lodo' without overwriting existing fields.",
    )
    ap.add_argument(
        "--lodo-json",
        type=Path,
        default=REPO / "benchmarks" / "routing_study" / "e09_routing_study.json",
        help="Target summary JSON for --threshold-lodo.",
    )
    args = ap.parse_args()

    if args.threshold_lodo:
        existing = json.loads(args.lodo_json.read_text(encoding="utf-8"))
        lodo = compute_threshold_lodo(existing)
        existing["router_lodo"] = lodo
        args.lodo_json.write_text(json.dumps(existing, indent=2, default=float), encoding="utf-8")
        print(json.dumps({
            "macro_imc25": lodo["macro_imc25"],
            "in_sample_macro_imc25": lodo["in_sample_macro_imc25"],
            "delta_vs_in_sample": lodo["delta_vs_in_sample"],
            "delta_vs_clean_ba": lodo["delta_vs_clean_ba"],
            "selected_threshold_counts": lodo["selected_threshold_counts"],
            "tie_break_sensitivity": lodo["tie_break_sensitivity"],
        }, indent=2))
        print(f"[E09 LODO DONE] -> {args.lodo_json}")
        return

    sys.path.insert(0, str(metric_dir))
    import metric as imc_metric  # noqa: E402

    gt_all = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_all = pd.read_csv(args.raw_dir / "train_thresholds.csv")
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
    legacy = json.loads((REPO / "benchmarks" / "cluster_13scenes" / "cluster_13scenes_summary.json").read_text(encoding="utf-8"))["datasets"]
    datasets = args.datasets or sorted(
        p.name for p in args.cluster_runs_dir.iterdir() if (p / "aliked_lightglue" / "database.db").is_file()
    )
    results = []
    for ds in datasets:
        cached = args.work_dir / ds / "result.json"
        if cached.is_file():
            results.append(json.loads(cached.read_text(encoding="utf-8")))
            print(f"[E09 {ds:<34}] cached", flush=True)
            continue
        r = run_dataset(ds, args, imc_metric, gt_all, th_all, pruner, legacy)
        v = r["variants"]
        print(
            f"[E09 {ds:<34}] SIFT={v['V0_colmap_sift']['imc25']} BA={v['V1_unpruned_ba']['imc25']:.2f} "
            f"Clean={v['V2_clean_ba']['imc25']:.2f} Naive={v['V3_naive_da3']['imc25']:.2f} "
            f"FM={v['V4_always_fm']['imc25']:.2f} Router={v['V5_router']['imc25']:.2f} "
            f"Oracle={v['V6_oracle']['imc25']:.2f} | k={len(r['clusters'])} | {r['wall_seconds']:.0f}s",
            flush=True,
        )
        results.append(r)
    summary = aggregate(results, args)
    out = REPO / "benchmarks" / "routing_study" / "e09_routing_study.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps({"macro_imc25": summary["macro_imc25"], "routing": summary["routing"],
                      "router_vs_clean_ba_ci95": summary["router_vs_clean_ba_delta_ci95"]}, indent=2))
    print(f"[E09 DONE] -> {out}")


if __name__ == "__main__":
    main()
