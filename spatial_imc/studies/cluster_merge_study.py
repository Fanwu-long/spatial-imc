"""E15 — Verified Sim(3) cluster re-merging for over-fragmentation (LODO threshold selection).

Evaluates ``spatial_imc.graph_ml.cluster_merge`` across all 13 E09 IMC25 collections
(with zero changes to ``e09_routing_study.json``, ``e10``, or ``e12``):

  1. Computes 3D-3D RANSAC Umeyama Sim(3) evidence on every cross-cluster verified edge
     pair ``(i, j)`` using ``unpruned_ba/database.db`` and ``clean_ba/models``.
  2. Runs a full 2-D grid sweep over ``(min_inlier_ratio tau, min_inliers m)`` with
     strict 13-fold Leave-One-Dataset-Out (LODO) selection scoring ``V_merge`` (merged
     partition labels ``g{gi}_{mid}``) directly with the unmodified official IMC25 metric.
  3. On the >=5 most-fragmented datasets (``imc2024_lizard_pond``, ``imc2023_heritage``,
     ``amy_gardens``, ``imc2024_dioscuri_baalshamin``, ``fbk_vineyard``), re-runs real
     deterministic single-thread ``run_pruned_sfm_from_db`` with Sim(3)-verified cross-cluster
     edges restored (``drop_pairs - rescued_edges``), comparing directly against both
     ``V2_clean_ba`` and ``V4b_always_ba_partitioned``.
  4. Writes ``benchmarks/routing_study/e15_cluster_merge.json`` with an explicit
     go/no-go verdict matching the pre-registered rule.
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from spatial_imc.foundation.hybrid_pipeline import partition_match_graph_to_clusters
from spatial_imc.foundation.orchestrator import extract_ba_poses_with_model_counts
from spatial_imc.graph_ml.cluster_merge import (
    ClusterPairSim3Evidence,
    compute_cluster_pair_evidence,
    merge_clusters_with_sim3,
)
from spatial_imc.graph_ml.edge_pruner import MatchGraphEdgePruner, build_edge_feature_matrix
from spatial_imc.reconstruction.cluster_benchmark import run_pruned_sfm_from_db

DEFAULT_E09 = REPO / "benchmarks" / "routing_study" / "e09_routing_study.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e15_cluster_merge.json"
DEFAULT_TAU_GRID = (0.20, 0.35, 0.50, 0.65, 0.80)
DEFAULT_MIN_INL_GRID = (5, 10, 20, 40, 80)
FRAGMENTED_5 = (
    "imc2024_lizard_pond",
    "imc2023_heritage",
    "amy_gardens",
    "imc2024_dioscuri_baalshamin",
    "fbk_vineyard",
)


def _load_imc_metric(metric_dir: Path) -> Any:
    spec = importlib.util.spec_from_file_location("imc25_metric", metric_dir / "metric.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _paired_bootstrap_ci(diffs: np.ndarray, *, n_resamples: int = 2000, seed: int = 0) -> tuple[float, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot = [float(np.mean(diffs[rng.integers(0, n, size=n)])) for _ in range(n_resamples)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return round(float(np.mean(diffs)), 4), [round(float(lo), 4), round(float(hi), 4)]


def _compose_merged_ba_preds(
    groups: list[list[int]],
    clusters: list[list[str]],
    cl_poses: dict[str, Any],
    cl_mids: dict[str, str],
    cl_pts_by_model: dict[str, int],
    all_names: list[str],
    min_sparse: int = 200,
) -> dict[str, tuple[str, Any, Any]]:
    preds: dict[str, tuple[str, Any, Any]] = dict.fromkeys(all_names, ("outliers", None, None))
    for gi, group in enumerate(groups):
        for ci in group:
            for n in clusters[ci]:
                if n in cl_poses:
                    mid = cl_mids[n]
                    if int(cl_pts_by_model.get(mid, 0)) >= min_sparse:
                        preds[n] = (f"g{gi}_{mid}", cl_poses[n][0], cl_poses[n][1])
    return preds


def _eval_pair_gt_purity(
    ev: ClusterPairSim3Evidence,
    clusters: list[list[str]],
    gt_map: dict[str, str],
) -> bool | None:
    """Return True if both clusters' majority GT scenes match, False if different, None if outlier-only."""
    def _top(cl: list[str]) -> str | None:
        labs = [gt_map.get(n, "outliers") for n in cl]
        non_out = [l for l in labs if l != "outliers"]
        return max(set(non_out), key=non_out.count) if non_out else None

    t0, t1 = _top(clusters[ev.cluster_i]), _top(clusters[ev.cluster_j])
    if t0 is None or t1 is None:
        return None
    return t0 == t1


def main() -> int:
    import pandas as pd

    from spatial_imc.studies.routing_study import Scorer, ba_preds, load_edges

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--e09-json", type=Path, default=DEFAULT_E09)
    ap.add_argument("--e09-runs-dir", type=Path, default=get_settings().resolved_e09_root())
    ap.add_argument("--raw-dir", type=Path, default=get_settings().resolved_raw_dir())
    ap.add_argument("--metric-dir", type=Path, default=Path(os.environ.get("IMC_METRIC_DIR", "")))
    ap.add_argument("--work-dir", type=Path, default=get_settings().runs_root / "e15_merge")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--edge-threshold", type=float, default=0.45)
    ap.add_argument("--max-cluster-size", type=int, default=128)
    ap.add_argument("--rel-tol", type=float, default=0.08)
    ap.add_argument("--min-sparse", type=int, default=200)
    ap.add_argument("--ba-threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    e09 = json.loads(args.e09_json.read_text(encoding="utf-8"))
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
    imc_metric = _load_imc_metric(args.metric_dir)
    gt_all = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_all = pd.read_csv(args.raw_dir / "train_thresholds.csv")
    dss = sorted(e09["per_dataset"].keys())

    args.work_dir.mkdir(parents=True, exist_ok=True)
    tau_grid = list(DEFAULT_TAU_GRID)
    m_grid = list(DEFAULT_MIN_INL_GRID)
    grid = [(tau, m) for tau in tau_grid for m in m_grid]

    # Step 1: Collect Sim(3) cross-cluster evidence & score (tau, m) grid on all 13 datasets
    ds_cache: dict[str, dict[str, Any]] = {}
    grid_scores: dict[str, dict[str, float]] = {d: {} for d in dss}

    for ds in dss:
        t0 = time.perf_counter()
        up_db = args.e09_runs_dir / ds / "unpruned_ba" / "database.db"
        cl_models = args.e09_runs_dir / ds / "clean_ba" / "models"
        gt_ds = gt_all[gt_all["dataset"] == ds].copy()
        th_ds = th_all[th_all["dataset"] == ds].copy()
        gt_map = dict(zip(gt_ds["image"], gt_ds["scene"]))
        all_names = list(gt_ds["image"])
        names, obs = load_edges(ds, up_db)
        X = build_edge_feature_matrix(obs)
        probs = pruner.predict_proba(X)
        keep = pruner.keep_mask_connectivity_safe(
            obs, X, threshold=args.edge_threshold, min_node_degree=3, min_rescue_prob=0.20
        )
        drops: set[tuple[str, str]] = set()
        weights: dict[tuple[str, str], float] = {}
        for o, p, k in zip(obs, probs, keep):
            key = (o.image0, o.image1) if o.image0 < o.image1 else (o.image1, o.image0)
            if not k:
                drops.add(key)
            else:
                weights[key] = max(weights.get(key, 0.0), max(float(p), args.edge_threshold))
        es = sorted(weights)
        part = partition_match_graph_to_clusters(
            names, es, [weights[e] for e in es], score_threshold=args.edge_threshold,
            min_cluster_size=3, prune_weak_bridges=True, weak_bridge_threshold=0.62,
            max_cluster_size=args.max_cluster_size, use_overlap=False,
        )
        evs = compute_cluster_pair_evidence(
            part.clusters, up_db, cl_models, rel_tol=args.rel_tol, max_iters=250, seed=args.seed
        )
        cl_poses, cl_mids, _, cl_pts_by_model = extract_ba_poses_with_model_counts(cl_models)
        scorer = Scorer(imc_metric, ds, gt_ds, th_ds, args.work_dir / "_eval" / ds)

        # Baseline V4b score computed from exact same helper (cached per group tuple!)
        v4b_ref = float(e09["per_dataset"][ds]["variants"]["V4b_always_ba_partitioned"]["imc25"])
        v2_ref = float(e09["per_dataset"][ds]["variants"]["V2_clean_ba"]["imc25"])
        choice_score_cache: dict[tuple[tuple[int, ...], ...], float] = {}

        # Always evaluate unmerged baseline to verify consistency with E09 V4b
        base_key = tuple((i,) for i in range(len(part.clusters)))
        base_preds = _compose_merged_ba_preds(
            [[i] for i in range(len(part.clusters))], part.clusters, cl_poses, cl_mids, cl_pts_by_model, all_names, args.min_sparse
        )
        base_sc = float(scorer(base_preds)["imc25"])
        choice_score_cache[base_key] = base_sc

        for tau, m in grid:
            mres = merge_clusters_with_sim3(part.clusters, evs, min_inlier_ratio=tau, min_inliers=m)
            gkey = tuple(tuple(g) for g in mres.groups)
            if gkey not in choice_score_cache:
                if len(mres.merged_pairs) == 0:
                    choice_score_cache[gkey] = base_sc
                else:
                    preds = _compose_merged_ba_preds(
                        mres.groups, part.clusters, cl_poses, cl_mids, cl_pts_by_model, all_names, args.min_sparse
                    )
                    choice_score_cache[gkey] = float(scorer(preds)["imc25"])
            grid_scores[ds][f"{tau:.2f},{m}"] = round(choice_score_cache[gkey], 4)

        ev_rows = []
        n_same_gt = 0
        n_diff_gt = 0
        n_same_model = 0
        for ev in evs:
            is_same_gt = _eval_pair_gt_purity(ev, part.clusters, gt_map)
            if is_same_gt is True:
                n_same_gt += 1
            elif is_same_gt is False:
                n_diff_gt += 1
            if ev.same_ba_model:
                n_same_model += 1
            ev_rows.append({**ev.to_dict(), "same_gt_scene": is_same_gt})

        ds_cache[ds] = {
            "up_db": up_db,
            "names": names,
            "drops": drops,
            "gt_ds": gt_ds,
            "th_ds": th_ds,
            "all_names": all_names,
            "part": part,
            "evs": evs,
            "ev_rows": ev_rows,
            "v2_ref": v2_ref,
            "v4b_ref": v4b_ref,
            "v4b_recomputed": round(base_sc, 4),
            "n_cross_pairs": len(evs),
            "n_same_gt_pairs": n_same_gt,
            "n_diff_gt_pairs": n_diff_gt,
            "n_same_ba_model_pairs": n_same_model,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        shutil.rmtree(args.work_dir / "_eval" / ds, ignore_errors=True)
        print(
            f"[E15 grid] {ds:32s} k={len(part.clusters):2d} pairs={len(evs):2d} "
            f"(sameGT={n_same_gt}, diffGT={n_diff_gt}, sameModel={n_same_model}) "
            f"V4b={v4b_ref:.2f} best={max(grid_scores[ds].values()):.2f} ({ds_cache[ds]['elapsed_s']:.1f}s)",
            flush=True,
        )

    # Step 2: Strict 13-fold LODO threshold selection over (tau, m)
    def _pick_best(train_dss: list[str]) -> tuple[float, int, float]:
        best_val = -1e18
        best_pair = (0.80, 80)  # conservative tie-break (prefer higher tau, higher m)
        # Iterate from most conservative to most permissive, update only on strict gain
        for tau in sorted(tau_grid, reverse=True):
            for m in sorted(m_grid, reverse=True):
                key = f"{tau:.2f},{m}"
                mean_sc = float(np.mean([grid_scores[d][key] for d in train_dss]))
                if mean_sc > best_val + 1e-9:
                    best_val = mean_sc
                    best_pair = (tau, m)
        return best_pair[0], best_pair[1], round(best_val, 4)

    in_tau, in_m, in_macro = _pick_best(dss)

    lodo_per: dict[str, dict[str, Any]] = {}
    lodo_scores: list[float] = []
    v4b_arr = np.asarray([ds_cache[d]["v4b_ref"] for d in dss], dtype=np.float64)
    v2_arr = np.asarray([ds_cache[d]["v2_ref"] for d in dss], dtype=np.float64)
    v4b_recomp_arr = np.asarray([ds_cache[d]["v4b_recomputed"] for d in dss], dtype=np.float64)

    for hold in dss:
        tr = [d for d in dss if d != hold]
        btau, bm, tr_mean = _pick_best(tr)
        bkey = f"{btau:.2f},{bm}"
        hsc = float(grid_scores[hold][bkey])
        mres = merge_clusters_with_sim3(
            ds_cache[hold]["part"].clusters, ds_cache[hold]["evs"], min_inlier_ratio=btau, min_inliers=bm
        )
        # Count true vs false merged pairs under LODO thresholds
        ev_by_pair = {(e["cluster_i"], e["cluster_j"]): e for e in ds_cache[hold]["ev_rows"]}
        n_true_merged = sum(1 for p in mres.merged_pairs if ev_by_pair[p]["same_gt_scene"] is True)
        n_false_merged = sum(1 for p in mres.merged_pairs if ev_by_pair[p]["same_gt_scene"] is False)
        n_same_model_merged = sum(1 for p in mres.merged_pairs if ev_by_pair[p]["same_ba_model"])
        lodo_scores.append(hsc)
        lodo_per[hold] = {
            "selected_tau": btau,
            "selected_min_inliers": bm,
            "train12_macro_imc25": tr_mean,
            "holdout_merge_imc25": round(hsc, 4),
            "v4b_recomputed": ds_cache[hold]["v4b_recomputed"],
            "v4b_e09_ref": ds_cache[hold]["v4b_ref"],
            "v2_clean_ba": ds_cache[hold]["v2_ref"],
            "delta_vs_v4b": round(hsc - ds_cache[hold]["v4b_recomputed"], 4),
            "delta_vs_v2": round(hsc - ds_cache[hold]["v2_ref"], 4),
            "n_clusters_before": mres.n_clusters_before,
            "n_clusters_after": mres.n_clusters_after,
            "n_merged_pairs": len(mres.merged_pairs),
            "n_true_gt_merged": n_true_merged,
            "n_false_gt_merged": n_false_merged,
            "n_same_ba_model_merged": n_same_model_merged,
            "n_rescued_edges": len(mres.rescued_edges),
        }

    lodo_arr = np.asarray(lodo_scores, dtype=np.float64)
    m_lodo_v4b, ci_lodo_v4b = _paired_bootstrap_ci(lodo_arr - v4b_recomp_arr)
    m_lodo_v2, ci_lodo_v2 = _paired_bootstrap_ci(lodo_arr - v2_arr)

    # Step 3: Real deterministic Clean BA re-run on the 5 most-fragmented sets using LODO thresholds!
    ba_rerun: dict[str, dict[str, Any]] = {}
    for ds in FRAGMENTED_5:
        info = ds_cache[ds]
        lp = lodo_per[ds]
        btau, bm = float(lp["selected_tau"]), int(lp["selected_min_inliers"])
        mres = merge_clusters_with_sim3(info["part"].clusters, info["evs"], min_inlier_ratio=btau, min_inliers=bm)
        rescued = mres.rescued_edges & info["drops"]
        if not rescued:
            # Zero previously-dropped edges rescued -> identical DB to V2_clean_ba!
            ba_rerun[ds] = {
                "selected_tau": btau,
                "selected_min_inliers": bm,
                "n_rescued_dropped_edges": 0,
                "v2_clean_ba": info["v2_ref"],
                "v4b_ref": info["v4b_ref"],
                "merged_clean_ba_imc25": info["v2_ref"],
                "delta_vs_v2_clean_ba": 0.0,
                "delta_vs_v4b": round(info["v2_ref"] - info["v4b_ref"], 4),
                "ba_wall_s": 0.0,
                "note": "No pruned edges rescued under LODO Sim(3) thresholds; identical DB to Clean BA.",
            }
            print(f"[E15 BA] {ds}: 0 dropped edges rescued -> identical to V2 ({info['v2_ref']:.2f})", flush=True)
            continue

        new_drops = info["drops"] - rescued
        run_dir = args.work_dir / "ba_rerun" / ds
        cache_j = run_dir / "metric.json"
        if cache_j.is_file():
            ba_rerun[ds] = json.loads(cache_j.read_text(encoding="utf-8"))
            print(f"[E15 BA cache] {ds}: {ba_rerun[ds]['merged_clean_ba_imc25']:.2f}", flush=True)
            continue

        img_dir = args.raw_dir / "train" / ds
        print(
            f"[E15 BA run] {ds}: rescuing {len(rescued)} Sim(3)-verified edge(s) "
            f"(drops {len(info['drops'])}->{len(new_drops)})",
            flush=True,
        )
        models_dir, ba_s = run_pruned_sfm_from_db(
            info["up_db"], img_dir, info["names"], run_dir / "ba", drop_pairs=new_drops,
            num_threads=args.ba_threads, seed=args.seed,
        )
        poses, mids, _, _ = extract_ba_poses_with_model_counts(models_dir)
        scorer = Scorer(imc_metric, ds, info["gt_ds"], info["th_ds"], run_dir / "_eval")
        sc = scorer(ba_preds(poses, mids, info["all_names"]))
        rec = {
            "selected_tau": btau,
            "selected_min_inliers": bm,
            "n_rescued_dropped_edges": len(rescued),
            "edges_dropped_before": len(info["drops"]),
            "edges_dropped_after": len(new_drops),
            "v2_clean_ba": info["v2_ref"],
            "v4b_ref": info["v4b_ref"],
            "merged_clean_ba_imc25": sc["imc25"],
            "maa": sc["maa"],
            "clusterness": sc["clusterness"],
            "delta_vs_v2_clean_ba": round(float(sc["imc25"] - info["v2_ref"]), 4),
            "delta_vs_v4b": round(float(sc["imc25"] - info["v4b_ref"]), 4),
            "ba_wall_s": round(float(ba_s), 2),
        }
        run_dir.mkdir(parents=True, exist_ok=True)
        cache_j.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        shutil.rmtree(run_dir / "ba", ignore_errors=True)
        shutil.rmtree(run_dir / "_eval", ignore_errors=True)
        ba_rerun[ds] = rec
        print(
            f"  -> {ds}: merged_Clean_BA={rec['merged_clean_ba_imc25']:.2f} "
            f"(vs V2: {rec['delta_vs_v2_clean_ba']:+.2f}, vs V4b: {rec['delta_vs_v4b']:+.2f}, {rec['ba_wall_s']:.1f}s)",
            flush=True,
        )

    f5_deltas_vs_v2 = [float(ba_rerun[d]["delta_vs_v2_clean_ba"]) for d in FRAGMENTED_5]
    f5_deltas_vs_v4b = [float(lodo_per[d]["delta_vs_v4b"]) for d in FRAGMENTED_5]
    f5_mean_delta_v2 = round(float(np.mean(f5_deltas_vs_v2)), 4)
    f5_mean_delta_v4b = round(float(np.mean(f5_deltas_vs_v4b)), 4)
    macro_lodo = round(float(np.mean(lodo_arr)), 4)
    macro_v4b_recomp = round(float(np.mean(v4b_recomp_arr)), 4)
    macro_v2 = round(float(np.mean(v2_arr)), 4)

    # Pre-registered decision rule from user prompt
    go_upgrade = (f5_mean_delta_v2 > 0.0) and (m_lodo_v4b >= 0.5)
    # Also compute explicit reason if negative
    total_merged = sum(r["n_merged_pairs"] for r in lodo_per.values())
    total_true_m = sum(r["n_true_gt_merged"] for r in lodo_per.values())
    total_false_m = sum(r["n_false_gt_merged"] for r in lodo_per.values())
    total_same_model_m = sum(r["n_same_ba_model_merged"] for r in lodo_per.values())
    total_cross_model_m = total_merged - total_same_model_m

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment_id": "E15_cluster_merge",
        "n_datasets": len(dss),
        "grid": {"min_inlier_ratio": tau_grid, "min_inliers": m_grid},
        "rel_tol": args.rel_tol,
        "macros": {
            "V2_clean_ba": macro_v2,
            "V4b_e09_ref": round(float(np.mean(v4b_arr)), 4),
            "V4b_recomputed": macro_v4b_recomp,
            "V_merge_in_sample": in_macro,
            "V_merge_lodo": macro_lodo,
        },
        "in_sample_best": {"tau": in_tau, "min_inliers": in_m, "macro_imc25": in_macro},
        "lodo_vs_v4b_delta_mean": m_lodo_v4b,
        "lodo_vs_v4b_delta_ci95": ci_lodo_v4b,
        "lodo_vs_v2_delta_mean": m_lodo_v2,
        "lodo_vs_v2_delta_ci95": ci_lodo_v2,
        "merge_audit": {
            "total_merged_pairs_lodo": total_merged,
            "true_same_gt_merged": total_true_m,
            "false_diff_gt_merged": total_false_m,
            "already_same_ba_model_merged": total_same_model_m,
            "cross_ba_model_merged": total_cross_model_m,
        },
        "fragmented_5_datasets": list(FRAGMENTED_5),
        "fragmented_5_mean_delta_vs_v2_clean_ba": f5_mean_delta_v2,
        "fragmented_5_mean_delta_vs_v4b": f5_mean_delta_v4b,
        "fragmented_5_ba_rerun": ba_rerun,
        "go_no_go": {
            "criterion": "fragmented_5_mean_delta_vs_v2_clean_ba > 0 AND lodo_vs_v4b_delta_mean >= +0.5",
            "pass_upgrade_v312": go_upgrade,
            "verdict": (
                "POSITIVE — upgrade to main result"
                if go_upgrade
                else (
                    f"NEGATIVE — f5 mean delta vs Clean BA = {f5_mean_delta_v2:+.2f}, "
                    f"LODO delta vs V4b = {m_lodo_v4b:+.2f} "
                    f"(cross-model merges: {total_cross_model_m}, same-model merges: {total_same_model_m}, "
                    f"false merges: {total_false_m})."
                )
            ),
        },
        "per_dataset_lodo": lodo_per,
        "pair_evidence_summary": {
            d: {
                "n_cross_pairs": ds_cache[d]["n_cross_pairs"],
                "n_same_gt_pairs": ds_cache[d]["n_same_gt_pairs"],
                "n_diff_gt_pairs": ds_cache[d]["n_diff_gt_pairs"],
                "n_same_ba_model_pairs": ds_cache[d]["n_same_ba_model_pairs"],
                "pairs": ds_cache[d]["ev_rows"],
            }
            for d in dss
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "macros": payload["macros"],
        "in_sample_best": payload["in_sample_best"],
        "lodo_vs_v4b": {"mean": m_lodo_v4b, "ci95": ci_lodo_v4b},
        "lodo_vs_v2": {"mean": m_lodo_v2, "ci95": ci_lodo_v2},
        "merge_audit": payload["merge_audit"],
        "fragmented_5_mean_delta_vs_v2": f5_mean_delta_v2,
        "fragmented_5_mean_delta_vs_v4b": f5_mean_delta_v4b,
        "go_no_go": payload["go_no_go"],
    }, indent=2))
    print(f"[E15 DONE] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
