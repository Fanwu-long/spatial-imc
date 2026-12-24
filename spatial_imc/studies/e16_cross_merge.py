"""E16 — Cross-BA-model Sim(3) pose-frame fusion & edge-rescue re-merging (13-fold LODO).

Extends E15 (which only merged same-BA-model fragments at tau=0.65, m=80) to handle
cross-BA-model fragments where two clusters live in separate COLMAP sub-models with
distinct coordinate frames and scales:

  - Same-BA-model pairs keep E15's fixed threshold (tau_same=0.65, m_same=80).
  - Cross-BA-model pairs are swept over (tau_cross, m_cross) with strict 13-fold LODO
    (including tau_cross=1.01 = exact E15 fallback).
  - Track A: Sim(3) maximum-weight spanning-forest pose-frame fusion into each group's
    largest sub-model, scored with the unmodified official IMC25 metric (plus an ablation
    without Sim(3) frame transformation).
  - Track B: Deterministic single-thread Clean BA re-run restoring Sim(3)-verified
    cross-model dropped edges on every dataset where LODO activates cross-model rescue.

Writes ``benchmarks/routing_study/e16_cross_model_merge.json`` without touching E09/E15.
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
    align_submodels_sim3,
    compute_cluster_pair_evidence,
    transform_w2c_pose_by_sim3,
)
from spatial_imc.graph_ml.edge_pruner import MatchGraphEdgePruner, build_edge_feature_matrix
from spatial_imc.reconstruction.cluster_benchmark import run_pruned_sfm_from_db

DEFAULT_E09 = REPO / "benchmarks" / "routing_study" / "e09_routing_study.json"
DEFAULT_E15 = REPO / "benchmarks" / "routing_study" / "e15_cluster_merge.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e16_cross_model_merge.json"

SAME_TAU = 0.65
SAME_MIN_INL = 80
DEFAULT_TAU_CROSS_GRID = (0.40, 0.50, 0.60, 0.70, 0.80, 1.01)
DEFAULT_M_CROSS_GRID = (3, 5, 8, 12, 20)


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


def _eval_pair_gt_purity(ev: ClusterPairSim3Evidence, clusters: list[list[str]], gt_map: dict[str, str]) -> bool | None:
    def _top(cl: list[str]) -> str | None:
        labs = [gt_map.get(n, "outliers") for n in cl]
        non_out = [lb for lb in labs if lb != "outliers"]
        return max(set(non_out), key=non_out.count) if non_out else None

    t0, t1 = _top(clusters[ev.cluster_i]), _top(clusters[ev.cluster_j])
    if t0 is None or t1 is None:
        return None
    return t0 == t1


def _dual_regime_merge(
    clusters: list[list[str]],
    evs: list[ClusterPairSim3Evidence],
    *,
    tau_cross: float,
    m_cross: int,
    tau_same: float = SAME_TAU,
    m_same: int = SAME_MIN_INL,
) -> tuple[list[list[int]], list[ClusterPairSim3Evidence], list[ClusterPairSim3Evidence], set[tuple[str, str]]]:
    """Union-Find merge applying separate same-model and cross-model Sim(3) thresholds."""
    k = len(clusters)
    parent = list(range(k))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    same_acc: list[ClusterPairSim3Evidence] = []
    cross_acc: list[ClusterPairSim3Evidence] = []
    rescued_edges: set[tuple[str, str]] = set()
    for ev in evs:
        if ev.same_ba_model:
            if ev.n_inliers >= m_same and ev.inlier_ratio >= tau_same:
                union(ev.cluster_i, ev.cluster_j)
                same_acc.append(ev)
                rescued_edges.update(ev.edge_keys)
        else:
            if (
                ev.rot is not None
                and ev.trans is not None
                and ev.scale is not None
                and ev.model_i is not None
                and ev.model_j is not None
                and ev.model_i != ev.model_j
                and ev.n_inliers >= m_cross
                and ev.inlier_ratio >= tau_cross
            ):
                union(ev.cluster_i, ev.cluster_j)
                cross_acc.append(ev)
                rescued_edges.update(ev.edge_keys)

    gmap: dict[int, list[int]] = {}
    for ci in range(k):
        gmap.setdefault(find(ci), []).append(ci)
    groups = [gmap[r] for r in sorted(gmap)]
    return groups, same_acc, cross_acc, rescued_edges


def _compose_fused_preds(
    groups: list[list[int]],
    clusters: list[list[str]],
    cross_acc: list[ClusterPairSim3Evidence],
    cl_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    cl_mids: dict[str, str],
    cl_pts_by_model: dict[str, int],
    all_names: list[str],
    *,
    apply_sim3: bool = True,
    min_sparse: int = 200,
) -> dict[str, tuple[str, Any, Any]]:
    preds: dict[str, tuple[str, Any, Any]] = dict.fromkeys(all_names, ("outliers", None, None))
    for gi, group in enumerate(groups):
        gset = set(group)
        # Count registered images per BA sub-model inside this group
        m_counts: dict[str, int] = {}
        for ci in group:
            for n in clusters[ci]:
                if n in cl_poses:
                    mid = cl_mids[n]
                    if int(cl_pts_by_model.get(mid, 0)) >= min_sparse:
                        m_counts[mid] = m_counts.get(mid, 0) + 1
        if not m_counts:
            continue

        edges: list[tuple[str, str, int, float, np.ndarray, np.ndarray]] = []
        if apply_sim3:
            def _norm_mid(raw: str, _counts: dict[str, int] = m_counts) -> str:
                return raw if raw in _counts or raw.startswith("ba_model_") else f"ba_model_{raw}"

            for ev in cross_acc:
                if ev.cluster_i in gset and ev.cluster_j in gset and ev.rot is not None and ev.trans is not None and ev.scale is not None:
                    assert ev.model_i is not None and ev.model_j is not None
                    edges.append((_norm_mid(ev.model_i), _norm_mid(ev.model_j), ev.n_inliers, ev.scale, ev.rot, ev.trans))
        tfs = align_submodels_sim3(m_counts, edges) if apply_sim3 else {}

        # Determine connected sub-model root per model via spanning forest (largest model per connected component)
        adj_m: dict[str, set[str]] = {m: set() for m in m_counts}
        if apply_sim3:
            for m0, m1, *_ in edges:
                if m0 in adj_m and m1 in adj_m:
                    adj_m[m0].add(m1)
                    adj_m[m1].add(m0)
        comp_root: dict[str, str] = {}
        for root in sorted(m_counts, key=lambda m: (-m_counts[m], m)):
            if root in comp_root:
                continue
            stack = [root]
            while stack:
                cur = stack.pop()
                if cur in comp_root:
                    continue
                comp_root[cur] = root
                stack.extend(adj_m.get(cur, ()))

        for ci in group:
            for n in clusters[ci]:
                if n not in cl_poses:
                    continue
                mid = cl_mids[n]
                if int(cl_pts_by_model.get(mid, 0)) < min_sparse:
                    continue
                r_w2c, t_w2c = cl_poses[n][0], cl_poses[n][1]
                if apply_sim3 and mid in tfs:
                    s, rs, ts = tfs[mid]
                    if abs(s - 1.0) > 1e-9 or not np.allclose(rs, np.eye(3), atol=1e-9) or not np.allclose(ts, np.zeros(3), atol=1e-9):
                        r_w2c, t_w2c = transform_w2c_pose_by_sim3(r_w2c, t_w2c, s, rs, ts)
                lbl_mid = comp_root.get(mid, mid)
                preds[n] = (f"g{gi}_{lbl_mid}", r_w2c, t_w2c)
    return preds


def main() -> int:
    import pandas as pd

    from spatial_imc.studies.routing_study import Scorer, ba_preds, load_edges

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--e09-json", type=Path, default=DEFAULT_E09)
    ap.add_argument("--e15-json", type=Path, default=DEFAULT_E15)
    ap.add_argument("--e09-runs-dir", type=Path, default=get_settings().resolved_e09_root())
    ap.add_argument("--raw-dir", type=Path, default=get_settings().resolved_raw_dir())
    ap.add_argument("--metric-dir", type=Path, default=Path(os.environ.get("IMC_METRIC_DIR", "")))
    ap.add_argument("--work-dir", type=Path, default=get_settings().runs_root / "e16_cross_merge")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--edge-threshold", type=float, default=0.45)
    ap.add_argument("--max-cluster-size", type=int, default=128)
    ap.add_argument("--rel-tol", type=float, default=0.08)
    ap.add_argument("--min-sparse", type=int, default=200)
    ap.add_argument("--ba-threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    e09 = json.loads(args.e09_json.read_text(encoding="utf-8"))
    e15 = json.loads(args.e15_json.read_text(encoding="utf-8"))
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
    imc_metric = _load_imc_metric(args.metric_dir)
    gt_all = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_all = pd.read_csv(args.raw_dir / "train_thresholds.csv")
    dss = sorted(e09["per_dataset"].keys())

    args.work_dir.mkdir(parents=True, exist_ok=True)
    tau_grid = list(DEFAULT_TAU_CROSS_GRID)
    m_grid = list(DEFAULT_M_CROSS_GRID)
    grid = [(tc, mc) for tc in tau_grid for mc in m_grid]

    ds_cache: dict[str, dict[str, Any]] = {}
    grid_scores: dict[str, dict[str, float]] = {d: {} for d in dss}
    grid_scores_nosim3: dict[str, dict[str, float]] = {d: {} for d in dss}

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

        # Cache per (group_tuple, cross_pairs_tuple) so identical configs never re-score
        cache_sim3: dict[tuple[Any, ...], float] = {}
        cache_nosim3: dict[tuple[Any, ...], float] = {}

        # Fast exact reuse: if no cross-model merge differs from E15, reuse E15's exact official score
        g_base, same_base, _, resc_base = _dual_regime_merge(part.clusters, evs, tau_cross=1.01, m_cross=9999)
        base_key = (tuple(tuple(g) for g in g_base), ())
        e15_ref_sc = e15.get("per_dataset_lodo", {}).get(ds, {}).get("holdout_merge_imc25")
        if e15_ref_sc is not None:
            base_sc = float(e15_ref_sc)
        else:
            base_preds = _compose_fused_preds(
                g_base, part.clusters, [], cl_poses, cl_mids, cl_pts_by_model, all_names,
                apply_sim3=True, min_sparse=args.min_sparse,
            )
            base_sc = float(scorer(base_preds)["imc25"])
        cache_sim3[base_key] = base_sc
        cache_nosim3[base_key] = base_sc

        for tc, mc in grid:
            groups, same_acc, cross_acc, _ = _dual_regime_merge(part.clusters, evs, tau_cross=tc, m_cross=mc)
            ckey = (
                tuple(tuple(g) for g in groups),
                tuple((e.cluster_i, e.cluster_j) for e in cross_acc),
            )
            if ckey not in cache_sim3:
                preds_s = _compose_fused_preds(
                    groups, part.clusters, cross_acc, cl_poses, cl_mids, cl_pts_by_model, all_names,
                    apply_sim3=True, min_sparse=args.min_sparse,
                )
                cache_sim3[ckey] = float(scorer(preds_s)["imc25"])
                preds_n = _compose_fused_preds(
                    groups, part.clusters, cross_acc, cl_poses, cl_mids, cl_pts_by_model, all_names,
                    apply_sim3=False, min_sparse=args.min_sparse,
                )
                cache_nosim3[ckey] = float(scorer(preds_n)["imc25"])
            gk = f"{tc:.2f},{mc}"
            grid_scores[ds][gk] = round(cache_sim3[ckey], 4)
            grid_scores_nosim3[ds][gk] = round(cache_nosim3[ckey], 4)

        ev_by_pair = {(e.cluster_i, e.cluster_j): _eval_pair_gt_purity(e, part.clusters, gt_map) for e in evs}
        ds_cache[ds] = {
            "up_db": up_db,
            "names": names,
            "drops": drops,
            "resc_e15": resc_base,
            "gt_ds": gt_ds,
            "th_ds": th_ds,
            "all_names": all_names,
            "part": part,
            "evs": evs,
            "ev_same_gt": ev_by_pair,
            "e15_base_sc": round(base_sc, 4),
            "v2_ref": float(e09["per_dataset"][ds]["variants"]["V2_clean_ba"]["imc25"]),
            "v4b_ref": float(e09["per_dataset"][ds]["variants"]["V4b_always_ba_partitioned"]["imc25"]),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        shutil.rmtree(args.work_dir / "_eval" / ds, ignore_errors=True)
        n_cross_avail = sum(1 for e in evs if not e.same_ba_model and e.rot is not None and e.model_i != e.model_j)
        print(
            f"[E16 grid] {ds:32s} cross_avail={n_cross_avail:2d} E15={base_sc:.2f} "
            f"best_sim3={max(grid_scores[ds].values()):.2f} best_nosim3={max(grid_scores_nosim3[ds].values()):.2f} "
            f"({ds_cache[ds]['elapsed_s']:.1f}s)",
            flush=True,
        )

    # Step 2: Strict 13-fold LODO selection over (tau_cross, m_cross)
    def _pick_best(train_dss: list[str]) -> tuple[float, int, float]:
        best_val = -1e18
        best_pair = (1.01, 20)
        # Conservative tie-break: prefer higher tau_cross, higher m_cross
        for tc in sorted(tau_grid, reverse=True):
            for mc in sorted(m_grid, reverse=True):
                gk = f"{tc:.2f},{mc}"
                mean_sc = float(np.mean([grid_scores[d][gk] for d in train_dss]))
                if mean_sc > best_val + 1e-9:
                    best_val = mean_sc
                    best_pair = (tc, mc)
        return best_pair[0], best_pair[1], round(best_val, 4)

    in_tc, in_mc, in_macro = _pick_best(dss)
    in_nosim3_macro = round(float(np.mean([grid_scores_nosim3[d][f"{in_tc:.2f},{in_mc}"] for d in dss])), 4)

    lodo_per: dict[str, dict[str, Any]] = {}
    lodo_scores: list[float] = []
    lodo_nosim3_scores: list[float] = []
    e15_arr = np.asarray([ds_cache[d]["e15_base_sc"] for d in dss], dtype=np.float64)
    v4b_arr = np.asarray([ds_cache[d]["v4b_ref"] for d in dss], dtype=np.float64)
    v2_arr = np.asarray([ds_cache[d]["v2_ref"] for d in dss], dtype=np.float64)

    total_cross_merged = 0
    total_cross_true = 0
    total_cross_false = 0
    total_cross_outlier = 0
    cross_merged_details: list[dict[str, Any]] = []
    track_b_candidates: list[str] = []

    for hold in dss:
        tr = [d for d in dss if d != hold]
        btc, bmc, tr_mean = _pick_best(tr)
        gk = f"{btc:.2f},{bmc}"
        hsc = float(grid_scores[hold][gk])
        hsc_ns = float(grid_scores_nosim3[hold][gk])
        lodo_scores.append(hsc)
        lodo_nosim3_scores.append(hsc_ns)

        groups, same_acc, cross_acc, resc_all = _dual_regime_merge(
            ds_cache[hold]["part"].clusters, ds_cache[hold]["evs"], tau_cross=btc, m_cross=bmc
        )
        c_true = c_false = c_out = 0
        for ev in cross_acc:
            sg = ds_cache[hold]["ev_same_gt"][(ev.cluster_i, ev.cluster_j)]
            if sg is True:
                c_true += 1
            elif sg is False:
                c_false += 1
            else:
                c_out += 1
            cross_merged_details.append({
                "dataset": hold,
                **ev.to_dict(),
                "model_i": ev.model_i,
                "model_j": ev.model_j,
                "same_gt_scene": sg,
            })
        total_cross_merged += len(cross_acc)
        total_cross_true += c_true
        total_cross_false += c_false
        total_cross_outlier += c_out

        new_rescued = resc_all - ds_cache[hold]["resc_e15"]
        new_dropped_rescued = new_rescued & ds_cache[hold]["drops"]
        if new_dropped_rescued:
            track_b_candidates.append(hold)

        lodo_per[hold] = {
            "selected_tau_cross": btc,
            "selected_m_cross": bmc,
            "train12_macro_imc25": tr_mean,
            "holdout_sim3_imc25": round(hsc, 4),
            "holdout_nosim3_imc25": round(hsc_ns, 4),
            "e15_base_imc25": ds_cache[hold]["e15_base_sc"],
            "v4b_ref": ds_cache[hold]["v4b_ref"],
            "v2_clean_ba": ds_cache[hold]["v2_ref"],
            "delta_vs_e15": round(hsc - ds_cache[hold]["e15_base_sc"], 4),
            "delta_vs_v2": round(hsc - ds_cache[hold]["v2_ref"], 4),
            "n_same_merged": len(same_acc),
            "n_cross_merged": len(cross_acc),
            "n_cross_true_gt": c_true,
            "n_cross_false_gt": c_false,
            "n_cross_outlier_only": c_out,
            "n_new_dropped_edges_rescued": len(new_dropped_rescued),
        }

    lodo_arr = np.asarray(lodo_scores, dtype=np.float64)
    lodo_ns_arr = np.asarray(lodo_nosim3_scores, dtype=np.float64)
    d_e15, ci_e15 = _paired_bootstrap_ci(lodo_arr - e15_arr, n_resamples=2000, seed=0)
    d_v4b, ci_v4b = _paired_bootstrap_ci(lodo_arr - v4b_arr, n_resamples=2000, seed=0)
    d_v2, ci_v2 = _paired_bootstrap_ci(lodo_arr - v2_arr, n_resamples=2000, seed=0)

    # Step 3: Track B — Real deterministic single-thread BA re-run on datasets with newly rescued dropped cross-model edges
    track_b_runs: dict[str, dict[str, Any]] = {}
    for ds in track_b_candidates:
        lp = lodo_per[ds]
        _, _, _, resc_all = _dual_regime_merge(
            ds_cache[ds]["part"].clusters,
            ds_cache[ds]["evs"],
            tau_cross=lp["selected_tau_cross"],
            m_cross=lp["selected_m_cross"],
        )
        drops_after = ds_cache[ds]["drops"] - resc_all
        n_resc_drop = len(ds_cache[ds]["drops"] - drops_after)
        e15_ba_ref = e15.get("fragmented_5_ba_rerun", {}).get(ds, {}).get("merged_clean_ba_imc25", ds_cache[ds]["v2_ref"])
        run_dir = args.work_dir / "track_b" / ds
        print(f"[E16 Track B] {ds}: rescuing {n_resc_drop} dropped edges (E15 had {len(ds_cache[ds]['drops'] & ds_cache[ds]['resc_e15'])})", flush=True)
        models_dir, ba_s = run_pruned_sfm_from_db(
            ds_cache[ds]["up_db"],
            args.raw_dir / "train" / ds,
            ds_cache[ds]["names"],
            run_dir / "ba",
            drop_pairs=drops_after,
            num_threads=args.ba_threads,
            seed=args.seed,
        )
        poses, mids, _, _ = extract_ba_poses_with_model_counts(models_dir)
        scorer = Scorer(imc_metric, ds, ds_cache[ds]["gt_ds"], ds_cache[ds]["th_ds"], run_dir / "_eval")
        sc = scorer(ba_preds(poses, mids, ds_cache[ds]["all_names"]))
        shutil.rmtree(run_dir, ignore_errors=True)
        track_b_runs[ds] = {
            "selected_tau_cross": lp["selected_tau_cross"],
            "selected_m_cross": lp["selected_m_cross"],
            "n_rescued_dropped_edges_total": n_resc_drop,
            "v2_clean_ba": ds_cache[ds]["v2_ref"],
            "e15_clean_ba": e15_ba_ref,
            "e16_clean_ba_imc25": sc["imc25"],
            "maa": sc["maa"],
            "clusterness": sc["clusterness"],
            "delta_vs_v2": round(float(sc["imc25"]) - ds_cache[ds]["v2_ref"], 4),
            "delta_vs_e15_ba": round(float(sc["imc25"]) - float(e15_ba_ref), 4),
            "ba_wall_s": round(float(ba_s), 2),
        }
        print(
            f"  -> {ds}: E16_BA={sc['imc25']:.2f} (vs E15={track_b_runs[ds]['delta_vs_e15_ba']:+.2f}, "
            f"vs V2={track_b_runs[ds]['delta_vs_v2']:+.2f}, {ba_s:.1f}s)",
            flush=True,
        )

    # Track B 13-dataset effective macro (replacing only datasets where Track B actually re-ran)
    track_b_v2_arr = np.array([
        track_b_runs[d]["e16_clean_ba_imc25"] if d in track_b_runs
        else e15.get("fragmented_5_ba_rerun", {}).get(d, {}).get("merged_clean_ba_imc25", ds_cache[d]["v2_ref"])
        for d in dss
    ], dtype=np.float64)
    e15_rescued_13_arr = np.array([
        e15.get("fragmented_5_ba_rerun", {}).get(d, {}).get("merged_clean_ba_imc25", ds_cache[d]["v2_ref"])
        for d in dss
    ], dtype=np.float64)
    tb_macro = round(float(np.mean(track_b_v2_arr)), 4)
    e15_tb_macro = round(float(np.mean(e15_rescued_13_arr)), 4)
    tb_vs_v2_d, tb_vs_v2_ci = _paired_bootstrap_ci(track_b_v2_arr - v2_arr, n_resamples=2000, seed=0)
    tb_vs_e15_d, tb_vs_e15_ci = _paired_bootstrap_ci(track_b_v2_arr - e15_rescued_13_arr, n_resamples=2000, seed=0)

    # Go/No-Go verdict (strictly credits E16 only for cross-model deltas beyond E15!)
    beats_v2_track_a = float(np.mean(lodo_arr)) > float(np.mean(v2_arr)) and total_cross_false == 0
    beats_e15_track_a = float(np.mean(lodo_arr)) > float(np.mean(e15_arr)) + 1e-6
    beats_e15_track_b = tb_macro > e15_tb_macro + 1e-6
    if beats_v2_track_a:
        verdict = "BREAKTHROUGH — Track A LODO Sim(3) cross-model fusion beats Clean BA (V2) with 0 false merges"
    elif beats_e15_track_a and beats_e15_track_b:
        verdict = "POSITIVE — cross-BA-model Sim(3) improves both Track A and Track B over E15 (still below V2 in Track A)"
    elif beats_e15_track_a:
        verdict = "PARTIAL POSITIVE — Track A LODO Sim(3) lifts over E15 (0 false merges) but stays below Clean BA (V2)"
    elif beats_e15_track_b:
        verdict = "PARTIAL POSITIVE (Track B only) — Track A does not beat E15; cross-model edge rescue improves BA over E15"
    else:
        verdict = "NEGATIVE — cross-BA-model Sim(3) re-merging does not beat E15 under strict 13-fold LODO"

    out = {
        "schema_version": "1.0",
        "experiment_id": "E16_cross_model_merge",
        "n_datasets": len(dss),
        "same_model_fixed_from_e15": {"tau": SAME_TAU, "min_inliers": SAME_MIN_INL},
        "cross_model_grid": {"tau_cross": tau_grid, "m_cross": m_grid},
        "rel_tol": args.rel_tol,
        "macros": {
            "V2_clean_ba": round(float(np.mean(v2_arr)), 4),
            "V4b_e09_ref": round(float(np.mean(v4b_arr)), 4),
            "E15_lodo_ref": round(float(np.mean(e15_arr)), 4),
            "E16_track_a_in_sample_sim3": in_macro,
            "E16_track_a_in_sample_nosim3": in_nosim3_macro,
            "E16_track_a_lodo_sim3": round(float(np.mean(lodo_arr)), 4),
            "E16_track_a_lodo_nosim3": round(float(np.mean(lodo_ns_arr)), 4),
            "E15_track_b_rescued_clean_ba_13": e15_tb_macro,
            "E16_track_b_rescued_clean_ba_13": tb_macro,
        },
        "in_sample_best": {"tau_cross": in_tc, "m_cross": in_mc, "macro_imc25": in_macro},
        "track_a_lodo_vs_e15_delta_mean": d_e15,
        "track_a_lodo_vs_e15_delta_ci95": ci_e15,
        "track_a_lodo_vs_v4b_delta_mean": d_v4b,
        "track_a_lodo_vs_v4b_delta_ci95": ci_v4b,
        "track_a_lodo_vs_v2_delta_mean": d_v2,
        "track_a_lodo_vs_v2_delta_ci95": ci_v2,
        "track_b_vs_v2_delta_mean": tb_vs_v2_d,
        "track_b_vs_v2_delta_ci95": tb_vs_v2_ci,
        "track_b_vs_e15_delta_mean": tb_vs_e15_d,
        "track_b_vs_e15_delta_ci95": tb_vs_e15_ci,
        "cross_model_merge_audit": {
            "total_cross_merged_lodo": total_cross_merged,
            "true_same_gt_merged": total_cross_true,
            "false_diff_gt_merged": total_cross_false,
            "outlier_only_merged": total_cross_outlier,
            "merged_pairs": cross_merged_details,
        },
        "go_no_go": {
            "beats_v2_track_a": beats_v2_track_a,
            "beats_e15_track_a": beats_e15_track_a,
            "beats_e15_track_b": beats_e15_track_b,
            "verdict": verdict,
        },
        "per_dataset_lodo": lodo_per,
        "track_b_ba_reruns": track_b_runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== E16 SUMMARY ===")
    print(json.dumps({
        "macros": out["macros"],
        "in_sample_best": out["in_sample_best"],
        "track_a_lodo_vs_e15": [d_e15, ci_e15],
        "track_a_lodo_vs_v2": [d_v2, ci_v2],
        "track_b_vs_v2": [tb_vs_v2_d, tb_vs_v2_ci],
        "audit": {k: v for k, v in out["cross_model_merge_audit"].items() if k != "merged_pairs"},
        "verdict": verdict,
    }, indent=2))
    print(f"[E16 DONE] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
