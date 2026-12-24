"""Full 13-dataset DA3-LARGE evaluation on the exact E09 partition (V4 & V5 Router).

Reuses the 5 already-scored datasets in ``e10_external_baselines.json#/da3_large_dual_candidate_5sets``
and evaluates the remaining 8 IMC25 collections under the exact same E09 partition and
cached single-thread Clean BA models (``process_res=504``, unposed; on CUDA OOM for any
oversized cluster, falls back transparently to deterministic BFS sliding-window chunking
``<=48`` views, ``>=8`` overlap + Umeyama Sim(3) stitching and records ``n_chunked_clusters``).

Appends a NEW top-level field ``"da3_large_all13_partitioned"`` to
``benchmarks/routing_study/e10_external_baselines.json`` without modifying any existing field.
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
from collections import deque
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

from spatial_imc.foundation.da3_reconstructor import DA3Config, reconstruct_cluster_da3
from spatial_imc.foundation.hybrid_pipeline import (
    list_scene_images,
    partition_match_graph_to_clusters,
    umeyama_sim3_align,
)
from spatial_imc.foundation.orchestrator import extract_ba_poses_with_model_counts
from spatial_imc.graph_ml.edge_pruner import MatchGraphEdgePruner, build_edge_feature_matrix

DEFAULT_E09 = REPO / "benchmarks" / "routing_study" / "e09_routing_study.json"
DEFAULT_E10 = REPO / "benchmarks" / "routing_study" / "e10_external_baselines.json"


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


def _bfs_order(names: list[str], edges: list[tuple[str, str]]) -> list[str]:
    adj: dict[str, list[str]] = {n: [] for n in names}
    name_set = set(names)
    for u, v in edges:
        if u in name_set and v in name_set:
            adj[u].append(v)
            adj[v].append(u)
    for n in adj:
        adj[n].sort()
    deg = {n: len(adj[n]) for n in names}
    visited: set[str] = set()
    order: list[str] = []
    for seed in sorted(names, key=lambda x: (-deg[x], x)):
        if seed in visited:
            continue
        q: deque[str] = deque([seed])
        visited.add(seed)
        while q:
            cur = q.popleft()
            order.append(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
    return order


def _run_da3_large_chunked(
    ordered_paths: list[Path],
    work_dir: Path,
    cfg: DA3Config,
    device: str,
    *,
    win_size: int = 36,
    overlap: int = 8,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], float | None, int]:
    """Run sliding-window DA3-LARGE and stitch adjacent windows with Umeyama Sim(3)."""
    import torch

    n = len(ordered_paths)
    step = max(1, win_size - overlap)
    windows: list[list[Path]] = []
    start = 0
    while start < n:
        end = min(n, start + win_size)
        windows.append(ordered_paths[start:end])
        if end >= n:
            break
        start += step

    global_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    max_vram: float | None = None
    for wi, wpaths in enumerate(windows):
        wd = work_dir / f"win_{wi}"
        res = reconstruct_cluster_da3(wpaths, wd, cfg=cfg, device=device)
        shutil.rmtree(wd, ignore_errors=True)
        if res.peak_vram_gb is not None:
            max_vram = max(max_vram or 0.0, float(res.peak_vram_gb))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if wi == 0:
            for nm, (rm, tv) in res.poses_w2c.items():
                global_poses[nm] = (np.asarray(rm, dtype=np.float64), np.asarray(tv, dtype=np.float64))
            continue
        ov = [nm for nm in res.poses_w2c if nm in global_poses]
        if len(ov) >= 3:
            src_c = np.array([-(np.asarray(res.poses_w2c[nm][0]).T @ np.asarray(res.poses_w2c[nm][1])) for nm in ov], dtype=np.float64)
            dst_c = np.array([-(global_poses[nm][0].T @ global_poses[nm][1]) for nm in ov], dtype=np.float64)
            try:
                scale, rot, trans = umeyama_sim3_align(src_c, dst_c)
            except Exception:
                scale, rot, trans = 1.0, np.eye(3), np.zeros(3)
        else:
            scale, rot, trans = 1.0, np.eye(3), np.zeros(3)
        for nm, (rm, tv) in res.poses_w2c.items():
            if nm in global_poses:
                continue
            r_loc = np.asarray(rm, dtype=np.float64)
            t_loc = np.asarray(tv, dtype=np.float64)
            c_loc = -(r_loc.T @ t_loc)
            c_glb = scale * (rot @ c_loc) + trans
            r_glb = r_loc @ rot.T
            t_glb = -(r_glb @ c_glb)
            global_poses[nm] = (r_glb, t_glb)
    return global_poses, max_vram, len(windows)


def main() -> int:
    import pandas as pd
    import torch

    from spatial_imc.studies.routing_study import Scorer, compose, load_edges

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--e09-json", type=Path, default=DEFAULT_E09)
    ap.add_argument("--e10-json", type=Path, default=DEFAULT_E10)
    ap.add_argument("--e09-runs-dir", type=Path, default=get_settings().resolved_e09_root())
    ap.add_argument("--raw-dir", type=Path, default=get_settings().resolved_raw_dir())
    ap.add_argument("--metric-dir", type=Path, default=Path(os.environ.get("IMC_METRIC_DIR", "")))
    ap.add_argument("--work-dir", type=Path, default=get_settings().runs_root / "e10_da3_large_13")
    ap.add_argument("--process-res", type=int, default=504)
    ap.add_argument("--edge-threshold", type=float, default=0.45)
    ap.add_argument("--max-cluster-size", type=int, default=128)
    ap.add_argument("--min-ratio", type=float, default=0.40)
    ap.add_argument("--min-sparse", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    e09 = json.loads(args.e09_json.read_text(encoding="utf-8"))
    e10 = json.loads(args.e10_json.read_text(encoding="utf-8"))
    prev5 = e10.get("da3_large_dual_candidate_5sets", {}).get("per_dataset", {})
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
    imc_metric = _load_imc_metric(args.metric_dir)
    gt_all = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_all = pd.read_csv(args.raw_dir / "train_thresholds.csv")
    dss = sorted(e09["per_dataset"].keys())

    cfg = DA3Config(
        model_id="depth-anything/DA3-LARGE",
        process_res=args.process_res,
        conf_thresh_percentile=20.0,
        max_points=20_000,
        web_max_points=2_000,
        binary_ply=True,
        sampling_method="random",
        normal_mode="view_ray",
        rescale_intrinsics_to_source=True,
        export_3dgs=False,
        da3_src_path=os.environ.get("DA3_SRC_PATH") or None,
    )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    per_ds: dict[str, Any] = {}
    for ds in dss:
        cache_j = args.work_dir / f"{ds}.json"
        if ds in prev5:
            r = prev5[ds]
            e09_v = e09["per_dataset"][ds]["variants"]
            per_ds[ds] = {
                "n_images": int(r["n_images"]),
                "n_clusters": int(r["n_clusters"]),
                "n_chunked_clusters": 0,
                "n_cluster_errors": int(r["n_cluster_errors"]),
                "da3_large_s": float(r["da3_large_s"]),
                "V4_da3_large": float(r["V4_da3_large_partitioned"]["imc25"]),
                "V5_router_da3_large": float(r["V5_router_da3_large"]["imc25"]),
                "V4_da3_base_ref": float(e09_v["V4_always_fm"]["imc25"]),
                "V5_router_base_ref": float(e09_v["V5_router"]["imc25"]),
                "V2_clean_ba_ref": float(e09_v["V2_clean_ba"]["imc25"]),
                "source": "reused_from_da3_large_5sets",
            }
            print(f"[DA3-L 13 reuse] {ds:32s} V4={per_ds[ds]['V4_da3_large']:5.2f} (BASE {per_ds[ds]['V4_da3_base_ref']:5.2f}) V5={per_ds[ds]['V5_router_da3_large']:5.2f}", flush=True)
            continue
        if cache_j.is_file():
            per_ds[ds] = json.loads(cache_j.read_text(encoding="utf-8"))
            print(f"[DA3-L 13 cache] {ds:32s} V4={per_ds[ds]['V4_da3_large']:5.2f}", flush=True)
            continue

        t_da3 = 0.0
        n_chunked = 0
        n_err = 0
        up_db = args.e09_runs_dir / ds / "unpruned_ba" / "database.db"
        cl_models = args.e09_runs_dir / ds / "clean_ba" / "models"
        img_dir = args.raw_dir / "train" / ds
        gt_ds = gt_all[gt_all["dataset"] == ds].copy()
        th_ds = th_all[th_all["dataset"] == ds].copy()
        all_names = list(gt_ds["image"])
        by_name = {p.name: p for p in list_scene_images(img_dir)}

        names, obs = load_edges(ds, up_db)
        X = build_edge_feature_matrix(obs)
        probs = pruner.predict_proba(X)
        keep = pruner.keep_mask_connectivity_safe(
            obs, X, threshold=args.edge_threshold, min_node_degree=3, min_rescue_prob=0.20
        )
        weights: dict[tuple[str, str], float] = {}
        for o, p, k in zip(obs, probs, keep):
            if k:
                key = (o.image0, o.image1) if o.image0 < o.image1 else (o.image1, o.image0)
                weights[key] = max(weights.get(key, 0.0), max(float(p), args.edge_threshold))
        es = sorted(weights)
        part = partition_match_graph_to_clusters(
            names, es, [weights[e] for e in es], score_threshold=args.edge_threshold,
            min_cluster_size=3, prune_weak_bridges=True, weak_bridge_threshold=0.62,
            max_cluster_size=args.max_cluster_size, use_overlap=False,
        )
        cl_poses, cl_mids, _, cl_pts_by_model = extract_ba_poses_with_model_counts(cl_models)

        cands: list[dict[str, Any]] = []
        ch_v5: list[str] = []
        for ci, cl in enumerate(part.clusters):
            paths = [by_name[n] for n in cl if n in by_name]
            if len(paths) < 2:
                continue
            groups: dict[str, list[str]] = {}
            for n in cl:
                if n in cl_poses:
                    groups.setdefault(cl_mids[n], []).append(n)
            ba_c: dict[str, Any] = {}
            valid_views, best_pts = 0, 0
            for mid, views in groups.items():
                pts = int(cl_pts_by_model.get(mid, 0))
                best_pts = max(best_pts, pts)
                if len(views) >= 2 and pts >= args.min_sparse:
                    valid_views += len(views)
                    for n in views:
                        ba_c[n] = (f"c{ci}_{mid}", cl_poses[n][0], cl_poses[n][1])
            ratio = valid_views / float(len(paths))
            route_ch = "ba" if (ratio >= args.min_ratio and best_pts >= args.min_sparse) else "da3"
            ch_v5.append(route_ch)

            t0 = time.perf_counter()
            da3_c: dict[str, Any] = {}
            try:
                # Proactively chunk clusters > 60 images on 12 GB laptop GPU to avoid DA3-LARGE OOM
                if len(paths) > 60:
                    n_chunked += 1
                    ord_names = _bfs_order(cl, es)
                    ord_paths = [by_name[n] for n in ord_names if n in by_name]
                    gposes, _, _ = _run_da3_large_chunked(ord_paths, args.work_dir / ds / f"c{ci}", cfg, args.device, win_size=36, overlap=8)
                    da3_c = {n: (f"c{ci}_da3l", rr, tt) for n, (rr, tt) in gposes.items()}
                else:
                    r = reconstruct_cluster_da3(paths, args.work_dir / ds / f"c{ci}", cfg=cfg, device=args.device)
                    da3_c = {n: (f"c{ci}_da3l", rr, tt) for n, (rr, tt) in r.poses_w2c.items()}
            except Exception as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                # One chunked Sim(3) retry on CUDA OOM
                try:
                    n_chunked += 1
                    ord_names = _bfs_order(cl, es)
                    ord_paths = [by_name[n] for n in ord_names if n in by_name]
                    gposes, _, _ = _run_da3_large_chunked(ord_paths, args.work_dir / ds / f"c{ci}_ck", cfg, args.device, win_size=24, overlap=8)
                    da3_c = {n: (f"c{ci}_da3l", rr, tt) for n, (rr, tt) in gposes.items()}
                except Exception as exc2:
                    n_err += 1
                    print(f"  [warn] DA3-LARGE failed even chunked on {ds} c{ci}: {type(exc).__name__} / {type(exc2).__name__}", flush=True)
            t_da3 += round(time.perf_counter() - t0, 2)
            shutil.rmtree(args.work_dir / ds / f"c{ci}", ignore_errors=True)
            shutil.rmtree(args.work_dir / ds / f"c{ci}_ck", ignore_errors=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cands.append({"ba": ba_c, "da3": da3_c})

        scorer = Scorer(imc_metric, ds, gt_ds, th_ds, args.work_dir / "_eval" / ds)
        v4_res = scorer(compose(["da3"] * len(cands), cands, all_names))
        e09_v = e09["per_dataset"][ds]["variants"]
        if all(c == "ba" for c in ch_v5):
            v5_sc = float(e09_v["V5_router"]["imc25"])
        elif all(c == "da3" for c in ch_v5):
            v5_sc = float(v4_res["imc25"])
        else:
            v5_sc = float(scorer(compose(ch_v5, cands, all_names))["imc25"])
        shutil.rmtree(args.work_dir / "_eval" / ds, ignore_errors=True)

        rec = {
            "n_images": int(e09["per_dataset"][ds]["n_images"]),
            "n_clusters": len(cands),
            "n_chunked_clusters": n_chunked,
            "n_cluster_errors": n_err,
            "da3_large_s": round(t_da3, 2),
            "V4_da3_large": float(v4_res["imc25"]),
            "V5_router_da3_large": round(v5_sc, 4),
            "V4_da3_base_ref": float(e09_v["V4_always_fm"]["imc25"]),
            "V5_router_base_ref": float(e09_v["V5_router"]["imc25"]),
            "V2_clean_ba_ref": float(e09_v["V2_clean_ba"]["imc25"]),
            "source": "fresh_chunked_safe_eval",
        }
        cache_j.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        per_ds[ds] = rec
        print(
            f"[DA3-L 13 run  ] {ds:32s} V4={rec['V4_da3_large']:5.2f} (BASE {rec['V4_da3_base_ref']:5.2f}, Δ={rec['V4_da3_large']-rec['V4_da3_base_ref']:+5.2f}) | "
            f"V5={rec['V5_router_da3_large']:5.2f} (BASE {rec['V5_router_base_ref']:5.2f}) | t={t_da3:.1f}s ck={n_chunked} err={n_err}",
            flush=True,
        )

    v4_l = np.asarray([per_ds[d]["V4_da3_large"] for d in dss], dtype=np.float64)
    v4_b = np.asarray([per_ds[d]["V4_da3_base_ref"] for d in dss], dtype=np.float64)
    v5_l = np.asarray([per_ds[d]["V5_router_da3_large"] for d in dss], dtype=np.float64)
    v5_b = np.asarray([per_ds[d]["V5_router_base_ref"] for d in dss], dtype=np.float64)
    v2_r = np.asarray([per_ds[d]["V2_clean_ba_ref"] for d in dss], dtype=np.float64)

    d_v4_m, d_v4_ci = _paired_bootstrap_ci(v4_l - v4_b)
    d_v5_b_m, d_v5_b_ci = _paired_bootstrap_ci(v5_l - v5_b)
    d_v5_v2_m, d_v5_v2_ci = _paired_bootstrap_ci(v5_l - v2_r)

    e10["da3_large_all13_partitioned"] = {
        "model_id": "depth-anything/DA3-LARGE",
        "protocol": "same_e09_partition_chunked_safe_gt60",
        "process_res": args.process_res,
        "chunk_policy": "win_size=36, overlap=8, BFS+Umeyama Sim(3) for clusters >60 views (retry win=24 on OOM)",
        "n_datasets": len(dss),
        "total_chunked_clusters": sum(int(r["n_chunked_clusters"]) for r in per_ds.values()),
        "total_cluster_errors": sum(int(r["n_cluster_errors"]) for r in per_ds.values()),
        "macros": {
            "V2_clean_ba_ref": round(float(np.mean(v2_r)), 4),
            "V4_da3_base_ref": round(float(np.mean(v4_b)), 4),
            "V4_da3_large": round(float(np.mean(v4_l)), 4),
            "V5_router_da3_base_ref": round(float(np.mean(v5_b)), 4),
            "V5_router_da3_large": round(float(np.mean(v5_l)), 4),
        },
        "v4_large_vs_base_delta_mean": d_v4_m,
        "v4_large_vs_base_delta_ci95": d_v4_ci,
        "v5_large_vs_base_delta_mean": d_v5_b_m,
        "v5_large_vs_base_delta_ci95": d_v5_b_ci,
        "v5_large_vs_v2_delta_mean": d_v5_v2_m,
        "v5_large_vs_v2_delta_ci95": d_v5_v2_ci,
        "n_datasets_v4_improved": int(np.sum(v4_l > v4_b + 1e-6)),
        "per_dataset": per_ds,
    }
    args.e10_json.write_text(json.dumps(e10, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in e10["da3_large_all13_partitioned"].items() if k != "per_dataset"}, indent=2))
    print(f"[DA3-LARGE ALL-13 DONE] -> {args.e10_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
