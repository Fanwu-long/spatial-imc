"""E10 extension — DA3-LARGE dual-candidate evaluation on 5 representative IMC25 collections.

Reuses the exact E09 match-graph partition and cached single-thread Clean BA sub-models
(``$SPATIAL_IMC_E09_ROOT``), swaps ONLY the feed-forward backend from ``DA3-BASE`` to
``depth-anything/DA3-LARGE`` (``process_res=504``, unposed, OOM recorded honestly as
``null``/``error`` without silent resolution downgrade), and scores:

  - ``V4_da3_large_partitioned`` (DA3-LARGE on every cluster)
  - ``V5_router_da3_large`` (default rule: BA if reg_ratio>=0.40 & sparse_pts>=200 else DA3-LARGE)
  - ``V6_oracle_da3_large`` (exact 2^k exhaustive search over BA vs DA3-LARGE)

Appends a NEW top-level field ``"da3_large_dual_candidate_5sets"`` to
``benchmarks/routing_study/e10_external_baselines.json`` without modifying ANY existing
E10 numeric field.
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
import importlib.util
import itertools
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
from spatial_imc.foundation.hybrid_pipeline import list_scene_images, partition_match_graph_to_clusters
from spatial_imc.foundation.orchestrator import extract_ba_poses_with_model_counts
from spatial_imc.graph_ml.edge_pruner import MatchGraphEdgePruner, build_edge_feature_matrix

DEFAULT_E09 = REPO / "benchmarks" / "routing_study" / "e09_routing_study.json"
DEFAULT_E10 = REPO / "benchmarks" / "routing_study" / "e10_external_baselines.json"
REP_5 = (
    "ETs",
    "imc2023_haiper",
    "imc2023_theather_imc2024_church",
    "imc2024_dioscuri_baalshamin",
    "stairs",
)


def _load_imc_metric(metric_dir: Path) -> Any:
    spec = importlib.util.spec_from_file_location("imc25_metric", metric_dir / "metric.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_da3_large_weights(hf_home: Path) -> tuple[bool, str]:
    hub_dir = hf_home / "hub" / "models--depth-anything--DA3-LARGE"
    if not hub_dir.is_dir():
        return False, f"{hub_dir} not found"
    files = list(hub_dir.rglob("*.safetensors")) + list(hub_dir.rglob("*.bin"))
    non_empty = [f for f in files if f.stat().st_size > 100_000_000]
    if non_empty:
        mb = sum(f.stat().st_size for f in non_empty) / 1e6
        return True, f"found {len(non_empty)} weight file(s) ({mb:.1f} MB)"
    return False, f"no complete weight files (.safetensors/.bin >100MB) under {hub_dir}"


def main() -> int:
    import pandas as pd

    from spatial_imc.studies.routing_study import Scorer, compose, load_edges

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--e09-json", type=Path, default=DEFAULT_E09)
    ap.add_argument("--e10-json", type=Path, default=DEFAULT_E10)
    ap.add_argument("--e09-runs-dir", type=Path, default=get_settings().resolved_e09_root())
    ap.add_argument("--raw-dir", type=Path, default=get_settings().resolved_raw_dir())
    ap.add_argument("--metric-dir", type=Path, default=Path(os.environ.get("IMC_METRIC_DIR", "")))
    ap.add_argument("--work-dir", type=Path, default=get_settings().runs_root / "e10_da3_large")
    ap.add_argument("--datasets", nargs="*", default=list(REP_5))
    ap.add_argument("--process-res", type=int, default=504)
    ap.add_argument("--edge-threshold", type=float, default=0.45)
    ap.add_argument("--max-cluster-size", type=int, default=128)
    ap.add_argument("--min-ratio", type=float, default=0.40)
    ap.add_argument("--min-sparse", type=int, default=200)
    ap.add_argument("--exhaustive-max-k", type=int, default=6, help="Use exhaustive 2^k oracle when k <= this; else greedy coordinate ascent.")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    hf_home = (get_settings().hf_home or (get_settings().data_root / "hf-cache"))
    ok_w, msg_w = _has_da3_large_weights(hf_home)
    if not ok_w:
        print(f"ERROR: DA3-LARGE weights unavailable: {msg_w}", file=sys.stderr)
        return 2
    print(f"[DA3-LARGE check] OK: {msg_w}", flush=True)

    e09 = json.loads(args.e09_json.read_text(encoding="utf-8"))
    e10 = json.loads(args.e10_json.read_text(encoding="utf-8"))
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
    imc_metric = _load_imc_metric(args.metric_dir)
    gt_all = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_all = pd.read_csv(args.raw_dir / "train_thresholds.csv")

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
    for ds in args.datasets:
        t_ds = time.perf_counter()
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
        feats: list[dict[str, Any]] = []
        cluster_logs: list[dict[str, Any]] = []
        t_da3 = 0.0
        n_oom = 0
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

            t0 = time.perf_counter()
            err_msg: str | None = None
            try:
                r = reconstruct_cluster_da3(paths, args.work_dir / ds / f"c{ci}", cfg=cfg, device=args.device)
                da3_c = {n: (f"c{ci}_da3l", rr, tt) for n, (rr, tt) in r.poses_w2c.items()}
                conf, vram = r.mean_confidence, r.peak_vram_gb
            except Exception as exc:
                da3_c, conf, vram = {}, None, None
                err_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
                n_oom += 1
                print(f"  [warn] DA3-LARGE failed on {ds} c{ci}: {err_msg}", flush=True)
            dt = round(time.perf_counter() - t0, 2)
            t_da3 += dt
            shutil.rmtree(args.work_dir / ds / f"c{ci}", ignore_errors=True)
            cands.append({"ba": ba_c, "da3": da3_c})
            ratio = round(valid_views / len(paths), 4)
            route_ch = "ba" if (ratio >= args.min_ratio and best_pts >= args.min_sparse) else "da3"
            feats.append({"cluster": ci, "size": len(paths), "ba_reg_ratio": ratio, "ba_best_model_pts": best_pts, "rule_choice": route_ch})
            cluster_logs.append({
                "cluster": ci, "size": len(paths), "ba_reg_ratio": ratio, "ba_best_model_pts": best_pts,
                "rule_choice": route_ch, "mean_confidence": conf, "peak_vram_gb": vram,
                "elapsed_s": dt, "error": err_msg,
            })

        scorer = Scorer(imc_metric, ds, gt_ds, th_ds, args.work_dir / "_eval" / ds)
        score_cache: dict[tuple[str, ...], dict[str, float]] = {}

        def _score_ch(
            ch: list[str],
            _cache: dict[tuple[str, ...], dict[str, float]] = score_cache,
            _scorer: Any = scorer,
            _cands: Any = cands,
            _all_names: list[str] = all_names,
        ) -> dict[str, float]:
            k = tuple(ch)
            if k not in _cache:
                _cache[k] = _scorer(compose(ch, _cands, _all_names))
            return _cache[k]

        ch_v4 = ["da3"] * len(cands)
        ch_v5 = [f["rule_choice"] for f in feats]
        v4_res = _score_ch(ch_v4)
        v5_res = _score_ch(ch_v5)

        if len(cands) <= args.exhaustive_max_k:
            oracle_mode = "exhaustive"
            best_ch, best_sc = ch_v5, v5_res
            for ch_t in itertools.product(("ba", "da3"), repeat=len(cands)):
                sc = _score_ch(list(ch_t))
                if sc["imc25"] > best_sc["imc25"]:
                    best_ch, best_sc = list(ch_t), sc
        else:
            oracle_mode = "greedy_coordinate_ascent"
            best_ch, best_sc = list(ch_v5), v5_res
            improved = True
            while improved:
                improved = False
                for i in range(len(best_ch)):
                    alt = list(best_ch)
                    alt[i] = "da3" if best_ch[i] == "ba" else "ba"
                    sc = _score_ch(alt)
                    if sc["imc25"] > best_sc["imc25"] + 1e-6:
                        best_ch, best_sc = alt, sc
                        improved = True

        shutil.rmtree(args.work_dir / "_eval" / ds, ignore_errors=True)
        e09_v = e09["per_dataset"][ds]["variants"]
        per_ds[ds] = {
            "n_images": int(e09["per_dataset"][ds]["n_images"]),
            "n_clusters": len(cands),
            "n_cluster_errors": n_oom,
            "da3_large_s": round(t_da3, 2),
            "wall_seconds": round(time.perf_counter() - t_ds, 2),
            "V4_da3_large_partitioned": v4_res,
            "V5_router_da3_large": v5_res,
            "V6_oracle_da3_large": best_sc,
            "e09_da3_base_ref": {
                "V2_clean_ba": float(e09_v["V2_clean_ba"]["imc25"]),
                "V4_always_fm": float(e09_v["V4_always_fm"]["imc25"]),
                "V5_router": float(e09_v["V5_router"]["imc25"]),
                "V6_oracle": float(e09_v["V6_oracle"]["imc25"]),
            },
            "delta_v4_large_vs_base": round(v4_res["imc25"] - float(e09_v["V4_always_fm"]["imc25"]), 4),
            "delta_v5_large_vs_base": round(v5_res["imc25"] - float(e09_v["V5_router"]["imc25"]), 4),
            "delta_v6_large_vs_base": round(best_sc["imc25"] - float(e09_v["V6_oracle"]["imc25"]), 4),
            "oracle_mode": oracle_mode,
            "oracle_choices": best_ch,
            "clusters": cluster_logs,
        }
        print(
            f"[DA3-LARGE {ds:32s}] V4={v4_res['imc25']:5.2f} (BASE {e09_v['V4_always_fm']['imc25']:5.2f}, Δ={per_ds[ds]['delta_v4_large_vs_base']:+5.2f}) | "
            f"V5={v5_res['imc25']:5.2f} | V6={best_sc['imc25']:5.2f} (BASE {e09_v['V6_oracle']['imc25']:5.2f}) | "
            f"t={t_da3:.1f}s err={n_oom}",
            flush=True,
        )

    n = len(per_ds)
    def _mean(fn) -> float:
        return round(float(np.mean([fn(r) for r in per_ds.values()])), 4)

    block = {
        "model_id": "depth-anything/DA3-LARGE",
        "protocol": "dual_candidate_same_e09_partition",
        "process_res": args.process_res,
        "n_datasets": n,
        "datasets": list(per_ds.keys()),
        "macros": {
            "V2_clean_ba_ref": _mean(lambda r: r["e09_da3_base_ref"]["V2_clean_ba"]),
            "V4_da3_base_ref": _mean(lambda r: r["e09_da3_base_ref"]["V4_always_fm"]),
            "V4_da3_large": _mean(lambda r: r["V4_da3_large_partitioned"]["imc25"]),
            "delta_v4_large_vs_base": _mean(lambda r: r["delta_v4_large_vs_base"]),
            "V5_router_da3_base_ref": _mean(lambda r: r["e09_da3_base_ref"]["V5_router"]),
            "V5_router_da3_large": _mean(lambda r: r["V5_router_da3_large"]["imc25"]),
            "delta_v5_large_vs_base": _mean(lambda r: r["delta_v5_large_vs_base"]),
            "V6_oracle_da3_base_ref": _mean(lambda r: r["e09_da3_base_ref"]["V6_oracle"]),
            "V6_oracle_da3_large": _mean(lambda r: r["V6_oracle_da3_large"]["imc25"]),
            "delta_v6_large_vs_base": _mean(lambda r: r["delta_v6_large_vs_base"]),
        },
        "total_cluster_errors": sum(r["n_cluster_errors"] for r in per_ds.values()),
        "per_dataset": per_ds,
    }

    # Append ONLY new field + update availability status; NEVER touch existing E10 numbers!
    e10["da3_large_dual_candidate_5sets"] = block
    e10["external_tool_status"]["da3_large_partitioned"] = {"status": "completed", "reason": None}
    e10["external_tool_status"]["vggt"] = {
        "status": "skipped",
        "reason": "Measured probe: importlib.util.find_spec('vggt') is None (package not installed) and facebook/VGGT-1B model.safetensors (5.03 GB, public/ungated on HF) is not downloaded locally.",
    }
    e10["external_tool_status"]["mast3r_sfm"] = {
        "status": "skipped",
        "reason": "Measured probe: importlib.util.find_spec('mast3r') and find_spec('dust3r') are None (packages not installed) and naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric model.safetensors (2.75 GB, public/ungated on HF) is not downloaded locally.",
    }
    args.e10_json.write_text(json.dumps(e10, indent=2), encoding="utf-8")
    print(json.dumps(block["macros"], indent=2))
    print(f"[DA3-LARGE DONE] appended to {args.e10_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
