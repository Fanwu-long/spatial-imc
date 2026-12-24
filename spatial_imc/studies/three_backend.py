"""E13 — Cross-paradigm positive contributions, 3-backend oracle, and edge-threshold ablation.

Reads existing benchmark JSONs read-only (``e09_routing_study.json``,
``e10_external_baselines.json``, ``e12_joint_candidate.json``, ``e08b_gsplat_showcase.json``)
and writes ``benchmarks/routing_study/e13_three_backend_and_wins.json``.

With ``--ablate-threshold``, also runs deterministic (``num_threads=1``, ``seed=42``)
COLMAP incremental BA on cached ALIKED+LightGlue SQLite databases at lower pruning
thresholds (default ``0.30,0.35`` vs. shipped ``0.45``) for the three over-pruned
collections (``amy_gardens``, ``imc2024_lizard_pond``, ``imc2023_haiper``) plus the
high-drop positive control (``fbk_vineyard``) to test the pruning threshold trade-off
directly on the official IMC25 metric.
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

DEFAULT_E09 = REPO / "benchmarks" / "routing_study" / "e09_routing_study.json"
DEFAULT_E10 = REPO / "benchmarks" / "routing_study" / "e10_external_baselines.json"
DEFAULT_E12 = REPO / "benchmarks" / "routing_study" / "e12_joint_candidate.json"
DEFAULT_E08B = REPO / "benchmarks" / "routing_study" / "e08b_gsplat_showcase.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e13_three_backend_and_wins.json"

DEFAULT_ABLATION_DATASETS = (
    "amy_gardens",
    "imc2024_lizard_pond",
    "imc2023_haiper",
    "fbk_vineyard",
)
DEFAULT_THRESHOLDS = (0.30, 0.35)


def _paired_bootstrap_ci(
    diffs: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot = [float(np.mean(diffs[rng.integers(0, n, size=n)])) for _ in range(n_resamples)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return round(float(np.mean(diffs)), 4), [round(float(lo), 4), round(float(hi), 4)]


def _win_tie_loss(diffs: np.ndarray, names: list[str], tol: float = 1e-6) -> dict[str, Any]:
    wins = int(np.sum(diffs > tol))
    losses = int(np.sum(diffs < -tol))
    ties = len(diffs) - wins - losses
    i_max = int(np.argmax(diffs))
    i_min = int(np.argmin(diffs))
    return {
        "n_improved": wins,
        "n_tied": ties,
        "n_hurt": losses,
        "max_gain": {"dataset": names[i_max], "delta": round(float(diffs[i_max]), 4)},
        "max_loss": {"dataset": names[i_min], "delta": round(float(diffs[i_min]), 4)},
    }


def _contrast_entry(
    label: str,
    a: np.ndarray,
    b: np.ndarray,
    names: list[str],
    *,
    n_resamples: int,
    seed: int,
    note: str,
) -> dict[str, Any]:
    diffs = a - b
    mean_d, ci = _paired_bootstrap_ci(diffs, n_resamples=n_resamples, seed=seed)
    entry: dict[str, Any] = {
        "label": label,
        "a_macro": round(float(np.mean(a)), 4),
        "b_macro": round(float(np.mean(b)), 4),
        "delta_mean": mean_d,
        "delta_ci95": ci,
        "ratio": round(float(np.mean(a) / np.mean(b)), 2) if float(np.mean(b)) > 0 else None,
        "note": note,
    }
    entry.update(_win_tie_loss(diffs, names))
    return entry


def compute_three_backend_and_wins(
    e09: dict[str, Any],
    e10: dict[str, Any],
    e12: dict[str, Any],
    e08b: dict[str, Any] | None,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    per9 = e09["per_dataset"]
    per10 = e10["per_dataset"]
    dss = sorted(per9.keys())

    v0 = np.asarray([float(per9[d]["variants"]["V0_colmap_sift"]["imc25"]) for d in dss], dtype=np.float64)
    v1 = np.asarray([float(per9[d]["variants"]["V1_unpruned_ba"]["imc25"]) for d in dss], dtype=np.float64)
    v2 = np.asarray([float(per9[d]["variants"]["V2_clean_ba"]["imc25"]) for d in dss], dtype=np.float64)
    v3 = np.asarray([float(per9[d]["variants"]["V3_naive_da3"]["imc25"]) for d in dss], dtype=np.float64)
    v4 = np.asarray([float(per9[d]["variants"]["V4_always_fm"]["imc25"]) for d in dss], dtype=np.float64)
    v4b = np.asarray([float(per9[d]["variants"]["V4b_always_ba_partitioned"]["imc25"]) for d in dss], dtype=np.float64)
    v5 = np.asarray([float(per9[d]["variants"]["V5_router"]["imc25"]) for d in dss], dtype=np.float64)
    v6 = np.asarray([float(per9[d]["variants"]["V6_oracle"]["imc25"]) for d in dss], dtype=np.float64)

    da3_ck = np.asarray(
        [float(per10[d]["da3_chunked_unpartitioned"]["imc25"] or 0.0) for d in dss], dtype=np.float64
    )
    da3_pc = np.asarray(
        [float(per10[d]["da3_pad_chunked_partitioned"]["imc25"] or 0.0) for d in dss], dtype=np.float64
    )
    gl_un = np.asarray([float(per10[d]["glomap_unpruned"]["imc25"] or 0.0) for d in dss], dtype=np.float64)
    gl_cl = np.asarray([float(per10[d]["glomap_clean"]["imc25"] or 0.0) for d in dss], dtype=np.float64)
    gl_pt = np.asarray([float(per10[d]["glomap_partitioned_clean"]["imc25"] or 0.0) for d in dss], dtype=np.float64)

    j2 = np.maximum(v2, v6)
    j3 = np.maximum.reduce([v2, gl_pt, v6])

    per_ds_3b: dict[str, dict[str, Any]] = {}
    winner_counts: dict[str, int] = {"V2_clean_ba": 0, "glomap_partitioned_clean": 0, "V6_oracle_da3": 0}
    non_ba_winners: dict[str, dict[str, Any]] = {}
    for i, d in enumerate(dss):
        best3 = float(j3[i])
        if abs(gl_pt[i] - best3) < 1e-9 and gl_pt[i] > v2[i] + 1e-9 and gl_pt[i] > v6[i] + 1e-9:
            win = "glomap_partitioned_clean"
        elif abs(v6[i] - best3) < 1e-9 and v6[i] > v2[i] + 1e-9:
            win = "V6_oracle_da3"
        else:
            win = "V2_clean_ba"
        winner_counts[win] += 1
        if win != "V2_clean_ba":
            non_ba_winners[d] = {
                "winner": win,
                "winner_imc25": round(best3, 4),
                "v2_clean_ba": round(float(v2[i]), 4),
                "delta_vs_v2": round(float(best3 - v2[i]), 4),
            }
        per_ds_3b[d] = {
            "V2_clean_ba": round(float(v2[i]), 4),
            "glomap_partitioned_clean": round(float(gl_pt[i]), 4),
            "V6_oracle": round(float(v6[i]), 4),
            "oracle_2backend": round(float(j2[i]), 4),
            "oracle_3backend": round(best3, 4),
            "winner": win,
            "delta_3b_vs_v2": round(float(best3 - v2[i]), 4),
        }

    contrasts = {
        "partition_unlocks_da3_resource_matched": _contrast_entry(
            "Partition + DA3 (V4) vs Resource-matched Chunked DA3 (E10)",
            v4, da3_ck, dss, n_resamples=n_resamples, seed=seed,
            note="Resource-matched comparison (13/13 ok, 0 OOM zeros on either side): isolates partitioning gain from VRAM failures.",
        ),
        "partition_unlocks_da3": _contrast_entry(
            "Partition + DA3 (V4) vs Naive DA3 (V3)",
            v4, v3, dss, n_resamples=n_resamples, seed=seed,
            note="End-to-end feasibility incl. 7 resource-failure zeros (5 OOM-skipped + 2 host MemoryError in V3).",
        ),
        "chunking_unlocks_da3_unpart": _contrast_entry(
            "Chunked DA3 (E10) vs Naive DA3 (V3)",
            da3_ck, v3, dss, n_resamples=n_resamples, seed=seed,
            note="End-to-end feasibility incl. 7 resource-failure zeros: sliding-window (<=64w, >=8 overlap) + Umeyama Sim(3) runs 13/13 with 0 OOMs.",
        ),
        "partition_unlocks_glomap": _contrast_entry(
            "Partitioned GLOMAP 1.2.0 vs 1-comp Clean GLOMAP",
            gl_pt, gl_cl, dss, n_resamples=n_resamples, seed=seed,
            note="Same E09 partition applied directly to an independent global SfM backend.",
        ),
        "pruning_lifts_glomap": _contrast_entry(
            "Clean GLOMAP 1.2.0 vs Unpruned GLOMAP 1.2.0",
            gl_cl, gl_un, dss, n_resamples=n_resamples, seed=seed,
            note="Monotone 5-D pruner transfers zero-shot to global SfM without retuning.",
        ),
        "pruning_lifts_colmap_ba": _contrast_entry(
            "Clean BA (V2) vs Unpruned ALIKED+LG BA (V1)",
            v2, v1, dss, n_resamples=n_resamples, seed=seed,
            note="Large gains on cross-scene-heavy sets; losses concentrated on high-drop sparse sets.",
        ),
        "aliked_clean_vs_sift": _contrast_entry(
            "Clean BA (V2) vs legacy COLMAP SIFT (V0)",
            v2, v0, dss, n_resamples=n_resamples, seed=seed,
            note="End-to-end gain of learned matching + monotone pruning over legacy SIFT reference.",
        ),
        "router_fallback_vs_v4b": _contrast_entry(
            "Router (V5) vs Partition + BA (V4b)",
            v5, v4b, dss, n_resamples=n_resamples, seed=seed,
            note="Gain comes 100% from stairs (1.10 -> 10.89); fallback when BA collapses.",
        ),
        "da3_pad_chunked_vs_v4": _contrast_entry(
            "DA3 pad-chunked (E10) vs DA3 crop (V4)",
            da3_pc, v4, dss, n_resamples=n_resamples, seed=seed,
            note="Padding alone does not lift DA3 above crop baseline (-2.01 macro).",
        ),
        "oracle_3backend_vs_clean_ba": _contrast_entry(
            "3-backend oracle max(V2, GL_part, V6) vs Clean BA (V2)",
            j3, v2, dss, n_resamples=n_resamples, seed=seed,
            note="Cross-paradigm headroom with current partition: church->GLOMAP, stairs->DA3.",
        ),
        "oracle_3backend_vs_2backend": _contrast_entry(
            "3-backend oracle vs 2-backend oracle (E12)",
            j3, j2, dss, n_resamples=n_resamples, seed=seed,
            note="Adding partitioned GLOMAP 1.2.0 raises ceiling purely via church (57.87->60.70).",
        ),
    }

    # Runtime speedups on collections where both unpruned and clean BA timings were freshly measured (> 0).
    # Extreme solver-stall anomalies (>100x) are moved into excluded_anomaly so they are not cited as typical speedups.
    ba_speedups: dict[str, dict[str, Any]] = {}
    ba_speedup_anomalies: dict[str, dict[str, Any]] = {}
    for d in dss:
        t = per9[d].get("timings", {})
        tu = float(t.get("unpruned_ba_s", 0.0) or 0.0)
        tc = float(t.get("clean_ba_s", 0.0) or 0.0)
        if tu > 0.0 and tc > 0.0:
            ratio = round(tu / tc, 2)
            row = {
                "unpruned_ba_s": round(tu, 2),
                "clean_ba_s": round(tc, 2),
                "speedup_x": ratio,
                "saved_s": round(tu - tc, 2),
            }
            if d == "imc2024_dioscuri_baalshamin" or ratio > 100.0:
                row["reason"] = "Extreme unpruned BA solver stall anomaly (excluded from typical runtime speedups; do not cite in README)."
                ba_speedup_anomalies[d] = row
            else:
                ba_speedups[d] = row

    e08b_v2_summary: dict[str, Any] | None = None
    if e08b and isinstance(e08b.get("v2_protocol"), dict):
        v2p = e08b["v2_protocol"]
        clean_ssim = float(v2p.get("mean_clean_ssim", 0.0))
        naive_ssim = float(v2p.get("mean_naive_ssim", 0.0))
        e08b_v2_summary = {
            "iters": v2p.get("iterations"),
            "n_test_views": v2p.get("num_test_views_requested"),
            "n_scenes": v2p.get("n_scenes"),
            "mean_clean_psnr": v2p.get("mean_clean_psnr_db"),
            "mean_naive_psnr": v2p.get("mean_naive_psnr_db"),
            "mean_delta_psnr": v2p.get("mean_psnr_delta_db"),
            "mean_clean_ssim": clean_ssim,
            "mean_naive_ssim": naive_ssim,
            "mean_delta_ssim": round(clean_ssim - naive_ssim, 4),
            "n_positive_scenes": sum(
                1 for r in v2p.get("scenes", {}).values() if float(r.get("psnr_delta_db", 0.0)) > 0.0
            ),
        }

    return {
        "schema_version": "1.0",
        "experiment_id": "E13_three_backend_and_wins",
        "n_datasets": len(dss),
        "n_images": int(e09["n_images"]),
        "bootstrap": {"n_resamples": n_resamples, "seed": seed},
        "source_artifacts": {
            "e09": "benchmarks/routing_study/e09_routing_study.json",
            "e10": "benchmarks/routing_study/e10_external_baselines.json",
            "e12": "benchmarks/routing_study/e12_joint_candidate.json",
            "e08b": "benchmarks/routing_study/e08b_gsplat_showcase.json",
        },
        "macros": {
            "V0_colmap_sift": round(float(np.mean(v0)), 4),
            "V1_unpruned_ba": round(float(np.mean(v1)), 4),
            "V2_clean_ba": round(float(np.mean(v2)), 4),
            "V3_naive_da3": round(float(np.mean(v3)), 4),
            "da3_chunked_unpartitioned": round(float(np.mean(da3_ck)), 4),
            "da3_pad_chunked_partitioned": round(float(np.mean(da3_pc)), 4),
            "V4_always_fm": round(float(np.mean(v4)), 4),
            "glomap_unpruned": round(float(np.mean(gl_un)), 4),
            "glomap_clean": round(float(np.mean(gl_cl)), 4),
            "glomap_partitioned_clean": round(float(np.mean(gl_pt)), 4),
            "V4b_always_ba_partitioned": round(float(np.mean(v4b)), 4),
            "V5_router": round(float(np.mean(v5)), 4),
            "V6_oracle": round(float(np.mean(v6)), 4),
            "oracle_2backend_e12": round(float(e12["joint_oracle_macro_imc25"]), 4),
            "oracle_3backend": round(float(np.mean(j3)), 4),
        },
        "three_backend_oracle": {
            "macro_imc25": round(float(np.mean(j3)), 4),
            "delta_vs_clean_ba": round(float(np.mean(j3 - v2)), 4),
            "delta_vs_e12_2backend": round(float(np.mean(j3 - j2)), 4),
            "winner_counts": winner_counts,
            "non_ba_winners": non_ba_winners,
            "per_dataset": per_ds_3b,
        },
        "positive_contributions": contrasts,
        "runtime_speedups_measured": ba_speedups,
        "excluded_anomaly": ba_speedup_anomalies,
        "downstream_3dgs_v2": e08b_v2_summary,
    }


def _load_imc_metric(metric_dir: Path) -> Any:
    metric_py = metric_dir / "metric.py"
    if not metric_py.is_file():
        raise FileNotFoundError(f"Missing official IMC25 metric.py at {metric_py}")
    spec = importlib.util.spec_from_file_location("imc25_metric", metric_py)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_threshold_ablation(
    e09: dict[str, Any],
    *,
    datasets: list[str],
    thresholds: list[float],
    e09_runs_dir: Path,
    cluster_runs_dir: Path,
    raw_dir: Path,
    metric_dir: Path,
    work_dir: Path,
    ba_threads: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    import pandas as pd

    from scripts.run_routing_study import Scorer, ba_preds, load_edges
    from spatial_imc.foundation.orchestrator import extract_ba_poses_with_model_counts
    from spatial_imc.graph_ml.edge_pruner import MatchGraphEdgePruner, build_edge_feature_matrix
    from spatial_imc.reconstruction.cluster_benchmark import run_pruned_sfm_from_db

    imc_metric = _load_imc_metric(metric_dir)
    gt_all = pd.read_csv(raw_dir / "train_labels.csv")
    th_all = pd.read_csv(raw_dir / "train_thresholds.csv")
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")

    work_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "protocol": {
            "ba_threads": ba_threads,
            "seed": seed,
            "default_threshold": 0.45,
            "tested_thresholds": thresholds,
            "min_node_degree": 3,
            "min_rescue_prob": 0.20,
            "note": (
                "Re-runs deterministic single-thread COLMAP BA from cached unpruned "
                "ALIKED+LightGlue SQLite databases using the shipped monotone 5-D pruner."
            ),
        },
        "datasets": {},
    }

    for ds in datasets:
        db_cand1 = e09_runs_dir / ds / "unpruned_ba" / "database.db"
        db_cand2 = cluster_runs_dir / ds / "aliked_lightglue" / "database.db"
        db = db_cand1 if db_cand1.is_file() else db_cand2
        if not db.is_file():
            out["datasets"][ds] = {"status": "skipped", "reason": f"missing DB ({db_cand1} / {db_cand2})"}
            continue
        img_dir = raw_dir / "train" / ds
        gt_ds = gt_all[gt_all["dataset"] == ds].copy()
        th_ds = th_all[th_all["dataset"] == ds].copy()
        all_names = list(gt_ds["image"])
        names, obs = load_edges(ds, db)
        X = build_edge_feature_matrix(obs)
        probs = pruner.predict_proba(X)

        ref = e09["per_dataset"][ds]
        v1_ref = float(ref["variants"]["V1_unpruned_ba"]["imc25"])
        v2_ref = float(ref["variants"]["V2_clean_ba"]["imc25"])
        edges_total = int(ref["edges_total"])
        drops_045 = int(ref["edges_dropped"])

        ds_res: dict[str, Any] = {
            "n_images": int(ref["n_images"]),
            "edges_total": edges_total,
            "v1_unpruned_imc25": v1_ref,
            "v2_t045_imc25": v2_ref,
            "v2_t045_dropped": drops_045,
            "v2_t045_drop_pct": round(100.0 * drops_045 / max(1, edges_total), 2),
            "runs": {},
        }

        for th in thresholds:
            tag = f"t{int(round(th * 100)):03d}"
            run_dir = work_dir / ds / tag
            cache_json = run_dir / "metric.json"
            if cache_json.is_file():
                ds_res["runs"][f"{th:.2f}"] = json.loads(cache_json.read_text(encoding="utf-8"))
                print(f"[E13 cache] {ds} thr={th:.2f}: {ds_res['runs'][f'{th:.2f}']['imc25']}", flush=True)
                continue

            keep = pruner.keep_mask_connectivity_safe(
                obs, X, threshold=float(th), min_node_degree=3, min_rescue_prob=0.20
            )
            drops: set[tuple[str, str]] = set()
            for o, _p, k in zip(obs, probs, keep):
                if not k:
                    key = (o.image0, o.image1) if o.image0 < o.image1 else (o.image1, o.image0)
                    drops.add(key)

            print(f"[E13 run] {ds} thr={th:.2f} drop={len(drops)}/{edges_total} ({100*len(drops)/max(1,edges_total):.1f}%)", flush=True)
            t0 = time.perf_counter()
            models_dir, ba_s = run_pruned_sfm_from_db(
                db, img_dir, names, run_dir / "ba", drop_pairs=drops, num_threads=ba_threads, seed=seed
            )
            wall_s = round(time.perf_counter() - t0, 2)
            poses, mids, _, _ = extract_ba_poses_with_model_counts(models_dir)
            scorer = Scorer(imc_metric, ds, gt_ds, th_ds, run_dir / "_eval")
            sc = scorer(ba_preds(poses, mids, all_names))
            rec = {
                "threshold": round(float(th), 2),
                "edges_dropped": len(drops),
                "drop_pct": round(100.0 * len(drops) / max(1, edges_total), 2),
                "imc25": sc["imc25"],
                "maa": sc["maa"],
                "clusterness": sc["clusterness"],
                "delta_vs_v2_t045": round(float(sc["imc25"] - v2_ref), 4),
                "delta_vs_v1_unpruned": round(float(sc["imc25"] - v1_ref), 4),
                "n_registered_images": len(poses),
                "ba_wall_s": round(float(ba_s), 2),
                "total_wall_s": wall_s,
            }
            run_dir.mkdir(parents=True, exist_ok=True)
            cache_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            # Remove cloned DB & models to keep scratch lean once scored
            shutil.rmtree(run_dir / "ba", ignore_errors=True)
            shutil.rmtree(run_dir / "_eval", ignore_errors=True)
            ds_res["runs"][f"{th:.2f}"] = rec
            print(
                f"  -> {ds} thr={th:.2f}: IMC25={rec['imc25']:.2f} "
                f"(vs t=0.45: {rec['delta_vs_v2_t045']:+.2f}, vs V1: {rec['delta_vs_v1_unpruned']:+.2f}, "
                f"reg={rec['n_registered_images']}/{ref['n_images']}, {rec['ba_wall_s']:.1f}s)",
                flush=True,
            )

        out["datasets"][ds] = ds_res

    # Compact summary: does lowering global threshold rescue over-pruned sets without hurting fbk_vineyard?
    summary: dict[str, dict[str, Any]] = {}
    for th in thresholds:
        key = f"{th:.2f}"
        frag_deltas = []
        for ds in ("amy_gardens", "imc2024_lizard_pond", "imc2023_haiper"):
            r = out["datasets"].get(ds, {}).get("runs", {}).get(key)
            if r:
                frag_deltas.append(float(r["delta_vs_v2_t045"]))
        fbk = out["datasets"].get("fbk_vineyard", {}).get("runs", {}).get(key)
        summary[key] = {
            "overpruned_3set_mean_delta_vs_t045": round(float(np.mean(frag_deltas)), 4) if frag_deltas else None,
            "fbk_vineyard_delta_vs_t045": fbk["delta_vs_v2_t045"] if fbk else None,
            "fbk_vineyard_imc25": fbk["imc25"] if fbk else None,
        }
    out["tradeoff_summary"] = summary
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--e09-json", type=Path, default=DEFAULT_E09)
    ap.add_argument("--e10-json", type=Path, default=DEFAULT_E10)
    ap.add_argument("--e12-json", type=Path, default=DEFAULT_E12)
    ap.add_argument("--e08b-json", type=Path, default=DEFAULT_E08B)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ablate-threshold", action="store_true", help="Run deterministic BA threshold ablation.")
    ap.add_argument("--datasets", nargs="*", default=list(DEFAULT_ABLATION_DATASETS))
    ap.add_argument("--thresholds", nargs="*", type=float, default=list(DEFAULT_THRESHOLDS))
    ap.add_argument("--e09-runs-dir", type=Path, default=get_settings().resolved_e09_root())
    ap.add_argument("--cluster-runs-dir", type=Path, default=get_settings().resolved_cluster_runs_dir())
    ap.add_argument("--raw-dir", type=Path, default=get_settings().resolved_raw_dir())
    ap.add_argument("--metric-dir", type=Path, default=Path(os.environ.get("IMC_METRIC_DIR", "")))
    ap.add_argument("--work-dir", type=Path, default=get_settings().runs_root / "e13_thresh")
    args = ap.parse_args()

    e09 = json.loads(args.e09_json.read_text(encoding="utf-8"))
    e10 = json.loads(args.e10_json.read_text(encoding="utf-8"))
    e12 = json.loads(args.e12_json.read_text(encoding="utf-8"))
    e08b = json.loads(args.e08b_json.read_text(encoding="utf-8")) if args.e08b_json.is_file() else None

    res = compute_three_backend_and_wins(e09, e10, e12, e08b, n_resamples=args.n_resamples, seed=args.seed)

    if args.ablate_threshold:
        res["threshold_ablation"] = run_threshold_ablation(
            e09,
            datasets=list(args.datasets),
            thresholds=list(args.thresholds),
            e09_runs_dir=args.e09_runs_dir,
            cluster_runs_dir=args.cluster_runs_dir,
            raw_dir=args.raw_dir,
            metric_dir=args.metric_dir,
            work_dir=args.work_dir,
        )
    elif args.out.is_file():
        # Preserve an existing threshold_ablation block when refreshing summary read-only
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        if "threshold_ablation" in prev:
            res["threshold_ablation"] = prev["threshold_ablation"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(json.dumps({
        "macros": res["macros"],
        "three_backend_oracle": {
            "macro_imc25": res["three_backend_oracle"]["macro_imc25"],
            "delta_vs_clean_ba": res["three_backend_oracle"]["delta_vs_clean_ba"],
            "winner_counts": res["three_backend_oracle"]["winner_counts"],
            "non_ba_winners": res["three_backend_oracle"]["non_ba_winners"],
        },
        "positive_contributions": {
            k: {
                "delta_mean": v["delta_mean"],
                "delta_ci95": v["delta_ci95"],
                "n_improved": v["n_improved"],
                "n_hurt": v["n_hurt"],
            }
            for k, v in res["positive_contributions"].items()
        },
        "tradeoff_summary": res.get("threshold_ablation", {}).get("tradeoff_summary"),
    }, indent=2))
    print(f"[E13 DONE] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
