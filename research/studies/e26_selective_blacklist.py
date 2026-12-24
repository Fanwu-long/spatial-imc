"""E26 — Pre-registered selective fold-supporting cross-cut blacklisting (<90 deg geometric midpoint).

Across every flagged 180-degree folded sub-model, deletes ONLY cross-cut edges whose two-view
Essential matrix agrees with the folded BA pose (``ang(BA, E) < 90.0 deg``), while preserving
fold-opposing true geometric bridges (``ang(BA, E) >= 90.0 deg``). Evaluated across all 21 real
multi-scene collections (13 IMC25 + 3 ETH3D OOD + 5 E24 external = 2,703 images).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from spatial_imc.config import get_settings
from spatial_imc.diagnostics.fold import (
    detect_fold_for_model,
    exact_sign_test_two_sided,
    repair_fold_blacklist_supporting,
)
from research.studies.e25_fold_bridge import _load_models_as_clusters, _score_clusters_imc25

REPO = Path(__file__).resolve().parents[2]


def _sign_summary(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
    diffs = [float(a) - float(b) for a, b in zip(a_vals, b_vals)]
    n_imp = sum(1 for d in diffs if d > 1e-6)
    n_hurt = sum(1 for d in diffs if d < -1e-6)
    n_tied = len(diffs) - n_imp - n_hurt
    return {
        "n_collections": len(diffs),
        "a_macro": round(float(np.mean(a_vals)), 4),
        "b_macro": round(float(np.mean(b_vals)), 4),
        "delta_mean": round(float(np.mean(diffs)), 4),
        "n_improved": n_imp,
        "n_hurt": n_hurt,
        "n_tied": n_tied,
        "exact_sign_test_p_two_sided": round(float(exact_sign_test_two_sided(n_imp, n_hurt)), 6),
    }


def _parse_edge_angles(raw_map: dict[str, float]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for k, v in raw_map.items():
        if "||" in k:
            a, b = k.split("||", 1)
            out[(a, b) if a < b else (b, a)] = float(v)
    return out


def main() -> int:
    import pandas as pd

    settings = get_settings()
    ap = argparse.ArgumentParser(description="E26: Selective fold-supporting cross-cut blacklisting (<90 deg) across 21 sets.")
    ap.add_argument("--raw-dir", type=Path, default=settings.resolved_raw_dir())
    ap.add_argument("--e09-dir", type=Path, default=settings.resolved_e09_root())
    ap.add_argument("--e21-dir", type=Path, default=settings.resolved_e21_root())
    ap.add_argument("--work-dir", type=Path, default=settings.runs_root / "e26_selective_repair")
    ap.add_argument("--metric-dir", type=Path, default=settings.resolved_metric_dir())
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks" / "routing_study" / "e26_selective_blacklist.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    prereg = json.loads((REPO / "experiments" / "E26_selective_fold_blacklist.json").read_text(encoding="utf-8"))
    preserve_min = float(prereg["frozen_parameters"]["preserve_opposing_min_deg"])

    e23 = json.loads((REPO / "benchmarks" / "routing_study" / "e23_collapse_and_fold_guard.json").read_text(encoding="utf-8"))
    e24 = json.loads((REPO / "benchmarks" / "routing_study" / "e24_external_validation.json").read_text(encoding="utf-8"))

    if str(args.metric_dir) not in sys.path:
        sys.path.insert(0, str(args.metric_dir))
    import metric as imc_metric

    gt_imc = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_imc = pd.read_csv(args.raw_dir / "train_thresholds.csv")

    per_imc: dict[str, Any] = {}
    per_eth: dict[str, Any] = {}
    per_e24: dict[str, Any] = {}

    # 1. IMC25 (13)
    for ds, rec in sorted(e23["per_dataset_imc25"].items()):
        v2 = float(rec["v2_clean_ba_imc25"])
        v5 = float(rec["v5_router_imc25"])
        k_all = float(rec["v2_fold_guarded_imc25"])
        sel_val = v2
        sel_coll = v5 if rec.get("collapse_fallback_triggered") else v2
        n_rem, n_pres = 0, 0
        metrics_after = None
        t0 = time.perf_counter()

        if rec.get("fold_detected") and rec.get("flagged_models"):
            db_p = args.e09_dir / ds / "clean_ba" / "database.db"
            img_dir = args.raw_dir / "train" / ds
            cuts: list[tuple[set[str], set[str]]] = []
            edge_ang: dict[tuple[str, str], float] = {}
            for fm in rec["flagged_models"]:
                mdir = args.e09_dir / ds / "clean_ba" / "models" / fm
                fres = detect_fold_for_model(db_p, mdir, seed=args.seed)
                if fres.get("fold_detected"):
                    cuts.append((set(fres["good_images"]), set(fres["folded_images"])))
                    edge_ang.update(_parse_edge_angles(fres.get("edge_ba_vs_e_deg") or {}))
            if cuts:
                rep_models, n_rem, n_pres, _ = repair_fold_blacklist_supporting(
                    db_p,
                    img_dir,
                    args.work_dir / "imc25" / ds,
                    cuts,
                    edge_ang,
                    preserve_opposing_min_deg=preserve_min,
                    num_threads=1,
                    seed=args.seed,
                )
                clusters = _load_models_as_clusters(rep_models)
                metrics_after = _score_clusters_imc25(
                    clusters, ds, gt_imc[gt_imc["dataset"] == ds], th_imc[th_imc["dataset"] == ds], imc_metric
                )
                sel_val = float(metrics_after["imc25"])
                sel_coll = v5 if rec.get("collapse_fallback_triggered") else sel_val

        per_imc[ds] = {
            "n_images": int(rec["n_images"]),
            "fold_detected": bool(rec["fold_detected"]),
            "n_removed_supporting": int(n_rem),
            "n_preserved_opposing_bridges": int(n_pres),
            "v2_clean_ba_imc25": v2,
            "v2_fold_guarded_k_all_imc25": k_all,
            "v2_selective_imc25": round(sel_val, 4),
            "v5_selective_collapse_imc25": round(sel_coll, 4),
            "delta_selective_vs_v2": round(sel_val - v2, 4),
            "delta_selective_vs_k_all": round(sel_val - k_all, 4),
            "metrics_after": metrics_after,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }
        print(
            f"[E26 IMC25 {ds:<32s}] V2={v2:6.2f} K_all={k_all:6.2f} Sel={sel_val:6.2f} "
            f"(rem={n_rem}, kept_bridges={n_pres})",
            flush=True,
        )

    # 2. ETH3D OOD (3)
    for cid, rec in sorted(e23["per_collection_eth3d"].items()):
        v2 = float(rec["v2_clean_ba_imc25"])
        v5 = float(rec["v5_router_imc25"])
        k_all = float(rec["v2_fold_guarded_imc25"])
        sel_val = v2
        sel_coll = v5 if rec.get("collapse_fallback_triggered") else v2
        n_rem, n_pres = 0, 0
        metrics_after = None
        t0 = time.perf_counter()

        if rec.get("fold_detected") and rec.get("flagged_models"):
            col_root = args.e21_dir / "runs" / cid
            db_p = col_root / "v2_clean_ba" / "database.db"
            img_dir = col_root / "dump" / "images"
            gt_df = pd.read_csv(col_root / "dump" / "gt_labels.csv")
            th_df = pd.read_csv(col_root / "dump" / "thresholds.csv")
            cuts = []
            edge_ang = {}
            for fm in rec["flagged_models"]:
                mdir = col_root / "v2_clean_ba" / "models" / fm
                fres = detect_fold_for_model(db_p, mdir, seed=args.seed)
                if fres.get("fold_detected"):
                    cuts.append((set(fres["good_images"]), set(fres["folded_images"])))
                    edge_ang.update(_parse_edge_angles(fres.get("edge_ba_vs_e_deg") or {}))
            if cuts:
                rep_models, n_rem, n_pres, _ = repair_fold_blacklist_supporting(
                    db_p,
                    img_dir,
                    args.work_dir / "eth3d_ood" / cid,
                    cuts,
                    edge_ang,
                    preserve_opposing_min_deg=preserve_min,
                    num_threads=1,
                    seed=args.seed,
                )
                clusters = _load_models_as_clusters(rep_models)
                metrics_after = _score_clusters_imc25(clusters, cid, gt_df, th_df, imc_metric)
                sel_val = float(metrics_after["imc25"])
                sel_coll = v5 if rec.get("collapse_fallback_triggered") else sel_val

        per_eth[cid] = {
            "n_images": int(rec["n_images"]),
            "fold_detected": bool(rec["fold_detected"]),
            "n_removed_supporting": int(n_rem),
            "n_preserved_opposing_bridges": int(n_pres),
            "v2_clean_ba_imc25": v2,
            "v2_fold_guarded_k_all_imc25": k_all,
            "v2_selective_imc25": round(sel_val, 4),
            "v5_selective_collapse_imc25": round(sel_coll, 4),
            "delta_selective_vs_v2": round(sel_val - v2, 4),
            "delta_selective_vs_k_all": round(sel_val - k_all, 4),
            "metrics_after": metrics_after,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }
        print(
            f"[E26 ETH3D {cid:<32s}] V2={v2:6.2f} K_all={k_all:6.2f} Sel={sel_val:6.2f} "
            f"(rem={n_rem}, kept_bridges={n_pres})",
            flush=True,
        )

    # 3. E24 External (5, 0 folds detected -> unchanged)
    for cid, rec in sorted(e24["per_collection"].items()):
        v2 = float(rec["variants"]["V2_clean_ba"]["imc25"])
        k_all = float(rec["variants"]["V2_fold_guarded_ba"]["imc25"])
        sel_coll = float(rec["variants"]["V5_fold_guarded_collapse"]["imc25"])
        per_e24[cid] = {
            "n_images": int(rec["dump_stats"]["total_images"]),
            "fold_detected": False,
            "n_removed_supporting": 0,
            "n_preserved_opposing_bridges": 0,
            "v2_clean_ba_imc25": v2,
            "v2_fold_guarded_k_all_imc25": k_all,
            "v2_selective_imc25": k_all,
            "v5_selective_collapse_imc25": sel_coll,
            "delta_selective_vs_v2": 0.0,
            "delta_selective_vs_k_all": 0.0,
            "metrics_after": None,
        }
        print(f"[E26 E24   {cid:<32s}] V2={v2:6.2f} K_all={k_all:6.2f} Sel={k_all:6.2f}", flush=True)

    def _agg(bucket: dict[str, Any]) -> dict[str, Any]:
        vals = list(bucket.values())
        v2s = [r["v2_clean_ba_imc25"] for r in vals]
        kalls = [r["v2_fold_guarded_k_all_imc25"] for r in vals]
        sels = [r["v2_selective_imc25"] for r in vals]
        scolls = [r["v5_selective_collapse_imc25"] for r in vals]
        return {
            "n_collections": len(vals),
            "n_images": sum(r["n_images"] for r in vals),
            "macros": {
                "V2_clean_ba": round(float(np.mean(v2s)), 4),
                "V2_fold_guarded_k_all": round(float(np.mean(kalls)), 4),
                "V2_selective": round(float(np.mean(sels)), 4),
                "V5_selective_collapse": round(float(np.mean(scolls)), 4),
            },
            "sign_test_selective_vs_v2": _sign_summary(sels, v2s),
            "sign_test_selective_vs_k_all": _sign_summary(sels, kalls),
            "sign_test_selective_collapse_vs_v2": _sign_summary(scolls, v2s),
        }

    sum_imc = _agg(per_imc)
    sum_eth = _agg(per_eth)
    sum_e24 = _agg(per_e24)
    sum_all = _agg({**per_imc, **per_eth, **per_e24})

    rel_d = float(per_eth["eth3d_doppelganger_relief"]["delta_selective_vs_v2"])
    eth_d = float(sum_eth["sign_test_selective_vs_v2"]["delta_mean"])
    imc_m = float(sum_imc["macros"]["V2_selective"])
    all_hurt = int(sum_all["sign_test_selective_vs_v2"]["n_hurt"])

    gate_eval = [
        {"metric": "relief_selective_delta_vs_v2", "op": ">", "target": 0.0, "actual": rel_d, "passed": rel_d > 0.0},
        {"metric": "eth3d_3set_selective_delta_vs_v2", "op": ">", "target": 0.0, "actual": eth_d, "passed": eth_d > 0.0},
        {"metric": "imc25_13set_selective_macro", "op": ">=", "target": 60.40, "actual": imc_m, "passed": imc_m >= 60.40},
        {"metric": "all_21_selective_vs_v2_n_hurt", "op": "==", "target": 0, "actual": all_hurt, "passed": all_hurt == 0},
    ]

    payload = {
        "schema_version": "1.0",
        "experiment_id": "E26_selective_fold_blacklist",
        "preregistration_file": "experiments/E26_selective_fold_blacklist.json",
        "preserve_opposing_min_deg": preserve_min,
        "summary_imc25_13": sum_imc,
        "summary_eth3d_3": sum_eth,
        "summary_e24_5": sum_e24,
        "summary_all_21": sum_all,
        "preregistered_gate_evaluation": gate_eval,
        "verdict": "accepted" if all(g["passed"] for g in gate_eval) else "rejected",
        "per_dataset_imc25": per_imc,
        "per_collection_eth3d": per_eth,
        "per_collection_e24": per_e24,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[E26 DONE] verdict={payload['verdict']} -> {args.out}")
    print("  IMC25 (13):", sum_imc["macros"])
    print("  ETH3D ( 3):", sum_eth["macros"], "| relief delta:", rel_d)
    print("  All 21    :", sum_all["macros"], "| sign sel vs V2:", sum_all["sign_test_selective_vs_v2"])
    print("  Gates     :", gate_eval)
    return 0


__all__ = ["main"]
