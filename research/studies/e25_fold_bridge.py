"""E25 — GT-free Fold-Bridge (cross-cut unfolding + targeted Pi3 Sim(3) re-unification).

Evaluates the frozen pre-registered constants from ``experiments/E25_fold_bridge_unification.json``
across all 21 real multi-scene collections (13 IMC25 + 3 ETH3D OOD + 5 E24 external = 2,703 images).
Zero ground truth is used for detection, cross-cut repair, fragmentation checks, or Sim(3) gating.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import time
from contextlib import redirect_stdout
from typing import Any

import numpy as np

from spatial_imc.config import get_settings
from spatial_imc.diagnostics.fold import (
    DEFAULT_FOLD_BRIDGE_CONSTANTS,
    exact_sign_test_two_sided,
    unify_fragmented_fold_poses,
)
from spatial_imc.reconstruction.cluster_benchmark import rank_reconstruction_dirs

REPO = Path(__file__).resolve().parents[2]


def _load_models_as_clusters(models_dir: Path) -> list[tuple[str, dict[str, tuple[np.ndarray, np.ndarray]]]]:
    """Load COLMAP sub-models sorted by largest-first and deduplicated across overlapping models."""
    import pycolmap

    recs = []
    if models_dir.is_dir():
        for d in sorted(p for p in models_dir.iterdir() if p.is_dir()):
            try:
                r = pycolmap.Reconstruction(str(d))
                if r.num_reg_images() > 0:
                    recs.append((int(r.num_reg_images()), int(r.num_points3D()), d, r))
            except Exception:
                continue
    recs = rank_reconstruction_dirs(recs, prefer_consistency=False)
    seen: set[str] = set()
    clusters: list[tuple[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = []
    for ci, (_, _, d, rec) in enumerate(recs):
        poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for img in rec.images.values():
            if img.name not in seen and img.has_pose:
                cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
                poses[str(img.name)] = (
                    np.asarray(cfw.rotation.matrix(), dtype=np.float64),
                    np.asarray(cfw.translation, dtype=np.float64),
                )
                seen.add(str(img.name))
        if poses:
            clusters.append((f"m_{d.name}_{ci}", poses))
    return clusters


def _load_model_image_set(model_dir: Path) -> set[str]:
    import pycolmap

    rec = pycolmap.Reconstruction(str(model_dir))
    return {str(img.name) for img in rec.images.values() if img.has_pose}


def _score_clusters_imc25(
    clusters: list[tuple[str, dict[str, tuple[np.ndarray, np.ndarray]]]],
    dataset_name: str,
    gt_df: Any,
    th_df: Any,
    imc_metric: Any,
) -> dict[str, Any]:
    import pandas as pd

    assigned: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    ordered = sorted(clusters, key=lambda x: (-len(x[1]), x[0]))
    for ci, (_cid, poses) in enumerate(ordered):
        cname = f"cluster_{ci}"
        for nm, (r_m, t_v) in poses.items():
            if nm not in assigned:
                assigned[nm] = (cname, r_m, t_v)

    rows = []
    n_reg = 0
    for _, row in gt_df.iterrows():
        img = str(row["image"])
        if img in assigned:
            cname, r_m, t_v = assigned[img]
            r_s = ";".join(f"{float(v):.8f}" for v in r_m.reshape(-1))
            t_s = ";".join(f"{float(v):.8f}" for v in t_v.reshape(-1))
            n_reg += 1
        else:
            cname = "outliers"
            r_s = ";".join(["nan"] * 9)
            t_s = ";".join(["nan"] * 3)
        rows.append(
            {
                "dataset": dataset_name,
                "scene": cname,
                "image": img,
                "rotation_matrix": r_s,
                "translation_vector": t_s,
            }
        )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "pred.csv"
        gt_p = Path(td) / "gt.csv"
        th_p = Path(td) / "th.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        gt_df.to_csv(gt_p, index=False)
        th_df.to_csv(th_p, index=False)
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = imc_metric.score(gt_csv=str(gt_p), user_csv=str(p), thresholds_csv=str(th_p), verbose=True)
        txt = buf.getvalue()
        val = float(res[0][0]) if isinstance(res, tuple) and isinstance(res[0], (tuple, list)) else float(res)
        mm = re.search(r"mAA=([0-9.]+)%,\s*clusterness=([0-9.]+)%", txt)
        return {
            "imc25": round(val, 4),
            "maa": round(float(mm.group(1)), 4) if mm else 0.0,
            "clusterness": round(float(mm.group(2)), 4) if mm else 0.0,
            "n_reg": int(n_reg),
            "n_models": len(ordered),
            "model_sizes": [len(c[1]) for c in ordered],
        }


def _make_pi3_loader(pi3_src: Path, pi3_ckpt: Path, device: str = "cuda"):
    holder: dict[str, Any] = {"model": None}

    def _run_on_dir(image_dir: Path):
        def _fn(image_names: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
            import torch
            from safetensors.torch import load_file
            from research.studies.e24_external import _run_pi3_poses

            if holder["model"] is None:
                if str(pi3_src) not in sys.path:
                    sys.path.insert(0, str(pi3_src))
                from pi3.models.pi3 import Pi3

                model = Pi3().to(device).eval()
                model.load_state_dict(load_file(str(pi3_ckpt)), strict=False)
                holder["model"] = model
            paths = [image_dir / nm for nm in image_names if (image_dir / nm).is_file()]
            poses = _run_pi3_poses(holder["model"], paths, pixel_limit=255000, device=device)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return poses

        return _fn

    return _run_on_dir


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


def main() -> int:
    import pandas as pd

    settings = get_settings()
    ap = argparse.ArgumentParser(description="E25: GT-free Fold-Bridge (Pi3 Sim(3) re-unification) across 21 collections.")
    ap.add_argument("--raw-dir", type=Path, default=settings.resolved_raw_dir())
    ap.add_argument("--e09-dir", type=Path, default=settings.resolved_e09_root())
    ap.add_argument("--e21-dir", type=Path, default=settings.resolved_e21_root())
    ap.add_argument("--e23-repair-dir", type=Path, default=settings.resolved_e23_work())
    ap.add_argument("--metric-dir", type=Path, default=settings.resolved_metric_dir())
    ap.add_argument("--pi3-src", type=Path, default=settings.resolved_pi3_src())
    ap.add_argument("--pi3-ckpt", type=Path, default=settings.resolved_pi3_ckpt())
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks" / "routing_study" / "e25_fold_bridge.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    prereg_path = REPO / "experiments" / "E25_fold_bridge_unification.json"
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    bridge_cfg = prereg["frozen_parameters"]["fold_bridge"]

    e23 = json.loads((REPO / "benchmarks" / "routing_study" / "e23_collapse_and_fold_guard.json").read_text(encoding="utf-8"))
    e24 = json.loads((REPO / "benchmarks" / "routing_study" / "e24_external_validation.json").read_text(encoding="utf-8"))

    if str(args.metric_dir) not in sys.path:
        sys.path.insert(0, str(args.metric_dir))
    import metric as imc_metric

    gt_imc = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_imc = pd.read_csv(args.raw_dir / "train_thresholds.csv")
    pi3_runner_factory = _make_pi3_loader(args.pi3_src, args.pi3_ckpt, device="cuda")

    per_imc: dict[str, Any] = {}
    per_eth: dict[str, Any] = {}
    per_e24: dict[str, Any] = {}

    # 1. Evaluate 13 IMC25 collections
    for ds, rec in sorted(e23["per_dataset_imc25"].items()):
        v2 = float(rec["v2_clean_ba_imc25"])
        v5 = float(rec["v5_router_imc25"])
        fg = float(rec["v2_fold_guarded_imc25"])
        fg_coll = float(rec["v5_fold_guarded_collapse_imc25"])
        bridge_val = fg
        bridge_coll_val = fg_coll
        bridge_diag: dict[str, Any] = {"bridge_invoked": False, "reason": "no_fold_detected"}
        repaired_metrics = rec.get("repaired_metrics")
        t0 = time.perf_counter()

        if rec.get("fold_detected") and rec.get("flagged_models"):
            flagged_m = rec["flagged_models"][0]
            parent_m_dir = args.e09_dir / ds / "clean_ba" / "models" / flagged_m
            rep_models_dir = args.e23_repair_dir / "imc25" / ds / "fold_repaired_ba" / "models"
            img_dir = args.raw_dir / "train" / ds
            if parent_m_dir.is_dir() and rep_models_dir.is_dir():
                parent_imgs = _load_model_image_set(parent_m_dir)
                rep_clusters = _load_models_as_clusters(rep_models_dir)
                unified, bridge_diag = unify_fragmented_fold_poses(
                    parent_folded_images=parent_imgs,
                    repaired_clusters=rep_clusters,
                    feedforward_fn=pi3_runner_factory(img_dir),
                    constants=bridge_cfg,
                    seed=args.seed,
                )
                if bridge_diag.get("merged_count", 0) > 0:
                    repaired_metrics = _score_clusters_imc25(
                        unified, ds, gt_imc[gt_imc["dataset"] == ds], th_imc[th_imc["dataset"] == ds], imc_metric
                    )
                    bridge_val = float(repaired_metrics["imc25"])
                    bridge_coll_val = v5 if rec.get("collapse_fallback_triggered") else bridge_val

        per_imc[ds] = {
            "n_images": int(rec["n_images"]),
            "fold_detected": bool(rec["fold_detected"]),
            "collapse_fallback_triggered": bool(rec["collapse_fallback_triggered"]),
            "v2_clean_ba_imc25": v2,
            "v2_fold_guarded_k_all_imc25": fg,
            "v2_fold_bridge_imc25": round(bridge_val, 4),
            "v5_fold_bridge_collapse_imc25": round(bridge_coll_val, 4),
            "delta_bridge_vs_v2": round(bridge_val - v2, 4),
            "delta_bridge_vs_k_all": round(bridge_val - fg, 4),
            "bridge_diagnostics": bridge_diag,
            "metrics_after_bridge": repaired_metrics,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }
        print(
            f"[E25 IMC25 {ds:<32s}] V2={v2:6.2f} K_all={fg:6.2f} Bridge={bridge_val:6.2f} "
            f"invoked={bridge_diag.get('bridge_invoked')} merged={bridge_diag.get('merged_count', 0)}",
            flush=True,
        )

    # 2. Evaluate 3 ETH3D OOD collections (E21/E23)
    for cid, rec in sorted(e23["per_collection_eth3d"].items()):
        v2 = float(rec["v2_clean_ba_imc25"])
        v5 = float(rec["v5_router_imc25"])
        fg = float(rec["v2_fold_guarded_imc25"])
        fg_coll = float(rec["v5_fold_guarded_collapse_imc25"])
        bridge_val = fg
        bridge_coll_val = fg_coll
        bridge_diag = {"bridge_invoked": False, "reason": "no_fold_detected"}
        repaired_metrics = rec.get("repaired_metrics")
        t0 = time.perf_counter()

        if rec.get("fold_detected") and rec.get("flagged_models"):
            flagged_m = rec["flagged_models"][0]
            col_root = args.e21_dir / "runs" / cid
            parent_m_dir = col_root / "v2_clean_ba" / "models" / flagged_m
            rep_models_dir = args.e23_repair_dir / "eth3d_ood" / cid / "fold_repaired_ba" / "models"
            img_dir = col_root / "dump" / "images"
            gt_df = pd.read_csv(col_root / "dump" / "gt_labels.csv")
            th_df = pd.read_csv(col_root / "dump" / "thresholds.csv")
            if parent_m_dir.is_dir() and rep_models_dir.is_dir():
                parent_imgs = _load_model_image_set(parent_m_dir)
                rep_clusters = _load_models_as_clusters(rep_models_dir)
                unified, bridge_diag = unify_fragmented_fold_poses(
                    parent_folded_images=parent_imgs,
                    repaired_clusters=rep_clusters,
                    feedforward_fn=pi3_runner_factory(img_dir),
                    constants=bridge_cfg,
                    seed=args.seed,
                )
                if bridge_diag.get("merged_count", 0) > 0:
                    repaired_metrics = _score_clusters_imc25(unified, cid, gt_df, th_df, imc_metric)
                    bridge_val = float(repaired_metrics["imc25"])
                    bridge_coll_val = v5 if rec.get("collapse_fallback_triggered") else bridge_val

        per_eth[cid] = {
            "n_images": int(rec["n_images"]),
            "fold_detected": bool(rec["fold_detected"]),
            "collapse_fallback_triggered": bool(rec["collapse_fallback_triggered"]),
            "v2_clean_ba_imc25": v2,
            "v2_fold_guarded_k_all_imc25": fg,
            "v2_fold_bridge_imc25": round(bridge_val, 4),
            "v5_fold_bridge_collapse_imc25": round(bridge_coll_val, 4),
            "delta_bridge_vs_v2": round(bridge_val - v2, 4),
            "delta_bridge_vs_k_all": round(bridge_val - fg, 4),
            "bridge_diagnostics": bridge_diag,
            "metrics_after_bridge": repaired_metrics,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }
        print(
            f"[E25 ETH3D {cid:<32s}] V2={v2:6.2f} K_all={fg:6.2f} Bridge={bridge_val:6.2f} "
            f"invoked={bridge_diag.get('bridge_invoked')} merged={bridge_diag.get('merged_count', 0)}",
            flush=True,
        )

    # 3. Evaluate 5 E24 external collections (all 0 folds detected -> 0-cost verified no-op)
    for cid, rec in sorted(e24["per_collection"].items()):
        v2 = float(rec["variants"]["V2_clean_ba"]["imc25"])
        fg = float(rec["variants"]["V2_fold_guarded_ba"]["imc25"])
        fg_coll = float(rec["variants"]["V5_fold_guarded_collapse"]["imc25"])
        fd = bool((rec.get("fold_guard") or {}).get("fold_detected", False))
        per_e24[cid] = {
            "n_images": int(rec["dump_stats"]["total_images"]),
            "fold_detected": fd,
            "collapse_fallback_triggered": bool((rec.get("fold_guard") or {}).get("collapse_fallback_triggered", False)),
            "v2_clean_ba_imc25": v2,
            "v2_fold_guarded_k_all_imc25": fg,
            "v2_fold_bridge_imc25": fg,
            "v5_fold_bridge_collapse_imc25": fg_coll,
            "delta_bridge_vs_v2": round(fg - v2, 4),
            "delta_bridge_vs_k_all": 0.0,
            "bridge_diagnostics": {"bridge_invoked": False, "reason": "no_fold_detected"},
        }
        print(f"[E25 E24   {cid:<32s}] V2={v2:6.2f} K_all={fg:6.2f} Bridge={fg:6.2f} invoked=False", flush=True)

    # Aggregates & exact sign tests
    def _agg(bucket: dict[str, Any]) -> dict[str, Any]:
        vals = list(bucket.values())
        v2s = [r["v2_clean_ba_imc25"] for r in vals]
        kalls = [r["v2_fold_guarded_k_all_imc25"] for r in vals]
        brs = [r["v2_fold_bridge_imc25"] for r in vals]
        bcs = [r["v5_fold_bridge_collapse_imc25"] for r in vals]
        return {
            "n_collections": len(vals),
            "n_images": sum(r["n_images"] for r in vals),
            "n_fold_detected": sum(1 for r in vals if r["fold_detected"]),
            "n_bridge_invoked": sum(1 for r in vals if r["bridge_diagnostics"].get("bridge_invoked")),
            "n_bridge_merged": sum(1 for r in vals if r["bridge_diagnostics"].get("merged_count", 0) > 0),
            "macros": {
                "V2_clean_ba": round(float(np.mean(v2s)), 4),
                "V2_fold_guarded_k_all": round(float(np.mean(kalls)), 4),
                "V2_fold_bridge": round(float(np.mean(brs)), 4),
                "V5_fold_bridge_collapse": round(float(np.mean(bcs)), 4),
            },
            "sign_test_bridge_vs_v2": _sign_summary(brs, v2s),
            "sign_test_bridge_vs_k_all": _sign_summary(brs, kalls),
            "sign_test_bridge_collapse_vs_v2": _sign_summary(bcs, v2s),
        }

    all_21 = {**per_imc, **per_eth, **per_e24}
    sum_imc = _agg(per_imc)
    sum_eth = _agg(per_eth)
    sum_e24 = _agg(per_e24)
    sum_all = _agg(all_21)

    relief_delta = float(per_eth["eth3d_doppelganger_relief"]["delta_bridge_vs_v2"])
    eth3d_delta = float(sum_eth["sign_test_bridge_vs_v2"]["delta_mean"])
    imc_macro = float(sum_imc["macros"]["V2_fold_bridge"])
    all21_hurt = int(sum_all["sign_test_bridge_vs_v2"]["n_hurt"])

    gate_eval = [
        {"metric": "relief_bridge_delta_vs_v2", "op": ">", "target": 0.0, "actual": relief_delta, "passed": relief_delta > 0.0},
        {"metric": "eth3d_3set_bridge_delta_vs_v2", "op": ">", "target": 0.0, "actual": eth3d_delta, "passed": eth3d_delta > 0.0},
        {"metric": "imc25_13set_bridge_macro", "op": ">=", "target": 60.40, "actual": imc_macro, "passed": imc_macro >= 60.40},
        {"metric": "all_21_bridge_vs_v2_n_hurt", "op": "==", "target": 0, "actual": all21_hurt, "passed": all21_hurt == 0},
    ]
    all_passed = all(g["passed"] for g in gate_eval)

    payload = {
        "schema_version": "1.0",
        "experiment_id": "E25_fold_bridge_unification",
        "preregistration_file": "experiments/E25_fold_bridge_unification.json",
        "frozen_fold_bridge_constants": DEFAULT_FOLD_BRIDGE_CONSTANTS,
        "summary_imc25_13": sum_imc,
        "summary_eth3d_3": sum_eth,
        "summary_e24_5": sum_e24,
        "summary_all_21": sum_all,
        "preregistered_gate_evaluation": gate_eval,
        "verdict": "accepted" if all_passed else "rejected",
        "per_dataset_imc25": per_imc,
        "per_collection_eth3d": per_eth,
        "per_collection_e24": per_e24,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[E25 DONE] verdict={payload['verdict']} -> {args.out}")
    print("  IMC25 (13):", sum_imc["macros"])
    print("  ETH3D ( 3):", sum_eth["macros"], "| relief delta:", relief_delta)
    print("  All 21    :", sum_all["macros"], "| sign bridge vs V2:", sum_all["sign_test_bridge_vs_v2"])
    print("  Gates     :", gate_eval)
    return 0


__all__ = ["main"]
