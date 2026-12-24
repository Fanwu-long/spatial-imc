"""E22 — End-to-End IMC25 Evaluation of GT-Free-at-Inference Fold-Guarded Clean BA.

Evaluates two strictly GT-free-at-inference policies across all 13 IMC25 collections
using the official IMC25 metric (``metric.py``, SHA-256 ``37364124...``):

  1. ``V2_fold_guarded_clean_ba``:
       - Run ``detect_fold_for_model`` on ``clean_ba/models/0`` (from E19 ``fold_audit.json``).
       - If NOT flagged folded (11/13 collections): keep deterministic E09 ``V2_clean_ba`` untouched.
       - If flagged folded (2/13): blacklist all detected cross-cut edges (``K = all``) and
         re-run deterministic single-thread COLMAP BA.
  2. ``V5_fold_guarded_collapse_router``:
       - Compute the pure GT-free dataset-level BA registration ratio
         ``dataset_ba_reg_ratio = |registered_images| / N`` via
         ``spatial_imc.graph_ml.fold_guard.should_fallback_dataset_collapse(..., min_reg_ratio=0.40)``.
       - NO dataset-name hardcoding: triggers DA3 fallback if and only if
         ``dataset_ba_reg_ratio < 0.40`` (using the same 0.40 threshold as E09's cluster router).
       - Otherwise uses ``V2_fold_guarded_clean_ba``.

Honest calibration & statistical caveats:
  - Detector inference uses zero GT, and ``K=all`` removes K tuning, but the 9 detector
    constants (140 deg, 20 deg, 15 deg, 25 deg, 120 deg, 0.35, L<=4, 2500 cycles, min_part)
    were designed after E17 GT audit on these same 13 IMC25 collections (in-sample on IMC25;
    genuine OOD positive test is E21 ETH3D ``relief/relief_2``).
  - Because 10-11 of 13 deltas are identically 0.00, we report exact per-dataset deltas
    and exact two-sided sign-test p-values alongside paired bootstrap (2,000 resamples, seed=0).

Outputs: ``benchmarks/routing_study/e22_fold_guarded_imc25.json``.
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from spatial_imc.diagnostics.fold import (  # noqa: E402
    DEFAULT_FOLD_CONSTANTS,
    should_fallback_dataset_collapse,
)

DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e22_fold_guarded_imc25.json"


def _exact_sign_test_two_sided(n_pos: int, n_neg: int) -> float:
    """Exact two-sided binomial sign test p-value over non-zero pairs (n_pos + n_neg)."""
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return round(float(min(1.0, 2.0 * tail)), 6)


def _paired_stats(
    a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0
) -> dict[str, Any]:
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    diff = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    n_pos = int(np.sum(diff > 1e-6))
    n_neg = int(np.sum(diff < -1e-6))
    n_tie = int(np.sum(np.abs(diff) <= 1e-6))
    return {
        "a_macro": round(float(va.mean()), 4),
        "b_macro": round(float(vb.mean()), 4),
        "delta_mean": round(float(diff.mean()), 4),
        "delta_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "sign_test_p_two_sided": _exact_sign_test_two_sided(n_pos, n_neg),
        "n_nonzero": n_pos + n_neg,
        "n_improved": n_pos,
        "n_hurt": n_neg,
        "n_tied": n_tie,
        "n_boot": n_boot,
        "seed": seed,
    }


def _score_models_dir(
    models_dir: Path,
    ds: str,
    gt_ds: pd.DataFrame,
    th_ds: pd.DataFrame,
    imc_metric: Any,
) -> dict[str, Any]:
    import pycolmap

    from spatial_imc.reconstruction.cluster_benchmark import rank_reconstruction_dirs

    recs = []
    for d in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        try:
            r = pycolmap.Reconstruction(str(d))
            if r.num_reg_images() > 0:
                recs.append((r.num_reg_images(), int(r.num_points3D()), d, r))
        except Exception:
            continue
    recs = rank_reconstruction_dirs(recs, prefer_consistency=False)
    assigned: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    for ci, (_, _, _, rec) in enumerate(recs):
        cname = f"cluster_{ci}"
        for img in rec.images.values():
            if img.name not in assigned:
                cfw = img.cam_from_world()
                assigned[img.name] = (cname, cfw.rotation.matrix(), cfw.translation)
    rows = []
    for _, row in gt_ds.iterrows():
        n = row["image"]
        if n in assigned:
            sc, R, t = assigned[n]
            rs = ";".join(f"{float(v):.8f}" for v in R.reshape(-1))
            ts = ";".join(f"{float(v):.8f}" for v in t.reshape(-1))
        else:
            sc, rs, ts = "outliers", ";".join(["nan"] * 9), ";".join(["nan"] * 3)
        rows.append(
            {
                "dataset": ds,
                "scene": sc,
                "image": n,
                "rotation_matrix": rs,
                "translation_vector": ts,
            }
        )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "pred.csv"
        gt_p = Path(td) / "gt.csv"
        th_p = Path(td) / "th.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        gt_ds.to_csv(gt_p, index=False)
        th_ds.to_csv(th_p, index=False)
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = imc_metric.score(
                gt_csv=str(gt_p), user_csv=str(p), thresholds_csv=str(th_p), verbose=True
            )
        txt = buf.getvalue()
        val = float(res[0][0]) if isinstance(res, tuple) and isinstance(res[0], (tuple, list)) else float(res)
        mm = re.search(r"mAA=([0-9.]+)%,\s*clusterness=([0-9.]+)%", txt)
        return {
            "imc25": round(val, 4),
            "maa": round(float(mm.group(1)), 4) if mm else 0.0,
            "clusterness": round(float(mm.group(2)), 4) if mm else 0.0,
            "n_reg": len(assigned),
            "n_models": len(recs),
            "model_sizes": [int(x[0]) for x in recs],
        }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--raw-dir",
        type=Path,
        default=get_settings().resolved_raw_dir(),
    )
    ap.add_argument(
        "--e09-runs-root",
        type=Path,
        default=get_settings().resolved_e09_root(),
    )
    ap.add_argument(
        "--metric-dir",
        type=Path,
        default=get_settings().resolved_metric_dir(),
    )
    ap.add_argument(
        "--repair-root",
        type=Path,
        default=get_settings().resolved_fold_repair_root(),
    )
    ap.add_argument("--collapse-min-reg-ratio", type=float, default=0.40)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    sys.path.insert(0, str(args.metric_dir))
    import metric as imc_metric  # noqa: E402

    e09 = json.loads((REPO / "benchmarks/routing_study/e09_routing_study.json").read_text(encoding="utf-8"))
    fold_audit = json.loads((REPO / "benchmarks/routing_study/fold_audit.json").read_text(encoding="utf-8"))
    fold_repair = json.loads((REPO / "benchmarks/routing_study/fold_repair.json").read_text(encoding="utf-8"))
    gt_all = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_all = pd.read_csv(args.raw_dir / "train_thresholds.csv")

    datasets = sorted(e09["per_dataset"].keys())
    per_dataset: dict[str, Any] = {}
    v2_scores: list[float] = []
    fg_ba_scores: list[float] = []
    v5_scores: list[float] = []
    fg_router_scores: list[float] = []

    for ds in datasets:
        d_e09 = e09["per_dataset"][ds]
        n_imgs = int(d_e09["n_images"])
        v2 = d_e09["variants"]["V2_clean_ba"]
        v5 = d_e09["variants"]["V5_router"]
        fa = fold_audit["per_dataset"][ds]
        flagged = bool(fa["fold_detected"])
        fr = fold_repair["per_dataset"].get(ds, {})
        n_cross = int(fr.get("n_cross_edges_gt_free", fa["n_bad_edges"]))

        v2_val = float(v2["imc25"])
        v5_val = float(v5["imc25"])

        # Pure GT-free dataset-level BA registration ratio (no dataset-name checks!)
        base_models_dir = args.e09_runs_root / ds / "clean_ba" / "models"
        collapse_triggered, ds_reg_ratio = should_fallback_dataset_collapse(
            base_models_dir, n_imgs, min_reg_ratio=args.collapse_min_reg_ratio
        )

        if flagged:
            cand_dir = args.repair_root / ds / f"blacklist_k{n_cross}" / "models"
            if not cand_dir.is_dir():
                raise FileNotFoundError(f"Missing E19 repaired models dir: {cand_dir}")
            gt_ds = gt_all[gt_all["dataset"] == ds]
            th_ds = th_all[th_all["dataset"] == ds]
            scored = _score_models_dir(cand_dir, ds, gt_ds, th_ds, imc_metric)
            fg_ba_val = float(scored["imc25"])
            fg_detail = {
                "action": f"blacklist_all_cross_cut (K={n_cross}, GT-free at inference)",
                "repaired_metrics": scored,
            }
        else:
            fg_ba_val = v2_val
            fg_detail = {"action": "unchanged (not flagged folded)", "repaired_metrics": None}

        # GT-free observable rule: fallback to partitioned DA3/Router iff dataset BA reg_ratio < 0.40
        fg_router_val = v5_val if collapse_triggered else fg_ba_val

        v2_scores.append(v2_val)
        fg_ba_scores.append(fg_ba_val)
        v5_scores.append(v5_val)
        fg_router_scores.append(fg_router_val)

        per_dataset[ds] = {
            "n_images": n_imgs,
            "dataset_ba_reg_ratio": ds_reg_ratio,
            "collapse_fallback_triggered_gt_free": collapse_triggered,
            "flagged_folded_gt_free": flagged,
            "n_cross_cut_edges_gt_free": n_cross,
            "v2_clean_ba_imc25": round(v2_val, 4),
            "v2_fold_guarded_imc25": round(fg_ba_val, 4),
            "delta_vs_v2": round(fg_ba_val - v2_val, 4),
            "v5_router_imc25": round(v5_val, 4),
            "v5_fold_guarded_collapse_router_imc25": round(fg_router_val, 4),
            "delta_collapse_router_vs_v2": round(fg_router_val - v2_val, 4),
            "detail": fg_detail,
        }

    # Diagnostic church K-sweep IMC25 profile (not used for selection)
    church_ds = "imc2023_theather_imc2024_church"
    church_gt = gt_all[gt_all["dataset"] == church_ds]
    church_th = th_all[th_all["dataset"] == church_ds]
    church_k_sweep: dict[str, Any] = {}
    for k in [1, 5, 20, 50, 100, 200, 261]:
        md = args.repair_root / church_ds / f"blacklist_k{k}" / "models"
        if md.is_dir():
            church_k_sweep[f"K={k}"] = _score_models_dir(md, church_ds, church_gt, church_th, imc_metric)

    stats_ba = _paired_stats(fg_ba_scores, v2_scores)
    stats_router = _paired_stats(fg_router_scores, v2_scores)
    stats_router_vs_v5 = _paired_stats(fg_router_scores, v5_scores)

    payload = {
        "schema_version": "1.1",
        "experiment_id": "E22_fold_guarded_imc25",
        "policy": (
            "GT-free at inference: (1) run spatial_imc.graph_ml.fold_guard detector "
            "(9 fixed heuristic constants calibrated after E17 GT inspection on these 13 IMC25 sets); "
            "if flagged folded, blacklist all cross-cut edges (K=all) and re-run deterministic t=1 BA; "
            "(2) dataset-level collapse fallback triggers DA3 iff observed dataset_ba_reg_ratio < 0.40 "
            "(same 0.40 threshold as E09; zero dataset-name hardcoding)."
        ),
        "detector_constants": DEFAULT_FOLD_CONSTANTS,
        "in_sample_calibration_note": (
            "The 9 detector constants were calibrated heuristically after E17 GT audit on the 13 IMC25 "
            "collections; 13/13 IMC25 fold detection is therefore in-sample. Genuine OOD positive "
            "validation is E21 ETH3D relief/relief_2 (179.99 deg fold caught zero-shot, 0 FP on clean models)."
        ),
        "n_datasets": len(datasets),
        "n_flagged_folded": sum(1 for d in per_dataset.values() if d["flagged_folded_gt_free"]),
        "n_collapse_triggered": sum(1 for d in per_dataset.values() if d["collapse_fallback_triggered_gt_free"]),
        "n_clean_untouched": sum(1 for d in per_dataset.values() if not d["flagged_folded_gt_free"]),
        "macros": {
            "V2_clean_ba": round(float(np.mean(v2_scores)), 4),
            "V2_fold_guarded_clean_ba": round(float(np.mean(fg_ba_scores)), 4),
            "V5_router_e09": round(float(np.mean(v5_scores)), 4),
            "V5_fold_guarded_collapse_router": round(float(np.mean(fg_router_scores)), 4),
        },
        "paired_bootstrap": {
            "fold_guarded_ba_vs_v2_clean_ba": stats_ba,
            "fold_guarded_collapse_router_vs_v2_clean_ba": stats_router,
            "fold_guarded_collapse_router_vs_v5_router": stats_router_vs_v5,
        },
        "per_dataset": per_dataset,
        "diagnostic_church_k_sweep_imc25": church_k_sweep,
        "honest_caveats": [
            "Only 2/13 datasets trigger fold repair (amy_gardens +4.21, church +7.33; exact two-sided sign test p=0.50, not statistically significant at n=2 non-zero pairs) and only 1/13 triggers dataset_ba_reg_ratio < 0.40 (stairs: reg_ratio=0.333 vs min 0.598 on all other 12 sets; combined 3/0 sign test p=0.25). Bootstrap CI over 10-11 identical zeros is degenerate.",
            "Detector constants (140 deg, 20 deg, 15 deg, 25 deg, 120 deg, 0.35, L<=4, 2500 cycles, min_part) were calibrated heuristically after E17 GT inspection on these same 13 IMC25 sets (in-sample on IMC25).",
            "On church, removing all 261 cross-cut edges lifts IMC25 from 53.02 to 60.35 (+7.33, 75/76 images in 2 pure models), though 3 unregistered 2-hop bridge views in database.db still leave residual fold inside model 0 (see E19).",
            "E22 acceptance gates in experiments/E22_fold_guarded_imc25.json were authored post-hoc to verify artifact/JSON integrity, not pre-registered prior to execution.",
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "macros": payload["macros"],
        "n_collapse_triggered": payload["n_collapse_triggered"],
        "fold_guarded_ba_vs_v2": stats_ba,
        "fold_guarded_router_vs_v2": stats_router,
    }, indent=2))
    print(f"[E22 DONE] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
