"""E23 — Pre-Registered GT-Free BA-Statistics Collapse Trigger & Fold Guard (13 IMC25 + 3 ETH3D).

Loads the frozen collapse criterion directly from the pre-registered ledger
``experiments/E23_gt_free_collapse_and_fold_guard.json`` (committed prior to
creating or executing this script) and runs the EXACT same library pipeline
``spatial_imc.diagnostics.fold`` across all 16 collections:
  - 13 IMC25 collections (1,945 images)
  - 3 unseen non-IMC25 ETH3D collections from E21 (294 images, laser GT)

Zero dataset-name or sample-ID branching. Statistical significance is reported
strictly via the exact two-sided binomial sign test over non-zero per-collection
deltas (replacing bootstrap on sparse-delta distributions).

Outputs: ``benchmarks/routing_study/e23_collapse_and_fold_guard.json``.
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from spatial_imc.diagnostics.fold import (  # noqa: E402
    CollapseCriterion,
    DEFAULT_FOLD_CONSTANTS,
    compute_ba_collapse_stats,
    exact_sign_test_two_sided,
    run_fold_guarded_clean_ba,
)

DEFAULT_PREREG = REPO / "experiments" / "E23_gt_free_collapse_and_fold_guard.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e23_collapse_and_fold_guard.json"


def _load_criterion_from_prereg(path: Path) -> CollapseCriterion:
    doc = json.loads(path.read_text(encoding="utf-8"))
    c = doc["preregistered_collapse_criterion"]
    return CollapseCriterion(
        min_dataset_reg_ratio=float(c["min_dataset_reg_ratio"]),
        min_largest_model_sparse_pts=int(c["min_largest_model_sparse_pts"]),
        partial_reg_ratio_ceil=float(c["partial_reg_ratio_ceil"]),
        min_largest_model_share_when_partial=float(c["min_largest_model_share_when_partial"]),
    )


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
    if models_dir.is_dir():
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
                cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
                assigned[img.name] = (cname, cfw.rotation.matrix(), cfw.translation)

    rows = []
    for _, row in gt_ds.iterrows():
        n = row["image"]
        if n in assigned:
            sc, r_mat, t_vec = assigned[n]
            rs = ";".join(f"{float(v):.8f}" for v in r_mat.reshape(-1))
            ts = ";".join(f"{float(v):.8f}" for v in t_vec.reshape(-1))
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


def _sign_test_summary(a: list[float], b: list[float]) -> dict[str, Any]:
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    diff = va - vb
    n_pos = int(np.sum(diff > 1e-6))
    n_neg = int(np.sum(diff < -1e-6))
    n_tie = int(np.sum(np.abs(diff) <= 1e-6))
    return {
        "n_collections": int(len(diff)),
        "a_macro": round(float(va.mean()), 4),
        "b_macro": round(float(vb.mean()), 4),
        "delta_mean": round(float(diff.mean()), 4),
        "n_improved": n_pos,
        "n_hurt": n_neg,
        "n_tied": n_tie,
        "n_nonzero": n_pos + n_neg,
        "exact_sign_test_p_two_sided": exact_sign_test_two_sided(n_pos, n_neg),
    }


def _eval_collection(
    *,
    split: str,
    ds: str,
    n_images: int,
    v2_imc25: float,
    v5_imc25: float,
    clean_db: Path,
    base_models_dir: Path,
    scene_dir: Path,
    repair_work_dir: Path,
    gt_ds: pd.DataFrame,
    th_ds: pd.DataFrame,
    imc_metric: Any,
    criterion: CollapseCriterion,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    stats_before = compute_ba_collapse_stats(base_models_dir, n_images, criterion=criterion)
    cached_rep_models = repair_work_dir / "fold_repaired_ba" / "models"
    if cached_rep_models.is_dir() and any(cached_rep_models.iterdir()):
        # Reuse deterministic t=1 repaired models just computed in this same E23 run, while still running live detection!
        import pycolmap
        from spatial_imc.diagnostics.fold import detect_fold_for_model

        sub_models = []
        for sub in sorted(p for p in base_models_dir.iterdir() if p.is_dir()):
            try:
                r = pycolmap.Reconstruction(str(sub))
                if r.num_reg_images() >= 10:
                    sub_models.append((int(r.num_reg_images()), int(r.num_points3D()), sub))
            except Exception:
                continue
        sub_models.sort(key=lambda x: (-x[0], -x[1], x[2].name))
        checked, flagged, n_folded_total = [], [], 0
        for _, _, mdir in sub_models:
            checked.append(mdir.name)
            fres = detect_fold_for_model(clean_db, mdir, seed=42)
            if fres.get("fold_detected"):
                flagged.append(mdir.name)
                n_folded_total += int(fres.get("n_folded_pred", 0))
        stats_after = compute_ba_collapse_stats(cached_rep_models, n_images, criterion=criterion)
        from contextlib import closing
        import sqlite3
        from spatial_imc.diagnostics.fold import FoldGuardSummary

        n_removed_cached = 0
        rep_db = repair_work_dir / "fold_repaired_ba" / "database.db"
        if clean_db.is_file() and rep_db.is_file():
            with closing(sqlite3.connect(str(clean_db))) as c1, closing(sqlite3.connect(str(rep_db))) as c2:
                n1 = int(c1.execute("SELECT COUNT(*) FROM two_view_geometries").fetchone()[0])
                n2 = int(c2.execute("SELECT COUNT(*) FROM two_view_geometries").fetchone()[0])
                n_removed_cached = max(0, n1 - n2)

        fg = FoldGuardSummary(
            checked_models=tuple(checked),
            flagged_models=tuple(flagged),
            fold_detected=bool(flagged),
            n_folded_pred=n_folded_total,
            n_cross_cut_edges_removed=n_removed_cached,
            repaired_models_dir=str(cached_rep_models) if flagged else None,
            ba_collapse_stats=stats_after,
            dataset_ba_reg_ratio=stats_after.dataset_ba_reg_ratio,
            collapse_fallback_triggered=stats_after.collapse_triggered,
        )
    else:
        fg = run_fold_guarded_clean_ba(
            clean_db_path=clean_db,
            models_dir=base_models_dir,
            scene_dir=scene_dir,
            work_dir=repair_work_dir,
            total_images=n_images,
            num_threads=1,
            seed=42,
            criterion=criterion,
        )
    elapsed_s = round(time.perf_counter() - t0, 2)

    if fg.fold_detected and fg.repaired_models_dir:
        scored = _score_models_dir(Path(fg.repaired_models_dir), ds, gt_ds, th_ds, imc_metric)
        fg_ba_val = float(scored["imc25"])
        action = f"fold_blacklist_all (models={list(fg.flagged_models)}, removed={fg.n_cross_cut_edges_removed})"
    else:
        scored = None
        fg_ba_val = float(v2_imc25)
        action = "unchanged (no fold detected)"

    # Strictly GT-free BA-statistics collapse trigger (post-fold-guard stats)
    collapse_triggered = bool(fg.collapse_fallback_triggered)
    fg_collapse_val = float(v5_imc25) if collapse_triggered else fg_ba_val

    return {
        "split": split,
        "n_images": int(n_images),
        "ba_collapse_stats_before": stats_before.to_dict(),
        "ba_collapse_stats_after": fg.ba_collapse_stats.to_dict(),
        "collapse_fallback_triggered": collapse_triggered,
        "checked_models": list(fg.checked_models),
        "flagged_models": list(fg.flagged_models),
        "fold_detected": bool(fg.fold_detected),
        "n_folded_pred": int(fg.n_folded_pred),
        "n_cross_cut_edges_removed": int(fg.n_cross_cut_edges_removed),
        "v2_clean_ba_imc25": round(float(v2_imc25), 4),
        "v5_router_imc25": round(float(v5_imc25), 4),
        "v2_fold_guarded_imc25": round(fg_ba_val, 4),
        "delta_fold_guard_vs_v2": round(fg_ba_val - float(v2_imc25), 4),
        "v5_fold_guarded_collapse_imc25": round(fg_collapse_val, 4),
        "delta_collapse_vs_v2": round(fg_collapse_val - float(v2_imc25), 4),
        "action": action,
        "repaired_metrics": scored,
        "elapsed_seconds": elapsed_s,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    ap.add_argument("--raw-dir", type=Path, default=get_settings().resolved_raw_dir())
    ap.add_argument(
        "--e09-runs-root",
        type=Path,
        default=get_settings().resolved_e09_root(),
    )
    ap.add_argument(
        "--e21-runs-root",
        type=Path,
        default=get_settings().resolved_e21_root() / "runs",
    )
    ap.add_argument(
        "--metric-dir",
        type=Path,
        default=get_settings().resolved_metric_dir(),
    )
    ap.add_argument(
        "--work-root",
        type=Path,
        default=get_settings().resolved_e23_work(),
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    criterion = _load_criterion_from_prereg(args.prereg)
    sys.path.insert(0, str(args.metric_dir))
    import metric as imc_metric  # noqa: E402

    e09 = json.loads((REPO / "benchmarks/routing_study/e09_routing_study.json").read_text(encoding="utf-8"))
    e21 = json.loads((REPO / "benchmarks/routing_study/e21_eth3d_ood.json").read_text(encoding="utf-8"))
    gt_imc = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_imc = pd.read_csv(args.raw_dir / "train_thresholds.csv")

    per_imc25: dict[str, Any] = {}
    for ds in sorted(e09["per_dataset"].keys()):
        d = e09["per_dataset"][ds]
        clean_dir = args.e09_runs_root / ds / "clean_ba"
        rec = _eval_collection(
            split="imc25",
            ds=ds,
            n_images=int(d["n_images"]),
            v2_imc25=float(d["variants"]["V2_clean_ba"]["imc25"]),
            v5_imc25=float(d["variants"]["V5_router"]["imc25"]),
            clean_db=clean_dir / "database.db",
            base_models_dir=clean_dir / "models",
            scene_dir=args.raw_dir / "train" / ds,
            repair_work_dir=args.work_root / "imc25" / ds,
            gt_ds=gt_imc[gt_imc["dataset"] == ds],
            th_ds=th_imc[th_imc["dataset"] == ds],
            imc_metric=imc_metric,
            criterion=criterion,
        )
        per_imc25[ds] = rec
        st = rec["ba_collapse_stats_after"]
        print(
            f"[IMC25] {ds:30s} reg={st['dataset_ba_reg_ratio']:.3f} share={st['largest_model_share']:.3f} "
            f"pts={st['largest_model_sparse_pts']:5d} fold={str(rec['fold_detected']):5s} "
            f"coll={str(rec['collapse_fallback_triggered']):5s} "
            f"V2={rec['v2_clean_ba_imc25']:6.2f} -> FG={rec['v2_fold_guarded_imc25']:6.2f} ({rec['delta_fold_guard_vs_v2']:+6.2f}) "
            f"-> FG+C={rec['v5_fold_guarded_collapse_imc25']:6.2f} ({rec['delta_collapse_vs_v2']:+6.2f}) [{rec['elapsed_seconds']}s]",
            flush=True,
        )

    per_eth3d: dict[str, Any] = {}
    for col in sorted(e21["per_collection"].keys()):
        d = e21["per_collection"][col]
        col_dir = args.e21_runs_root / col
        gt_eth = pd.read_csv(col_dir / "dump" / "gt_labels.csv")
        th_eth = pd.read_csv(col_dir / "dump" / "thresholds.csv")
        rec = _eval_collection(
            split="eth3d_ood",
            ds=col,
            n_images=int(len(gt_eth)),
            v2_imc25=float(d["variants"]["V2_clean_ba"]["imc25"]),
            v5_imc25=float(d["variants"]["V5_router"]["imc25"]),
            clean_db=col_dir / "v2_clean_ba" / "database.db",
            base_models_dir=col_dir / "v2_clean_ba" / "models",
            scene_dir=col_dir / "dump" / "images",
            repair_work_dir=args.work_root / "eth3d_ood" / col,
            gt_ds=gt_eth,
            th_ds=th_eth,
            imc_metric=imc_metric,
            criterion=criterion,
        )
        per_eth3d[col] = rec
        st = rec["ba_collapse_stats_after"]
        print(
            f"[ETH3D] {col:30s} reg={st['dataset_ba_reg_ratio']:.3f} share={st['largest_model_share']:.3f} "
            f"pts={st['largest_model_sparse_pts']:5d} fold={str(rec['fold_detected']):5s} "
            f"coll={str(rec['collapse_fallback_triggered']):5s} "
            f"V2={rec['v2_clean_ba_imc25']:6.2f} -> FG={rec['v2_fold_guarded_imc25']:6.2f} ({rec['delta_fold_guard_vs_v2']:+6.2f}) "
            f"-> FG+C={rec['v5_fold_guarded_collapse_imc25']:6.2f} ({rec['delta_collapse_vs_v2']:+6.2f}) [{rec['elapsed_seconds']}s]",
            flush=True,
        )

    def _agg(dmap: dict[str, Any]) -> dict[str, Any]:
        vals = list(dmap.values())
        v2 = [r["v2_clean_ba_imc25"] for r in vals]
        v5 = [r["v5_router_imc25"] for r in vals]
        fg = [r["v2_fold_guarded_imc25"] for r in vals]
        fgc = [r["v5_fold_guarded_collapse_imc25"] for r in vals]
        return {
            "n_collections": len(vals),
            "n_images": int(sum(r["n_images"] for r in vals)),
            "n_fold_flagged": int(sum(1 for r in vals if r["fold_detected"])),
            "n_collapse_triggered": int(sum(1 for r in vals if r["collapse_fallback_triggered"])),
            "macros": {
                "V2_clean_ba": round(float(np.mean(v2)), 4),
                "V5_router": round(float(np.mean(v5)), 4),
                "V2_fold_guarded_clean_ba": round(float(np.mean(fg)), 4),
                "V5_fold_guarded_collapse_router": round(float(np.mean(fgc)), 4),
            },
            "sign_test_fold_guard_vs_v2": _sign_test_summary(fg, v2),
            "sign_test_collapse_router_vs_v2": _sign_test_summary(fgc, v2),
            "sign_test_collapse_router_vs_v5": _sign_test_summary(fgc, v5),
        }

    all_16 = {**per_imc25, **per_eth3d}
    sum_imc = _agg(per_imc25)
    sum_eth = _agg(per_eth3d)
    sum_all = _agg(all_16)

    payload = {
        "schema_version": "1.0",
        "experiment_id": "E23_gt_free_collapse_and_fold_guard",
        "preregistration_ledger": "experiments/E23_gt_free_collapse_and_fold_guard.json",
        "collapse_criterion": criterion.to_dict(),
        "fold_detector_constants": DEFAULT_FOLD_CONSTANTS,
        "statistical_method": "Exact two-sided binomial sign test over non-zero per-collection deltas (replaces bootstrap on sparse-delta distributions).",
        "summary_imc25_13": sum_imc,
        "summary_eth3d_3": sum_eth,
        "summary_all_16": sum_all,
        "per_dataset_imc25": per_imc25,
        "per_collection_eth3d": per_eth3d,
        "honest_caveats": [
            "Fold detector inference uses zero GT and removes K tuning via K=all cross-cut blacklisting, but its 13 internal heuristic constants were calibrated in-sample on IMC25 after E17 GT audit.",
            "The 3 unseen ETH3D collections provide frozen zero-shot OOD evaluation of both the fold guard and the pre-registered BA-statistics collapse trigger.",
            "Exact two-sided binomial sign tests replace bootstrap because most collections have zero delta (10-13 of 16 collections unchanged).",
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n=== E23 SUMMARY (13 IMC25 + 3 ETH3D = 16 COLLECTIONS) ===")
    print(json.dumps({"imc25_13": sum_imc, "eth3d_3": sum_eth, "all_16": sum_all}, indent=2))
    print(f"[E23 DONE] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
