"""E27: Sub-model-to-image assignment falsification audit (harness vs. hloc vs. creation order vs. IMC25 baseline)."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from spatial_imc.config import get_settings

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PREREG = REPO / "experiments" / "E27_submodel_selection.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e27_submodel_selection.json"


def _load_models(models_dir: Path) -> list[tuple[int, int, int, Path, Any]]:
    """Load all COLMAP sub-models returning (model_idx, num_reg, num_pts, path, rec)."""
    import pycolmap

    out: list[tuple[int, int, int, Path, Any]] = []
    if not models_dir.is_dir():
        return out
    for d in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        if not (d / "images.bin").is_file():
            continue
        try:
            rec = pycolmap.Reconstruction(str(d))
            n_reg = int(rec.num_reg_images())
            if n_reg <= 0:
                continue
            mid = int(d.name) if d.name.isdigit() else 999999
            out.append((mid, n_reg, int(rec.num_points3D()), d, rec))
        except Exception:
            continue
    return out


def assign_images(
    models: list[tuple[int, int, int, Path, Any]],
    strategy: str,
) -> tuple[dict[str, tuple[str, np.ndarray, np.ndarray]], dict[str, int]]:
    """Assign each registered image to a single cluster under the requested strategy."""
    assigned: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    counts_by_model: dict[str, int] = {}

    if strategy == "a_harness_largest_first":
        ordered = sorted(models, key=lambda x: (-x[1], -x[2], x[3].name))
        overwrite = False
    elif strategy == "b_hloc_single_largest":
        ordered = sorted(models, key=lambda x: (-x[1], x[0]))[:1]
        overwrite = False
    elif strategy == "c_first_registered_order":
        ordered = sorted(models, key=lambda x: (x[0], x[3].name))
        overwrite = False
    elif strategy == "d_imc25_baseline_last_overwrite":
        ordered = sorted(models, key=lambda x: (x[0], x[3].name))
        overwrite = True
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    source_model: dict[str, str] = {}
    for c_idx, (mid, _, _, _, rec) in enumerate(ordered):
        cluster_name = f"cluster_{c_idx}"
        m_label = f"model_{mid}"
        for img in rec.images.values():
            if not img.has_pose:
                continue
            if overwrite or img.name not in assigned:
                cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
                assigned[img.name] = (
                    cluster_name,
                    np.asarray(cfw.rotation.matrix(), dtype=np.float64),
                    np.asarray(cfw.translation, dtype=np.float64),
                )
                source_model[img.name] = m_label

    for m_label in source_model.values():
        counts_by_model[m_label] = counts_by_model.get(m_label, 0) + 1
    return assigned, dict(sorted(counts_by_model.items()))


def _score_assignment(
    assigned: dict[str, tuple[str, np.ndarray, np.ndarray]],
    dataset_name: str,
    gt_ds: pd.DataFrame,
    th_ds: pd.DataFrame,
    imc_metric: Any,
    tmp_dir: Path,
) -> dict[str, float]:
    rows = []
    for _, row in gt_ds.iterrows():
        img_name = row["image"]
        if img_name in assigned:
            sc, r_mat, t_vec = assigned[img_name]
            r_str = ";".join(f"{v:.8f}" for v in r_mat.reshape(-1))
            t_str = ";".join(f"{v:.8f}" for v in t_vec.reshape(-1))
        else:
            sc = "outliers"
            r_str = ";".join(["nan"] * 9)
            t_str = ";".join(["nan"] * 3)
        rows.append(
            {
                "dataset": dataset_name,
                "scene": sc,
                "image": img_name,
                "rotation_matrix": r_str,
                "translation_vector": t_str,
            }
        )
    gt_p = tmp_dir / f"{dataset_name}_gt.csv"
    pr_p = tmp_dir / f"{dataset_name}_pred.csv"
    th_p = tmp_dir / f"{dataset_name}_th.csv"
    gt_ds.to_csv(gt_p, index=False)
    pd.DataFrame(rows).to_csv(pr_p, index=False)
    th_ds.to_csv(th_p, index=False)
    buf = io.StringIO()
    with redirect_stdout(buf):
        res = imc_metric.score(gt_csv=str(gt_p), user_csv=str(pr_p), thresholds_csv=str(th_p), verbose=True)
    imc_val = float(res[0][0]) if isinstance(res, (tuple, list)) else float(res)
    out_txt = buf.getvalue()
    m_maa = re.search(r"mAA=([0-9.]+)%", out_txt)
    m_cl = re.search(r"clusterness=([0-9.]+)%", out_txt)
    maa_val = float(m_maa.group(1)) if m_maa else 0.0
    cl_val = float(m_cl.group(1)) if m_cl else 0.0
    return {
        "imc25": round(imc_val, 4),
        "maa": round(maa_val, 4),
        "clusterness": round(cl_val, 4),
        "registered_images": len(assigned),
        "total_images": int(len(gt_ds)),
    }


def main(argv: list[str] | None = None) -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    ap.add_argument("--e09-root", type=Path, default=s.e09_root or (s.runs_root / "e09"))
    ap.add_argument("--raw-dir", type=Path, default=s.raw_dir or (s.data_root / "raw"))
    ap.add_argument("--metric-dir", type=Path, default=s.metric_dir or (s.data_root / "metric"))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    prereg = json.loads(args.prereg.read_text(encoding="utf-8"))
    datasets: list[str] = list(prereg["frozen_parameters"]["datasets"])
    strategies: list[str] = list(prereg["frozen_parameters"]["strategies"])

    sys.path.insert(0, str(args.metric_dir))
    import metric as imc_metric  # noqa: E402

    gt_all = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_all = pd.read_csv(args.raw_dir / "train_thresholds.csv")

    per_dataset: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for ds in datasets:
            models_dir = args.e09_root / ds / "clean_ba" / "models"
            models = _load_models(models_dir)
            by_mid = {
                mid: {im.name for im in rec.images.values() if im.has_pose}
                for mid, _, _, _, rec in models
            }
            ov_0_1 = len(by_mid.get(0, set()) & by_mid.get(1, set()))
            ov_0_2 = len(by_mid.get(0, set()) & by_mid.get(2, set()))
            gt_ds = gt_all[gt_all["dataset"] == ds].copy()
            th_ds = th_all[th_all["dataset"] == ds].copy()

            strat_out: dict[str, Any] = {}
            for st in strategies:
                assigned, counts = assign_images(models, st)
                scored = _score_assignment(assigned, ds, gt_ds, th_ds, imc_metric, tmp_dir)
                m0_imgs = by_mid.get(0, set())
                m1_imgs = by_mid.get(1, set())
                ov_imgs = m0_imgs & m1_imgs
                # Count how many of the m0∩m1 overlapping cameras ended up assigned to model_0
                assigned_from_m0 = int(counts.get("model_0", 0))
                # Determine exact overlap attribution by comparing assigned cluster poses to model_0
                ov_to_m0 = 0
                if ov_imgs:
                    rec0 = next((r for mid, _, _, _, r in models if mid == 0), None)
                    if rec0 is not None:
                        r0_map = {}
                        for im in rec0.images.values():
                            if im.has_pose:
                                cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
                                r0_map[im.name] = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
                        for nm in ov_imgs:
                            if nm in assigned and nm in r0_map:
                                if float(np.max(np.abs(assigned[nm][1] - r0_map[nm]))) < 1e-6:
                                    ov_to_m0 += 1
                strat_out[st] = {
                    **scored,
                    "assigned_from_model_0": assigned_from_m0,
                    "overlap_m0_m1_assigned_to_model_0": ov_to_m0,
                    "overlap_m0_m1_total": len(ov_imgs),
                    "counts_by_model": counts,
                }

            per_dataset[ds] = {
                "n_submodels": len(models),
                "total_images": int(len(gt_ds)),
                "top_submodels": [
                    {"model_idx": mid, "num_reg_images": nr, "num_points3d": np3}
                    for mid, nr, np3, _, _ in sorted(models, key=lambda x: x[0])[:6]
                ],
                "overlap_m0_m1": ov_0_1,
                "overlap_m0_m2": ov_0_2,
                "strategies": strat_out,
            }

    # Summarize mean IMC25 per strategy & evaluate pre-registered falsification criterion
    mean_imc25 = {
        st: round(float(np.mean([per_dataset[ds]["strategies"][st]["imc25"] for ds in datasets])), 4)
        for st in strategies
    }
    b_avoids_both = all(
        per_dataset[ds]["strategies"]["b_hloc_single_largest"]["overlap_m0_m1_assigned_to_model_0"] == 0
        for ds in datasets
    )
    c_avoids_both = all(
        per_dataset[ds]["strategies"]["c_first_registered_order"]["overlap_m0_m1_assigned_to_model_0"] == 0
        for ds in datasets
    )
    d_avoids_both = all(
        per_dataset[ds]["strategies"]["d_imc25_baseline_last_overwrite"]["overlap_m0_m1_assigned_to_model_0"] == 0
        for ds in datasets
    )

    payload = {
        "schema_version": "1.0",
        "experiment_id": prereg["id"],
        "preregistration_file": "experiments/E27_submodel_selection.json",
        "upstream_code_references": prereg["upstream_code_references"],
        "summary": {
            "n_datasets_evaluated": len(datasets),
            "overlap_amy_m0_m1": per_dataset["amy_gardens"]["overlap_m0_m1"],
            "overlap_church_m0_m1": per_dataset["imc2023_theather_imc2024_church"]["overlap_m0_m1"],
            "mean_imc25_by_strategy": mean_imc25,
            "b_hloc_avoids_folded_m0": b_avoids_both,
            "c_first_registered_avoids_folded_m0": c_avoids_both,
            "d_imc25_baseline_overwrite_avoids_folded_m0": d_avoids_both,
            "both_b_and_c_avoid_problem": bool(b_avoids_both and c_avoids_both),
        },
        "per_dataset": per_dataset,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    for ds in datasets:
        print(f"\n=== {ds} (overlap m0∩m1={per_dataset[ds]['overlap_m0_m1']}) ===")
        for st in strategies:
            r = per_dataset[ds]["strategies"][st]
            print(
                f"  {st:34s} IMC25={r['imc25']:6.2f}  mAA={r['maa']:6.2f}  "
                f"Clust={r['clusterness']:6.2f}  reg={r['registered_images']:3d}/{r['total_images']}  "
                f"ov->m0={r['overlap_m0_m1_assigned_to_model_0']}/{r['overlap_m0_m1_total']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
