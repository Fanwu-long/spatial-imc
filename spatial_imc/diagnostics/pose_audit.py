"""E17.2 — Diagnostic GT pose audit across COLMAP Clean BA and DA3 hypotheses.

IMPORTANT: Ground-truth poses from ``train_labels.csv`` are used **strictly for post-hoc
diagnostic auditing** — never for training, routing, or model selection.

Computes per-image median pairwise relative-rotation error (degrees) against GT w2c poses,
overall median / p90 / frac<1° / <5° / <10°, and bimodal folded-pose detection (e.g.
``church`` ~178° folded cluster).

Modes:
  - Single-target CLI: ``--dataset --scene (--model-dir | --transforms) --labels``
  - Batch 13-dataset audit: ``--batch-e09 --labels --out benchmarks/routing_study/pose_audit.json``
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def _parse_gt_poses(labels_csv: Path, dataset: str, scene: str | None = None) -> dict[str, tuple[np.ndarray, str]]:
    df = pd.read_csv(labels_csv)
    sub = df[df["dataset"] == dataset]
    if scene:
        sub = sub[sub["scene"] == scene]
    out: dict[str, tuple[np.ndarray, str]] = {}
    for _, row in sub.iterrows():
        rm_raw = str(row["rotation_matrix"]).strip()
        if not rm_raw or rm_raw.lower() == "nan":
            continue
        vals = [float(v) for v in rm_raw.split(";")]
        if len(vals) != 9 or not all(math.isfinite(v) for v in vals):
            continue
        out[str(row["image"])] = (np.asarray(vals, dtype=np.float64).reshape(3, 3), str(row["scene"]))
    return out


def _load_model_rots(model_dir: Path) -> dict[str, np.ndarray]:
    import pycolmap

    rec = pycolmap.Reconstruction(str(model_dir))
    rots: dict[str, np.ndarray] = {}
    for img in rec.images.values():
        if not img.has_pose:
            continue
        cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        rots[str(img.name)] = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
    return rots


def _load_transforms_rots(tr_path: Path) -> dict[str, np.ndarray]:
    gl_to_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    tr = json.loads(tr_path.read_text(encoding="utf-8"))
    rots: dict[str, np.ndarray] = {}
    for fr in tr["frames"]:
        c2w_cv = np.asarray(fr["transform_matrix"], dtype=np.float64).reshape(4, 4) @ gl_to_cv
        w2c_cv = np.linalg.inv(c2w_cv)
        rots[Path(fr["file_path"]).name] = w2c_cv[:3, :3]
    return rots


def audit_rotations(
    pred_rots: dict[str, np.ndarray],
    gt_rots: dict[str, tuple[np.ndarray, str]],
    *,
    filter_scene: str | None = None,
    bad_deg_threshold: float = 90.0,
) -> dict[str, Any]:
    """Compute pairwise relative-rotation errors (deg) per image and globally."""
    common = sorted(
        n for n in pred_rots
        if n in gt_rots and (filter_scene is None or gt_rots[n][1] == filter_scene)
    )
    if len(common) < 2:
        return {"n_common": len(common), "status": "insufficient_views"}

    # Align only per-pair relative rotations: R_ij^pred = R_i^pred (R_j^pred)^T
    rp = np.stack([pred_rots[n] for n in common], axis=0)  # (N, 3, 3)
    rg = np.stack([gt_rots[n][0] for n in common], axis=0)
    # Pairwise rotation error angle: acos((trace(R_pred_ij^T @ R_gt_ij) - 1) / 2)
    n = len(common)
    err_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        rel_p = rp[i] @ np.transpose(rp, (0, 2, 1))  # (N, 3, 3)
        rel_g = rg[i] @ np.transpose(rg, (0, 2, 1))
        tr = np.einsum("nij,nij->n", rel_p, rel_g)
        ang = np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))
        err_mat[i] = ang

    iu = np.triu_indices(n, k=1)
    pair_errs = err_mat[iu]
    per_img_med = {
        common[i]: round(float(np.median(np.delete(err_mat[i], i))), 3)
        for i in range(n)
    }
    med_vals = np.array(list(per_img_med.values()), dtype=np.float64)

    # Bimodal folded-pose detection: >=20% images with median error >= bad_deg_threshold (e.g. ~178 deg)
    bad_images = sorted(nm for nm, e in per_img_med.items() if e >= bad_deg_threshold)
    good_images = sorted(nm for nm, e in per_img_med.items() if e < bad_deg_threshold)
    bimodal = bool(len(bad_images) >= max(3, int(0.15 * n)) and len(good_images) >= max(3, int(0.15 * n)))

    return {
        "n_common": n,
        "median_deg": round(float(np.median(pair_errs)), 3),
        "p90_deg": round(float(np.percentile(pair_errs, 90)), 3),
        "frac_lt_1deg": round(float(np.mean(pair_errs < 1.0)), 4),
        "frac_lt_5deg": round(float(np.mean(pair_errs < 5.0)), 4),
        "frac_lt_10deg": round(float(np.mean(pair_errs < 10.0)), 4),
        "per_img_median_min_deg": round(float(np.min(med_vals)), 3),
        "per_img_median_max_deg": round(float(np.max(med_vals)), 3),
        "bimodal_folded": bimodal,
        "bad_deg_threshold": bad_deg_threshold,
        "n_bad_images": len(bad_images),
        "bad_images": bad_images,
        "good_images": good_images,
        "per_image_median_deg": per_img_med,
    }


def _largest_model_dir(models_root: Path) -> Path | None:
    if not models_root.is_dir():
        return None
    subs = sorted(p for p in models_root.iterdir() if p.is_dir())
    if not subs:
        return None
    # Pick model 0 if present, else largest by registered image count
    m0 = models_root / "0"
    if m0.is_dir():
        return m0
    return subs[0]


def _audit_da3_e09_candidate(dataset: str, e09_runs: Path) -> dict[str, np.ndarray] | None:
    # Load DA3 unposed transforms.json or npz if saved in e09 runs
    for rel in (
        f"{dataset}/naive_da3/transforms.json",
        f"{dataset}/da3_candidates/cluster_0/transforms.json",
    ):
        p = e09_runs / rel
        if p.is_file():
            return _load_transforms_rots(p)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--scene", type=str, default=None)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--transforms", type=Path, default=None)
    ap.add_argument("--labels", type=Path, default=get_settings().resolved_train_labels())
    ap.add_argument("--batch-e09", action="store_true")
    ap.add_argument("--e09-runs-dir", type=Path, default=get_settings().resolved_e09_root())
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks" / "routing_study" / "pose_audit.json")
    ap.add_argument("--church-excluded-out", type=Path, default=REPO / "benchmarks" / "routing_study" / "church_pose_excluded.json")
    args = ap.parse_args()

    if not args.batch_e09:
        assert args.dataset and (args.model_dir or args.transforms)
        gt = _parse_gt_poses(args.labels, args.dataset, args.scene)
        rots = _load_model_rots(args.model_dir) if args.model_dir else _load_transforms_rots(args.transforms)
        res = audit_rotations(rots, gt, filter_scene=args.scene)
        print(json.dumps({k: v for k, v in res.items() if k not in ("per_image_median_deg", "good_images")}, indent=2))
        return 0

    e09 = json.loads((REPO / "benchmarks" / "routing_study" / "e09_routing_study.json").read_text(encoding="utf-8"))
    dss = sorted(e09["per_dataset"].keys())
    clean_ba_results: dict[str, Any] = {}
    da3_ws_results: dict[str, Any] = {}

    for ds in dss:
        gt = _parse_gt_poses(args.labels, ds)
        m_dir = _largest_model_dir(args.e09_runs_dir / ds / "clean_ba" / "models")
        if m_dir is not None:
            rots = _load_model_rots(m_dir)
            # Determine dominant GT scene in model_0 so multi-scene collections audit cleanly
            sc_counts: dict[str, int] = {}
            for nm in rots:
                if nm in gt:
                    s = gt[nm][1]
                    sc_counts[s] = sc_counts.get(s, 0) + 1
            dom_scene = max(sc_counts, key=sc_counts.get) if sc_counts else None
            r = audit_rotations(rots, gt, filter_scene=dom_scene)
            r["dominant_scene"] = dom_scene
            r["model_dir_rel"] = f"clean_ba/models/{m_dir.name}"
            r["n_total_model_views"] = len(rots)
            clean_ba_results[ds] = r
            print(
                f"[AUDIT BA] {ds:34s} scene={str(dom_scene):18s} n={r.get('n_common',0):3d} "
                f"med={r.get('median_deg')} p90={r.get('p90_deg')} <1°={r.get('frac_lt_1deg')} "
                f"bimodal={r.get('bimodal_folded')} bad={r.get('n_bad_images')}",
                flush=True,
            )
        else:
            clean_ba_results[ds] = {"status": "missing_model"}

    # Audit known DA3-unposed 3DGS workspaces (E08b v2)
    ws_map = {
        "church": ("imc2023_theather_imc2024_church", "church", get_settings().runs_root / "gsplat_ws" / "church_clean_da3" / "transforms.json"),
        "baalshamin": ("imc2024_dioscuri_baalshamin", "baalshamin", get_settings().runs_root / "gsplat_ws" / "baalshamin_clean_da3" / "transforms.json"),
        "fountain": ("imc2023_haiper", "fountain", get_settings().runs_root / "gsplat_clean" / "fountain" / "transforms.json"),
    }
    for key, (ds, sc, tp) in ws_map.items():
        if tp.is_file():
            gt = _parse_gt_poses(args.labels, ds, sc)
            r = audit_rotations(_load_transforms_rots(tp), gt, filter_scene=sc)
            r["dataset"] = ds
            r["scene"] = sc
            r["source_transforms"] = tp.name
            da3_ws_results[key] = r
            print(
                f"[AUDIT DA3] {key:12s} n={r.get('n_common',0):3d} med={r.get('median_deg')} "
                f"<1°={r.get('frac_lt_1deg')} <5°={r.get('frac_lt_5deg')}",
                flush=True,
            )

    # Specifically save church_pose_excluded.json from clean_ba/models/0
    ch = clean_ba_results.get("imc2023_theather_imc2024_church", {})
    church_excl = {
        "note": "GT-pose diagnostic audit ONLY — never used for training/selection outside excluding folded cameras per E17.2/E18 protocol.",
        "dataset": "imc2023_theather_imc2024_church",
        "scene": "church",
        "model": ch.get("model_dir_rel"),
        "n_common": ch.get("n_common"),
        "median_deg": ch.get("median_deg"),
        "bimodal_folded": ch.get("bimodal_folded"),
        "bad_deg_threshold": ch.get("bad_deg_threshold"),
        "n_excluded_folded": ch.get("n_bad_images"),
        "excluded_images": ch.get("bad_images", []),
        "kept_images": ch.get("good_images", []),
    }
    args.church_excluded_out.parent.mkdir(parents=True, exist_ok=True)
    args.church_excluded_out.write_text(json.dumps(church_excl, indent=2), encoding="utf-8")

    # Summary distribution across 13 clean_ba models
    meds = [float(r["median_deg"]) for r in clean_ba_results.values() if isinstance(r.get("median_deg"), (int, float))]
    payload = {
        "schema_version": "1.0",
        "purpose": "Diagnostic pose audit against IMC25 GT poses (audit only; never used in training or model selection).",
        "labels_source": "train_labels.csv (w2c rotation_matrix)",
        "n_datasets": len(clean_ba_results),
        "clean_ba_median_deg_distribution": {
            "n_audited": len(meds),
            "min": round(float(np.min(meds)), 3) if meds else None,
            "q25": round(float(np.percentile(meds, 25)), 3) if meds else None,
            "median": round(float(np.median(meds)), 3) if meds else None,
            "q75": round(float(np.percentile(meds, 75)), 3) if meds else None,
            "max": round(float(np.max(meds)), 3) if meds else None,
        },
        "clean_ba_models0": {
            ds: {k: v for k, v in r.items() if k not in ("per_image_median_deg", "good_images")}
            for ds, r in clean_ba_results.items()
        },
        "da3_unposed_3dgs_workspaces": {
            k: {kk: vv for kk, vv in r.items() if kk not in ("per_image_median_deg", "good_images")}
            for k, r in da3_ws_results.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[POSE AUDIT DONE] -> {args.out}")
    print(f"[CHURCH EXCLUDED] n={church_excl['n_excluded_folded']}/{church_excl['n_common']} -> {args.church_excluded_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
