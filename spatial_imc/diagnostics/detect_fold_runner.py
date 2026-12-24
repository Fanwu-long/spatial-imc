"""GT-free rotational fold detector CLI runner (delegates to ``spatial_imc.diagnostics.fold``).

IMPORTANT: This module is **100% GT-free** — it never imports, reads, or references
``train_labels.csv`` or any ground-truth pose file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from spatial_imc.config import get_settings
from spatial_imc.diagnostics.fold import (
    COLMAP_PAIR_ID_STRIDE,
    _camera_k_dist,
    _max_submodel_overlap,
    detect_fold_for_model,
    enumerate_rotation_loops as _enumerate_loops,
    normalized_cut_fold_bipartition,
    rot_angle_deg as _rot_angle_deg,
)

REPO = Path(__file__).resolve().parents[2]


def rank_reconstruction_dirs_gt_free(
    models_dir: Path,
    db_path: Path | None = None,
    *,
    max_loop_len: int = 4,
    max_l4_cycles: int = 2500,
) -> list[tuple[str, bool, int]]:
    """Rank COLMAP sub-model dirs preferring unfolded models over larger folded ones."""
    import pycolmap

    entries: list[tuple[str, bool, int, int]] = []
    if not models_dir.is_dir():
        return []
    for sub in sorted(models_dir.iterdir()):
        if not sub.is_dir():
            continue
        try:
            rec = pycolmap.Reconstruction(str(sub))
            n_img = len(rec.images)
            n_pts = len(rec.points3D)
        except Exception:
            continue
        folded = False
        if db_path is not None and db_path.is_file() and n_img >= 10:
            res = detect_fold_for_model(
                db_path, sub, max_loop_len=max_loop_len, max_l4_cycles=max_l4_cycles
            )
            folded = bool(res["fold_detected"])
        entries.append((sub.name, folded, n_img, n_pts))
    entries.sort(key=lambda x: (1 if x[1] else 0, -x[2], -x[3], x[0]))
    return [(name, folded, n_img) for name, folded, n_img, _ in entries]


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--e09-runs-dir", type=Path, default=get_settings().resolved_e09_root())
    ap.add_argument("--e09-json", type=Path, default=REPO / "benchmarks" / "routing_study" / "e09_routing_study.json")
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks" / "routing_study" / "fold_audit.json")
    ap.add_argument("--max-loop-len", type=int, default=4)
    ap.add_argument("--max-l4-cycles", type=int, default=2500)
    args = ap.parse_args()

    e09 = json.loads(args.e09_json.read_text(encoding="utf-8"))
    dss = sorted(e09["per_dataset"].keys())
    per_ds: dict[str, Any] = {}
    for ds in dss:
        db = args.e09_runs_dir / ds / "clean_ba" / "database.db"
        m0 = args.e09_runs_dir / ds / "clean_ba" / "models" / "0"
        if not db.is_file() or not m0.is_dir():
            per_ds[ds] = {"status": "missing_artifacts"}
            continue
        res = detect_fold_for_model(db, m0, max_loop_len=args.max_loop_len, max_l4_cycles=args.max_l4_cycles)
        per_ds[ds] = {k: v for k, v in res.items() if k != "good_images"}
        sp = res["spectral"]
        print(
            f"[FOLD AUDIT] {ds:34s} n={res['n_images']:3d} max_lp={res['max_loop_residual_deg']:6.1f}° "
            f"gap={sp.get('ang_gap_deg', 0):5.1f}° e_r={sp.get('reproj_err_ratio', 1):.2f} "
            f"ov={res['max_submodel_overlap']:2d} bad_e={res['n_bad_edges']:3d} "
            f"pred={res['n_folded_pred']:2d} det={res['fold_detected']}",
            flush=True,
        )

    payload = {
        "schema_version": "1.2",
        "gt_free": True,
        "method": "Zach CVPR 2010 loop constraints (L<=4) + BA-vs-E consistency + pure error-weighted normalized-cut bipartition (delegated to spatial_imc.diagnostics.fold)",
        "thresholds": {
            "min_loop_res_deg": 140.0,
            "min_cross_ang_deg": 20.0,
            "min_ang_gap_deg": 15.0,
            "min_part_frac": "max(5, N//6)",
        },
        "n_datasets": len(per_ds),
        "n_folded_datasets_detected": sum(1 for r in per_ds.values() if r.get("fold_detected")),
        "per_dataset": per_ds,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[FOLD AUDIT DONE] -> {args.out} (detected {payload['n_folded_datasets_detected']}/{payload['n_datasets']})")
    return 0


__all__ = [
    "COLMAP_PAIR_ID_STRIDE",
    "_camera_k_dist",
    "_enumerate_loops",
    "_max_submodel_overlap",
    "_rot_angle_deg",
    "detect_fold_for_model",
    "main",
    "normalized_cut_fold_bipartition",
    "rank_reconstruction_dirs_gt_free",
]

if __name__ == "__main__":
    raise SystemExit(main())
