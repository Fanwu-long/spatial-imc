"""E28: Fixed GLOMAP 1.2.0 partitioned re-run on E24 + official-style fixed-threshold sensitivity audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from spatial_imc.config import get_settings
from spatial_imc.foundation.partition import partition_match_graph_to_clusters
from research.studies.e24_external import _models_dir_to_preds, _score_preds
from research.studies.external_baselines import run_glomap_partitioned_dataset

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PREREG = REPO / "experiments" / "E28_glomap_fix_and_sensitivity.json"
DEFAULT_E24_JSON = REPO / "benchmarks" / "routing_study" / "e24_external_validation.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e28_glomap_fix_and_e24_sensitivity.json"


def _recover_clusters_from_clean_db(clean_db: Path, image_names: list[str], fp: dict[str, Any]) -> list[list[str]]:
    """Recover connected clusters from cached E24 clean_ba/database.db (identical edges to V2)."""
    stride = 2147483647
    con = sqlite3.connect(str(clean_db))
    id_to_name = {int(iid): str(nm) for iid, nm in con.execute("SELECT image_id, name FROM images").fetchall()}
    edges: list[tuple[str, str]] = []
    weights: list[float] = []
    for pid, _rows in con.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0").fetchall():
        i1, i2 = int(pid) // stride, int(pid) % stride
        if i1 in id_to_name and i2 in id_to_name:
            n1, n2 = id_to_name[i1], id_to_name[i2]
            if n1 > n2:
                n1, n2 = n2, n1
            edges.append((n1, n2))
            weights.append(1.0)
    con.close()
    part = partition_match_graph_to_clusters(
        image_names,
        edges,
        weights,
        score_threshold=float(fp["edge_threshold"]),
        min_cluster_size=int(fp["partition_min_cluster_size"]),
        prune_weak_bridges=False,
        max_cluster_size=int(fp["partition_max_cluster_size"]),
        use_overlap=False,
    )
    return [list(c) for c in part.clusters]


def main(argv: list[str] | None = None) -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    ap.add_argument("--e24-json", type=Path, default=DEFAULT_E24_JSON)
    ap.add_argument("--e24-work", type=Path, default=s.e24_work_root or (s.runs_root / "e24_external" / "runs"))
    ap.add_argument("--metric-dir", type=Path, default=s.metric_dir or (s.data_root / "metric"))
    ap.add_argument("--glomap-bin", type=str, default=s.glomap_bin)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    prereg = json.loads(args.prereg.read_text(encoding="utf-8"))
    e24 = json.loads(args.e24_json.read_text(encoding="utf-8"))
    fp = e24["frozen_parameters"]
    cols: list[str] = list(prereg["frozen_parameters"]["datasets"])
    fixed_th_str: str = str(prereg["frozen_parameters"]["fixed_thresholds_sensitivity"])

    sys.path.insert(0, str(args.metric_dir))
    import metric as imc_metric  # noqa: E402

    per_collection: dict[str, Any] = {}
    total_failed_clusters = 0

    for col in cols:
        col_dir = args.e24_work / col
        dump_dir = col_dir / "dump"
        img_dir = dump_dir / "images"
        gt_df = pd.read_csv(dump_dir / "gt_labels.csv")
        th_rel_df = pd.read_csv(dump_dir / "thresholds.csv")
        th_fix_df = th_rel_df.copy()
        th_fix_df["thresholds"] = fixed_th_str
        image_names = sorted(gt_df["image"].tolist())
        clean_db = col_dir / "v2_clean_ba" / "database.db"
        clusters = _recover_clusters_from_clean_db(clean_db, image_names, fp)

        captured_preds: dict[str, Any] = {}

        def _scorer_rel(
            preds: Any,
            _c: str = col,
            _gt: Any = gt_df,
            _th: Any = th_rel_df,
            _cap: dict[str, Any] = captured_preds,
        ) -> dict[str, Any]:
            _cap["glomap_fixed"] = preds
            return _score_preds(preds, _c, _gt, _th, imc_metric)

        t0 = time.perf_counter()
        gl_fixed = run_glomap_partitioned_dataset(
            args.glomap_bin,
            clean_db,
            img_dir,
            clusters,
            col_dir / "glomap_part_e28_fixed",
            image_names,
            _scorer_rel,
            timeout_s=int(prereg["frozen_parameters"]["glomap_timeout_s"]),
        )
        elapsed_s = round(time.perf_counter() - t0, 2)
        total_failed_clusters += int(gl_fixed.get("failed_clusters") or 0)

        gl_fixed_under_fixed_th = (
            _score_preds(captured_preds["glomap_fixed"], col, gt_df, th_fix_df, imc_metric)
            if "glomap_fixed" in captured_preds
            else {"imc25": 0.0, "maa": 0.0, "clusterness": 0.0, "n_reg": 0}
        )

        # Threshold sensitivity on cached V0 / V1 / V2 models
        sens: dict[str, Any] = {}
        for arm, sub in (("V0_colmap_sift", "v0_sift/models"), ("V1_unpruned_ba", "v1_unpruned_ba/models"), ("V2_clean_ba", "v2_clean_ba/models")):
            mdir = col_dir / sub
            if mdir.is_dir():
                preds = _models_dir_to_preds(mdir, image_names)
                sc_fix = _score_preds(preds, col, gt_df, th_fix_df, imc_metric)
                sc_rel_orig = e24["per_collection"][col]["variants"][arm]["imc25"]
                sens[arm] = {
                    "relative_thresh_imc25": round(float(sc_rel_orig), 4),
                    "fixed_thresh_imc25": round(float(sc_fix["imc25"]), 4),
                    "delta_fixed_minus_rel": round(float(sc_fix["imc25"]) - float(sc_rel_orig), 4),
                }
        sens["GLOMAP_partitioned_fixed"] = {
            "relative_thresh_imc25": round(float(gl_fixed.get("imc25") or 0.0), 4),
            "fixed_thresh_imc25": round(float(gl_fixed_under_fixed_th["imc25"]), 4),
            "delta_fixed_minus_rel": round(
                float(gl_fixed_under_fixed_th["imc25"]) - float(gl_fixed.get("imc25") or 0.0), 4
            ),
        }

        per_collection[col] = {
            "n_clusters": len(clusters),
            "cluster_sizes": [len(c) for c in clusters],
            "glomap_clean_e24_orig": e24["per_collection"][col]["variants"]["GLOMAP_clean"]["imc25"],
            "glomap_partitioned_e24_buggy": e24["per_collection"][col]["variants"]["GLOMAP_partitioned"]["imc25"],
            "glomap_partitioned_fixed": {
                "imc25": round(float(gl_fixed.get("imc25") or 0.0), 4),
                "maa": round(float(gl_fixed.get("maa") or 0.0), 4),
                "clusterness": round(float(gl_fixed.get("clusterness") or 0.0), 4),
                "registered": int(gl_fixed.get("registered") or 0),
                "n_models": int(gl_fixed.get("n_models") or 0),
                "failed_clusters": int(gl_fixed.get("failed_clusters") or 0),
                "status": str(gl_fixed.get("status") or "unknown"),
                "elapsed_s": elapsed_s,
            },
            "threshold_sensitivity": sens,
        }
        print(
            f"[E28] {col:30s} GL_clean={per_collection[col]['glomap_clean_e24_orig']:6.2f} "
            f"GL_part_buggy={per_collection[col]['glomap_partitioned_e24_buggy']:6.2f} -> "
            f"GL_part_fixed={per_collection[col]['glomap_partitioned_fixed']['imc25']:6.2f} "
            f"(failed={per_collection[col]['glomap_partitioned_fixed']['failed_clusters']}, {elapsed_s}s)",
            flush=True,
        )

    gl_clean_macro = round(float(np.mean([per_collection[c]["glomap_clean_e24_orig"] for c in cols])), 4)
    gl_buggy_macro = round(float(np.mean([per_collection[c]["glomap_partitioned_e24_buggy"] for c in cols])), 4)
    gl_fixed_macro = round(float(np.mean([per_collection[c]["glomap_partitioned_fixed"]["imc25"] for c in cols])), 4)

    sens_macros: dict[str, Any] = {}
    for arm in ("V0_colmap_sift", "V1_unpruned_ba", "V2_clean_ba", "GLOMAP_partitioned_fixed"):
        rel_m = float(np.mean([per_collection[c]["threshold_sensitivity"][arm]["relative_thresh_imc25"] for c in cols]))
        fix_m = float(np.mean([per_collection[c]["threshold_sensitivity"][arm]["fixed_thresh_imc25"] for c in cols]))
        sens_macros[arm] = {
            "relative_thresh_macro": round(rel_m, 4),
            "fixed_thresh_macro": round(fix_m, 4),
            "delta_fixed_minus_rel": round(fix_m - rel_m, 4),
        }

    gate_passed = (
        len(cols) == 5
        and gl_fixed_macro > 28.22
        and total_failed_clusters == 0
    )

    payload = {
        "schema_version": "1.0",
        "experiment_id": prereg["id"],
        "preregistration_file": "experiments/E28_glomap_fix_and_sensitivity.json",
        "root_cause_fixed": (
            "In E24, _extract_cluster_sqlite_db deleted non-contiguous camera_id/image_id rows from COLMAP 3.12+ "
            "SQLite databases, triggering 'Check failed: existing_rig.RefSensorId() == rig.RefSensorId()' (exit "
            "0xC0000409) in GLOMAP 1.2.0. Rebuilding contiguous 1..N IDs via pycolmap.Database.open eliminates the crash."
        ),
        "summary": {
            "n_collections": len(cols),
            "glomap_clean_macro": gl_clean_macro,
            "glomap_partitioned_buggy_macro": gl_buggy_macro,
            "glomap_partitioned_fixed_macro": gl_fixed_macro,
            "delta_glomap_fixed_vs_clean": round(gl_fixed_macro - gl_clean_macro, 4),
            "delta_glomap_fixed_vs_buggy": round(gl_fixed_macro - gl_buggy_macro, 4),
            "glomap_fixed_failed_clusters": int(total_failed_clusters),
            "threshold_sensitivity_macros": sens_macros,
            "preregistered_gate_all_passed": bool(gate_passed),
            "preregistered_verdict": "accepted" if gate_passed else "rejected",
        },
        "per_collection": per_collection,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n=== E28 SUMMARY ===")
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
