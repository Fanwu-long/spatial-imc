"""E31: Drop-Set Clique-Contamination OOD-Safe Pruner study across all 25 collections (pure CPU).

Calls the production ``compute_drop_set_clique_contamination`` function in
``spatial_imc.graph_ml.edge_pruner`` on every cached unpruned-vs-pruned match
graph across:
  - IMC25 train (13 collections, 1,945 images): strict 13-fold LODO selection of tau_clq
  - ETH3D OOD (3 collections, 294 images): retrospective external transfer
  - External E24 (5 collections, 464 images): retrospective external transfer
  - Pure Hardware-GT E29 (4 collections, 384 images): retrospective external transfer

Also records the exact Phase 0 sensitivity plateau over tau_clq in [0.40, 0.80],
exact two-sided binomial sign tests, and CPU runtime overhead (ms).
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from math import comb
from pathlib import Path
import sqlite3
import time
from typing import Any

import numpy as np

from research.studies.e30_loop_triggered_dpp import (
    E24_COLLECTIONS,
    E29_COLLECTIONS,
    ETH3D_COLLECTIONS,
    IMC25_DATASETS,
)
from spatial_imc.config import get_settings
from spatial_imc.diagnostics._fold.constants import COLMAP_PAIR_ID_STRIDE
from spatial_imc.graph_ml.edge_pruner import (
    CLIQUE_GUARD_DEFAULTS,
    EdgeObservation,
    compute_drop_set_clique_contamination,
)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PREREG = REPO / "experiments" / "E31_clique_contamination_ood_pruner.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e31_clique_ood_pruner.json"


def _exact_sign_test(deltas: list[float], tol: float = 1e-6) -> dict[str, Any]:
    n_pos = sum(1 for d in deltas if d > tol)
    n_neg = sum(1 for d in deltas if d < -tol)
    n_tie = len(deltas) - n_pos - n_neg
    n_nz = n_pos + n_neg
    if n_nz == 0:
        p = 1.0
    else:
        k = min(n_pos, n_neg)
        p = min(1.0, 2.0 * sum(comb(n_nz, i) for i in range(k + 1)) / (2 ** n_nz))
    return {
        "n_collections": len(deltas),
        "delta_mean": round(float(np.mean(deltas)), 4) if deltas else 0.0,
        "n_improved": n_pos,
        "n_hurt": n_neg,
        "n_tied": n_tie,
        "n_nonzero": n_nz,
        "exact_sign_test_p_two_sided": round(float(p), 6),
    }


def _load_db_edge_observations(
    dataset_name: str, v1_db: Path, v2_db: Path
) -> tuple[list[EdgeObservation], np.ndarray]:
    """Load verified V1 edges as ``EdgeObservation`` records and boolean V2 keep-mask."""
    with closing(sqlite3.connect(str(v1_db))) as con:
        id2n = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        raw_map: dict[tuple[str, str], int] = {}
        for pid, nrows in con.execute("SELECT pair_id, rows FROM matches WHERE rows > 0").fetchall():
            i0, i1 = int(pid) // COLMAP_PAIR_ID_STRIDE, int(pid) % COLMAP_PAIR_ID_STRIDE
            n0, n1 = id2n.get(i0), id2n.get(i1)
            if n0 and n1:
                a, b = (n0, n1) if n0 < n1 else (n1, n0)
                raw_map[(a, b)] = int(nrows)
        v1_edges: dict[tuple[str, str], tuple[int, int]] = {}
        for pid, nrows in con.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0").fetchall():
            i0, i1 = int(pid) // COLMAP_PAIR_ID_STRIDE, int(pid) % COLMAP_PAIR_ID_STRIDE
            n0, n1 = id2n.get(i0), id2n.get(i1)
            if n0 and n1:
                a, b = (n0, n1) if n0 < n1 else (n1, n0)
                v1_edges[(a, b)] = (int(nrows), max(int(nrows), raw_map.get((a, b), int(nrows))))

    v2_keys: set[tuple[str, str]] = set()
    with closing(sqlite3.connect(str(v2_db))) as con:
        id2n2 = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        for pid, _nrows in con.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0").fetchall():
            i0, i1 = int(pid) // COLMAP_PAIR_ID_STRIDE, int(pid) % COLMAP_PAIR_ID_STRIDE
            n0, n1 = id2n2.get(i0), id2n2.get(i1)
            if n0 and n1:
                a, b = (n0, n1) if n0 < n1 else (n1, n0)
                v2_keys.add((a, b))

    obs: list[EdgeObservation] = []
    keep: list[bool] = []
    for (a, b), (inl, raw) in sorted(v1_edges.items()):
        obs.append(
            EdgeObservation(
                dataset=dataset_name,
                image0=a,
                image1=b,
                raw_matches=raw,
                inliers=inl,
                conf_mean=0.0,
                conf_median=0.0,
                conf_p90=0.0,
                conf_std=0.0,
                spatial_spread_0=0.0,
                spatial_spread_1=0.0,
                visual_cosine=0.0,
                geom_config=2,
            )
        )
        keep.append((a, b) in v2_keys)
    return obs, np.asarray(keep, dtype=bool)


def _load_reference_v1_v2(repo: Path) -> dict[str, tuple[float, float]]:
    e09 = json.loads((repo / "benchmarks/routing_study/e09_routing_study.json").read_text(encoding="utf-8"))
    e21 = json.loads((repo / "benchmarks/routing_study/e21_eth3d_ood.json").read_text(encoding="utf-8"))
    e24 = json.loads((repo / "benchmarks/routing_study/e24_external_validation.json").read_text(encoding="utf-8"))
    e29 = json.loads((repo / "benchmarks/routing_study/e29_hardware_gt.json").read_text(encoding="utf-8"))

    v1v2: dict[str, tuple[float, float]] = {}
    for d, r in e09["per_dataset"].items():
        v1v2[d] = (float(r["variants"]["V1_unpruned_ba"]["imc25"]), float(r["variants"]["V2_clean_ba"]["imc25"]))
    for d, r in e21["per_collection"].items():
        v1v2[d] = (float(r["variants"]["V1_unpruned_ba"]["imc25"]), float(r["variants"]["V2_clean_ba"]["imc25"]))
    for d, r in e24["per_collection"].items():
        v1v2[d] = (float(r["variants"]["V1_unpruned_ba"]["imc25"]), float(r["variants"]["V2_clean_ba"]["imc25"]))
    for d, r in e29["per_collection_hwgt"].items():
        v1v2[d] = (float(r["scores"]["V1_unpruned_ba"]["imc25"]), float(r["scores"]["V2_clean_ba"]["imc25"]))
    return v1v2


def main(argv: list[str] | None = None) -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    ap.add_argument("--e09-root", type=Path, default=s.e09_root or (s.runs_root / "e09"))
    ap.add_argument("--e21-work", type=Path, default=s.e21_root or (s.runs_root / "e21_eth3d_ood" / "runs"))
    ap.add_argument("--e24-work", type=Path, default=s.e24_work_root or (s.runs_root / "e24_external" / "runs"))
    ap.add_argument("--e29-work", type=Path, default=s.runs_root / "e29_hwgt" / "runs")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    prereg = json.loads(args.prereg.read_text(encoding="utf-8"))
    fp = prereg["frozen_parameters"]
    j_min = float(fp["clique_min_jaccard"])
    t_min = int(fp["clique_min_common_neighbors"])
    min_drop = float(fp["min_drop_frac"])
    grid = [float(x) for x in fp["lodo_candidate_grid"]]
    default_tau = float(fp["default_max_clique_contamination"])

    v1v2 = _load_reference_v1_v2(REPO)
    db_specs: list[tuple[str, str, Path, Path]] = []
    for ds in IMC25_DATASETS:
        db_specs.append(("imc25", ds, args.e09_root / ds / "unpruned_ba" / "database.db", args.e09_root / ds / "clean_ba" / "database.db"))
    for col in ETH3D_COLLECTIONS:
        b = args.e21_work / col
        db_specs.append(("eth3d", col, b / "v1_unpruned_ba" / "database.db", b / "v2_clean_ba" / "database.db"))
    for col in E24_COLLECTIONS:
        b = args.e24_work / col
        db_specs.append(("e24", col, b / "v1_unpruned_ba" / "database.db", b / "v2_clean_ba" / "database.db"))
    for col in E29_COLLECTIONS:
        b = args.e29_work / col
        db_specs.append(("e29_hwgt", col, b / "v1_unpruned_ba" / "database.db", b / "v2_clean_ba" / "database.db"))

    per_col: dict[str, dict[str, Any]] = {}
    overheads_ms: list[float] = []
    for suite, name, v1_db, v2_db in db_specs:
        obs, keep_mask = _load_db_edge_observations(name, v1_db, v2_db)
        t0 = time.perf_counter()
        stats = compute_drop_set_clique_contamination(
            obs, keep_mask, clique_min_jaccard=j_min, clique_min_common_neighbors=t_min
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        overheads_ms.append(ms)
        v1_sc, v2_sc = v1v2[name]
        skip_default = bool(stats["drop_frac"] >= min_drop and stats["clique_contamination"] >= default_tau)
        cg_sc = v1_sc if skip_default else v2_sc
        per_col[name] = {
            "suite": suite,
            **stats,
            "guard_overhead_ms": ms,
            "v1_unpruned_imc25": round(v1_sc, 4),
            "v2_clean_ba_imc25": round(v2_sc, 4),
            "clique_guard_default_skip": skip_default,
            "clique_guard_default_imc25": round(cg_sc, 4),
            "delta_vs_v2": round(cg_sc - v2_sc, 4),
            "delta_vs_v1": round(cg_sc - v1_sc, 4),
        }

    # Strict 13-fold IMC25 LODO threshold selection
    lodo_per_ds: dict[str, dict[str, Any]] = {}
    lodo_scores: list[float] = []
    tau_counts: dict[str, int] = {}
    for hold in IMC25_DATASETS:
        train = [d for d in IMC25_DATASETS if d != hold]
        best_tau = grid[0]
        best_val = -1.0
        for tau in grid:
            vals = [
                per_col[d]["v1_unpruned_imc25"]
                if (per_col[d]["drop_frac"] >= min_drop and per_col[d]["clique_contamination"] >= tau)
                else per_col[d]["v2_clean_ba_imc25"]
                for d in train
            ]
            m = float(np.mean(vals))
            if m > best_val + 1e-9:
                best_val = m
                best_tau = tau
        tk = f"{best_tau:.2f}"
        tau_counts[tk] = tau_counts.get(tk, 0) + 1
        h = per_col[hold]
        h_skip = bool(h["drop_frac"] >= min_drop and h["clique_contamination"] >= best_tau)
        h_sc = h["v1_unpruned_imc25"] if h_skip else h["v2_clean_ba_imc25"]
        lodo_scores.append(h_sc)
        lodo_per_ds[hold] = {
            "selected_tau_clq": best_tau,
            "train_12_macro": round(best_val, 4),
            "holdout_skip": h_skip,
            "holdout_imc25": round(h_sc, 4),
            "delta_vs_v2": round(h_sc - h["v2_clean_ba_imc25"], 4),
            "delta_vs_v1": round(h_sc - h["v1_unpruned_imc25"], 4),
        }

    # Sensitivity curve across candidate grid
    sensitivity: dict[str, dict[str, float]] = {}
    for tau in grid:
        def _macro_for(names: list[str], t: float = tau) -> float:
            return round(
                float(
                    np.mean(
                        [
                            per_col[d]["v1_unpruned_imc25"]
                            if (per_col[d]["drop_frac"] >= min_drop and per_col[d]["clique_contamination"] >= t)
                            else per_col[d]["v2_clean_ba_imc25"]
                            for d in names
                        ]
                    )
                ),
                4,
            )

        ext12 = ETH3D_COLLECTIONS + E24_COLLECTIONS + E29_COLLECTIONS
        sensitivity[f"{tau:.2f}"] = {
            "imc25_13": _macro_for(IMC25_DATASETS),
            "eth3d_3": _macro_for(ETH3D_COLLECTIONS),
            "e24_5": _macro_for(E24_COLLECTIONS),
            "hwgt_4": _macro_for(E29_COLLECTIONS),
            "ext12": _macro_for(ext12),
            "all25": _macro_for(IMC25_DATASETS + ext12),
        }

    # Suite summaries at LODO-modal tau = 0.45 (and strict LODO for IMC25)
    ext12_names = ETH3D_COLLECTIONS + E24_COLLECTIONS + E29_COLLECTIONS
    all25_names = IMC25_DATASETS + ext12_names

    def _suite_summary(names: list[str], use_lodo: bool = False) -> dict[str, Any]:
        v1s = [per_col[d]["v1_unpruned_imc25"] for d in names]
        v2s = [per_col[d]["v2_clean_ba_imc25"] for d in names]
        cgs = [lodo_per_ds[d]["holdout_imc25"] if use_lodo else per_col[d]["clique_guard_default_imc25"] for d in names]
        n_skips = sum(
            1 for d in names if (lodo_per_ds[d]["holdout_skip"] if use_lodo else per_col[d]["clique_guard_default_skip"])
        )
        return {
            "n_collections": len(names),
            "n_skipped_to_unpruned": n_skips,
            "v1_unpruned_macro": round(float(np.mean(v1s)), 4),
            "v2_clean_ba_macro": round(float(np.mean(v2s)), 4),
            "clique_guard_macro": round(float(np.mean(cgs)), 4),
            "delta_vs_v2": round(float(np.mean([c - b for c, b in zip(cgs, v2s)])), 4),
            "delta_vs_v1": round(float(np.mean([c - a for c, a in zip(cgs, v1s)])), 4),
            "sign_test_vs_v2": _exact_sign_test([c - b for c, b in zip(cgs, v2s)]),
            "sign_test_vs_v1": _exact_sign_test([c - a for c, a in zip(cgs, v1s)]),
        }

    s_imc_lodo = _suite_summary(IMC25_DATASETS, use_lodo=True)
    s_imc_def = _suite_summary(IMC25_DATASETS, use_lodo=False)
    s_eth3d = _suite_summary(ETH3D_COLLECTIONS)
    s_e24 = _suite_summary(E24_COLLECTIONS)
    s_hwgt = _suite_summary(E29_COLLECTIONS)
    s_ext12 = _suite_summary(ext12_names)
    s_all25 = _suite_summary(all25_names)

    med_ms = round(float(np.median(overheads_ms)), 3)
    max_ms = round(float(np.max(overheads_ms)), 3)

    gate_metrics = {
        "imc25_13_lodo_macro": s_imc_lodo["clique_guard_macro"],
        "imc25_13_default_045_macro": s_imc_def["clique_guard_macro"],
        "imc25_13_lodo_delta_vs_v2": s_imc_lodo["delta_vs_v2"],
        "imc25_13_lodo_delta_vs_v1": s_imc_lodo["delta_vs_v1"],
        "eth3d_3_macro": s_eth3d["clique_guard_macro"],
        "eth3d_3_delta_vs_v2": s_eth3d["delta_vs_v2"],
        "e24_5_macro": s_e24["clique_guard_macro"],
        "e24_5_delta_vs_v2": s_e24["delta_vs_v2"],
        "hwgt_4_macro": s_hwgt["clique_guard_macro"],
        "hwgt_4_delta_vs_v2": s_hwgt["delta_vs_v2"],
        "ext12_macro": s_ext12["clique_guard_macro"],
        "ext12_delta_vs_v2": s_ext12["delta_vs_v2"],
        "ext12_delta_vs_v1": s_ext12["delta_vs_v1"],
        "ext12_n_hurt_vs_v2": s_ext12["sign_test_vs_v2"]["n_hurt"],
        "ext12_sign_test_p_vs_v2": s_ext12["sign_test_vs_v2"]["exact_sign_test_p_two_sided"],
        "all25_macro": s_all25["clique_guard_macro"],
        "all25_delta_vs_v2": s_all25["delta_vs_v2"],
        "all25_delta_vs_v1": s_all25["delta_vs_v1"],
        "all25_sign_test_p_vs_v2": s_all25["sign_test_vs_v2"]["exact_sign_test_p_two_sided"],
        "median_guard_overhead_ms": med_ms,
        "max_guard_overhead_ms": max_ms,
    }

    gate_checks = {
        "imc25_13_lodo_macro >= 59.41": gate_metrics["imc25_13_lodo_macro"] >= 59.41,
        "hwgt_4_delta_vs_v2 >= 4.0": gate_metrics["hwgt_4_delta_vs_v2"] >= 4.0,
        "ext12_delta_vs_v2 >= 2.5": gate_metrics["ext12_delta_vs_v2"] >= 2.5,
        "ext12_n_hurt_vs_v2 == 0": gate_metrics["ext12_n_hurt_vs_v2"] == 0,
        "median_guard_overhead_ms < 20.0": gate_metrics["median_guard_overhead_ms"] < 20.0,
    }
    decision = "accepted" if all(gate_checks.values()) else "rejected"

    out_doc = {
        "schema_version": "1.0",
        "experiment_id": "E31_clique_contamination_ood_pruner",
        "decision": decision,
        "provenance_disclosure": prereg["provenance_disclosure"],
        "frozen_defaults_verified": dict(CLIQUE_GUARD_DEFAULTS),
        "gate_metrics": gate_metrics,
        "gate_checks": gate_checks,
        "imc25_13_lodo": {
            "selected_tau_counts": tau_counts,
            "macro_imc25": s_imc_lodo["clique_guard_macro"],
            "per_dataset": lodo_per_ds,
        },
        "suite_summaries": {
            "imc25_13_lodo": s_imc_lodo,
            "imc25_13_default_045": s_imc_def,
            "eth3d_3": s_eth3d,
            "e24_5": s_e24,
            "hwgt_4": s_hwgt,
            "ext12": s_ext12,
            "all25": s_all25,
        },
        "tau_clq_sensitivity_plateau": sensitivity,
        "per_collection": per_col,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[E31] Wrote {args.out} | decision={decision}")
    print(f"  IMC25-13 strict LODO: {s_imc_lodo['clique_guard_macro']:.2f} (V2={s_imc_lodo['v2_clean_ba_macro']:.2f}, dV2={s_imc_lodo['delta_vs_v2']:+.2f}, dV1={s_imc_lodo['delta_vs_v1']:+.2f}, taus={tau_counts})")
    print(f"  ETH3D-3:              {s_eth3d['clique_guard_macro']:.2f} (V2={s_eth3d['v2_clean_ba_macro']:.2f}, dV2={s_eth3d['delta_vs_v2']:+.2f})")
    print(f"  E24-5:                {s_e24['clique_guard_macro']:.2f} (V2={s_e24['v2_clean_ba_macro']:.2f}, dV2={s_e24['delta_vs_v2']:+.2f})")
    print(f"  HW-GT-4:              {s_hwgt['clique_guard_macro']:.2f} (V2={s_hwgt['v2_clean_ba_macro']:.2f}, dV2={s_hwgt['delta_vs_v2']:+.2f})")
    print(f"  Ext-12 combined:      {s_ext12['clique_guard_macro']:.2f} (dV2={s_ext12['delta_vs_v2']:+.2f}, W/L/T={s_ext12['sign_test_vs_v2']['n_improved']}/{s_ext12['sign_test_vs_v2']['n_hurt']}/{s_ext12['sign_test_vs_v2']['n_tied']}, p={s_ext12['sign_test_vs_v2']['exact_sign_test_p_two_sided']:.5f})")
    print(f"  All-25 combined:      {s_all25['clique_guard_macro']:.2f} (dV2={s_all25['delta_vs_v2']:+.2f}, dV1={s_all25['delta_vs_v1']:+.2f}, p={s_all25['sign_test_vs_v2']['exact_sign_test_p_two_sided']:.5f})")
    print(f"  Guard overhead:       median={med_ms:.2f} ms, max={max_ms:.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
