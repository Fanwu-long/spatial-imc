"""E12 — Ex-post ceiling of per-cluster routing (joint oracle) & dataset-level LODO gate.

Reads ``benchmarks/routing_study/e09_routing_study.json`` (read-only; zero SfM/DA3
re-execution) and writes ``benchmarks/routing_study/e12_joint_candidate.json``.

Computes:
  1. Per-dataset ``joint_oracle = max(V2_clean_ba, V6_oracle)`` and its macro mean,
     contrasting four lines:
       - Fixed Clean BA (V2)
       - Fixed Router (V5, in-sample)
       - Fixed Router-LODO (out-of-sample smallest-tie)
       - Ex-post Joint Oracle (``max(V2, V6)``)
  2. Paired bootstrap (13 datasets, 2,000 resamples, seed=0 — matching E09's RNG seed)
     mean + 95% CI for:
       - ``joint_oracle - Clean BA``
       - ``joint_oracle - Router``
       - ``joint_oracle - Router_LODO``
  3. Optional ``--gate``: Leave-One-Dataset-Out dataset-level gate choosing between
     Clean BA (V2) and Router (V5) using only six observable collection features:
       ``n_images``, ``n_clusters``, ``frac_ratio_zero``, ``mean_ratio``,
       ``edge_drop_rate`` (``edges_dropped / edges_total``), and ``max_cluster_size``.
     Evaluates both a minimal 1-feature decision stump and L2 logistic regression.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_E09 = REPO / "benchmarks" / "routing_study" / "e09_routing_study.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e12_joint_candidate.json"

GATE_FEATURES: tuple[str, ...] = (
    "n_images",
    "n_clusters",
    "frac_ratio_zero",
    "mean_ratio",
    "edge_drop_rate",
    "max_cluster_size",
)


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


def _extract_gate_features(rec: dict[str, Any]) -> list[float]:
    clusters = rec.get("clusters", [])
    n_cl = len(clusters)
    if n_cl > 0:
        ratios = [float(c["ba_reg_ratio"]) for c in clusters]
        frac_zero = float(sum(1 for r in ratios if r == 0.0)) / float(n_cl)
        mean_ratio = float(np.mean(ratios))
        max_cl_size = float(max(int(c["size"]) for c in clusters))
    else:
        frac_zero = 0.0
        mean_ratio = 0.0
        max_cl_size = 0.0
    e_tot = max(1, int(rec.get("edges_total", 0)))
    e_drop = float(rec.get("edges_dropped", 0)) / float(e_tot)
    return [
        float(rec["n_images"]),
        float(n_cl),
        round(frac_zero, 6),
        round(mean_ratio, 6),
        round(e_drop, 6),
        max_cl_size,
    ]


def _fit_decision_stump(X: np.ndarray, y: np.ndarray) -> tuple[int, float, int, int]:
    """Fit a minimal 1-feature decision stump maximizing accuracy (ties -> predict 0 = Clean BA).

    Returns ``(feature_idx, threshold, pred_if_le, pred_if_gt)``.
    """
    best_acc = -1.0
    best_rule = (0, float("inf"), 0, 0)
    # Baseline constant predictor favoring class 0 (Clean BA) on exact ties
    const_acc = float(np.mean(y == 0))
    if const_acc >= best_acc:
        best_acc = const_acc
        best_rule = (0, float("inf"), 0, 0)

    for j in range(X.shape[1]):
        col = X[:, j]
        uniq = np.unique(col)
        if len(uniq) < 2:
            continue
        mids = 0.5 * (uniq[:-1] + uniq[1:])
        for th in mids:
            left = col <= th
            for pl in (0, 1):
                for pr in (0, 1):
                    pred = np.where(left, pl, pr)
                    acc = float(np.mean(pred == y))
                    if acc > best_acc + 1e-12:
                        best_acc = acc
                        best_rule = (j, float(th), pl, pr)
    return best_rule


def _predict_stump(X: np.ndarray, rule: tuple[int, float, int, int]) -> np.ndarray:
    j, th, pl, pr = rule
    return np.where(X[:, j] <= th, pl, pr)


def compute_gate_lodo(per_dataset: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """LODO dataset-level gate choosing Clean BA (0) vs Router (1)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    dss = sorted(per_dataset.keys())
    X = np.asarray([_extract_gate_features(per_dataset[d]) for d in dss], dtype=np.float64)
    v2 = np.asarray([float(per_dataset[d]["variants"]["V2_clean_ba"]["imc25"]) for d in dss], dtype=np.float64)
    v5 = np.asarray([float(per_dataset[d]["variants"]["V5_router"]["imc25"]) for d in dss], dtype=np.float64)
    # Label 1 iff Router strictly improves over Clean BA
    y = (v5 > v2 + 1e-9).astype(np.int64)

    stump_scores: list[float] = []
    logreg_scores: list[float] = []
    folds: dict[str, dict[str, Any]] = {}

    for i, hold in enumerate(dss):
        tr = np.arange(len(dss)) != i
        va = ~tr
        X_tr, y_tr, X_va = X[tr], y[tr], X[va]

        # 1) Decision stump
        stump = _fit_decision_stump(X_tr, y_tr)
        pred_stump = int(_predict_stump(X_va, stump)[0])
        sc_stump = float(v5[i] if pred_stump == 1 else v2[i])
        stump_scores.append(sc_stump)

        # 2) Balanced-free L2 logistic regression (defaults to Clean BA if single class in train)
        if len(np.unique(y_tr)) < 2:
            pred_lr = int(y_tr[0])
            lr_prob = float(y_tr[0])
        else:
            import inspect

            scaler = StandardScaler().fit(X_tr)
            lr_params = inspect.signature(LogisticRegression.__init__).parameters
            reg_kw = {"alpha": 1.0} if "alpha" in lr_params else {"C": 1.0}
            clf = LogisticRegression(**reg_kw, max_iter=1000, random_state=0)
            clf.fit(scaler.transform(X_tr), y_tr)
            lr_prob = float(clf.predict_proba(scaler.transform(X_va))[0, 1])
            pred_lr = 1 if lr_prob >= 0.5 else 0
        sc_lr = float(v5[i] if pred_lr == 1 else v2[i])
        logreg_scores.append(sc_lr)

        folds[hold] = {
            "true_best": "router" if int(y[i]) == 1 else "clean_ba",
            "n_router_wins_in_train12": int(y_tr.sum()),
            "stump_choice": "router" if pred_stump == 1 else "clean_ba",
            "stump_rule": {
                "feature": GATE_FEATURES[stump[0]],
                "threshold": None if not np.isfinite(stump[1]) else round(stump[1], 6),
                "pred_le": "router" if stump[2] == 1 else "clean_ba",
                "pred_gt": "router" if stump[3] == 1 else "clean_ba",
            },
            "stump_imc25": round(sc_stump, 4),
            "logreg_prob_router": round(lr_prob, 4),
            "logreg_choice": "router" if pred_lr == 1 else "clean_ba",
            "logreg_imc25": round(sc_lr, 4),
            "v2_clean_ba": round(float(v2[i]), 4),
            "v5_router": round(float(v5[i]), 4),
        }

    stump_macro = round(float(np.mean(stump_scores)), 4)
    logreg_macro = round(float(np.mean(logreg_scores)), 4)
    clean_macro = round(float(np.mean(v2)), 4)
    router_macro = round(float(np.mean(v5)), 4)

    return {
        "method": "leave_one_dataset_out_dataset_gate",
        "target_label": "1 iff V5_router > V2_clean_ba (else 0 = Clean BA)",
        "features": list(GATE_FEATURES),
        "feature_note": (
            "frac_ratio_zero and mean_ratio are observable after BA (before metric scoring); "
            "n_images, n_clusters, edge_drop_rate, and max_cluster_size are strictly pre-BA."
        ),
        "n_datasets_router_wins": int(y.sum()),
        "datasets_router_wins": [dss[i] for i in range(len(dss)) if int(y[i]) == 1],
        "decision_stump": {
            "macro_imc25": stump_macro,
            "delta_vs_clean_ba": round(stump_macro - clean_macro, 4),
            "delta_vs_router": round(stump_macro - router_macro, 4),
            "n_chose_router": sum(1 for r in folds.values() if r["stump_choice"] == "router"),
        },
        "logistic_regression": {
            "macro_imc25": logreg_macro,
            "delta_vs_clean_ba": round(logreg_macro - clean_macro, 4),
            "delta_vs_router": round(logreg_macro - router_macro, 4),
            "n_chose_router": sum(1 for r in folds.values() if r["logreg_choice"] == "router"),
        },
        "verdict": (
            "negative_result_matches_clean_ba"
            if abs(stump_macro - clean_macro) < 1e-4 and logreg_macro <= clean_macro + 1e-4
            else ("exceeds_clean_ba" if max(stump_macro, logreg_macro) > clean_macro + 1e-4 else "below_clean_ba")
        ),
        "per_dataset": folds,
    }


def compute_joint_oracle(
    e09: dict[str, Any],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    include_gate: bool = False,
) -> dict[str, Any]:
    per = e09["per_dataset"]
    dss = sorted(per.keys())
    lodo_per = e09.get("router_lodo", {}).get("per_dataset", {})

    v2_arr = np.asarray([float(per[d]["variants"]["V2_clean_ba"]["imc25"]) for d in dss], dtype=np.float64)
    v5_arr = np.asarray([float(per[d]["variants"]["V5_router"]["imc25"]) for d in dss], dtype=np.float64)
    v6_arr = np.asarray([float(per[d]["variants"]["V6_oracle"]["imc25"]) for d in dss], dtype=np.float64)
    lodo_arr = np.asarray(
        [float(lodo_per[d]["holdout_imc25"]) if d in lodo_per else float(per[d]["variants"]["V5_router"]["imc25"]) for d in dss],
        dtype=np.float64,
    )
    j_arr = np.maximum(v2_arr, v6_arr)

    per_ds: dict[str, dict[str, Any]] = {}
    chosen_v6: list[str] = []
    for i, d in enumerate(dss):
        pick = "V6_oracle" if v6_arr[i] > v2_arr[i] + 1e-9 else "V2_clean_ba"
        if pick == "V6_oracle":
            chosen_v6.append(d)
        per_ds[d] = {
            "V2_clean_ba": round(float(v2_arr[i]), 4),
            "V5_router": round(float(v5_arr[i]), 4),
            "V5_router_lodo": round(float(lodo_arr[i]), 4),
            "V6_oracle": round(float(v6_arr[i]), 4),
            "joint_oracle": round(float(j_arr[i]), 4),
            "chosen_source": pick,
            "delta_vs_clean_ba": round(float(j_arr[i] - v2_arr[i]), 4),
        }

    m_j_v2, ci_j_v2 = _paired_bootstrap_ci(j_arr - v2_arr, n_resamples=n_resamples, seed=seed)
    m_j_v5, ci_j_v5 = _paired_bootstrap_ci(j_arr - v5_arr, n_resamples=n_resamples, seed=seed)
    m_j_lodo, ci_j_lodo = _paired_bootstrap_ci(j_arr - lodo_arr, n_resamples=n_resamples, seed=seed)

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment_id": "E12_joint_candidate",
        "n_datasets": len(dss),
        "n_images": int(e09["n_images"]),
        "bootstrap": {"n_resamples": n_resamples, "seed": seed},
        "lines": {
            "fixed_clean_ba": round(float(np.mean(v2_arr)), 4),
            "fixed_router_in_sample": round(float(np.mean(v5_arr)), 4),
            "fixed_router_lodo": round(float(np.mean(lodo_arr)), 4),
            "ex_post_joint_oracle": round(float(np.mean(j_arr)), 4),
        },
        "joint_oracle_macro_imc25": round(float(np.mean(j_arr)), 4),
        "n_datasets_picking_v6": len(chosen_v6),
        "datasets_picking_v6": chosen_v6,
        "joint_vs_clean_ba_delta_mean": m_j_v2,
        "joint_vs_clean_ba_delta_ci95": ci_j_v2,
        "joint_vs_router_delta_mean": m_j_v5,
        "joint_vs_router_delta_ci95": ci_j_v5,
        "joint_vs_router_lodo_delta_mean": m_j_lodo,
        "joint_vs_router_lodo_delta_ci95": ci_j_lodo,
        "headline": (
            f"Given this partition, the ex-post ceiling of any per-cluster routing policy is "
            f"{np.mean(j_arr):.2f} ({m_j_v2:+.2f} over Clean BA): the bottleneck is partition quality, not routing."
        ),
        "per_dataset": per_ds,
    }
    if include_gate:
        payload["gate_lodo"] = compute_gate_lodo(per)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--e09-json", type=Path, default=DEFAULT_E09)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gate", action="store_true", help="Also run LODO dataset-level gate (Clean BA vs Router).")
    args = ap.parse_args()

    if not args.e09_json.is_file():
        print(f"ERROR: missing {args.e09_json}", file=sys.stderr)
        return 1
    e09 = json.loads(args.e09_json.read_text(encoding="utf-8"))
    res = compute_joint_oracle(e09, n_resamples=args.n_resamples, seed=args.seed, include_gate=args.gate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    summary = {
        "lines": res["lines"],
        "datasets_picking_v6": res["datasets_picking_v6"],
        "joint_vs_clean_ba": {"mean": res["joint_vs_clean_ba_delta_mean"], "ci95": res["joint_vs_clean_ba_delta_ci95"]},
        "joint_vs_router": {"mean": res["joint_vs_router_delta_mean"], "ci95": res["joint_vs_router_delta_ci95"]},
        "joint_vs_router_lodo": {"mean": res["joint_vs_router_lodo_delta_mean"], "ci95": res["joint_vs_router_lodo_delta_ci95"]},
    }
    if "gate_lodo" in res:
        gl = res["gate_lodo"]
        summary["gate_lodo"] = {
            "n_datasets_router_wins": gl["n_datasets_router_wins"],
            "datasets_router_wins": gl["datasets_router_wins"],
            "decision_stump": gl["decision_stump"],
            "logistic_regression": gl["logistic_regression"],
            "verdict": gl["verdict"],
        }
    print(json.dumps(summary, indent=2))
    print(f"[E12 DONE] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
