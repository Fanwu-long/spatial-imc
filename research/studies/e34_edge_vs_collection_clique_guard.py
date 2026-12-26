"""E34: Pre-registered Edge-Level vs. Collection-Level Clique-Guard & Rule-Only Bridge Pruning (28 sets, pure CPU).

Evaluates five GT-free match-graph pruning policies head-to-head with V1 Unpruned BA as primary reference:
  1. V1_unpruned_ba            (primary reference; zero pruning)
  2. V2_monotone_pruner        (5-D monotone logistic pruner, tau=0.45, connectivity-safe)
  3. E31_collection_clique_guard (collection-level binary drop-set backoff)
  4. E34_edge_clique_guard     (per-edge CN>=t_cn & Jaccard>=J_min exemption + monotone pruner on weak links)
  5. E34_rule_only_cn_jaccard  (pure zero-ML topological bridge pruner using strictly CN & Jaccard)

Across all 28 collections (3,339 images):
  - IMC25 train (13 collections, 1,945 images): strict 13-fold LODO threshold selection
  - Ext-12 (ETH3D 3 + E24 5 + HW-GT E29 4, 1,142 images): zero-shot transfer of IMC25 LODO modal params
  - Blind-TnT E32 (3 collections, 252 images): zero-shot transfer of IMC25 LODO modal params

Every distinct pruned edge set runs deterministic single-thread COLMAP BA (num_threads=1, seed=42)
and unmodified official IMC25 scoring; masks identical to V1 or V2 deterministically reuse cached scores.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from math import comb
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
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
    EdgeObservation,
    MatchGraphEdgePruner,
    build_edge_feature_matrix,
    compute_drop_set_clique_contamination,
    keep_mask_edge_clique_guard,
    keep_mask_rule_only_cn_jaccard,
)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PREREG = REPO / "experiments" / "E34_edge_vs_collection_clique_guard.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e34_edge_vs_collection_clique_guard.json"
E32_COLLECTIONS = [
    "e32_tnt_caterpillar_ignatius",
    "e32_tnt_sym_church_courthouse",
    "e32_tnt_sym_meetingroom_barn",
]


@dataclass(frozen=True)
class CollectionInfo:
    suite: str
    name: str
    v1_db: Path
    v2_db: Path
    img_dir: Path
    gt_csv: Path
    th_csv: Path
    dataset_key: str
    v1_imc25: float
    v2_imc25: float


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


def _load_reference_v1_v2(repo: Path) -> dict[str, tuple[float, float]]:
    e09 = json.loads((repo / "benchmarks/routing_study/e09_routing_study.json").read_text(encoding="utf-8"))
    e21 = json.loads((repo / "benchmarks/routing_study/e21_eth3d_ood.json").read_text(encoding="utf-8"))
    e24 = json.loads((repo / "benchmarks/routing_study/e24_external_validation.json").read_text(encoding="utf-8"))
    e29 = json.loads((repo / "benchmarks/routing_study/e29_hardware_gt.json").read_text(encoding="utf-8"))
    e32 = json.loads((repo / "benchmarks/routing_study/e32_blind_tnt_symmetric.json").read_text(encoding="utf-8"))

    v1v2: dict[str, tuple[float, float]] = {}
    for d, r in e09["per_dataset"].items():
        v1v2[d] = (float(r["variants"]["V1_unpruned_ba"]["imc25"]), float(r["variants"]["V2_clean_ba"]["imc25"]))
    for d, r in e21["per_collection"].items():
        v1v2[d] = (float(r["variants"]["V1_unpruned_ba"]["imc25"]), float(r["variants"]["V2_clean_ba"]["imc25"]))
    for d, r in e24["per_collection"].items():
        v1v2[d] = (float(r["variants"]["V1_unpruned_ba"]["imc25"]), float(r["variants"]["V2_clean_ba"]["imc25"]))
    for d, r in e29["per_collection_hwgt"].items():
        v1v2[d] = (float(r["scores"]["V1_unpruned_ba"]["imc25"]), float(r["scores"]["V2_clean_ba"]["imc25"]))
    for d, r in e32["per_collection"].items():
        v1v2[d] = (float(r["scores"]["V1_unpruned_ba"]["imc25"]), float(r["scores"]["V2_clean_ba"]["imc25"]))
    return v1v2


def _build_28_specs(runs_root: Path, raw_dir: Path, v1v2: dict[str, tuple[float, float]]) -> list[CollectionInfo]:
    s = get_settings()
    e09_root = s.e09_root or (runs_root / "e09")
    e21_work = s.e21_root or (runs_root / "e21_eth3d_ood" / "runs")
    e24_work = s.e24_work_root or (runs_root / "e24_external" / "runs")
    e29_work = runs_root / "e29_hwgt" / "runs"
    e32_work = runs_root / "e32_blind_tnt" / "runs"

    specs: list[CollectionInfo] = []
    for ds in IMC25_DATASETS:
        v1s, v2s = v1v2[ds]
        specs.append(
            CollectionInfo(
                suite="imc25",
                name=ds,
                v1_db=e09_root / ds / "unpruned_ba" / "database.db",
                v2_db=e09_root / ds / "clean_ba" / "database.db",
                img_dir=raw_dir / "train" / ds,
                gt_csv=raw_dir / "train_labels.csv",
                th_csv=raw_dir / "train_thresholds.csv",
                dataset_key=ds,
                v1_imc25=v1s,
                v2_imc25=v2s,
            )
        )
    for suite, cols, root in [
        ("eth3d", ETH3D_COLLECTIONS, e21_work),
        ("e24", E24_COLLECTIONS, e24_work),
        ("e29_hwgt", E29_COLLECTIONS, e29_work),
        ("e32_tnt", E32_COLLECTIONS, e32_work),
    ]:
        for col in cols:
            base = root / col
            v1s, v2s = v1v2[col]
            specs.append(
                CollectionInfo(
                    suite=suite,
                    name=col,
                    v1_db=base / "v1_unpruned_ba" / "database.db",
                    v2_db=base / "v2_clean_ba" / "database.db",
                    img_dir=base / "dump" / "images",
                    gt_csv=base / "dump" / "gt_labels.csv",
                    th_csv=base / "dump" / "thresholds.csv",
                    dataset_key=col,
                    v1_imc25=v1s,
                    v2_imc25=v2s,
                )
            )
    return specs


def _load_v1_obs_and_v2_mask(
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
        v1_edges: dict[tuple[str, str], tuple[int, int, int]] = {}
        for pid, nrows, cfg in con.execute(
            "SELECT pair_id, rows, config FROM two_view_geometries WHERE rows > 0"
        ).fetchall():
            i0, i1 = int(pid) // COLMAP_PAIR_ID_STRIDE, int(pid) % COLMAP_PAIR_ID_STRIDE
            n0, n1 = id2n.get(i0), id2n.get(i1)
            if n0 and n1:
                a, b = (n0, n1) if n0 < n1 else (n1, n0)
                v1_edges[(a, b)] = (int(nrows), max(int(nrows), raw_map.get((a, b), int(nrows))), int(cfg or 2))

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
    v2_keep: list[bool] = []
    for (a, b), (inl, raw, cfg) in sorted(v1_edges.items()):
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
                geom_config=cfg,
            )
        )
        v2_keep.append((a, b) in v2_keys)
    return obs, np.asarray(v2_keep, dtype=bool)


def _mask_hash(obs: list[EdgeObservation], keep_mask: np.ndarray) -> str:
    dropped = [f"{e.image0}|{e.image1}" for e, k in zip(obs, keep_mask) if not bool(k)]
    return hashlib.sha256("\n".join(dropped).encode("utf-8")).hexdigest()[:12]


def _run_pruned_ba_and_score_once(
    spec: CollectionInfo,
    obs: list[EdgeObservation],
    keep_mask: np.ndarray,
    cache_root: Path,
    metric_dir: Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Run deterministic t=1 COLMAP BA + official IMC25 score in an isolated subprocess (cached by mask hash)."""
    h = _mask_hash(obs, keep_mask)
    work_dir = cache_root / spec.name / f"ba_{h}"
    score_p = work_dir / "score.json"
    if score_p.is_file():
        return json.loads(score_p.read_text(encoding="utf-8"))

    drop_pairs = {(e.image0, e.image1) for e, k in zip(obs, keep_mask) if not bool(k)}
    work_dir.mkdir(parents=True, exist_ok=True)
    pruned_db = work_dir / "database.db"
    models_dir = work_dir / "models"

    t0 = time.perf_counter()
    if not (models_dir.is_dir() and any(models_dir.iterdir())):
        shutil.copy2(spec.v1_db, pruned_db)
        if drop_pairs:
            with closing(sqlite3.connect(str(pruned_db))) as con:
                n2id = {n: int(i) for i, n in con.execute("SELECT image_id, name FROM images").fetchall()}
                pids: list[tuple[int]] = []
                for a, b in drop_pairs:
                    ia, ib = n2id.get(a), n2id.get(b)
                    if ia is None or ib is None:
                        continue
                    lo, hi = (ia, ib) if ia < ib else (ib, ia)
                    pids.append((lo * COLMAP_PAIR_ID_STRIDE + hi,))
                if pids:
                    con.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", pids)
                    con.executemany("DELETE FROM matches WHERE pair_id = ?", pids)
                    con.commit()
        if models_dir.exists():
            shutil.rmtree(models_dir)
        models_dir.mkdir(parents=True, exist_ok=True)
        ba_code = (
            "from pathlib import Path; import pycolmap; "
            f"db=Path(r'{pruned_db}'); img=Path(r'{spec.img_dir}'); out=Path(r'{models_dir}'); "
            "opts=pycolmap.IncrementalPipelineOptions(); opts.num_threads=1; "
            f"setattr(opts, 'random_seed', {int(seed)}) if hasattr(opts, 'random_seed') else None; "
            "recs=pycolmap.incremental_mapping(str(db), str(img), str(out), options=opts); "
            "[((out/str(k)).mkdir(parents=True, exist_ok=True), r.write(str(out/str(k)))) for k, r in recs.items()]"
        )
        last_err = ""
        for attempt in range(2):
            proc = subprocess.run([sys.executable, "-c", ba_code], capture_output=True, text=True)
            if proc.returncode == 0:
                break
            last_err = (proc.stderr or proc.stdout or "")[-600:]
            if attempt == 0:
                if models_dir.exists():
                    shutil.rmtree(models_dir, ignore_errors=True)
                models_dir.mkdir(parents=True, exist_ok=True)
                time.sleep(1.0)
            else:
                raise RuntimeError(f"BA failed on {spec.name} ({h}): rc={proc.returncode} | {last_err}")
    ba_s = round(time.perf_counter() - t0, 2)

    score_code = (
        "import json, sys; from pathlib import Path; import pandas as pd; "
        f"sys.path.insert(0, r'{REPO}'); sys.path.insert(0, r'{metric_dir}'); "
        "import metric as imc_metric; "
        "from research.studies.e24_external import _models_dir_to_preds, _score_preds; "
        f"gt_all=pd.read_csv(r'{spec.gt_csv}'); th_all=pd.read_csv(r'{spec.th_csv}'); "
        f"ds={spec.dataset_key!r}; gt_df=gt_all[gt_all['dataset']==ds].copy(); th_df=th_all[th_all['dataset']==ds].copy(); "
        "imgs=sorted(gt_df['image'].astype(str).tolist()); "
        f"preds=_models_dir_to_preds(Path(r'{models_dir}'), imgs); "
        "sc=_score_preds(preds, ds, gt_df, th_df, imc_metric); "
        "print(json.dumps(sc))"
    )
    out_txt = subprocess.check_output([sys.executable, "-c", score_code], text=True)
    sc = json.loads(out_txt.strip().splitlines()[-1])
    res = {
        "mask_hash": h,
        "edges_kept": int(np.sum(keep_mask)),
        "edges_dropped": int(len(keep_mask) - np.sum(keep_mask)),
        "imc25": round(float(sc["imc25"]), 4),
        "maa": round(float(sc["maa"]), 4),
        "clusterness": round(float(sc["clusterness"]), 4),
        "ba_seconds": ba_s,
    }
    score_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def _eval_mask_score(
    spec: CollectionInfo,
    obs: list[EdgeObservation],
    v2_keep: np.ndarray,
    keep_mask: np.ndarray,
    cache_root: Path,
    metric_dir: Path,
) -> tuple[float, str]:
    """Return (imc25_score, source_tag) reusing cached V1/V2 when mask is identical."""
    if len(keep_mask) == 0 or bool(np.all(keep_mask)):
        return spec.v1_imc25, "cached_v1"
    if np.array_equal(keep_mask, v2_keep):
        return spec.v2_imc25, "cached_v2"
    res = _run_pruned_ba_and_score_once(spec, obs, keep_mask, cache_root, metric_dir)
    return float(res["imc25"]), f"ba_{res['mask_hash']}"


def main(argv: list[str] | None = None) -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    ap.add_argument("--runs-root", type=Path, default=s.runs_root)
    ap.add_argument("--raw-dir", type=Path, default=s.resolved_raw_dir())
    ap.add_argument("--metric-dir", type=Path, default=s.resolved_metric_dir())
    ap.add_argument("--workers", type=int, default=6, help="Parallel independent t=1 COLMAP BA workers")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    if not (args.metric_dir / "metric.py").is_file():
        raise FileNotFoundError(f"Official IMC25 metric.py not found under {args.metric_dir} (set IMC_METRIC_DIR)")

    prereg = json.loads(args.prereg.read_text(encoding="utf-8"))
    fp = prereg["frozen_parameters"]
    base_th = float(fp["base_threshold"])
    min_deg = int(fp["min_node_degree"])
    min_resc = float(fp["min_rescue_prob"])
    ecg_grid = [(int(g["t_cn"]), float(g["j_min"])) for g in fp["edge_clique_guard_lodo_grid"]]
    rule_grid = [(int(g["r_cn"]), float(g["r_j"])) for g in fp["rule_only_lodo_grid"]]
    e31_p = fp["e31_collection_guard_frozen"]
    mixed_subset = list(fp["mixed_bridge_diagnostic_subset"])

    pruner = MatchGraphEdgePruner.load(REPO / fp["base_pruner_weights"])
    v1v2 = _load_reference_v1_v2(REPO)
    specs = _build_28_specs(args.runs_root, args.raw_dir, v1v2)
    cache_root = args.runs_root / "e34_edge_clique_guard"
    cache_root.mkdir(parents=True, exist_ok=True)

    # Phase 1: Load all 28 V1/V2 graphs + compute probabilities + E31 collection guard decisions
    print("[E34] Loading 28 verified match graphs and computing pruner probabilities...")
    graph_data: dict[str, dict[str, Any]] = {}
    for sp in specs:
        obs, v2_keep = _load_v1_obs_and_v2_mask(sp.name, sp.v1_db, sp.v2_db)
        X = build_edge_feature_matrix(obs)
        probs = pruner.predict_proba(X)
        e31_stats = compute_drop_set_clique_contamination(
            obs,
            v2_keep,
            clique_min_jaccard=float(e31_p["clique_min_jaccard"]),
            clique_min_common_neighbors=int(e31_p["clique_min_common_neighbors"]),
        )
        e31_skip = bool(
            e31_stats["drop_frac"] >= float(e31_p["min_drop_frac"])
            and e31_stats["clique_contamination"] >= float(e31_p["max_clique_contamination"])
        )
        e31_imc25 = sp.v1_imc25 if e31_skip else sp.v2_imc25
        graph_data[sp.name] = {
            "spec": sp,
            "obs": obs,
            "v2_keep": v2_keep,
            "probs": probs,
            "e31_stats": e31_stats,
            "e31_skip": e31_skip,
            "e31_imc25": e31_imc25,
        }

    # Phase 2: IMC25 13-dataset grid evaluation (deduplicated by mask hash, parallel t=1 BA workers)
    print("[E34] Computing IMC25 grid masks (4 Edge-Clique-Guard + 4 Rule-Only) and deduplicating BA jobs...")
    imc_masks: dict[tuple[str, str, str], tuple[np.ndarray, dict[str, Any]]] = {}
    unique_jobs: dict[tuple[str, str], tuple[CollectionInfo, list[EdgeObservation], np.ndarray]] = {}
    for ds in IMC25_DATASETS:
        gd = graph_data[ds]
        sp, obs, v2_keep, probs = gd["spec"], gd["obs"], gd["v2_keep"], gd["probs"]
        for t_cn, j_min in ecg_grid:
            key_p = f"t{t_cn}_j{j_min:.2f}"
            km, meta = keep_mask_edge_clique_guard(
                obs,
                probs,
                t_cn=t_cn,
                j_min=j_min,
                base_threshold=base_th,
                min_node_degree=min_deg,
                min_rescue_prob=min_resc,
            )
            imc_masks[(ds, "edge_cg", key_p)] = (km, meta)
            if not (len(km) == 0 or bool(np.all(km)) or np.array_equal(km, v2_keep)):
                unique_jobs[(ds, _mask_hash(obs, km))] = (sp, obs, km)
        for r_cn, r_j in rule_grid:
            key_p = f"cn{r_cn}_j{r_j:.2f}"
            km, meta = keep_mask_rule_only_cn_jaccard(
                obs,
                min_common_neighbors=r_cn,
                min_jaccard=r_j,
                min_node_degree=min_deg,
            )
            imc_masks[(ds, "rule_only", key_p)] = (km, meta)
            if not (len(km) == 0 or bool(np.all(km)) or np.array_equal(km, v2_keep)):
                unique_jobs[(ds, _mask_hash(obs, km))] = (sp, obs, km)

    print(f"[E34] IMC25 unique non-V1/V2 BA jobs to execute/load: {len(unique_jobs)}")
    if unique_jobs:
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            futs = {
                pool.submit(_run_pruned_ba_and_score_once, sp, obs, km, cache_root, args.metric_dir): (ds, mh)
                for (ds, mh), (sp, obs, km) in unique_jobs.items()
            }
            done = 0
            for fut in as_completed(futs):
                ds, mh = futs[fut]
                res = fut.result()
                done += 1
                print(f"  [IMC25 {done}/{len(unique_jobs)}] {ds} ba_{mh}: imc25={res['imc25']:.2f} (drop={res['edges_dropped']}, {res['ba_seconds']}s)")

    # Assemble IMC25 grid score matrices
    ecg_keys = [f"t{t_cn}_j{j_min:.2f}" for t_cn, j_min in ecg_grid]
    rule_keys = [f"cn{r_cn}_j{r_j:.2f}" for r_cn, r_j in rule_grid]
    imc_ecg_scores: dict[str, dict[str, float]] = {ds: {} for ds in IMC25_DATASETS}
    imc_rule_scores: dict[str, dict[str, float]] = {ds: {} for ds in IMC25_DATASETS}
    for ds in IMC25_DATASETS:
        gd = graph_data[ds]
        sp, obs, v2_keep = gd["spec"], gd["obs"], gd["v2_keep"]
        for kp in ecg_keys:
            km, _ = imc_masks[(ds, "edge_cg", kp)]
            sc, _ = _eval_mask_score(sp, obs, v2_keep, km, cache_root, args.metric_dir)
            imc_ecg_scores[ds][kp] = round(sc, 4)
        for kp in rule_keys:
            km, _ = imc_masks[(ds, "rule_only", kp)]
            sc, _ = _eval_mask_score(sp, obs, v2_keep, km, cache_root, args.metric_dir)
            imc_rule_scores[ds][kp] = round(sc, 4)

    # Strict 13-fold IMC25 LODO for Edge-Level Clique-Guard, Rule-Only, and E31 (reuse exact E31 LODO)
    e31_json = json.loads((REPO / "benchmarks/routing_study/e31_clique_ood_pruner.json").read_text(encoding="utf-8"))
    e31_imc_lodo_scores = {
        ds: float(e31_json["imc25_13_lodo"]["per_dataset"][ds]["holdout_imc25"]) for ds in IMC25_DATASETS
    }

    def _run_lodo(grid_keys: list[str], score_mat: dict[str, dict[str, float]]) -> dict[str, Any]:
        per_ds: dict[str, Any] = {}
        sel_counts: Counter[str] = Counter()
        for hold in IMC25_DATASETS:
            train = [d for d in IMC25_DATASETS if d != hold]
            best_k = grid_keys[0]
            best_val = -1.0
            for kp in grid_keys:
                m = float(np.mean([score_mat[d][kp] for d in train]))
                if m > best_val + 1e-9:
                    best_val = m
                    best_k = kp
            sel_counts[best_k] += 1
            per_ds[hold] = {
                "selected_param": best_k,
                "train_12_macro": round(best_val, 4),
                "holdout_imc25": round(float(score_mat[hold][best_k]), 4),
            }
        # Modal param (tie-break: smallest index in grid_keys)
        modal_k = max(grid_keys, key=lambda k: (sel_counts[k], -grid_keys.index(k)))
        return {
            "selected_counts": dict(sel_counts),
            "modal_param": modal_k,
            "macro_imc25": round(float(np.mean([per_ds[d]["holdout_imc25"] for d in IMC25_DATASETS])), 4),
            "per_dataset": per_ds,
            "grid_in_sample_macros": {
                kp: round(float(np.mean([score_mat[d][kp] for d in IMC25_DATASETS])), 4) for kp in grid_keys
            },
        }

    lodo_ecg = _run_lodo(ecg_keys, imc_ecg_scores)
    lodo_rule = _run_lodo(rule_keys, imc_rule_scores)
    modal_ecg_key = str(lodo_ecg["modal_param"])
    modal_rule_key = str(lodo_rule["modal_param"])
    modal_t_cn, modal_j_min = ecg_grid[ecg_keys.index(modal_ecg_key)]
    modal_r_cn, modal_r_j = rule_grid[rule_keys.index(modal_rule_key)]
    print(f"[E34] IMC25 strict 13-fold LODO Edge-CG: {lodo_ecg['macro_imc25']:.2f} (modal={modal_ecg_key}, counts={lodo_ecg['selected_counts']})")
    print(f"[E34] IMC25 strict 13-fold LODO Rule-Only: {lodo_rule['macro_imc25']:.2f} (modal={modal_rule_key}, counts={lodo_rule['selected_counts']})")

    # Phase 3: Zero-shot transfer of modal LODO params to Ext-12 (12 sets) + Blind-TnT (3 sets)
    ext_and_blind = ETH3D_COLLECTIONS + E24_COLLECTIONS + E29_COLLECTIONS + E32_COLLECTIONS
    ext_masks: dict[tuple[str, str], tuple[np.ndarray, dict[str, Any]]] = {}
    ext_jobs: dict[tuple[str, str], tuple[CollectionInfo, list[EdgeObservation], np.ndarray]] = {}
    for col in ext_and_blind:
        gd = graph_data[col]
        sp, obs, v2_keep, probs = gd["spec"], gd["obs"], gd["v2_keep"], gd["probs"]
        km_e, meta_e = keep_mask_edge_clique_guard(
            obs,
            probs,
            t_cn=modal_t_cn,
            j_min=modal_j_min,
            base_threshold=base_th,
            min_node_degree=min_deg,
            min_rescue_prob=min_resc,
        )
        ext_masks[(col, "edge_cg")] = (km_e, meta_e)
        if not (len(km_e) == 0 or bool(np.all(km_e)) or np.array_equal(km_e, v2_keep)):
            ext_jobs[(col, _mask_hash(obs, km_e))] = (sp, obs, km_e)

        km_r, meta_r = keep_mask_rule_only_cn_jaccard(
            obs,
            min_common_neighbors=modal_r_cn,
            min_jaccard=modal_r_j,
            min_node_degree=min_deg,
        )
        ext_masks[(col, "rule_only")] = (km_r, meta_r)
        if not (len(km_r) == 0 or bool(np.all(km_r)) or np.array_equal(km_r, v2_keep)):
            ext_jobs[(col, _mask_hash(obs, km_r))] = (sp, obs, km_r)

    print(f"[E34] Ext-12 + Blind-TnT unique non-V1/V2 BA jobs to execute/load: {len(ext_jobs)}")
    if ext_jobs:
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            futs = {
                pool.submit(_run_pruned_ba_and_score_once, sp, obs, km, cache_root, args.metric_dir): (col, mh)
                for (col, mh), (sp, obs, km) in ext_jobs.items()
            }
            done = 0
            for fut in as_completed(futs):
                col, mh = futs[fut]
                res = fut.result()
                done += 1
                print(f"  [EXT/BLIND {done}/{len(ext_jobs)}] {col} ba_{mh}: imc25={res['imc25']:.2f} (drop={res['edges_dropped']}, {res['ba_seconds']}s)")

    # Phase 4: Build complete 28-collection per-collection records & overhead measurements
    per_col: dict[str, dict[str, Any]] = {}
    ecg_overheads_ms: list[float] = []
    rule_overheads_ms: list[float] = []
    for sp in specs:
        name = sp.name
        gd = graph_data[name]
        obs, v2_keep = gd["obs"], gd["v2_keep"]
        if sp.suite == "imc25":
            sel_e = lodo_ecg["per_dataset"][name]["selected_param"]
            km_e, meta_e = imc_masks[(name, "edge_cg", sel_e)]
            e34_e_sc = float(lodo_ecg["per_dataset"][name]["holdout_imc25"])
            e34_e_src = f"lodo_{sel_e}"
            sel_r = lodo_rule["per_dataset"][name]["selected_param"]
            km_r, meta_r = imc_masks[(name, "rule_only", sel_r)]
            e34_r_sc = float(lodo_rule["per_dataset"][name]["holdout_imc25"])
            e34_r_src = f"lodo_{sel_r}"
            e31_sc = float(e31_imc_lodo_scores[name])
        else:
            km_e, meta_e = ext_masks[(name, "edge_cg")]
            e34_e_sc, e34_e_src = _eval_mask_score(sp, obs, v2_keep, km_e, cache_root, args.metric_dir)
            km_r, meta_r = ext_masks[(name, "rule_only")]
            e34_r_sc, e34_r_src = _eval_mask_score(sp, obs, v2_keep, km_r, cache_root, args.metric_dir)
            e31_sc = float(gd["e31_imc25"])

        ecg_overheads_ms.append(float(meta_e["guard_overhead_ms"]))
        rule_overheads_ms.append(float(meta_r["guard_overhead_ms"]))
        per_col[name] = {
            "suite": sp.suite,
            "n_v1_edges": len(obs),
            "v2_edges_dropped": int(len(obs) - int(np.sum(v2_keep))),
            "e31_clique_contamination": gd["e31_stats"]["clique_contamination"],
            "e31_skipped_to_v1": bool(gd["e31_skip"]),
            "edge_cg_protected": int(meta_e["n_clique_protected"]),
            "edge_cg_exempted_from_pruner": int(meta_e["n_protected_exempted_from_pruner"]),
            "edge_cg_edges_dropped": int(meta_e["edges_dropped"]),
            "edge_cg_overhead_ms": float(meta_e["guard_overhead_ms"]),
            "edge_cg_source": e34_e_src,
            "rule_only_edges_dropped": int(meta_r["edges_dropped"]),
            "rule_only_overhead_ms": float(meta_r["guard_overhead_ms"]),
            "rule_only_source": e34_r_src,
            "scores": {
                "V1_unpruned_ba": round(sp.v1_imc25, 4),
                "V2_monotone_pruner": round(sp.v2_imc25, 4),
                "E31_collection_clique_guard": round(e31_sc, 4),
                "E34_edge_clique_guard": round(e34_e_sc, 4),
                "E34_rule_only_cn_jaccard": round(e34_r_sc, 4),
            },
            "deltas_vs_v1": {
                "V2_monotone_pruner": round(sp.v2_imc25 - sp.v1_imc25, 4),
                "E31_collection_clique_guard": round(e31_sc - sp.v1_imc25, 4),
                "E34_edge_clique_guard": round(e34_e_sc - sp.v1_imc25, 4),
                "E34_rule_only_cn_jaccard": round(e34_r_sc - sp.v1_imc25, 4),
            },
            "edge_cg_delta_vs_e31": round(e34_e_sc - e31_sc, 4),
            "edge_cg_delta_vs_v2": round(e34_e_sc - sp.v2_imc25, 4),
        }

    # Phase 5: Suite summaries with V1 Unpruned BA as primary reference
    methods = [
        "V1_unpruned_ba",
        "V2_monotone_pruner",
        "E31_collection_clique_guard",
        "E34_edge_clique_guard",
        "E34_rule_only_cn_jaccard",
    ]
    ext12_names = ETH3D_COLLECTIONS + E24_COLLECTIONS + E29_COLLECTIONS
    all28_names = IMC25_DATASETS + ext12_names + E32_COLLECTIONS

    def _summarize(names: list[str]) -> dict[str, Any]:
        macros = {m: round(float(np.mean([per_col[d]["scores"][m] for d in names])), 4) for m in methods}
        vs_v1 = {
            m: _exact_sign_test([per_col[d]["scores"][m] - per_col[d]["scores"]["V1_unpruned_ba"] for d in names])
            for m in methods
            if m != "V1_unpruned_ba"
        }
        edge_vs_e31 = _exact_sign_test(
            [per_col[d]["scores"]["E34_edge_clique_guard"] - per_col[d]["scores"]["E31_collection_clique_guard"] for d in names]
        )
        edge_vs_v2 = _exact_sign_test(
            [per_col[d]["scores"]["E34_edge_clique_guard"] - per_col[d]["scores"]["V2_monotone_pruner"] for d in names]
        )
        return {
            "n_collections": len(names),
            "macros": macros,
            "sign_tests_vs_v1_primary": vs_v1,
            "edge_cg_vs_e31_sign_test": edge_vs_e31,
            "edge_cg_vs_v2_sign_test": edge_vs_v2,
        }

    summaries = {
        "imc25_13_lodo": _summarize(IMC25_DATASETS),
        "eth3d_3": _summarize(ETH3D_COLLECTIONS),
        "e24_5": _summarize(E24_COLLECTIONS),
        "hwgt_4": _summarize(E29_COLLECTIONS),
        "ext12": _summarize(ext12_names),
        "blind_tnt_3": _summarize(E32_COLLECTIONS),
        "all_28": _summarize(all28_names),
        "mixed_bridge_6": _summarize(mixed_subset),
    }

    med_ecg_ms = round(float(np.median(ecg_overheads_ms)), 3)
    max_ecg_ms = round(float(np.max(ecg_overheads_ms)), 3)
    med_rule_ms = round(float(np.median(rule_overheads_ms)), 3)

    gate_metrics = {
        "e34_edge_imc25_lodo_macro": summaries["imc25_13_lodo"]["macros"]["E34_edge_clique_guard"],
        "e34_edge_imc25_lodo_delta_vs_v1": summaries["imc25_13_lodo"]["sign_tests_vs_v1_primary"]["E34_edge_clique_guard"]["delta_mean"],
        "e34_edge_ext12_macro": summaries["ext12"]["macros"]["E34_edge_clique_guard"],
        "e34_edge_ext12_delta_vs_v1": summaries["ext12"]["sign_tests_vs_v1_primary"]["E34_edge_clique_guard"]["delta_mean"],
        "e34_edge_blind_tnt_macro": summaries["blind_tnt_3"]["macros"]["E34_edge_clique_guard"],
        "e34_edge_blind_tnt_delta_vs_v1": summaries["blind_tnt_3"]["sign_tests_vs_v1_primary"]["E34_edge_clique_guard"]["delta_mean"],
        "e34_edge_all28_macro": summaries["all_28"]["macros"]["E34_edge_clique_guard"],
        "e34_edge_all28_delta_vs_v1": summaries["all_28"]["sign_tests_vs_v1_primary"]["E34_edge_clique_guard"]["delta_mean"],
        "e34_edge_all28_delta_vs_e31": summaries["all_28"]["edge_cg_vs_e31_sign_test"]["delta_mean"],
        "e34_edge_all28_sign_p_vs_v1": summaries["all_28"]["sign_tests_vs_v1_primary"]["E34_edge_clique_guard"]["exact_sign_test_p_two_sided"],
        "e34_edge_all28_sign_p_vs_e31": summaries["all_28"]["edge_cg_vs_e31_sign_test"]["exact_sign_test_p_two_sided"],
        "e34_edge_mixed6_delta_vs_v1": summaries["mixed_bridge_6"]["sign_tests_vs_v1_primary"]["E34_edge_clique_guard"]["delta_mean"],
        "e34_edge_mixed6_delta_vs_e31": summaries["mixed_bridge_6"]["edge_cg_vs_e31_sign_test"]["delta_mean"],
        "e34_edge_median_overhead_ms": med_ecg_ms,
        "e34_edge_max_overhead_ms": max_ecg_ms,
        "e34_rule_all28_macro": summaries["all_28"]["macros"]["E34_rule_only_cn_jaccard"],
        "e34_rule_all28_delta_vs_v1": summaries["all_28"]["sign_tests_vs_v1_primary"]["E34_rule_only_cn_jaccard"]["delta_mean"],
        "e34_rule_median_overhead_ms": med_rule_ms,
        "v1_all28_macro": summaries["all_28"]["macros"]["V1_unpruned_ba"],
        "v2_all28_macro": summaries["all_28"]["macros"]["V2_monotone_pruner"],
        "e31_all28_macro": summaries["all_28"]["macros"]["E31_collection_clique_guard"],
    }

    gate_checks: list[dict[str, Any]] = []
    for g in prereg["acceptance_gate"]:
        mkey = str(g["metric"])
        op = str(g["op"])
        tgt = float(g["value"])
        obs_v = float(gate_metrics[mkey])
        if op == ">":
            ok = obs_v > tgt
        elif op == ">=":
            ok = obs_v >= tgt
        elif op == "<":
            ok = obs_v < tgt
        elif op == "<=":
            ok = obs_v <= tgt
        else:
            ok = abs(obs_v - tgt) < 1e-9
        gate_checks.append({"metric": mkey, "op": op, "target": tgt, "observed": obs_v, "pass": bool(ok)})
    decision = "accepted" if all(c["pass"] for c in gate_checks) else "rejected"

    out_doc = {
        "schema_version": "1.0",
        "experiment_id": "E34_edge_vs_collection_clique_guard",
        "prereg_tag": "e34-prereg",
        "decision": decision,
        "primary_reference": "V1_unpruned_ba",
        "imc25_lodo_edge_clique_guard": lodo_ecg,
        "imc25_lodo_rule_only": lodo_rule,
        "zero_shot_transferred_params": {
            "edge_clique_guard": {"key": modal_ecg_key, "t_cn": modal_t_cn, "j_min": modal_j_min},
            "rule_only_cn_jaccard": {"key": modal_rule_key, "r_cn": modal_r_cn, "r_j": modal_r_j},
        },
        "gate_metrics": gate_metrics,
        "gate_checks": gate_checks,
        "suite_summaries": summaries,
        "per_collection": per_col,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")

    print(f"\n[E34] Wrote {args.out} | decision={decision}")
    for sk in ("imc25_13_lodo", "ext12", "blind_tnt_3", "all_28", "mixed_bridge_6"):
        sm = summaries[sk]
        ms = sm["macros"]
        se = sm["sign_tests_vs_v1_primary"]["E34_edge_clique_guard"]
        sc = sm["sign_tests_vs_v1_primary"]["E31_collection_clique_guard"]
        sr = sm["sign_tests_vs_v1_primary"]["E34_rule_only_cn_jaccard"]
        sv2 = sm["sign_tests_vs_v1_primary"]["V2_monotone_pruner"]
        print(
            f"  {sk:16s} | V1={ms['V1_unpruned_ba']:5.2f} | "
            f"V2={ms['V2_monotone_pruner']:5.2f} ({sv2['delta_mean']:+5.2f}, p={sv2['exact_sign_test_p_two_sided']:.4f}) | "
            f"E31={ms['E31_collection_clique_guard']:5.2f} ({sc['delta_mean']:+5.2f}, p={sc['exact_sign_test_p_two_sided']:.4f}) | "
            f"E34-Edge={ms['E34_edge_clique_guard']:5.2f} ({se['delta_mean']:+5.2f}, p={se['exact_sign_test_p_two_sided']:.4f}) | "
            f"Rule={ms['E34_rule_only_cn_jaccard']:5.2f} ({sr['delta_mean']:+5.2f}, p={sr['exact_sign_test_p_two_sided']:.4f})"
        )
    print(f"  Edge-CG overhead: median={med_ecg_ms:.3f} ms, max={max_ecg_ms:.3f} ms | Rule-Only median={med_rule_ms:.3f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
