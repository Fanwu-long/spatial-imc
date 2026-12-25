"""E28: Pre-registered Partition-First Feed-Forward Foundation Model Routing (Router v2) & OOD-Safe Pruner Study.

Evaluates across all 21 real multi-scene collections (2,703 images):
  - IMC25 Train (13 collections, 1,945 images): 13-fold LODO threshold selection for Router v2
  - ETH3D OOD (3 collections, 294 images, laser GT): zero-shot evaluation
  - External E24 (5 collections, 464 images): zero-shot evaluation

Candidates per cluster: {BA, DA3, Pi3, Pi3+BA-refine} (+ optional VGGT cleanly skipped when absent).
All selection signals and OOD-safe pruner statistics are strictly GT-free.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import gc
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from research.studies.e24_external import _models_dir_to_preds, _score_preds
from research.studies.e28_glomap_fix_and_sensitivity import _recover_clusters_from_clean_db
from research.studies.external_baselines import _extract_cluster_sqlite_db
from spatial_imc.config import get_settings
from spatial_imc.foundation.backends import (
    DA3Backend,
    Pi3Backend,
    PoseMap,
    VGGTBackend,
    refine_poses_with_ba,
)
from spatial_imc.foundation.router_v2 import (
    DEFAULT_ROUTER_V2_LODO_GRID,
    ClusterSignalsV2,
    compute_pairwise_pose_disagreement_deg,
    scene_clustered_bootstrap_ci,
    select_cluster_candidate_v2,
)
from spatial_imc.graph_ml.edge_pruner import (
    EdgeObservation,
    MatchGraphEdgePruner,
    build_edge_feature_matrix,
)
from spatial_imc.reconstruction.cluster_benchmark import (
    rank_reconstruction_dirs,
    run_pruned_sfm_from_db,
)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PREREG = REPO / "experiments" / "E28.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e28_partition_first_router_v2.json"
STRIDE = 2147483647


def _load_db_edges_as_obs(db_path: Path, dataset_name: str) -> tuple[list[EdgeObservation], int]:
    """Load verified match-graph edges from a COLMAP SQLite DB into EdgeObservation records (GT-free)."""
    with closing(sqlite3.connect(str(db_path))) as con:
        imgs = {int(iid): str(nm) for iid, nm in con.execute("SELECT image_id, name FROM images").fetchall()}
        raw_m = {int(p): int(r) for p, r in con.execute("SELECT pair_id, rows FROM matches").fetchall()}
        tvg = con.execute("SELECT pair_id, rows, config FROM two_view_geometries WHERE rows > 0").fetchall()
    obs: list[EdgeObservation] = []
    for pid, inl, cfg in tvg:
        p = int(pid)
        i1, i2 = p // STRIDE, p % STRIDE
        if i1 not in imgs or i2 not in imgs:
            continue
        n1, n2 = imgs[i1], imgs[i2]
        if n1 > n2:
            n1, n2 = n2, n1
        rm = max(int(raw_m.get(p, int(inl))), int(inl), 1)
        obs.append(
            EdgeObservation(
                dataset=dataset_name,
                image0=n1,
                image1=n2,
                raw_matches=rm,
                inliers=int(inl),
                conf_mean=0.5,
                conf_median=0.5,
                conf_p90=0.8,
                conf_std=0.1,
                spatial_spread_0=0.5,
                spatial_spread_1=0.5,
                visual_cosine=0.5,
                geom_config=int(cfg or 2),
            )
        )
    return obs, len(imgs)


def _extract_ba_poses_and_reproj(
    models_dir: Path,
) -> tuple[PoseMap, dict[str, str], dict[str, float]]:
    """Load largest-first BA poses, model IDs, and per-model median reprojection errors."""
    import pycolmap

    poses: PoseMap = {}
    mids: dict[str, str] = {}
    reproj_by_mid: dict[str, float] = {}
    if not models_dir.is_dir():
        return poses, mids, reproj_by_mid
    raw_recs: list[tuple[int, int, Path, Any]] = []
    for d in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        if not (d / "images.bin").is_file():
            continue
        try:
            rec = pycolmap.Reconstruction()
            rec.read_binary(str(d))
            raw_recs.append((int(rec.num_reg_images()), int(rec.num_points3D()), d, rec))
        except Exception:
            continue
    for _, _, d, rec in rank_reconstruction_dirs(raw_recs):
        errs = [float(p.error) for p in rec.points3D.values() if p.error >= 0]
        reproj_by_mid[d.name] = round(float(np.median(errs)), 4) if errs else 99.0
        for im in rec.images.values():
            if not im.has_pose or im.name in poses:
                continue
            cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
            poses[im.name] = (
                np.asarray(cfw.rotation.matrix(), dtype=np.float64),
                np.asarray(cfw.translation, dtype=np.float64),
            )
            mids[im.name] = d.name
    return poses, mids, reproj_by_mid


def _save_pose_cache(path: Path, poses: PoseMap) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(poses.keys())
    if not names:
        np.savez(path, names=np.array([], dtype=object), R=np.zeros((0, 3, 3)), t=np.zeros((0, 3)))
        return
    r_arr = np.stack([poses[n][0] for n in names], axis=0)
    t_arr = np.stack([poses[n][1] for n in names], axis=0)
    np.savez(path, names=np.array(names, dtype=object), R=r_arr, t=t_arr)


def _load_pose_cache(path: Path) -> PoseMap:
    if not path.is_file():
        return {}
    d = np.load(path, allow_pickle=True)
    names = list(d["names"].tolist())
    r_arr = d["R"]
    t_arr = d["t"]
    return {str(nm): (np.asarray(r_arr[i], dtype=np.float64), np.asarray(t_arr[i], dtype=np.float64)) for i, nm in enumerate(names)}


def _build_collection_manifest(
    e09_root: Path,
    raw_dir: Path,
    e21_work: Path,
    e24_work: Path,
) -> list[dict[str, Any]]:
    e09 = json.loads((REPO / "benchmarks/routing_study/e09_routing_study.json").read_text(encoding="utf-8"))
    e21 = json.loads((REPO / "benchmarks/routing_study/e21_eth3d_ood.json").read_text(encoding="utf-8"))
    e23 = json.loads((REPO / "benchmarks/routing_study/e23_collapse_and_fold_guard.json").read_text(encoding="utf-8"))
    e24 = json.loads((REPO / "benchmarks/routing_study/e24_external_validation.json").read_text(encoding="utf-8"))

    fold_flagged_imc = {
        ds for ds, info in e23["per_dataset_imc25"].items() if info.get("fold_detected")
    }
    fold_flagged_eth = {
        ds for ds, info in e23["per_collection_eth3d"].items() if info.get("fold_detected")
    }

    items: list[dict[str, Any]] = []
    # 1. IMC25 (13)
    for ds in sorted(e09["per_dataset"].keys()):
        ds_info = e09["per_dataset"][ds]
        v = ds_info["variants"]
        items.append({
            "suite": "imc25",
            "name": ds,
            "img_dir": raw_dir / "train" / ds,
            "unpruned_db": e09_root / ds / "unpruned_ba" / "database.db",
            "clean_db": e09_root / ds / "clean_ba" / "database.db",
            "clean_models": e09_root / ds / "clean_ba" / "models",
            "gt_csv": raw_dir / "train_labels.csv",
            "th_csv": raw_dir / "train_thresholds.csv",
            "filter_ds": True,
            "fold_flagged_dataset": ds in fold_flagged_imc,
            "ref_v1": float(v["V1_unpruned_ba"]["imc25"]),
            "ref_v2": float(v["V2_clean_ba"]["imc25"]),
            "ref_v4_da3": float(v["V4_always_fm"]["imc25"]),
            "ref_v5": float(v["V5_router"]["imc25"]),
            "ref_pi3_unpart": None,
        })
    # 2. ETH3D OOD (3)
    for col in sorted(e21["per_collection"].keys()):
        v = e21["per_collection"][col]["variants"]
        base = e21_work / col
        items.append({
            "suite": "eth3d",
            "name": col,
            "img_dir": base / "dump" / "images",
            "unpruned_db": base / "v1_unpruned_ba" / "database.db",
            "clean_db": base / "v2_clean_ba" / "database.db",
            "clean_models": base / "v2_clean_ba" / "models",
            "gt_csv": base / "dump" / "gt_labels.csv",
            "th_csv": base / "dump" / "thresholds.csv",
            "filter_ds": False,
            "fold_flagged_dataset": col in fold_flagged_eth,
            "ref_v1": float(v["V1_unpruned_ba"]["imc25"]),
            "ref_v2": float(v["V2_clean_ba"]["imc25"]),
            "ref_v4_da3": float(v["V4_partition_da3"]["imc25"]),
            "ref_v5": float(v["V5_router"]["imc25"]),
            "ref_pi3_unpart": None,
        })
    # 3. External E24 (5)
    for col in list(e24["per_collection"].keys()):
        v = e24["per_collection"][col]["variants"]
        base = e24_work / col
        items.append({
            "suite": "e24",
            "name": col,
            "img_dir": base / "dump" / "images",
            "unpruned_db": base / "v1_unpruned_ba" / "database.db",
            "clean_db": base / "v2_clean_ba" / "database.db",
            "clean_models": base / "v2_clean_ba" / "models",
            "gt_csv": base / "dump" / "gt_labels.csv",
            "th_csv": base / "dump" / "thresholds.csv",
            "filter_ds": False,
            "fold_flagged_dataset": False,
            "ref_v1": float(v["V1_unpruned_ba"]["imc25"]),
            "ref_v2": float(v["V2_clean_ba"]["imc25"]),
            "ref_v4_da3": float(v["V4_partition_da3"]["imc25"]),
            "ref_v5": float(v["V5_router"]["imc25"]),
            "ref_pi3_unpart": float(v["Pi3_unpartitioned"]["imc25"]),
        })
    return items


def _load_gt_th(item: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    gt_df = pd.read_csv(item["gt_csv"])
    th_df = pd.read_csv(item["th_csv"])
    if item["filter_ds"]:
        gt_df = gt_df[gt_df["dataset"] == item["name"]].copy()
        th_df = th_df[th_df["dataset"] == item["name"]].copy()
    return gt_df, th_df


def _compose_cluster_preds(
    all_names: list[str],
    clusters: list[list[str]],
    choices: tuple[str, ...],
    cand_poses: list[dict[str, PoseMap]],
    ba_model_ids: dict[str, str],
) -> dict[str, tuple[str, np.ndarray | None, np.ndarray | None]]:
    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {}
    for ci, (cl, ch) in enumerate(zip(clusters, choices)):
        cid = f"cluster_{ci}"
        pmap = cand_poses[ci].get(ch, {})
        for nm in cl:
            if nm in pmap and nm not in preds:
                lbl = f"{cid}_{ba_model_ids[nm]}" if (ch == "BA" and nm in ba_model_ids) else cid
                preds[nm] = (lbl, pmap[nm][0], pmap[nm][1])
    for nm in all_names:
        preds.setdefault(nm, ("outliers", None, None))
    return preds


def main(argv: list[str] | None = None) -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    ap.add_argument("--e09-root", type=Path, default=s.e09_root or (s.runs_root / "e09"))
    ap.add_argument("--raw-dir", type=Path, default=s.raw_dir or (s.data_root / "raw"))
    ap.add_argument("--e21-work", type=Path, default=s.e21_root or (s.runs_root / "e21_eth3d_ood" / "runs"))
    ap.add_argument("--e24-work", type=Path, default=s.e24_work_root or (s.runs_root / "e24_external" / "runs"))
    ap.add_argument("--work-dir", type=Path, default=s.runs_root / "e28_router_v2")
    ap.add_argument("--metric-dir", type=Path, default=s.metric_dir or (s.data_root / "metric"))
    ap.add_argument("--da3-src", type=Path, default=s.da3_src_path)
    ap.add_argument("--pi3-src", type=Path, default=s.pi3_src_path)
    ap.add_argument("--pi3-ckpt", type=Path, default=s.pi3_ckpt_path)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    prereg = json.loads(args.prereg.read_text(encoding="utf-8"))
    fp = prereg["frozen_parameters"]
    sys.path.insert(0, str(args.metric_dir))
    import metric as imc_metric  # noqa: E402

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(0.92)
    except Exception:
        pass

    vggt = VGGTBackend()
    pi3_be = Pi3Backend(
        pi3_src_path=args.pi3_src,
        pi3_ckpt_path=args.pi3_ckpt,
        pixel_limit=int(fp["backends"]["Pi3"]["pixel_limit"]),
        max_window_views=int(fp["backends"]["Pi3"]["max_window_views"]),
        window_overlap=int(fp["backends"]["Pi3"]["window_overlap"]),
    )
    da3_be = DA3Backend(
        model_id=str(fp["backends"]["DA3"]["model_id"]),
        process_res=int(fp["backends"]["DA3"]["process_res"]),
        da3_src_path=args.da3_src,
    )

    backend_availability = {
        "DA3": {"available": da3_be.is_available(), "reason": da3_be.unavailable_reason()},
        "Pi3": {"available": pi3_be.is_available(), "reason": pi3_be.unavailable_reason()},
        "VGGT": {"available": vggt.is_available(), "reason": vggt.unavailable_reason()},
    }
    print("[E28] Backend availability:", json.dumps(backend_availability), flush=True)

    items = _build_collection_manifest(args.e09_root, args.raw_dir, args.e21_work, args.e24_work)
    cache_root = args.work_dir / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    part_fp = {"edge_threshold": 0.45, "partition_min_cluster_size": 3, "partition_max_cluster_size": 128}

    # --- Phase 1A: Pi3 inference across all 21 collections (unpartitioned + per-cluster) ---
    col_clusters: dict[str, list[list[str]]] = {}
    col_names_all: dict[str, list[str]] = {}
    pi3_unpart_scores: dict[str, float] = {}
    pi3_unpart_status: dict[str, str] = {}

    for item in items:
        col = item["name"]
        gt_df, th_df = _load_gt_th(item)
        image_names = sorted(gt_df["image"].tolist())
        col_names_all[col] = image_names
        clusters = _recover_clusters_from_clean_db(item["clean_db"], image_names, part_fp)
        col_clusters[col] = clusters

        # Unpartitioned Pi3
        up_meta_p = cache_root / col / "pi3_unpart.json"
        if item["ref_pi3_unpart"] is not None:
            pi3_unpart_scores[col] = float(item["ref_pi3_unpart"])
            pi3_unpart_status[col] = "reused_e24"
        elif up_meta_p.is_file():
            meta = json.loads(up_meta_p.read_text(encoding="utf-8"))
            pi3_unpart_scores[col] = float(meta["imc25"])
            pi3_unpart_status[col] = str(meta["status"])
        else:
            if len(image_names) > 100:
                sc_val, st_str = 0.0, "oom_skipped_gt100"
            else:
                res_u = pi3_be.reconstruct_cluster(
                    [item["img_dir"] / n for n in image_names],
                    cache_root / col / "_tmp_pi3u",
                    device="cuda",
                    max_window_views=128,
                    window_overlap=0,
                )
                print(
                    f"[Pi3-unpart] {col} (N={len(image_names)}): {res_u.status} "
                    f"({res_u.elapsed_seconds}s, peak={res_u.peak_vram_gb}GB)",
                    flush=True,
                )
                if res_u.status == "ok" and res_u.poses_w2c:
                    up_preds = {
                        n: ("cluster_0", res_u.poses_w2c[n][0], res_u.poses_w2c[n][1])
                        if n in res_u.poses_w2c
                        else ("outliers", None, None)
                        for n in image_names
                    }
                    sc_val = float(_score_preds(up_preds, col, gt_df, th_df, imc_metric)["imc25"])
                    st_str = "ok"
                else:
                    sc_val, st_str = 0.0, res_u.status
            up_meta_p.parent.mkdir(parents=True, exist_ok=True)
            up_meta_p.write_text(json.dumps({"imc25": round(sc_val, 4), "status": st_str}), encoding="utf-8")
            pi3_unpart_scores[col] = round(sc_val, 4)
            pi3_unpart_status[col] = st_str

        # Partitioned Pi3 per cluster
        for ci, cl in enumerate(clusters):
            p_npz = cache_root / col / f"pi3_c{ci}.npz"
            if p_npz.is_file():
                continue
            res_c = pi3_be.reconstruct_cluster(
                [item["img_dir"] / n for n in cl], cache_root / col / f"_tmp_pi3_c{ci}", device="cuda"
            )
            _save_pose_cache(p_npz, res_c.poses_w2c)
            print(f"[Pi3] {col} c{ci} (N={len(cl)}): {res_c.status} ({res_c.elapsed_seconds}s, win={res_c.n_windows})", flush=True)

    pi3_be.unload()
    gc.collect()

    # --- Phase 1B: DA3 inference per cluster (cached cleanly) ---
    for item in items:
        col = item["name"]
        clusters = col_clusters[col]
        for ci, cl in enumerate(clusters):
            d_npz = cache_root / col / f"da3_c{ci}.npz"
            if d_npz.is_file():
                continue
            tmp_da3 = cache_root / col / f"_tmp_da3_c{ci}"
            res_d = da3_be.reconstruct_cluster([item["img_dir"] / n for n in cl], tmp_da3, device="cuda")
            _save_pose_cache(d_npz, res_d.poses_w2c)
            if tmp_da3.exists():
                import shutil
                shutil.rmtree(tmp_da3, ignore_errors=True)
            print(f"[DA3] {col} c{ci} (N={len(cl)}): {res_d.status} ({res_d.elapsed_seconds}s)", flush=True)

    # Free GPU before CPU BA refinement & scoring
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()

    # --- Phase 2: BA refinement, GT-free signals, OOD-safe pruner ablation, & memoized scoring ---
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
    ood_cfg = fp["ood_safe_pruner"]
    ba_ref_cfg = fp["ba_refine"]

    per_collection_data: dict[str, Any] = {}
    col_scorers: dict[str, Any] = {}
    col_signals: dict[str, list[ClusterSignalsV2]] = {}
    col_avails: dict[str, list[set[str]]] = {}

    for item in items:
        col = item["name"]
        suite = item["suite"]
        gt_df, th_df = _load_gt_th(item)
        image_names = col_names_all[col]
        clusters = col_clusters[col]

        # 2A. OOD-safe pruner ablation
        ood_cache_p = cache_root / col / "ood_pruner.json"
        if ood_cache_p.is_file():
            ood_res = json.loads(ood_cache_p.read_text(encoding="utf-8"))
        else:
            obs, n_db_imgs = _load_db_edges_as_obs(item["unpruned_db"], col)
            X_obs = build_edge_feature_matrix(obs)
            mask_ood, info_ood = pruner.keep_mask_ood_safe(
                obs,
                X_obs,
                num_images=max(n_db_imgs, len(image_names)),
                base_threshold=float(ood_cfg["base_threshold"]),
                relaxed_threshold=float(ood_cfg["relaxed_threshold"]),
                z_relax=float(ood_cfg["z_relax"]),
                z_skip=float(ood_cfg["z_skip"]),
                min_node_degree=int(ood_cfg["min_node_degree"]),
                min_rescue_prob=float(ood_cfg["min_rescue_prob"]),
            )
            ood_mode = str(info_ood["ood_mode"])
            if ood_mode == "skip_ood":
                ood_imc25 = float(item["ref_v1"])
            elif ood_mode == "standard":
                ood_imc25 = float(item["ref_v2"])
            else:
                drop_pairs = {
                    (e.image0, e.image1) if e.image0 < e.image1 else (e.image1, e.image0)
                    for e, k in zip(obs, mask_ood)
                    if not k
                }
                with tempfile.TemporaryDirectory() as td:
                    m_dir, _ = run_pruned_sfm_from_db(
                        source_db_path=item["unpruned_db"],
                        scene_dir=item["img_dir"],
                        image_names=image_names,
                        pruned_work_dir=Path(td) / "ood_relaxed_ba",
                        drop_pairs=drop_pairs,
                        num_threads=1,
                        seed=42,
                    )
                    ood_imc25 = float(
                        _score_preds(_models_dir_to_preds(m_dir, image_names), col, gt_df, th_df, imc_metric)["imc25"]
                    )
            ood_res = {
                **info_ood,
                "v1_unpruned_imc25": round(float(item["ref_v1"]), 4),
                "v2_standard_pruner_imc25": round(float(item["ref_v2"]), 4),
                "ood_safe_pruner_imc25": round(ood_imc25, 4),
                "delta_ood_safe_vs_v2": round(ood_imc25 - float(item["ref_v2"]), 4),
            }
            ood_cache_p.write_text(json.dumps(ood_res, indent=2), encoding="utf-8")

        # 2B. Load BA poses + per-model reprojection error
        ba_poses_rt, ba_mids, ba_reproj_by_mid = _extract_ba_poses_and_reproj(item["clean_models"])

        cand_poses: list[dict[str, PoseMap]] = []
        sigs: list[ClusterSignalsV2] = []
        avails: list[set[str]] = []

        for ci, cl in enumerate(clusters):
            pi3_p = _load_pose_cache(cache_root / col / f"pi3_c{ci}.npz")
            da3_p = _load_pose_cache(cache_root / col / f"da3_c{ci}.npz")
            ba_p = {n: ba_poses_rt[n] for n in cl if n in ba_poses_rt}

            # Pi3 + BA-refine (cached)
            ref_npz = cache_root / col / f"pi3ref_c{ci}.npz"
            ref_meta_p = cache_root / col / f"pi3ref_c{ci}.json"
            if ref_npz.is_file() and ref_meta_p.is_file():
                ref_p = _load_pose_cache(ref_npz)
                ref_meta = json.loads(ref_meta_p.read_text(encoding="utf-8"))
            else:
                with tempfile.TemporaryDirectory() as td:
                    sub_db = Path(td) / "sub.db"
                    _extract_cluster_sqlite_db(item["clean_db"], sub_db, set(cl))
                    r_out = refine_poses_with_ba(
                        pi3_p,
                        sub_db,
                        item["img_dir"],
                        Path(td),
                        min_triangulated_points=int(ba_ref_cfg["min_triangulated_points"]),
                        max_ba_iterations=int(ba_ref_cfg["max_ba_iterations"]),
                    )
                ref_p = r_out["poses_w2c"]
                ref_meta = {k: v for k, v in r_out.items() if k != "poses_w2c"}
                _save_pose_cache(ref_npz, ref_p)
                ref_meta_p.write_text(json.dumps(ref_meta), encoding="utf-8")

            c_dict: dict[str, PoseMap] = {}
            avail: set[str] = set()
            if len(ba_p) >= 2:
                c_dict["BA"] = ba_p
                avail.add("BA")
            if len(da3_p) >= 2:
                c_dict["DA3"] = da3_p
                avail.add("DA3")
            if len(pi3_p) >= 2:
                c_dict["Pi3"] = pi3_p
                avail.add("Pi3")
            if len(ref_p) >= 2:
                c_dict["Pi3+BA-refine"] = ref_p
                avail.add("Pi3+BA-refine")
            if not avail:
                c_dict["Pi3"] = pi3_p
                avail.add("Pi3")
            cand_poses.append(c_dict)
            avails.append(avail)

            # Compute strictly GT-free ClusterSignalsV2
            reg_in_cl = [n for n in cl if n in ba_poses_rt]
            ba_ratio = len(reg_in_cl) / float(max(1, len(cl)))
            mid_counts: dict[str, int] = {}
            for n in reg_in_cl:
                m = ba_mids.get(n, "")
                mid_counts[m] = mid_counts.get(m, 0) + 1
            dom_mid = max(mid_counts.items(), key=lambda kv: kv[1])[0] if mid_counts else ""
            ba_med_err = float(ba_reproj_by_mid.get(dom_mid, 99.0))
            is_folded = bool(item["fold_flagged_dataset"] and dom_mid == "0")

            sigs.append(
                ClusterSignalsV2(
                    cluster_size=len(cl),
                    ba_reg_ratio=round(ba_ratio, 4),
                    ba_median_reproj_px=round(ba_med_err, 4),
                    ba_fold_detected=is_folded,
                    rot_ba_vs_pi3_deg=compute_pairwise_pose_disagreement_deg(ba_p, pi3_p),
                    rot_pi3_vs_da3_deg=compute_pairwise_pose_disagreement_deg(pi3_p, da3_p),
                    rot_ba_vs_da3_deg=compute_pairwise_pose_disagreement_deg(ba_p, da3_p),
                    pi3_refine_pts=int(ref_meta.get("num_points3d") or 0),
                    pi3_refine_median_reproj_px=float(ref_meta.get("median_reproj_px") or 99.0),
                    rot_pi3_ref_vs_pi3_deg=compute_pairwise_pose_disagreement_deg(ref_p, pi3_p),
                )
            )

        # Memoized exact IMC25 scorer for this collection
        score_cache_p = cache_root / col / "score_cache.json"
        score_cache: dict[str, float] = (
            json.loads(score_cache_p.read_text(encoding="utf-8")) if score_cache_p.is_file() else {}
        )

        def _make_scorer(
            _col: str = col,
            _names: list[str] = image_names,
            _cls: list[list[str]] = clusters,
            _cands: list[dict[str, PoseMap]] = cand_poses,
            _mids: dict[str, str] = ba_mids,
            _gt: pd.DataFrame = gt_df,
            _th: pd.DataFrame = th_df,
            _scache: dict[str, float] = score_cache,
            _sp: Path = score_cache_p,
        ):
            def _score_tuple(choices: tuple[str, ...]) -> float:
                key = "|".join(choices)
                if key not in _scache:
                    preds = _compose_cluster_preds(_names, _cls, choices, _cands, _mids)
                    val = float(_score_preds(preds, _col, _gt, _th, imc_metric)["imc25"])
                    _scache[key] = round(val, 4)
                    _sp.write_text(json.dumps(_scache, indent=2), encoding="utf-8")
                return _scache[key]

            return _score_tuple

        scorer_fn = _make_scorer()
        col_scorers[col] = scorer_fn
        col_signals[col] = sigs
        col_avails[col] = avails

        # Single-backend partitioned scores
        s_ba_part = scorer_fn(tuple("BA" if "BA" in a else next(iter(sorted(a))) for a in avails))
        s_da3_part = scorer_fn(tuple("DA3" if "DA3" in a else next(iter(sorted(a))) for a in avails))
        s_pi3_part = scorer_fn(tuple("Pi3" if "Pi3" in a else next(iter(sorted(a))) for a in avails))
        s_pi3ref_part = scorer_fn(tuple("Pi3+BA-refine" if "Pi3+BA-refine" in a else "Pi3" for a in avails))

        # Evaluate all 72 policies in LODO grid (fast via memoization)
        pol_scores = []
        for pol in DEFAULT_ROUTER_V2_LODO_GRID:
            ch = tuple(select_cluster_candidate_v2(sg, av, pol) for sg, av in zip(sigs, avails))
            pol_scores.append(scorer_fn(ch))

        per_collection_data[col] = {
            "suite": suite,
            "n_images": len(image_names),
            "n_clusters": len(clusters),
            "cluster_sizes": [len(c) for c in clusters],
            "baselines": {
                "V1_unpruned_ba": round(float(item["ref_v1"]), 4),
                "V2_clean_ba": round(float(item["ref_v2"]), 4),
                "V5_router_v1": round(float(item["ref_v5"]), 4),
                "Pi3_unpartitioned": round(pi3_unpart_scores[col], 4),
                "Pi3_unpartitioned_status": pi3_unpart_status[col],
                "BA_partitioned": s_ba_part,
                "DA3_partitioned": s_da3_part,
                "Pi3_partitioned": s_pi3_part,
                "Pi3_BA_refine_partitioned": s_pi3ref_part,
            },
            "ood_pruner_ablation": ood_res,
            "cluster_signals": [sg.to_dict() for sg in sigs],
            "_policy_scores": pol_scores,
        }
        print(
            f"[E28 {suite:5s}] {col:32s} V1={item['ref_v1']:5.2f} V2={item['ref_v2']:5.2f} "
            f"OOD={ood_res['ood_safe_pruner_imc25']:5.2f}({ood_res['ood_mode']:9s}) "
            f"Pi3u={pi3_unpart_scores[col]:5.2f} Pi3p={s_pi3_part:5.2f} Pi3+BA={s_pi3ref_part:5.2f}",
            flush=True,
        )

    # --- Phase 3: Strict 13-fold LODO on IMC25 + Zero-shot ETH3D & E24 ---
    imc_cols = [it["name"] for it in items if it["suite"] == "imc25"]
    eth_cols = [it["name"] for it in items if it["suite"] == "eth3d"]
    e24_cols = [it["name"] for it in items if it["suite"] == "e24"]
    all_cols = [it["name"] for it in items]

    n_pol = len(DEFAULT_ROUTER_V2_LODO_GRID)
    # 13-fold LODO on IMC25
    lodo_imc_scores: dict[str, float] = {}
    lodo_selected_idx: dict[str, int] = {}
    for hold in imc_cols:
        train_cols = [c for c in imc_cols if c != hold]
        best_idx = max(
            range(n_pol),
            key=lambda pi: float(np.mean([per_collection_data[c]["_policy_scores"][pi] for c in train_cols])),
        )
        lodo_selected_idx[hold] = best_idx
        lodo_imc_scores[hold] = per_collection_data[hold]["_policy_scores"][best_idx]

    # Consensus policy fitted strictly on all 13 IMC25 collections -> applied zero-shot to ETH3D & E24
    best_imc_idx = max(
        range(n_pol),
        key=lambda pi: float(np.mean([per_collection_data[c]["_policy_scores"][pi] for c in imc_cols])),
    )
    frozen_policy = DEFAULT_ROUTER_V2_LODO_GRID[best_imc_idx]

    for col in all_cols:
        d = per_collection_data[col]
        pol_scores = d.pop("_policy_scores")
        best_pol_oracle = max(pol_scores)
        if d["suite"] == "imc25":
            rv2_score = lodo_imc_scores[col]
            used_pol = DEFAULT_ROUTER_V2_LODO_GRID[lodo_selected_idx[col]]
            eval_mode = "imc25_13fold_lodo"
        else:
            rv2_score = pol_scores[best_imc_idx]
            used_pol = frozen_policy
            eval_mode = "zero_shot_from_imc25"
        chosen_arms = [
            select_cluster_candidate_v2(sg, av, used_pol)
            for sg, av in zip(col_signals[col], col_avails[col])
        ]
        d["router_v2"] = {
            "eval_mode": eval_mode,
            "imc25": round(rv2_score, 4),
            "choices": chosen_arms,
            "delta_vs_v1": round(rv2_score - d["baselines"]["V1_unpruned_ba"], 4),
            "delta_vs_v2": round(rv2_score - d["baselines"]["V2_clean_ba"], 4),
            "delta_vs_pi3_part": round(rv2_score - d["baselines"]["Pi3_partitioned"], 4),
            "policy_grid_oracle_imc25": round(best_pol_oracle, 4),
        }

    def _suite_summary(cols_subset: list[str]) -> dict[str, Any]:
        def _mean(fn: Any) -> float:
            return round(float(np.mean([fn(per_collection_data[c]) for c in cols_subset])), 4)

        b_keys = [
            "V1_unpruned_ba",
            "V2_clean_ba",
            "V5_router_v1",
            "Pi3_unpartitioned",
            "BA_partitioned",
            "DA3_partitioned",
            "Pi3_partitioned",
            "Pi3_BA_refine_partitioned",
        ]
        macros = {k: _mean(lambda d, _k=k: d["baselines"][_k]) for k in b_keys}
        macros["Router_v2"] = _mean(lambda d: d["router_v2"]["imc25"])
        macros["OOD_safe_pruner_BA"] = _mean(lambda d: d["ood_pruner_ablation"]["ood_safe_pruner_imc25"])
        macros["Policy_grid_oracle"] = _mean(lambda d: d["router_v2"]["policy_grid_oracle_imc25"])

        # Scene-clustered bootstrap 95% CIs (collections as independent scene clusters)
        cis = {
            "Pi3_part_minus_unpart": scene_clustered_bootstrap_ci(
                {c: [per_collection_data[c]["baselines"]["Pi3_partitioned"] - per_collection_data[c]["baselines"]["Pi3_unpartitioned"]] for c in cols_subset}
            ),
            "Router_v2_minus_V1": scene_clustered_bootstrap_ci(
                {c: [per_collection_data[c]["router_v2"]["delta_vs_v1"]] for c in cols_subset}
            ),
            "Router_v2_minus_V2": scene_clustered_bootstrap_ci(
                {c: [per_collection_data[c]["router_v2"]["delta_vs_v2"]] for c in cols_subset}
            ),
            "Router_v2_minus_Pi3_part": scene_clustered_bootstrap_ci(
                {c: [per_collection_data[c]["router_v2"]["delta_vs_pi3_part"]] for c in cols_subset}
            ),
            "OOD_safe_minus_V2": scene_clustered_bootstrap_ci(
                {c: [per_collection_data[c]["ood_pruner_ablation"]["delta_ood_safe_vs_v2"]] for c in cols_subset}
            ),
        }
        return {"n_collections": len(cols_subset), "macros": macros, "scene_clustered_bootstrap_95ci": cis}

    sum_imc = _suite_summary(imc_cols)
    sum_eth = _suite_summary(eth_cols)
    sum_e24 = _suite_summary(e24_cols)
    sum_all = _suite_summary(all_cols)

    # Evaluate pre-registered gates from experiments/E28.json strictly
    gate_actuals = {
        "pi3_part_minus_unpart_all21_macro": round(
            sum_all["macros"]["Pi3_partitioned"] - sum_all["macros"]["Pi3_unpartitioned"], 4
        ),
        "router_v2_e24_macro": sum_e24["macros"]["Router_v2"],
        "router_v2_imc25_lodo_macro": sum_imc["macros"]["Router_v2"],
        "ood_safe_pruner_e24_macro": sum_e24["macros"]["OOD_safe_pruner_BA"],
    }
    ops = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "==": lambda a, b: abs(a - b) <= 1e-6}
    gate_eval = []
    for g in prereg["acceptance_gate"]:
        act = gate_actuals[g["metric"]]
        passed = bool(ops[g["op"]](float(act), float(g["value"])))
        gate_eval.append({"metric": g["metric"], "op": g["op"], "target": g["value"], "actual": act, "passed": passed})
    all_passed = all(g["passed"] for g in gate_eval)

    payload = {
        "schema_version": "1.0",
        "experiment_id": prereg["id"],
        "preregistration_file": "experiments/E28.json",
        "preregistration_git_tag": "e28-prereg",
        "preregistration_release_url": "https://github.com/Fanwu-long/spatial-imc/releases/tag/e28-prereg",
        "backend_availability": backend_availability,
        "frozen_imc25_consensus_policy": frozen_policy.to_dict(),
        "lodo_policy_stability_imc25": {
            "n_folds": len(imc_cols),
            "n_unique_selected_policies": len(set(lodo_selected_idx.values())),
            "selected_policy_indices": lodo_selected_idx,
        },
        "preregistered_gate_evaluation": gate_eval,
        "preregistered_gate_all_passed": all_passed,
        "preregistered_verdict": "accepted" if all_passed else "rejected",
        "gate_metrics": gate_actuals,
        "summary_imc25_13": sum_imc,
        "summary_eth3d_3": sum_eth,
        "summary_e24_5": sum_e24,
        "summary_all_21": sum_all,
        "per_collection": per_collection_data,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n================ E28 21-COLLECTION SUMMARY ================")
    print(json.dumps({
        "verdict": payload["preregistered_verdict"],
        "gates": gate_eval,
        "consensus_policy": payload["frozen_imc25_consensus_policy"],
        "IMC25_13": sum_imc["macros"],
        "ETH3D_3": sum_eth["macros"],
        "E24_5": sum_e24["macros"],
        "ALL_21": sum_all["macros"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
