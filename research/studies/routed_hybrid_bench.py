"""Reproducible End-to-End Runner for Spatial-IMC Topology-Routed Hybrid + CGRSB (E06).

Directly invokes ``spatial_imc.foundation.hybrid_pipeline.run_routed_hybrid_3d`` across
multi-scene IMC25 benchmarks, executing:
  - Path A (``ba_pose_conditioned_da3``): feeds verified sparse BA ``input_extrinsics``
    and ``input_intrinsics`` into Depth Anything 3 when BA succeeds (preserving exact BA
    poses while lifting dense colored geometry and recording pre-cap ``raw_valid_points3d``).
  - Path B (``unposed_da3_rescue``): rescues BA-collapsed textureless scenes (``stairs``)
    via graph-partitioned unposed DA3 + CGRSB verification.

Scores the exact returned predictions with official IMC25 ``metric.py`` and standard
foundation pose metrics (RRA@5, RRA@15, Median Relative Rotation Error, Umeyama ATE),
and exports ``benchmarks/foundation_4gen/<scene>/routed_hybrid/pointcloud_preview.json``
plus ``benchmarks/foundation_4gen/routed_hybrid_summary.json``.
"""
from __future__ import annotations

import argparse
from contextlib import closing, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from spatial_imc.foundation.da3_reconstructor import DA3Config
from spatial_imc.foundation.hybrid_pipeline import (
    RoutingPolicy,
    partition_match_graph_to_clusters,
    run_routed_hybrid_3d,
)
from spatial_imc.reconstruction.ply_exporter import export_colmap_model_to_ply


def load_verified_graph_from_db(
    db_path: Path,
) -> tuple[list[str], list[tuple[str, str]], list[float], dict[tuple[str, str], float]]:
    """Read verified match graph and symmetric edge weights from a COLMAP SQLite database."""
    with closing(sqlite3.connect(str(db_path))) as conn:
        id_to_name = dict(conn.execute("SELECT image_id, name FROM images").fetchall())
        raw_matches = {int(pid): int(r or 0) for pid, r in conn.execute("SELECT pair_id, rows FROM matches")}
        edges: list[tuple[str, str]] = []
        scores: list[float] = []
        edge_weights: dict[tuple[str, str], float] = {}
        for pair_id, rows in conn.execute("SELECT pair_id, rows FROM two_view_geometries"):
            inliers = int(rows or 0)
            if inliers < 35:
                continue
            pid = int(pair_id)
            img2 = pid % 2147483647
            img1 = (pid - img2) // 2147483647
            if img1 not in id_to_name or img2 not in id_to_name:
                continue
            rm = max(raw_matches.get(pid, inliers), inliers)
            ratio = inliers / float(rm) if rm > 0 else 0.0
            if ratio < 0.45:
                continue
            u, v = id_to_name[img1], id_to_name[img2]
            w = min(1.0, (inliers / 80.0) * ratio)
            edges.append((u, v))
            scores.append(w)
            edge_weights[(u, v)] = w
    return sorted(id_to_name.values()), edges, scores, edge_weights


def load_ba_poses_and_points(
    models_dir: Path,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]], dict[str, str], int]:
    """Load largest-first non-overlapping BA (R, t, K) poses, single-model IDs, and sparse 3D points."""
    import pycolmap

    recs = []
    if models_dir.is_dir():
        for d in sorted(p for p in models_dir.iterdir() if p.is_dir()):
            try:
                r = pycolmap.Reconstruction(str(d))
                if r.num_reg_images() >= 3:
                    recs.append((r.num_reg_images(), int(r.num_points3D()), d, r))
            except Exception:
                continue
    recs.sort(key=lambda x: (-x[0], -x[1], x[2].name))

    poses: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
    model_ids: dict[str, str] = {}
    total_pts = 0
    for m_idx, (_, n_pts, _, rec) in enumerate(recs):
        total_pts += n_pts
        m_tag = f"ba_model_{m_idx}"
        for img in rec.images.values():
            if img.name in poses:
                continue
            cfw = img.cam_from_world()
            cam = rec.cameras[img.camera_id]
            k = np.eye(3, dtype=np.float64)
            params = np.asarray(cam.params, dtype=np.float64)
            if len(params) >= 4 and cam.model.name in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE"):
                k[0, 0], k[1, 1], k[0, 2], k[1, 2] = params[0], params[1], params[2], params[3]
            else:
                k[0, 0] = k[1, 1] = params[0]
                k[0, 2], k[1, 2] = params[1], params[2]
            poses[img.name] = (cfw.rotation.matrix().copy(), cfw.translation.copy(), k)
            model_ids[img.name] = m_tag
    return poses, model_ids, total_pts


def parse_pose_str(r_str: str, t_str: str) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        r = np.array([float(x) for x in str(r_str).split(";")], dtype=np.float64).reshape(3, 3)
        t = np.array([float(x) for x in str(t_str).split(";")], dtype=np.float64).reshape(3)
        if not (np.isfinite(r).all() and np.isfinite(t).all()):
            return None
        return r, t
    except Exception:
        return None


def compute_foundation_pose_metrics(
    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]],
    gt_ds: pd.DataFrame,
) -> dict[str, float | None]:
    rot_errs: list[float] = []
    cam_errs: list[float] = []
    total_gt_pairs = 0

    for gt_scene, grp in gt_ds.groupby("scene"):
        if gt_scene == "outliers":
            continue
        gt_items = []
        for _, row in grp.iterrows():
            parsed = parse_pose_str(row["rotation_matrix"], row["translation_vector"])
            if parsed is not None:
                gt_items.append((row["image"], parsed[0], parsed[1]))
        n_gt = len(gt_items)
        if n_gt < 2:
            continue
        total_gt_pairs += n_gt * (n_gt - 1) // 2

        buckets: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
        for img, rg, tg in gt_items:
            sc, rp, tp = preds.get(img, ("outliers", None, None))
            if sc != "outliers" and rp is not None and tp is not None:
                buckets.setdefault(sc, []).append((rg, tg, rp, tp))
        if not buckets:
            continue
        best = max(buckets.values(), key=len)
        m = len(best)
        if m < 2:
            continue

        for i in range(m):
            rg_i, _, rp_i, _ = best[i]
            for j in range(i + 1, m):
                rg_j, _, rp_j, _ = best[j]
                dr_g = rg_j @ rg_i.T
                dr_p = rp_j @ rp_i.T
                ang = float(np.degrees(np.arccos(np.clip((np.trace(dr_p @ dr_g.T) - 1.0) / 2.0, -1.0, 1.0))))
                rot_errs.append(ang)

        if m >= 3:
            cg = np.array([-rg.T @ tg for rg, tg, _, _ in best])
            cp = np.array([-rp.T @ tp for _, _, rp, tp in best])
            mu_p, mu_g = cp.mean(0), cg.mean(0)
            xp, xg = cp - mu_p, cg - mu_g
            denom = float(np.sum(xp**2)) / m
            if denom > 1e-12:
                u, s, vt = np.linalg.svd((xg.T @ xp) / m)
                d = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
                r_al = u @ np.diag([1.0, 1.0, d]) @ vt
                scale = float(np.sum(s * np.array([1.0, 1.0, d]))) / denom
                t_al = mu_g - scale * (r_al @ mu_p)
                cp_al = scale * (cp @ r_al.T) + t_al
                cam_errs.extend(np.linalg.norm(cp_al - cg, axis=1).tolist())

    if total_gt_pairs == 0:
        return {"rra_5": 0.0, "rra_15": 0.0, "median_rot_err_deg": None, "median_cam_err_m": None}
    return {
        "rra_5": round(100.0 * sum(1 for e in rot_errs if e <= 5.0) / float(total_gt_pairs), 2),
        "rra_15": round(100.0 * sum(1 for e in rot_errs if e <= 15.0) / float(total_gt_pairs), 2),
        "median_rot_err_deg": round(float(np.median(rot_errs)), 2) if rot_errs else None,
        "median_cam_err_m": round(float(np.median(cam_errs)), 4) if cam_errs else None,
    }


def score_imc25(
    imc_metric: Any,
    dataset_name: str,
    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]],
    gt_ds: pd.DataFrame,
    th_ds: pd.DataFrame,
    tmp_dir: Path,
) -> dict[str, float]:
    rows = []
    for _, row in gt_ds.iterrows():
        img = row["image"]
        sc, r_mat, t_vec = preds.get(img, ("outliers", None, None))
        if sc != "outliers" and r_mat is not None and t_vec is not None:
            r_str = ";".join(f"{float(v):.8f}" for v in np.asarray(r_mat).reshape(-1))
            t_str = ";".join(f"{float(v):.8f}" for v in np.asarray(t_vec).reshape(-1))
        else:
            sc = "outliers"
            r_str = ";".join(["nan"] * 9)
            t_str = ";".join(["nan"] * 3)
        rows.append(
            {
                "dataset": dataset_name,
                "scene": sc,
                "image": img,
                "rotation_matrix": r_str,
                "translation_vector": t_str,
            }
        )
    tmp_dir.mkdir(parents=True, exist_ok=True)
    gt_p = tmp_dir / f"{dataset_name}_gt.csv"
    pr_p = tmp_dir / f"{dataset_name}_pred.csv"
    th_p = tmp_dir / f"{dataset_name}_th.csv"
    gt_ds.to_csv(gt_p, index=False)
    pd.DataFrame(rows).to_csv(pr_p, index=False)
    th_ds.to_csv(th_p, index=False)

    buf = io.StringIO()
    with redirect_stdout(buf):
        res = imc_metric.score(gt_csv=str(gt_p), user_csv=str(pr_p), thresholds_csv=str(th_p), verbose=True)
    out_txt = buf.getvalue()
    score_val = float(res[0][0]) if isinstance(res, tuple) and isinstance(res[0], (tuple, list)) else float(res)
    m_re = re.search(r"mAA=([0-9.]+)%,\s*clusterness=([0-9.]+)%", out_txt)
    return {
        "imc25_score": round(score_val, 4),
        "imc25_maa": round(float(m_re.group(1)), 4) if m_re else 0.0,
        "imc25_clust": round(float(m_re.group(2)), 4) if m_re else 0.0,
    }


def main() -> None:
    data_root = Path(os.environ.get("IMC_DATA_ROOT", "./data/imc25"))
    ap = argparse.ArgumentParser(description="Run reproducible E06 Topology-Routed Hybrid + CGRSB benchmark.")
    ap.add_argument("--raw-dir", type=Path, default=data_root / "raw", help="IMC25 raw images & CSV directory (or set IMC_DATA_ROOT)")
    ap.add_argument("--cluster-runs-dir", type=Path, default=data_root / "cluster_runs", help="Precomputed sparse cluster runs directory")
    ap.add_argument("--work-dir", type=Path, default=data_root / "routed_hybrid_runs", help="Output working directory")
    ap.add_argument(
        "--imc-metric-dir",
        type=Path,
        default=Path(os.environ.get("IMC_METRIC_DIR", str(data_root / "vendor" / "imc25-utils"))),
        help="Directory containing official IMC25 metric.py (or set IMC_METRIC_DIR)",
    )
    ap.add_argument("--datasets", nargs="+", default=["ETs", "stairs", "imc2023_haiper", "imc2023_theather_imc2024_church"])
    ap.add_argument("--model", default="depth-anything/DA3-BASE")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--process-res", type=int, default=392)
    ap.add_argument("--da3-src-path", type=str, default=os.environ.get("DA3_SRC_PATH", ""), help="Optional local Depth-Anything-3 src path")
    ap.add_argument("--use-cgrsb", action="store_true", default=True)
    ap.add_argument("--no-cgrsb", dest="use_cgrsb", action="store_false")
    ap.add_argument("--export-sample-ply-dataset", type=str, default=None, help="Optional dataset name to export sample Binary PLY")
    args = ap.parse_args()

    if args.imc_metric_dir.is_dir():
        sys.path.insert(0, str(args.imc_metric_dir))
    import metric as imc_metric

    gt_all = pd.read_csv(args.raw_dir / "train_labels.csv")
    th_all = pd.read_csv(args.raw_dir / "train_thresholds.csv")
    da3_src = args.da3_src_path if args.da3_src_path and Path(args.da3_src_path).is_dir() else None
    cfg = DA3Config(
        model_id=args.model,
        process_res=args.process_res,
        conf_thresh_percentile=40.0,
        max_points=60_000,
        web_max_points=8_000,
        use_ray_pose=False,
        da3_src_path=da3_src,
    )
    policy = RoutingPolicy(min_registered_ratio=0.40, min_sparse_points3d=200, use_cgrsb=args.use_cgrsb)
    repo_bench = REPO / "benchmarks" / "foundation_4gen"
    tmp_eval = args.work_dir / "_eval_tmp"

    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment_id": "E06_routed_hybrid_real",
        "runner": "scripts/run_routed_hybrid_benchmark.py",
        "pipeline_fn": "spatial_imc.foundation.hybrid_pipeline.run_routed_hybrid_3d",
        "model_id": args.model,
        "device": args.device,
        "process_res": args.process_res,
        "routing_policy": {
            "min_registered_ratio": policy.min_registered_ratio,
            "min_sparse_points3d": policy.min_sparse_points3d,
            "use_cgrsb": policy.use_cgrsb,
        },
        "datasets": {},
    }

    scores_list = []
    for ds in args.datasets:
        t0 = time.perf_counter()
        img_dir = args.raw_dir / "train" / ds
        db_path = args.cluster_runs_dir / ds / "aliked_lightglue" / "database.db"
        models_dir = args.cluster_runs_dir / ds / "aliked_lightglue" / "models"
        gt_ds = gt_all[gt_all["dataset"] == ds].copy()
        th_ds = th_all[th_all["dataset"] == ds].copy()

        names, edges, scores, edge_weights = load_verified_graph_from_db(db_path)
        part = partition_match_graph_to_clusters(
            names,
            edges,
            scores,
            score_threshold=0.0,
            min_cluster_size=3,
            prune_weak_bridges=True,
            weak_bridge_threshold=0.55,
            max_cluster_size=52,
        )
        ba_poses, ba_model_ids, ba_sparse_pts = load_ba_poses_and_points(models_dir)

        ds_out = args.work_dir / ds
        if ds_out.exists():
            shutil.rmtree(ds_out)
        bench, preds = run_routed_hybrid_3d(
            ds,
            img_dir,
            part,
            ds_out,
            edge_weights=edge_weights,
            ba_poses_by_image=ba_poses,
            ba_model_id_by_image=ba_model_ids,
            ba_sparse_points=ba_sparse_pts,
            cfg=cfg,
            policy=policy,
            device=args.device,
        )
        # Ensure all GT images exist in preds
        for img in gt_ds["image"]:
            preds.setdefault(img, ("outliers", None, None))

        imc_m = score_imc25(imc_metric, ds, preds, gt_ds, th_ds, tmp_eval)
        pose_m = compute_foundation_pose_metrics(preds, gt_ds)
        raw_pts_total = int(sum(int(c.get("raw_valid_points3d") or 0) for c in bench.cluster_results))
        routes = [c.get("route") for c in bench.cluster_results]

        # Copy compact 3D preview JSON to repo benchmarks/foundation_4gen/<ds>/routed_hybrid/
        if bench.cluster_results and bench.cluster_results[0].get("pointcloud_path"):
            src_pc = Path(bench.cluster_results[0]["pointcloud_path"])
            if src_pc.is_file():
                dst_pc = repo_bench / ds / "routed_hybrid" / "pointcloud_preview.json"
                dst_pc.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_pc, dst_pc)

        # Optional compact Binary PLY + Normals sample export from BA model
        if args.export_sample_ply_dataset and ds == args.export_sample_ply_dataset and models_dir.is_dir():
            cands = sorted(p for p in models_dir.iterdir() if p.is_dir())
            if cands:
                best_m = max(cands, key=lambda c: (c / "points3D.bin").stat().st_size if (c / "points3D.bin").is_file() else 0)
                export_colmap_model_to_ply(best_m, REPO / "docs" / "data" / f"{ds.lower()}_hybrid_sample_binary.ply", binary=True)

        rec_entry = {
            "dataset": ds,
            "total_images": len(gt_ds),
            "num_clusters": bench.num_clusters,
            "cluster_sizes": bench.cluster_sizes,
            "routes_selected": routes,
            "ba_sparse_points3d": ba_sparse_pts,
            "raw_valid_points3d": raw_pts_total,
            "exported_points3d_capped": bench.total_points3d,
            "da3_forward_seconds": bench.elapsed_seconds,
            "peak_vram_gb": bench.peak_vram_gb,
            "wall_seconds": round(time.perf_counter() - t0, 3),
            **imc_m,
            **pose_m,
            "clusters": [
                {
                    "cluster": c["cluster"],
                    "route": c["route"],
                    "num_images": c["num_images"],
                    "raw_valid_points3d": c["raw_valid_points3d"],
                    "exported_points3d": c["exported_points3d"],
                    "mean_confidence": c["mean_confidence"],
                    "elapsed_seconds": c["elapsed_seconds"],
                }
                for c in bench.cluster_results
            ],
        }
        summary["datasets"][ds] = rec_entry
        scores_list.append(imc_m["imc25_score"])
        print(
            f"[E06 {ds:<31}] routes={routes} | IMC25={imc_m['imc25_score']:6.2f} "
            f"(mAA={imc_m['imc25_maa']:5.2f}, clust={imc_m['imc25_clust']:6.2f}) | "
            f"RRA@5={pose_m['rra_5']:5.1f}% medRot={pose_m['median_rot_err_deg']}° | "
            f"raw_pts={raw_pts_total:,} (cap={bench.total_points3d:,}) | da3={bench.elapsed_seconds:.2f}s",
            flush=True,
        )

    summary["macro_imc25_score"] = round(float(np.mean(scores_list)), 4) if scores_list else 0.0
    out_path = repo_bench / "routed_hybrid_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[E06 DONE] Macro IMC25={summary['macro_imc25_score']:.2f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
