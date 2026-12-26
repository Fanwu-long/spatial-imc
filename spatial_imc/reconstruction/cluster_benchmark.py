"""Full multi-scene IMC25 benchmark & Leave-One-Dataset-Out Edge Pruner trainer.

Runs a controlled, reproducible comparison across real-world multi-scene 3D
benchmarks:
  1. `colmap_sift`: Classical COLMAP SIFT + SfM (CVPR 2016)
  2. `aliked_lightglue`: DINOv2 top-K retrieval + ALIKED + LightGlue (TIM'23 + ICCV'23)
  3. `aliked_lightglue_pruned`: Strict Leave-One-Dataset-Out (LODO) trained
     MatchGraphEdgePruner pruning cross-scene/outlier edges before SfM.

Computes official IMC25 harmonic-mean scores (mAA + clustering) and exports
interactive 3D point-cloud previews for the FastAPI 3D Studio.
"""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import time
from typing import Any

import numpy as np
import pandas as pd

from spatial_imc.graph_ml.edge_pruner import (
    EdgeObservation,
)
from spatial_imc.matching.aliked_matcher import (
    extract_neural_features,
    match_neural_feature_pair,
)
from spatial_imc.retrieval.dinov2_retriever import VisualRetriever, select_topk_pairs

COLMAP_PAIR_ID_STRIDE = 2147483647
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _pair_id(id1: int, id2: int) -> int:
    if id1 > id2:
        id1, id2 = id2, id1
    return id1 * COLMAP_PAIR_ID_STRIDE + id2


def _spatial_spread(coords: np.ndarray, w: int, h: int) -> float:
    if len(coords) < 3 or w <= 0 or h <= 0:
        return 0.0
    nx = coords[:, 0] / float(w)
    ny = coords[:, 1] / float(h)
    return float(np.clip((nx.max() - nx.min()) * (ny.max() - ny.min()), 0.0, 1.0))


def rank_reconstruction_dirs(
    recs: list[tuple[int, int, Path, Any]],
    *,
    prefer_consistency: bool = False,
    is_folded_fn: Any | None = None,
) -> list[tuple[int, int, Path, Any]]:
    """Order COLMAP sub-models for non-overlapping pose assignment.

    Default (``prefer_consistency=False``) preserves historical E09 largest-first ordering.
    When ``prefer_consistency=True``:
      - If ``is_folded_fn(model_dir)`` is provided (e.g. wrapping
        ``scripts/detect_pose_fold.py::detect_fold_for_model``), unfolded sub-models
        strictly outrank folded ones before sorting by ``(-num_reg_images, -num_points3D)``.
        This is necessary because folded models can still exhibit low mean reprojection
        error (e.g. ``amy_gardens`` folded ``model 0``: ``0.778 px`` vs. clean ``model 1``:
        ``0.829 px``).
      - Without ``is_folded_fn``, falls back to a coarse ``<= 0.90 px`` reprojection tier
        for ``>= 10``-view models (synthetic fallback only).
    """
    if not prefer_consistency:
        return sorted(recs, key=lambda x: (-x[0], -x[1], x[2].name))

    if is_folded_fn is not None:
        return sorted(
            recs,
            key=lambda x: (1 if bool(is_folded_fn(x[2])) else 0, -x[0], -x[1], x[2].name),
        )

    def _key(item: tuple[int, int, Path, Any]) -> tuple[int, float, int, int, str]:
        n_reg, n_pts, path, rec = item
        try:
            err = float(rec.compute_mean_reprojection_error()) if n_pts > 0 else 99.0
        except Exception:
            err = 99.0
        tier = 0 if (n_reg >= 10 and err <= 0.90) else 1
        return (tier, -float(n_reg) if tier == 0 else err, -n_reg, -n_pts, path.name)

    return sorted(recs, key=_key)


def _score_reconstructions_imc25(
    models_dir: Path,
    dataset_name: str,
    gt_ds: pd.DataFrame,
    th_ds: pd.DataFrame,
    imc_metric_module: Any,
    tmp_dir: Path,
    *,
    prefer_consistency: bool = False,
    is_folded_fn: Any = None,
) -> dict[str, Any]:
    """Export non-overlapping camera poses and score with official metric.py."""
    import pycolmap

    recs = []
    if models_dir.is_dir():
        for d in sorted(p for p in models_dir.iterdir() if p.is_dir()):
            try:
                r = pycolmap.Reconstruction(str(d))
                if r.num_reg_images() > 0:
                    recs.append((r.num_reg_images(), int(r.num_points3D()), d, r))
            except Exception:
                continue
    recs = rank_reconstruction_dirs(
        recs, prefer_consistency=prefer_consistency, is_folded_fn=is_folded_fn
    )

    assigned: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    for c_idx, (_, _, _, rec) in enumerate(recs):
        cluster_name = f"cluster_{c_idx}"
        for img in rec.images.values():
            if img.name not in assigned:
                cfw = img.cam_from_world()
                assigned[img.name] = (cluster_name, cfw.rotation.matrix(), cfw.translation)

    rows = []
    for _, row in gt_ds.iterrows():
        img_name = row["image"]
        if img_name in assigned:
            sc, R, t = assigned[img_name]
            r_str = ";".join(f"{v:.8f}" for v in R.reshape(-1))
            t_str = ";".join(f"{v:.8f}" for v in t.reshape(-1))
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

    pred_df = pd.DataFrame(rows)
    gt_p = tmp_dir / f"{dataset_name}_gt.csv"
    pr_p = tmp_dir / f"{dataset_name}_pred.csv"
    th_p = tmp_dir / f"{dataset_name}_th.csv"
    gt_ds.to_csv(gt_p, index=False)
    pred_df.to_csv(pr_p, index=False)
    th_ds.to_csv(th_p, index=False)

    res = imc_metric_module.score(
        gt_csv=str(gt_p), user_csv=str(pr_p), thresholds_csv=str(th_p), verbose=False
    )
    score_val = float(res[0][0]) if isinstance(res, (tuple, list)) else float(res)
    total_reg = len(assigned)
    total_pts = sum(x[1] for x in recs)
    best_reproj = (
        round(float(recs[0][3].compute_mean_reprojection_error()), 4) if recs else None
    )
    return {
        "imc25_score": round(score_val, 4),
        "registered_images": total_reg,
        "total_images": len(gt_ds),
        "model_count": len(recs),
        "model_sizes": [x[0] for x in recs],
        "num_points3d": total_pts,
        "best_model_dir": str(recs[0][2]) if recs else None,
        "mean_reprojection_error": best_reproj,
    }


def run_colmap_sift_scene(
    scene_dir: Path,
    image_names: list[str],
    work_dir: Path,
    *,
    max_image_size: int = 1280,
    max_features: int = 4096,
    num_threads: int = 8,
    match_threads: int | None = None,
    seed: int = 42,
    pairs: list[tuple[str, str]] | None = None,
) -> tuple[Path, float]:
    """Run COLMAP SIFT extraction, matching (retrieved or exhaustive), and incremental SfM."""
    import pycolmap

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "database.db"
    models_dir = work_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    pycolmap.set_random_seed(seed)
    feat_threads = int(match_threads if match_threads is not None else num_threads)

    ext = pycolmap.FeatureExtractionOptions()
    ext.use_gpu = False
    ext.num_threads = feat_threads
    ext.max_image_size = max_image_size
    ext.sift.max_num_features = max_features
    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(scene_dir),
        image_names=image_names,
        camera_mode=pycolmap.CameraMode.PER_IMAGE,
        camera_model="SIMPLE_RADIAL",
        extraction_options=ext,
        device=pycolmap.Device.cpu,
    )

    m_opt = pycolmap.FeatureMatchingOptions()
    m_opt.use_gpu = False
    m_opt.num_threads = feat_threads
    m_opt.guided_matching = False
    ver = pycolmap.TwoViewGeometryOptions()
    ver.ransac.random_seed = seed

    pycolmap.match_exhaustive(
        database_path=str(db_path),
        matching_options=m_opt,
        pairing_options=pycolmap.ExhaustivePairingOptions(),
        verification_options=ver,
        device=pycolmap.Device.cpu,
    )

    mapping = pycolmap.IncrementalPipelineOptions()
    mapping.multiple_models = True
    mapping.min_model_size = 3
    mapping.num_threads = num_threads
    mapping.random_seed = seed
    mapping.ba_use_gpu = False
    mapping.image_names = image_names
    mapping.mapper.num_threads = num_threads
    mapping.mapper.random_seed = seed
    mapping.triangulation.random_seed = seed

    pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(scene_dir),
        output_path=str(models_dir),
        options=mapping,
    )
    return models_dir, round(time.perf_counter() - t0, 3)


def build_aliked_lightglue_match_db(
    dataset_name: str,
    scene_dir: Path,
    image_names: list[str],
    work_dir: Path,
    *,
    retriever: VisualRetriever,
    gt_scene_by_image: dict[str, str],
    top_k: int = 25,
    max_image_size: int = 1024,
    max_keypoints: int = 2048,
    min_score: float = 0.25,
    device: str = "cuda",
    seed: int = 42,
) -> tuple[Path, list[EdgeObservation], float]:
    """Run DINOv2 retrieval + ALIKED + LightGlue + COLMAP geometric verification (no BA yet).

    Allows downstream orchestrators to run connectivity-safe LODO edge pruning
    BEFORE COLMAP incremental BA (Two-Pass Clean BA) without wasting an unpruned BA pass.
    """
    import pycolmap

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "database.db"

    t0 = time.perf_counter()
    pycolmap.set_random_seed(seed)

    # 1. Visual Retrieval for top-K candidate pairs
    image_paths = [scene_dir / name for name in image_names]
    embeddings = retriever.embed_images(image_paths, batch_size=16)
    candidates, _ = select_topk_pairs(
        embeddings, image_names, top_k=top_k, exhaustive_below=30
    )

    # 2. Extract ALIKED features on GPU
    feats = {}
    for name, path in zip(image_names, image_paths):
        feats[name] = extract_neural_features(
            path,
            method="aliked_lightglue",
            max_image_size=max_image_size,
            max_num_keypoints=max_keypoints,
            device=device,
        )

    # 3. Populate COLMAP database with cameras, images, and ALIKED keypoints
    db = pycolmap.Database.open(str(db_path))
    img_id_by_name: dict[str, int] = {}
    for name in image_names:
        f = feats[name]
        w, h = f.image_size
        focal = 1.2 * float(max(w, h))
        cam = pycolmap.Camera(
            model="SIMPLE_RADIAL",
            width=w,
            height=h,
            params=[focal, w / 2.0, h / 2.0, 0.0],
        )
        cam_id = db.write_camera(cam)
        im_obj = pycolmap.Image(name=name, camera_id=cam_id)
        im_id = db.write_image(im_obj)
        img_id_by_name[name] = im_id
        if len(f.keypoints):
            k6 = np.zeros((len(f.keypoints), 6), dtype=np.float32)
            k6[:, :2] = f.keypoints
            k6[:, 2] = 1.0
            k6[:, 5] = 1.0
            db.write_keypoints(im_id, k6)
        else:
            db.write_keypoints(im_id, np.empty((0, 6), dtype=np.float32))

    # 4. Run ALIKED + LightGlue matching on candidate pairs & record raw confidence stats
    pair_stats: dict[tuple[str, str], dict[str, float]] = {}
    pairs_to_verify: list[str] = []
    for cand in candidates:
        res = match_neural_feature_pair(
            feats[cand.name0],
            feats[cand.name1],
            method="aliked_lightglue",
            min_score=min_score,
            device=device,
        )
        if len(res.matches) >= 15:
            id0, id1 = img_id_by_name[cand.name0], img_id_by_name[cand.name1]
            m_u32 = np.ascontiguousarray(res.matches, dtype=np.uint32)
            if id0 > id1:
                m_u32 = np.ascontiguousarray(m_u32[:, ::-1], dtype=np.uint32)
            db.write_matches(min(id0, id1), max(id0, id1), m_u32)
            pairs_to_verify.append(f"{cand.name0} {cand.name1}")

            f0, f1 = feats[cand.name0], feats[cand.name1]
            c0 = f0.keypoints[res.matches[:, 0]]
            c1 = f1.keypoints[res.matches[:, 1]]
            key = (cand.name0, cand.name1) if cand.name0 < cand.name1 else (cand.name1, cand.name0)
            pair_stats[key] = {
                "raw_matches": int(len(res.matches)),
                "conf_mean": float(res.scores.mean()),
                "conf_median": float(np.median(res.scores)),
                "conf_p90": float(np.percentile(res.scores, 90)),
                "conf_std": float(res.scores.std()),
                "spread_0": _spatial_spread(c0, f0.image_size[0], f0.image_size[1]),
                "spread_1": _spatial_spread(c1, f1.image_size[0], f1.image_size[1]),
                "visual_cosine": float(cand.similarity),
            }
    db.close()

    # 5. Geometric verification via COLMAP RANSAC
    pairs_path = work_dir / "pairs.txt"
    pairs_path.write_text("\n".join(pairs_to_verify) + ("\n" if pairs_to_verify else ""), encoding="utf-8")
    ver = pycolmap.TwoViewGeometryOptions()
    ver.ransac.random_seed = seed
    if pairs_to_verify:
        pycolmap.verify_matches(
            database_path=str(db_path),
            pairs_path=str(pairs_path),
            options=ver,
        )

    # 6. Read verified two_view_geometries to build EdgeObservation dataset for LODO Edge Pruner
    name_by_id = {v: k for k, v in img_id_by_name.items()}
    edge_obs: list[EdgeObservation] = []
    with closing(sqlite3.connect(str(db_path))) as conn:
        for pid, rows_cnt, config_id in conn.execute(
            "SELECT pair_id, rows, config FROM two_view_geometries"
        ):
            if rows_cnt <= 0:
                continue
            id0 = int(pid) // COLMAP_PAIR_ID_STRIDE
            id1 = int(pid) % COLMAP_PAIR_ID_STRIDE
            n0, n1 = name_by_id.get(id0), name_by_id.get(id1)
            if not n0 or not n1:
                continue
            key = (n0, n1) if n0 < n1 else (n1, n0)
            st = pair_stats.get(key)
            if st is None:
                continue
            sc0 = gt_scene_by_image.get(n0, "outliers")
            sc1 = gt_scene_by_image.get(n1, "outliers")
            same = 1 if (sc0 == sc1 and sc0 != "outliers") else 0
            edge_obs.append(
                EdgeObservation(
                    dataset=dataset_name,
                    image0=key[0],
                    image1=key[1],
                    raw_matches=int(st["raw_matches"]),
                    inliers=int(rows_cnt),
                    conf_mean=st["conf_mean"],
                    conf_median=st["conf_median"],
                    conf_p90=st["conf_p90"],
                    conf_std=st["conf_std"],
                    spatial_spread_0=st["spread_0"],
                    spatial_spread_1=st["spread_1"],
                    visual_cosine=st["visual_cosine"],
                    geom_config=int(config_id),
                    same_scene=same,
                )
            )

    return db_path, edge_obs, round(time.perf_counter() - t0, 3)


def run_aliked_lightglue_scene(
    dataset_name: str,
    scene_dir: Path,
    image_names: list[str],
    work_dir: Path,
    *,
    retriever: VisualRetriever,
    gt_scene_by_image: dict[str, str],
    top_k: int = 25,
    max_image_size: int = 1024,
    max_keypoints: int = 2048,
    min_score: float = 0.25,
    device: str = "cuda",
    num_threads: int = 8,
    seed: int = 42,
) -> tuple[Path, Path, list[EdgeObservation], float]:
    """Run DINOv2 retrieval + ALIKED + LightGlue + COLMAP verification + SfM.

    Returns ``(models_dir, db_path, verified_edge_observations, elapsed_seconds)``.
    """
    import pycolmap

    t0 = time.perf_counter()
    db_path, edge_obs, _ = build_aliked_lightglue_match_db(
        dataset_name=dataset_name,
        scene_dir=scene_dir,
        image_names=image_names,
        work_dir=work_dir,
        retriever=retriever,
        gt_scene_by_image=gt_scene_by_image,
        top_k=top_k,
        max_image_size=max_image_size,
        max_keypoints=max_keypoints,
        min_score=min_score,
        device=device,
        seed=seed,
    )
    models_dir = work_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # 7. Run unpruned COLMAP Incremental SfM
    mapping = pycolmap.IncrementalPipelineOptions()
    mapping.multiple_models = True
    mapping.min_model_size = 3
    mapping.num_threads = num_threads
    mapping.random_seed = seed
    mapping.ba_use_gpu = False
    mapping.image_names = image_names
    mapping.mapper.num_threads = num_threads
    mapping.mapper.random_seed = seed
    mapping.triangulation.random_seed = seed

    pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(scene_dir),
        output_path=str(models_dir),
        options=mapping,
    )
    return models_dir, db_path, edge_obs, round(time.perf_counter() - t0, 3)


def run_pruned_sfm_from_db(
    source_db_path: Path,
    scene_dir: Path,
    image_names: list[str],
    pruned_work_dir: Path,
    drop_pairs: set[tuple[str, str]],
    *,
    num_threads: int = 1,
    seed: int = 42,
) -> tuple[Path, float]:
    """Clone COLMAP DB, prune edges flagged by LODO Edge Pruner, and re-run Incremental SfM.

    Defaults to ``num_threads=1`` for deterministic canonical reproducibility; pass
    higher thread counts explicitly for throughput-oriented runs.
    """
    import pycolmap

    if pruned_work_dir.exists():
        shutil.rmtree(pruned_work_dir)
    pruned_work_dir.mkdir(parents=True, exist_ok=True)
    db_path = pruned_work_dir / "database.db"
    models_dir = pruned_work_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_db_path, db_path)

    t0 = time.perf_counter()
    if drop_pairs:
        with closing(sqlite3.connect(str(db_path))) as conn:
            id_by_name = dict(conn.execute("SELECT name, image_id FROM images"))
            drop_pids = []
            for a, b in drop_pairs:
                if a in id_by_name and b in id_by_name:
                    drop_pids.append((_pair_id(id_by_name[a], id_by_name[b]),))
            if drop_pids:
                conn.executemany("DELETE FROM two_view_geometries WHERE pair_id=?", drop_pids)
                conn.executemany("DELETE FROM matches WHERE pair_id=?", drop_pids)
                conn.commit()

    pycolmap.set_random_seed(seed)
    mapping = pycolmap.IncrementalPipelineOptions()
    mapping.multiple_models = True
    mapping.min_model_size = 3
    mapping.num_threads = num_threads
    mapping.random_seed = seed
    mapping.ba_use_gpu = False
    mapping.image_names = image_names
    mapping.mapper.num_threads = num_threads
    mapping.mapper.random_seed = seed
    mapping.triangulation.random_seed = seed

    pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(scene_dir),
        output_path=str(models_dir),
        options=mapping,
    )
    return models_dir, round(time.perf_counter() - t0, 3)
