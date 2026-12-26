"""Runtime probing, job-backend initialization, live matching, and reconstruction runner."""
from __future__ import annotations

from contextlib import closing
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

from spatial_imc.config import load_settings
from spatial_imc.web.job_manager import ReconstructionJobManager

DEFAULT_LIGHTGLUE_VENDOR = os.environ.get("IMC_LIGHTGLUE_VENDOR", "")
DEFAULT_LIGHTGLUE_CKPT = os.environ.get("IMC_LIGHTGLUE_CKPT", "")


def init_job_backends(
    jobs_dir: Path,
    *,
    distributed_queue: Any | None = None,
    artifact_store: Any | None = None,
) -> tuple[ReconstructionJobManager, Any | None, Any | None]:
    """Initialize SQLite WAL local manager and optional Redis / artifact-store backends."""
    settings = load_settings()
    job_manager = ReconstructionJobManager(jobs_dir)
    if distributed_queue is None and settings.queue_backend.lower() == "redis":
        from spatial_imc.web.distributed import RedisJobQueue, build_artifact_store_from_env

        distributed_queue = RedisJobQueue.from_url(
            settings.redis_url or "redis://127.0.0.1:6379/0"
        )
        if artifact_store is None:
            artifact_store = build_artifact_store_from_env(jobs_dir / "artifacts")
    elif distributed_queue is not None and artifact_store is None:
        from spatial_imc.web.distributed import LocalArtifactStore

        artifact_store = LocalArtifactStore(jobs_dir / "artifacts")
    return job_manager, distributed_queue, artifact_store


def detect_runtime() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": None,
        "cuda_available": False,
        "gpu_name": None,
        "pycolmap": None,
        "pycolmap_cuda": False,
    }
    if load_settings().skip_cuda_probe:
        return info
    try:
        import torch

        info["torch"] = torch.__version__
        cuda_avail = bool(torch.cuda.is_available())
        info["cuda_available"] = cuda_avail
        if cuda_avail:
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        import pycolmap

        info["pycolmap"] = getattr(pycolmap, "__version__", "installed")
        info["pycolmap_cuda"] = bool(getattr(pycolmap, "has_cuda", False))
    except Exception:
        pass
    return info


def extract_pointcloud_from_model(model_dir: Path, max_points: int = 3000) -> dict[str, Any]:
    """Read a COLMAP reconstruction directory into JSON-safe 3D points and cameras."""
    import numpy as np
    import pycolmap

    rec = pycolmap.Reconstruction(str(model_dir))
    pts = []
    colors = []
    for p in rec.points3D.values():
        xyz = np.asarray(p.xyz, dtype=np.float64)
        if not np.isfinite(xyz).all():
            continue
        pts.append(xyz)
        colors.append(np.asarray(p.color, dtype=np.uint8))

    if pts:
        pts_arr = np.vstack(pts)
        col_arr = np.vstack(colors)
        median = np.median(pts_arr, axis=0)
        dists = np.linalg.norm(pts_arr - median, axis=1)
        scale = float(np.percentile(dists, 90)) if len(dists) else 1.0
        if not np.isfinite(scale) or scale < 1e-6:
            scale = 1.0
        keep = dists <= scale * 3.0
        pts_arr = (pts_arr[keep] - median) / scale
        col_arr = col_arr[keep]
        if len(pts_arr) > max_points:
            rng = np.random.default_rng(42)
            idx = np.sort(rng.choice(len(pts_arr), size=max_points, replace=False))
            pts_arr = pts_arr[idx]
            col_arr = col_arr[idx]
    else:
        median = np.zeros(3)
        scale = 1.0
        pts_arr = np.empty((0, 3), dtype=np.float64)
        col_arr = np.empty((0, 3), dtype=np.uint8)

    cameras = []
    for img in rec.images.values():
        try:
            center = np.asarray(img.projection_center(), dtype=np.float64)
            if np.isfinite(center).all():
                norm_c = ((center - median) / scale).tolist()
                cameras.append({"name": img.name, "center": [round(v, 4) for v in norm_c]})
        except Exception:
            continue

    return {
        "num_points_total": int(rec.num_points3D()),
        "num_points_rendered": int(len(pts_arr)),
        "num_cameras": len(cameras),
        "mean_reprojection_error": round(float(rec.compute_mean_reprojection_error()), 4)
        if rec.num_points3D() > 0
        else None,
        "points": [[round(float(x), 4) for x in row] for row in pts_arr],
        "colors": [[int(c) for c in row] for row in col_arr],
        "cameras": cameras,
    }


def find_best_model_dir(runs_dir: Path, scene: str, method: str) -> Path | None:
    models_root = runs_dir / scene / method / "models"
    if not models_root.is_dir():
        return None
    candidates = sorted(p for p in models_root.iterdir() if p.is_dir())
    if not candidates:
        return None
    best_dir = candidates[0]
    best_size = -1
    for c in candidates:
        p3d = c / "points3D.bin"
        sz = p3d.stat().st_size if p3d.is_file() else 0
        if sz > best_size:
            best_size = sz
            best_dir = c
    return best_dir


def run_live_pair_match(
    img0_bytes: bytes,
    img1_bytes: bytes,
    method: str,
    min_score: float,
    max_matches: int = 250,
) -> dict[str, Any]:
    """Run live SIFT, SIFT+LightGlue, or ALIKED/DISK+LightGlue matching on two uploaded images."""
    import sqlite3

    import numpy as np
    from PIL import Image
    import pycolmap

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="imc_live_") as tmp:
        tmp_path = Path(tmp)
        with Image.open(BytesIO(img0_bytes)) as raw0:
            im0 = raw0.convert("RGB")
        with Image.open(BytesIO(img1_bytes)) as raw1:
            im1 = raw1.convert("RGB")
        im0.thumbnail((960, 960))
        im1.thumbnail((960, 960))
        p0 = tmp_path / "img0.png"
        p1 = tmp_path / "img1.png"
        im0.save(p0)
        im1.save(p1)
        w0, h0 = im0.size
        w1, h1 = im1.size

        if method in ("aliked_lightglue", "disk_lightglue"):
            from spatial_imc.matching.aliked_matcher import (
                extract_neural_features,
                match_neural_feature_pair,
            )

            f0 = extract_neural_features(p0, method=method, max_image_size=960, device="auto")
            f1 = extract_neural_features(p1, method=method, max_image_size=960, device="auto")
            res = match_neural_feature_pair(f0, f1, method=method, min_score=min_score, device="auto")
            import torch

            device_used = "cuda" if torch.cuda.is_available() else "cpu"
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            pairs = res.matches
            scores = res.scores
            total_matches = int(len(pairs))
            if total_matches > max_matches:
                order = np.argsort(-scores)[:max_matches]
                pairs = pairs[order]
                scores = scores[order]
            lines = [
                {
                    "x0": round(float(f0.keypoints[int(i), 0]) / w0, 5),
                    "y0": round(float(f0.keypoints[int(i), 1]) / h0, 5),
                    "x1": round(float(f1.keypoints[int(j), 0]) / w1, 5),
                    "y1": round(float(f1.keypoints[int(j), 1]) / h1, 5),
                    "score": round(float(sc), 4),
                }
                for (i, j), sc in zip(pairs, scores)
            ]
            return {
                "method": method,
                "device": device_used,
                "keypoints_0": int(len(f0.keypoints)),
                "keypoints_1": int(len(f1.keypoints)),
                "total_matches": total_matches,
                "rendered_matches": len(lines),
                "stop_layer": None,
                "elapsed_ms": elapsed_ms,
                "size_0": [w0, h0],
                "size_1": [w1, h1],
                "matches": lines,
            }

        db_path = tmp_path / "live.db"
        ext = pycolmap.FeatureExtractionOptions()
        ext.use_gpu = False
        ext.num_threads = 4
        ext.max_image_size = 960
        ext.sift.max_num_features = 2048
        pycolmap.extract_features(
            database_path=str(db_path),
            image_path=str(tmp_path),
            image_names=["img0.png", "img1.png"],
            camera_mode=pycolmap.CameraMode.PER_IMAGE,
            camera_model="SIMPLE_RADIAL",
            extraction_options=ext,
            device=pycolmap.Device.cpu,
        )

        with closing(sqlite3.connect(str(db_path))) as db:
            kpts = {}
            descs = {}
            for img_id, rows, cols, data in db.execute("SELECT image_id, rows, cols, data FROM keypoints"):
                kpts[img_id] = (
                    np.frombuffer(data, dtype=np.float32).reshape(rows, cols).copy()
                    if rows
                    else np.empty((0, 6), np.float32)
                )
            for img_id, rows, cols, data in db.execute("SELECT image_id, rows, cols, data FROM descriptors"):
                descs[img_id] = (
                    np.frombuffer(data, dtype=np.uint8).reshape(rows, cols).copy()
                    if rows
                    else np.empty((0, 128), np.uint8)
                )
            id_by_name = dict(db.execute("SELECT name, image_id FROM images"))

        id0, id1 = id_by_name["img0.png"], id_by_name["img1.png"]
        k0, d0 = kpts[id0], descs[id0]
        k1, d1 = kpts[id1], descs[id1]
        device_used = "cpu"
        stop_layer = None

        if method == "sift_lightglue":
            import torch

            from spatial_imc.matching.lightglue_matcher import match_sift_pair
            from spatial_imc.reconstruction.ablation import AblationConfig, _load_sift_lightglue_model

            if DEFAULT_LIGHTGLUE_VENDOR and DEFAULT_LIGHTGLUE_VENDOR not in sys.path:
                sys.path.insert(0, DEFAULT_LIGHTGLUE_VENDOR)
            device_used = "cuda" if torch.cuda.is_available() else "cpu"
            ckpt = (
                Path(DEFAULT_LIGHTGLUE_CKPT)
                if DEFAULT_LIGHTGLUE_CKPT and Path(DEFAULT_LIGHTGLUE_CKPT).is_file()
                else None
            )
            dummy_cfg = AblationConfig(
                scene_dir=tmp_path,
                output_dir=tmp_path / "out",
                lightglue_checkpoint=ckpt,
            )
            model = _load_sift_lightglue_model(dummy_cfg, torch, device_used)
            res = match_sift_pair(
                model, k0, d0, (w0, h0), k1, d1, (w1, h1), torch, device=device_used, min_score=min_score
            )
            pairs = res.matches
            scores = res.scores
            stop_layer = res.stop_layer
        else:
            m_opt = pycolmap.FeatureMatchingOptions()
            m_opt.use_gpu = False
            m_opt.num_threads = 4
            pycolmap.match_exhaustive(
                database_path=str(db_path),
                matching_options=m_opt,
                pairing_options=pycolmap.ExhaustivePairingOptions(),
                device=pycolmap.Device.cpu,
            )
            with closing(sqlite3.connect(str(db_path))) as db:
                row = db.execute("SELECT rows, cols, data FROM matches LIMIT 1").fetchone()
            if row and row[0] > 0:
                pairs = np.frombuffer(row[2], dtype=np.uint32).reshape(row[0], row[1]).copy()
                scores = np.ones(len(pairs), dtype=np.float32)
            else:
                pairs = np.empty((0, 2), dtype=np.uint32)
                scores = np.empty((0,), dtype=np.float32)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        total_matches = int(len(pairs))
        if total_matches > max_matches:
            order = np.argsort(-scores)[:max_matches]
            pairs = pairs[order]
            scores = scores[order]

        lines = [
            {
                "x0": round(float(k0[int(i), 0]) / w0, 5),
                "y0": round(float(k0[int(i), 1]) / h0, 5),
                "x1": round(float(k1[int(j), 0]) / w1, 5),
                "y1": round(float(k1[int(j), 1]) / h1, 5),
                "score": round(float(sc), 4),
            }
            for (i, j), sc in zip(pairs, scores)
        ]

    return {
        "method": method,
        "device": device_used,
        "keypoints_0": int(len(k0)),
        "keypoints_1": int(len(k1)),
        "total_matches": total_matches,
        "rendered_matches": len(lines),
        "stop_layer": stop_layer,
        "elapsed_ms": elapsed_ms,
        "size_0": [w0, h0],
        "size_1": [w1, h1],
        "matches": lines,
    }


def run_async_reconstruction(
    img_dir: Path,
    out_dir: Path,
    method: str,
    min_score: float,
    update_stage,
    *,
    enable_fold_guard: bool = False,
    fold_repair: str = "crosscut",
    prune_mode: str = "clique_guard",
    foundation_backend: str = "da3",
) -> dict[str, Any]:
    """Execute end-to-end 3D SfM/Foundation reconstruction for uploaded photos and export PLY + 3DGS."""
    from spatial_imc.reconstruction.cluster_benchmark import (
        run_aliked_lightglue_scene,
        run_colmap_sift_scene,
    )
    from spatial_imc.reconstruction.ply_exporter import export_colmap_model_to_ply
    from spatial_imc.retrieval.dinov2_retriever import VisualRetriever

    image_names = sorted(p.name for p in img_dir.iterdir() if p.is_file())
    if method in ("routed_hybrid", "partition_ff", "partition_only", "graph_da3", "da3_foundation", "da3_small", "da3_base"):
        from spatial_imc.foundation.orchestrator import (
            OrchestratorConfig,
            run_end_to_end_routed_hybrid,
        )

        model_id = (
            "depth-anything/DA3-BASE"
            if method in ("routed_hybrid", "partition_ff", "partition_only", "graph_da3", "da3_base")
            else "depth-anything/DA3-SMALL"
        )
        orch_method = (
            "routed_hybrid"
            if method == "routed_hybrid"
            else ("partition_ff" if method in ("partition_ff", "partition_only") else "graph_da3")
        )
        orch_cfg = OrchestratorConfig(
            method=orch_method,
            foundation_backend=str(foundation_backend),
            model_id=model_id,
            min_score=min_score,
            edge_threshold=0.45,
            use_cgrsb=(method in ("routed_hybrid", "graph_da3", "da3_foundation")),
            enable_sparse_ba=(method == "routed_hybrid"),
            enable_fold_guard=bool(enable_fold_guard),
            fold_repair=str(fold_repair),
            prune_mode=str(prune_mode),
            binary_ply=True,
            sampling_method="voxel",
            normal_mode="surface",
            rescale_intrinsics_to_source=True,
            export_3dgs=True,
        )
        res = run_end_to_end_routed_hybrid(
            "user_upload",
            img_dir,
            out_dir / "foundation",
            cfg=orch_cfg,
            stage_callback=update_stage,
        )
        bench = res.benchmark
        primary = bench.cluster_results[0] if bench.cluster_results else {}
        primary_ply = primary.get("ply_path")
        primary_cams = primary.get("cameras_path") or (
            str(Path(primary_ply).with_name("cameras.json")) if primary_ply else None
        )
        return {
            "registered_images": int(sum(bench.cluster_sizes)),
            "num_points3d": bench.total_points3d,
            "mean_reprojection_error": None,
            "frontend_mode": res.frontend_mode,
            "ply_path": primary_ply,
            "cameras_path": primary_cams,
            "transforms_path": primary.get("transforms_path"),
            "pointcloud_path": primary.get("pointcloud_path"),
            "bundle_zip_path": res.bundle_zip_path,
            "clusters": bench.cluster_results,
            "diagnostics": res.diagnostics,
        }

    update_stage("matching_and_sfm")
    if method == "aliked_lightglue":
        retriever = VisualRetriever(device="auto")
        models_dir, _, _, _ = run_aliked_lightglue_scene(
            "user_upload",
            img_dir,
            image_names,
            out_dir / "sfm",
            retriever=retriever,
            gt_scene_by_image={},
            min_score=min_score,
            device="auto",
        )
    else:
        models_dir, _ = run_colmap_sift_scene(img_dir, image_names, out_dir / "sfm")

    update_stage("exporting_ply")
    best_dir = None
    if models_dir.is_dir():
        cands = sorted(p for p in models_dir.iterdir() if p.is_dir())
        if cands:
            best_dir = max(
                cands,
                key=lambda c: (c / "points3D.bin").stat().st_size if (c / "points3D.bin").is_file() else 0,
            )
    if best_dir is None:
        return {"registered_images": 0, "num_points3d": 0, "mean_reprojection_error": None}

    ply_path = out_dir / "reconstruction.ply"
    cam_path = out_dir / "cameras.json"
    pc_path = out_dir / "pointcloud_preview.json"
    summary = export_colmap_model_to_ply(best_dir, ply_path, cam_path, binary=True)
    pc = extract_pointcloud_from_model(best_dir, max_points=3000)
    pc_path.write_text(json.dumps(pc), encoding="utf-8")
    return {
        "registered_images": summary["num_cameras"],
        "num_points3d": summary["num_points3d"],
        "mean_reprojection_error": summary["mean_reprojection_error"],
        "frontend_mode": method,
        "ply_path": str(ply_path),
        "cameras_path": str(cam_path),
        "pointcloud_path": str(pc_path),
        "clusters": [
            {
                "cluster": "cluster_0",
                "route": method,
                "num_images": summary["num_cameras"],
                "exported_points3d": summary["num_points3d"],
                "ply_path": str(ply_path),
                "cameras_path": str(cam_path),
                "pointcloud_path": str(pc_path),
            }
        ],
    }
