"""FastAPI backend for Spatial-IMC 3D Reconstruction & Match-Graph Diagnostics Studio.

Serves:
- Real GPU/CPU ablation summaries (COLMAP SIFT vs SIFT+LightGlue)
- 3D sparse point clouds & camera centers extracted from COLMAP reconstructions
- Match-graph topology diagnostics (connected components, bridges, articulation points)
- Live 2-image SIFT / SIFT+LightGlue matching endpoint (RTX GPU or CPU fallback)
- Paper-to-code research narrative metadata
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from contextlib import asynccontextmanager, closing
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import sys
import tempfile
import threading
import time
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from spatial_imc import __version__
from spatial_imc.web.job_manager import (
    MAX_FILE_BYTES,
    MAX_JOB_BYTES,
    ReconstructionJobManager,
    verify_image_bytes,
)

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"

DEFAULT_RUNS_DIR = Path(
    os.environ.get("IMC_RUNS_DIR", str(ROOT / "benchmarks" / "gpu_ablation"))
)
DEFAULT_CLUSTER_DIR = Path(
    os.environ.get("IMC_CLUSTER_DIR", str(ROOT / "benchmarks" / "cluster_13scenes"))
)
DEFAULT_JOBS_DIR = Path(
    os.environ.get("IMC_JOBS_DIR", str(Path(tempfile.gettempdir()) / "spatial_imc_jobs"))
)
DEFAULT_LIGHTGLUE_VENDOR = os.environ.get("IMC_LIGHTGLUE_VENDOR", "")
DEFAULT_LIGHTGLUE_CKPT = os.environ.get("IMC_LIGHTGLUE_CKPT", "")

PAPER_CATALOG: list[dict[str, Any]] = [
    {
        "id": "colmap-2016",
        "title": "Structure-from-Motion Revisited (COLMAP)",
        "authors": "Schönberger & Frahm",
        "venue": "CVPR 2016",
        "role": "Classical SfM & SIFT Baseline",
        "metric_note": "51.55 macro IMC25 across 13 datasets (1,945 images); 0/51 registered on repetitive stairs",
        "modules": ["spatial_imc/reconstruction/ablation.py", "experiments/E01_colmap_sift_cpu.json"],
        "summary": "Incremental SfM pipeline with exhaustive SIFT matching and multi-model overlap protection (`largest-first`).",
    },
    {
        "id": "lightglue-2023",
        "title": "LightGlue: Local Feature Matching at Light Speed",
        "authors": "Lindenberger, Sarlin & Pollefeys",
        "venue": "ICCV 2023",
        "role": "Learned Sparse Attention Matcher (Active Upgrade)",
        "metric_note": "Adaptive early-exit Transformer over RootSIFT descriptors with strict ABI parity (+8.67 IMC25)",
        "modules": [
            "spatial_imc/features/sift_adapter.py",
            "spatial_imc/matching/lightglue_loader.py",
            "spatial_imc/matching/lightglue_matcher.py",
        ],
        "summary": "Replaces nearest-neighbor ratio test with self/cross-attention + confidence gating (`min_score=0.50`), bridging COLMAP 6-DOF affine keypoints via bit-exact RootSIFT adaptation.",
    },
    {
        "id": "aliked-2023",
        "title": "ALIKED + DINOv2 + LightGlue: Learned Sparse Retrieval & Matching",
        "authors": "Zhao et al. (IEEE TIM 2023) / Oquab et al. (TMLR 2024)",
        "venue": "2023-2024 (Gen-2 Sparse Baseline)",
        "role": "Learned Sparse Front-End & Graph Builder",
        "metric_note": "Benchmarked across 13 real IMC25 datasets (1,945 images); serves as geometric graph verifier",
        "modules": [
            "spatial_imc/retrieval/dinov2_retriever.py",
            "spatial_imc/matching/aliked_matcher.py",
            "spatial_imc/graph_ml/edge_pruner.py",
        ],
        "summary": "Combines DINOv2 top-K visual retrieval with Kornia ALIKED + LightGlue and a 5-D active monotone geometric+topology edge pruner (embedded in a 14-D compat schema) to filter cross-scene doppelgangers.",
    },
    {
        "id": "vggt-pi3-2025-2026",
        "title": "VGGT (CVPR 2025) / Pi3 (ICLR 2026) / MapAnything (Meta & CMU)",
        "authors": "Wang et al. / Shanghai AI Lab / Meta Reality Labs",
        "venue": "CVPR 2025 - ICLR 2026 (3D Foundation Frontier)",
        "role": "Feed-Forward Multi-View 3D Paradigm",
        "metric_note": "Direct camera poses & dense pointmaps in a single forward pass—but assumes single-scene input",
        "modules": ["spatial_imc/foundation/hybrid_pipeline.py"],
        "summary": "Defines the 2025-2026 shift from iterative SfM to feed-forward 3D Transformers, while exposing multi-scene hallucination collapse on unstructured photo dumps.",
    },
    {
        "id": "da3-2026",
        "title": "Depth Anything 3 (DA3): Unified Depth-Ray Feed-Forward 3D Foundation",
        "authors": "ByteDance-Seed",
        "venue": "ICLR 2026 (Active Gen-3 / Gen-4 Backend)",
        "role": "Production Dense 3D Foundation Reconstructor (Apache-2.0)",
        "metric_note": "Plain DINO Transformer predicting extrinsics, intrinsics & dense 3D geometry on RTX 5070 Ti",
        "modules": [
            "spatial_imc/foundation/da3_reconstructor.py",
            "spatial_imc/foundation/hybrid_pipeline.py",
        ],
        "summary": "Integrated natively inside Spatial-IMC v3.0: Naive DA3 exposes multi-scene collapse, while Graph-Partitioned DA3 (Ours) splits pure clusters via LODO + Tarjan weak-bridge cutting before dense 3D reconstruction.",
    },
]


def _detect_runtime() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": None,
        "cuda_available": False,
        "gpu_name": None,
        "pycolmap": None,
        "pycolmap_cuda": False,
    }
    if os.environ.get("SPATIAL_IMC_SKIP_CUDA_PROBE") == "1":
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


def _load_ablation_runs(runs_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not runs_dir.exists():
        return runs
    for path in sorted(runs_dir.rglob("ablation_summary.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            scene_name = path.parent.name
            payload.setdefault("scene_name", scene_name)
            payload["summary_path"] = str(path.relative_to(runs_dir)).replace("\\", "/")
            runs.append(payload)
        except Exception:
            continue
    return runs


def _load_graph_diagnostics() -> dict[str, Any]:
    diag_path = ROOT / "benchmarks" / "graph_diagnostics.json"
    if diag_path.is_file():
        return json.loads(diag_path.read_text(encoding="utf-8"))
    return {"schema_version": "1.0", "source": "unavailable", "scenes": {}}


def _extract_pointcloud_from_model(model_dir: Path, max_points: int = 3000) -> dict[str, Any]:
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
        rgb = np.asarray(p.color, dtype=np.uint8)
        colors.append(rgb)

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


def _find_best_model_dir(runs_dir: Path, scene: str, method: str) -> Path | None:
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


def _run_live_pair_match(
    img0_bytes: bytes,
    img1_bytes: bytes,
    method: str,
    min_score: float,
    max_matches: int = 250,
) -> dict[str, Any]:
    """Run live SIFT or SIFT+LightGlue matching on two uploaded images."""
    import sqlite3

    import numpy as np
    from PIL import Image
    import pycolmap

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="imc_live_") as tmp:
        tmp_path = Path(tmp)
        im0 = Image.open(BytesIO(img0_bytes)).convert("RGB")
        im1 = Image.open(BytesIO(img1_bytes)).convert("RGB")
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
            for img_id, rows, cols, data in db.execute(
                "SELECT image_id, rows, cols, data FROM keypoints"
            ):
                kpts[img_id] = (
                    np.frombuffer(data, dtype=np.float32).reshape(rows, cols).copy()
                    if rows
                    else np.empty((0, 6), np.float32)
                )
            for img_id, rows, cols, data in db.execute(
                "SELECT image_id, rows, cols, data FROM descriptors"
            ):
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
                model,
                k0,
                d0,
                (w0, h0),
                k1,
                d1,
                (w1, h1),
                torch,
                device=device_used,
                min_score=min_score,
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


def _run_async_reconstruction(
    img_dir: Path,
    out_dir: Path,
    method: str,
    min_score: float,
    update_stage,
) -> dict[str, Any]:
    """Execute end-to-end 3D SfM/Foundation reconstruction for uploaded photos and export PLY + 3DGS."""
    from spatial_imc.reconstruction.cluster_benchmark import (
        run_aliked_lightglue_scene,
        run_colmap_sift_scene,
    )
    from spatial_imc.reconstruction.ply_exporter import export_colmap_model_to_ply
    from spatial_imc.retrieval.dinov2_retriever import VisualRetriever

    image_names = sorted(p.name for p in img_dir.iterdir() if p.is_file())
    if method in ("routed_hybrid", "graph_da3", "da3_foundation", "da3_small", "da3_base"):
        from spatial_imc.foundation.orchestrator import (
            OrchestratorConfig,
            run_end_to_end_routed_hybrid,
        )

        model_id = (
            "depth-anything/DA3-BASE"
            if method in ("routed_hybrid", "graph_da3", "da3_base")
            else "depth-anything/DA3-SMALL"
        )
        orch_cfg = OrchestratorConfig(
            method="routed_hybrid" if method == "routed_hybrid" else "graph_da3",
            model_id=model_id,
            min_score=min_score,
            edge_threshold=0.45,
            use_cgrsb=(method in ("routed_hybrid", "graph_da3", "da3_foundation")),
            enable_sparse_ba=(method == "routed_hybrid"),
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
    pc = _extract_pointcloud_from_model(best_dir, max_points=3000)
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


async def _read_upload_limited(upload: UploadFile, max_bytes: int, chunk_bytes: int = 1024 * 1024) -> bytes:
    """Read an uploaded file in chunks and abort immediately if it exceeds ``max_bytes``."""
    buf = bytearray()
    while True:
        chunk = await upload.read(chunk_bytes)
        if not chunk:
            break
        if len(buf) + len(chunk) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File '{upload.filename}' exceeds {max_bytes} byte limit",
            )
        buf.extend(chunk)
    return bytes(buf)


def create_app(
    runs_dir: Path | None = None,
    cluster_dir: Path | None = None,
    jobs_dir: Path | None = None,
    distributed_queue: Any | None = None,
    artifact_store: Any | None = None,
) -> FastAPI:
    active_runs_dir = runs_dir or DEFAULT_RUNS_DIR
    active_cluster_dir = cluster_dir or DEFAULT_CLUSTER_DIR
    active_jobs_dir = jobs_dir or DEFAULT_JOBS_DIR
    job_manager = ReconstructionJobManager(active_jobs_dir)
    if distributed_queue is None and os.environ.get("SPATIAL_IMC_QUEUE_BACKEND", "sqlite").lower() == "redis":
        from spatial_imc.web.distributed import RedisJobQueue, build_artifact_store_from_env

        distributed_queue = RedisJobQueue.from_url(os.environ.get("SPATIAL_IMC_REDIS_URL", "redis://127.0.0.1:6379/0"))
        if artifact_store is None:
            artifact_store = build_artifact_store_from_env(active_jobs_dir / "artifacts")
    elif distributed_queue is not None and artifact_store is None:
        from spatial_imc.web.distributed import LocalArtifactStore

        artifact_store = LocalArtifactStore(active_jobs_dir / "artifacts")
    api_key = os.environ.get("SPATIAL_IMC_API_KEY", "").strip()
    rate_limit_per_min = max(1, int(os.environ.get("SPATIAL_IMC_RATE_LIMIT_PER_MIN", "30")))
    max_rate_limit_ips = max(100, int(os.environ.get("SPATIAL_IMC_MAX_RATE_LIMIT_IPS", "10000")))
    cors_origins = [
        o.strip()
        for o in os.environ.get("SPATIAL_IMC_CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",")
        if o.strip()
    ]
    if not api_key:
        logging.getLogger("spatial_imc.web").warning(
            "SPATIAL_IMC_API_KEY is unset; API authentication is disabled (bind to 127.0.0.1 for local dev only)."
        )
    rate_lock = threading.Lock()
    rate_buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def _require_auth(request: Request) -> None:
        if not api_key:
            return
        header_key = request.headers.get("x-api-key", "").strip()
        auth_header = request.headers.get("authorization", "").strip()
        bearer_key = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        candidate = header_key or bearer_key
        if not candidate or not secrets.compare_digest(candidate, api_key):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    def _check_rate_limit(request: Request) -> None:
        client_ip = request.client.host if request.client else "unknown"
        # Distributed shared rate limit via Redis when available
        redis_cli = getattr(distributed_queue, "client", None)
        if redis_cli is not None and hasattr(redis_cli, "incr") and hasattr(redis_cli, "expire"):
            minute_bucket = int(time.time() // 60)
            rkey = f"spatial_imc:ratelimit:{client_ip}:{minute_bucket}"
            try:
                count = int(redis_cli.incr(rkey))
                if count == 1:
                    redis_cli.expire(rkey, 120)
                if count > rate_limit_per_min:
                    raise HTTPException(
                        status_code=429,
                        detail=f"Rate limit exceeded ({rate_limit_per_min} req/min)",
                    )
                return
            except HTTPException:
                raise
            except Exception:
                pass  # Fallback to bounded local LRU limiter if Redis is transiently unreachable

        now = time.monotonic()
        cutoff = now - 60.0
        with rate_lock:
            q = rate_buckets.get(client_ip)
            if q is None:
                if len(rate_buckets) >= max_rate_limit_ips:
                    rate_buckets.popitem(last=False)
                q = deque()
                rate_buckets[client_ip] = q
            else:
                rate_buckets.move_to_end(client_ip)
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= rate_limit_per_min:
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded ({rate_limit_per_min} req/min)",
                )
            q.append(now)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            job_manager.shutdown(wait=False)

    app = FastAPI(
        title="Spatial-IMC 3D Reconstruction & Match-Graph Studio",
        version=__version__,
        lifespan=_lifespan,
    )
    app.state.job_manager = job_manager
    app.state.distributed_queue = distributed_queue
    app.state.artifact_store = artifact_store
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=("*" not in cors_origins),
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    try:
        from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

        trusted_hosts = os.environ.get("SPATIAL_IMC_TRUSTED_PROXIES", "127.0.0.1")
        app.add_middleware(ProxyHeadersMiddleware, trusted_hosts=trusted_hosts)
    except Exception:
        pass

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        idx = STATIC_DIR / "index.html"
        if not idx.is_file():
            return JSONResponse({"status": "ok", "message": "Spatial-IMC API running"})
        return FileResponse(idx)

    @app.get("/api/health")
    def health():
        cluster_summary = active_cluster_dir / "cluster_13scenes_summary.json"
        return {
            "status": "ok",
            "version": __version__,
            "runtime": _detect_runtime(),
            "runs_count": len(_load_ablation_runs(active_runs_dir)),
            "cluster_benchmark_ready": cluster_summary.is_file(),
            "foundation_benchmark_ready": (ROOT / "benchmarks" / "foundation_4gen" / "summary.json").is_file(),
            "active_jobs": job_manager.active_count(),
            "total_jobs": len(job_manager.list_jobs()),
        }

    @app.get("/api/debug/runtime", dependencies=[Depends(_require_auth)])
    def debug_runtime():
        return {
            "status": "ok",
            "version": __version__,
            "runs_dir": str(active_runs_dir),
            "cluster_dir": str(active_cluster_dir),
            "jobs_dir": str(active_jobs_dir),
            "distributed": distributed_queue is not None,
            "rate_limit_ips_cached": len(rate_buckets),
        }

    @app.get("/api/foundation/summary")
    def foundation_summary():
        p = ROOT / "benchmarks" / "foundation_4gen" / "summary.json"
        if not p.is_file():
            return {"ready": False, "summary": None}
        return {"ready": True, "summary": json.loads(p.read_text(encoding="utf-8"))}

    @app.get("/api/ablation/runs")
    def ablation_runs():
        return {"runs": _load_ablation_runs(active_runs_dir)}

    @app.get("/api/cluster/summary")
    def cluster_summary():
        p = active_cluster_dir / "cluster_13scenes_summary.json"
        if not p.is_file():
            return {"ready": False, "summary": None}
        return {"ready": True, "summary": json.loads(p.read_text(encoding="utf-8"))}

    @app.get("/api/system/profile")
    def system_profile():
        p = ROOT / "benchmarks" / "system_profile.json"
        if not p.is_file():
            return {"ready": False, "profile": None}
        return {"ready": True, "profile": json.loads(p.read_text(encoding="utf-8"))}

    @app.get("/api/metrics", response_class=PlainTextResponse)
    def prometheus_metrics():
        snap = job_manager.metrics_snapshot()
        lines = [
            "# HELP spatial_imc_jobs_total Reconstruction jobs by status",
            "# TYPE spatial_imc_jobs_total gauge",
            f'spatial_imc_jobs_total{{status="queued"}} {snap["queued"]}',
            f'spatial_imc_jobs_total{{status="running"}} {snap["running"]}',
            f'spatial_imc_jobs_total{{status="completed"}} {snap["completed"]}',
            f'spatial_imc_jobs_total{{status="failed"}} {snap["failed"]}',
            f'spatial_imc_jobs_total{{status="cancelled"}} {snap["cancelled"]}',
            "# HELP spatial_imc_gpu_locked Whether the serialized GPU lock is currently held",
            "# TYPE spatial_imc_gpu_locked gauge",
            f'spatial_imc_gpu_locked {1 if snap["gpu_locked"] else 0}',
            "# HELP spatial_imc_queue_capacity Maximum pending jobs allowed",
            "# TYPE spatial_imc_queue_capacity gauge",
            f'spatial_imc_queue_capacity {snap["max_queued"]}',
        ]
        return "\n".join(lines) + "\n"

    @app.get("/api/cluster/scene/{dataset}/{method}/pointcloud")
    def cluster_scene_pointcloud(dataset: str, method: str):
        valid_methods = ("colmap_sift", "aliked_lightglue", "aliked_lightglue_pruned")
        if "/" in dataset or "\\" in dataset or ".." in dataset or method not in valid_methods:
            raise HTTPException(status_code=400, detail="Invalid dataset or method")
        cached = active_cluster_dir / dataset / method / "pointcloud_preview.json"
        if not cached.is_file():
            raise HTTPException(status_code=404, detail=f"No 3D preview for {dataset}/{method}")
        return FileResponse(cached, media_type="application/json")

    @app.get("/api/diagnostics/graphs")
    def graph_diagnostics():
        return {"diagnostics": _load_graph_diagnostics()}

    @app.get("/api/papers")
    def papers():
        return {"papers": PAPER_CATALOG}

    @app.get("/api/scene/{scene}/{method}/pointcloud")
    def scene_pointcloud(scene: str, method: str, max_points: int = 3000):
        valid_m = (
            "routed_hybrid",
            "colmap_sift",
            "sift_lightglue",
            "aliked_lightglue",
            "aliked_lightglue_pruned",
            "naive_da3",
            "graph_partitioned_da3",
        )
        if "/" in scene or "\\" in scene or ".." in scene or method not in valid_m:
            raise HTTPException(status_code=400, detail="Invalid scene or method")
        foundation_cached = ROOT / "benchmarks" / "foundation_4gen" / scene / method / "pointcloud_preview.json"
        if foundation_cached.is_file():
            return FileResponse(foundation_cached, media_type="application/json")
        cached = active_runs_dir / scene / method / "pointcloud_preview.json"
        if cached.is_file():
            return FileResponse(cached, media_type="application/json")
        cluster_cached = active_cluster_dir / scene / method / "pointcloud_preview.json"
        if cluster_cached.is_file():
            return FileResponse(cluster_cached, media_type="application/json")
        model_dir = _find_best_model_dir(active_runs_dir, scene, method)
        if model_dir is None:
            raise HTTPException(
                status_code=404, detail=f"No 3D reconstruction found for {scene}/{method}"
            )
        try:
            return _extract_pointcloud_from_model(model_dir, max_points=min(max_points, 6000))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/match/live", dependencies=[Depends(_require_auth), Depends(_check_rate_limit)])
    async def match_live(
        image0: UploadFile = File(...),
        image1: UploadFile = File(...),
        method: str = Form("aliked_lightglue"),
        min_score: float = Form(0.25),
    ):
        valid_m = ("colmap_sift", "sift_lightglue", "aliked_lightglue", "disk_lightglue")
        if method not in valid_m:
            raise HTTPException(status_code=400, detail=f"method must be one of {valid_m}")
        if not 0.0 <= min_score <= 1.0:
            raise HTTPException(status_code=400, detail="min_score must be in [0, 1]")
        b0 = await _read_upload_limited(image0, MAX_FILE_BYTES)
        b1 = await _read_upload_limited(image1, MAX_FILE_BYTES)
        if not b0 or not b1:
            raise HTTPException(status_code=400, detail="Both image0 and image1 are required")
        try:
            verify_image_bytes(b0, image0.filename or "image0")
            verify_image_bytes(b1, image1.filename or "image1")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def _guarded_match() -> dict[str, Any]:
            # Share the exact same GPU lock as ReconstructionJobManager to prevent VRAM OOM.
            if not job_manager.gpu_lock.acquire(timeout=5.0):
                raise RuntimeError("GPU busy running a reconstruction job; retry shortly")
            try:
                return _run_live_pair_match(b0, b1, method=method, min_score=min_score)
            finally:
                job_manager.gpu_lock.release()

        try:
            return await asyncio.to_thread(_guarded_match)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/reconstruct", dependencies=[Depends(_require_auth), Depends(_check_rate_limit)])
    async def submit_reconstruction(
        files: list[UploadFile] = File(...),
        method: str = Form("routed_hybrid"),
        min_score: float = Form(0.25),
    ):
        valid_recon = (
            "routed_hybrid",
            "graph_da3",
            "colmap_sift",
            "aliked_lightglue",
            "da3_foundation",
            "da3_small",
            "da3_base",
        )
        if method not in valid_recon:
            raise HTTPException(status_code=400, detail=f"method must be one of {valid_recon}")
        if not 0.0 <= min_score <= 1.0:
            raise HTTPException(status_code=400, detail="min_score must be in [0, 1]")
        if len(files) < 3 or len(files) > 50:
            raise HTTPException(status_code=400, detail="Upload between 3 and 50 images")
        stage_dir = Path(tempfile.mkdtemp(prefix="imc_upload_"))
        staged_paths: list[tuple[str, Path]] = []
        running_bytes = 0
        try:
            for idx, f in enumerate(files):
                remaining = MAX_JOB_BYTES - running_bytes
                file_limit = min(MAX_FILE_BYTES, remaining)
                dest = stage_dir / f"up_{idx:03d}.bin"
                written = 0
                with dest.open("wb") as out_fh:
                    while True:
                        chunk = await f.read(1 << 20)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > file_limit:
                            raise HTTPException(
                                status_code=413,
                                detail=f"Upload exceeds limit (max_file={MAX_FILE_BYTES}B, max_job={MAX_JOB_BYTES}B)",
                            )
                        out_fh.write(chunk)
                if written > 0:
                    running_bytes += written
                    staged_paths.append((f.filename or "view.png", dest))

            if distributed_queue is not None and artifact_store is not None:
                import uuid
                import zipfile
                from spatial_imc.web.distributed import DistributedJobSpec

                job_id = uuid.uuid4().hex[:12]
                tmp_zip = stage_dir / "images.zip"
                fmap: dict[str, str] = {}
                with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for idx, (orig_name, spath) in enumerate(staged_paths):
                        blob = spath.read_bytes()
                        verify_image_bytes(blob, orig_name)
                        suf = Path(orig_name).suffix.lower() or ".png"
                        if suf not in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"):
                            suf = ".png"
                        safe_n = f"view_{idx:03d}{suf}"
                        zf.writestr(safe_n, blob)
                        fmap[safe_n] = Path(orig_name).name
                    zf.writestr("filename_map.json", json.dumps(fmap, ensure_ascii=False))
                uri = artifact_store.upload_file(tmp_zip, f"inputs/{job_id}/images.zip")
                spec = distributed_queue.enqueue(
                    DistributedJobSpec(
                        job_id=job_id,
                        method=method,
                        min_score=float(min_score),
                        images_uri=uri,
                    )
                )
                return {
                    "job_id": spec.job_id,
                    "status": spec.status,
                    "stage": spec.stage,
                    "method": spec.method,
                    "num_images": len(staged_paths),
                    "backend": "redis",
                    "images_uri": spec.images_uri,
                }

            job = job_manager.submit_files(
                staged_paths,
                method=method,
                min_score=min_score,
                validate_images=True,
                runner=_run_async_reconstruction,
            )
            return job.to_public_dict()
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    @app.get("/api/jobs", dependencies=[Depends(_require_auth)])
    def list_jobs():
        if distributed_queue is not None:
            return {
                "backend": "redis",
                "jobs": [
                    {
                        "job_id": s.job_id,
                        "status": s.status,
                        "stage": s.stage,
                        "method": s.method,
                        "worker_id": s.worker_id,
                        "attempts": s.attempts,
                        "artifact_uris": s.artifact_uris,
                        "summary": s.summary,
                        "error": s.error,
                    }
                    for s in distributed_queue.list_jobs()
                ],
            }
        return {"jobs": job_manager.list_jobs()}

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(_require_auth)])
    def get_job(job_id: str):
        if distributed_queue is not None:
            spec = distributed_queue.get_job(job_id)
            if spec is None:
                raise HTTPException(status_code=404, detail="Job not found")
            presigned = {
                k: artifact_store.presign_get(u) for k, u in spec.artifact_uris.items()
            } if artifact_store is not None else {}
            return {
                "job_id": spec.job_id,
                "status": spec.status,
                "stage": spec.stage,
                "method": spec.method,
                "worker_id": spec.worker_id,
                "attempts": spec.attempts,
                "artifact_uris": spec.artifact_uris,
                "download_urls": presigned,
                "summary": spec.summary,
                "error": spec.error,
            }
        job = job_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job.to_public_dict()

    @app.delete("/api/jobs/{job_id}", dependencies=[Depends(_require_auth)])
    def delete_or_cancel_job(job_id: str):
        if distributed_queue is not None:
            outcome = distributed_queue.request_cancel(job_id)
            if outcome is None:
                raise HTTPException(status_code=404, detail="Job not found")
            return {"job_id": job_id, "action": outcome}
        outcome = job_manager.cancel_or_delete_job(job_id)
        if outcome is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job_id": job_id, "action": outcome}

    @app.get("/api/jobs/{job_id}/filename_map.json", dependencies=[Depends(_require_auth)])
    def get_job_filename_map(job_id: str):
        job = job_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        fmap = job.extra.get("filename_map") if isinstance(job.extra, dict) else None
        if not isinstance(fmap, dict):
            raise HTTPException(status_code=404, detail="Filename map not available")
        return fmap

    @app.get("/api/jobs/{job_id}/fused.ply", dependencies=[Depends(_require_auth)])
    def export_job_fused_ply(job_id: str):
        job = job_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        diag = job.extra.get("diagnostics") if isinstance(job.extra, dict) else None
        raw = diag.get("fused_ply_path") if isinstance(diag, dict) else None
        if not raw or not Path(str(raw)).is_file():
            raise HTTPException(status_code=404, detail="Sim(3)-fused global PLY not available for this job")
        return FileResponse(raw, media_type="application/octet-stream", filename=f"{job_id}_fused_global.ply")

    @app.get("/api/jobs/{job_id}/pointcloud", dependencies=[Depends(_require_auth)])
    def get_job_pointcloud(job_id: str):
        path = job_manager.get_cluster_artifact_path(job_id, 0, "pointcloud")
        if path is None:
            raise HTTPException(status_code=404, detail="Point cloud not available")
        return FileResponse(path, media_type="application/json")

    @app.get("/api/jobs/{job_id}/export.ply", dependencies=[Depends(_require_auth)])
    def export_job_ply(job_id: str):
        path = job_manager.get_cluster_artifact_path(job_id, 0, "ply")
        if path is None:
            raise HTTPException(status_code=404, detail="PLY export not available")
        return FileResponse(path, media_type="application/octet-stream", filename=f"{job_id}.ply")

    @app.get("/api/jobs/{job_id}/cameras.json", dependencies=[Depends(_require_auth)])
    def export_job_cameras(job_id: str):
        path = job_manager.get_cluster_artifact_path(job_id, 0, "cameras")
        if path is None:
            raise HTTPException(status_code=404, detail="Cameras JSON not available")
        return FileResponse(path, media_type="application/json", filename=f"{job_id}_cameras.json")

    @app.get("/api/jobs/{job_id}/bundle.zip", dependencies=[Depends(_require_auth)])
    def export_job_bundle(job_id: str):
        job = job_manager.get_job(job_id)
        if job is None or not job.bundle_zip_path or not Path(job.bundle_zip_path).is_file():
            raise HTTPException(status_code=404, detail="Multi-cluster bundle not available")
        return FileResponse(job.bundle_zip_path, media_type="application/zip", filename=f"{job_id}_all_clusters.zip")

    @app.get("/api/jobs/{job_id}/clusters/{cluster_idx}/pointcloud", dependencies=[Depends(_require_auth)])
    def get_job_cluster_pointcloud(job_id: str, cluster_idx: int):
        path = job_manager.get_cluster_artifact_path(job_id, cluster_idx, "pointcloud")
        if path is None:
            raise HTTPException(status_code=404, detail="Cluster point cloud not available")
        return FileResponse(path, media_type="application/json")

    @app.get("/api/jobs/{job_id}/clusters/{cluster_idx}/export.ply", dependencies=[Depends(_require_auth)])
    def export_job_cluster_ply(job_id: str, cluster_idx: int):
        path = job_manager.get_cluster_artifact_path(job_id, cluster_idx, "ply")
        if path is None:
            raise HTTPException(status_code=404, detail="Cluster PLY not available")
        return FileResponse(
            path,
            media_type="application/octet-stream",
            filename=f"{job_id}_cluster_{cluster_idx}.ply",
        )

    @app.get("/api/jobs/{job_id}/clusters/{cluster_idx}/cameras.json", dependencies=[Depends(_require_auth)])
    def export_job_cluster_cameras(job_id: str, cluster_idx: int):
        path = job_manager.get_cluster_artifact_path(job_id, cluster_idx, "cameras")
        if path is None:
            raise HTTPException(status_code=404, detail="Cluster cameras JSON not available")
        return FileResponse(
            path,
            media_type="application/json",
            filename=f"{job_id}_cluster_{cluster_idx}_cameras.json",
        )

    @app.get("/api/jobs/{job_id}/clusters/{cluster_idx}/transforms.json", dependencies=[Depends(_require_auth)])
    def export_job_cluster_transforms(job_id: str, cluster_idx: int):
        path = job_manager.get_cluster_artifact_path(job_id, cluster_idx, "transforms")
        if path is None:
            raise HTTPException(status_code=404, detail="Cluster 3DGS transforms.json not available")
        return FileResponse(
            path,
            media_type="application/json",
            filename=f"{job_id}_cluster_{cluster_idx}_transforms.json",
        )

    return app


app = create_app()
