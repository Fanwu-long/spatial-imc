"""Read-only health, metrics, paper catalog, benchmark, and point-cloud preview routes."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from spatial_imc import __version__
from spatial_imc.web.auth.security import AuthAndRateLimiter


def _server_attr(name: str):
    import spatial_imc.web.server as srv

    return getattr(srv, name)

ROOT = Path(__file__).resolve().parents[3]
STATIC_DIR = Path(__file__).resolve().parents[1] / "static"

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
        "modules": ["spatial_imc/foundation/partition.py", "spatial_imc/foundation/route.py"],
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
            "spatial_imc/foundation/route.py",
        ],
        "summary": "Integrated natively inside Spatial-IMC: Naive DA3 exposes multi-scene collapse, while Graph-Partitioned DA3 splits pure clusters via LODO + Tarjan weak-bridge cutting before dense 3D reconstruction.",
    },
]


def load_ablation_runs(runs_dir: Path) -> list[dict[str, Any]]:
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


def load_graph_diagnostics() -> dict[str, Any]:
    diag_path = ROOT / "benchmarks" / "graph_diagnostics.json"
    if diag_path.is_file():
        return json.loads(diag_path.read_text(encoding="utf-8"))
    return {"schema_version": "1.0", "source": "unavailable", "scenes": {}}


def build_benchmarks_router(
    *,
    active_runs_dir: Path,
    active_cluster_dir: Path,
    active_jobs_dir: Path,
    job_manager: Any,
    distributed_queue: Any | None,
    auth: AuthAndRateLimiter,
) -> APIRouter:
    router = APIRouter()

    @router.get("/")
    def index():
        idx = STATIC_DIR / "index.html"
        if not idx.is_file():
            return JSONResponse({"status": "ok", "message": "Spatial-IMC API running"})
        return FileResponse(idx)

    @router.get("/api/health")
    def health():
        cluster_summary = active_cluster_dir / "cluster_13scenes_summary.json"
        return {
            "status": "ok",
            "version": __version__,
            "runtime": _server_attr("_detect_runtime")(),
            "runs_count": len(load_ablation_runs(active_runs_dir)),
            "cluster_benchmark_ready": cluster_summary.is_file(),
            "foundation_benchmark_ready": (ROOT / "benchmarks" / "foundation_4gen" / "summary.json").is_file(),
            "active_jobs": job_manager.active_count(),
            "total_jobs": len(job_manager.list_jobs()),
        }

    @router.get("/api/debug/runtime", dependencies=[Depends(auth.require_auth)])
    def debug_runtime():
        return {
            "status": "ok",
            "version": __version__,
            "runs_dir": str(active_runs_dir),
            "cluster_dir": str(active_cluster_dir),
            "jobs_dir": str(active_jobs_dir),
            "distributed": distributed_queue is not None,
            "rate_limit_ips_cached": len(auth.rate_buckets),
        }

    @router.get("/api/foundation/summary")
    def foundation_summary():
        p = ROOT / "benchmarks" / "foundation_4gen" / "summary.json"
        if not p.is_file():
            return {"ready": False, "summary": None}
        return {"ready": True, "summary": json.loads(p.read_text(encoding="utf-8"))}

    @router.get("/api/ablation/runs")
    def ablation_runs():
        return {"runs": load_ablation_runs(active_runs_dir)}

    @router.get("/api/cluster/summary")
    def cluster_summary():
        p = active_cluster_dir / "cluster_13scenes_summary.json"
        if not p.is_file():
            return {"ready": False, "summary": None}
        return {"ready": True, "summary": json.loads(p.read_text(encoding="utf-8"))}

    @router.get("/api/system/profile")
    def system_profile():
        p = ROOT / "benchmarks" / "system_profile.json"
        if not p.is_file():
            return {"ready": False, "profile": None}
        return {"ready": True, "profile": json.loads(p.read_text(encoding="utf-8"))}

    @router.get("/api/metrics", response_class=PlainTextResponse)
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

    @router.get("/api/cluster/scene/{dataset}/{method}/pointcloud")
    def cluster_scene_pointcloud(dataset: str, method: str):
        valid_methods = ("colmap_sift", "aliked_lightglue", "aliked_lightglue_pruned")
        if "/" in dataset or "\\" in dataset or ".." in dataset or method not in valid_methods:
            raise HTTPException(status_code=400, detail="Invalid dataset or method")
        cached = active_cluster_dir / dataset / method / "pointcloud_preview.json"
        if not cached.is_file():
            raise HTTPException(status_code=404, detail=f"No 3D preview for {dataset}/{method}")
        return FileResponse(cached, media_type="application/json")

    @router.get("/api/diagnostics/graphs")
    def graph_diagnostics():
        return {"diagnostics": load_graph_diagnostics()}

    @router.get("/api/papers")
    def papers():
        return {"papers": PAPER_CATALOG}

    @router.get("/api/scene/{scene}/{method}/pointcloud")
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
        model_dir = _server_attr("_find_best_model_dir")(active_runs_dir, scene, method)
        if model_dir is None:
            raise HTTPException(
                status_code=404, detail=f"No 3D reconstruction found for {scene}/{method}"
            )
        try:
            return _server_attr("_extract_pointcloud_from_model")(model_dir, max_points=min(max_points, 6000))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return router
