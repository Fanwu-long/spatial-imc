"""FastAPI routes for live matching, reconstruction job submission, and artifact downloads."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import shutil
import tempfile
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from spatial_imc.web.auth.security import AuthAndRateLimiter, read_upload_limited
from spatial_imc.web.job_manager import MAX_FILE_BYTES, MAX_JOB_BYTES, verify_image_bytes


def _server_attr(name: str):
    import spatial_imc.web.server as srv

    return getattr(srv, name)


def build_jobs_router(
    *,
    job_manager: Any,
    distributed_queue: Any | None,
    artifact_store: Any | None,
    auth: AuthAndRateLimiter,
) -> APIRouter:
    router = APIRouter()

    @router.post("/api/match/live", dependencies=[Depends(auth.require_auth), Depends(auth.check_rate_limit)])
    async def match_live(
        image0: Annotated[UploadFile, File(...)],
        image1: Annotated[UploadFile, File(...)],
        method: Annotated[str, Form()] = "aliked_lightglue",
        min_score: Annotated[float, Form()] = 0.25,
    ):
        valid_m = ("colmap_sift", "sift_lightglue", "aliked_lightglue", "disk_lightglue")
        if method not in valid_m:
            raise HTTPException(status_code=400, detail=f"method must be one of {valid_m}")
        if not 0.0 <= min_score <= 1.0:
            raise HTTPException(status_code=400, detail="min_score must be in [0, 1]")
        b0 = await read_upload_limited(image0, MAX_FILE_BYTES)
        b1 = await read_upload_limited(image1, MAX_FILE_BYTES)
        if not b0 or not b1:
            raise HTTPException(status_code=400, detail="Both image0 and image1 are required")
        try:
            verify_image_bytes(b0, image0.filename or "image0")
            verify_image_bytes(b1, image1.filename or "image1")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def _guarded_match() -> dict[str, Any]:
            if not job_manager.gpu_lock.acquire(timeout=5.0):
                raise RuntimeError("GPU busy running a reconstruction job; retry shortly")
            try:
                return _server_attr("_run_live_pair_match")(b0, b1, method=method, min_score=min_score)
            finally:
                job_manager.gpu_lock.release()

        try:
            return await asyncio.to_thread(_guarded_match)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.post("/api/reconstruct", dependencies=[Depends(auth.require_auth), Depends(auth.check_rate_limit)])
    async def submit_reconstruction(
        files: Annotated[list[UploadFile], File(...)],
        method: Annotated[str, Form()] = "routed_hybrid",
        min_score: Annotated[float, Form()] = 0.25,
        fold_guard: Annotated[bool, Form()] = False,
        fold_repair: Annotated[str, Form()] = "crosscut",
        prune_mode: Annotated[str, Form()] = "clique_guard",
        foundation_backend: Annotated[str, Form()] = "da3",
    ):
        valid_recon = (
            "routed_hybrid",
            "partition_ff",
            "partition_only",
            "graph_da3",
            "colmap_sift",
            "aliked_lightglue",
            "da3_foundation",
            "da3_small",
            "da3_base",
        )
        if method not in valid_recon:
            raise HTTPException(status_code=400, detail=f"method must be one of {valid_recon}")
        if prune_mode not in ("monotone", "ood_safe", "clique_guard", "off"):
            raise HTTPException(
                status_code=400, detail="prune_mode must be 'monotone', 'ood_safe', 'clique_guard', or 'off'"
            )
        if fold_repair not in ("crosscut", "dpp"):
            raise HTTPException(status_code=400, detail="fold_repair must be 'crosscut' or 'dpp'")
        if foundation_backend not in ("da3", "pi3", "vggt"):
            raise HTTPException(status_code=400, detail="foundation_backend must be 'da3', 'pi3', or 'vggt'")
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
                        fold_guard=bool(fold_guard),
                        fold_repair=str(fold_repair),
                        prune_mode=str(prune_mode),
                        foundation_backend=str(foundation_backend),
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

            base_runner = _server_attr("_run_async_reconstruction")

            def _runner_with_fg(
                img_dir: Path,
                out_dir: Path,
                m: str,
                ms: float,
                cb: Any,
                _fg: bool = bool(fold_guard),
                _fr: str = str(fold_repair),
                _pm: str = str(prune_mode),
                _fb: str = str(foundation_backend),
                _base: Any = base_runner,
            ) -> dict[str, Any]:
                if _fg or _pm != "clique_guard" or _fr != "crosscut" or _fb != "da3":
                    kw: dict[str, Any] = {}
                    if _fg:
                        kw["enable_fold_guard"] = True
                    if _fr != "crosscut":
                        kw["fold_repair"] = _fr
                    if _pm != "clique_guard":
                        kw["prune_mode"] = _pm
                    if _fb != "da3":
                        kw["foundation_backend"] = _fb
                    return _base(img_dir, out_dir, m, ms, cb, **kw)
                return _base(img_dir, out_dir, m, ms, cb)

            job = job_manager.submit_files(
                staged_paths,
                method=method,
                min_score=min_score,
                validate_images=True,
                runner=_runner_with_fg,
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

    @router.get("/api/jobs", dependencies=[Depends(auth.require_auth)])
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

    @router.get("/api/jobs/{job_id}", dependencies=[Depends(auth.require_auth)])
    def get_job(job_id: str):
        if distributed_queue is not None:
            spec = distributed_queue.get_job(job_id)
            if spec is None:
                raise HTTPException(status_code=404, detail="Job not found")
            presigned = (
                {k: artifact_store.presign_get(u) for k, u in spec.artifact_uris.items()}
                if artifact_store is not None
                else {}
            )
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

    @router.delete("/api/jobs/{job_id}", dependencies=[Depends(auth.require_auth)])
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

    @router.get("/api/jobs/{job_id}/filename_map.json", dependencies=[Depends(auth.require_auth)])
    def get_job_filename_map(job_id: str):
        job = job_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        fmap = job.extra.get("filename_map") if isinstance(job.extra, dict) else None
        if not isinstance(fmap, dict):
            raise HTTPException(status_code=404, detail="Filename map not available")
        return fmap

    def _safe_job_file(raw: Any) -> Path | None:
        if not raw:
            return None
        cand = Path(str(raw)).resolve()
        root = Path(job_manager.work_root).resolve()
        if not cand.is_relative_to(root) or not cand.is_file():
            return None
        return cand

    @router.get("/api/jobs/{job_id}/fused.ply", dependencies=[Depends(auth.require_auth)])
    def export_job_fused_ply(job_id: str):
        job = job_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        diag = job.extra.get("diagnostics") if isinstance(job.extra, dict) else None
        raw = diag.get("fused_ply_path") if isinstance(diag, dict) else None
        safe_path = _safe_job_file(raw)
        if safe_path is None:
            raise HTTPException(status_code=404, detail="Sim(3)-fused global PLY not available for this job")
        return FileResponse(safe_path, media_type="application/octet-stream", filename=f"{job_id}_fused_global.ply")

    @router.get("/api/jobs/{job_id}/pointcloud", dependencies=[Depends(auth.require_auth)])
    def get_job_pointcloud(job_id: str):
        path = job_manager.get_cluster_artifact_path(job_id, 0, "pointcloud")
        if path is None:
            raise HTTPException(status_code=404, detail="Point cloud not available")
        return FileResponse(path, media_type="application/json")

    @router.get("/api/jobs/{job_id}/export.ply", dependencies=[Depends(auth.require_auth)])
    def export_job_ply(job_id: str):
        path = job_manager.get_cluster_artifact_path(job_id, 0, "ply")
        if path is None:
            raise HTTPException(status_code=404, detail="PLY export not available")
        return FileResponse(path, media_type="application/octet-stream", filename=f"{job_id}.ply")

    @router.get("/api/jobs/{job_id}/cameras.json", dependencies=[Depends(auth.require_auth)])
    def export_job_cameras(job_id: str):
        path = job_manager.get_cluster_artifact_path(job_id, 0, "cameras")
        if path is None:
            raise HTTPException(status_code=404, detail="Cameras JSON not available")
        return FileResponse(path, media_type="application/json", filename=f"{job_id}_cameras.json")

    @router.get("/api/jobs/{job_id}/bundle.zip", dependencies=[Depends(auth.require_auth)])
    def export_job_bundle(job_id: str):
        job = job_manager.get_job(job_id)
        safe_path = _safe_job_file(job.bundle_zip_path) if job is not None else None
        if safe_path is None:
            raise HTTPException(status_code=404, detail="Multi-cluster bundle not available")
        return FileResponse(safe_path, media_type="application/zip", filename=f"{job_id}_all_clusters.zip")

    @router.get("/api/jobs/{job_id}/clusters/{cluster_idx}/pointcloud", dependencies=[Depends(auth.require_auth)])
    def get_job_cluster_pointcloud(job_id: str, cluster_idx: int):
        path = job_manager.get_cluster_artifact_path(job_id, cluster_idx, "pointcloud")
        if path is None:
            raise HTTPException(status_code=404, detail="Cluster point cloud not available")
        return FileResponse(path, media_type="application/json")

    @router.get("/api/jobs/{job_id}/clusters/{cluster_idx}/export.ply", dependencies=[Depends(auth.require_auth)])
    def export_job_cluster_ply(job_id: str, cluster_idx: int):
        path = job_manager.get_cluster_artifact_path(job_id, cluster_idx, "ply")
        if path is None:
            raise HTTPException(status_code=404, detail="Cluster PLY not available")
        return FileResponse(path, media_type="application/octet-stream", filename=f"{job_id}_cluster_{cluster_idx}.ply")

    @router.get("/api/jobs/{job_id}/clusters/{cluster_idx}/cameras.json", dependencies=[Depends(auth.require_auth)])
    def export_job_cluster_cameras(job_id: str, cluster_idx: int):
        path = job_manager.get_cluster_artifact_path(job_id, cluster_idx, "cameras")
        if path is None:
            raise HTTPException(status_code=404, detail="Cluster cameras JSON not available")
        return FileResponse(path, media_type="application/json", filename=f"{job_id}_cluster_{cluster_idx}_cameras.json")

    @router.get("/api/jobs/{job_id}/clusters/{cluster_idx}/transforms.json", dependencies=[Depends(auth.require_auth)])
    def export_job_cluster_transforms(job_id: str, cluster_idx: int):
        path = job_manager.get_cluster_artifact_path(job_id, cluster_idx, "transforms")
        if path is None:
            raise HTTPException(status_code=404, detail="Cluster 3DGS transforms.json not available")
        return FileResponse(path, media_type="application/json", filename=f"{job_id}_cluster_{cluster_idx}_transforms.json")

    return router
