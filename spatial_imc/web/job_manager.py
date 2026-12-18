"""Background async job queue for multi-image 3D reconstruction & PLY export."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid


@dataclass
class ReconstructionJob:
    job_id: str
    status: str  # queued | running | completed | failed
    stage: str
    method: str
    num_images: int
    min_score: float
    created_at_utc: str
    finished_at_utc: str | None = None
    elapsed_seconds: float | None = None
    registered_images: int = 0
    num_points3d: int = 0
    mean_reprojection_error: float | None = None
    ply_path: str | None = None
    cameras_path: str | None = None
    pointcloud_path: str | None = None
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["has_ply"] = bool(self.ply_path and Path(self.ply_path).is_file())
        d["has_cameras"] = bool(self.cameras_path and Path(self.cameras_path).is_file())
        d["has_pointcloud"] = bool(self.pointcloud_path and Path(self.pointcloud_path).is_file())
        d.pop("ply_path", None)
        d.pop("cameras_path", None)
        d.pop("pointcloud_path", None)
        return d


class ReconstructionJobManager:
    """Thread-safe in-memory async job registry backed by disk workspaces."""

    def __init__(self, work_root: Path) -> None:
        self.work_root = work_root
        self.work_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, ReconstructionJob] = {}

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.to_public_dict() for j in sorted(self._jobs.values(), key=lambda x: x.created_at_utc, reverse=True)]

    def get_job(self, job_id: str) -> ReconstructionJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def submit(
        self,
        image_files: list[tuple[str, bytes]],
        *,
        method: str = "colmap_sift",
        min_score: float = 0.50,
        runner: Callable[[Path, Path, str, float, Callable[[str], None]], dict[str, Any]],
    ) -> ReconstructionJob:
        if len(image_files) < 3:
            raise ValueError("At least 3 overlapping images are required for 3D SfM reconstruction")

        job_id = uuid.uuid4().hex[:12]
        job_dir = self.work_root / job_id
        img_dir = job_dir / "images"
        out_dir = job_dir / "output"
        img_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        for idx, (orig_name, payload) in enumerate(image_files):
            suffix = Path(orig_name).suffix.lower() or ".png"
            if suffix not in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}:
                suffix = ".png"
            safe_name = f"view_{idx:03d}{suffix}"
            (img_dir / safe_name).write_bytes(payload)

        job = ReconstructionJob(
            job_id=job_id,
            status="queued",
            stage="queued",
            method=method,
            num_images=len(image_files),
            min_score=float(min_score),
            created_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            self._jobs[job_id] = job

        def _update_stage(stage: str) -> None:
            with self._lock:
                job.stage = stage

        def _worker() -> None:
            t0 = time.perf_counter()
            with self._lock:
                job.status = "running"
                job.stage = "extracting_features"
            try:
                res = runner(img_dir, out_dir, method, float(min_score), _update_stage)
                with self._lock:
                    job.status = "completed"
                    job.stage = "completed"
                    job.elapsed_seconds = round(time.perf_counter() - t0, 3)
                    job.finished_at_utc = datetime.now(timezone.utc).isoformat()
                    job.registered_images = int(res.get("registered_images", 0))
                    job.num_points3d = int(res.get("num_points3d", 0))
                    job.mean_reprojection_error = res.get("mean_reprojection_error")
                    job.ply_path = res.get("ply_path")
                    job.cameras_path = res.get("cameras_path")
                    job.pointcloud_path = res.get("pointcloud_path")
            except Exception as exc:
                with self._lock:
                    job.status = "failed"
                    job.stage = "failed"
                    job.elapsed_seconds = round(time.perf_counter() - t0, 3)
                    job.finished_at_utc = datetime.now(timezone.utc).isoformat()
                    job.error = f"{type(exc).__name__}: {exc}"

        thread = threading.Thread(target=_worker, name=f"imc-job-{job_id}", daemon=True)
        thread.start()
        return job
