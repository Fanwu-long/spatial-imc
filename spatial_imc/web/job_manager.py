"""GPU-serialized, bounded, SQLite-persisted async job queue for multi-scene 3D reconstruction."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import shutil
import sqlite3
import threading
import time
from typing import Any, Callable
import uuid

MAX_FILE_BYTES = 20 * 1024 * 1024      # 20 MB per uploaded image
MAX_JOB_BYTES = 150 * 1024 * 1024      # 150 MB total per job
MAX_IMAGE_PIXELS = 40_000_000          # 40 MP cap (decompression bomb defense)

_VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def verify_image_bytes(
    payload: bytes,
    filename: str = "upload",
    *,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> None:
    """Validate that raw uploaded bytes decode as a genuine image within safe pixel bounds."""
    from PIL import Image

    if not payload:
        raise ValueError(f"File '{filename}' is empty")
    try:
        with Image.open(BytesIO(payload)) as im:
            w, h = im.size
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid image dimensions: {w}x{h}")
            if w * h > max_pixels:
                raise ValueError(
                    f"File '{filename}' dimensions ({w}x{h} = {w * h:,} px) exceed max_pixels={max_pixels:,}"
                )
            im.verify()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"File '{filename}' is not a valid image: {exc}") from exc


class JobCancelled(RuntimeError):
    """Raised at safe stage boundaries when a running job is cancelled."""


@dataclass
class ReconstructionJob:
    job_id: str
    status: str  # queued | running | completed | failed | cancelled
    stage: str
    method: str
    num_images: int
    min_score: float
    created_at_utc: str
    last_heartbeat_utc: str | None = None
    finished_at_utc: str | None = None
    elapsed_seconds: float | None = None
    registered_images: int = 0
    num_points3d: int = 0
    mean_reprojection_error: float | None = None
    frontend_mode: str | None = None
    ply_path: str | None = None
    cameras_path: str | None = None
    transforms_path: str | None = None
    pointcloud_path: str | None = None
    bundle_zip_path: str | None = None
    clusters: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["has_ply"] = bool(self.ply_path and Path(self.ply_path).is_file())
        d["has_cameras"] = bool(self.cameras_path and Path(self.cameras_path).is_file())
        d["has_transforms"] = bool(self.transforms_path and Path(self.transforms_path).is_file())
        d["has_pointcloud"] = bool(self.pointcloud_path and Path(self.pointcloud_path).is_file())
        d["has_bundle"] = bool(self.bundle_zip_path and Path(self.bundle_zip_path).is_file())
        public_clusters: list[dict[str, Any]] = []
        for idx, cl in enumerate(self.clusters):
            public_clusters.append(
                {
                    "index": idx,
                    "cluster": cl.get("cluster", f"cluster_{idx}"),
                    "route": cl.get("route"),
                    "num_images": cl.get("num_images", 0),
                    "exported_points3d": cl.get("exported_points3d", cl.get("num_points3d", 0)),
                    "raw_valid_points3d": cl.get("raw_valid_points3d", 0),
                    "mean_confidence": cl.get("mean_confidence"),
                    "elapsed_seconds": cl.get("elapsed_seconds"),
                    "has_ply": bool(cl.get("ply_path") and Path(str(cl["ply_path"])).is_file()),
                    "has_cameras": bool(cl.get("cameras_path") and Path(str(cl["cameras_path"])).is_file()),
                    "has_transforms": bool(cl.get("transforms_path") and Path(str(cl["transforms_path"])).is_file()),
                    "has_pointcloud": bool(cl.get("pointcloud_path") and Path(str(cl["pointcloud_path"])).is_file()),
                }
            )
        d["clusters"] = public_clusters
        d["num_clusters"] = len(public_clusters) if public_clusters else (1 if d["has_ply"] else 0)
        diag = self.extra.get("diagnostics") if isinstance(self.extra, dict) else None
        if isinstance(diag, dict) and "capture_qa" in diag:
            d["capture_qa"] = diag["capture_qa"]
        for priv in ("ply_path", "cameras_path", "transforms_path", "pointcloud_path", "bundle_zip_path"):
            d.pop(priv, None)
        return d

    def to_storage_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_storage_json(cls, raw: str) -> "ReconstructionJob":
        data = json.loads(raw)
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


class ReconstructionJobManager:
    """Thread-safe GPU-serialized job queue with SQLite persistence and atomic admission control."""

    def __init__(
        self,
        work_root: Path,
        *,
        max_queued: int = 8,
        max_jobs_retained: int = 32,
        max_file_bytes: int = MAX_FILE_BYTES,
        max_job_bytes: int = MAX_JOB_BYTES,
        stage_timeout_seconds: float = 1800.0,
        watchdog_interval_seconds: float = 30.0,
    ) -> None:
        self.work_root = work_root
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.work_root / "jobs.sqlite3"
        self.max_queued = max_queued
        self.max_jobs_retained = max_jobs_retained
        self.max_file_bytes = max_file_bytes
        self.max_job_bytes = max_job_bytes
        self.stage_timeout_seconds = float(stage_timeout_seconds)
        self._lock = threading.Lock()
        self.gpu_lock = threading.Lock()
        self._jobs: dict[str, ReconstructionJob] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._stop_watchdog = threading.Event()
        self._db_conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        self._db_conn.execute("PRAGMA journal_mode=WAL;")
        self._db_conn.execute("PRAGMA synchronous=NORMAL;")
        self._db_conn.execute("PRAGMA busy_timeout=15000;")
        self._init_db()
        self._load_persisted_jobs()
        self._cleanup_orphan_workdirs()
        # Single worker guarantees GPU reconstruction runs serially (prevents concurrent VRAM OOM).
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="imc-gpu-worker")
        self._watchdog_thread: threading.Thread | None = None
        if self.stage_timeout_seconds > 0 and watchdog_interval_seconds > 0:
            self._watchdog_thread = threading.Thread(
                target=self._watchdog_loop,
                args=(float(watchdog_interval_seconds),),
                name="imc-job-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()

    def _init_db(self) -> None:
        with self._lock:
            self._db_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    created_at_utc TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            self._db_conn.commit()

    def _persist_job_locked(self, job: ReconstructionJob) -> None:
        self._db_conn.execute(
            """
            INSERT OR REPLACE INTO jobs (job_id, created_at_utc, status, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (job.job_id, job.created_at_utc, job.status, job.to_storage_json()),
        )
        self._db_conn.commit()

    def _delete_persisted_job_locked(self, job_id: str) -> None:
        self._db_conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
        self._db_conn.commit()

    def _load_persisted_jobs(self) -> None:
        with self._lock:
            rows = self._db_conn.execute(
                "SELECT payload_json FROM jobs ORDER BY created_at_utc DESC"
            ).fetchall()
            for (raw_json,) in rows:
                try:
                    job = ReconstructionJob.from_storage_json(raw_json)
                except Exception:
                    continue
                # Jobs left queued/running across a server restart cannot resume in-memory futures.
                if job.status in ("queued", "running"):
                    job.status = "failed"
                    job.stage = "interrupted"
                    job.error = "Job interrupted by server restart"
                    job.finished_at_utc = datetime.now(timezone.utc).isoformat()
                    self._persist_job_locked(job)
                    shutil.rmtree(self.work_root / job.job_id, ignore_errors=True)
                self._jobs[job.job_id] = job

    def _cleanup_orphan_workdirs(self) -> int:
        """Delete stale work_root/<job_id> directories not tracked in SQLite."""
        removed = 0
        with self._lock:
            known = set(self._jobs.keys())
        for child in list(self.work_root.iterdir()):
            if not child.is_dir():
                continue
            if child.name == "artifacts":
                continue
            if child.name not in known:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        return removed

    def _watchdog_loop(self, interval_seconds: float) -> None:
        while not self._stop_watchdog.wait(interval_seconds):
            self.check_stalled_jobs()

    def check_stalled_jobs(self, *, now_utc: datetime | None = None) -> list[str]:
        """Mark running jobs exceeding stage_timeout_seconds since last heartbeat as failed."""
        if self.stage_timeout_seconds <= 0:
            return []
        now = now_utc or datetime.now(timezone.utc)
        timed_out: list[str] = []
        with self._lock:
            for job in self._jobs.values():
                if job.status != "running":
                    continue
                ref_s = job.last_heartbeat_utc or job.created_at_utc
                try:
                    ref_dt = datetime.fromisoformat(ref_s)
                    if ref_dt.tzinfo is None:
                        ref_dt = ref_dt.replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
                age = (now - ref_dt).total_seconds()
                if age > self.stage_timeout_seconds:
                    prev_stage = job.stage
                    job.status = "failed"
                    job.stage = "timed_out"
                    job.error = f"Stage '{prev_stage}' timed out after {age:.1f}s (limit={self.stage_timeout_seconds:.1f}s)"
                    job.finished_at_utc = now.isoformat()
                    ev = self._cancel_events.get(job.job_id)
                    if ev is not None:
                        ev.set()
                    self._persist_job_locked(job)
                    timed_out.append(job.job_id)
        return timed_out

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                j.to_public_dict()
                for j in sorted(self._jobs.values(), key=lambda x: x.created_at_utc, reverse=True)
            ]

    def get_job(self, job_id: str) -> ReconstructionJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                return job
            row = self._db_conn.execute(
                "SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is not None:
                try:
                    loaded = ReconstructionJob.from_storage_json(row[0])
                    self._jobs[job_id] = loaded
                    return loaded
                except Exception:
                    return None
            return None

    def cancel_or_delete_job(self, job_id: str) -> str | None:
        """Cancel a queued/running job or delete a completed/failed/cancelled job workspace."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            ev = self._cancel_events.setdefault(job_id, threading.Event())
            if job.status == "queued":
                ev.set()
                job.status = "cancelled"
                job.stage = "cancelled"
                job.finished_at_utc = datetime.now(timezone.utc).isoformat()
                self._persist_job_locked(job)
                return "cancelled"
            if job.status == "running":
                ev.set()
                job.stage = "cancelling"
                self._persist_job_locked(job)
                return "cancelling"
            self._jobs.pop(job_id, None)
            self._cancel_events.pop(job_id, None)
            self._delete_persisted_job_locked(job_id)
        shutil.rmtree(self.work_root / job_id, ignore_errors=True)
        return "deleted"

    def metrics_snapshot(self) -> dict[str, Any]:
        """Return lightweight job queue counters for observability / Prometheus export."""
        with self._lock:
            counts = {"queued": 0, "running": 0, "completed": 0, "failed": 0, "cancelled": 0}
            for j in self._jobs.values():
                counts[j.status] = counts.get(j.status, 0) + 1
            return {
                **counts,
                "total": len(self._jobs),
                "max_queued": self.max_queued,
                "gpu_locked": self.gpu_lock.locked(),
            }

    def get_cluster_artifact_path(self, job_id: str, cluster_idx: int, kind: str) -> Path | None:
        """Resolve a safe per-cluster artifact path (ply | cameras | transforms | pointcloud)."""
        key_map = {
            "ply": "ply_path",
            "cameras": "cameras_path",
            "transforms": "transforms_path",
            "pointcloud": "pointcloud_path",
        }
        field_key = key_map.get(kind)
        if field_key is None or cluster_idx < 0:
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if cluster_idx < len(job.clusters):
                raw = job.clusters[cluster_idx].get(field_key)
                if raw and Path(str(raw)).is_file():
                    return Path(str(raw))
                return None
            if cluster_idx == 0:
                raw = getattr(job, field_key, None)
                if raw and Path(str(raw)).is_file():
                    return Path(str(raw))
            return None

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))

    def shutdown(self, wait: bool = True) -> None:
        """Gracefully drain and shut down the watchdog, worker executor, and SQLite connection."""
        self._stop_watchdog.set()
        if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
            self._watchdog_thread.join(timeout=1.0)
        self._executor.shutdown(wait=wait)
        with self._lock:
            try:
                self._db_conn.close()
            except Exception:
                pass

    def _evict_stale_jobs_locked(self) -> None:
        if len(self._jobs) <= self.max_jobs_retained:
            return
        finished = [
            j for j in sorted(self._jobs.values(), key=lambda x: x.created_at_utc)
            if j.status in ("completed", "failed", "cancelled")
        ]
        while len(self._jobs) > self.max_jobs_retained and finished:
            victim = finished.pop(0)
            self._jobs.pop(victim.job_id, None)
            self._cancel_events.pop(victim.job_id, None)
            self._delete_persisted_job_locked(victim.job_id)
            victim_dir = self.work_root / victim.job_id
            shutil.rmtree(victim_dir, ignore_errors=True)

    def _submit_internal(
        self,
        *,
        num_images: int,
        method: str,
        min_score: float,
        populate_images: Callable[[Path], dict[str, str]],
        runner: Callable[[Path, Path, str, float, Callable[[str], None]], dict[str, Any]],
    ) -> ReconstructionJob:
        job_id = uuid.uuid4().hex[:12]
        now_iso = datetime.now(timezone.utc).isoformat()
        job = ReconstructionJob(
            job_id=job_id,
            status="queued",
            stage="uploading",
            method=method,
            num_images=num_images,
            min_score=float(min_score),
            created_at_utc=now_iso,
            last_heartbeat_utc=now_iso,
        )
        cancel_ev = threading.Event()
        # Atomically check capacity AND reserve the queue slot under the same lock (eliminates TOCTOU).
        with self._lock:
            pending = sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))
            if pending >= self.max_queued:
                raise RuntimeError(f"Reconstruction queue full (max_queued={self.max_queued}); retry shortly")
            self._jobs[job_id] = job
            self._cancel_events[job_id] = cancel_ev
            self._persist_job_locked(job)
            self._evict_stale_jobs_locked()

        job_dir = self.work_root / job_id
        img_dir = job_dir / "images"
        out_dir = job_dir / "output"
        try:
            img_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            filename_map = populate_images(img_dir)
            (job_dir / "filename_map.json").write_text(
                json.dumps(filename_map, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            with self._lock:
                job.stage = "queued"
                job.last_heartbeat_utc = datetime.now(timezone.utc).isoformat()
                job.extra["filename_map"] = filename_map
                self._persist_job_locked(job)
        except Exception:
            with self._lock:
                self._jobs.pop(job_id, None)
                self._cancel_events.pop(job_id, None)
                self._delete_persisted_job_locked(job_id)
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        def _update_stage(stage: str) -> None:
            if cancel_ev.is_set():
                raise JobCancelled(f"Job '{job_id}' cancelled before stage '{stage}'")
            with self._lock:
                if job.status == "cancelled" or cancel_ev.is_set():
                    raise JobCancelled(f"Job '{job_id}' cancelled before stage '{stage}'")
                job.stage = stage
                job.last_heartbeat_utc = datetime.now(timezone.utc).isoformat()
                self._persist_job_locked(job)

        def _worker() -> None:
            t0 = time.perf_counter()
            with self._lock:
                if cancel_ev.is_set() or job.status == "cancelled":
                    job.status = "cancelled"
                    job.stage = "cancelled"
                    job.finished_at_utc = datetime.now(timezone.utc).isoformat()
                    self._persist_job_locked(job)
                    self._cancel_events.pop(job_id, None)
                    shutil.rmtree(job_dir, ignore_errors=True)
                    return
                job.status = "running"
                job.stage = "extracting_features"
                job.last_heartbeat_utc = datetime.now(timezone.utc).isoformat()
                self._persist_job_locked(job)
            try:
                with self.gpu_lock:
                    if cancel_ev.is_set():
                        raise JobCancelled(f"Job '{job_id}' cancelled while waiting for GPU lock")
                    res = runner(img_dir, out_dir, method, float(min_score), _update_stage)
                if cancel_ev.is_set():
                    raise JobCancelled(f"Job '{job_id}' cancelled during final stage")
                with self._lock:
                    job.status = "completed"
                    job.stage = "completed"
                    job.elapsed_seconds = round(time.perf_counter() - t0, 3)
                    job.finished_at_utc = datetime.now(timezone.utc).isoformat()
                    job.last_heartbeat_utc = job.finished_at_utc
                    job.registered_images = int(res.get("registered_images", 0))
                    job.num_points3d = int(res.get("num_points3d", 0))
                    job.mean_reprojection_error = res.get("mean_reprojection_error")
                    job.frontend_mode = res.get("frontend_mode")
                    job.ply_path = res.get("ply_path")
                    job.cameras_path = res.get("cameras_path")
                    job.transforms_path = res.get("transforms_path")
                    job.pointcloud_path = res.get("pointcloud_path")
                    job.bundle_zip_path = res.get("bundle_zip_path")
                    job.clusters = list(res.get("clusters") or [])
                    if res.get("diagnostics"):
                        job.extra["diagnostics"] = res["diagnostics"]
                    self._cancel_events.pop(job_id, None)
                    self._persist_job_locked(job)
            except JobCancelled:
                with self._lock:
                    job.status = "cancelled"
                    job.stage = "cancelled"
                    job.elapsed_seconds = round(time.perf_counter() - t0, 3)
                    job.finished_at_utc = datetime.now(timezone.utc).isoformat()
                    job.last_heartbeat_utc = job.finished_at_utc
                    self._cancel_events.pop(job_id, None)
                    self._persist_job_locked(job)
                shutil.rmtree(job_dir, ignore_errors=True)
            except Exception as exc:
                with self._lock:
                    if job.stage == "timed_out":
                        self._cancel_events.pop(job_id, None)
                        return
                    job.status = "failed"
                    job.stage = "failed"
                    job.elapsed_seconds = round(time.perf_counter() - t0, 3)
                    job.finished_at_utc = datetime.now(timezone.utc).isoformat()
                    job.last_heartbeat_utc = job.finished_at_utc
                    job.error = f"{type(exc).__name__}: {exc}"
                    self._cancel_events.pop(job_id, None)
                    self._persist_job_locked(job)

        self._executor.submit(_worker)
        return job

    def submit(
        self,
        image_files: list[tuple[str, bytes]],
        *,
        method: str = "routed_hybrid",
        min_score: float = 0.50,
        validate_images: bool = False,
        runner: Callable[[Path, Path, str, float, Callable[[str], None]], dict[str, Any]],
    ) -> ReconstructionJob:
        if len(image_files) < 3:
            raise ValueError("At least 3 overlapping images are required for 3D reconstruction")

        total_bytes = 0
        for orig_name, payload in image_files:
            if len(payload) > self.max_file_bytes:
                raise ValueError(f"File '{orig_name}' exceeds per-file limit ({self.max_file_bytes} bytes)")
            if validate_images:
                verify_image_bytes(payload, orig_name)
            total_bytes += len(payload)
        if total_bytes > self.max_job_bytes:
            raise ValueError(f"Total upload size exceeds limit ({self.max_job_bytes} bytes)")

        def _populate(img_dir: Path) -> dict[str, str]:
            filename_map: dict[str, str] = {}
            for idx, (orig_name, payload) in enumerate(image_files):
                suffix = Path(orig_name).suffix.lower() or ".png"
                if suffix not in _VALID_IMAGE_SUFFIXES:
                    suffix = ".png"
                safe_name = f"view_{idx:03d}{suffix}"
                (img_dir / safe_name).write_bytes(payload)
                filename_map[safe_name] = Path(orig_name).name
            return filename_map

        return self._submit_internal(
            num_images=len(image_files),
            method=method,
            min_score=min_score,
            populate_images=_populate,
            runner=runner,
        )

    def submit_files(
        self,
        image_paths: list[tuple[str, Path]],
        *,
        method: str = "routed_hybrid",
        min_score: float = 0.50,
        validate_images: bool = False,
        runner: Callable[[Path, Path, str, float, Callable[[str], None]], dict[str, Any]],
    ) -> ReconstructionJob:
        """Streaming disk-backed job submission (moves pre-staged files without holding all bytes in RAM)."""
        if len(image_paths) < 3:
            raise ValueError("At least 3 overlapping images are required for 3D reconstruction")

        total_bytes = 0
        for orig_name, src_path in image_paths:
            fsize = src_path.stat().st_size
            if fsize > self.max_file_bytes:
                raise ValueError(f"File '{orig_name}' exceeds per-file limit ({self.max_file_bytes} bytes)")
            if validate_images:
                verify_image_bytes(src_path.read_bytes(), orig_name)
            total_bytes += fsize
        if total_bytes > self.max_job_bytes:
            raise ValueError(f"Total upload size exceeds limit ({self.max_job_bytes} bytes)")

        def _populate(img_dir: Path) -> dict[str, str]:
            filename_map: dict[str, str] = {}
            for idx, (orig_name, src_path) in enumerate(image_paths):
                suffix = Path(orig_name).suffix.lower() or ".png"
                if suffix not in _VALID_IMAGE_SUFFIXES:
                    suffix = ".png"
                safe_name = f"view_{idx:03d}{suffix}"
                shutil.move(str(src_path), str(img_dir / safe_name))
                filename_map[safe_name] = Path(orig_name).name
            return filename_map

        return self._submit_internal(
            num_images=len(image_paths),
            method=method,
            min_score=min_score,
            populate_images=_populate,
            runner=runner,
        )
