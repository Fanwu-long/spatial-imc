"""Horizontal multi-node scaling primitives for Spatial-IMC.

Provides clean, opt-in distributed components so the FastAPI API tier can scale
horizontally across stateless replicas while dedicated GPU worker nodes consume
reconstruction jobs asynchronously and persist artifacts to S3 / MinIO:

  - ``RedisJobQueue``: atomic enqueue / dequeue / status / cancel / retry / DLQ
    backed by Redis (or any compatible in-memory client for unit tests).
  - ``LocalArtifactStore`` / ``S3ArtifactStore``: pluggable object storage hook
    supporting AWS S3 and S3-compatible MinIO with presigned download URLs.
  - ``run_gpu_worker_loop``: standalone GPU worker loop invoked via
    ``spatial-imc worker --redis-url redis://localhost:6379/0``.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable, Protocol


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class DistributedJobSpec:
    """Serialized job specification transferred over Redis between API and GPU workers."""

    job_id: str
    method: str
    min_score: float
    images_uri: str
    status: str = "queued"  # queued | running | completed | failed | cancelled | dead_letter
    stage: str = "queued"
    created_at_utc: str = field(default_factory=_utc_now)
    updated_at_utc: str = field(default_factory=_utc_now)
    attempts: int = 0
    max_retries: int = 2
    worker_id: str | None = None
    artifact_uris: dict[str, str] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "DistributedJobSpec":
        data = json.loads(raw)
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})


class RedisLike(Protocol):
    """Minimal subset of ``redis.Redis`` commands used by ``RedisJobQueue``."""

    def hset(self, name: str, key: str, value: str) -> Any: ...
    def hget(self, name: str, key: str) -> str | bytes | None: ...
    def hgetall(self, name: str) -> dict[Any, Any]: ...
    def hdel(self, name: str, key: str) -> Any: ...
    def rpush(self, name: str, value: str) -> Any: ...
    def lpop(self, name: str) -> str | bytes | None: ...
    def llen(self, name: str) -> int: ...


class InMemoryRedisLike:
    """Thread-safe in-memory Redis substitute for local CI tests and dry runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hashes: dict[str, dict[str, str]] = {}
        self._lists: dict[str, deque[str]] = {}

    def hset(self, name: str, key: str, value: str) -> int:
        with self._lock:
            self._hashes.setdefault(name, {})[str(key)] = str(value)
            return 1

    def hget(self, name: str, key: str) -> str | None:
        with self._lock:
            return self._hashes.get(name, {}).get(str(key))

    def hgetall(self, name: str) -> dict[str, str]:
        with self._lock:
            return dict(self._hashes.get(name, {}))

    def hdel(self, name: str, key: str) -> int:
        with self._lock:
            d = self._hashes.get(name, {})
            return 1 if d.pop(str(key), None) is not None else 0

    def rpush(self, name: str, value: str) -> int:
        with self._lock:
            q = self._lists.setdefault(name, deque())
            q.append(str(value))
            return len(q)

    def lpop(self, name: str) -> str | None:
        with self._lock:
            q = self._lists.get(name)
            return q.popleft() if q else None

    def llen(self, name: str) -> int:
        with self._lock:
            return len(self._lists.get(name, ()))


def _decode(val: str | bytes | None) -> str | None:
    if val is None:
        return None
    return val.decode("utf-8") if isinstance(val, (bytes, bytearray)) else str(val)


class RedisJobQueue:
    """Stateless distributed job queue with retry & dead-letter queue (DLQ) support."""

    def __init__(
        self,
        client: RedisLike,
        *,
        namespace: str = "spatial_imc",
        max_queued: int = 64,
    ) -> None:
        self.client = client
        self.ns = namespace
        self.max_queued = max_queued
        self.jobs_hash = f"{namespace}:jobs"
        self.pending_list = f"{namespace}:queue:pending"
        self.dlq_list = f"{namespace}:queue:dlq"
        self.cancel_hash = f"{namespace}:cancelled"

    @classmethod
    def from_url(cls, redis_url: str, *, namespace: str = "spatial_imc", max_queued: int = 64) -> "RedisJobQueue":
        try:
            import redis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "redis package is required for distributed mode. Install via: pip install -e '.[distributed]'"
            ) from exc
        client = redis.Redis.from_url(redis_url, decode_responses=True)
        return cls(client, namespace=namespace, max_queued=max_queued)

    def enqueue(self, spec: DistributedJobSpec) -> DistributedJobSpec:
        if int(self.client.llen(self.pending_list)) >= self.max_queued:
            raise RuntimeError(f"Distributed queue full (max_queued={self.max_queued})")
        spec.status = "queued"
        spec.stage = "queued"
        spec.updated_at_utc = _utc_now()
        self.client.hset(self.jobs_hash, spec.job_id, spec.to_json())
        self.client.rpush(self.pending_list, spec.job_id)
        return spec

    def get_job(self, job_id: str) -> DistributedJobSpec | None:
        raw = _decode(self.client.hget(self.jobs_hash, job_id))
        return DistributedJobSpec.from_json(raw) if raw else None

    def save_job(self, spec: DistributedJobSpec) -> None:
        spec.updated_at_utc = _utc_now()
        self.client.hset(self.jobs_hash, spec.job_id, spec.to_json())

    def list_jobs(self) -> list[DistributedJobSpec]:
        raw_map = self.client.hgetall(self.jobs_hash)
        items = []
        for raw in raw_map.values():
            dec = _decode(raw)
            if dec:
                items.append(DistributedJobSpec.from_json(dec))
        items.sort(key=lambda x: x.created_at_utc, reverse=True)
        return items

    def request_cancel(self, job_id: str) -> str | None:
        spec = self.get_job(job_id)
        if spec is None:
            return None
        self.client.hset(self.cancel_hash, job_id, "1")
        if spec.status == "queued":
            spec.status = "cancelled"
            spec.stage = "cancelled"
            self.save_job(spec)
            return "cancelled"
        if spec.status == "running":
            return "cancelling"
        self.client.hdel(self.jobs_hash, job_id)
        self.client.hdel(self.cancel_hash, job_id)
        return "deleted"

    def is_cancelled(self, job_id: str) -> bool:
        return _decode(self.client.hget(self.cancel_hash, job_id)) == "1"

    def claim_next(self, worker_id: str) -> DistributedJobSpec | None:
        while True:
            jid = _decode(self.client.lpop(self.pending_list))
            if jid is None:
                return None
            spec = self.get_job(jid)
            if spec is None or self.is_cancelled(jid) or spec.status == "cancelled":
                if spec is not None and spec.status != "cancelled":
                    spec.status = "cancelled"
                    spec.stage = "cancelled"
                    self.save_job(spec)
                continue
            spec.status = "running"
            spec.stage = "claimed"
            spec.worker_id = worker_id
            spec.attempts += 1
            self.save_job(spec)
            return spec

    def complete(
        self,
        spec: DistributedJobSpec,
        *,
        summary: dict[str, Any],
        artifact_uris: dict[str, str],
    ) -> None:
        spec.status = "completed"
        spec.stage = "completed"
        spec.summary = dict(summary)
        spec.artifact_uris = dict(artifact_uris)
        spec.error = None
        self.save_job(spec)

    def fail(self, spec: DistributedJobSpec, error_msg: str, *, retryable: bool = True) -> str:
        spec.error = error_msg
        if retryable and spec.attempts <= spec.max_retries and not self.is_cancelled(spec.job_id):
            spec.status = "queued"
            spec.stage = f"retrying_{spec.attempts}"
            self.save_job(spec)
            self.client.rpush(self.pending_list, spec.job_id)
            return "requeued"
        spec.status = "dead_letter" if spec.attempts > spec.max_retries else "failed"
        spec.stage = spec.status
        self.save_job(spec)
        if spec.status == "dead_letter":
            self.client.rpush(self.dlq_list, spec.job_id)
        return spec.status

    def queue_depths(self) -> dict[str, int]:
        return {
            "pending": int(self.client.llen(self.pending_list)),
            "dead_letter": int(self.client.llen(self.dlq_list)),
        }


class ArtifactStore(Protocol):
    """Pluggable storage interface for multi-node job inputs and 3D artifacts."""

    def upload_file(self, local_path: Path, remote_key: str) -> str: ...
    def download_file(self, uri_or_key: str, local_path: Path) -> Path: ...
    def presign_get(self, uri_or_key: str, expires_seconds: int = 3600) -> str: ...


class LocalArtifactStore:
    """Filesystem-backed artifact store (shared NFS/Docker volume or local dev)."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def upload_file(self, local_path: Path, remote_key: str) -> str:
        dst = (self.root_dir / remote_key.lstrip("/")).resolve()
        root = self.root_dir.resolve()
        if not str(dst).startswith(str(root)):
            raise ValueError(f"Unsafe artifact key rejected: {remote_key}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if Path(local_path).resolve() != dst:
            shutil.copy2(local_path, dst)
        return str(dst)

    def download_file(self, uri_or_key: str, local_path: Path) -> Path:
        src = Path(uri_or_key)
        if not src.is_absolute():
            src = self.root_dir / uri_or_key.lstrip("/")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != local_path.resolve():
            shutil.copy2(src, local_path)
        return local_path

    def presign_get(self, uri_or_key: str, expires_seconds: int = 3600) -> str:  # noqa: ARG002
        return f"file://{uri_or_key}"


class S3ArtifactStore:
    """AWS S3 / MinIO-compatible object store adapter (requires optional ``boto3``)."""

    def __init__(
        self,
        bucket: str,
        *,
        endpoint_url: str | None = None,
        region_name: str | None = None,
        prefix: str = "spatial-imc",
        client: Any | None = None,
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        if client is not None:
            self._s3 = client
        else:
            try:
                import boto3  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "boto3 is required for S3/MinIO storage. Install via: pip install -e '.[distributed]'"
                ) from exc
            self._s3 = boto3.client("s3", endpoint_url=endpoint_url, region_name=region_name)

    def _key(self, remote_key: str) -> str:
        clean = remote_key.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def upload_file(self, local_path: Path, remote_key: str) -> str:
        key = self._key(remote_key)
        self._s3.upload_file(str(local_path), self.bucket, key)
        return f"s3://{self.bucket}/{key}"

    def download_file(self, uri_or_key: str, local_path: Path) -> Path:
        prefix = f"s3://{self.bucket}/"
        key = uri_or_key[len(prefix) :] if uri_or_key.startswith(prefix) else self._key(uri_or_key)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self._s3.download_file(self.bucket, key, str(local_path))
        return local_path

    def presign_get(self, uri_or_key: str, expires_seconds: int = 3600) -> str:
        prefix = f"s3://{self.bucket}/"
        key = uri_or_key[len(prefix) :] if uri_or_key.startswith(prefix) else self._key(uri_or_key)
        return str(
            self._s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": key},
                ExpiresIn=int(expires_seconds),
            )
        )


def build_artifact_store_from_env(local_root: Path) -> ArtifactStore:
    """Create ``S3ArtifactStore`` when ``SPATIAL_IMC_S3_BUCKET`` is set, else ``LocalArtifactStore``."""
    bucket = os.environ.get("SPATIAL_IMC_S3_BUCKET", "").strip()
    if bucket:
        return S3ArtifactStore(
            bucket=bucket,
            endpoint_url=os.environ.get("SPATIAL_IMC_S3_ENDPOINT_URL") or None,
            region_name=os.environ.get("SPATIAL_IMC_S3_REGION") or None,
        )
    return LocalArtifactStore(local_root)


def process_one_distributed_job(
    queue: RedisJobQueue,
    store: ArtifactStore,
    *,
    worker_id: str,
    runner: Callable[[DistributedJobSpec, Callable[[str], None]], tuple[dict[str, Any], dict[str, Path]]],
) -> bool:
    """Claim and process a single queued job. Returns True if a job was handled."""
    spec = queue.claim_next(worker_id)
    if spec is None:
        return False

    def _stage(stage_name: str) -> None:
        spec.stage = stage_name
        queue.save_job(spec)

    try:
        summary, local_artifacts = runner(spec, _stage)
        uris: dict[str, str] = {}
        for art_key, local_p in local_artifacts.items():
            if local_p and Path(local_p).is_file():
                uris[art_key] = store.upload_file(Path(local_p), f"jobs/{spec.job_id}/{Path(local_p).name}")
        queue.complete(spec, summary=summary, artifact_uris=uris)
    except ValueError as exc:
        queue.fail(spec, f"{type(exc).__name__}: {exc}", retryable=False)
    except Exception as exc:
        queue.fail(spec, f"{type(exc).__name__}: {exc}", retryable=True)
    return True


def run_gpu_worker_loop(
    redis_url: str,
    *,
    work_root: Path,
    worker_id: str | None = None,
    poll_interval: float = 1.0,
    max_jobs: int | None = None,
) -> int:
    """Standalone GPU worker daemon consuming jobs from Redis and uploading results."""
    import socket
    import tempfile
    import zipfile

    from spatial_imc.foundation.orchestrator import OrchestratorConfig, run_end_to_end_routed_hybrid

    wid = worker_id or f"{socket.gethostname()}-{os.getpid()}"
    queue = RedisJobQueue.from_url(redis_url)
    store = build_artifact_store_from_env(work_root)

    def _runner(spec: DistributedJobSpec, stage_cb: Callable[[str], None]) -> tuple[dict[str, Any], dict[str, Path]]:
        with tempfile.TemporaryDirectory(prefix=f"imc_w_{spec.job_id}_") as tmp:
            tmp_p = Path(tmp)
            zip_in = store.download_file(spec.images_uri, tmp_p / "input.zip")
            img_dir = tmp_p / "images"
            img_dir.mkdir()
            with zipfile.ZipFile(zip_in, "r") as zf:
                root = img_dir.resolve()
                for info in zf.infolist():
                    target = (root / info.filename).resolve()
                    if not str(target).startswith(str(root)):
                        raise ValueError(f"Unsafe ZIP member: {info.filename}")
                zf.extractall(root)

            out_dir = tmp_p / "out"
            cfg = OrchestratorConfig(
                method="routed_hybrid" if spec.method == "routed_hybrid" else "graph_da3",
                min_score=spec.min_score,
                edge_threshold=0.45,
                enable_sparse_ba=(spec.method == "routed_hybrid"),
                enable_sim3_overlap=True,
                normal_mode="surface",
                rescale_intrinsics_to_source=True,
                binary_ply=True,
                export_3dgs=True,
            )
            res = run_end_to_end_routed_hybrid(spec.job_id, img_dir, out_dir, cfg=cfg, stage_callback=stage_cb)
            artifacts: dict[str, Path] = {}
            if res.bundle_zip_path and Path(res.bundle_zip_path).is_file():
                artifacts["bundle_zip"] = Path(res.bundle_zip_path)
            fused = res.diagnostics.get("fused_ply_path")
            if fused and Path(str(fused)).is_file():
                artifacts["fused_ply"] = Path(str(fused))
            summary = {
                "num_clusters": res.benchmark.num_clusters,
                "total_points3d": res.benchmark.total_points3d,
                "frontend_mode": res.frontend_mode,
                "diagnostics": res.diagnostics,
            }
            return summary, artifacts

    handled = 0
    while max_jobs is None or handled < max_jobs:
        did_work = process_one_distributed_job(queue, store, worker_id=wid, runner=_runner)
        if did_work:
            handled += 1
        else:
            time.sleep(max(0.1, poll_interval))
    return handled
