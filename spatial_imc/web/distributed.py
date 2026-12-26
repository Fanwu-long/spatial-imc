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
import random
import shutil
import threading
import time
from typing import Any, Protocol
from collections.abc import Callable


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class DistributedJobSpec:
    """Serialized job specification transferred over Redis between API and GPU workers."""

    job_id: str
    method: str
    min_score: float
    images_uri: str
    fold_guard: bool = False
    fold_repair: str = "crosscut"
    prune_mode: str = "clique_guard"
    foundation_backend: str = "da3"
    status: str = "queued"  # queued | running | completed | failed | cancelled | dead_letter
    stage: str = "queued"
    created_at_utc: str = field(default_factory=_utc_now)
    updated_at_utc: str = field(default_factory=_utc_now)
    last_heartbeat_utc: str | None = None
    idempotency_key: str | None = None
    attempts: int = 0
    max_retries: int = 2
    next_retry_at_unix: float | None = None
    worker_id: str | None = None
    artifact_uris: dict[str, str] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> DistributedJobSpec:
        data = json.loads(raw)
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})


class RedisLike(Protocol):
    """Minimal subset of ``redis.Redis`` commands used by ``RedisJobQueue`` (at-least-once + lease)."""

    def hset(self, name: str, key: str, value: str) -> Any: ...
    def hget(self, name: str, key: str) -> str | bytes | None: ...
    def hgetall(self, name: str) -> dict[Any, Any]: ...
    def hdel(self, name: str, key: str) -> Any: ...
    def rpush(self, name: str, value: str) -> Any: ...
    def lpop(self, name: str) -> str | bytes | None: ...
    def rpoplpush(self, src: str, dst: str) -> str | bytes | None: ...
    def lrange(self, name: str, start: int, end: int) -> list[Any]: ...
    def lrem(self, name: str, count: int, value: str) -> Any: ...
    def llen(self, name: str) -> int: ...
    def set(self, name: str, value: str, ex: int | None = None) -> Any: ...
    def exists(self, name: str) -> int: ...
    def delete(self, name: str) -> int: ...
    def zadd(self, name: str, mapping: dict[str, float]) -> Any: ...
    def zrangebyscore(self, name: str, min: float, max: float) -> list[Any]: ...
    def zrem(self, name: str, *values: str) -> Any: ...
    def zcard(self, name: str) -> int: ...


class InMemoryRedisLike:
    """Thread-safe in-memory Redis substitute (with TTL leases & sorted sets) for CI & chaos tests."""

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        self._lock = threading.Lock()
        self._clock = clock or time.time
        self._hashes: dict[str, dict[str, str]] = {}
        self._lists: dict[str, deque[str]] = {}
        self._kv: dict[str, tuple[str, float | None]] = {}
        self._zsets: dict[str, dict[str, float]] = {}

    def _purge_expired_locked(self, name: str) -> None:
        entry = self._kv.get(name)
        if entry is not None and entry[1] is not None and self._clock() >= entry[1]:
            self._kv.pop(name, None)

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

    def rpoplpush(self, src: str, dst: str) -> str | None:
        with self._lock:
            sq = self._lists.get(src)
            if not sq:
                return None
            val = sq.pop()
            self._lists.setdefault(dst, deque()).appendleft(val)
            return val

    def lrange(self, name: str, start: int, end: int) -> list[str]:
        with self._lock:
            items = list(self._lists.get(name, ()))
            if end == -1:
                return items[start:]
            return items[start : end + 1]

    def lrem(self, name: str, count: int, value: str) -> int:
        with self._lock:
            q = self._lists.get(name)
            if not q:
                return 0
            target = str(value)
            removed = 0
            out: deque[str] = deque()
            for item in q:
                if item == target and (count == 0 or removed < abs(count)):
                    removed += 1
                else:
                    out.append(item)
            self._lists[name] = out
            return removed

    def llen(self, name: str) -> int:
        with self._lock:
            return len(self._lists.get(name, ()))

    def set(self, name: str, value: str, ex: int | None = None) -> bool:
        with self._lock:
            exp = (self._clock() + float(ex)) if ex is not None else None
            self._kv[name] = (str(value), exp)
            return True

    def exists(self, name: str) -> int:
        with self._lock:
            self._purge_expired_locked(name)
            return 1 if name in self._kv else 0

    def delete(self, name: str) -> int:
        with self._lock:
            return 1 if self._kv.pop(name, None) is not None else 0

    def zadd(self, name: str, mapping: dict[str, float]) -> int:
        with self._lock:
            zs = self._zsets.setdefault(name, {})
            added = 0
            for member, score in mapping.items():
                if str(member) not in zs:
                    added += 1
                zs[str(member)] = float(score)
            return added

    def zrangebyscore(self, name: str, min: float, max: float) -> list[str]:
        with self._lock:
            zs = self._zsets.get(name, {})
            hits = [(sc, m) for m, sc in zs.items() if float(min) <= sc <= float(max)]
            hits.sort(key=lambda x: (x[0], x[1]))
            return [m for _, m in hits]

    def zrem(self, name: str, *values: str) -> int:
        with self._lock:
            zs = self._zsets.get(name, {})
            removed = 0
            for v in values:
                if zs.pop(str(v), None) is not None:
                    removed += 1
            return removed

    def zcard(self, name: str) -> int:
        with self._lock:
            return len(self._zsets.get(name, {}))

    def incr(self, name: str) -> int:
        with self._lock:
            self._purge_expired_locked(name)
            cur, exp = self._kv.get(name, ("0", None))
            nxt = int(cur) + 1
            self._kv[name] = (str(nxt), exp)
            return nxt

    def expire(self, name: str, seconds: int) -> bool:
        with self._lock:
            self._purge_expired_locked(name)
            if name not in self._kv:
                return False
            val, _ = self._kv[name]
            self._kv[name] = (val, self._clock() + float(seconds))
            return True


def _decode(val: str | bytes | None) -> str | None:
    if val is None:
        return None
    return val.decode("utf-8") if isinstance(val, (bytes, bytearray)) else str(val)


class RedisJobQueue:
    """At-least-once distributed job queue with atomic RPOPLPUSH processing, TTL leases,
    exponential-backoff delayed retry ZSET, idempotency deduplication, and DLQ.
    """

    def __init__(
        self,
        client: RedisLike,
        *,
        namespace: str = "spatial_imc",
        max_queued: int = 64,
        lease_seconds: int = 300,
        retry_base_seconds: float = 2.0,
        retry_max_seconds: float = 60.0,
        jitter_ratio: float = 0.25,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.client = client
        self.ns = namespace
        self.max_queued = max_queued
        self.lease_seconds = max(1, int(lease_seconds))
        self.retry_base_seconds = float(retry_base_seconds)
        self.retry_max_seconds = float(retry_max_seconds)
        self.jitter_ratio = float(jitter_ratio)
        self._clock = clock or time.time
        self.jobs_hash = f"{namespace}:jobs"
        self.idempotency_hash = f"{namespace}:idempotency"
        self.pending_list = f"{namespace}:queue:pending"
        self.processing_list = f"{namespace}:queue:processing"
        self.retry_zset = f"{namespace}:queue:retry"
        self.dlq_list = f"{namespace}:queue:dlq"
        self.cancel_hash = f"{namespace}:cancelled"

    def _lease_key(self, job_id: str) -> str:
        return f"{self.ns}:lease:{job_id}"

    def _compute_backoff(self, attempt: int) -> float:
        raw = min(self.retry_max_seconds, self.retry_base_seconds * (2.0 ** max(0, attempt - 1)))
        if self.jitter_ratio <= 0.0:
            return raw
        return raw * (1.0 + random.uniform(0.0, self.jitter_ratio))

    @classmethod
    def from_url(
        cls,
        redis_url: str,
        *,
        namespace: str = "spatial_imc",
        max_queued: int = 64,
        lease_seconds: int = 300,
    ) -> RedisJobQueue:
        try:
            import redis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "redis package is required for distributed mode. Install via: pip install -e '.[distributed]'"
            ) from exc
        client = redis.Redis.from_url(redis_url, decode_responses=True)
        return cls(client, namespace=namespace, max_queued=max_queued, lease_seconds=lease_seconds)

    def enqueue(self, spec: DistributedJobSpec) -> DistributedJobSpec:
        if spec.idempotency_key:
            existing_id = _decode(self.client.hget(self.idempotency_hash, spec.idempotency_key))
            if existing_id:
                existing = self.get_job(existing_id)
                if existing is not None:
                    return existing
        inflight = int(self.client.llen(self.pending_list)) + int(self.client.zcard(self.retry_zset))
        if inflight >= self.max_queued:
            raise RuntimeError(f"Distributed queue full (max_queued={self.max_queued})")
        spec.status = "queued"
        spec.stage = "queued"
        spec.next_retry_at_unix = None
        spec.updated_at_utc = _utc_now()
        self.client.hset(self.jobs_hash, spec.job_id, spec.to_json())
        if spec.idempotency_key:
            self.client.hset(self.idempotency_hash, spec.idempotency_key, spec.job_id)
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

    def promote_due_retries(self) -> int:
        """Move jobs whose exponential-backoff retry timestamp has arrived back to pending."""
        now_ts = self._clock()
        due = [_decode(m) for m in self.client.zrangebyscore(self.retry_zset, 0.0, now_ts)]
        promoted = 0
        for jid in due:
            if not jid:
                continue
            if self.client.zrem(self.retry_zset, jid):
                spec = self.get_job(jid)
                if spec is None or self.is_cancelled(jid) or spec.status == "cancelled":
                    continue
                spec.status = "queued"
                spec.stage = f"retry_queued_{spec.attempts}"
                spec.next_retry_at_unix = None
                self.save_job(spec)
                self.client.rpush(self.pending_list, jid)
                promoted += 1
        return promoted

    def renew_lease(self, job_id: str, worker_id: str) -> None:
        """Extend the visibility-timeout lease key on stage heartbeats."""
        self.client.set(self._lease_key(job_id), worker_id, ex=self.lease_seconds)

    def reap_expired_leases(self) -> dict[str, list[str]]:
        """Detect crashed/hung workers whose lease TTL expired and requeue (backoff) or DLQ them."""
        report: dict[str, list[str]] = {"requeued": [], "dead_letter": [], "cleaned": []}
        for raw_jid in self.client.lrange(self.processing_list, 0, -1):
            jid = _decode(raw_jid)
            if not jid:
                continue
            if int(self.client.exists(self._lease_key(jid))):
                continue
            self.client.lrem(self.processing_list, 1, jid)
            spec = self.get_job(jid)
            if spec is None or self.is_cancelled(jid) or spec.status in ("completed", "cancelled", "dead_letter", "failed"):
                report["cleaned"].append(jid)
                continue
            outcome = self.fail(
                spec,
                f"Worker lease expired (worker={spec.worker_id}, timeout={self.lease_seconds}s)",
                retryable=True,
                immediate=False,
            )
            if outcome == "requeued":
                report["requeued"].append(jid)
            else:
                report["dead_letter"].append(jid)
        return report

    def claim_next(self, worker_id: str) -> DistributedJobSpec | None:
        """Atomically move a job from pending -> processing and acquire a TTL visibility lease."""
        self.promote_due_retries()
        while True:
            jid = _decode(self.client.rpoplpush(self.pending_list, self.processing_list))
            if jid is None:
                return None
            spec = self.get_job(jid)
            if spec is None or self.is_cancelled(jid) or spec.status == "cancelled":
                self.client.lrem(self.processing_list, 1, jid)
                self.client.delete(self._lease_key(jid))
                if spec is not None and spec.status != "cancelled":
                    spec.status = "cancelled"
                    spec.stage = "cancelled"
                    self.save_job(spec)
                continue
            self.client.set(self._lease_key(jid), worker_id, ex=self.lease_seconds)
            spec.status = "running"
            spec.stage = "claimed"
            spec.worker_id = worker_id
            spec.last_heartbeat_utc = _utc_now()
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
        self.client.lrem(self.processing_list, 1, spec.job_id)
        self.client.delete(self._lease_key(spec.job_id))
        spec.status = "completed"
        spec.stage = "completed"
        spec.last_heartbeat_utc = _utc_now()
        spec.next_retry_at_unix = None
        spec.summary = dict(summary)
        spec.artifact_uris = dict(artifact_uris)
        spec.error = None
        self.save_job(spec)

    def fail(
        self,
        spec: DistributedJobSpec,
        error_msg: str,
        *,
        retryable: bool = True,
        immediate: bool = False,
    ) -> str:
        self.client.lrem(self.processing_list, 1, spec.job_id)
        self.client.delete(self._lease_key(spec.job_id))
        spec.error = error_msg
        if retryable and spec.attempts <= spec.max_retries and not self.is_cancelled(spec.job_id):
            if immediate:
                spec.status = "queued"
                spec.stage = f"retrying_{spec.attempts}"
                spec.next_retry_at_unix = None
                self.save_job(spec)
                self.client.rpush(self.pending_list, spec.job_id)
            else:
                delay = self._compute_backoff(spec.attempts)
                ready_at = self._clock() + delay
                spec.status = "queued"
                spec.stage = f"retry_backoff_{spec.attempts}"
                spec.next_retry_at_unix = round(ready_at, 3)
                self.save_job(spec)
                self.client.zadd(self.retry_zset, {spec.job_id: ready_at})
            return "requeued"
        spec.status = "dead_letter" if spec.attempts > spec.max_retries else "failed"
        spec.stage = spec.status
        spec.next_retry_at_unix = None
        self.save_job(spec)
        if spec.status == "dead_letter":
            self.client.rpush(self.dlq_list, spec.job_id)
        return spec.status

    def queue_depths(self) -> dict[str, int]:
        return {
            "pending": int(self.client.llen(self.pending_list)),
            "processing": int(self.client.llen(self.processing_list)),
            "retrying": int(self.client.zcard(self.retry_zset)),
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
        if queue.is_cancelled(spec.job_id):
            raise RuntimeError(f"Job '{spec.job_id}' cancelled before stage '{stage_name}'")
        spec.stage = stage_name
        spec.last_heartbeat_utc = _utc_now()
        queue.renew_lease(spec.job_id, worker_id)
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
                    if not target.is_relative_to(root):
                        raise ValueError(f"Unsafe ZIP member: {info.filename}")
                zf.extractall(root)

            out_dir = tmp_p / "out"
            orch_method = (
                "routed_hybrid"
                if spec.method == "routed_hybrid"
                else ("partition_ff" if spec.method in ("partition_ff", "partition_only") else "graph_da3")
            )
            cfg = OrchestratorConfig(
                method=orch_method,
                foundation_backend=str(spec.foundation_backend or "da3"),
                min_score=spec.min_score,
                edge_threshold=0.45,
                enable_sparse_ba=(spec.method == "routed_hybrid"),
                enable_fold_guard=bool(spec.fold_guard),
                fold_repair=str(spec.fold_repair or "crosscut"),
                prune_mode=str(spec.prune_mode or "clique_guard"),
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
    last_reap = 0.0
    while max_jobs is None or handled < max_jobs:
        now = time.monotonic()
        if now - last_reap >= 15.0:
            queue.reap_expired_leases()
            last_reap = now
        did_work = process_one_distributed_job(queue, store, worker_id=wid, runner=_runner)
        if did_work:
            handled += 1
        else:
            time.sleep(max(0.1, poll_interval))
    return handled
