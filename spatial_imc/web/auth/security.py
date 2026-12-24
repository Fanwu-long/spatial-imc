"""API key authentication, Redis/LRU rate limiting, and bounded upload reading."""
from __future__ import annotations

from collections import OrderedDict, deque
import logging
import os
import secrets
import threading
import time
from typing import Any

from fastapi import HTTPException, Request, UploadFile


async def read_upload_limited(
    upload: UploadFile,
    max_bytes: int,
    chunk_bytes: int = 1024 * 1024,
) -> bytes:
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


class AuthAndRateLimiter:
    """Stateless API-key guard + Redis-backed (with bounded LRU fallback) rate limiter."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        rate_limit_per_min: int | None = None,
        max_rate_limit_ips: int | None = None,
        distributed_queue: Any | None = None,
    ) -> None:
        self.api_key = (
            os.environ.get("SPATIAL_IMC_API_KEY", "").strip()
            if api_key is None
            else api_key.strip()
        )
        self.rate_limit_per_min = max(
            1,
            int(os.environ.get("SPATIAL_IMC_RATE_LIMIT_PER_MIN", "30"))
            if rate_limit_per_min is None
            else int(rate_limit_per_min),
        )
        self.max_rate_limit_ips = max(
            100,
            int(os.environ.get("SPATIAL_IMC_MAX_RATE_LIMIT_IPS", "10000"))
            if max_rate_limit_ips is None
            else int(max_rate_limit_ips),
        )
        self.distributed_queue = distributed_queue
        self._rate_lock = threading.Lock()
        self.rate_buckets: OrderedDict[str, deque[float]] = OrderedDict()

        if not self.api_key:
            logging.getLogger("spatial_imc.web").warning(
                "SPATIAL_IMC_API_KEY is unset; API authentication is disabled (bind to 127.0.0.1 for local dev only)."
            )

    def require_auth(self, request: Request) -> None:
        if not self.api_key:
            return
        header_key = request.headers.get("x-api-key", "").strip()
        auth_header = request.headers.get("authorization", "").strip()
        bearer_key = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        candidate = header_key or bearer_key
        if not candidate or not secrets.compare_digest(candidate, self.api_key):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    def check_rate_limit(self, request: Request) -> None:
        client_ip = request.client.host if request.client else "unknown"
        redis_cli = getattr(self.distributed_queue, "client", None)
        if redis_cli is not None and hasattr(redis_cli, "incr") and hasattr(redis_cli, "expire"):
            minute_bucket = int(time.time() // 60)
            rkey = f"spatial_imc:ratelimit:{client_ip}:{minute_bucket}"
            try:
                count = int(redis_cli.incr(rkey))
                if count == 1:
                    redis_cli.expire(rkey, 120)
                if count > self.rate_limit_per_min:
                    raise HTTPException(
                        status_code=429,
                        detail=f"Rate limit exceeded ({self.rate_limit_per_min} req/min)",
                    )
                return
            except HTTPException:
                raise
            except Exception:
                pass

        now = time.monotonic()
        cutoff = now - 60.0
        with self._rate_lock:
            q = self.rate_buckets.get(client_ip)
            if q is None:
                if len(self.rate_buckets) >= self.max_rate_limit_ips:
                    self.rate_buckets.popitem(last=False)
                q = deque()
                self.rate_buckets[client_ip] = q
            else:
                self.rate_buckets.move_to_end(client_ip)
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.rate_limit_per_min:
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded ({self.rate_limit_per_min} req/min)",
                )
            q.append(now)
