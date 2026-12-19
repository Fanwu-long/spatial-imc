# ADR-0001: Dual-Mode Execution — SQLite WAL Standalone & At-Least-Once Lease Queue Distributed

- **Status**: Accepted (v3.8.1)
- **Date**: 2026-12-20

## Context

`spatial-imc` runs multi-minute GPU reconstruction jobs (COLMAP BA + Depth Anything 3). Early revisions used:
1. Standalone: `ThreadPoolExecutor(max_workers=1)` with a `set[str]` cancel flag checked only once at worker startup and no heartbeat/watchdog.
2. Distributed: Redis `lpop` (at-most-once semantics) with immediate `rpush` retries and no lease TTL or idempotency key.

Under worker OOM, `kill -9`, or stalled incremental BA, jobs could hang indefinitely in `running` or disappear permanently from Redis.

## Decision

1. **Standalone (`spatial_imc/web/job_manager.py`)**:
   - Keep **SQLite WAL** (`synchronous=NORMAL`, `busy_timeout=15000`) + single GPU worker lock to avoid multi-process VRAM OOM and external DB dependencies for single-node deployments.
   - Replace the startup-only cancel set with per-job `threading.Event` tokens checked at every stage boundary (`JobCancelled`), cleaning up job workspaces on cancel.
   - Persist `last_heartbeat_utc` on every stage transition and run a watchdog thread enforcing `stage_timeout_seconds`.
   - Evict `cancelled` alongside `completed`/`failed`, garbage-collect orphan `work_root` directories on startup, remove `__del__` I/O, and stream uploads to disk (`submit_files`).
2. **Distributed (`spatial_imc/web/distributed.py`)**:
   - Replace destructive `lpop` with atomic **`RPOPLPUSH pending -> processing`** paired with a per-job TTL lease key (`EX lease_seconds`), renewed on every stage heartbeat.
   - Add `reap_expired_leases()` to detect crashed workers and route expired jobs into an **exponential-backoff + jitter delayed retry ZSET** (or DLQ after `max_retries`).
   - Add `idempotency_key` deduplication so retried HTTP submissions never trigger duplicate GPU reconstructions.

## Consequences

- **Positive**: At-least-once recovery verified by deterministic chaos tests (`tests/test_distributed_lease_chaos.py`), zero orphaned disk bloat, bounded memory under concurrent uploads.
- **Trade-off**: Python worker threads still cannot forcibly preempt a hung C++ COLMAP BA call inside the same process; full preemption requires subprocess worker isolation (future ADR).
- **Security**: `docker-compose.yml` fails closed (`:?` required secrets, loopback binding, internal-only Redis/MinIO network), and `pyproject.toml` includes `distributed` inside `all`.
