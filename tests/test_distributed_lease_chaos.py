from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

from spatial_imc.governance.spec_gate import sha256_file, validate_spec
from spatial_imc.graph_ml.edge_pruner import EDGE_FEATURE_NAMES, MatchGraphEdgePruner
from spatial_imc.web.distributed import (
    DistributedJobSpec,
    InMemoryRedisLike,
    RedisJobQueue,
)
from spatial_imc.web.job_manager import ReconstructionJobManager


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class TestDistributedLeaseAndChaos(unittest.TestCase):
    def test_worker_crash_lease_expiry_requeues_with_backoff_then_completes(self) -> None:
        clock = _FakeClock()
        cli = InMemoryRedisLike(clock=clock)
        q = RedisJobQueue(
            cli,
            lease_seconds=30,
            retry_base_seconds=5.0,
            jitter_ratio=0.0,
            clock=clock,
        )
        q.enqueue(DistributedJobSpec(job_id="j1", method="routed_hybrid", min_score=0.45, images_uri="s3://b/in.zip"))
        spec1 = q.claim_next("worker-A")
        self.assertIsNotNone(spec1)
        assert spec1 is not None
        self.assertEqual(spec1.attempts, 1)
        self.assertEqual(q.queue_depths()["processing"], 1)

        # Simulate worker-A dying silently (no complete/fail call): lease expires after 31s
        clock.advance(31.0)
        reap = q.reap_expired_leases()
        self.assertEqual(reap["requeued"], ["j1"])
        self.assertEqual(q.queue_depths()["processing"], 0)
        self.assertEqual(q.queue_depths()["retrying"], 1)

        # Before exponential backoff expires (5s), worker-B must NOT claim it
        clock.advance(2.0)
        self.assertIsNone(q.claim_next("worker-B"))

        # After backoff expires, worker-B claims and completes
        clock.advance(4.0)
        spec2 = q.claim_next("worker-B")
        self.assertIsNotNone(spec2)
        assert spec2 is not None
        self.assertEqual(spec2.attempts, 2)
        self.assertEqual(spec2.worker_id, "worker-B")
        q.complete(spec2, summary={"ok": True}, artifact_uris={"ply": "s3://b/out.ply"})
        done = q.get_job("j1")
        assert done is not None
        self.assertEqual(done.status, "completed")
        self.assertEqual(q.queue_depths(), {"pending": 0, "processing": 0, "retrying": 0, "dead_letter": 0})

    def test_repeated_crashes_route_to_dlq(self) -> None:
        clock = _FakeClock()
        cli = InMemoryRedisLike(clock=clock)
        q = RedisJobQueue(
            cli,
            lease_seconds=10,
            retry_base_seconds=1.0,
            jitter_ratio=0.0,
            clock=clock,
        )
        q.enqueue(
            DistributedJobSpec(
                job_id="j_poison",
                method="routed_hybrid",
                min_score=0.45,
                images_uri="s3://b/poison.zip",
                max_retries=1,
            )
        )
        # Attempt 1 crashes -> retry ZSET
        self.assertIsNotNone(q.claim_next("w1"))
        clock.advance(11.0)
        self.assertEqual(q.reap_expired_leases()["requeued"], ["j_poison"])
        # Attempt 2 crashes -> exceeds max_retries=1 -> DLQ
        clock.advance(2.0)
        self.assertIsNotNone(q.claim_next("w2"))
        clock.advance(11.0)
        self.assertEqual(q.reap_expired_leases()["dead_letter"], ["j_poison"])
        self.assertEqual(q.queue_depths()["dead_letter"], 1)
        final = q.get_job("j_poison")
        assert final is not None
        self.assertEqual(final.status, "dead_letter")

    def test_idempotency_key_deduplicates_enqueue(self) -> None:
        cli = InMemoryRedisLike()
        q = RedisJobQueue(cli)
        s1 = q.enqueue(
            DistributedJobSpec(
                job_id="first",
                method="routed_hybrid",
                min_score=0.45,
                images_uri="s3://b/a.zip",
                idempotency_key="req-abc-123",
            )
        )
        s2 = q.enqueue(
            DistributedJobSpec(
                job_id="second",
                method="routed_hybrid",
                min_score=0.45,
                images_uri="s3://b/a.zip",
                idempotency_key="req-abc-123",
            )
        )
        self.assertEqual(s1.job_id, s2.job_id)
        self.assertEqual(q.queue_depths()["pending"], 1)


class TestJobManagerLifecycleHardening(unittest.TestCase):
    def test_running_job_cancel_aborts_at_stage_boundary_and_cleans_workdir(self) -> None:
        entered = threading.Event()
        proceed = threading.Event()

        def _runner(img_dir, out_dir, method, min_score, stage_cb):
            stage_cb("running_stage_1")
            entered.set()
            proceed.wait(timeout=3.0)
            stage_cb("running_stage_2")  # MUST raise JobCancelled!
            return {"registered_images": 3, "num_points3d": 100}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = ReconstructionJobManager(root, max_jobs_retained=2, watchdog_interval_seconds=0)
            try:
                job = mgr.submit([("a.png", b"x"), ("b.png", b"y"), ("c.png", b"z")], runner=_runner)
                self.assertTrue(entered.wait(timeout=3.0))
                res = mgr.cancel_or_delete_job(job.job_id)
                self.assertEqual(res, "cancelling")
                proceed.set()
                # Wait briefly for worker to reach stage 2 and cancel cleanly
                for _ in range(50):
                    cur = mgr.get_job(job.job_id)
                    if cur is not None and cur.status == "cancelled":
                        break
                    time.sleep(0.02)
                cur = mgr.get_job(job.job_id)
                assert cur is not None
                self.assertEqual(cur.status, "cancelled")
                self.assertFalse((root / job.job_id).exists())
            finally:
                mgr.shutdown(wait=True)

    def test_orphan_cleanup_cancelled_eviction_and_watchdog(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orphan = root / "dead_orphan_dir"
            orphan.mkdir()
            (orphan / "junk.bin").write_bytes(b"123")
            mgr = ReconstructionJobManager(root, max_jobs_retained=1, stage_timeout_seconds=10.0, watchdog_interval_seconds=0)
            try:
                # Startup GC removed orphan dir
                self.assertFalse(orphan.exists())

                # Watchdog marks stalled running job failed
                j = mgr.submit([("a.png", b"1"), ("b.png", b"2"), ("c.png", b"3")], runner=lambda *_: {"registered_images": 0})
                with mgr._lock:
                    j.status = "running"
                    j.stage = "colmap_ba"
                    j.last_heartbeat_utc = (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat()
                timed_out = mgr.check_stalled_jobs()
                self.assertEqual(timed_out, [j.job_id])
                self.assertEqual(j.status, "failed")
                self.assertIn("colmap_ba", j.error or "")

                # Cancelled jobs MUST be evicted when exceeding max_jobs_retained
                with mgr._lock:
                    j.status = "cancelled"
                    j.created_at_utc = "2020-01-01T00:00:00+00:00"
                    mgr._persist_job_locked(j)
                j2 = mgr.submit([("a.png", b"1"), ("b.png", b"2"), ("c.png", b"3")], runner=lambda *_: {"registered_images": 0})
                self.assertIsNone(mgr.get_job(j.job_id))
                self.assertIsNotNone(mgr.get_job(j2.job_id))
            finally:
                mgr.shutdown(wait=True)


class TestFeatureContractAndContentSpecGate(unittest.TestCase):
    def test_edge_pruner_rejects_zeroed_active_feature(self) -> None:
        pruner = MatchGraphEdgePruner()
        n_f = len(EDGE_FEATURE_NAMES)
        pruner.mean = np.full(n_f, 2.0, dtype=np.float64)
        pruner.scale = np.ones(n_f, dtype=np.float64)
        pruner.coef = np.zeros(n_f, dtype=np.float64)
        pruner.coef[0] = 0.85  # log_inliers active!
        pruner.intercept = 0.0
        bad_x = np.zeros((6, n_f), dtype=np.float64)
        with self.assertRaises(ValueError):
            pruner.predict_proba(bad_x)

    def test_spec_gate_verifies_sha256_metric_sources_and_structured_rule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = root / "bench.json"
            bench.write_text(json.dumps({"macro": 47.5}), encoding="utf-8")
            good_hash = sha256_file(bench)
            spec = {
                "id": "E_test",
                "date": "2026-12-20",
                "status": "completed",
                "decision": "accepted",
                "hypothesis": "Candidate beats baseline cleanly.",
                "single_change": "Toggle candidate.",
                "invariants": ["Fixed seed"],
                "split": "val",
                "acceptance_gate": {"metric": "macro", "op": ">", "value": 45.0},
                "metrics": {"macro": 47.5},
                "metric_sources": {"macro": "bench.json#/macro"},
                "artifacts": ["bench.json"],
                "artifact_sha256": {"bench.json": good_hash},
            }
            self.assertEqual(validate_spec(spec, root), [])

            # Tamper artifact -> SHA-256 mismatch caught!
            bench.write_text(json.dumps({"macro": 10.0}), encoding="utf-8")
            errs = validate_spec(spec, root)
            self.assertTrue(any("artifact_sha256 mismatch" in e for e in errs))
            self.assertTrue(any("metric mismatch" in e for e in errs))

            # Violated structured acceptance_gate with decision=accepted -> caught!
            spec["metrics"]["macro"] = 10.0
            spec["artifact_sha256"]["bench.json"] = sha256_file(bench)
            errs2 = validate_spec(spec, root)
            self.assertTrue(any("violates structured acceptance_gate" in e for e in errs2))


if __name__ == "__main__":
    unittest.main()
