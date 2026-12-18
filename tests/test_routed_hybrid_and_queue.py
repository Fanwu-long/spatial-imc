"""Contract tests for Routed Hybrid (Path A pose-conditioned + Path B unposed + CGRSB), CLI, and bounded JobManager."""
from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

from spatial_imc.cli import build_parser
from spatial_imc.foundation.da3_reconstructor import DA3Config, DA3ReconstructionResult
from spatial_imc.foundation.hybrid_pipeline import (
    GraphPartitionResult,
    RoutingPolicy,
    run_routed_hybrid_3d,
    should_route_pose_conditioned,
)
from spatial_imc.web.job_manager import ReconstructionJobManager


class TestRoutedHybridPipeline(unittest.TestCase):
    def _make_dummy_images(self, root: Path, names: list[str]) -> None:
        for n in names:
            (root / n).write_bytes(b"fake")

    def test_topology_router_decision_rule(self):
        pol = RoutingPolicy(min_registered_ratio=0.40, min_sparse_points3d=200)
        self.assertTrue(should_route_pose_conditioned(8, 10, 500, pol))
        self.assertFalse(should_route_pose_conditioned(2, 10, 500, pol))   # ratio < 0.40
        self.assertFalse(should_route_pose_conditioned(8, 10, 50, pol))    # sparse pts < 200

    def test_path_a_passes_input_extrinsics_and_preserves_ba_poses(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp) / "imgs"
            img_dir.mkdir()
            names = [f"v{i:02d}.png" for i in range(6)]
            self._make_dummy_images(img_dir, names)

            ba_poses = {
                n: (np.eye(3, dtype=np.float64), np.array([float(i), 0.0, 1.0]), np.eye(3, dtype=np.float64) * 500.0)
                for i, n in enumerate(names)
            }
            captured_calls: list[dict] = []

            def fake_recon(paths, out_dir, cfg=None, device=None, input_extrinsics=None, input_intrinsics=None):
                captured_calls.append({"n": len(paths), "ext": input_extrinsics, "ixt": input_intrinsics})
                return DA3ReconstructionResult(
                    model_id="mock-da3",
                    num_images=len(paths),
                    registered_images=len(paths),
                    num_points3d=60000,
                    raw_valid_points3d=420000,
                    elapsed_seconds=0.5,
                    mean_confidence=4.1,
                    poses_w2c={p.name: (np.eye(3), np.zeros(3)) for p in paths},
                )

            part = GraphPartitionResult(clusters=[names], outliers=[], kept_edges=10, dropped_edges=0, pruned_weak_bridges=0)
            bench, preds = run_routed_hybrid_3d(
                "mock_textured",
                img_dir,
                part,
                Path(tmp) / "out",
                ba_poses_by_image=ba_poses,
                ba_sparse_points=1200,
                cfg=DA3Config(model_id="mock-da3"),
                policy=RoutingPolicy(use_cgrsb=False),
                reconstruct_fn=fake_recon,
            )
            self.assertEqual(len(captured_calls), 1)
            self.assertIsNotNone(captured_calls[0]["ext"])
            self.assertEqual(captured_calls[0]["ext"].shape, (6, 4, 4))
            self.assertIsNotNone(captured_calls[0]["ixt"])
            self.assertEqual(bench.cluster_results[0]["route"], "ba_pose_conditioned_da3")
            self.assertEqual(bench.cluster_results[0]["raw_valid_points3d"], 420000)
            # Preserved BA pose translation for v03.png
            self.assertAlmostEqual(float(preds["v03.png"][2][0]), 3.0, places=5)

    def test_path_b_rescues_collapsed_cluster_without_extrinsics(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp) / "imgs"
            img_dir.mkdir()
            names = [f"s{i:02d}.png" for i in range(6)]
            self._make_dummy_images(img_dir, names)
            captured_calls: list[dict] = []

            def fake_recon(paths, out_dir, cfg=None, device=None, input_extrinsics=None, input_intrinsics=None):
                captured_calls.append({"ext": input_extrinsics})
                return DA3ReconstructionResult(
                    model_id="mock-da3",
                    num_images=len(paths),
                    registered_images=len(paths),
                    num_points3d=60000,
                    raw_valid_points3d=310000,
                    elapsed_seconds=0.8,
                    mean_confidence=3.2,
                    poses_w2c={p.name: (np.eye(3), np.array([0.0, 0.0, 2.0])) for p in paths},
                )

            part = GraphPartitionResult(clusters=[names], outliers=[], kept_edges=6, dropped_edges=0, pruned_weak_bridges=0)
            bench, preds = run_routed_hybrid_3d(
                "mock_stairs",
                img_dir,
                part,
                Path(tmp) / "out",
                ba_poses_by_image={},
                ba_sparse_points=0,
                policy=RoutingPolicy(use_cgrsb=False),
                reconstruct_fn=fake_recon,
            )
            self.assertIsNone(captured_calls[0]["ext"])
            self.assertEqual(bench.cluster_results[0]["route"], "unposed_da3_rescue")
            self.assertEqual(preds["s00.png"][0], "cluster_0")

    def test_cli_has_reconstruct_subcommand(self):
        parser = build_parser()
        args = parser.parse_args(["reconstruct", "demo_scene", "--method", "routed_hybrid", "--no-cgrsb"])
        self.assertEqual(args.command, "reconstruct")
        self.assertEqual(args.method, "routed_hybrid")
        self.assertFalse(args.use_cgrsb)


class TestHardenedJobManager(unittest.TestCase):
    def test_file_size_limit_and_bounded_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = ReconstructionJobManager(Path(tmp), max_queued=1, max_file_bytes=1024)
            # 1. File size cap rejected
            with self.assertRaises(ValueError):
                mgr.submit(
                    [("a.png", b"x" * 2048), ("b.png", b"x"), ("c.png", b"x")],
                    runner=lambda *a: {},
                )

            # 2. Bounded queue rejects overflow while worker is busy
            gate = threading.Event()

            def slow_runner(*_args):
                gate.wait(timeout=2.0)
                return {"registered_images": 3, "num_points3d": 100}

            j1 = mgr.submit([("a.png", b"1"), ("b.png", b"2"), ("c.png", b"3")], runner=slow_runner)
            time.sleep(0.05)
            with self.assertRaises(RuntimeError):
                mgr.submit([("a.png", b"1"), ("b.png", b"2"), ("c.png", b"3")], runner=slow_runner)
            gate.set()
            for _ in range(40):
                if mgr.get_job(j1.job_id).status == "completed":
                    break
                time.sleep(0.05)
            self.assertEqual(mgr.get_job(j1.job_id).status, "completed")


if __name__ == "__main__":
    unittest.main()
