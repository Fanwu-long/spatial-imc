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
            mgr.shutdown(wait=True)


class TestConnectivitySafePrunerAndBinaryPly(unittest.TestCase):
    def test_connectivity_safe_pruner_rescues_fragile_node_but_drops_doppelganger(self):
        from spatial_imc.graph_ml.edge_pruner import EdgeObservation, select_connectivity_safe_mask

        def _e(u: str, v: str) -> EdgeObservation:
            return EdgeObservation("lizard_pond", u, v, 100, 40, 0.5, 0.5, 0.8, 0.1, 0.3, 0.3, 0.6, 2, 1)

        edges = [
            _e("v0", "v1"),  # p=0.80 (kept directly)
            _e("v0", "v2"),  # p=0.35 (rescued to satisfy min_node_degree=2 for v0 & v2)
            _e("v2", "v3"),  # p=0.30 (rescued for v2 & v3)
            _e("v0", "dop"), # p=0.05 (must STAY DROPPED because p < min_rescue_prob=0.20)
        ]
        probs = np.array([0.80, 0.35, 0.30, 0.05], dtype=np.float64)
        mask = select_connectivity_safe_mask(
            edges, probs, threshold=0.45, min_node_degree=2, min_rescue_prob=0.20
        )
        self.assertTrue(bool(mask[0]))
        self.assertTrue(bool(mask[1]))
        self.assertTrue(bool(mask[2]))
        self.assertFalse(bool(mask[3]))

    def test_binary_ply_with_normals_is_valid_and_compact(self):
        from spatial_imc.reconstruction.ply_exporter import write_ascii_ply, write_binary_ply

        rng = np.random.default_rng(7)
        pts = rng.normal(size=(200, 3)).astype(np.float32)
        cols = rng.integers(0, 255, size=(200, 3), dtype=np.uint8)
        nrms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (200, 1))
        with tempfile.TemporaryDirectory() as tmp:
            p_ascii = Path(tmp) / "cloud_ascii.ply"
            p_bin = Path(tmp) / "cloud_bin.ply"
            write_ascii_ply(p_ascii, pts, cols)
            n = write_binary_ply(p_bin, pts, cols, normals=nrms)
            self.assertEqual(n, 200)
            raw = p_bin.read_bytes()
            self.assertIn(b"format binary_little_endian 1.0", raw)
            self.assertIn(b"property float nx", raw)
            header_end = raw.index(b"end_header\n") + len(b"end_header\n")
            # 6 float32 (24 bytes) + 3 uint8 (3 bytes) = 27 bytes per vertex
            self.assertEqual(len(raw) - header_end, 200 * 27)
            self.assertLess(p_bin.stat().st_size, p_ascii.stat().st_size)


if __name__ == "__main__":
    unittest.main()
