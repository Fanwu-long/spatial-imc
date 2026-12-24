"""Unit tests for FeedForwardBackend (DA3/Pi3/VGGT), Router v2 monotonicity, and OOD-safe pruner."""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from spatial_imc.foundation.backends import (
    DA3Backend,
    Pi3Backend,
    VGGTBackend,
    list_feedforward_backends,
)
from spatial_imc.foundation.router_v2 import (
    ClusterSignalsV2,
    RouterV2Policy,
    compute_pairwise_pose_disagreement_deg,
    scene_clustered_bootstrap_ci,
    select_cluster_candidate_v2,
)
from spatial_imc.graph_ml.edge_pruner import (
    EdgeObservation,
    MatchGraphEdgePruner,
    build_edge_feature_matrix,
    compute_graph_ood_stats,
)


def _rot_z(deg: float) -> np.ndarray:
    r = np.radians(deg)
    c, s = float(np.cos(r)), float(np.sin(r))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


class TestFeedForwardBackendsAndRouterV2(unittest.TestCase):
    def test_backend_registry_and_vggt_graceful_skip(self) -> None:
        backends = list_feedforward_backends()
        self.assertEqual(set(backends.keys()), {"DA3", "Pi3", "VGGT"})
        self.assertIsInstance(backends["DA3"], DA3Backend)
        self.assertIsInstance(backends["Pi3"], Pi3Backend)
        self.assertIsInstance(backends["VGGT"], VGGTBackend)

        vggt = VGGTBackend()
        if not vggt.is_available():
            self.assertIsNotNone(vggt.unavailable_reason())
            res = vggt.reconstruct_cluster([Path("a.jpg"), Path("b.jpg")], Path("."))
            self.assertEqual(res.status, "skipped")
            self.assertTrue(any(k in (res.error or "").lower() for k in ("vggt", "torch")))

    def test_pairwise_pose_disagreement_exact_angles(self) -> None:
        poses_a = {
            "i0": (np.eye(3), np.zeros(3)),
            "i1": (_rot_z(30.0), np.array([1.0, 0.0, 0.0])),
            "i2": (_rot_z(60.0), np.array([2.0, 0.0, 0.0])),
        }
        self.assertAlmostEqual(compute_pairwise_pose_disagreement_deg(poses_a, poses_a), 0.0, places=3)
        # Global frame rotation cancels out in relative rotations
        g = _rot_z(115.0)
        poses_rot = {k: (r @ g.T, t) for k, (r, t) in poses_a.items()}
        self.assertAlmostEqual(compute_pairwise_pose_disagreement_deg(poses_a, poses_rot), 0.0, places=3)
        # Flipping one view by 90 deg creates nonzero relative disagreement
        poses_bad = dict(poses_a)
        poses_bad["i1"] = (_rot_z(120.0), np.array([1.0, 0.0, 0.0]))
        err = compute_pairwise_pose_disagreement_deg(poses_a, poses_bad)
        self.assertIsNotNone(err)
        self.assertGreater(err, 45.0)

    def test_router_v2_monotonicity_and_fold_disqualification(self) -> None:
        avail = {"BA", "DA3", "Pi3", "Pi3+BA-refine"}
        pol = RouterV2Policy(
            prefer_ff_primary=True,
            ba_min_reg_ratio=0.60,
            ba_max_reproj_px=1.50,
            ff_max_cluster_size=64,
            cross_agree_max_deg=15.0,
        )
        # 1. Folded BA always disqualified -> picks Pi3+BA-refine when valid, else Pi3
        sig_fold = ClusterSignalsV2(
            cluster_size=40,
            ba_reg_ratio=0.95,
            ba_median_reproj_px=0.7,
            ba_fold_detected=True,
            pi3_refine_pts=400,
            pi3_refine_median_reproj_px=0.8,
            rot_pi3_ref_vs_pi3_deg=2.0,
        )
        self.assertEqual(select_cluster_candidate_v2(sig_fold, avail, pol), "Pi3+BA-refine")

        # 2. Large cluster (>64) with healthy unfolded BA falls back to BA
        sig_large_ba = ClusterSignalsV2(
            cluster_size=100,
            ba_reg_ratio=0.95,
            ba_median_reproj_px=0.7,
            ba_fold_detected=False,
            rot_ba_vs_pi3_deg=3.0,
        )
        self.assertEqual(select_cluster_candidate_v2(sig_large_ba, avail, pol), "BA")

        # 3. Moderate cluster (<=64) with consistent Pi3+BA picks Pi3 when refinement fails
        sig_ff = ClusterSignalsV2(
            cluster_size=28,
            ba_reg_ratio=0.95,
            ba_median_reproj_px=0.7,
            ba_fold_detected=False,
            rot_ba_vs_pi3_deg=2.0,
            pi3_refine_pts=10,
        )
        self.assertEqual(select_cluster_candidate_v2(sig_ff, avail, pol), "Pi3")

    def test_ood_safe_pruner_relaxes_and_skips_on_shifted_graphs(self) -> None:
        pruner = MatchGraphEdgePruner.load(Path(__file__).resolve().parents[1] / "models" / "edge_pruner_lodo.json")
        # Construct shifted ultra-clean sparse graph (low degree ~2, inlier ratio ~1.0, high inliers)
        edges = [
            EdgeObservation("ood_test", f"img_{i}", f"img_{i+1}", 200, 200, 0.9, 0.9, 0.95, 0.05, 0.6, 0.6, 0.8, 2)
            for i in range(10)
        ]
        stats = compute_graph_ood_stats(edges, num_images=11)
        self.assertGreaterEqual(stats["ood_shift_z"], 1.0)
        X = build_edge_feature_matrix(edges)
        mask, info = pruner.keep_mask_ood_safe(edges, X, num_images=11, z_relax=1.0, z_skip=1.2)
        self.assertEqual(info["ood_mode"], "skip_ood")
        self.assertEqual(int(mask.sum()), len(edges))

    def test_scene_clustered_bootstrap_ci(self) -> None:
        ci = scene_clustered_bootstrap_ci({"s1": [5.0], "s2": [10.0], "s3": [15.0]}, n_resamples=500, seed=42)
        self.assertAlmostEqual(ci["mean"], 10.0, places=3)
        self.assertLessEqual(ci["ci95_lo"], ci["mean"])
        self.assertGreaterEqual(ci["ci95_hi"], ci["mean"])
