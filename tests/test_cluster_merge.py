"""Unit tests for spatial_imc.graph_ml.cluster_merge."""
from __future__ import annotations

import unittest

import numpy as np

from spatial_imc.graph_ml.cluster_merge import (
    ClusterPairSim3Evidence,
    align_submodels_sim3,
    compose_sim3,
    invert_sim3,
    merge_clusters_with_sim3,
    ransac_sim3_fit,
    ransac_sim3_verify,
    transform_w2c_pose_by_sim3,
)


class TestClusterMerge(unittest.TestCase):
    def test_ransac_sim3_recovers_exact_transform_with_outliers(self) -> None:
        rng = np.random.default_rng(7)
        src = rng.uniform(-5.0, 5.0, size=(60, 3))
        # Valid 90-degree rotation around Z + scale 2.3 + translation
        rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        trans = np.array([3.0, -2.0, 1.5])
        scale = 2.3
        dst = (scale * (rot @ src.T)).T + trans
        # Corrupt 15 correspondences as gross outliers
        dst[:15] += rng.uniform(-20.0, 20.0, size=(15, 3))

        n_inl, ratio, rmse_n, est_scale = ransac_sim3_verify(src, dst, rel_tol=0.05, max_iters=300, seed=42)
        self.assertGreaterEqual(n_inl, 44)
        self.assertGreaterEqual(ratio, 0.72)
        self.assertIsNotNone(est_scale)
        self.assertAlmostEqual(float(est_scale), scale, delta=0.05)
        self.assertIsNotNone(rmse_n)
        self.assertLess(float(rmse_n), 0.01)

    def test_ransac_sim3_rejects_random_correspondences(self) -> None:
        rng = np.random.default_rng(13)
        src = rng.uniform(-5.0, 5.0, size=(40, 3))
        dst = rng.uniform(-5.0, 5.0, size=(40, 3))
        n_inl, ratio, _, _ = ransac_sim3_verify(src, dst, rel_tol=0.05, max_iters=200, seed=42)
        self.assertLess(ratio, 0.35)
        self.assertLess(n_inl, 15)

    def test_union_find_merge_respects_thresholds(self) -> None:
        clusters = [["a", "b"], ["c", "d"], ["e", "f"], ["g", "h"]]
        evidences = [
            ClusterPairSim3Evidence(0, 1, 2, 50, 40, 0.80, 0.01, 1.0, True, 0, (("b", "c"),)),
            ClusterPairSim3Evidence(1, 2, 1, 30, 8, 0.27, 0.06, 1.4, False, 0, (("d", "e"),)),
            ClusterPairSim3Evidence(2, 3, 1, 12, 10, 0.83, 0.02, 1.1, False, 0, (("f", "g"),)),
        ]
        res = merge_clusters_with_sim3(clusters, evidences, min_inlier_ratio=0.50, min_inliers=20)
        self.assertEqual(res.n_clusters_before, 4)
        self.assertEqual(res.n_clusters_after, 3)
        self.assertEqual(res.merged_pairs, [(0, 1)])
        self.assertEqual(res.rescued_edges, {("b", "c")})
        self.assertEqual(res.merged_clusters[0], ["a", "b", "c", "d"])

    def test_sim3_pose_transform_and_submodel_forest(self) -> None:
        rng = np.random.default_rng(19)
        src = rng.uniform(-4.0, 4.0, size=(30, 3))
        rot_sim = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        trans_sim = np.array([2.5, -1.0, 0.7])
        scale = 1.8
        dst = (scale * (rot_sim @ src.T)).T + trans_sim
        n_inl, ratio, _, s_est, r_est, t_est = ransac_sim3_fit(src, dst, rel_tol=0.05, seed=42)
        self.assertEqual(n_inl, 30)
        self.assertAlmostEqual(ratio, 1.0, places=6)
        assert s_est is not None and r_est is not None and t_est is not None

        # Round-trip inverse & compose check
        inv = invert_sim3(s_est, r_est, t_est)
        s_id, r_id, t_id = compose_sim3((s_est, r_est, t_est), inv)
        self.assertAlmostEqual(s_id, 1.0, places=6)
        np.testing.assert_allclose(r_id, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(t_id, np.zeros(3), atol=1e-6)

        # World-to-camera pose equivariance: X_cam' == s * X_cam
        q_rand, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_rand) < 0:
            q_rand[:, 0] *= -1
        t_cam = rng.normal(size=3)
        r_new, t_new = transform_w2c_pose_by_sim3(q_rand, t_cam, s_est, r_est, t_est)
        x_world = np.array([1.2, -0.8, 3.1])
        x_prime = s_est * (r_est @ x_world) + t_est
        np.testing.assert_allclose(r_new @ x_prime + t_new, s_est * (q_rand @ x_world + t_cam), atol=1e-6)

        # Spanning forest roots at largest model (m0), chains m2 -> m1 -> m0
        edges = [
            ("m1", "m0", 25, s_est, r_est, t_est),
            ("m2", "m1", 15, s_est, r_est, t_est),
        ]
        tfs = align_submodels_sim3({"m0": 50, "m1": 20, "m2": 10}, edges)
        self.assertAlmostEqual(tfs["m0"][0], 1.0, places=6)
        self.assertAlmostEqual(tfs["m1"][0], scale, delta=1e-4)
        self.assertAlmostEqual(tfs["m2"][0], scale * scale, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
