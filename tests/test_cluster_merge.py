"""Unit tests for spatial_imc.graph_ml.cluster_merge."""
from __future__ import annotations

import unittest

import numpy as np

from spatial_imc.graph_ml.cluster_merge import (
    ClusterPairSim3Evidence,
    merge_clusters_with_sim3,
    ransac_sim3_verify,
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


if __name__ == "__main__":
    unittest.main()
