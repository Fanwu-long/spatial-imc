"""Unit tests for v3.0 2026 Feed-Forward 3D Foundation & Graph-Partitioning modules."""
from __future__ import annotations

import unittest
import numpy as np

from pathlib import Path
from spatial_imc.foundation.cgrsb import (
    confidence_guided_spectral_bisect,
    fiedler_normalized_cut_bisect,
)
from spatial_imc.foundation.da3_reconstructor import (
    DA3ReconstructionResult,
    unproject_depth_to_world_points,
)
from spatial_imc.foundation.hybrid_pipeline import partition_match_graph_to_clusters


class TestDepthUnprojection(unittest.TestCase):
    def test_exact_world_point_recovery_with_rotation_and_translation(self) -> None:
        # 2 views observing a known 3D plane z_world = 4.0
        # View 0: identity extrinsics; View 1: 90-deg yaw rotation + translation
        h, w = 4, 4
        fx, fy, cx, cy = 10.0, 10.0, 1.5, 1.5
        k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        r0 = np.eye(3, dtype=np.float64)
        t0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        # 90-deg rotation around Y axis
        r1 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
        t1 = np.array([1.0, -2.0, 3.0], dtype=np.float64)

        ext0 = np.hstack([r0, t0[:, None]])
        ext1 = np.hstack([r1, t1[:, None]])

        # Pick a single known pixel (u=2, v=1) with depth=5.0 in view 1
        d0 = np.full((h, w), 2.0, dtype=np.float64)
        d1 = np.full((h, w), 5.0, dtype=np.float64)
        conf0 = np.zeros((h, w), dtype=np.float64)
        conf1 = np.zeros((h, w), dtype=np.float64)
        conf1[1, 2] = 10.0  # only this pixel survives percentile=95

        imgs = np.full((2, h, w, 3), 123, dtype=np.uint8)
        imgs[1, 1, 2] = [255, 64, 32]

        pts, cols = unproject_depth_to_world_points(
            depths=np.stack([d0, d1], axis=0),
            intrinsics=np.stack([k, k], axis=0),
            extrinsics_w2c=np.stack([ext0, ext1], axis=0),
            images_rgb=imgs,
            conf=np.stack([conf0, conf1], axis=0),
            conf_thresh_percentile=99.0,
            max_points=100,
        )
        self.assertEqual(pts.shape, (1, 3))
        self.assertEqual(cols.tolist(), [[255, 64, 32]])

        # Verify forward projection back into view 1 matches (u=2, v=1, z=5)
        p_cam_recovered = r1 @ pts[0] + t1
        self.assertAlmostEqual(p_cam_recovered[2], 5.0, places=6)
        u_rec = fx * p_cam_recovered[0] / p_cam_recovered[2] + cx
        v_rec = fy * p_cam_recovered[1] / p_cam_recovered[2] + cy
        self.assertAlmostEqual(u_rec, 2.0, places=6)
        self.assertAlmostEqual(v_rec, 1.0, places=6)


class TestGraphPartitioning(unittest.TestCase):
    def test_weak_bridge_pruning_splits_doppelganger_scenes(self) -> None:
        scene_a = [f"a_{i}.jpg" for i in range(4)]
        scene_b = [f"b_{i}.jpg" for i in range(4)]
        outliers = ["noise_0.jpg", "noise_1.jpg"]
        images = scene_a + scene_b + outliers

        edges: list[tuple[str, str]] = []
        scores: list[float] = []
        # Dense cliques inside Scene A and Scene B
        for grp in (scene_a, scene_b):
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    edges.append((grp[i], grp[j]))
                    scores.append(0.95)
        # Single weak cross-scene doppelganger bridge
        edges.append(("a_0.jpg", "b_0.jpg"))
        scores.append(0.58)
        # Low-confidence noise edge below threshold
        edges.append(("noise_0.jpg", "a_1.jpg"))
        scores.append(0.20)

        # Without weak-bridge cutting -> merged into 1 cluster of 8
        merged = partition_match_graph_to_clusters(
            images, edges, scores, score_threshold=0.50, prune_weak_bridges=False
        )
        self.assertEqual([len(c) for c in merged.clusters], [8])
        self.assertEqual(merged.outliers, outliers)

        # With weak-bridge cutting -> cleanly separated into [4, 4] + 2 outliers
        split = partition_match_graph_to_clusters(
            images,
            edges,
            scores,
            score_threshold=0.50,
            prune_weak_bridges=True,
            weak_bridge_threshold=0.78,
        )
        self.assertEqual(split.pruned_weak_bridges, 1)
        self.assertEqual([len(c) for c in split.clusters], [4, 4])
        self.assertEqual(split.outliers, outliers)


class TestCGRSBAlgorithm(unittest.TestCase):
    def test_fiedler_bisect_and_confidence_gate_accept_and_reject(self) -> None:
        # Build 2 cliques (5 nodes each) connected by a weak cross-scene edge
        names = [f"a_{i}.png" for i in range(5)] + [f"b_{i}.png" for i in range(5)]
        aff = np.zeros((10, 10), dtype=np.float64)
        aff[:5, :5] = 1.0
        aff[5:, 5:] = 1.0
        aff[0, 5] = aff[5, 0] = 0.05
        np.fill_diagonal(aff, 0.0)

        left, right, ncut = fiedler_normalized_cut_bisect(names, aff, min_side=4)
        self.assertEqual({tuple(left), tuple(right)}, {tuple(names[:5]), tuple(names[5:])})
        self.assertLess(ncut, 0.1)

        # Mock DA3 reconstructor: mixed cluster -> conf=1.2; pure sub-clusters -> conf=4.0
        def mock_accept(paths, _out):
            pure = all(p.name.startswith("a_") for p in paths) or all(p.name.startswith("b_") for p in paths)
            return DA3ReconstructionResult("mock", len(paths), len(paths), 100, 0.01, mean_confidence=4.0 if pure else 1.2)

        clusters = confidence_guided_spectral_bisect(
            Path("."), names, aff, Path("."), min_side=4, conf_trigger=2.5, min_conf_gain_ratio=1.15, reconstructor=mock_accept
        )
        self.assertEqual(len(clusters), 2)
        self.assertEqual({tuple(c.image_names) for c in clusters}, {tuple(names[:5]), tuple(names[5:])})

        # Mock homogeneous scene where splitting does NOT improve confidence -> must REJECT split
        def mock_reject(paths, _out):
            return DA3ReconstructionResult("mock", len(paths), len(paths), 100, 0.01, mean_confidence=1.5)

        kept = confidence_guided_spectral_bisect(
            Path("."), names, aff, Path("."), min_side=4, conf_trigger=2.5, min_conf_gain_ratio=1.15, reconstructor=mock_reject
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(kept[0].image_names), 10)


if __name__ == "__main__":
    unittest.main()
