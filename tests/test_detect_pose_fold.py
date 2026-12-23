"""Unit tests for the GT-free rotational fold detector (P0-A)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))


class TestDetectPoseFold(unittest.TestCase):
    def test_script_is_strictly_gt_free(self) -> None:
        src = (REPO / "scripts" / "detect_pose_fold.py").read_text(encoding="utf-8")
        # Must never read or reference train_labels.csv in executable code
        code_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("#", '"""', "``"))]
        joined = "\n".join(code_lines)
        self.assertNotIn("read_csv", joined)
        self.assertNotIn("labels_csv", joined)

    def test_synthetic_folded_graph_detected_with_full_recall(self) -> None:
        from detect_pose_fold import normalized_cut_fold_bipartition

        # Build two tight 12-node rigid clusters joined by weak noisy cross edges
        # whose BA-vs-E rotation disagreement jumps to ~175 deg.
        nodes = [f"img_{i:02d}.png" for i in range(24)]
        N = len(nodes)
        w_good = np.zeros((N, N), dtype=np.float64)
        ang_mat = np.full((N, N), -1.0, dtype=np.float64)
        c_cnt = np.zeros((N, N), dtype=np.float64)
        c_err = np.zeros((N, N), dtype=np.float64)

        for i in range(N):
            for j in range(i + 1, N):
                same = (i < 12 and j < 12) or (i >= 12 and j >= 12)
                if same:
                    w_good[i, j] = w_good[j, i] = 80.0
                    ang_mat[i, j] = ang_mat[j, i] = 1.5
                    c_cnt[i, j] = c_cnt[j, i] = 100.0
                    c_err[i, j] = c_err[j, i] = 60.0
                elif abs((i % 12) - (j % 12)) <= 1:
                    w_good[i, j] = w_good[j, i] = 15.0
                    ang_mat[i, j] = ang_mat[j, i] = 175.0
                    c_cnt[i, j] = c_cnt[j, i] = 20.0
                    c_err[i, j] = c_err[j, i] = 24.0

        res = normalized_cut_fold_bipartition(
            nodes, w_good, ang_mat, c_cnt, c_err, max_loop_residual_deg=178.0
        )
        self.assertTrue(res["fold_detected"])
        self.assertEqual(len(res["folded_images"]), 12)
        self.assertGreater(res["ang_gap_deg"], 150.0)
        self.assertGreater(res["reproj_err_ratio"], 1.5)
        expected_a = set(nodes[:12])
        expected_b = set(nodes[12:])
        got = set(res["folded_images"])
        self.assertIn(got, (expected_a, expected_b))

    def test_synthetic_clean_graph_not_flagged(self) -> None:
        from detect_pose_fold import normalized_cut_fold_bipartition

        nodes = [f"img_{i:02d}.png" for i in range(24)]
        N = len(nodes)
        w_good = np.full((N, N), 50.0, dtype=np.float64)
        np.fill_diagonal(w_good, 0.0)
        ang_mat = np.full((N, N), 2.0, dtype=np.float64)
        np.fill_diagonal(ang_mat, -1.0)
        c_cnt = np.full((N, N), 80.0, dtype=np.float64)
        c_err = np.full((N, N), 56.0, dtype=np.float64)
        res = normalized_cut_fold_bipartition(
            nodes, w_good, ang_mat, c_cnt, c_err, max_loop_residual_deg=15.0
        )
        self.assertFalse(res["fold_detected"])
        self.assertEqual(res["folded_images"], [])

    def test_rank_reconstruction_dirs_prefers_consistent_submodel(self) -> None:
        try:
            import pandas  # noqa: F401
        except Exception:
            self.skipTest("pandas unavailable")

        from spatial_imc.reconstruction.cluster_benchmark import rank_reconstruction_dirs

        class _FakeRec:
            def __init__(self, err: float) -> None:
                self._err = err

            def compute_mean_reprojection_error(self) -> float:
                return self._err

        recs = [
            (42, 6000, Path("0"), _FakeRec(1.25)),  # giant folded model
            (33, 4500, Path("1"), _FakeRec(0.68)),  # smaller consistent model
            (6, 50, Path("2"), _FakeRec(0.40)),     # tiny fragment (<10 views)
        ]
        # Default preserves historical largest-first ordering
        self.assertEqual([r[2].name for r in rank_reconstruction_dirs(recs)], ["0", "1", "2"])
        # Fold-aware mode prefers consistent model with >=10 views
        self.assertEqual(
            [r[2].name for r in rank_reconstruction_dirs(recs, prefer_consistency=True)],
            ["1", "2", "0"],
        )
        # Explicit GT-free fold predicate demotes folded giant models regardless of reproj error
        self.assertEqual(
            [
                r[2].name
                for r in rank_reconstruction_dirs(
                    recs,
                    prefer_consistency=True,
                    is_folded_fn=lambda p: p.name == "0",
                )
            ],
            ["1", "2", "0"],
        )


if __name__ == "__main__":
    unittest.main()
