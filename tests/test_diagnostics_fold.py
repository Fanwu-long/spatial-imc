"""Synthetic 3D geometric unit tests for ``spatial_imc.diagnostics.fold``.

Directly verifies:
  1. Two rigid camera halves folded by 180 deg -> detector triggers (True) with exact bipartition.
  2. Identical two rigid camera halves at 0 deg (unfolded) -> detector does NOT trigger (False).
  3. GT-free BA-statistics collapse criterion across registration ratio, largest-model share,
     and sparse 3D point count (including healthy balanced 4-scene non-trigger check).
  4. Exact two-sided binomial sign test math and CLI ``--fold-guard`` flag plumbing.
"""
from __future__ import annotations

import unittest

import numpy as np

from spatial_imc.cli import build_parser
from spatial_imc.diagnostics.fold import (
    DEFAULT_COLLAPSE_CRITERION,
    DEFAULT_FOLD_CONSTANTS,
    enumerate_rotation_loops,
    evaluate_dataset_ba_collapse,
    exact_sign_test_two_sided,
    normalized_cut_fold_bipartition,
    rot_angle_deg,
)


def _rot_y(deg: float) -> np.ndarray:
    rad = np.radians(deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _build_two_half_rigid_rig(fold_deg: float, half_size: int = 10) -> tuple[
    list[str], dict[str, set[str]], dict[tuple[str, str], np.ndarray],
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Build two rigid camera halves with relative BA fold angle ``fold_deg`` (0 or 180)."""
    n_tot = 2 * half_size
    nodes = [f"cam_{i:02d}.jpg" for i in range(n_tot)]
    r_gt = [_rot_y(i * 4.0) for i in range(n_tot)]
    r_fold = _rot_y(fold_deg)
    r_ba = [r_gt[i] if i < half_size else (r_fold @ r_gt[i]) for i in range(n_tot)]

    adj: dict[str, set[str]] = {n: set() for n in nodes}
    r_map: dict[tuple[str, str], np.ndarray] = {}
    w_good = np.zeros((n_tot, n_tot), dtype=np.float64)
    ang_mat = np.full((n_tot, n_tot), -1.0, dtype=np.float64)
    c_cnt = np.zeros((n_tot, n_tot), dtype=np.float64)
    c_err = np.zeros((n_tot, n_tot), dtype=np.float64)

    def _add_edge(i: int, j: int, r_e_ji: np.ndarray, n_pts: float, err_px: float) -> None:
        a, b = nodes[i], nodes[j]
        adj[a].add(b)
        adj[b].add(a)
        r_map[(a, b)] = r_e_ji
        r_map[(b, a)] = r_e_ji.T
        r_ba_ji = r_ba[j] @ r_ba[i].T
        ang = rot_angle_deg(r_ba_ji, r_e_ji)
        ang_mat[i, j] = ang_mat[j, i] = ang
        w_good[i, j] = w_good[j, i] = n_pts
        c_cnt[i, j] = c_cnt[j, i] = n_pts
        c_err[i, j] = c_err[j, i] = n_pts * err_px

    # Dense internally consistent edges inside each rigid half
    for base in (0, half_size):
        for i in range(base, base + half_size):
            for j in range(i + 1, base + half_size):
                if j - i <= 4:
                    _add_edge(i, j, r_gt[j] @ r_gt[i].T, n_pts=80.0, err_px=0.35)

    # Cross-half edges: true epipolar geometry (plus one symmetric false bridge if folded)
    for k in range(3):
        i, j = k, half_size + k
        _add_edge(i, j, r_gt[j] @ r_gt[i].T, n_pts=14.0, err_px=1.6 if fold_deg > 1.0 else 0.35)
    if fold_deg > 1.0:
        # False 180-deg symmetric match closing a contradicting triangle with true cross edges
        i, j = 0, half_size + 1
        _add_edge(i, j, r_fold @ (r_gt[j] @ r_gt[i].T), n_pts=8.0, err_px=1.9)

    return nodes, adj, r_map, w_good, ang_mat, c_cnt, c_err


class TestDiagnosticsFold(unittest.TestCase):
    def test_synthetic_180_deg_two_half_rig_is_detected(self) -> None:
        nodes, adj, r_map, w_good, ang_mat, c_cnt, c_err = _build_two_half_rigid_rig(180.0, half_size=10)
        max_res, n_loops, _, _ = enumerate_rotation_loops(nodes, adj, r_map, max_len=4, seed=42)
        self.assertGreater(n_loops, 10)
        self.assertGreaterEqual(max_res, DEFAULT_FOLD_CONSTANTS["min_loop_res_deg"])

        res = normalized_cut_fold_bipartition(
            nodes, w_good, ang_mat, c_cnt, c_err, max_loop_residual_deg=max_res
        )
        self.assertTrue(res["fold_detected"])
        self.assertEqual(len(res["folded_images"]), 10)
        self.assertEqual(
            {frozenset(res["good_images"]), frozenset(res["folded_images"])},
            {frozenset(nodes[:10]), frozenset(nodes[10:])},
        )

    def test_synthetic_0_deg_two_half_rig_is_not_detected(self) -> None:
        nodes, adj, r_map, w_good, ang_mat, c_cnt, c_err = _build_two_half_rigid_rig(0.0, half_size=10)
        max_res, n_loops, _, _ = enumerate_rotation_loops(nodes, adj, r_map, max_len=4, seed=42)
        self.assertGreater(n_loops, 10)
        self.assertLess(max_res, 1e-3)

        res = normalized_cut_fold_bipartition(
            nodes, w_good, ang_mat, c_cnt, c_err, max_loop_residual_deg=max_res
        )
        self.assertFalse(res["fold_detected"])
        self.assertEqual(res["folded_images"], [])

    def test_gt_free_ba_collapse_criterion_all_three_stats(self) -> None:
        # 1. Low dataset registration ratio (< 0.40) triggers collapse
        s_low_reg = evaluate_dataset_ba_collapse(
            total_images=51,
            registered_images=17,
            num_models=2,
            largest_model_images=12,
            largest_model_sparse_pts=600,
            total_sparse_pts=800,
            criterion=DEFAULT_COLLAPSE_CRITERION,
        )
        self.assertTrue(s_low_reg.collapse_triggered)
        self.assertAlmostEqual(s_low_reg.dataset_ba_reg_ratio, 17 / 51, places=3)

        # 2. Sparse point starvation (< 200 pts in largest model) triggers collapse
        s_low_pts = evaluate_dataset_ba_collapse(
            total_images=40,
            registered_images=24,
            num_models=1,
            largest_model_images=24,
            largest_model_sparse_pts=120,
            total_sparse_pts=120,
            criterion=DEFAULT_COLLAPSE_CRITERION,
        )
        self.assertTrue(s_low_pts.collapse_triggered)

        # 3. Partial reg (< 0.50) + fragmented largest sub-model share (< 0.15) triggers collapse
        s_frag = evaluate_dataset_ba_collapse(
            total_images=100,
            registered_images=45,
            num_models=6,
            largest_model_images=12,
            largest_model_sparse_pts=500,
            total_sparse_pts=1800,
            criterion=DEFAULT_COLLAPSE_CRITERION,
        )
        self.assertTrue(s_frag.collapse_triggered)

        # 4. Healthy balanced 4-scene collection (reg_ratio=0.88, largest_share=0.22, pts=2500) must NOT trigger
        s_ok = evaluate_dataset_ba_collapse(
            total_images=99,
            registered_images=87,
            num_models=4,
            largest_model_images=22,
            largest_model_sparse_pts=2500,
            total_sparse_pts=8500,
            criterion=DEFAULT_COLLAPSE_CRITERION,
        )
        self.assertFalse(s_ok.collapse_triggered)
        self.assertEqual(s_ok.trigger_reasons, ())

    def test_exact_sign_test_values_and_cli_fold_guard_flag(self) -> None:
        self.assertAlmostEqual(exact_sign_test_two_sided(2, 0), 0.5, places=6)
        self.assertAlmostEqual(exact_sign_test_two_sided(3, 0), 0.25, places=6)
        self.assertAlmostEqual(exact_sign_test_two_sided(4, 0), 0.125, places=6)
        self.assertAlmostEqual(exact_sign_test_two_sided(1, 1), 1.0, places=6)

        parser = build_parser()
        ns_off = parser.parse_args(["reconstruct", "."])
        ns_on = parser.parse_args(["reconstruct", ".", "--fold-guard"])
        self.assertFalse(ns_off.fold_guard)
        self.assertTrue(ns_on.fold_guard)


if __name__ == "__main__":
    unittest.main()
