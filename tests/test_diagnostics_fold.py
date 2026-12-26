"""Synthetic 3D geometric unit tests for ``spatial_imc.diagnostics.fold``.

Directly verifies:
  1. Two rigid camera halves folded by 180 deg -> detector triggers (True) with exact bipartition.
  2. Identical two rigid camera halves at 0 deg (unfolded) -> detector does NOT trigger (False).
  3. GT-free BA-statistics collapse criterion across registration ratio, largest-model share,
     and sparse 3D point count (including healthy balanced 4-scene non-trigger check).
  4. Exact two-sided binomial sign test math and CLI ``--fold-guard`` flag plumbing.
"""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from spatial_imc.cli import build_parser
from spatial_imc.diagnostics._fold.constants import COLMAP_PAIR_ID_STRIDE
from spatial_imc.diagnostics.fold import (
    DEFAULT_COLLAPSE_CRITERION,
    DEFAULT_FOLD_CONSTANTS,
    detect_fold_for_model,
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

    def _run_synthetic_db_fold_scenario(
        self,
        *,
        fold_deg: float,
        cross_covis_pts: int,
        cross_db_rows: int,
        min_ba_covis_pts: int,
        min_nocovis_inliers: int | None,
    ) -> dict:
        """Build a synthetic SQLite COLMAP DB + mocked pycolmap/cv2 to test ``detect_fold_for_model``."""
        half_size = 10
        n_tot = 2 * half_size
        nodes = [f"cam_{i:02d}.jpg" for i in range(n_tot)]
        # On a 360-deg orbit, consecutive views sit 18 deg apart; opposite views sit 180 deg apart
        r_gt = [_rot_y(i * (360.0 / n_tot)) for i in range(n_tot)]
        r_fold = _rot_y(fold_deg)
        r_ba = [r_gt[i] if i < half_size else (r_fold @ r_gt[i]) for i in range(n_tot)]

        # Build synthetic pycolmap.Reconstruction objects
        class _FakeRot:
            def __init__(self, m: np.ndarray) -> None:
                self._m = m

            def matrix(self) -> np.ndarray:
                return self._m

        class _FakePose:
            def __init__(self, m: np.ndarray) -> None:
                self.rotation = _FakeRot(m)

        class _FakeImg:
            def __init__(self, iid: int, name: str, rot: np.ndarray) -> None:
                self.image_id = iid
                self.name = name
                self.camera_id = 1
                self.has_pose = True
                self._rot = rot

            def cam_from_world(self) -> _FakePose:
                return _FakePose(self._rot)

        class _FakeCamModel:
            name = "SIMPLE_PINHOLE"

        class _FakeCam:
            model = _FakeCamModel()
            params = np.array([500.0, 250.0, 250.0], dtype=np.float64)

        class _FakeTrackElem:
            def __init__(self, iid: int) -> None:
                self.image_id = iid

        class _FakeTrack:
            def __init__(self, iids: list[int]) -> None:
                self.elements = [_FakeTrackElem(i) for i in iids]

        class _FakeP3D:
            def __init__(self, iids: list[int], err: float) -> None:
                self.track = _FakeTrack(iids)
                self.error = err

        images_map = {i + 1: _FakeImg(i + 1, nodes[i], r_ba[i]) for i in range(n_tot)}
        points_map: dict[int, _FakeP3D] = {}
        pid_ctr = 1
        # Strong intra-half co-visibility tracks (25 shared points per close pair)
        for base in (0, half_size):
            for i in range(base, base + half_size):
                for j in range(i + 1, min(base + half_size, i + 4)):
                    for _ in range(25):
                        points_map[pid_ctr] = _FakeP3D([i + 1, j + 1], err=0.35)
                        pid_ctr += 1
        # Optional cross-half triangulated points (0 for clean 360-deg orbit opposite aliases; >0 for real fold)
        if fold_deg < 1.0:
            # Opposite-side raw-DB aliases spanning the 360-deg ring (like symmetric Caterpillar/Barn)
            cross_pairs = [(k, half_size + k) for k in range(half_size)] + [
                (k, half_size + ((k + 1) % half_size)) for k in range(half_size)
            ]
        else:
            cross_pairs = [(k, half_size + k) for k in range(4)] + [(0, half_size + 1)]
        if cross_covis_pts > 0:
            for i, j in cross_pairs:
                for _ in range(cross_covis_pts):
                    points_map[pid_ctr] = _FakeP3D([i + 1, j + 1], err=1.6)
                    pid_ctr += 1
        elif fold_deg < 1.0:
            # Clean 360-deg ring has two real adjacent boundary seams (9-10 and 19-0) with strong co-visibility
            for i, j in ((half_size - 1, half_size), (n_tot - 1, 0)):
                for _ in range(25):
                    points_map[pid_ctr] = _FakeP3D([i + 1, j + 1], err=0.35)
                    pid_ctr += 1

        class _FakeRec:
            def __init__(self, _path: str) -> None:
                self.images = images_map
                self.cameras = {1: _FakeCam()}
                self.points3D = points_map

        # Build pairwise expected relative rotation R_E encoded via keypoint tag
        pair_r_e: dict[tuple[int, int], tuple[np.ndarray, int]] = {}
        for base in (0, half_size):
            for i in range(base, base + half_size):
                for j in range(i + 1, min(base + half_size, i + 4)):
                    pair_r_e[(i + 1, j + 1)] = (r_gt[j] @ r_gt[i].T, 40)
        if fold_deg < 1.0:
            # Clean 360-deg orbit: real boundary seams agree with BA, while opposite-side aliases give ~180 deg error
            for i, j in ((half_size - 1, half_size), (n_tot - 1, 0)):
                a, b = (i + 1, j + 1) if i < j else (j + 1, i + 1)
                pair_r_e[(a, b)] = (r_gt[b - 1] @ r_gt[a - 1].T, 40)
            for i, j in cross_pairs:
                # Opposite-side alias in raw DB claims 180-deg wrong relative pose with 0 BA co-visibility
                pair_r_e[(i + 1, j + 1)] = (_rot_y(180.0) @ (r_gt[j] @ r_gt[i].T), cross_db_rows)
        else:
            # True 180-deg fold: true cross-half epipolar geometry opposes BA by 180 deg, one false bridge agrees
            for k in range(4):
                i, j = k, half_size + k
                pair_r_e[(i + 1, j + 1)] = (r_gt[j] @ r_gt[i].T, cross_db_rows)
            pair_r_e[(1, half_size + 2)] = (r_fold @ (r_gt[half_size + 1] @ r_gt[0].T), cross_db_rows)

        class _FakeCV2:
            RANSAC = 8

            @staticmethod
            def undistortPoints(pts: np.ndarray, _k: np.ndarray, _d: np.ndarray) -> np.ndarray:
                return pts

            @staticmethod
            def findEssentialMat(p0: np.ndarray, p1: np.ndarray, **_kw):
                i0 = int(round(float(p0[0, 0])))
                i1 = int(round(float(p1[0, 0])))
                r_mat, _ = pair_r_e[(i0, i1)]
                return r_mat, np.ones((len(p0), 1), dtype=np.uint8)

            @staticmethod
            def recoverPose(e_mat: np.ndarray, p0: np.ndarray, _p1: np.ndarray, **_kw):
                return len(p0), e_mat, np.zeros((3, 1)), None

        fake_pycolmap = type("FakePycolmap", (), {"Reconstruction": _FakeRec})

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "database.db"
            m_dir = root / "models" / "0"
            m_dir.mkdir(parents=True)
            with closing(sqlite3.connect(str(db_path))) as con:
                con.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT)")
                con.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
                con.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
                for i in range(n_tot):
                    iid = i + 1
                    con.execute("INSERT INTO images VALUES (?, ?)", (iid, nodes[i]))
                    kp = np.full((60, 2), float(iid), dtype=np.float32)
                    con.execute("INSERT INTO keypoints VALUES (?, ?, ?, ?)", (iid, 60, 2, kp.tobytes()))
                for (i0, i1), (_, n_rows) in pair_r_e.items():
                    pid = i0 * COLMAP_PAIR_ID_STRIDE + i1
                    m_arr = np.column_stack([np.arange(n_rows, dtype=np.uint32), np.arange(n_rows, dtype=np.uint32)])
                    con.execute("INSERT INTO two_view_geometries VALUES (?, ?, ?, ?)", (pid, n_rows, 2, m_arr.tobytes()))
                con.commit()

            with patch.dict("sys.modules", {"pycolmap": fake_pycolmap, "cv2": _FakeCV2}):
                return detect_fold_for_model(
                    db_path,
                    m_dir,
                    min_ba_covis_pts=min_ba_covis_pts,
                    min_nocovis_inliers=min_nocovis_inliers,
                )

    def test_covis_gating_rejects_clean_360_orbit_zero_covis_aliases(self) -> None:
        # Clean 360-deg orbit + 0-covis opposite-side false DB matches (20 matches each):
        # Ungated (min_ba_covis_pts=0) false-triggers; both strict covis>=10 and default (5, 30) return False.
        res_ungated = self._run_synthetic_db_fold_scenario(
            fold_deg=0.0, cross_covis_pts=0, cross_db_rows=20, min_ba_covis_pts=0, min_nocovis_inliers=None
        )
        self.assertTrue(res_ungated["fold_detected"])

        res_strict = self._run_synthetic_db_fold_scenario(
            fold_deg=0.0, cross_covis_pts=0, cross_db_rows=20, min_ba_covis_pts=10, min_nocovis_inliers=None
        )
        self.assertFalse(res_strict["fold_detected"])
        self.assertGreater(res_strict["n_edges_filtered_covis"], 0)

        res_default = self._run_synthetic_db_fold_scenario(
            fold_deg=0.0, cross_covis_pts=0, cross_db_rows=20, min_ba_covis_pts=5, min_nocovis_inliers=30
        )
        self.assertFalse(res_default["fold_detected"])
        self.assertGreater(res_default["n_edges_filtered_covis"], 0)

    def test_covis_gating_detects_real_180_fold_with_shared_erroneous_points(self) -> None:
        # True 180-deg fold sharing 12 erroneous triangulated 3D points across halves:
        # Both strict covis>=10 and default (5, 30) MUST detect the fold with exact bipartition.
        for cov_thr, nocov in ((10, None), (5, 30)):
            res = self._run_synthetic_db_fold_scenario(
                fold_deg=180.0,
                cross_covis_pts=12,
                cross_db_rows=22,
                min_ba_covis_pts=cov_thr,
                min_nocovis_inliers=nocov,
            )
            self.assertTrue(res["fold_detected"], f"Failed to detect fold for ({cov_thr}, {nocov})")
            self.assertEqual(res["n_folded_pred"], 10)


if __name__ == "__main__":
    unittest.main()
