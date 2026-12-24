"""Synthetic 3D geometric & contract unit tests for spatial_imc.graph_ml.fold_guard."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from spatial_imc.graph_ml.fold_guard import (
    COLMAP_PAIR_ID_STRIDE,
    blacklist_cross_cut_edges,
    enumerate_rotation_loops,
    normalized_cut_fold_bipartition,
    rot_angle_deg,
)


def _rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


class TestFoldGuardGeometry(unittest.TestCase):
    def _build_two_half_rig(self, fold_deg: float) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Build 20-camera synthetic rig: 10 views on front arc, 10 views folded by ``fold_deg``."""
        nodes = [f"img_{i:02d}.jpg" for i in range(20)]
        n = len(nodes)
        r_gt = [_rot_y(i * 6.0) for i in range(n)]
        r_ba = [r_gt[i] if i < 10 else (_rot_y(fold_deg) @ r_gt[i]) for i in range(n)]

        w_good = np.zeros((n, n), dtype=np.float64)
        ang_mat = np.full((n, n), -1.0, dtype=np.float64)
        c_cnt = np.zeros((n, n), dtype=np.float64)
        c_err = np.zeros((n, n), dtype=np.float64)
        adj: dict[str, set[str]] = {u: set() for u in nodes}
        r_map: dict[tuple[str, str], np.ndarray] = {}

        def _add_edge(i: int, j: int, r_rel_e: np.ndarray, pts: float, err: float) -> None:
            u, v = nodes[i], nodes[j]
            adj[u].add(v)
            adj[v].add(u)
            r_map[(u, v)] = r_rel_e
            r_map[(v, u)] = r_rel_e.T
            r_rel_ba = r_ba[j] @ r_ba[i].T
            ang = rot_angle_deg(r_rel_ba, r_rel_e)
            w_good[i, j] = w_good[j, i] = pts
            ang_mat[i, j] = ang_mat[j, i] = ang
            c_cnt[i, j] = c_cnt[j, i] = pts
            c_err[i, j] = c_err[j, i] = pts * err

        # Dense intra-half edges (consistent with GT)
        for base in (0, 10):
            for i in range(base, base + 10):
                for j in range(i + 1, min(base + 10, i + 4)):
                    _add_edge(i, j, r_gt[j] @ r_gt[i].T, pts=80.0, err=0.5)

        # Sparse cross-half edges: false 180-deg symmetric match on (0, 10) vs true matches
        for i, j in ((0, 10), (1, 11), (2, 12)):
            r_true = r_gt[j] @ r_gt[i].T
            r_edge = (_rot_y(180.0) @ r_true) if (i, j) == (0, 10) and fold_deg > 100.0 else r_true
            _add_edge(i, j, r_edge, pts=25.0, err=1.6 if fold_deg > 100.0 else 0.5)
        if fold_deg > 100.0:
            # Close a 3-cycle (0, 10, 11) through the 180-deg symmetric doppelganger bridge
            _add_edge(0, 11, r_gt[11] @ r_gt[0].T, pts=20.0, err=1.8)

        max_res, _, _, _ = enumerate_rotation_loops(nodes, adj, r_map)
        return nodes, w_good, ang_mat, c_cnt, c_err, max_res

    def test_detects_synthetic_180_deg_fold_with_exact_bipartition(self) -> None:
        nodes, w_good, ang_mat, c_cnt, c_err, max_res = self._build_two_half_rig(180.0)
        self.assertGreaterEqual(max_res, 140.0)
        res = normalized_cut_fold_bipartition(
            nodes, w_good, ang_mat, c_cnt, c_err, max_loop_residual_deg=max_res
        )
        self.assertTrue(res["fold_detected"])
        self.assertEqual(len(res["folded_images"]), 10)
        # Either half may be labeled folded when sizes are equal (10 vs 10)
        half_a = {f"img_{i:02d}.jpg" for i in range(10)}
        half_b = {f"img_{i:02d}.jpg" for i in range(10, 20)}
        self.assertIn(set(res["folded_images"]), (half_a, half_b))

    def test_clean_synthetic_rig_has_zero_false_positives(self) -> None:
        nodes, w_good, ang_mat, c_cnt, c_err, max_res = self._build_two_half_rig(0.0)
        self.assertLess(max_res, 1.0)
        res = normalized_cut_fold_bipartition(
            nodes, w_good, ang_mat, c_cnt, c_err, max_loop_residual_deg=max_res
        )
        self.assertFalse(res["fold_detected"])
        self.assertEqual(res["folded_images"], [])

    def test_single_image_exif_90_roll_is_not_flagged_as_fold(self) -> None:
        # 18 clean views + 1 single view rolled 90 deg in-plane (must NOT trigger multi-node fold)
        nodes = [f"img_{i:02d}.jpg" for i in range(19)]
        n = len(nodes)
        w_good = np.full((n, n), 60.0, dtype=np.float64)
        np.fill_diagonal(w_good, 0.0)
        ang_mat = np.full((n, n), 0.5, dtype=np.float64)
        np.fill_diagonal(ang_mat, -1.0)
        ang_mat[18, :18] = 90.0
        ang_mat[:18, 18] = 90.0
        c_cnt = w_good.copy()
        c_err = w_good * 0.5
        res = normalized_cut_fold_bipartition(
            nodes, w_good, ang_mat, c_cnt, c_err, max_loop_residual_deg=90.0
        )
        self.assertFalse(res["fold_detected"])

    def test_blacklist_cross_cut_edges_removes_only_crossing_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.db"
            dst = Path(td) / "dst.db"
            with closing(sqlite3.connect(str(src))) as con:
                con.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT)")
                con.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER)")
                con.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER)")
                con.executemany(
                    "INSERT INTO images VALUES (?, ?)",
                    [(1, "g0.jpg"), (2, "g1.jpg"), (3, "f0.jpg"), (4, "f1.jpg")],
                )
                def _pid(a: int, b: int) -> int:
                    return a * COLMAP_PAIR_ID_STRIDE + b
                pairs = [_pid(1, 2), _pid(3, 4), _pid(1, 3), _pid(2, 4)]
                con.executemany("INSERT INTO two_view_geometries VALUES (?, 50)", [(p,) for p in pairs])
                con.executemany("INSERT INTO matches VALUES (?, 80)", [(p,) for p in pairs])
                con.commit()

            removed = blacklist_cross_cut_edges(src, dst, folded_images=["f0.jpg", "f1.jpg"], good_images=["g0.jpg", "g1.jpg"])
            self.assertEqual(removed, 2)
            with closing(sqlite3.connect(str(dst))) as con:
                rem = {int(r[0]) for r in con.execute("SELECT pair_id FROM two_view_geometries").fetchall()}
            self.assertEqual(rem, {1 * COLMAP_PAIR_ID_STRIDE + 2, 3 * COLMAP_PAIR_ID_STRIDE + 4})


if __name__ == "__main__":
    unittest.main()
