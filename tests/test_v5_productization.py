"""Unit tests for v5.0.0 vectorized loop detector, DPP disambiguator, and productized CLI/API hooks."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest

import numpy as np

from spatial_imc.cli import build_parser
from spatial_imc.diagnostics._fold.constants import COLMAP_PAIR_ID_STRIDE, rot_angle_deg
from spatial_imc.diagnostics._fold.dpp_disambiguator import (
    DoppelgangersPPDisambiguator,
    _vote_symmetric_prob,
    collect_verified_pairs,
    filter_db_by_pair_probs,
)
from spatial_imc.diagnostics._fold.loops import enumerate_rotation_loops
from spatial_imc.foundation.orchestrator import OrchestratorConfig
from spatial_imc.web.distributed import DistributedJobSpec


def _naive_reference_loops(
    nodes: list[str],
    adj: dict[str, set[str]],
    r_map: dict[tuple[str, str], np.ndarray],
) -> tuple[float, int, int, dict[tuple[str, str], list[int]]]:
    """Reference scalar L=3 loop enumerator for bit-exact parity testing."""
    eye = np.eye(3, dtype=np.float64)
    edge_votes: dict[tuple[str, str], list[int]] = {}
    max_res = 0.0
    n_tot = 0
    n_bad90 = 0
    for a in sorted(nodes):
        na = adj.get(a, set())
        for b in sorted(na):
            if b <= a:
                continue
            for c in sorted(na & adj.get(b, set())):
                if c <= b:
                    continue
                res = rot_angle_deg(r_map[(a, b)] @ r_map[(b, c)] @ r_map[(c, a)], eye)
                n_tot += 1
                max_res = max(max_res, res)
                b90 = 1 if res > 90.0 else 0
                b140 = 1 if res > 140.0 else 0
                n_bad90 += b90
                for u, v in ((a, b), (b, c), (c, a)):
                    ek = (u, v) if u < v else (v, u)
                    v_arr = edge_votes.setdefault(ek, [0, 0, 0])
                    v_arr[0] += 1
                    v_arr[1] += b90
                    v_arr[2] += b140
    return round(max_res, 3), n_tot, n_bad90, edge_votes


def _rand_rot(rng: np.random.Generator, deg: float) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis) + 1e-12
    rad = np.radians(deg)
    k = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3) + np.sin(rad) * k + (1.0 - np.cos(rad)) * (k @ k)


class TestV5Productization(unittest.TestCase):
    def test_vectorized_loops_exact_parity_with_scalar_reference(self) -> None:
        rng = np.random.default_rng(123)
        nodes = [f"v_{i:02d}" for i in range(18)]
        poses = {u: _rand_rot(rng, float(rng.uniform(0.0, 180.0))) for u in nodes}
        adj: dict[str, set[str]] = {u: set() for u in nodes}
        r_map: dict[tuple[str, str], np.ndarray] = {}
        r180 = np.diag([-1.0, -1.0, 1.0])
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                if rng.random() < 0.45:
                    u, v = nodes[i], nodes[j]
                    adj[u].add(v)
                    adj[v].add(u)
                    rel = poses[v] @ poses[u].T
                    # Inject a 180-deg corrupted edge across halves
                    if i < 9 <= j and rng.random() < 0.35:
                        rel = r180 @ rel
                    r_map[(u, v)] = rel
                    r_map[(v, u)] = rel.T

        ref_max, ref_tot, ref_b90, ref_votes = _naive_reference_loops(nodes, adj, r_map)
        vec_max, vec_tot, vec_b90, vec_votes = enumerate_rotation_loops(
            nodes, adj, r_map, max_len=3, seed=42
        )
        self.assertEqual(vec_tot, ref_tot)
        self.assertEqual(vec_b90, ref_b90)
        self.assertAlmostEqual(vec_max, ref_max, places=3)
        self.assertEqual(vec_votes, ref_votes)

    def test_vectorized_loops_n80_runs_under_half_second(self) -> None:
        rng = np.random.default_rng(7)
        nodes = [f"img_{i:03d}" for i in range(80)]
        adj: dict[str, set[str]] = {u: set() for u in nodes}
        r_map: dict[tuple[str, str], np.ndarray] = {}
        eye = np.eye(3, dtype=np.float64)
        for i in range(80):
            for j in range(i + 1, 80):
                if rng.random() < 0.35:
                    u, v = nodes[i], nodes[j]
                    adj[u].add(v)
                    adj[v].add(u)
                    r_map[(u, v)] = eye
                    r_map[(v, u)] = eye
        t0 = time.perf_counter()
        mx, nt, nb, _ = enumerate_rotation_loops(nodes, adj, r_map, max_len=4, seed=42)
        dt = time.perf_counter() - t0
        self.assertGreater(nt, 5000)
        self.assertEqual(nb, 0)
        self.assertAlmostEqual(mx, 0.0, places=3)
        self.assertLess(dt, 0.5)

    def test_dpp_vote_and_sqlite_edge_filter(self) -> None:
        p_pos = _vote_symmetric_prob(np.array([[0.0, 4.0], [0.0, 3.0]]), np.array([[0.0, 4.0], [0.0, 3.0]]))
        p_neg = _vote_symmetric_prob(np.array([[4.0, 0.0], [3.0, 0.0]]), np.array([[4.0, 0.0], [3.0, 0.0]]))
        self.assertGreater(p_pos, 0.95)
        self.assertLess(p_neg, 0.05)

        dpp = DoppelgangersPPDisambiguator(dpp_src_path=Path("__missing_src__"), dpp_ckpt_path=Path("__missing_ckpt__"))
        self.assertFalse(dpp.is_available())
        self.assertIsNotNone(dpp.unavailable_reason())

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.db"
            dst = Path(td) / "dst.db"
            with closing(sqlite3.connect(str(src))) as con:
                con.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT)")
                con.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
                con.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
                con.executemany("INSERT INTO images VALUES (?,?)", [(1, "a.jpg"), (2, "b.jpg"), (3, "c.jpg")])
                for i1, i2 in ((1, 2), (2, 3), (1, 3)):
                    pid = i1 * COLMAP_PAIR_ID_STRIDE + i2
                    con.execute("INSERT INTO matches VALUES (?,?,?,?)", (pid, 20, 2, b""))
                    con.execute("INSERT INTO two_view_geometries VALUES (?,?,?,?)", (pid, 20, 2, b""))
                con.commit()

            all_p = collect_verified_pairs(src)
            self.assertEqual(all_p, [("a.jpg", "b.jpg"), ("a.jpg", "c.jpg"), ("b.jpg", "c.jpg")])
            sub_p = collect_verified_pairs(src, node_subset={"a.jpg", "b.jpg"})
            self.assertEqual(sub_p, [("a.jpg", "b.jpg")])

            n_rm = filter_db_by_pair_probs(
                src,
                dst,
                {("a.jpg", "b.jpg"): 0.92, ("a.jpg", "c.jpg"): 0.12, ("b.jpg", "c.jpg"): 0.49},
                threshold=0.5,
            )
            self.assertEqual(n_rm, 2)
            self.assertEqual(collect_verified_pairs(dst), [("a.jpg", "b.jpg")])

    def test_v5_cli_orchestrator_and_distributed_spec_fields(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "reconstruct",
                "dummy_dir",
                "--foundation-backend",
                "vggt",
                "--prune-mode",
                "ood_safe",
                "--fold-guard",
                "--fold-repair",
                "dpp",
                "--dpp-threshold",
                "0.5",
            ]
        )
        self.assertEqual(args.foundation_backend, "vggt")
        self.assertEqual(args.prune_mode, "ood_safe")
        self.assertTrue(args.fold_guard)
        self.assertEqual(args.fold_repair, "dpp")
        self.assertAlmostEqual(args.dpp_threshold, 0.5)

        cfg = OrchestratorConfig(
            foundation_backend="pi3",
            prune_mode="ood_safe",
            enable_fold_guard=True,
            fold_repair="dpp",
        )
        self.assertEqual(cfg.foundation_backend, "pi3")
        self.assertEqual(cfg.fold_repair, "dpp")

        spec = DistributedJobSpec(
            job_id="j1",
            method="routed_hybrid",
            min_score=0.25,
            images_uri="file://x.zip",
            fold_guard=True,
            fold_repair="dpp",
            prune_mode="ood_safe",
            foundation_backend="vggt",
        )
        rt = DistributedJobSpec.from_json(spec.to_json())
        self.assertEqual(rt.fold_repair, "dpp")
        self.assertEqual(rt.prune_mode, "ood_safe")
        self.assertEqual(rt.foundation_backend, "vggt")


if __name__ == "__main__":
    unittest.main()
