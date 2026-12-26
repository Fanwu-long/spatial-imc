"""Unit tests for Drop-Set Clique-Contamination OOD-safe pruner guard (E31)."""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from spatial_imc.cli import build_parser
from spatial_imc.graph_ml.edge_pruner import (
    CLIQUE_GUARD_DEFAULTS,
    EdgeObservation,
    MatchGraphEdgePruner,
    build_edge_feature_matrix,
    compute_drop_set_clique_contamination,
)

REPO = Path(__file__).resolve().parents[1]


def _make_edge(
    a: str,
    b: str,
    *,
    inliers: int = 80,
    raw: int = 100,
    conf: float = 0.85,
) -> EdgeObservation:
    return EdgeObservation(
        dataset="synthetic",
        image0=a,
        image1=b,
        raw_matches=raw,
        inliers=inliers,
        conf_mean=conf,
        conf_median=conf,
        conf_p90=min(1.0, conf + 0.08),
        conf_std=0.05,
        spatial_spread_0=0.4,
        spatial_spread_1=0.4,
        visual_cosine=0.75,
        geom_config=2,
    )


def _complete_clique_edges(prefix: str, n: int, *, inliers: int = 80, conf: float = 0.85) -> list[EdgeObservation]:
    out: list[EdgeObservation] = []
    for i in range(n):
        for j in range(i + 1, n):
            out.append(_make_edge(f"{prefix}_{i}", f"{prefix}_{j}", inliers=inliers, conf=conf))
    return out


class TestCliqueContaminationGuard(unittest.TestCase):
    def test_weak_cross_scene_bridges_accepted_for_pruning(self) -> None:
        # Two disjoint 6-cliques connected by 4 weak cross-scene bridges (0 common neighbors)
        edges = _complete_clique_edges("A", 6) + _complete_clique_edges("B", 6)
        n_intra = len(edges)
        bridges = [
            _make_edge("A_0", "B_0", inliers=18, raw=60, conf=0.30),
            _make_edge("A_1", "B_1", inliers=18, raw=60, conf=0.30),
            _make_edge("A_2", "B_2", inliers=18, raw=60, conf=0.30),
            _make_edge("A_3", "B_3", inliers=18, raw=60, conf=0.30),
        ]
        edges.extend(bridges)
        keep_mask = np.array([True] * n_intra + [False] * len(bridges), dtype=bool)
        stats = compute_drop_set_clique_contamination(edges, keep_mask)
        self.assertEqual(stats["n_dropped"], 4)
        self.assertEqual(stats["n_dropped_in_clique"], 0)
        self.assertAlmostEqual(stats["clique_contamination"], 0.0)
        self.assertGreaterEqual(stats["drop_frac"], 0.10)

    def test_dense_intra_clique_overpruning_triggers_skip_backoff(self) -> None:
        # Single dense 10-clique (45 edges) where a domain-shifted pruner drops 12 intra-clique edges
        edges = _complete_clique_edges("S", 10, inliers=25, conf=0.35)
        X = build_edge_feature_matrix(edges)
        pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
        # Force a high threshold (0.999) to simulate severe OOD score shift dropping dense clique edges
        final_mask, meta = pruner.keep_mask_clique_guarded(
            edges,
            X,
            base_threshold=0.999,
            min_node_degree=0,
            min_drop_frac=float(CLIQUE_GUARD_DEFAULTS["min_drop_frac"]),
            max_clique_contamination=float(CLIQUE_GUARD_DEFAULTS["max_clique_contamination"]),
        )
        self.assertEqual(meta["guard_mode"], "skip_clique_contaminated")
        self.assertEqual(meta["effective_threshold"], 0.0)
        self.assertEqual(meta["clique_contamination"], 1.0)
        self.assertTrue(bool(np.all(final_mask)))
        self.assertEqual(meta["edges_dropped"], 0)

    def test_tiny_surgical_drop_under_min_drop_frac_is_not_blocked(self) -> None:
        # 20-clique (190 edges), only 3 edges proposed for drop (< 10%): surgical pruning stays active
        edges = _complete_clique_edges("C", 10, inliers=120, conf=0.90)
        # Drop just 2 of 45 edges (< 10%) via compute_drop_set_clique_contamination
        keep_mask = np.ones(len(edges), dtype=bool)
        keep_mask[:2] = False
        stats = compute_drop_set_clique_contamination(edges, keep_mask)
        self.assertLess(stats["drop_frac"], 0.10)
        self.assertEqual(stats["clique_contamination"], 1.0)

        # Verify keep_mask_clique_guarded does NOT skip when drop_frac < min_drop_frac
        pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
        # Craft 2 weak edges so base_threshold=0.5 drops only 2/47 (<10%)
        edges_mix = edges + [
            _make_edge("C_0", "X_0", inliers=12, raw=80, conf=0.15),
            _make_edge("C_1", "X_1", inliers=12, raw=80, conf=0.15),
        ]
        X_mix = build_edge_feature_matrix(edges_mix)
        final_mask, meta = pruner.keep_mask_clique_guarded(
            edges_mix,
            X_mix,
            base_threshold=0.50,
            min_node_degree=0,
        )
        self.assertEqual(meta["guard_mode"], "prune_accepted")
        self.assertGreater(meta["edges_dropped"], 0)
        self.assertFalse(bool(np.all(final_mask)))

    def test_empty_edges_and_cli_flag(self) -> None:
        stats = compute_drop_set_clique_contamination([], np.empty((0,), dtype=bool))
        self.assertEqual(stats["n_edges"], 0)
        self.assertEqual(stats["clique_contamination"], 0.0)

        ns = build_parser().parse_args(["reconstruct", "demo", "--prune-mode", "clique_guard"])
        self.assertEqual(ns.prune_mode, "clique_guard")


if __name__ == "__main__":
    unittest.main()
