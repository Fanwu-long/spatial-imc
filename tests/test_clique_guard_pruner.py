"""Unit tests for Drop-Set Clique-Contamination OOD-safe pruner guard (E31)."""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from spatial_imc.cli import build_parser
from spatial_imc.graph_ml.edge_pruner import (
    CLIQUE_GUARD_DEFAULTS,
    EDGE_CLIQUE_GUARD_DEFAULTS,
    EdgeObservation,
    MatchGraphEdgePruner,
    build_edge_feature_matrix,
    compute_drop_set_clique_contamination,
    compute_edge_clique_support,
    keep_mask_edge_clique_guard,
    keep_mask_rule_only_cn_jaccard,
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
        ns2 = build_parser().parse_args(["reconstruct", "demo", "--prune-mode", "edge_clique_guard"])
        self.assertEqual(ns2.prune_mode, "edge_clique_guard")

    def test_edge_clique_guard_protects_dense_clique_while_pruning_false_bridges(self) -> None:
        # Mixed scene: two dense 8-cliques (domain-shifted low probs) + 4 weak cross-scene bridges (CN=0, J=0)
        clique_a = _complete_clique_edges("A", 8, inliers=25, conf=0.30)
        clique_b = _complete_clique_edges("B", 8, inliers=25, conf=0.30)
        bridges = [
            _make_edge("A_0", "B_0", inliers=15, raw=80, conf=0.20),
            _make_edge("A_1", "B_1", inliers=15, raw=80, conf=0.20),
            _make_edge("A_2", "B_2", inliers=15, raw=80, conf=0.20),
            _make_edge("A_3", "B_3", inliers=15, raw=80, conf=0.20),
        ]
        edges = clique_a + clique_b + bridges
        n_intra = len(clique_a) + len(clique_b)
        # Simulate severe domain-shifted low monotone probabilities across ALL edges
        probs = np.array([0.22] * n_intra + [0.12] * len(bridges), dtype=np.float64)

        cn, jacc = compute_edge_clique_support(edges)
        self.assertTrue(bool(np.all(cn[:n_intra] >= 6)))
        self.assertTrue(bool(np.all(jacc[:n_intra] > 0.70)))
        self.assertTrue(bool(np.all(cn[n_intra:] == 0)))
        self.assertTrue(bool(np.all(jacc[n_intra:] == 0.0)))

        keep, meta = keep_mask_edge_clique_guard(
            edges,
            probs,
            t_cn=int(EDGE_CLIQUE_GUARD_DEFAULTS["t_cn"]),
            j_min=float(EDGE_CLIQUE_GUARD_DEFAULTS["j_min"]),
            base_threshold=0.45,
            min_node_degree=3,
            min_rescue_prob=0.20,
        )
        # Every intra-clique edge exempted & kept; every weak cross-scene bridge dropped
        self.assertTrue(bool(np.all(keep[:n_intra])))
        self.assertTrue(bool(np.all(~keep[n_intra:])))
        self.assertEqual(meta["n_clique_protected"], n_intra)
        self.assertEqual(meta["n_protected_exempted_from_pruner"], n_intra)
        self.assertEqual(meta["edges_dropped"], len(bridges))
        self.assertLess(meta["guard_overhead_ms"], 5.0)

        # Also verify MatchGraphEdgePruner method wrapper + pure rule-only CN/Jaccard pruner
        pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
        X = build_edge_feature_matrix(edges)
        keep_m, meta_m = pruner.keep_mask_edge_clique_guard(edges, X, base_threshold=0.999)
        self.assertTrue(bool(np.all(keep_m[:n_intra])))
        self.assertTrue(bool(np.all(~keep_m[n_intra:])))
        self.assertLess(meta_m["guard_overhead_ms"], 5.0)

        keep_r, meta_r = keep_mask_rule_only_cn_jaccard(edges, min_common_neighbors=1, min_jaccard=0.05)
        self.assertTrue(bool(np.all(keep_r[:n_intra])))
        self.assertTrue(bool(np.all(~keep_r[n_intra:])))
        self.assertLess(meta_r["guard_overhead_ms"], 5.0)


if __name__ == "__main__":
    unittest.main()
