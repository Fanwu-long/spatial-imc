"""Unit tests for v3.9.1 upgrades (LODO thresholds, Sim(3) pose transform,
aspect-preserving padding intrinsics, monotone GBDT pruner, throughput summary,
and equispaced 3DGS held-out view selection).

Pure CPU, zero downloads, zero GPU required.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from spatial_imc.graph_ml.edge_pruner import (  # noqa: E402
    DEFAULT_MONOTONE_CST,
    EDGE_FEATURE_NAMES,
    fit_monotone_gbdt,
)
from spatial_imc.reconstruction.ply_exporter import (  # noqa: E402
    invert_da3_intrinsics_to_source,
)

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_PANDAS = importlib.util.find_spec("pandas") is not None


class TestV391Upgrades(unittest.TestCase):
    def test_default_monotone_cst_matches_schema(self) -> None:
        self.assertEqual(len(DEFAULT_MONOTONE_CST), len(EDGE_FEATURE_NAMES))
        cst_map = dict(zip(EDGE_FEATURE_NAMES, DEFAULT_MONOTONE_CST))
        for k in ("log_inliers", "inlier_ratio", "conf_mean", "conf_median", "conf_p90", "conf_std", "deg_min_norm", "deg_max_norm", "common_neighbors_jaccard"):
            self.assertEqual(cst_map[k], 1, f"{k} must be constrained +1")
        self.assertEqual(cst_map["is_calibrated_geom"], 0)

    def test_fit_monotone_gbdt_respects_monotonicity_and_validation(self) -> None:
        rng = np.random.default_rng(7)
        n = 160
        X = rng.normal(size=(n, len(EDGE_FEATURE_NAMES)))
        # Label correlates positively with log_inliers (col 1) and jaccard (col 13)
        score = 1.8 * X[:, 1] + 1.2 * X[:, 13] + 0.3 * rng.normal(size=n)
        y = (score > 0.0).astype(np.int64)
        clf = fit_monotone_gbdt(X, y, max_iter=40, min_samples_leaf=8)

        # Raising a +1-constrained feature (log_inliers) must never lower predicted probability
        base = np.zeros((5, len(EDGE_FEATURE_NAMES)), dtype=np.float64)
        vals = np.linspace(-2.0, 2.0, 5)
        base[:, 1] = vals
        probs = clf.predict_proba(base)[:, 1]
        self.assertTrue(np.all(np.diff(probs) >= -1e-9), f"Non-monotone probs: {probs}")

        with self.assertRaises(ValueError):
            fit_monotone_gbdt(X[:, :5], y)
        with self.assertRaises(ValueError):
            fit_monotone_gbdt(X, y, monotonic_cst=[1, 0])

    @unittest.skipUnless(HAVE_PANDAS, "pandas unavailable")
    def test_apply_sim3_to_w2c_preserves_center_and_det(self) -> None:
        from run_external_baselines import apply_sim3_to_w2c

        # 90-degree rotation around Z, scale 2.5, translation
        r_sim = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        t_sim = np.array([3.0, -1.5, 2.0])
        scale = 2.5
        r_w2c = np.eye(3)
        c_orig = np.array([1.0, 2.0, -0.5])
        t_w2c = -r_w2c @ c_orig

        r_new, t_new = apply_sim3_to_w2c(r_w2c, t_w2c, scale, r_sim, t_sim)
        c_new = -r_new.T @ t_new
        expected_c = scale * (r_sim @ c_orig) + t_sim
        np.testing.assert_allclose(c_new, expected_c, atol=1e-9)
        np.testing.assert_allclose(np.linalg.det(r_new), 1.0, atol=1e-9)
        np.testing.assert_allclose(r_new @ r_new.T, np.eye(3), atol=1e-9)

    @unittest.skipUnless(HAVE_PANDAS, "pandas unavailable")
    def test_aspect_preserving_pad_intrinsics_roundtrip(self) -> None:
        from run_external_baselines import build_padded_pil_batch

        with tempfile.TemporaryDirectory() as tmp:
            p_land = Path(tmp) / "land.png"
            p_port = Path(tmp) / "port.png"
            Image.new("RGB", (800, 400), (10, 20, 30)).save(p_land)
            Image.new("RGB", (400, 800), (40, 50, 60)).save(p_port)
            imgs, preproc = build_padded_pil_batch([p_land, p_port], process_res=504)
            self.assertEqual([im.size for im in imgs], [(504, 504), (504, 504)])
            for sz, pr in zip(((800, 400), (400, 800)), preproc):
                # Center principal point in padded canvas must map exactly to (orig_w/2, orig_h/2)
                inv = invert_da3_intrinsics_to_source(
                    {"fl_x": 504.0, "fl_y": 504.0, "cx": 252.0, "cy": 252.0}, pr
                )
                self.assertEqual((inv["w"], inv["h"]), sz)
                self.assertAlmostEqual(inv["cx"], sz[0] / 2.0, places=1)
                self.assertAlmostEqual(inv["cy"], sz[1] / 2.0, places=1)

    @unittest.skipUnless(HAVE_PANDAS, "pandas unavailable")
    def test_compute_threshold_lodo_matches_e09_artifact(self) -> None:
        from run_routing_study import compute_threshold_lodo

        e09_p = REPO / "benchmarks" / "routing_study" / "e09_routing_study.json"
        if not e09_p.is_file():
            self.skipTest("e09_routing_study.json absent")
        e09 = json.loads(e09_p.read_text(encoding="utf-8"))
        out = compute_threshold_lodo(e09)
        self.assertEqual(out["n_folds"], 13)
        self.assertEqual(out["macro_imc25"], e09["router_lodo"]["macro_imc25"])
        self.assertEqual(out["tie_break"], "lexicographic_smallest_among_exact_ties")

    def test_benchmark_throughput_skips_zero_cached(self) -> None:
        from benchmark_throughput import build_markdown

        fake = {
            "ba_threads": 1,
            "process_res": 504,
            "per_dataset": {
                "a": {"n_images": 10, "timings": {"clean_ba_s": 2.0, "naive_da3_s": 0.0, "da3_candidates_s": 1.0}, "wall_seconds": 5.0, "variants": {"V3_naive_da3": {}}, "clusters": [{"da3_peak_vram_gb": 2.5}]},
                "b": {"n_images": 20, "timings": {"clean_ba_s": 0.0, "naive_da3_s": 4.0, "da3_candidates_s": 2.0}, "wall_seconds": 10.0, "variants": {"V3_naive_da3": {"peak_vram_gb": 3.5}}, "clusters": [{"da3_peak_vram_gb": 3.0}]},
            },
        }
        md = build_markdown(fake)
        self.assertIn("cached (0.0 s)*", md)
        self.assertIn("`1/2` timed", md)
        self.assertIn("**`0.200 s/img`**", md)  # 2.0s / 10 imgs (excludes cached b!)

    @unittest.skipUnless(HAVE_TORCH, "torch unavailable")
    def test_equispaced_test_view_selection_deterministic(self) -> None:
        from train_gsplat_compare import _select_equispaced_test_views

        shared = [f"img_{i:03d}.png" for i in range(40)]
        a = _select_equispaced_test_views(shared, "img_005.png", 10)
        b = _select_equispaced_test_views(shared, "img_005.png", 10)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 10)
        self.assertIn("img_005.png", a)
        self.assertEqual(len(set(a)), 10)


if __name__ == "__main__":
    unittest.main()
