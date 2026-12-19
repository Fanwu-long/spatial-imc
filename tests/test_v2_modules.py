"""Unit tests for Spatial-IMC v2.0 retrieval, LODO edge pruner, PLY exporter, and async job manager."""
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from spatial_imc.graph_ml.edge_pruner import (
    EDGE_FEATURE_NAMES,
    EdgeObservation,
    MatchGraphEdgePruner,
    build_edge_feature_matrix,
    evaluate_lodo_cv,
)
from spatial_imc.reconstruction.ply_exporter import write_ascii_ply
from spatial_imc.retrieval.dinov2_retriever import select_topk_pairs
from spatial_imc.web.job_manager import ReconstructionJobManager


class RetrievalTests(unittest.TestCase):
    def test_select_topk_pairs_exhaustive_and_bounded(self):
        rng = np.random.default_rng(7)
        emb = rng.normal(size=(40, 16)).astype(np.float32)
        names = [f"img_{i:02d}.jpg" for i in range(40)]
        pairs, sim = select_topk_pairs(emb, names, top_k=5, exhaustive_below=10)
        self.assertEqual(sim.shape, (40, 40))
        self.assertGreater(len(pairs), 0)
        self.assertLess(len(pairs), 40 * 39 // 2)
        self.assertTrue(all(p.idx0 < p.idx1 for p in pairs))

        small_pairs, _ = select_topk_pairs(emb[:6], names[:6], top_k=2, min_similarity=-1.0, exhaustive_below=10)
        self.assertEqual(len(small_pairs), 15)


class EdgePrunerTests(unittest.TestCase):
    def _synthetic_edges(self):
        rng = np.random.default_rng(42)
        edges = []
        for ds in ("ds_a", "ds_b", "ds_c"):
            for i in range(25):
                # Positive same-scene edge: higher inliers, conf, visual cosine
                edges.append(
                    EdgeObservation(
                        dataset=ds, image0=f"p{i}", image1=f"p{(i+1)%25}",
                        raw_matches=int(rng.integers(120, 350)),
                        inliers=int(rng.integers(80, 260)),
                        conf_mean=float(rng.uniform(0.65, 0.92)),
                        conf_median=float(rng.uniform(0.68, 0.94)),
                        conf_p90=float(rng.uniform(0.85, 0.98)),
                        conf_std=0.08,
                        spatial_spread_0=float(rng.uniform(0.4, 0.8)),
                        spatial_spread_1=float(rng.uniform(0.4, 0.8)),
                        visual_cosine=float(rng.uniform(0.55, 0.92)),
                        geom_config=2,
                        same_scene=1,
                    )
                )
                # Negative cross-scene edge
                edges.append(
                    EdgeObservation(
                        dataset=ds, image0=f"p{i}", image1=f"q{i}",
                        raw_matches=int(rng.integers(15, 50)),
                        inliers=int(rng.integers(12, 28)),
                        conf_mean=float(rng.uniform(0.25, 0.48)),
                        conf_median=float(rng.uniform(0.25, 0.45)),
                        conf_p90=float(rng.uniform(0.40, 0.65)),
                        conf_std=0.14,
                        spatial_spread_0=float(rng.uniform(0.05, 0.25)),
                        spatial_spread_1=float(rng.uniform(0.05, 0.25)),
                        visual_cosine=float(rng.uniform(0.05, 0.35)),
                        geom_config=4,
                        same_scene=0,
                    )
                )
        return edges

    def test_lodo_cv_and_serialization(self):
        edges = self._synthetic_edges()
        X = build_edge_feature_matrix(edges)
        self.assertEqual(X.shape, (len(edges), len(EDGE_FEATURE_NAMES)))
        y = np.asarray([e.same_scene for e in edges])

        report = evaluate_lodo_cv(edges)
        self.assertGreater(report["oof_roc_auc"], 0.95)
        self.assertEqual(report["n_datasets"], 3)

        model = MatchGraphEdgePruner(threshold=0.5).fit(X, y)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pruner.json"
            model.save(p)
            loaded = MatchGraphEdgePruner.load(p)
            np.testing.assert_allclose(model.predict_proba(X), loaded.predict_proba(X), atol=1e-7)


class PlyAndJobManagerTests(unittest.TestCase):
    def test_write_ascii_ply(self):
        with tempfile.TemporaryDirectory() as tmp:
            ply = Path(tmp) / "scene.ply"
            pts = np.array([[0.0, 1.0, 2.0], [3.5, -1.2, 0.4]])
            cols = np.array([[255, 0, 128], [10, 20, 30]], dtype=np.uint8)
            n = write_ascii_ply(ply, pts, cols)
            self.assertEqual(n, 2)
            text = ply.read_text(encoding="utf-8")
            self.assertIn("element vertex 2", text)
            self.assertIn("255 0 128", text)

    def test_async_job_manager_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = ReconstructionJobManager(Path(tmp))

            def fake_runner(img_dir, out_dir, method, min_score, update_stage):
                update_stage("exporting_ply")
                ply = out_dir / "scene.ply"
                write_ascii_ply(ply, np.zeros((3, 3)))
                return {
                    "registered_images": 3,
                    "num_points3d": 3,
                    "mean_reprojection_error": 0.45,
                    "ply_path": str(ply),
                }

            imgs = [(f"v{i}.png", b"fakebytes") for i in range(3)]
            job = mgr.submit(imgs, method="aliked_lightglue", min_score=0.25, runner=fake_runner)
            for _ in range(50):
                cur = mgr.get_job(job.job_id)
                if cur.status in ("completed", "failed"):
                    break
                time.sleep(0.02)
            pub = mgr.get_job(job.job_id).to_public_dict()
            self.assertEqual(pub["status"], "completed")
            self.assertTrue(pub["has_ply"])
            self.assertEqual(pub["num_points3d"], 3)
            mgr.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
