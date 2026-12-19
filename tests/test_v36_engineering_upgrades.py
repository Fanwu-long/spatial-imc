"""Contract tests for Spatial-IMC v3.6 engineering & algorithm upgrades.

Covers:
  - Iterative Tarjan bridge finder on deep 2,500-node chains (no RecursionError)
  - Topology-aware Fiedler spectral splitting for ``max_cluster_size``
  - Path A skips redundant CGRSB probes; Path B reuses CGRSB DA3 outputs
  - Voxel-grid downsampling, view-consistent normals, Nerfstudio transforms.json & COLMAP text export
  - Unified end-to-end orchestrator (LODO connectivity-safe pruner + Path A/B + multi-cluster bundle.zip)
  - SQLite-persisted JobManager restart recovery, image verification, multi-cluster artifacts & atomic queueing
"""
from __future__ import annotations

from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
import zipfile

import numpy as np
from PIL import Image

from spatial_imc.foundation.da3_reconstructor import (
    DA3Config,
    DA3ReconstructionResult,
    unproject_depth_to_world_points_with_normals,
)
from spatial_imc.foundation.hybrid_pipeline import (
    GraphPartitionResult,
    RoutingPolicy,
    _find_bridges,
    merge_overlapping_submap_poses,
    partition_match_graph_to_clusters,
    run_routed_hybrid_3d,
    split_cluster_with_overlap,
    transform_points_sim3,
    umeyama_sim3_align,
)
from spatial_imc.foundation.orchestrator import (
    OrchestratorConfig,
    SparseFrontendOutput,
    compute_capture_qa,
    run_end_to_end_routed_hybrid,
)
from spatial_imc.graph_ml.edge_pruner import EdgeObservation
from spatial_imc.reconstruction.ply_exporter import (
    export_colmap_text_model,
    export_nerfstudio_transforms,
    voxel_downsample_pointcloud,
    write_binary_ply,
)
from spatial_imc.web.job_manager import ReconstructionJobManager, verify_image_bytes


def _make_png_bytes(color: tuple[int, int, int] = (120, 180, 240)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buf, format="PNG")
    return buf.getvalue()


class TestGraphAndRoutingUpgrades(unittest.TestCase):
    def test_iterative_tarjan_handles_2500_node_chain_without_recursion_error(self) -> None:
        n = 2500
        nodes = [f"v{i:04d}" for i in range(n)]
        adj: dict[str, set[str]] = {u: set() for u in nodes}
        for i in range(n - 1):
            adj[nodes[i]].add(nodes[i + 1])
            adj[nodes[i + 1]].add(nodes[i])
        bridges = _find_bridges(nodes, adj)
        self.assertEqual(len(bridges), n - 1)

    def test_spectral_max_cluster_size_preserves_spatial_cliques_over_filename_order(self) -> None:
        # Interleave filenames so alphabetical slicing would mix both cliques!
        clique_a = [f"img_{2 * i:02d}.jpg" for i in range(5)]
        clique_b = [f"img_{2 * i + 1:02d}.jpg" for i in range(5)]
        all_imgs = sorted(clique_a + clique_b)

        edges: list[tuple[str, str]] = []
        scores: list[float] = []
        for grp in (clique_a, clique_b):
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    edges.append((grp[i], grp[j]))
                    scores.append(0.95)
        # Weak inter-clique tie kept above threshold so it starts as one 10-node component
        edges.append((clique_a[0], clique_b[0]))
        scores.append(0.85)
        edges.append((clique_a[1], clique_b[1]))
        scores.append(0.85)

        part = partition_match_graph_to_clusters(
            all_imgs,
            edges,
            scores,
            score_threshold=0.50,
            prune_weak_bridges=False,
            min_cluster_size=3,
            max_cluster_size=6,
        )
        self.assertEqual(len(part.clusters), 2)
        self.assertEqual({tuple(sorted(c)) for c in part.clusters}, {tuple(clique_a), tuple(clique_b)})

    def test_path_a_skips_redundant_cgrsb_probes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp) / "imgs"
            img_dir.mkdir()
            names = [f"t{i:02d}.png" for i in range(12)]
            for n in names:
                (img_dir / n).write_bytes(b"fake")

            ba_poses = {
                n: (np.eye(3, dtype=np.float64), np.array([float(i), 0.0, 1.0]), np.eye(3) * 400.0)
                for i, n in enumerate(names)
            }
            edges = {(names[i], names[i + 1]): 0.9 for i in range(len(names) - 1)}
            calls: list[bool] = []

            def fake_recon(paths, out_dir, cfg=None, device=None, input_extrinsics=None, input_intrinsics=None):
                calls.append(input_extrinsics is not None)
                return DA3ReconstructionResult(
                    model_id="mock",
                    num_images=len(paths),
                    registered_images=len(paths),
                    num_points3d=500,
                    raw_valid_points3d=5000,
                    elapsed_seconds=0.1,
                    mean_confidence=1.2,  # Low conf would trigger CGRSB if Path A didn't bypass it!
                    poses_w2c={p.name: (np.eye(3), np.zeros(3)) for p in paths},
                )

            part = GraphPartitionResult(clusters=[names], outliers=[], kept_edges=11, dropped_edges=0, pruned_weak_bridges=0)
            bench, _ = run_routed_hybrid_3d(
                "textured_12",
                img_dir,
                part,
                Path(tmp) / "out",
                edge_weights=edges,
                ba_poses_by_image=ba_poses,
                ba_sparse_points=600,
                policy=RoutingPolicy(use_cgrsb=True),
                reconstruct_fn=fake_recon,
            )
            # Exactly ONE pose-conditioned call — zero wasted CGRSB unposed probes!
            self.assertEqual(calls, [True])
            self.assertEqual(bench.cluster_results[0]["route"], "ba_pose_conditioned_da3")


class TestVoxelSamplingAnd3DGSExport(unittest.TestCase):
    def test_voxel_downsampling_and_normals_unprojection(self) -> None:
        h, w = 20, 20
        k = np.array([[20.0, 0.0, 10.0], [0.0, 20.0, 10.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        ext = np.hstack([np.eye(3), np.zeros((3, 1))])
        depths = np.full((2, h, w), 3.0, dtype=np.float64)
        imgs = np.full((2, h, w, 3), 200, dtype=np.uint8)
        pts, cols, nrms = unproject_depth_to_world_points_with_normals(
            depths=depths,
            intrinsics=np.stack([k, k], axis=0),
            extrinsics_w2c=np.stack([ext, ext], axis=0),
            images_rgb=imgs,
            max_points=120,
            sampling_method="voxel",
        )
        self.assertGreater(len(pts), 0)
        self.assertLessEqual(len(pts), 120)
        self.assertEqual(cols.shape, (len(pts), 3))
        self.assertEqual(nrms.shape, (len(pts), 3))
        # Normals should be unit vectors pointing back toward camera origin (-Z direction)
        norms = np.linalg.norm(nrms, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-4)
        self.assertTrue(np.all(nrms[:, 2] < 0.0))

    def test_nerfstudio_transforms_and_colmap_text_export(self) -> None:
        cams = [
            {
                "image": "view_000.png",
                "w": 504,
                "h": 378,
                "fl_x": 500.0,
                "fl_y": 500.0,
                "cx": 252.0,
                "cy": 189.0,
                "rotation_matrix": np.eye(3).reshape(-1).tolist(),
                "translation_vector": [0.0, 0.0, 2.0],
            }
        ]
        pts = np.array([[0.1, 0.2, 3.0], [-0.4, 0.5, 4.0]])
        cols = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            t_path = Path(tmp) / "transforms.json"
            payload = export_nerfstudio_transforms(cams, t_path)
            self.assertEqual(len(payload["frames"]), 1)
            m = np.asarray(payload["frames"][0]["transform_matrix"])
            self.assertEqual(m.shape, (4, 4))
            # Camera center in world is -R^T t = (0, 0, -2); Y/Z columns flipped to OpenGL
            np.testing.assert_allclose(m[:3, 3], [0.0, 0.0, -2.0], atol=1e-5)
            np.testing.assert_allclose(np.diag(m[:3, :3]), [1.0, -1.0, -1.0], atol=1e-5)

            txt_paths = export_colmap_text_model(cams, pts, cols, Path(tmp) / "sparse_txt")
            self.assertIn("PINHOLE 504 378", Path(txt_paths["cameras_txt"]).read_text(encoding="utf-8"))
            self.assertIn("view_000.png", Path(txt_paths["images_txt"]).read_text(encoding="utf-8"))
            self.assertIn("255 0 0", Path(txt_paths["points3d_txt"]).read_text(encoding="utf-8"))

        # Direct voxel_downsample_pointcloud check on dense cloud
        rng = np.random.default_rng(0)
        dense = rng.uniform(-1.0, 1.0, size=(5000, 3))
        ds_pts, _, _ = voxel_downsample_pointcloud(dense, max_points=300)
        self.assertGreater(len(ds_pts), 50)
        self.assertLessEqual(len(ds_pts), 300)


class TestUnifiedOrchestratorAndPersistence(unittest.TestCase):
    def test_end_to_end_orchestrator_multi_cluster_lodo_and_zip_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp) / "scene"
            out_dir = Path(tmp) / "out"
            img_dir.mkdir()
            scene_a = [f"a_{i}.png" for i in range(4)]
            scene_b = [f"b_{i}.png" for i in range(4)]
            for n in scene_a + scene_b:
                (img_dir / n).write_bytes(_make_png_bytes())

            def fake_frontend(_ds, _idir, _names, _wdir, _cfg):
                obs = []
                # Strong intra-scene edges for A and B
                for grp in (scene_a, scene_b):
                    for i in range(len(grp)):
                        for j in range(i + 1, len(grp)):
                            obs.append(
                                EdgeObservation(
                                    dataset="mock",
                                    image0=grp[i],
                                    image1=grp[j],
                                    raw_matches=220,
                                    inliers=180,
                                    conf_mean=0.88,
                                    conf_median=0.90,
                                    conf_p90=0.97,
                                    conf_std=0.05,
                                    spatial_spread_0=0.70,
                                    spatial_spread_1=0.72,
                                    visual_cosine=0.88,
                                    geom_config=2,
                                )
                            )
                # Weak cross-scene doppelganger edge (should be dropped by LODO pruner)
                obs.append(
                    EdgeObservation(
                        dataset="mock",
                        image0="a_0.png",
                        image1="b_0.png",
                        raw_matches=20,
                        inliers=12,
                        conf_mean=0.28,
                        conf_median=0.25,
                        conf_p90=0.38,
                        conf_std=0.12,
                        spatial_spread_0=0.05,
                        spatial_spread_1=0.06,
                        visual_cosine=0.10,
                        geom_config=4,
                    )
                )
                # Only Scene A has coherent BA poses (Path A); Scene B collapses to Path B!
                ba_poses = {
                    n: (np.eye(3), np.array([float(i), 0.0, 1.0]), np.eye(3) * 400.0)
                    for i, n in enumerate(scene_a)
                }
                ba_mids = {n: "ba_model_0" for n in scene_a}
                return SparseFrontendOutput(
                    frontend_mode="aliked_lightglue_ba",
                    edges=[(e.image0, e.image1) for e in obs],
                    edge_weights={(e.image0, e.image1): 0.8 for e in obs},
                    edge_observations=obs,
                    ba_poses_by_image=ba_poses,
                    ba_model_id_by_image=ba_mids,
                    ba_sparse_points=800,
                )

            def fake_recon(paths, c_out, cfg=None, device=None, input_extrinsics=None, input_intrinsics=None):
                c_out.mkdir(parents=True, exist_ok=True)
                ply = c_out / "model.ply"
                cams = c_out / "cameras.json"
                tr = c_out / "transforms.json"
                pc = c_out / "pointcloud.json"
                write_binary_ply(ply, np.zeros((10, 3), dtype=np.float32))
                cams.write_text(json.dumps({"cameras": []}), encoding="utf-8")
                tr.write_text(json.dumps({"frames": []}), encoding="utf-8")
                pc.write_text(json.dumps({"points": [], "colors": [], "cameras": []}), encoding="utf-8")
                return DA3ReconstructionResult(
                    model_id="mock-da3",
                    num_images=len(paths),
                    registered_images=len(paths),
                    num_points3d=10,
                    raw_valid_points3d=100,
                    elapsed_seconds=0.05,
                    mean_confidence=4.0,
                    ply_path=str(ply),
                    cameras_path=str(cams),
                    transforms_path=str(tr),
                    pointcloud_path=str(pc),
                    poses_w2c={p.name: (np.eye(3), np.zeros(3)) for p in paths},
                )

            res = run_end_to_end_routed_hybrid(
                "mixed_ab",
                img_dir,
                out_dir,
                cfg=OrchestratorConfig(method="routed_hybrid", use_cgrsb=False),
                sparse_frontend_fn=fake_frontend,
                reconstruct_fn=fake_recon,
            )
            self.assertEqual(res.frontend_mode, "aliked_lightglue_ba")
            self.assertTrue(res.pruner_applied)
            self.assertEqual(res.benchmark.num_clusters, 2)
            routes = {r["route"] for r in res.benchmark.cluster_results}
            self.assertEqual(routes, {"ba_pose_conditioned_da3", "unposed_da3_rescue"})
            self.assertIsNotNone(res.bundle_zip_path)
            with zipfile.ZipFile(res.bundle_zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("manifest.json", names)
                self.assertIn("cluster_0/model.ply", names)
                self.assertIn("cluster_1/model.ply", names)
                self.assertIn("cluster_0/transforms.json", names)
                self.assertIn("cluster_1/transforms.json", names)

    def test_sqlite_job_persistence_image_validation_and_multi_cluster_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp) / "jobs"
            mgr = ReconstructionJobManager(work_root, max_queued=2)

            # 1. Image verification rejects spoofed non-image bytes
            with self.assertRaises(ValueError):
                verify_image_bytes(b"not an image at all", "evil.png")
            with self.assertRaises(ValueError):
                mgr.submit(
                    [("a.png", b"bad"), ("b.png", b"bad"), ("c.png", b"bad")],
                    validate_images=True,
                    runner=lambda *a: {},
                )

            # 2. Valid images succeed with multi-cluster outputs & persist to SQLite
            png = _make_png_bytes()

            def multi_runner(img_dir, out_dir, method, min_score, update_stage):
                c0_ply = out_dir / "c0.ply"
                c1_ply = out_dir / "c1.ply"
                write_binary_ply(c0_ply, np.zeros((4, 3), dtype=np.float32))
                write_binary_ply(c1_ply, np.ones((5, 3), dtype=np.float32))
                return {
                    "registered_images": 3,
                    "num_points3d": 9,
                    "frontend_mode": "aliked_lightglue_ba",
                    "ply_path": str(c0_ply),
                    "clusters": [
                        {"cluster": "cluster_0", "route": "ba_pose_conditioned_da3", "num_images": 2, "exported_points3d": 4, "ply_path": str(c0_ply)},
                        {"cluster": "cluster_1", "route": "unposed_da3_rescue", "num_images": 1, "exported_points3d": 5, "ply_path": str(c1_ply)},
                    ],
                }

            job = mgr.submit(
                [("v0.png", png), ("v1.png", png), ("v2.png", png)],
                validate_images=True,
                runner=multi_runner,
            )
            for _ in range(50):
                cur = mgr.get_job(job.job_id)
                if cur and cur.status in ("completed", "failed"):
                    break
                time.sleep(0.02)
            self.assertEqual(mgr.get_job(job.job_id).status, "completed")
            self.assertIsNotNone(mgr.get_cluster_artifact_path(job.job_id, 0, "ply"))
            self.assertIsNotNone(mgr.get_cluster_artifact_path(job.job_id, 1, "ply"))
            self.assertIsNone(mgr.get_cluster_artifact_path(job.job_id, 2, "ply"))

            # Inject a synthetic stranded "running" job into SQLite to test restart recovery
            with closing(sqlite3.connect(str(work_root / "jobs.sqlite3"))) as conn:
                stranded = json.dumps(
                    {
                        "job_id": "stranded001",
                        "status": "running",
                        "stage": "foundation_3d_inference",
                        "method": "routed_hybrid",
                        "num_images": 4,
                        "min_score": 0.25,
                        "created_at_utc": "2026-12-19T00:00:00+00:00",
                    }
                )
                conn.execute(
                    "INSERT INTO jobs (job_id, created_at_utc, status, payload_json) VALUES (?, ?, ?, ?)",
                    ("stranded001", "2026-12-19T00:00:00+00:00", "running", stranded),
                )
                conn.commit()

            # 3. Simulate server restart by instantiating a brand new JobManager on same work_root
            mgr.shutdown(wait=True)
            mgr2 = ReconstructionJobManager(work_root, max_queued=2)
            try:
                reloaded = mgr2.get_job(job.job_id)
                self.assertIsNotNone(reloaded)
                self.assertEqual(reloaded.status, "completed")
                self.assertEqual(reloaded.to_public_dict()["num_clusters"], 2)
                self.assertEqual(mgr2.get_job("stranded001").status, "failed")
                self.assertEqual(mgr2.get_job("stranded001").stage, "interrupted")
            finally:
                mgr2.shutdown(wait=True)

    def test_atomic_queue_admission_blocks_concurrent_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = ReconstructionJobManager(Path(tmp), max_queued=2)
            gate = threading.Event()
            results: list[str] = []
            lock = threading.Lock()

            def slow_runner(*_args):
                gate.wait(timeout=2.0)
                return {"registered_images": 3, "num_points3d": 10}

            def attempt():
                try:
                    mgr.submit([("a.png", b"1"), ("b.png", b"2"), ("c.png", b"3")], runner=slow_runner)
                    with lock:
                        results.append("ok")
                except RuntimeError:
                    with lock:
                        results.append("full")

            threads = [threading.Thread(target=attempt) for _ in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            gate.set()
            mgr.shutdown(wait=True)
            self.assertEqual(results.count("ok"), 2)
            self.assertEqual(results.count("full"), 4)


class TestV37ReflectionUpgrades(unittest.TestCase):
    def test_umeyama_sim3_and_overlapping_submap_pose_fusion(self) -> None:
        rng = np.random.default_rng(123)
        # Ground-truth 10 cameras arranged in non-coplanar 3D arc
        gt_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for i in range(10):
            ang = 0.25 * i
            r_gt = np.array(
                [
                    [np.cos(ang), 0.0, np.sin(ang)],
                    [0.0, 1.0, 0.0],
                    [-np.sin(ang), 0.0, np.cos(ang)],
                ],
                dtype=np.float64,
            )
            c_gt = np.array([np.cos(ang) * 4.0, 0.4 * (i % 3) - 0.3, np.sin(ang) * 4.0 + 1.0])
            gt_poses[f"v{i:02d}.jpg"] = (r_gt, -r_gt @ c_gt)

        # Submap 0 covers v00..v06; Submap 1 covers v03..v09 (4 overlapping views) under an unknown Sim(3)
        sub0 = {f"v{i:02d}.jpg": gt_poses[f"v{i:02d}.jpg"] for i in range(7)}
        true_scale = 2.75
        theta = 0.7
        r_sim = np.array(
            [[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]]
        )
        t_sim = np.array([3.2, -1.5, 4.8])

        # Build Submap 1 in distorted frame: c_gt = true_scale * (r_sim @ c_sub) + t_sim
        sub1: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for i in range(3, 10):
            name = f"v{i:02d}.jpg"
            r_gt, t_gt = gt_poses[name]
            c_gt = -r_gt.T @ t_gt
            c_sub = (r_sim.T @ (c_gt - t_sim)) / true_scale
            r_sub = r_gt @ r_sim
            sub1[name] = (r_sub, -r_sub @ c_sub)

        merged, reports = merge_overlapping_submap_poses([sub0, sub1])
        self.assertEqual(len(merged), 10)
        self.assertTrue(reports[1]["aligned"])
        self.assertEqual(reports[1]["overlap_views"], 4)
        self.assertAlmostEqual(reports[1]["scale"], true_scale, places=4)
        self.assertLess(reports[1]["rmse"], 1e-6)

        for name, (r_gt, t_gt) in gt_poses.items():
            r_m, t_m = merged[name]
            np.testing.assert_allclose(r_m, r_gt, atol=1e-5)
            np.testing.assert_allclose(-r_m.T @ t_m, -r_gt.T @ t_gt, atol=1e-5)

        # Point transform consistency check
        pts_sub = rng.normal(size=(20, 3))
        s_est, r_est, t_est = reports[1]["sim3"]
        pts_aligned = transform_points_sim3(pts_sub, s_est, r_est, t_est)
        pts_expected = true_scale * (pts_sub @ r_sim.T) + t_sim[None, :]
        np.testing.assert_allclose(pts_aligned, pts_expected, atol=1e-5)

        # Direct umeyama validation error on <3 points
        with self.assertRaises(ValueError):
            umeyama_sim3_align(np.zeros((2, 3)), np.zeros((2, 3)))

    def test_split_cluster_with_overlap_guarantees_shared_views(self) -> None:
        names = [f"c_{i:02d}.jpg" for i in range(16)]
        edge_map: dict[tuple[str, str], float] = {}
        # Dense overlapping ring-band graph (each view connected to next 3 neighbors)
        for i in range(16):
            for step in (1, 2, 3):
                j = i + step
                if j < 16:
                    edge_map[(names[i], names[j])] = 0.9
        chunks = split_cluster_with_overlap(names, edge_map, max_cluster_size=11, overlap_size=4)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(len(c) <= 11 for c in chunks))
        shared = set(chunks[0]) & set(chunks[1])
        self.assertGreaterEqual(len(shared), 3)

    def test_capture_qa_flags_bridges_weak_views_and_outliers(self) -> None:
        names = ["a0.jpg", "a1.jpg", "a2.jpg", "b0.jpg", "b1.jpg", "b2.jpg", "outlier.jpg"]
        edges = [
            ("a0.jpg", "a1.jpg"), ("a1.jpg", "a2.jpg"), ("a0.jpg", "a2.jpg"),
            ("b0.jpg", "b1.jpg"), ("b1.jpg", "b2.jpg"), ("b0.jpg", "b2.jpg"),
            ("a2.jpg", "b0.jpg"),  # single fragile bridge
        ]
        scores = [0.95] * len(edges)
        part = GraphPartitionResult(
            clusters=[names[:6]], outliers=["outlier.jpg"], kept_edges=len(edges), dropped_edges=0, pruned_weak_bridges=0
        )
        qa = compute_capture_qa(names, edges, scores, part, score_threshold=0.45)
        self.assertIn(qa["status"], ("warning", "critical"))
        self.assertEqual(qa["bridge_count"], 1)
        self.assertIn("a2.jpg", qa["weak_cameras"])
        self.assertIn("b0.jpg", qa["weak_cameras"])
        self.assertEqual(qa["isolated_outliers"], ["outlier.jpg"])
        self.assertGreaterEqual(len(qa["recommendations"]), 2)

    def test_export_to_3dgs_bridge_filters_outliers_and_copies_assets(self) -> None:
        import importlib.util

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "export_to_3dgs.py"
        spec = importlib.util.spec_from_file_location("export_to_3dgs", script_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = root / "raw_imgs"
            cdir = root / "cluster_0"
            out = root / "gs_ready"
            imgs.mkdir()
            (cdir / "sparse_txt").mkdir(parents=True)
            for name in ("good_0.png", "good_1.png", "stray_outlier.png"):
                (imgs / name).write_bytes(_make_png_bytes())
            (cdir / "cameras.json").write_text(
                json.dumps({"cameras": [{"image": "good_0.png"}, {"image": "good_1.png"}]}),
                encoding="utf-8",
            )
            (cdir / "transforms.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
            write_binary_ply(cdir / "model.ply", np.zeros((5, 3), dtype=np.float32))
            for fname in ("cameras.txt", "images.txt", "points3D.txt"):
                (cdir / "sparse_txt" / fname).write_text("# mock\n", encoding="utf-8")

            summary = mod.prepare_3dgs_workspace(cluster_dir=cdir, images_dir=imgs, out_dir=out)
            self.assertEqual(summary["copied_images"], 2)
            self.assertTrue((out / "images" / "good_0.png").is_file())
            self.assertFalse((out / "images" / "stray_outlier.png").exists())
            self.assertTrue(summary["has_transforms"])
            self.assertTrue(summary["has_dense_ply"])
            self.assertTrue(summary["has_colmap_sparse"])


if __name__ == "__main__":
    unittest.main()
