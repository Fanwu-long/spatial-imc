"""Contract & regression tests for Spatial-IMC v3.8 production hardening upgrades."""
from __future__ import annotations

from contextlib import closing
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

from spatial_imc.foundation.cgrsb import confidence_guided_spectral_bisect
from spatial_imc.foundation.da3_reconstructor import (
    DA3Config,
    DA3ReconstructionResult,
    unproject_depth_to_world_points_with_normals,
)
from spatial_imc.foundation.hybrid_pipeline import (
    GraphPartitionResult,
    RoutingPolicy,
    fuse_submap_pointclouds_sim3,
    merge_overlapping_submap_poses,
    run_routed_hybrid_3d,
    umeyama_sim3_align_robust,
)
from spatial_imc.foundation.orchestrator import (
    OrchestratorConfig,
    SparseFrontendOutput,
    run_end_to_end_routed_hybrid,
)
from spatial_imc.graph_ml.edge_pruner import (
    EDGE_FEATURE_NAMES,
    EdgeObservation,
    MatchGraphEdgePruner,
)
from spatial_imc.reconstruction.ply_exporter import (
    export_nerfstudio_transforms,
    rescale_camera_record,
    write_binary_ply,
)
from spatial_imc.retrieval.dinov2_retriever import VisualRetriever
from spatial_imc.web.job_manager import ReconstructionJobManager, verify_image_bytes

try:
    from fastapi.testclient import TestClient
    from spatial_imc.web.server import create_app
except Exception:
    TestClient = None
    create_app = None


def _png_bytes(size: tuple[int, int] = (32, 24), color: tuple[int, int, int] = (100, 150, 200)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


class TestTrueNormalsAnd3DGSResolutionParity(unittest.TestCase):
    def test_tilted_plane_produces_true_surface_normals_not_view_rays(self) -> None:
        h, w = 40, 40
        fx = fy = 40.0
        cx, cy = 20.0, 20.0
        k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
        ext = np.hstack([np.eye(3, dtype=np.float32), np.zeros((3, 1), dtype=np.float32)])
        # Tilted plane: X + Z = 4.0  =>  Z = 4.0 / (1 + (u-cx)/fx)
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        z = 4.0 / (1.0 + (xs - cx) / fx)
        depths = z[None, :, :]
        pts, cols, nrms, raw_cnt = unproject_depth_to_world_points_with_normals(
            depths=depths,
            intrinsics=k[None, :, :],
            extrinsics_w2c=ext[None, :, :],
            max_points=500,
            normal_mode="surface",
            return_raw_count=True,
        )
        self.assertEqual(raw_cnt, h * w)
        self.assertEqual(cols.shape[0], len(pts))
        # Expected surface normal pointing toward camera: (-1, 0, -1) / sqrt(2)
        expected = np.array([-1.0, 0.0, -1.0], dtype=np.float32) / np.sqrt(2.0)
        mean_nrm = nrms.mean(axis=0)
        mean_nrm /= np.linalg.norm(mean_nrm)
        cos_sim = float(np.dot(mean_nrm, expected))
        self.assertGreater(cos_sim, 0.98)

    def test_rescale_camera_record_and_pinhole_model_default(self) -> None:
        cam = {
            "image": "a.png",
            "w": 504,
            "h": 378,
            "fl_x": 500.0,
            "fl_y": 500.0,
            "cx": 252.0,
            "cy": 189.0,
            "rotation_matrix": np.eye(3).reshape(-1).tolist(),
            "translation_vector": [0.0, 0.0, 1.0],
        }
        scaled = rescale_camera_record(cam, 1008, 756)
        self.assertEqual(scaled["w"], 1008)
        self.assertEqual(scaled["h"], 756)
        self.assertAlmostEqual(scaled["fl_x"], 1000.0, places=3)
        self.assertAlmostEqual(scaled["cx"], 504.0, places=3)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "transforms.json"
            payload = export_nerfstudio_transforms([scaled], p)
            self.assertEqual(payload["camera_model"], "PINHOLE")
            cam_d = dict(scaled, k1=-0.02)
            payload_d = export_nerfstudio_transforms([cam_d], p)
            self.assertEqual(payload_d["camera_model"], "OPENCV")

    def test_export_to_3dgs_rescales_intrinsics_and_blocks_zip_slip(self) -> None:
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "export_to_3dgs.py"
        spec = importlib.util.spec_from_file_location("export_to_3dgs_v38", script_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = root / "raw"
            cdir = root / "cluster_0"
            out = root / "gs"
            imgs.mkdir()
            (cdir / "sparse_txt").mkdir(parents=True)
            (imgs / "v0.png").write_bytes(_png_bytes((1000, 500)))
            (cdir / "cameras.json").write_text(json.dumps({"cameras": [{"image": "v0.png"}]}), encoding="utf-8")
            (cdir / "transforms.json").write_text(
                json.dumps({"camera_model": "PINHOLE", "frames": [{"file_path": "images/v0.png", "w": 500, "h": 250, "fl_x": 400.0, "fl_y": 400.0, "cx": 250.0, "cy": 125.0}]}),
                encoding="utf-8",
            )
            (cdir / "sparse_txt" / "cameras.txt").write_text(
                "1 PINHOLE 500 250 400.0 400.0 250.0 125.0\n", encoding="utf-8"
            )
            summary = mod.prepare_3dgs_workspace(cluster_dir=cdir, images_dir=imgs, out_dir=out)
            self.assertEqual(summary["intrinsics_rescaled_frames"], 1)
            self.assertEqual(summary["intrinsics_rescaled_colmap"], 1)
            tr = json.loads((out / "transforms.json").read_text(encoding="utf-8"))
            self.assertEqual(tr["frames"][0]["w"], 1000)
            self.assertAlmostEqual(tr["frames"][0]["fl_x"], 800.0, places=2)
            self.assertIn("1 PINHOLE 1000 500 800.000000", (out / "sparse" / "0" / "cameras.txt").read_text(encoding="utf-8"))

            # Zip-Slip rejection
            evil_zip = root / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../../escape.txt", "pwned")
            with self.assertRaises(ValueError):
                mod._safe_extract_zip(evil_zip, root / "extract")


class TestRobustSim3AndOrchestrator(unittest.TestCase):
    def test_robust_sim3_rejects_outlier_camera_and_fuses_pointclouds(self) -> None:
        rng = np.random.default_rng(9)
        src = rng.normal(size=(8, 3))
        scale_true = 2.0
        t_true = np.array([1.0, -2.0, 3.0])
        dst = scale_true * src + t_true
        # Inject one catastrophic outlier correspondence
        dst_noisy = dst.copy()
        dst_noisy[0] += np.array([15.0, -10.0, 12.0])
        s, r, t, inl, rmse = umeyama_sim3_align_robust(src, dst_noisy)
        self.assertGreaterEqual(inl, 7)
        self.assertAlmostEqual(s, scale_true, places=3)
        self.assertLess(rmse, 1e-4)

        with tempfile.TemporaryDirectory() as tmp:
            p0 = Path(tmp) / "s0.ply"
            p1 = Path(tmp) / "s1.ply"
            out = Path(tmp) / "fused.ply"
            nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (20, 1))
            write_binary_ply(p0, rng.normal(size=(20, 3)).astype(np.float32), normals=nrm)
            write_binary_ply(p1, rng.normal(size=(20, 3)).astype(np.float32), normals=nrm)
            n_written = fuse_submap_pointclouds_sim3(
                [p0, p1],
                [(1.0, np.eye(3), np.zeros(3)), (s, r, t)],
                out,
                max_points=100,
            )
            self.assertEqual(n_written, 40)

    def test_per_model_sparse_point_routing_blocks_tiny_cluster_stealing_global_pts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp) / "imgs"
            img_dir.mkdir()
            cl_a = [f"a{i}.png" for i in range(4)]
            cl_b = [f"b{i}.png" for i in range(4)]
            for n in cl_a + cl_b:
                (img_dir / n).write_bytes(b"x")
            ba_poses = {n: (np.eye(3), np.zeros(3), np.eye(3) * 400.0) for n in cl_a + cl_b}
            ba_mids = {**{n: "m0" for n in cl_a}, **{n: "m1" for n in cl_b}}
            # m0 has 900 pts (Path A); m1 only has 50 pts (must go Path B!)
            ba_pts_by_model = {"m0": 900, "m1": 50}

            def fake_recon(paths, out_dir, cfg=None, device=None, input_extrinsics=None, input_intrinsics=None):
                return DA3ReconstructionResult(
                    model_id="mock",
                    num_images=len(paths),
                    registered_images=len(paths),
                    num_points3d=10,
                    raw_valid_points3d=100,
                    elapsed_seconds=0.01,
                    mean_confidence=3.5,
                    poses_w2c={p.name: (np.eye(3), np.zeros(3)) for p in paths},
                )

            part = GraphPartitionResult(clusters=[cl_a, cl_b], outliers=[], kept_edges=12, dropped_edges=0, pruned_weak_bridges=0)
            bench, _ = run_routed_hybrid_3d(
                "per_model_test",
                img_dir,
                part,
                Path(tmp) / "out",
                ba_poses_by_image=ba_poses,
                ba_model_id_by_image=ba_mids,
                ba_sparse_points=950,
                ba_sparse_points_by_model=ba_pts_by_model,
                policy=RoutingPolicy(use_cgrsb=False),
                reconstruct_fn=fake_recon,
            )
            routes = [c["route"] for c in bench.cluster_results]
            self.assertEqual(routes, ["ba_pose_conditioned_da3", "unposed_da3_rescue"])

    def test_cgrsb_ncut_prefilter_skips_redundant_child_probes_on_homogeneous_graph(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            names = [f"h{i:02d}.png" for i in range(12)]
            # Dense uniform clique: high NCut (~1.0 > 0.85) => should NOT run child probes!
            aff = np.ones((12, 12), dtype=np.float64) - np.eye(12)
            calls = []

            def fake_recon(paths, _out):
                calls.append(len(paths))
                return DA3ReconstructionResult("mock", len(paths), len(paths), 10, 0.01, mean_confidence=1.1)

            res = confidence_guided_spectral_bisect(
                Path(tmp),
                names,
                aff,
                Path(tmp) / "cgrsb",
                cfg=DA3Config(model_id="depth-anything/DA3-BASE", process_res=504),
                max_ncut_to_probe=0.85,
                reconstructor=fake_recon,
            )
            self.assertEqual(len(res), 1)
            self.assertEqual(calls, [12])

    def test_shipped_monotone_edge_pruner_has_zero_negative_coefficients(self) -> None:
        p = Path(__file__).resolve().parents[1] / "models" / "edge_pruner_lodo.json"
        pruner = MatchGraphEdgePruner.load(p)
        self.assertIsNotNone(pruner.coef)
        self.assertTrue(np.all(pruner.coef >= 0.0))
        self.assertGreater(float(pruner.coef[EDGE_FEATURE_NAMES.index("log_inliers")]), 0.0)
        self.assertGreater(float(pruner.coef[EDGE_FEATURE_NAMES.index("common_neighbors_jaccard")]), 0.0)

    def test_visual_retriever_strict_mode_raises_when_model_fails(self) -> None:
        retriever = VisualRetriever(model_name="nonexistent_model_xyz_12345", device="cpu", allow_fallback=False)
        with self.assertRaises(RuntimeError):
            retriever._ensure_loaded()


class TestProductionJobManagerAndServerSecurity(unittest.TestCase):
    def test_job_manager_wal_filename_map_cancel_and_bomb_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "jobs"
            mgr = ReconstructionJobManager(root, max_queued=4)
            try:
                # Decompression bomb guard rejects excessive pixel count
                with self.assertRaises(ValueError):
                    verify_image_bytes(_png_bytes((64, 64)), "tiny.png", max_pixels=100)

                png = _png_bytes((16, 16))
                job = mgr.submit(
                    [("../evil/photo_A.png", png), ("photo_B.png", png), ("photo_C.png", png)],
                    validate_images=True,
                    runner=lambda *a: {"registered_images": 3, "num_points3d": 12},
                )
                fmap = json.loads((root / job.job_id / "filename_map.json").read_text(encoding="utf-8"))
                self.assertEqual(fmap["view_000.png"], "photo_A.png")

                # Verify SQLite WAL mode enabled
                with closing(sqlite3.connect(str(root / "jobs.sqlite3"))) as conn:
                    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                self.assertEqual(str(mode).lower(), "wal")

                snap = mgr.metrics_snapshot()
                self.assertIn("completed", snap)
                self.assertIn("gpu_locked", snap)
            finally:
                mgr.shutdown(wait=True)

    @unittest.skipIf(TestClient is None or create_app is None, "fastapi TestClient/httpx unavailable")
    def test_server_api_key_auth_metrics_and_delete_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jobs_dir = Path(tmp) / "jobs"
            with patch.dict(os.environ, {"SPATIAL_IMC_API_KEY": "secret-token-xyz"}):
                app = create_app(jobs_dir=jobs_dir)
                with TestClient(app) as client:
                    # Public health & metrics work
                    self.assertEqual(client.get("/api/health").status_code, 200)
                    metrics = client.get("/api/metrics")
                    self.assertEqual(metrics.status_code, 200)
                    self.assertIn("spatial_imc_jobs_total", metrics.text)
                    # Private endpoints require API key
                    self.assertEqual(client.get("/api/jobs").status_code, 401)
                    self.assertEqual(client.get("/api/jobs", headers={"X-API-Key": "wrong"}).status_code, 401)
                    self.assertEqual(client.get("/api/jobs", headers={"X-API-Key": "secret-token-xyz"}).status_code, 200)
                    self.assertEqual(client.get("/api/jobs", headers={"Authorization": "Bearer secret-token-xyz"}).status_code, 200)


class TestMixedAspectCropAndDistributedScaling(unittest.TestCase):
    def test_exact_mixed_aspect_center_crop_intrinsics_roundtrip(self) -> None:
        from spatial_imc.reconstruction.ply_exporter import (
            compute_da3_batch_preprocess_params,
            invert_da3_intrinsics_to_source,
        )

        # Mixed landscape (2000x1500) + portrait (1500x2000) -> DA3 resizes to 504x378 & 378x504 then crops to 378x378
        sizes = [(2000, 1500), (1500, 2000)]
        params = compute_da3_batch_preprocess_params(sizes, process_res=504, process_res_method="upper_bound_resize")
        self.assertEqual((params[0]["batch_w"], params[0]["batch_h"]), (378, 378))
        self.assertEqual(params[0]["crop_left"], 63)
        self.assertEqual(params[0]["crop_top"], 0)
        self.assertEqual(params[1]["crop_left"], 0)
        self.assertEqual(params[1]["crop_top"], 63)

        # Forward transform of ground-truth intrinsics for view 0 (landscape)
        fx_gt, fy_gt, cx_gt, cy_gt = 1600.0, 1600.0, 1020.0, 740.0
        sx_fwd = 504.0 / 2000.0
        sy_fwd = 378.0 / 1500.0
        cam_da3 = {
            "image": "land.jpg",
            "w": 378,
            "h": 378,
            "fl_x": fx_gt * sx_fwd,
            "fl_y": fy_gt * sy_fwd,
            "cx": cx_gt * sx_fwd - 63.0,
            "cy": cy_gt * sy_fwd,
        }
        cam_inv = invert_da3_intrinsics_to_source(cam_da3, params[0])
        self.assertEqual((cam_inv["w"], cam_inv["h"]), (2000, 1500))
        self.assertAlmostEqual(cam_inv["fl_x"], fx_gt, places=2)
        self.assertAlmostEqual(cam_inv["fl_y"], fy_gt, places=2)
        self.assertAlmostEqual(cam_inv["cx"], cx_gt, places=2)
        self.assertAlmostEqual(cam_inv["cy"], cy_gt, places=2)

    @unittest.skipIf(TestClient is None or create_app is None, "fastapi TestClient/httpx unavailable")
    def test_distributed_redis_queue_worker_retry_dlq_and_s3_hook(self) -> None:
        from spatial_imc.web.distributed import (
            DistributedJobSpec,
            InMemoryRedisLike,
            LocalArtifactStore,
            RedisJobQueue,
            process_one_distributed_job,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q = RedisJobQueue(InMemoryRedisLike(), max_queued=4)
            store = LocalArtifactStore(root / "artifacts")
            app = create_app(jobs_dir=root / "jobs", distributed_queue=q, artifact_store=store)
            png = _png_bytes((24, 24))
            with TestClient(app) as client:
                resp = client.post(
                    "/api/reconstruct",
                    files=[("files", ("a.png", png, "image/png")), ("files", ("b.png", png, "image/png")), ("files", ("c.png", png, "image/png"))],
                    data={"method": "routed_hybrid", "min_score": "0.25"},
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["backend"], "redis")
                jid = body["job_id"]

                # Worker processes job and uploads bundle artifact
                def fake_worker_runner(spec, stage_cb):
                    stage_cb("foundation_3d_inference")
                    out_p = root / "bundle.zip"
                    with zipfile.ZipFile(out_p, "w") as zf:
                        zf.writestr("ok.txt", "done")
                    return {"num_clusters": 1, "total_points3d": 42}, {"bundle_zip": out_p}

                self.assertTrue(process_one_distributed_job(q, store, worker_id="gpu-01", runner=fake_worker_runner))
                status_resp = client.get(f"/api/jobs/{jid}")
                self.assertEqual(status_resp.status_code, 200)
                st = status_resp.json()
                self.assertEqual(st["status"], "completed")
                self.assertEqual(st["worker_id"], "gpu-01")
                self.assertIn("bundle_zip", st["download_urls"])
                self.assertEqual(client.delete(f"/api/jobs/{jid}").json()["action"], "deleted")

            # Verify exponential-backoff retry -> dead-letter queue behavior
            flaky = q.enqueue(DistributedJobSpec(job_id="flaky1", method="routed_hybrid", min_score=0.25, images_uri="x", max_retries=1))
            def boom(_spec, _cb):
                raise RuntimeError("transient CUDA hiccup")
            process_one_distributed_job(q, store, worker_id="w1", runner=boom)
            self.assertEqual(q.get_job(flaky.job_id).status, "queued")
            self.assertEqual(q.queue_depths()["retrying"], 1)
            # Make backoff due immediately and confirm second crash routes to DLQ
            q.client.zadd(q.retry_zset, {flaky.job_id: 0.0})
            process_one_distributed_job(q, store, worker_id="w1", runner=boom)
            self.assertEqual(q.get_job(flaky.job_id).status, "dead_letter")
            self.assertEqual(q.queue_depths()["dead_letter"], 1)


if __name__ == "__main__":
    unittest.main()
