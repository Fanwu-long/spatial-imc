"""Unit tests for the Spatial-IMC FastAPI backend and static frontend."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    from spatial_imc.web.server import DEFAULT_RUNS_DIR, create_app
except Exception:
    create_app = None
    DEFAULT_RUNS_DIR = None

try:
    from fastapi.testclient import TestClient
    import httpx  # noqa: F401
except Exception:
    TestClient = None


MOCK_RUNTIME = {
    "python": "3.11.0",
    "torch": "2.6.0",
    "cuda_available": False,
    "gpu_name": None,
    "pycolmap": "3.13.0",
    "pycolmap_cuda": False,
}


def _asgi_get(app, path: str) -> tuple[int, bytes]:
    """Invoke an ASGI GET route directly without requiring httpx."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 0),
        "server": ("testserver", 80),
    }

    async def _run() -> tuple[int, bytes]:
        status_code = 500
        body_chunks: list[bytes] = []
        sent_request = False
        done = asyncio.Event()

        async def receive():
            nonlocal sent_request
            if not sent_request:
                sent_request = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body":
                body_chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    done.set()

        await app(scope, receive, send)
        return status_code, b"".join(body_chunks)

    return asyncio.run(_run())


def _get(app, path: str) -> tuple[int, bytes]:
    if TestClient is not None:
        with TestClient(app) as client:
            resp = client.get(path)
            return resp.status_code, resp.content
    return _asgi_get(app, path)


@unittest.skipIf(create_app is None, "fastapi not installed")
class WebApiTests(unittest.TestCase):
    def test_default_runs_dir_loads_bundled_benchmarks(self):
        self.assertTrue(DEFAULT_RUNS_DIR.is_dir())
        app = create_app()
        status, body = _get(app, "/api/ablation/runs")
        self.assertEqual(status, 200)
        runs = json.loads(body.decode("utf-8"))["runs"]
        names = {r["scene_name"] for r in runs}
        self.assertTrue({"ETs_lg010_naive", "ETs_lg050_gated", "stairs"}.issubset(names))

    def test_health_papers_diagnostics_and_pointcloud_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            scene_dir = runs_dir / "demo_scene"
            scene_dir.mkdir(parents=True)
            (scene_dir / "ablation_summary.json").write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "scene_name": "demo_scene",
                        "total_images": 10,
                        "methods": {
                            "colmap_sift": {"registered_images": 5, "num_points3d": 100},
                            "sift_lightglue": {"registered_images": 9, "num_points3d": 450},
                        },
                        "comparison": {"delta_registered_images": 4, "delta_num_points3d": 350},
                    }
                ),
                encoding="utf-8",
            )
            pc_dir = scene_dir / "sift_lightglue"
            pc_dir.mkdir(parents=True)
            (pc_dir / "pointcloud_preview.json").write_text(
                json.dumps(
                    {
                        "num_points_total": 2,
                        "num_points_rendered": 2,
                        "num_cameras": 1,
                        "mean_reprojection_error": 0.42,
                        "points": [[0.0, 0.0, 0.0], [0.5, 0.2, -0.1]],
                        "colors": [[255, 255, 255], [56, 189, 248]],
                        "cameras": [{"name": "img0.png", "center": [0.0, 0.0, -1.0]}],
                    }
                ),
                encoding="utf-8",
            )

            with patch("spatial_imc.web.server._detect_runtime", return_value=MOCK_RUNTIME):
                app = create_app(runs_dir=runs_dir)

                status, body = _get(app, "/")
                self.assertEqual(status, 200)
                self.assertIn("Spatial-IMC Studio", body.decode("utf-8"))

                status, body = _get(app, "/api/health")
                self.assertEqual(status, 200)
                health = json.loads(body)
                self.assertEqual(health["runs_count"], 1)
                self.assertEqual(health["runtime"]["pycolmap"], "3.13.0")

                status, body = _get(app, "/api/ablation/runs")
                self.assertEqual(status, 200)
                self.assertEqual(len(json.loads(body)["runs"]), 1)

                status, body = _get(app, "/api/diagnostics/graphs")
                self.assertEqual(status, 200)
                self.assertIn("stairs", json.loads(body)["diagnostics"]["scenes"])

                status, body = _get(app, "/api/papers")
                self.assertEqual(status, 200)
                self.assertGreaterEqual(len(json.loads(body)["papers"]), 4)

                status, body = _get(app, "/api/system/profile")
                self.assertEqual(status, 200)
                prof_data = json.loads(body)
                self.assertIn("ready", prof_data)

                status, body = _get(app, "/api/scene/demo_scene/sift_lightglue/pointcloud")
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body)["num_cameras"], 1)

                status, _ = _get(app, "/api/scene/demo_scene/invalid_method/pointcloud")
                self.assertEqual(status, 400)

    def test_routed_hybrid_preview_and_multi_cluster_job_endpoints(self):
        import sqlite3
        from contextlib import closing
        import zipfile
        from spatial_imc.reconstruction.ply_exporter import write_binary_ply
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            jobs_dir = Path(tmp) / "jobs"
            jobs_dir.mkdir(parents=True)
            c0_ply = jobs_dir / "c0.ply"
            c1_ply = jobs_dir / "c1.ply"
            c1_tr = jobs_dir / "c1_transforms.json"
            c0_pc = jobs_dir / "c0_pc.json"
            bundle = jobs_dir / "bundle.zip"
            write_binary_ply(c0_ply, np.zeros((4, 3), dtype=np.float32))
            write_binary_ply(c1_ply, np.ones((5, 3), dtype=np.float32))
            c1_tr.write_text(json.dumps({"frames": [{"file_path": "images/v0.png"}]}), encoding="utf-8")
            c0_pc.write_text(json.dumps({"num_points_total": 4, "points": [], "colors": [], "cameras": []}), encoding="utf-8")
            with zipfile.ZipFile(bundle, "w") as zf:
                zf.write(c0_ply, arcname="cluster_0/model.ply")
                zf.write(c1_ply, arcname="cluster_1/model.ply")

            # Seed persisted SQLite job so create_app() loads it automatically
            db_path = jobs_dir / "jobs.sqlite3"
            with closing(sqlite3.connect(str(db_path))) as conn:
                conn.execute(
                    "CREATE TABLE jobs (job_id TEXT PRIMARY KEY, created_at_utc TEXT NOT NULL, status TEXT NOT NULL, payload_json TEXT NOT NULL)"
                )
                payload = {
                    "job_id": "job_multi_01",
                    "status": "completed",
                    "stage": "completed",
                    "method": "routed_hybrid",
                    "num_images": 8,
                    "min_score": 0.25,
                    "created_at_utc": "2026-12-19T00:00:00+00:00",
                    "registered_images": 7,
                    "num_points3d": 9,
                    "frontend_mode": "aliked_lightglue_clean_ba",
                    "ply_path": str(c0_ply),
                    "pointcloud_path": str(c0_pc),
                    "bundle_zip_path": str(bundle),
                    "clusters": [
                        {"cluster": "cluster_0", "route": "ba_pose_conditioned_da3", "num_images": 4, "exported_points3d": 4, "ply_path": str(c0_ply), "pointcloud_path": str(c0_pc)},
                        {"cluster": "cluster_1", "route": "unposed_da3_rescue", "num_images": 3, "exported_points3d": 5, "ply_path": str(c1_ply), "transforms_path": str(c1_tr)},
                    ],
                    "extra": {"diagnostics": {"capture_qa": {"status": "healthy", "coverage_score": 100.0, "recommendations": ["OK"]}}},
                }
                conn.execute(
                    "INSERT INTO jobs VALUES (?, ?, ?, ?)",
                    ("job_multi_01", payload["created_at_utc"], "completed", json.dumps(payload)),
                )
                conn.commit()

            with patch("spatial_imc.web.server._detect_runtime", return_value=MOCK_RUNTIME):
                app = create_app(jobs_dir=jobs_dir)

                status, body = _get(app, "/api/scene/ETs/routed_hybrid/pointcloud")
                self.assertEqual(status, 200)
                self.assertIn("points", json.loads(body))

                status, body = _get(app, "/api/jobs/job_multi_01")
                self.assertEqual(status, 200)
                pub = json.loads(body)
                self.assertEqual(pub["num_clusters"], 2)
                self.assertTrue(pub["has_bundle"])
                self.assertEqual(pub["capture_qa"]["status"], "healthy")

                status, body = _get(app, "/api/jobs/job_multi_01/clusters/1/export.ply")
                self.assertEqual(status, 200)
                self.assertIn(b"format binary_little_endian 1.0", body)

                status, body = _get(app, "/api/jobs/job_multi_01/clusters/1/transforms.json")
                self.assertEqual(status, 200)
                self.assertIn("frames", json.loads(body))

                status, body = _get(app, "/api/jobs/job_multi_01/bundle.zip")
                self.assertEqual(status, 200)
                if hasattr(app.state, "job_manager"):
                    app.state.job_manager.shutdown(wait=True)
                self.assertTrue(body.startswith(b"PK"))

                status, _ = _get(app, "/api/jobs/job_multi_01/clusters/9/export.ply")
                self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
