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


if __name__ == "__main__":
    unittest.main()
