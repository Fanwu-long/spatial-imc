"""Static contract tests for Dockerfile and docker-compose.yml (no Docker Engine required)."""
from __future__ import annotations

from pathlib import Path
import re
import unittest

REPO = Path(__file__).resolve().parents[1]


class TestDockerConfig(unittest.TestCase):
    def test_dockerfile_copy_sources_exist_and_hardened(self) -> None:
        df = (REPO / "Dockerfile").read_text(encoding="utf-8")
        # Every COPY source (before destination token) must exist in repo
        for line in df.splitlines():
            s = line.strip()
            if not s.startswith("COPY "):
                continue
            parts = [p for p in s.split()[1:] if not p.startswith("--")]
            sources = parts[:-1]
            for src in sources:
                self.assertTrue((REPO / src).exists(), f"Dockerfile COPY missing path: {src}")
        # Must drop root privileges and expose healthchecks on both targets
        self.assertGreaterEqual(df.count("USER appuser"), 2)
        self.assertGreaterEqual(df.count("HEALTHCHECK "), 2)
        self.assertIn("/api/health", df)
        # Must enforce --no-deps for Depth-Anything-3 install
        self.assertIn("--no-deps", df)

    def test_docker_compose_profiles_and_security(self) -> None:
        dc = (REPO / "docker-compose.yml").read_text(encoding="utf-8")
        # Targets referenced by compose must exist in Dockerfile
        df = (REPO / "Dockerfile").read_text(encoding="utf-8")
        for target in re.findall(r"target:\s*(\S+)", dc):
            self.assertIn(f"AS {target}", df, f"docker-compose target {target!r} missing in Dockerfile")
        # Required secret guards (no empty/default passwords for prod API or MinIO)
        self.assertIn("SPATIAL_IMC_API_KEY:?", dc)
        self.assertIn("MINIO_ROOT_USER:?", dc)
        self.assertIn("MINIO_ROOT_PASSWORD:?", dc)
        # Dashboard & full ports bound strictly to localhost
        self.assertIn('"127.0.0.1:8000:8000"', dc)
        self.assertIn('"127.0.0.1:8001:8000"', dc)
        # Internal network isolates redis/minio
        self.assertIn("internal: true", dc)
        self.assertIn("spatial-imc-gpu-worker:", dc)


if __name__ == "__main__":
    unittest.main()
