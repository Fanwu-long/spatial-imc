"""Direct unit tests for Fold-Bridge Sim(3) re-unification and refactored web/reporting submodules."""
from __future__ import annotations

import importlib.util
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from spatial_imc.diagnostics.fold import (
    COLMAP_PAIR_ID_STRIDE,
    apply_sim3_to_w2c_poses,
    blacklist_fold_supporting_cross_cut_edges,
    rot_angle_deg,
    unify_fragmented_fold_poses,
)
from research.reporting.audit_claims import main as audit_claims_main
from spatial_imc.web.jobs.execution import detect_runtime

try:
    from fastapi import HTTPException
    from fastapi.testclient import TestClient
    import httpx  # noqa: F401
    from spatial_imc.web.auth.security import AuthAndRateLimiter
    from spatial_imc.web.server import create_app

    HAVE_WEB = True
except Exception:
    HAVE_WEB = False

HAVE_PANDAS = importlib.util.find_spec("pandas") is not None


def _rot_y(deg: float) -> np.ndarray:
    r = np.radians(deg)
    c, s = float(np.cos(r)), float(np.sin(r))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_x(deg: float) -> np.ndarray:
    r = np.radians(deg)
    c, s = float(np.cos(r)), float(np.sin(r))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _make_rig(n: int, *, radius: float = 4.0, seed: int = 7) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for i in range(n):
        ang = 2.0 * np.pi * i / n
        c = np.array([radius * np.cos(ang), 0.35 * np.sin(2.0 * ang) + rng.normal(0, 0.08), radius * np.sin(ang)])
        r_mat = _rot_y(np.degrees(ang) + rng.normal(0, 5.0)) @ _rot_x(rng.normal(0, 4.0))
        t_vec = -r_mat @ c
        poses[f"view_{i:02d}.jpg"] = (r_mat, t_vec)
    return poses


class TestFoldBridgeUnification(unittest.TestCase):
    def test_fold_bridge_reunifies_fragmented_halves_with_exact_sim3(self) -> None:
        """Two unfolded BA halves in arbitrary Sim(3) frames re-unify accurately via feed-forward bridge."""
        gt = _make_rig(24, radius=5.0, seed=11)
        names = sorted(gt.keys())
        half_a_names = names[:13]
        half_b_names = names[13:]

        # Put half_a and half_b in distinct BA coordinate frames (arbitrary scale, rotation, translation)
        poses_a = apply_sim3_to_w2c_poses(
            {k: gt[k] for k in half_a_names},
            scale=0.65,
            rotation=_rot_y(37.0) @ _rot_x(-14.0),
            translation=np.array([2.5, -1.2, 0.8]),
        )
        poses_b = apply_sim3_to_w2c_poses(
            {k: gt[k] for k in half_b_names},
            scale=2.3,
            rotation=_rot_y(-112.0) @ _rot_x(21.0),
            translation=np.array([-4.0, 3.1, -2.2]),
        )
        # Feed-forward global frame is a third Sim(3) frame of GT with mild realistic noise (~1 deg, 2% pos)
        rng = np.random.default_rng(99)
        ff_clean = apply_sim3_to_w2c_poses(
            gt,
            scale=1.4,
            rotation=_rot_y(73.0) @ _rot_x(9.0),
            translation=np.array([0.4, 0.9, -1.5]),
        )
        ff_noisy: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for k, (r_m, t_v) in ff_clean.items():
            c = -r_m.T @ t_v + rng.normal(0.0, 0.03, size=3)
            rn = _rot_x(float(rng.normal(0.0, 0.8))) @ _rot_y(float(rng.normal(0.0, 0.8))) @ r_m
            ff_noisy[k] = (rn, -rn @ c)

        unified, diag = unify_fragmented_fold_poses(
            parent_folded_images=set(names),
            repaired_clusters=[("m_a", poses_a), ("m_b", poses_b)],
            feedforward_fn=lambda req: {k: ff_noisy[k] for k in req if k in ff_noisy},
        )
        self.assertTrue(diag["bridge_invoked"])
        self.assertTrue(diag["anchor_passed_gate"])
        self.assertEqual(diag["merged_count"], 1)
        self.assertEqual(len(unified), 1)
        merged_poses = unified[0][1]
        self.assertEqual(set(merged_poses.keys()), set(names))

        # Verify relative rotations between half_a and half_b match GT within < 3 degrees
        cross_errs = []
        for a in half_a_names[:5]:
            for b in half_b_names[:5]:
                r_gt_ab = gt[b][0] @ gt[a][0].T
                r_pr_ab = merged_poses[b][0] @ merged_poses[a][0].T
                cross_errs.append(rot_angle_deg(r_gt_ab, r_pr_ab))
        self.assertLess(float(np.median(cross_errs)), 3.0)

    def test_fold_bridge_rejects_unrelated_scenes(self) -> None:
        """If two repaired clusters are genuinely unrelated scenes, the rigidity gate refuses to merge."""
        rig_a = _make_rig(12, radius=4.0, seed=1)
        rig_b = {f"other_{i:02d}.jpg": v for i, v in enumerate(_make_rig(10, radius=3.0, seed=2).values())}
        rng = np.random.default_rng(123)

        # Feed-forward agrees with rig_a, but predicts scrambled orientations/centers for unrelated rig_b
        ff = dict(rig_a)
        for k in rig_b:
            r_rand = _rot_y(float(rng.uniform(0, 360))) @ _rot_x(float(rng.uniform(-90, 90)))
            c_rand = rng.uniform(-10, 10, size=3)
            ff[k] = (r_rand, -r_rand @ c_rand)

        unified, diag = unify_fragmented_fold_poses(
            parent_folded_images=set(rig_a.keys()) | set(rig_b.keys()),
            repaired_clusters=[("m_a", rig_a), ("m_b", rig_b)],
            feedforward_fn=lambda req: {k: ff[k] for k in req if k in ff},
        )
        self.assertTrue(diag["bridge_invoked"])
        self.assertEqual(diag["merged_count"], 0)
        self.assertEqual(len(unified), 2)

    def test_fold_bridge_skips_feedforward_when_parent_not_fragmented(self) -> None:
        """Zero-overhead guarantee: if repaired model keeps >=80% of parent views, feedforward_fn is never called."""
        rig = _make_rig(20, radius=4.0, seed=3)
        called = {"count": 0}

        def _should_not_run(_req: list[str]):
            called["count"] += 1
            return {}

        unified, diag = unify_fragmented_fold_poses(
            parent_folded_images=set(rig.keys()),
            repaired_clusters=[("m_main", rig), ("m_other", _make_rig(6, radius=2.0, seed=9))],
            feedforward_fn=_should_not_run,
        )
        self.assertFalse(diag["bridge_invoked"])
        self.assertEqual(called["count"], 0)
        self.assertEqual(len(unified), 2)

    def test_selective_fold_supporting_blacklist_preserves_opposing_bridges(self) -> None:
        """Selective <90 deg blacklisting deletes fold-supporting cross-cut edges while preserving >=90 deg bridges."""
        from contextlib import closing
        import sqlite3

        with tempfile.TemporaryDirectory() as tmp:
            src_db = Path(tmp) / "src.db"
            dst_db = Path(tmp) / "dst.db"
            with closing(sqlite3.connect(str(src_db))) as con:
                con.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT)")
                con.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
                con.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
                con.executemany("INSERT INTO images VALUES (?, ?)", [(1, "a1"), (2, "a2"), (3, "b1"), (4, "b2")])
                pairs = [
                    (1 * COLMAP_PAIR_ID_STRIDE + 2, "intra_a"),
                    (1 * COLMAP_PAIR_ID_STRIDE + 3, "cross_support_15deg"),
                    (1 * COLMAP_PAIR_ID_STRIDE + 4, "cross_oppose_168deg"),
                    (2 * COLMAP_PAIR_ID_STRIDE + 3, "cross_unknown_e"),
                ]
                for pid, _ in pairs:
                    con.execute("INSERT INTO matches VALUES (?, 20, 2, X'00')", (pid,))
                    con.execute("INSERT INTO two_view_geometries VALUES (?, 20, 2, X'00')", (pid,))
                con.commit()

            n_rem, n_pres = blacklist_fold_supporting_cross_cut_edges(
                src_db,
                dst_db,
                cuts=[({"a1", "a2"}, {"b1", "b2"})],
                edge_ba_vs_e_deg={("a1", "b1"): 15.0, ("a1", "b2"): 168.0},
                preserve_opposing_min_deg=90.0,
            )
            self.assertEqual(n_rem, 2)  # cross_support_15deg + cross_unknown_e deleted
            self.assertEqual(n_pres, 1)  # cross_oppose_168deg preserved
            with closing(sqlite3.connect(str(dst_db))) as con:
                remaining = {int(r[0]) for r in con.execute("SELECT pair_id FROM two_view_geometries").fetchall()}
            self.assertEqual(remaining, {1 * COLMAP_PAIR_ID_STRIDE + 2, 1 * COLMAP_PAIR_ID_STRIDE + 4})


class TestWebSubmodulesAndReportingDirect(unittest.TestCase):
    def test_execution_detect_runtime_respects_skip_cuda_probe(self) -> None:
        with patch.dict("os.environ", {"SPATIAL_IMC_SKIP_CUDA_PROBE": "1"}, clear=False):
            info = detect_runtime()
            self.assertFalse(info["cuda_available"])
            self.assertIsNone(info["torch"])
            self.assertIn("python", info)

    def test_reporting_audit_claims_main_exits_zero(self) -> None:
        self.assertEqual(audit_claims_main(), 0)

    @unittest.skipUnless(HAVE_PANDAS, "pandas unavailable")
    def test_glomap_cluster_db_extract_reindexes_contiguously(self) -> None:
        """Contiguous 1..N re-indexing fixes GLOMAP 1.2.0 RefSensorId crash on COLMAP 3.12+ DBs."""
        from contextlib import closing
        import sqlite3

        from research.studies.external_baselines import _extract_cluster_sqlite_db

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.db"
            dst = Path(td) / "sub.db"
            with closing(sqlite3.connect(str(src))) as con:
                con.execute(
                    "CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)"
                )
                con.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
                con.execute("CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
                con.execute("CREATE TABLE descriptors (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
                con.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
                con.execute(
                    "CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER NOT NULL)"
                )
                con.execute("CREATE TABLE rigs (rig_id INTEGER PRIMARY KEY, ref_sensor_id INTEGER)")
                params = np.array([1000.0, 500.0, 400.0, 0.0], dtype=np.float64).tobytes()
                for cid in (1, 5, 9):
                    con.execute("INSERT INTO cameras VALUES (?, 2, 1000, 800, ?, 0)", (cid, params))
                con.execute("INSERT INTO images VALUES (1, 'drop.jpg', 1)")
                con.execute("INSERT INTO images VALUES (5, 'keep_a.jpg', 5)")
                con.execute("INSERT INTO images VALUES (9, 'keep_b.jpg', 9)")
                con.execute("INSERT INTO rigs VALUES (1, 1)")
                pid_keep = 5 * COLMAP_PAIR_ID_STRIDE + 9
                pid_drop = 1 * COLMAP_PAIR_ID_STRIDE + 5
                for pid in (pid_keep, pid_drop):
                    con.execute("INSERT INTO matches VALUES (?, 25, 2, X'00')", (pid,))
                    con.execute("INSERT INTO two_view_geometries VALUES (?, 25, 2, X'00', 2)", (pid,))
                con.commit()

            n_kept = _extract_cluster_sqlite_db(src, dst, {"keep_a.jpg", "keep_b.jpg"})
            self.assertEqual(n_kept, 2)
            with closing(sqlite3.connect(str(dst))) as con:
                imgs = con.execute("SELECT image_id, name, camera_id FROM images ORDER BY image_id").fetchall()
                tvgs = con.execute("SELECT pair_id FROM two_view_geometries").fetchall()
            self.assertEqual(imgs, [(1, "keep_a.jpg", 1), (2, "keep_b.jpg", 2)])
            self.assertEqual([int(r[0]) for r in tvgs], [1 * COLMAP_PAIR_ID_STRIDE + 2])

    def test_cli_reconstruct_exposes_prune_mode_and_ci_preflight(self) -> None:
        import io
        from unittest.mock import patch

        from scripts.run_ci import check_dependencies
        from spatial_imc.cli import build_parser

        parser = build_parser()
        ns = parser.parse_args(["reconstruct", "demo_dir", "--prune-mode", "off", "--fold-guard"])
        self.assertEqual(ns.prune_mode, "off")
        self.assertTrue(ns.fold_guard)
        check_dependencies()  # passes cleanly in test env
        err_buf = io.StringIO()
        with (
            patch("scripts.run_ci.importlib.util.find_spec", return_value=None),
            patch("sys.stderr", err_buf),
            self.assertRaises(SystemExit) as ctx,
        ):
            check_dependencies()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn('pip install -e ".[web]"', err_buf.getvalue())

    @unittest.skipUnless(HAVE_PANDAS, "pandas unavailable")
    def test_consistency_ranking_beats_folded_model_zero_on_overlap(self) -> None:
        from spatial_imc.reconstruction.cluster_benchmark import rank_reconstruction_dirs

        # Synthetic folded model 0 (42 views) vs clean model 1 (33 views)
        recs = [
            (42, 6097, Path("0"), None),
            (33, 5896, Path("1"), None),
        ]
        default_order = [p.name for _, _, p, _ in rank_reconstruction_dirs(recs, prefer_consistency=False)]
        guarded_order = [
            p.name
            for _, _, p, _ in rank_reconstruction_dirs(
                recs, prefer_consistency=True, is_folded_fn=lambda p: p.name == "0"
            )
        ]
        self.assertEqual(default_order, ["0", "1"])
        self.assertEqual(guarded_order, ["1", "0"])

    @unittest.skipUnless(HAVE_WEB, "fastapi/httpx unavailable")
    def test_auth_rate_limiter_and_reconstruct_fold_guard_form_flag(self) -> None:
        class _DummyReq:
            def __init__(self, headers: dict[str, str], host: str = "10.0.0.1") -> None:
                self.headers = headers
                self.client = type("_Client", (), {"host": host})()

        guard = AuthAndRateLimiter(api_key="secret-token", rate_limit_per_min=2, max_rate_limit_ips=100)
        with self.assertRaises(HTTPException) as ctx:
            guard.require_auth(_DummyReq({}))
        self.assertEqual(ctx.exception.status_code, 401)
        guard.require_auth(_DummyReq({"x-api-key": "secret-token"}))
        guard.require_auth(_DummyReq({"authorization": "Bearer secret-token"}))
        guard.check_rate_limit(_DummyReq({}, host="10.0.0.9"))
        guard.check_rate_limit(_DummyReq({}, host="10.0.0.9"))
        with self.assertRaises(HTTPException) as ctx_rl:
            guard.check_rate_limit(_DummyReq({}, host="10.0.0.9"))
        self.assertEqual(ctx_rl.exception.status_code, 429)

        # Verify /api/reconstruct forwards fold_guard=true -> enable_fold_guard=True
        captured: dict[str, object] = {}

        def _fake_runner(img_dir: Path, out_dir: Path, method: str, min_score: float, cb, *, enable_fold_guard: bool = False):
            captured["method"] = method
            captured["enable_fold_guard"] = enable_fold_guard
            cb("done")
            return {"registered_images": 3, "num_points3d": 120, "clusters": []}

        def _png_bytes(val: int) -> bytes:
            buf = BytesIO()
            Image.fromarray(np.full((32, 32, 3), val, dtype=np.uint8)).save(buf, format="PNG")
            return buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            jobs_dir = Path(tmp) / "jobs"
            with patch("spatial_imc.web.server._run_async_reconstruction", side_effect=_fake_runner):
                app = create_app(jobs_dir=jobs_dir)
                with TestClient(app) as client:
                    files = [
                        ("files", ("a.png", _png_bytes(40), "image/png")),
                        ("files", ("b.png", _png_bytes(80), "image/png")),
                        ("files", ("c.png", _png_bytes(120), "image/png")),
                    ]
                    resp = client.post(
                        "/api/reconstruct",
                        files=files,
                        data={"method": "routed_hybrid", "min_score": "0.25", "fold_guard": "true"},
                    )
                    self.assertEqual(resp.status_code, 200)
                if hasattr(app.state, "job_manager"):
                    app.state.job_manager.shutdown(wait=True)
        self.assertEqual(captured.get("method"), "routed_hybrid")
        self.assertTrue(captured.get("enable_fold_guard"))

    @unittest.skipUnless(HAVE_WEB, "fastapi/httpx unavailable")
    def test_distributed_reconstruct_forwards_fold_guard_and_prune_mode(self) -> None:
        from spatial_imc.web.distributed import (
            DistributedJobSpec,
            InMemoryRedisLike,
            LocalArtifactStore,
            RedisJobQueue,
        )

        # Round-trip serialization preserves fold_guard and prune_mode
        spec = DistributedJobSpec(
            job_id="j1",
            method="routed_hybrid",
            min_score=0.25,
            images_uri="file:///tmp/in.zip",
            fold_guard=True,
            prune_mode="off",
        )
        restored = DistributedJobSpec.from_json(spec.to_json())
        self.assertTrue(restored.fold_guard)
        self.assertEqual(restored.prune_mode, "off")

        def _png_bytes(val: int) -> bytes:
            buf = BytesIO()
            Image.fromarray(np.full((32, 32, 3), val, dtype=np.uint8)).save(buf, format="PNG")
            return buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            q = RedisJobQueue(InMemoryRedisLike())
            store = LocalArtifactStore(Path(tmp) / "store")
            app = create_app(jobs_dir=Path(tmp) / "jobs", distributed_queue=q, artifact_store=store)
            with TestClient(app) as client:
                files = [
                    ("files", ("a.png", _png_bytes(30), "image/png")),
                    ("files", ("b.png", _png_bytes(60), "image/png")),
                    ("files", ("c.png", _png_bytes(90), "image/png")),
                ]
                bad = client.post(
                    "/api/reconstruct",
                    files=files,
                    data={"method": "routed_hybrid", "prune_mode": "invalid"},
                )
                self.assertEqual(bad.status_code, 400)

                ok = client.post(
                    "/api/reconstruct",
                    files=files,
                    data={"method": "routed_hybrid", "fold_guard": "true", "prune_mode": "off"},
                )
                self.assertEqual(ok.status_code, 200)
                jid = ok.json()["job_id"]
                queued = q.get_job(jid)
                self.assertIsNotNone(queued)
                assert queued is not None
                self.assertTrue(queued.fold_guard)
                self.assertEqual(queued.prune_mode, "off")
            if hasattr(app.state, "job_manager"):
                app.state.job_manager.shutdown(wait=True)

    @unittest.skipUnless(HAVE_WEB, "fastapi/httpx unavailable")
    def test_job_artifact_endpoints_block_paths_outside_work_root(self) -> None:
        from spatial_imc.web.job_manager import ReconstructionJob

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret = root / "outside_secret.ply"
            secret.write_bytes(b"ply\n")
            app = create_app(jobs_dir=root / "jobs")
            job = ReconstructionJob(
                job_id="escape01",
                status="completed",
                stage="completed",
                method="routed_hybrid",
                num_images=3,
                min_score=0.25,
                created_at_utc="2026-12-25T00:00:00+00:00",
                bundle_zip_path=str(secret),
                extra={"diagnostics": {"fused_ply_path": str(secret)}},
            )
            with app.state.job_manager._lock:
                app.state.job_manager._jobs[job.job_id] = job
            with TestClient(app) as client:
                self.assertEqual(client.get("/api/jobs/escape01/fused.ply").status_code, 404)
                self.assertEqual(client.get("/api/jobs/escape01/bundle.zip").status_code, 404)
            app.state.job_manager.shutdown(wait=True)

    def test_zip_slip_sibling_prefix_rejected_by_is_relative_to(self) -> None:
        """Sibling prefix paths like '/tmp/root_evil/x' must fail containment against '/tmp/root'."""
        with tempfile.TemporaryDirectory() as tmp:
            root = (Path(tmp) / "images").resolve()
            root.mkdir()
            sibling = (root / "../images_evil/pwn.png").resolve()
            self.assertTrue(str(sibling).startswith(str(root)))  # why naive startswith was unsafe
            self.assertFalse(sibling.is_relative_to(root))

    def test_aliked_matcher_handles_2d_and_3d_match_tensors(self) -> None:
        """Regression test for RUF034: 2D (K, 2) match tensors must not be indexed down to a single row."""
        from spatial_imc.matching.aliked_matcher import LocalFeatureSet, match_neural_feature_pair

        class _FakeTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr
                self.ndim = arr.ndim

            def __getitem__(self, idx):
                return _FakeTensor(self._arr[idx])

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self) -> np.ndarray:
                return self._arr

        raw_m = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int64)
        raw_s = np.array([0.9, 0.8, 0.1], dtype=np.float32)

        f0 = LocalFeatureSet(
            keypoints=np.zeros((3, 2), dtype=np.float32),
            descriptors=np.zeros((3, 128), dtype=np.float32),
            scores=np.ones((3,), dtype=np.float32),
            image_size=(64, 64),
        )
        f1 = LocalFeatureSet(
            keypoints=np.zeros((3, 2), dtype=np.float32),
            descriptors=np.zeros((3, 128), dtype=np.float32),
            scores=np.ones((3,), dtype=np.float32),
            image_size=(64, 64),
        )

        class _FakeTorch:
            class _NoGrad:
                def __enter__(self):
                    return None

                def __exit__(self, *a):
                    return False

            def inference_mode(self):
                return self._NoGrad()

            def from_numpy(self, arr):
                class _T:
                    def unsqueeze(self, _d):
                        return self

                    def to(self, _dev):
                        return self

                return _T()

            def tensor(self, *_a, **_kw):
                return self.from_numpy(None)

        for out_payload in (
            {"matches": [_FakeTensor(raw_m)], "scores": [_FakeTensor(raw_s)]},
            {"matches": _FakeTensor(raw_m), "scores": _FakeTensor(raw_s)},
            {"matches": _FakeTensor(raw_m[None]), "scores": _FakeTensor(raw_s[None])},
        ):
            with (
                patch.dict("sys.modules", {"torch": _FakeTorch()}),
                patch(
                    "spatial_imc.matching.aliked_matcher.load_kornia_extractor_and_matcher",
                    return_value=(None, lambda _p, _o=out_payload: _o, "cpu"),
                ),
            ):
                res = match_neural_feature_pair(f0, f1, min_score=0.5, device="cpu")
                self.assertEqual(res.matches.shape, (2, 2))
                self.assertEqual(res.scores.shape, (2,))


if __name__ == "__main__":
    unittest.main()
