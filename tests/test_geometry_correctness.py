"""Geometry correctness, config, and architecture contract unit tests (pure CPU, always run in CI).

Covers:
  1. Umeyama Sim(3) exact known-transform recovery (clean + outlier-corrupted RANSAC).
  2. Synthetic 180-degree rotational fold detection (hit at 180 deg, zero FP at 0 deg).
  3. Mixed-aspect center-crop intrinsics inversion roundtrip error < 1e-6.
  4. pydantic-settings ``spatial_imc.config`` env-var resolution + zero drive letters & <=150 lines in ``scripts/``.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import numpy as np

from spatial_imc.config import SpatialImcSettings, load_settings
from spatial_imc.diagnostics.fold import (
    enumerate_rotation_loops,
    normalized_cut_fold_bipartition,
    rot_angle_deg,
)
from spatial_imc.foundation.fuse import (
    transform_points_sim3,
    umeyama_sim3_align,
    umeyama_sim3_align_robust,
)
from spatial_imc.reconstruction.ply_exporter import (
    compute_da3_batch_preprocess_params,
    invert_da3_intrinsics_to_source,
)

REPO = Path(__file__).resolve().parents[1]


def _rodrigues(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    th = np.radians(angle_deg)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3) + np.sin(th) * kx + (1.0 - np.cos(th)) * (kx @ kx)


class TestGeometryCorrectness(unittest.TestCase):
    def test_umeyama_sim3_recovers_known_transform_exact_and_robust(self) -> None:
        rng = np.random.default_rng(2026)
        src = rng.uniform(-5.0, 5.0, size=(32, 3))
        true_scale = 2.75
        true_r = _rodrigues(np.array([0.4, -0.7, 0.5]), 63.5)
        true_t = np.array([1.25, -3.4, 7.8], dtype=np.float64)
        dst = transform_points_sim3(src, true_scale, true_r, true_t)

        # 1. Exact closed-form recovery
        s_hat, r_hat, t_hat = umeyama_sim3_align(src, dst)
        self.assertLess(abs(s_hat - true_scale), 1e-10)
        self.assertLess(float(np.linalg.norm(r_hat - true_r)), 1e-10)
        self.assertLess(float(np.linalg.norm(t_hat - true_t)), 1e-10)
        self.assertAlmostEqual(float(np.linalg.det(r_hat)), 1.0, places=10)
        reproj = transform_points_sim3(src, s_hat, r_hat, t_hat)
        self.assertLess(float(np.max(np.linalg.norm(reproj - dst, axis=1))), 1e-10)

        # 2. Robust RANSAC recovery under 25% gross outliers
        dst_noisy = dst.copy()
        dst_noisy[:8] += rng.uniform(25.0, 60.0, size=(8, 3))
        s_rob, r_rob, t_rob, n_inl, rmse = umeyama_sim3_align_robust(
            src, dst_noisy, max_ransac_iters=128, inlier_thresh=1e-3, seed=42
        )
        self.assertEqual(n_inl, 24)
        self.assertLess(rmse, 1e-8)
        self.assertLess(abs(s_rob - true_scale), 1e-8)
        self.assertLess(float(np.linalg.norm(r_rob - true_r)), 1e-8)
        self.assertLess(float(np.linalg.norm(t_rob - true_t)), 1e-8)

    def test_synthetic_180_degree_fold_detection_and_clean_control(self) -> None:
        # Build two 12-camera rigid halves along a circular arc
        n_half = 12
        nodes = [f"cam_{i:02d}.jpg" for i in range(2 * n_half)]
        r_true = {nodes[i]: _rodrigues(np.array([0.0, 1.0, 0.0]), float(i * 6.0)) for i in range(2 * n_half)}
        r_fold = _rodrigues(np.array([0.0, 1.0, 0.0]), 180.0)

        def _eval_rig(folded: bool) -> dict:
            r_ba = {
                nodes[i]: (r_fold @ r_true[nodes[i]] if (folded and i >= n_half) else r_true[nodes[i]])
                for i in range(2 * n_half)
            }
            n = len(nodes)
            w_good = np.zeros((n, n), dtype=np.float64)
            ang_mat = np.full((n, n), -1.0, dtype=np.float64)
            c_cnt = np.zeros((n, n), dtype=np.float64)
            c_err = np.zeros((n, n), dtype=np.float64)
            adj: dict[str, set[str]] = {u: set() for u in nodes}
            r_map: dict[tuple[str, str], np.ndarray] = {}

            for i in range(n):
                for j in range(i + 1, n):
                    same = (i < n_half and j < n_half) or (i >= n_half and j >= n_half)
                    if same and abs(i - j) <= 4:
                        r_e = r_true[nodes[j]] @ r_true[nodes[i]].T
                        w_good[i, j] = w_good[j, i] = 85.0
                        c_cnt[i, j] = c_cnt[j, i] = 100.0
                        c_err[i, j] = c_err[j, i] = 55.0
                    elif (not same) and abs((i % n_half) - (j % n_half)) <= 1:
                        # Under a fold, one edge carries the false 180-deg alias while true two-view edges disagree
                        r_e = (
                            (r_fold @ r_true[nodes[j]]) @ r_true[nodes[i]].T
                            if (folded and i == 0 and j == n_half)
                            else r_true[nodes[j]] @ r_true[nodes[i]].T
                        )
                        w_good[i, j] = w_good[j, i] = 14.0
                        c_cnt[i, j] = c_cnt[j, i] = 20.0
                        c_err[i, j] = c_err[j, i] = 26.0
                    else:
                        continue
                    r_ba_ij = r_ba[nodes[j]] @ r_ba[nodes[i]].T
                    d_ang = rot_angle_deg(r_ba_ij, r_e)
                    ang_mat[i, j] = ang_mat[j, i] = d_ang
                    u, v = nodes[i], nodes[j]
                    adj[u].add(v)
                    adj[v].add(u)
                    r_map[(u, v)] = r_e
                    r_map[(v, u)] = r_e.T

            max_res, _, _, _ = enumerate_rotation_loops(nodes, adj, r_map, max_len=4, max_l4_cycles=500, seed=42)
            return normalized_cut_fold_bipartition(
                nodes, w_good, ang_mat, c_cnt, c_err, max_loop_residual_deg=max_res
            )

        res_folded = _eval_rig(folded=True)
        self.assertTrue(res_folded["fold_detected"])
        self.assertIn(set(res_folded["folded_images"]), (set(nodes[:n_half]), set(nodes[n_half:])))
        self.assertGreater(res_folded["cross_ang_med_deg"], 150.0)

        res_clean = _eval_rig(folded=False)
        self.assertFalse(res_clean["fold_detected"])
        self.assertEqual(res_clean["folded_images"], [])

    def test_center_crop_intrinsics_inversion_roundtrip_under_1e6(self) -> None:
        # Mixed portrait + landscape + panoramic batch forces non-trivial resize & center-crop
        source_sizes = [(4000, 3000), (1440, 1920), (2560, 1080), (1920, 1080)]
        preprocs = compute_da3_batch_preprocess_params(
            source_sizes, process_res=504, process_res_method="upper_bound_resize", patch_size=14
        )
        rng = np.random.default_rng(1337)
        pts_cam = np.column_stack([rng.uniform(-1.2, 1.2, 40), rng.uniform(-0.9, 0.9, 40), rng.uniform(2.0, 8.0, 40)])

        for (orig_w, orig_h), pr in zip(source_sizes, preprocs):
            # Known source-resolution pinhole intrinsics
            fx0 = 0.85 * orig_w
            fy0 = 0.86 * orig_h
            cx0 = 0.51 * orig_w
            cy0 = 0.48 * orig_h

            # Forward resize + batch center-crop transform to DA3 inference coordinates
            sx = float(orig_w) / float(pr["scale_ref_w"])
            sy = float(orig_h) / float(pr["scale_ref_h"])
            cam_da3 = {
                "fl_x": fx0 / sx,
                "fl_y": fy0 / sy,
                "cx": (cx0 / sx) - float(pr["crop_left"]),
                "cy": (cy0 / sy) - float(pr["crop_top"]),
            }

            # Invert back to source coordinates and verify < 1e-6 error on both intrinsics and projected pixels
            inv = invert_da3_intrinsics_to_source(cam_da3, pr)
            self.assertLess(abs(inv["fl_x"] - fx0), 1e-6)
            self.assertLess(abs(inv["fl_y"] - fy0), 1e-6)
            self.assertLess(abs(inv["cx"] - cx0), 1e-6)
            self.assertLess(abs(inv["cy"] - cy0), 1e-6)

            # Ray projection roundtrip: project 3D points in source frame vs. inverted frame
            u_true = fx0 * (pts_cam[:, 0] / pts_cam[:, 2]) + cx0
            v_true = fy0 * (pts_cam[:, 1] / pts_cam[:, 2]) + cy0
            u_inv = inv["fl_x"] * (pts_cam[:, 0] / pts_cam[:, 2]) + inv["cx"]
            v_inv = inv["fl_y"] * (pts_cam[:, 1] / pts_cam[:, 2]) + inv["cy"]
            max_px_err = float(np.max(np.hypot(u_inv - u_true, v_inv - v_true)))
            self.assertLess(max_px_err, 1e-6)


class TestConfigAndRefactorContracts(unittest.TestCase):
    def test_settings_env_override_and_portable_defaults(self) -> None:
        with patch.dict(
            os.environ,
            {"SPATIAL_IMC_DATA_ROOT": "/tmp/custom_imc", "SPATIAL_IMC_GLOMAP_BIN": "/usr/local/bin/glomap"},
            clear=False,
        ):
            cfg = load_settings()
            self.assertIsInstance(cfg, SpatialImcSettings)
            self.assertEqual(cfg.data_root, Path("/tmp/custom_imc"))
            self.assertEqual(cfg.resolved_raw_dir(), Path("/tmp/custom_imc/raw"))
            self.assertEqual(cfg.glomap_bin, "/usr/local/bin/glomap")

    def test_scripts_are_thin_wrappers_and_have_no_drive_letters(self) -> None:
        drive_re = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]")
        too_long = []
        drive_hits = []
        for p in sorted((REPO / "scripts").glob("*.py")):
            lines = p.read_text(encoding="utf-8").splitlines()
            if len(lines) > 150:
                too_long.append(f"{p.name} ({len(lines)} lines)")
            for idx, ln in enumerate(lines, 1):
                cleaned = re.sub(r"https?://\S+", "", ln)
                if drive_re.search(cleaned):
                    drive_hits.append(f"{p.name}:{idx}: {ln.strip()}")
        self.assertEqual(too_long, [], f"Scripts exceeding 150 lines: {too_long}")
        self.assertEqual(drive_hits, [], f"Drive letters found in scripts/: {drive_hits}")

    def test_all_settings_attribute_references_are_valid(self) -> None:
        valid = set(dir(SpatialImcSettings)) | set(SpatialImcSettings.model_fields.keys())
        bad: list[str] = []
        attr_re = re.compile(r"(?:get_settings\(\)|load_settings\(\)|settings|_settings|_SETTINGS)\.([a-zA-Z_][a-zA-Z0-9_]*)")
        for root in ("spatial_imc", "scripts"):
            for p in sorted((REPO / root).rglob("*.py")):
                if p.name == "config.py":
                    continue
                for idx, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                    for m in attr_re.finditer(ln):
                        attr = m.group(1)
                        if attr not in valid:
                            bad.append(f"{p.relative_to(REPO)}:{idx}: .{attr}")
        self.assertEqual(bad, [], f"Invalid SpatialImcSettings attribute references: {bad}")

    def test_web_server_import_is_lazy_and_app_resolves(self) -> None:
        import spatial_imc.web.server as srv

        # Accessing `app` lazily initializes and caches a FastAPI app instance.
        self.assertIn("app", srv.__all__)
        self.assertTrue(callable(getattr(srv, "__getattr__", None)))
        app_obj = srv.app
        self.assertEqual(app_obj.title, "Spatial-IMC 3D Reconstruction & Match-Graph Studio")
        if hasattr(app_obj.state, "job_manager"):
            app_obj.state.job_manager.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
