"""Regression tests for the 4 audited product-level functional bugs (v6.1.0).

Covers:
  1. Fold-guard DB edge synchronization + ``routed_hybrid`` vs ``partition_ff`` semantics
     + real Binary PLY / cameras.json / transforms.json / sparse_txt export for Pi3/VGGT.
  2. ``--prune-mode off`` and ``clique_guard``/``ood_safe`` skip-backoff raw-weight preservation
     (no untrusted 0.45 IMC25 probability leaking into 0.62 weak-bridge cutting).
  3. ``Pi3Backend`` aspect-preserving letterboxing on mixed landscape + portrait albums
     (exact 0.0 pixel aspect-ratio distortion and padding-masked 3D point export).
  4. ``FoldGuardSummary`` truthful ``actual_repair_mode`` / ``fallback_reason`` / warnings
     and unified ``clique_guard`` default across Config, CLI, Distributed, and Web API.
"""
from __future__ import annotations

from contextlib import closing
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from spatial_imc.cli import build_parser
from spatial_imc.diagnostics._fold.constants import (
    COLMAP_PAIR_ID_STRIDE,
    BACollapseStats,
    FoldGuardSummary,
)
from spatial_imc.foundation.backends import (
    FeedForwardBackend,
    FeedForwardClusterResult,
    Pi3Backend,
    compute_pi3_canvas_size,
    export_feedforward_cluster_artifacts,
    prepare_pi3_letterbox_image,
)
from spatial_imc.foundation.orchestrator import (
    OrchestratorConfig,
    SparseFrontendOutput,
    _apply_lodo_pruner,
    run_end_to_end_routed_hybrid,
    sync_frontend_with_repaired_db,
)
from spatial_imc.foundation.partition import partition_match_graph_to_clusters
from spatial_imc.graph_ml.edge_pruner import EdgeObservation
from spatial_imc.web.distributed import DistributedJobSpec

HAVE_TORCH = importlib.util.find_spec("torch") is not None


def _make_dummy_images(img_dir: Path, specs: list[tuple[str, int, int, tuple[int, int, int]]]) -> list[Path]:
    img_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, w, h, color in specs:
        p = img_dir / name
        Image.new("RGB", (w, h), color).save(p)
        paths.append(p)
    return paths


def _create_colmap_db(db_path: Path, names: list[str], pairs: list[tuple[str, str]]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(db_path))) as con:
        con.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT)")
        con.execute("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER)")
        con.execute("CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER)")
        id_map = {n: idx + 1 for idx, n in enumerate(names)}
        con.executemany("INSERT INTO images (image_id, name) VALUES (?, ?)", [(i, n) for n, i in id_map.items()])
        for u, v in pairs:
            i0, i1 = id_map[u], id_map[v]
            if i0 > i1:
                i0, i1 = i1, i0
            pid = i0 * COLMAP_PAIR_ID_STRIDE + i1
            con.execute("INSERT OR IGNORE INTO two_view_geometries (pair_id, rows) VALUES (?, ?)", (pid, 40))
            con.execute("INSERT OR IGNORE INTO matches (pair_id, rows) VALUES (?, ?)", (pid, 60))
        con.commit()


class _FakeFeedForwardBackend(FeedForwardBackend):
    """Lightweight deterministic Pi3/VGGT stand-in that emits real 3D points & artifacts."""

    def __init__(self, name: str = "Pi3") -> None:
        self.name = name
        self.calls: list[list[str]] = []

    def is_available(self) -> bool:
        return True

    def unavailable_reason(self) -> str | None:
        return None

    def reconstruct_cluster(
        self,
        image_paths: list[Path],
        work_dir: Path,
        *,
        device: str = "cuda",
        export_artifacts: bool = True,
        max_points: int = 60_000,
        binary_ply: bool = True,
        sampling_method: str = "voxel",
        export_3dgs: bool = True,
    ) -> FeedForwardClusterResult:
        del device
        self.calls.append([p.name for p in image_paths])
        poses = {}
        intr = {}
        for idx, p in enumerate(image_paths):
            poses[p.name] = (np.eye(3, dtype=np.float64), np.array([float(idx), 0.0, 2.0], dtype=np.float64))
            intr[p.name] = {"w": 64, "h": 48, "fl_x": 70.0, "fl_y": 70.0, "cx": 32.0, "cy": 24.0}
        rng = np.random.default_rng(123)
        pts = rng.uniform(-1.0, 1.0, size=(200, 3)).astype(np.float32)
        cols = rng.integers(30, 230, size=(200, 3), dtype=np.uint8)
        art = (
            export_feedforward_cluster_artifacts(
                out_dir=work_dir,
                backend_name=self.name,
                image_paths=image_paths,
                poses_w2c=poses,
                intrinsics_by_image=intr,
                points3d=pts,
                colors_rgb=cols,
                raw_valid_points3d=200,
                max_points=max_points,
                binary_ply=binary_ply,
                sampling_method=sampling_method,
                export_3dgs=export_3dgs,
                elapsed_seconds=0.05,
                peak_vram_gb=0.25,
                status="ok",
            )
            if export_artifacts
            else {}
        )
        return FeedForwardClusterResult(
            backend=self.name,
            poses_w2c=poses,
            elapsed_seconds=0.05,
            peak_vram_gb=0.25,
            status="ok",
            n_windows=1,
            intrinsics_by_image=intr,
            points3d=pts,
            colors_rgb=cols,
            raw_valid_points3d=200,
            exported_points3d=int(art.get("exported_points3d", 200)),
            ply_path=art.get("ply_path"),
            cameras_path=art.get("cameras_path"),
            transforms_path=art.get("transforms_path"),
            pointcloud_path=art.get("pointcloud_path"),
            colmap_txt_dir=art.get("colmap_txt_dir"),
        )


class TestProductBugsRegression(unittest.TestCase):
    # ------------------------------------------------------------------
    # Bug 1: fold-guard DB sync + routed_hybrid vs partition_ff + 3D export
    # ------------------------------------------------------------------
    def test_bug1_fold_guard_repaired_db_updates_partition_edges(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_dir = root / "images"
            names = [f"a{i}.png" for i in range(3)] + [f"b{i}.png" for i in range(3)]
            _make_dummy_images(img_dir, [(n, 64, 48, (100, 120, 140)) for n in names])

            intra_a = [("a0.png", "a1.png"), ("a1.png", "a2.png"), ("a0.png", "a2.png")]
            intra_b = [("b0.png", "b1.png"), ("b1.png", "b2.png"), ("b0.png", "b2.png")]
            cross_fold = [("a0.png", "b0.png"), ("a1.png", "b1.png")]
            repaired_db = root / "repaired.db"
            _create_colmap_db(repaired_db, names, intra_a + intra_b)  # cross_fold removed by fold guard

            all_edges = sorted(intra_a + intra_b + cross_fold)
            weights = dict.fromkeys(all_edges, 0.90)
            fe = SparseFrontendOutput(
                frontend_mode="aliked_lightglue_ba",
                edges=list(all_edges),
                edge_weights=dict(weights),
                pruned_edge_probs=dict(weights),
                pruner_applied=True,
                fold_guard_summary={
                    "fold_detected": True,
                    "repaired_db_path": str(repaired_db),
                    "actual_repair_mode": "dpp",
                },
            )
            removed = sync_frontend_with_repaired_db(fe, repaired_db)
            self.assertEqual(removed, 2)
            for ce in cross_fold:
                self.assertNotIn(ce, fe.edges)
                self.assertNotIn(ce, fe.edge_weights)
                self.assertNotIn(ce, fe.pruned_edge_probs)

            # End-to-end partition now cleanly splits into 2 clusters instead of merging across fold edges
            fake_pi3 = _FakeFeedForwardBackend("Pi3")
            cfg = OrchestratorConfig(
                method="partition_ff",
                foundation_backend="pi3",
                enable_fold_guard=True,
                prune_mode="off",
                export_3dgs=True,
            )

            def _fe_fn(ds: str, idir: Path, inames: list[str], odir: Path, c: OrchestratorConfig) -> SparseFrontendOutput:
                del ds, idir, inames, odir, c
                return SparseFrontendOutput(
                    frontend_mode="aliked_lightglue_ba",
                    edges=list(all_edges),
                    edge_weights=dict(weights),
                    fold_guard_summary={"fold_detected": True, "repaired_db_path": str(repaired_db)},
                )

            res = run_end_to_end_routed_hybrid(
                "fold_sync_test",
                img_dir,
                root / "out",
                cfg=cfg,
                sparse_frontend_fn=_fe_fn,
                backend_override=fake_pi3,
            )
            self.assertIsNotNone(res.partition)
            assert res.partition is not None
            self.assertEqual(len(res.partition.clusters), 2)
            self.assertEqual(len(fake_pi3.calls), 2)

    def test_bug1_routed_hybrid_retains_ba_poses_and_exports_pi3_vggt_3d_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_dir = root / "images"
            names = [f"a{i}.png" for i in range(3)] + [f"b{i}.png" for i in range(3)]
            _make_dummy_images(img_dir, [(n, 64, 48, (80, 140, 200)) for n in names])

            edges = [
                ("a0.png", "a1.png"),
                ("a1.png", "a2.png"),
                ("a0.png", "a2.png"),
                ("b0.png", "b1.png"),
                ("b1.png", "b2.png"),
                ("b0.png", "b2.png"),
            ]
            weights = dict.fromkeys(edges, 0.92)
            # Cluster A has healthy repaired BA poses; Cluster B has BA collapse (0 poses)
            ba_poses = {
                f"a{i}.png": (
                    np.eye(3, dtype=np.float64),
                    np.array([7.0 + i, 8.0, 9.0], dtype=np.float64),
                    np.array([[70.0, 0.0, 32.0], [0.0, 70.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64),
                )
                for i in range(3)
            }
            ba_mids = {f"a{i}.png": "ba_model_0" for i in range(3)}

            def _fe_fn(*_args) -> SparseFrontendOutput:
                return SparseFrontendOutput(
                    frontend_mode="aliked_lightglue_clean_ba",
                    edges=list(edges),
                    edge_weights=dict(weights),
                    ba_poses_by_image=ba_poses,
                    ba_model_id_by_image=ba_mids,
                    ba_sparse_points=500,
                    ba_sparse_points_by_model={"ba_model_0": 500},
                )

            fake_pi3 = _FakeFeedForwardBackend("Pi3")
            res_rh = run_end_to_end_routed_hybrid(
                "routed_pi3",
                img_dir,
                root / "out_rh",
                cfg=OrchestratorConfig(
                    method="routed_hybrid",
                    foundation_backend="pi3",
                    prune_mode="off",
                    export_3dgs=True,
                ),
                sparse_frontend_fn=_fe_fn,
                backend_override=fake_pi3,
            )
            # Path A retains repaired BA poses without calling Pi3 on cluster A
            self.assertEqual(len(fake_pi3.calls), 1)
            self.assertEqual(sorted(fake_pi3.calls[0]), ["b0.png", "b1.png", "b2.png"])
            _, r_a0, t_a0 = res_rh.predictions["a0.png"]
            self.assertIsNotNone(r_a0)
            np.testing.assert_allclose(t_a0, np.array([7.0, 8.0, 9.0]))

            routes = {cl["route"]: cl for cl in res_rh.benchmark.cluster_results}
            self.assertIn("ba_retained", routes)
            self.assertIn("unposed_pi3_rescue", routes)
            pi3_cl = routes["unposed_pi3_rescue"]
            self.assertGreater(pi3_cl["exported_points3d"], 0)
            self.assertGreater(res_rh.benchmark.total_points3d, 0)
            ply_p = Path(pi3_cl["ply_path"])
            self.assertTrue(ply_p.is_file())
            self.assertIn(b"format binary_little_endian", ply_p.read_bytes()[:128])
            self.assertTrue(Path(pi3_cl["cameras_path"]).is_file())
            self.assertTrue(Path(pi3_cl["transforms_path"]).is_file())
            self.assertTrue(Path(pi3_cl["pointcloud_path"]).is_file())
            sparse_dir = Path(pi3_cl["colmap_txt_dir"])
            for fname in ("cameras.txt", "images.txt", "points3D.txt"):
                self.assertTrue((sparse_dir / fname).is_file())

            # Under method="partition_ff", ALL clusters run VGGT (ignoring BA poses) and export 3D artifacts
            fake_vggt = _FakeFeedForwardBackend("VGGT")
            res_pff = run_end_to_end_routed_hybrid(
                "part_vggt",
                img_dir,
                root / "out_pff",
                cfg=OrchestratorConfig(
                    method="partition_ff",
                    foundation_backend="vggt",
                    prune_mode="off",
                    export_3dgs=True,
                ),
                sparse_frontend_fn=_fe_fn,
                backend_override=fake_vggt,
            )
            self.assertEqual(res_pff.benchmark.mode, "partition_vggt")
            self.assertEqual(len(fake_vggt.calls), 2)
            self.assertGreaterEqual(res_pff.benchmark.total_points3d, 400)
            for cl in res_pff.benchmark.cluster_results:
                self.assertEqual(cl["route"], "partition_vggt")
                self.assertGreater(cl["exported_points3d"], 0)
                self.assertTrue(Path(cl["ply_path"]).is_file())
                self.assertTrue(Path(cl["transforms_path"]).is_file())

    # ------------------------------------------------------------------
    # Bug 2: --prune-mode off & clique_guard / ood_safe weight leak
    # ------------------------------------------------------------------
    def _build_two_clique_observations(self) -> tuple[list[str], list[tuple[str, str]], dict[tuple[str, str], float], list[EdgeObservation]]:
        # Two dense 5-node cliques joined by a single strong geometric bridge (raw weight 0.75)
        # Low inliers/visual_cosine so the IMC25 5-D pruner proposes dropping dense intra-clique edges
        nodes_a = [f"a{i}.jpg" for i in range(5)]
        nodes_b = [f"b{i}.jpg" for i in range(5)]
        all_nodes = nodes_a + nodes_b
        edges: list[tuple[str, str]] = []
        raw_weights: dict[tuple[str, str], float] = {}
        obs_list: list[EdgeObservation] = []

        def _add(u: str, v: str, rw: float) -> None:
            k = (u, v) if u < v else (v, u)
            edges.append(k)
            raw_weights[k] = rw
            obs_list.append(
                EdgeObservation(
                    dataset="ood_test",
                    image0=k[0],
                    image1=k[1],
                    raw_matches=80,
                    inliers=12,
                    conf_mean=0.25,
                    conf_median=0.24,
                    conf_p90=0.35,
                    conf_std=0.05,
                    spatial_spread_0=0.10,
                    spatial_spread_1=0.10,
                    visual_cosine=0.15,
                    geom_config=3,
                )
            )

        for grp in (nodes_a, nodes_b):
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    _add(grp[i], grp[j], 0.88)
        _add("a0.jpg", "b0.jpg", 0.75)  # bridge >= 0.62
        return all_nodes, sorted(edges), raw_weights, obs_list

    def test_bug2_prune_mode_off_bypasses_lodo_pruner(self) -> None:
        _, edges, raw_w, obs = self._build_two_clique_observations()
        fe = SparseFrontendOutput(
            frontend_mode="aliked_lightglue_ba",
            edges=edges,
            edge_weights=dict(raw_w),
            edge_observations=obs,
            pruner_applied=False,
        )
        cfg = OrchestratorConfig(prune_mode="off", use_connectivity_safe_pruner=True)
        out_edges, out_scores, eff_w, applied = _apply_lodo_pruner(fe, cfg)
        self.assertFalse(applied)
        self.assertEqual(out_edges, edges)
        self.assertEqual(eff_w, raw_w)
        self.assertAlmostEqual(eff_w[("a0.jpg", "b0.jpg")], 0.75)
        self.assertEqual(out_scores, [raw_w[e] for e in edges])

    def test_bug2_clique_guard_backoff_does_not_leak_045_into_weak_bridge_cut(self) -> None:
        nodes, edges, raw_w, obs = self._build_two_clique_observations()
        fe = SparseFrontendOutput(
            frontend_mode="aliked_lightglue_ba",
            edges=edges,
            edge_weights=dict(raw_w),
            edge_observations=obs,
            pruner_applied=False,
        )
        cfg = OrchestratorConfig(
            prune_mode="clique_guard",
            edge_threshold=0.45,
            weak_bridge_threshold=0.62,
        )
        out_edges, out_scores, eff_w, applied = _apply_lodo_pruner(fe, cfg)
        self.assertFalse(applied)
        self.assertTrue(fe.pruner_backoff_skipped)
        # Raw geometric bridge weight (0.75) must be preserved, NOT overwritten with untrusted 0.45
        self.assertAlmostEqual(eff_w[("a0.jpg", "b0.jpg")], 0.75)
        part = partition_match_graph_to_clusters(
            nodes,
            out_edges,
            out_scores,
            score_threshold=cfg.edge_threshold,
            min_cluster_size=3,
            prune_weak_bridges=True,
            weak_bridge_threshold=cfg.weak_bridge_threshold,
        )
        self.assertEqual(part.pruned_weak_bridges, 0)
        self.assertEqual(len(part.clusters), 1)

    def test_bug2_ood_safe_backoff_preserves_raw_geometric_weights(self) -> None:
        _, edges, raw_w, obs = self._build_two_clique_observations()
        fe = SparseFrontendOutput(
            frontend_mode="aliked_lightglue_ba",
            edges=edges,
            edge_weights=dict(raw_w),
            edge_observations=obs,
            pruner_applied=False,
        )
        cfg = OrchestratorConfig(prune_mode="ood_safe", edge_threshold=0.45, weak_bridge_threshold=0.62)
        with patch(
            "spatial_imc.graph_ml.edge_pruner.MatchGraphEdgePruner.keep_mask_ood_safe",
            return_value=(
                np.ones(len(obs), dtype=bool),
                {"ood_mode": "skip_ood", "ood_shift_z": 2.4, "effective_threshold": 0.0},
            ),
        ):
            out_edges, out_scores, eff_w, applied = _apply_lodo_pruner(fe, cfg)
        self.assertFalse(applied)
        self.assertTrue(fe.pruner_backoff_skipped)
        self.assertEqual(eff_w, raw_w)
        self.assertEqual(out_scores, [raw_w[e] for e in out_edges])

    # ------------------------------------------------------------------
    # Bug 3: Pi3Backend mixed landscape + portrait zero aspect distortion
    # ------------------------------------------------------------------
    def test_bug3_pi3_mixed_portrait_landscape_zero_aspect_distortion(self) -> None:
        sizes = [(800, 600), (600, 800), (1920, 1080), (1080, 1920)]
        tw, th = compute_pi3_canvas_size(sizes, pixel_limit=255_000, patch_size=14)
        self.assertEqual(tw, th)  # square canvas for mixed orientations
        self.assertEqual(tw % 14, 0)
        self.assertLessEqual(tw * th, 255_000)

        for w, h in sizes:
            im = Image.new("RGB", (w, h), (220, 120, 40))
            canvas, meta = prepare_pi3_letterbox_image(im, tw, th)
            self.assertEqual(canvas.size, (tw, th))
            self.assertEqual(meta["aspect_distortion"], 0.0)
            self.assertAlmostEqual(meta["scale_x"], meta["scale_y"], places=12)
            # Check centered padding is black while interior holds image pixels
            arr = np.asarray(canvas)
            pl, pt = meta["pad_left"], meta["pad_top"]
            rw, rh = meta["resized_w"], meta["resized_h"]
            if pt > 0:
                self.assertEqual(int(arr[0, tw // 2].sum()), 0)
            if pl > 0:
                self.assertEqual(int(arr[th // 2, 0].sum()), 0)
            self.assertGreater(int(arr[pt + rh // 2, pl + rw // 2].sum()), 300)

    @unittest.skipUnless(HAVE_TORCH, "torch unavailable")
    def test_bug3_pi3_run_window_masks_padding_and_exports_points(self) -> None:
        import torch

        class _MockPi3Model:
            def __call__(self, imgs: torch.Tensor) -> dict[str, torch.Tensor]:
                b, n, _, hh, ww = imgs.shape
                c2w = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(b, n, 1, 1)
                pts = torch.ones((b, n, hh, ww, 3), dtype=torch.float32)
                # Put huge sentinel values inside padding corners to prove mask excludes them
                pts[:, :, 0, 0, :] = 99999.0
                conf = torch.ones((b, n, hh, ww, 1), dtype=torch.float32)
                return {"camera_poses": c2w, "points": pts, "conf": conf}

        with tempfile.TemporaryDirectory() as td:
            img_dir = Path(td)
            paths = _make_dummy_images(
                img_dir,
                [
                    ("land.png", 800, 600, (200, 50, 50)),
                    ("port.png", 600, 800, (50, 200, 50)),
                ],
            )
            be = Pi3Backend(pixel_limit=40_000)
            wout = be._run_window_full(_MockPi3Model(), paths, device="cpu", extract_points=True)
            self.assertEqual(len(wout["poses"]), 2)
            for m in wout["preprocess_meta"]:
                self.assertEqual(m["aspect_distortion"], 0.0)
            self.assertGreater(len(wout["points3d"]), 0)
            # Corner sentinel (99999.0) in letterbox pad must be masked out!
            self.assertLess(float(np.max(wout["points3d"])), 10.0)

    # ------------------------------------------------------------------
    # Bug 4: FoldGuardSummary fallback/logging honesty + default prune_mode
    # ------------------------------------------------------------------
    def test_bug4_fold_guard_dpp_fallback_records_actual_mode_and_warning(self) -> None:
        from spatial_imc.diagnostics._fold.collapse import run_fold_guarded_clean_ba

        fake_stats = BACollapseStats(
            total_images=20,
            registered_images=20,
            dataset_ba_reg_ratio=1.0,
            num_models=1,
            largest_model_images=20,
            largest_model_share=1.0,
            largest_model_sparse_pts=2000,
            total_sparse_pts=2000,
            collapse_triggered=False,
            trigger_reasons=(),
        )

        class _FakeRec:
            def __init__(self, _path: str) -> None:
                pass

            def num_reg_images(self) -> int:
                return 20

            def num_points3D(self) -> int:
                return 2000

        fake_pycolmap = type("FakePycolmap", (), {"Reconstruction": _FakeRec})

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            (models_dir / "0").mkdir(parents=True)
            clean_db = root / "database.db"
            clean_db.write_bytes(b"")
            rep_models = root / "fold_repaired_ba" / "models"
            rep_models.mkdir(parents=True)

            with (
                patch.dict("sys.modules", {"pycolmap": fake_pycolmap}),
                patch(
                    "spatial_imc.diagnostics._fold.collapse.compute_ba_collapse_stats",
                    return_value=fake_stats,
                ),
                patch(
                    "spatial_imc.diagnostics._fold.collapse.detect_fold_for_model",
                    return_value={
                        "fold_detected": True,
                        "good_images": [f"g{i}.jpg" for i in range(10)],
                        "folded_images": [f"f{i}.jpg" for i in range(10)],
                    },
                ),
                patch(
                    "spatial_imc.diagnostics._fold.collapse.repair_fold_blacklist_all",
                    return_value=(rep_models, 14, 1),
                ),
            ):
                summary = run_fold_guarded_clean_ba(
                    clean_db_path=clean_db,
                    models_dir=models_dir,
                    scene_dir=root,
                    work_dir=root,
                    total_images=20,
                    repair_mode="dpp",
                    dpp_src_path=root / "nonexistent_dpp_src",
                    dpp_ckpt_path=root / "nonexistent_dpp.pth",
                )
            self.assertIsInstance(summary, FoldGuardSummary)
            self.assertTrue(summary.fold_detected)
            self.assertEqual(summary.actual_repair_mode, "crosscut")
            self.assertTrue(summary.fallback_reason)
            self.assertEqual(len(summary.warnings), 1)
            self.assertIn("dpp", summary.warnings[0].lower())
            self.assertIn("falling back", summary.warnings[0].lower())

    def test_bug4_fold_guard_dpp_success_logs_truthfully(self) -> None:
        from spatial_imc.diagnostics._fold.collapse import run_fold_guarded_clean_ba

        fake_stats = BACollapseStats(
            total_images=20,
            registered_images=20,
            dataset_ba_reg_ratio=1.0,
            num_models=1,
            largest_model_images=20,
            largest_model_share=1.0,
            largest_model_sparse_pts=2000,
            total_sparse_pts=2000,
            collapse_triggered=False,
            trigger_reasons=(),
        )

        class _FakeRec:
            def __init__(self, _path: str) -> None:
                pass

            def num_reg_images(self) -> int:
                return 20

            def num_points3D(self) -> int:
                return 2000

        class _FakeDPP:
            def __init__(self, **_kw) -> None:
                pass

            def is_available(self) -> bool:
                return True

            def score_pairs(self, _scene_dir: Path, _pairs) -> tuple[dict[tuple[str, str], float], float]:
                return {("g0.jpg", "f0.jpg"): 0.05}, 0.1

            def unload(self) -> None:
                pass

        fake_pycolmap = type("FakePycolmap", (), {"Reconstruction": _FakeRec})

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            (models_dir / "0").mkdir(parents=True)
            clean_db = root / "database.db"
            clean_db.write_bytes(b"")

            with (
                patch.dict("sys.modules", {"pycolmap": fake_pycolmap}),
                patch(
                    "spatial_imc.diagnostics._fold.collapse.compute_ba_collapse_stats",
                    return_value=fake_stats,
                ),
                patch(
                    "spatial_imc.diagnostics._fold.collapse.detect_fold_for_model",
                    return_value={
                        "fold_detected": True,
                        "good_images": [f"g{i}.jpg" for i in range(10)],
                        "folded_images": [f"f{i}.jpg" for i in range(10)],
                    },
                ),
                patch(
                    "spatial_imc.diagnostics._fold.dpp_disambiguator.DoppelgangersPPDisambiguator",
                    _FakeDPP,
                ),
                patch(
                    "spatial_imc.diagnostics._fold.dpp_disambiguator.collect_verified_pairs",
                    return_value=[("g0.jpg", "f0.jpg")],
                ),
                patch(
                    "spatial_imc.diagnostics._fold.dpp_disambiguator.filter_db_by_pair_probs",
                    return_value=1,
                ),
                patch(
                    "spatial_imc.diagnostics._fold.repair.run_deterministic_ba",
                    return_value=1,
                ),
            ):
                summary = run_fold_guarded_clean_ba(
                    clean_db_path=clean_db,
                    models_dir=models_dir,
                    scene_dir=root,
                    work_dir=root,
                    total_images=20,
                    repair_mode="dpp",
                )
            self.assertEqual(summary.actual_repair_mode, "dpp")
            self.assertEqual(summary.fallback_reason, "")
            self.assertEqual(summary.warnings, ())
            self.assertTrue(summary.repaired_db_path and summary.repaired_db_path.endswith("database.db"))

    def test_bug4_default_prune_mode_is_clique_guard_everywhere(self) -> None:
        self.assertEqual(OrchestratorConfig().prune_mode, "clique_guard")
        ns = build_parser().parse_args(["reconstruct", "."])
        self.assertEqual(ns.prune_mode, "clique_guard")
        spec = DistributedJobSpec(
            job_id="j1",
            method="routed_hybrid",
            min_score=0.25,
            images_uri="local://x.zip",
        )
        self.assertEqual(spec.prune_mode, "clique_guard")

        # Verify FastAPI route default parameter is also clique_guard
        if importlib.util.find_spec("fastapi") is not None:
            import inspect
            from spatial_imc.web.routes.jobs import build_jobs_router

            src = inspect.getsource(build_jobs_router)
            self.assertIn('prune_mode: Annotated[str, Form()] = "clique_guard"', src)

        # Verify orchestrator DPP warning string never says "cross-cut edges blacklisted"
        import inspect
        from spatial_imc.foundation.orchestrator import _run_default_sparse_frontend

        orch_src = inspect.getsource(_run_default_sparse_frontend)
        self.assertIn('if fg.actual_repair_mode == "dpp":', orch_src)
        self.assertIn("surgical Doppelgangers++", orch_src)

    def test_export_feedforward_cluster_artifacts_writes_all_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _make_dummy_images(
                root / "imgs",
                [("v0.png", 120, 90, (255, 0, 0)), ("v1.png", 90, 120, (0, 255, 0))],
            )
            poses = {
                "v0.png": (np.eye(3), np.array([0.0, 0.0, 1.0])),
                "v1.png": (np.eye(3), np.array([0.5, 0.0, 1.0])),
            }
            pts = np.array([[0.0, 0.0, 2.0], [0.2, 0.1, 2.5], [-0.1, 0.2, 2.2]], dtype=np.float32)
            cols = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
            art = export_feedforward_cluster_artifacts(
                out_dir=root / "out",
                backend_name="Pi3",
                image_paths=paths,
                poses_w2c=poses,
                points3d=pts,
                colors_rgb=cols,
                binary_ply=True,
                export_3dgs=True,
            )
            self.assertEqual(art["exported_points3d"], 3)
            cams = json.loads(Path(art["cameras_path"]).read_text(encoding="utf-8"))
            self.assertEqual(cams["summary"]["exported_points3d"], 3)
            self.assertEqual(len(cams["cameras"]), 2)
            # Landscape & portrait dimensions preserved faithfully in cameras.json
            by_img = {c["image"]: c for c in cams["cameras"]}
            self.assertEqual((by_img["v0.png"]["w"], by_img["v0.png"]["h"]), (120, 90))
            self.assertEqual((by_img["v1.png"]["w"], by_img["v1.png"]["h"]), (90, 120))
            tr = json.loads(Path(art["transforms_path"]).read_text(encoding="utf-8"))
            self.assertEqual(len(tr["frames"]), 2)


if __name__ == "__main__":
    unittest.main()
