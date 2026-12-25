"""Unit tests for the SIFT vs SIFT+LightGlue 3D SfM ablation runner."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from spatial_imc.reconstruction.ablation import (
    AblationConfig,
    SceneMethodMetrics,
    main,
    run_ablation,
    validate_config,
)


class _MockBackend:
    def __init__(self, fail_method: str | None = None):
        self.fail_method = fail_method
        self.calls: list[tuple[str, list[str]]] = []

    def run_method(
        self,
        method: str,
        scene_dir: Path,
        work_dir: Path,
        image_names: list[str],
        config: AblationConfig,
    ) -> SceneMethodMetrics:
        self.calls.append((method, list(image_names)))
        work_dir.mkdir(parents=True, exist_ok=True)
        if method == self.fail_method:
            raise RuntimeError(f"simulated failure in {method}")
        if method == "colmap_sift":
            return SceneMethodMetrics(
                method="colmap_sift",
                status="success",
                registered_images=max(0, len(image_names) - 1),
                total_images=len(image_names),
                num_points3d=420,
                mean_reprojection_error=0.85,
                elapsed_seconds=1.25,
                model_count=1,
            )
        return SceneMethodMetrics(
            method="sift_lightglue",
            status="success",
            registered_images=len(image_names),
            total_images=len(image_names),
            num_points3d=680,
            mean_reprojection_error=0.72,
            elapsed_seconds=1.60,
            model_count=1,
        )


def _create_mock_scene(root: Path, count: int = 4) -> Path:
    scene = root / "scene_a"
    scene.mkdir(parents=True, exist_ok=True)
    for idx in range(count):
        (scene / f"img_{idx:02d}.jpg").write_bytes(b"\xff\xd8\xff\xe0MOCKJPEG")
    return scene


class AblationRunnerTests(unittest.TestCase):
    def test_config_validation_rejects_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            missing_scene = tmp_path / "does_not_exist"
            out_dir = tmp_path / "out"

            with self.assertRaises(ValueError):
                validate_config(AblationConfig(scene_dir=missing_scene, output_dir=out_dir))

            empty_scene = tmp_path / "empty_scene"
            empty_scene.mkdir()
            with self.assertRaises(ValueError):
                validate_config(AblationConfig(scene_dir=empty_scene, output_dir=out_dir))

            scene = _create_mock_scene(tmp_path, count=3)
            images = validate_config(AblationConfig(scene_dir=scene, output_dir=out_dir))
            self.assertEqual(images, ["img_00.jpg", "img_01.jpg", "img_02.jpg"])

            with self.assertRaises(ValueError):
                validate_config(AblationConfig(scene_dir=scene, output_dir=scene / "nested_out"))

            with self.assertRaises(ValueError):
                validate_config(AblationConfig(scene_dir=scene, output_dir=out_dir, methods=()))

            with self.assertRaises(ValueError):
                validate_config(
                    AblationConfig(scene_dir=scene, output_dir=out_dir, methods=("unknown",))
                )

            with self.assertRaises(ValueError):
                validate_config(AblationConfig(scene_dir=scene, output_dir=out_dir, min_score=1.5))

            with self.assertRaises(ValueError):
                validate_config(AblationConfig(scene_dir=scene, output_dir=out_dir, max_image_size=0))

            with self.assertRaises(ValueError):
                validate_config(AblationConfig(scene_dir=scene, output_dir=out_dir, seed=-1))

            gt_csv = tmp_path / "gt.csv"
            gt_csv.write_text("dataset,scene,image\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_config(AblationConfig(scene_dir=scene, output_dir=out_dir, gt_csv=gt_csv))

    def test_mock_scene_ablation_summary_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            scene = _create_mock_scene(tmp_path, count=4)
            out_dir = tmp_path / "ablation_out"
            config = AblationConfig(scene_dir=scene, output_dir=out_dir, device="cuda")

            maa_scores = {"colmap_sift": 0.41, "sift_lightglue": 0.58}
            summary = run_ablation(
                config,
                backend=_MockBackend(),
                evaluator=lambda method, _work, _m: maa_scores[method],
            )

            summary_file = out_dir / "ablation_summary.json"
            self.assertTrue(summary_file.is_file())
            loaded = json.loads(summary_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded, summary)
            self.assertEqual(loaded["total_images"], 4)
            self.assertEqual(set(loaded["methods"].keys()), {"colmap_sift", "sift_lightglue"})

            comp = loaded["comparison"]
            self.assertEqual(comp["delta_registered_images"], 1)
            self.assertEqual(comp["delta_num_points3d"], 260)
            self.assertAlmostEqual(comp["delta_reprojection_error"], -0.13)
            self.assertAlmostEqual(comp["delta_elapsed_seconds"], 0.35)
            self.assertAlmostEqual(comp["delta_maa_score"], 0.17)

    def test_ablation_isolates_method_error_and_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            scene = _create_mock_scene(tmp_path, count=3)
            out_dir = tmp_path / "ablation_err"
            with patch(
                "spatial_imc.reconstruction.ablation.ColmapAblationBackend",
                return_value=_MockBackend(fail_method="sift_lightglue"),
            ):
                code = main(["--scene-dir", str(scene), "--output-dir", str(out_dir), "--device", "cpu"])
            self.assertEqual(code, 1)
            loaded = json.loads((out_dir / "ablation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["methods"]["colmap_sift"]["status"], "success")
            self.assertEqual(loaded["methods"]["sift_lightglue"]["status"], "error")
            self.assertIn("simulated failure", loaded["methods"]["sift_lightglue"]["error"])

            ok_dir = tmp_path / "ablation_ok"
            with patch(
                "spatial_imc.reconstruction.ablation.ColmapAblationBackend",
                return_value=_MockBackend(),
            ):
                ok_code = main(["--scene-dir", str(scene), "--output-dir", str(ok_dir), "--device", "cpu"])
            self.assertEqual(ok_code, 0)
            self.assertTrue((ok_dir / "ablation_summary.json").is_file())

    def test_scene_method_metrics_enforces_invariants(self):
        from spatial_imc.foundation.da3_reconstructor import DA3ReconstructionResult
        from spatial_imc.foundation.route import FoundationSceneBenchmark

        with self.assertRaises(ValueError):
            SceneMethodMetrics(
                method="colmap_sift",
                status="success",
                registered_images=4,
                total_images=3,
                num_points3d=100,
                mean_reprojection_error=0.5,
                elapsed_seconds=1.0,
            )
        for bad_maa in (-0.01, 1.05):
            with self.assertRaises(ValueError):
                SceneMethodMetrics(
                    method="colmap_sift",
                    status="success",
                    registered_images=2,
                    total_images=3,
                    num_points3d=100,
                    mean_reprojection_error=0.5,
                    elapsed_seconds=1.0,
                    maa_score=bad_maa,
                )
        with self.assertRaises(ValueError):
            SceneMethodMetrics(
                method="colmap_sift",
                status="success",
                registered_images=2,
                total_images=3,
                num_points3d=-1,
                mean_reprojection_error=0.5,
                elapsed_seconds=1.0,
            )
        with self.assertRaises(ValueError):
            DA3ReconstructionResult(
                model_id="da3",
                num_images=3,
                registered_images=4,
                num_points3d=10,
                elapsed_seconds=0.1,
            )
        with self.assertRaises(ValueError):
            FoundationSceneBenchmark(
                dataset="demo",
                mode="routed_hybrid",
                model_id="da3",
                num_images=3,
                num_clusters=-1,
                cluster_sizes=[],
                num_outliers=0,
                total_points3d=0,
                elapsed_seconds=0.1,
            )


if __name__ == "__main__":
    unittest.main()
