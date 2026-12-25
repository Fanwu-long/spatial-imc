"""GPU/CPU ablation runner comparing COLMAP SIFT vs confidence-gated SIFT + LightGlue.

Native dependencies (`pycolmap`, `torch`, `lightglue`) are imported lazily so CLI
validation, config checks, and mock-backend unit tests run in lightweight environments.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Protocol
from collections.abc import Callable


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VALID_METHODS = ("colmap_sift", "sift_lightglue")
COLMAP_PAIR_ID_STRIDE = 2147483647


@dataclass(frozen=True)
class AblationConfig:
    """Validated configuration for a single-scene SIFT vs SIFT+LightGlue ablation."""

    scene_dir: Path
    output_dir: Path
    methods: tuple[str, ...] = VALID_METHODS
    device: str = "auto"
    max_image_size: int = 1280
    max_num_features: int = 8192
    num_threads: int = 8
    min_score: float = 0.50
    seed: int = 42
    lightglue_checkpoint: Path | None = None
    gt_csv: Path | None = None
    thresholds_csv: Path | None = None


@dataclass(frozen=True)
class SceneMethodMetrics:
    """Structured reconstruction metrics for one matching method on a scene."""

    method: str
    status: str
    registered_images: int
    total_images: int
    num_points3d: int
    mean_reprojection_error: float | None
    elapsed_seconds: float
    maa_score: float | None = None
    model_count: int = 0
    error: str | None = None

    def __post_init__(self) -> None:
        if self.total_images < 0:
            raise ValueError(f"total_images must be >= 0, got {self.total_images}")
        if self.registered_images < 0 or self.registered_images > self.total_images:
            raise ValueError(
                f"registered_images ({self.registered_images}) must be in [0, total_images={self.total_images}]"
            )
        if self.num_points3d < 0:
            raise ValueError(f"num_points3d must be >= 0, got {self.num_points3d}")
        if self.model_count < 0:
            raise ValueError(f"model_count must be >= 0, got {self.model_count}")
        if self.mean_reprojection_error is not None and self.mean_reprojection_error < 0.0:
            raise ValueError(f"mean_reprojection_error must be >= 0, got {self.mean_reprojection_error}")
        if self.elapsed_seconds < 0:
            raise ValueError(f"elapsed_seconds must be >= 0, got {self.elapsed_seconds}")
        if self.maa_score is not None and not (0.0 <= self.maa_score <= 1.0):
            raise ValueError(f"maa_score must be in [0, 1], got {self.maa_score}")


class AblationBackend(Protocol):
    """Protocol for running a reconstruction method on a scene directory."""

    def run_method(
        self,
        method: str,
        scene_dir: Path,
        work_dir: Path,
        image_names: list[str],
        config: AblationConfig,
    ) -> SceneMethodMetrics:
        ...


def discover_scene_images(scene_dir: Path) -> list[str]:
    """Return sorted relative POSIX image paths inside ``scene_dir``."""
    root = Path(scene_dir).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"scene_dir must be a directory: {scene_dir}")
    names = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not names:
        raise ValueError(f"no supported images found in scene_dir: {scene_dir}")
    return names


def validate_config(config: AblationConfig) -> list[str]:
    """Validate ablation configuration and return discovered scene image names."""
    if not config.scene_dir.exists() or not config.scene_dir.is_dir():
        raise ValueError(f"scene_dir does not exist or is not a directory: {config.scene_dir}")
    if config.output_dir.resolve().is_relative_to(config.scene_dir.resolve()):
        raise ValueError("output_dir must be outside scene_dir")
    if not config.methods:
        raise ValueError("methods must not be empty")
    unknown = [m for m in config.methods if m not in VALID_METHODS]
    if unknown:
        raise ValueError(f"unsupported methods: {unknown}; expected subset of {VALID_METHODS}")
    if len(set(config.methods)) != len(config.methods):
        raise ValueError(f"duplicate methods in config: {config.methods}")
    if config.device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be one of ('auto', 'cpu', 'cuda'), got {config.device!r}")
    if config.max_image_size <= 0:
        raise ValueError("max_image_size must be positive")
    if config.max_num_features <= 0:
        raise ValueError("max_num_features must be positive")
    if config.num_threads <= 0:
        raise ValueError("num_threads must be positive")
    if not 0.0 <= float(config.min_score) <= 1.0:
        raise ValueError("min_score must be within [0.0, 1.0]")
    if not 0 <= config.seed <= COLMAP_PAIR_ID_STRIDE:
        raise ValueError(f"seed must be in [0, {COLMAP_PAIR_ID_STRIDE}]")
    if config.lightglue_checkpoint is not None and not config.lightglue_checkpoint.is_file():
        raise ValueError(f"lightglue_checkpoint does not exist: {config.lightglue_checkpoint}")
    if (config.gt_csv is None) != (config.thresholds_csv is None):
        raise ValueError("gt_csv and thresholds_csv must be provided together")
    if config.gt_csv is not None and not config.gt_csv.is_file():
        raise ValueError(f"gt_csv does not exist: {config.gt_csv}")
    if config.thresholds_csv is not None and not config.thresholds_csv.is_file():
        raise ValueError(f"thresholds_csv does not exist: {config.thresholds_csv}")
    return discover_scene_images(config.scene_dir)


def _colmap_pair_id(image_id1: int, image_id2: int) -> int:
    if image_id1 > image_id2:
        image_id1, image_id2 = image_id2, image_id1
    return image_id1 * COLMAP_PAIR_ID_STRIDE + image_id2


def _resolve_torch_device(device_pref: str, torch_module: Any) -> str:
    if device_pref == "auto":
        return "cuda" if torch_module.cuda.is_available() else "cpu"
    if device_pref == "cuda" and not torch_module.cuda.is_available():
        raise RuntimeError("device='cuda' requested but torch.cuda.is_available() is False")
    return device_pref


def _summarize_reconstructions(
    method: str,
    reconstructions: dict[Any, Any] | list[Any],
    total_images: int,
    elapsed_seconds: float,
) -> SceneMethodMetrics:
    items = list(reconstructions.values() if isinstance(reconstructions, dict) else reconstructions)
    nonempty = [m for m in items if len(list(m.reg_image_ids())) > 0]
    if not nonempty:
        return SceneMethodMetrics(
            method=method,
            status="zero_reconstruction",
            registered_images=0,
            total_images=total_images,
            num_points3d=0,
            mean_reprojection_error=None,
            elapsed_seconds=elapsed_seconds,
            model_count=len(items),
        )
    best = max(nonempty, key=lambda m: (len(list(m.reg_image_ids())), int(m.num_points3D())))
    return SceneMethodMetrics(
        method=method,
        status="success",
        registered_images=len(list(best.reg_image_ids())),
        total_images=total_images,
        num_points3d=int(best.num_points3D()),
        mean_reprojection_error=float(best.compute_mean_reprojection_error()),
        elapsed_seconds=elapsed_seconds,
        model_count=len(nonempty),
    )


def _load_sift_lightglue_model(config: AblationConfig, torch_module: Any, device: str) -> Any:
    try:
        lightglue_mod = importlib.import_module("lightglue")
        LightGlue = lightglue_mod.LightGlue
    except ImportError as exc:
        raise RuntimeError(
            "lightglue package is required for sift_lightglue ablation on GPU/CPU"
        ) from exc

    if config.lightglue_checkpoint is not None:
        model = LightGlue(features="sift", weights=None)
        state = torch_module.load(
            str(config.lightglue_checkpoint), map_location="cpu", weights_only=True
        )
        from spatial_imc.matching.lightglue_loader import remap_legacy_state_dict

        if any(".self_attn." in k or ".cross_attn." in k for k in state) or any(
            k.startswith(("self_attn.", "cross_attn.")) for k in state
        ):
            state = remap_legacy_state_dict(state)
        if "confidence_thresholds" not in state and hasattr(model, "confidence_thresholds"):
            state["confidence_thresholds"] = model.confidence_thresholds.detach().clone()
        model.load_state_dict(state, strict=True)
    else:
        model = LightGlue(features="sift")
    return model.eval().to(device)


def _populate_lightglue_matches(
    db_path: Path,
    model: Any,
    torch_module: Any,
    device: str,
    min_score: float,
) -> int:
    import numpy as np

    from spatial_imc.matching.lightglue_matcher import match_sift_pair

    total_matches = 0
    with closing(sqlite3.connect(str(db_path))) as db:
        images = dict(db.execute("SELECT image_id, name FROM images ORDER BY image_id"))
        cameras = {
            cid: (int(w), int(h))
            for cid, w, h in db.execute("SELECT camera_id, width, height FROM cameras")
        }
        cam_of_image = dict(db.execute("SELECT image_id, camera_id FROM images"))
        keypoints = {}
        descriptors = {}
        for img_id, rows, cols, data in db.execute(
            "SELECT image_id, rows, cols, data FROM keypoints"
        ):
            arr = np.frombuffer(data, dtype=np.float32) if data else np.empty((0, 6), dtype=np.float32)
            keypoints[img_id] = arr.reshape((rows, cols)) if rows else np.empty((0, 6), dtype=np.float32)
        for img_id, rows, cols, data in db.execute(
            "SELECT image_id, rows, cols, data FROM descriptors"
        ):
            arr = np.frombuffer(data, dtype=np.uint8) if data else np.empty((0, 128), dtype=np.uint8)
            descriptors[img_id] = arr.reshape((rows, cols)) if rows else np.empty((0, 128), dtype=np.uint8)

        db.execute("DELETE FROM matches")
        image_ids = sorted(images.keys())
        rows_to_insert = []
        for idx0 in range(len(image_ids)):
            id0 = image_ids[idx0]
            size0 = cameras[cam_of_image[id0]]
            k0, d0 = keypoints[id0], descriptors[id0]
            for idx1 in range(idx0 + 1, len(image_ids)):
                id1 = image_ids[idx1]
                size1 = cameras[cam_of_image[id1]]
                res = match_sift_pair(
                    model,
                    k0,
                    d0,
                    size0,
                    keypoints[id1],
                    descriptors[id1],
                    size1,
                    torch_module,
                    device=device,
                    min_score=min_score,
                )
                if len(res.matches) > 0:
                    pid = _colmap_pair_id(id0, id1)
                    matches_u32 = np.ascontiguousarray(res.matches, dtype=np.uint32)
                    rows_to_insert.append(
                        (pid, int(matches_u32.shape[0]), 2, matches_u32.tobytes())
                    )
                    total_matches += int(matches_u32.shape[0])

        db.executemany(
            "INSERT INTO matches (pair_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            rows_to_insert,
        )
        db.commit()
    return total_matches


class ColmapAblationBackend:
    """Default pycolmap + LightGlue backend for GPU/CPU execution."""

    def run_method(
        self,
        method: str,
        scene_dir: Path,
        work_dir: Path,
        image_names: list[str],
        config: AblationConfig,
    ) -> SceneMethodMetrics:
        import pycolmap

        work_dir.mkdir(parents=True, exist_ok=True)
        db_path = work_dir / "database.db"
        models_dir = work_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)

        colmap_use_gpu = bool(getattr(pycolmap, "has_cuda", False)) and config.device != "cpu"
        colmap_device = pycolmap.Device.cuda if colmap_use_gpu else pycolmap.Device.cpu

        extraction = pycolmap.FeatureExtractionOptions()
        extraction.use_gpu = colmap_use_gpu
        extraction.num_threads = config.num_threads
        extraction.max_image_size = config.max_image_size
        extraction.sift.max_num_features = config.max_num_features

        mapping = pycolmap.IncrementalPipelineOptions()
        mapping.multiple_models = True
        mapping.min_model_size = 3
        mapping.num_threads = config.num_threads
        mapping.random_seed = config.seed
        mapping.ba_use_gpu = colmap_use_gpu
        mapping.image_names = image_names
        mapping.mapper.num_threads = config.num_threads
        mapping.mapper.random_seed = config.seed
        mapping.triangulation.random_seed = config.seed

        start = time.perf_counter()
        pycolmap.set_random_seed(config.seed)
        pycolmap.extract_features(
            database_path=str(db_path),
            image_path=str(scene_dir),
            image_names=image_names,
            camera_mode=pycolmap.CameraMode.PER_IMAGE,
            camera_model="SIMPLE_RADIAL",
            extraction_options=extraction,
            device=colmap_device,
        )

        if method == "colmap_sift":
            matching = pycolmap.FeatureMatchingOptions()
            matching.use_gpu = colmap_use_gpu
            matching.num_threads = config.num_threads
            matching.guided_matching = False
            verification = pycolmap.TwoViewGeometryOptions()
            verification.ransac.random_seed = config.seed
            pycolmap.match_exhaustive(
                database_path=str(db_path),
                matching_options=matching,
                pairing_options=pycolmap.ExhaustivePairingOptions(),
                verification_options=verification,
                device=colmap_device,
            )
        elif method == "sift_lightglue":
            import torch

            torch_device = _resolve_torch_device(config.device, torch)
            model = _load_sift_lightglue_model(config, torch, torch_device)
            _populate_lightglue_matches(db_path, model, torch, torch_device, config.min_score)
            pairs_path = work_dir / "pairs.txt"
            pair_lines = [
                f"{image_names[i]} {image_names[j]}"
                for i in range(len(image_names))
                for j in range(i + 1, len(image_names))
            ]
            pairs_path.write_text("\n".join(pair_lines) + "\n", encoding="utf-8")
            verification = pycolmap.TwoViewGeometryOptions()
            verification.ransac.random_seed = config.seed
            if hasattr(pycolmap, "verify_matches"):
                pycolmap.verify_matches(
                    database_path=str(db_path),
                    pairs_path=str(pairs_path),
                    options=verification,
                )
        else:
            raise ValueError(f"unsupported method: {method!r}")

        reconstructions = pycolmap.incremental_mapping(
            database_path=str(db_path),
            image_path=str(scene_dir),
            output_path=str(models_dir),
            options=mapping,
        )
        elapsed = time.perf_counter() - start
        return _summarize_reconstructions(method, reconstructions, len(image_names), elapsed)


def compute_comparison_deltas(results: dict[str, SceneMethodMetrics]) -> dict[str, Any]:
    """Compute SIFT+LightGlue minus COLMAP SIFT deltas when both methods are present."""
    if "colmap_sift" not in results or "sift_lightglue" not in results:
        return {}
    base = results["colmap_sift"]
    lg = results["sift_lightglue"]
    delta_reproj = (
        round(lg.mean_reprojection_error - base.mean_reprojection_error, 6)
        if lg.mean_reprojection_error is not None and base.mean_reprojection_error is not None
        else None
    )
    delta_maa = (
        round(lg.maa_score - base.maa_score, 6)
        if lg.maa_score is not None and base.maa_score is not None
        else None
    )
    return {
        "baseline": "colmap_sift",
        "candidate": "sift_lightglue",
        "delta_registered_images": lg.registered_images - base.registered_images,
        "delta_num_points3d": lg.num_points3d - base.num_points3d,
        "delta_reprojection_error": delta_reproj,
        "delta_elapsed_seconds": round(lg.elapsed_seconds - base.elapsed_seconds, 6),
        "delta_maa_score": delta_maa,
    }


def run_ablation(
    config: AblationConfig,
    *,
    backend: AblationBackend | None = None,
    evaluator: Callable[[str, Path, SceneMethodMetrics], float | None] | None = None,
) -> dict[str, Any]:
    """Execute the configured ablation methods and write ``ablation_summary.json``."""
    image_names = validate_config(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    active_backend = backend or ColmapAblationBackend()

    results: dict[str, SceneMethodMetrics] = {}
    for method in config.methods:
        work_dir = config.output_dir / method
        try:
            metrics = active_backend.run_method(
                method, config.scene_dir, work_dir, image_names, config
            )
            if evaluator is not None and metrics.maa_score is None:
                maa = evaluator(method, work_dir, metrics)
                metrics = SceneMethodMetrics(
                    method=metrics.method,
                    status=metrics.status,
                    registered_images=metrics.registered_images,
                    total_images=metrics.total_images,
                    num_points3d=metrics.num_points3d,
                    mean_reprojection_error=metrics.mean_reprojection_error,
                    elapsed_seconds=metrics.elapsed_seconds,
                    maa_score=maa,
                    model_count=metrics.model_count,
                    error=metrics.error,
                )
        except Exception as exc:
            metrics = SceneMethodMetrics(
                method=method,
                status="error",
                registered_images=0,
                total_images=len(image_names),
                num_points3d=0,
                mean_reprojection_error=None,
                elapsed_seconds=0.0,
                maa_score=None,
                model_count=0,
                error=f"{type(exc).__name__}: {exc}",
            )
        results[method] = metrics

    summary = {
        "schema_version": "1.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scene_dir": str(config.scene_dir),
        "output_dir": str(config.output_dir),
        "total_images": len(image_names),
        "config": {
            "methods": list(config.methods),
            "device": config.device,
            "max_image_size": config.max_image_size,
            "max_num_features": config.max_num_features,
            "num_threads": config.num_threads,
            "min_score": config.min_score,
            "seed": config.seed,
            "lightglue_checkpoint": str(config.lightglue_checkpoint)
            if config.lightglue_checkpoint
            else None,
        },
        "methods": {k: asdict(v) for k, v in results.items()},
        "comparison": compute_comparison_deltas(results),
    }

    summary_path = config.output_dir / "ablation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def add_ablate_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--scene-dir", type=Path, required=True, help="Directory of scene images")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory for ablation outputs"
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=VALID_METHODS,
        default=list(VALID_METHODS),
        help="Matching methods to compare",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-image-size", type=int, default=1280)
    parser.add_argument("--max-num-features", type=int, default=8192)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--min-score", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lightglue-checkpoint", type=Path, default=None)
    parser.add_argument("--gt-csv", type=Path, default=None)
    parser.add_argument("--thresholds-csv", type=Path, default=None)
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    return add_ablate_arguments(parser)


def run_from_namespace(args: argparse.Namespace) -> int:
    config = AblationConfig(
        scene_dir=args.scene_dir,
        output_dir=args.output_dir,
        methods=tuple(args.methods),
        device=args.device,
        max_image_size=args.max_image_size,
        max_num_features=args.max_num_features,
        num_threads=args.num_threads,
        min_score=args.min_score,
        seed=args.seed,
        lightglue_checkpoint=args.lightglue_checkpoint,
        gt_csv=args.gt_csv,
        thresholds_csv=args.thresholds_csv,
    )
    try:
        summary = run_ablation(config)
    except ValueError as exc:
        print(f"ablation config error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    has_error = any(m["status"] == "error" for m in summary["methods"].values())
    return 1 if has_error else 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_from_namespace(args)


if __name__ == "__main__":
    raise SystemExit(main())
