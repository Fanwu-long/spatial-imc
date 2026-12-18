"""3D Structure-from-Motion ablation runner comparing COLMAP SIFT vs SIFT+LightGlue."""
from __future__ import annotations

from spatial_imc.reconstruction.ablation import (
    AblationBackend,
    AblationConfig,
    ColmapAblationBackend,
    SceneMethodMetrics,
    VALID_METHODS,
    compute_comparison_deltas,
    discover_scene_images,
    run_ablation,
    validate_config,
)

__all__ = [
    "AblationBackend",
    "AblationConfig",
    "ColmapAblationBackend",
    "SceneMethodMetrics",
    "VALID_METHODS",
    "compute_comparison_deltas",
    "discover_scene_images",
    "run_ablation",
    "validate_config",
]
