"""Frozen fold-detector, collapse-trigger, and Fold-Bridge constants and dataclasses."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

COLMAP_PAIR_ID_STRIDE = 2147483647

# Pre-registered E23 / E19 fold-detector constants (heuristic, calibrated in-sample on IMC25)
DEFAULT_FOLD_CONSTANTS: dict[str, Any] = {
    "max_loop_len": 4,
    "max_l4_cycles": 2500,
    "min_inliers_two_view": 15,
    "reproj_inlier_px": 0.7,
    "min_loop_res_deg": 140.0,
    "min_cross_ang_deg": 20.0,
    "min_ang_gap_deg": 15.0,
    "ang_decay_deg": 25.0,
    "unknown_e_factor": 0.35,
    "bad_edge_ang_deg": 120.0,
    "bad_edge_loop_frac": 0.35,
    "bad_edge_loop_ang_deg": 45.0,
    "min_partition_size": 5,
    "min_ba_covis_pts": 5,
    "min_nocovis_inliers": 30,
}

# Pre-registered E25 Fold-Bridge constants (GT-free Pi3 Sim(3) re-unification of
# unfolded BA halves that fragmented after cross-cut edge blacklisting).
DEFAULT_FOLD_BRIDGE_CONSTANTS: dict[str, float | int] = {
    "min_parent_retention_no_bridge": 0.80,
    "min_fragment_overlap_views": 5,
    "min_matched_views_per_fragment": 5,
    "max_median_rot_err_deg": 15.0,
    "min_center_inlier_ratio": 0.70,
    "center_inlier_rel_thresh": 0.15,
    "max_bridge_views": 96,
}


@dataclass(frozen=True)
class CollapseCriterion:
    """Pre-registered GT-free dataset-level BA collapse criterion (BA stats only)."""

    min_dataset_reg_ratio: float = 0.40
    min_largest_model_sparse_pts: int = 200
    partial_reg_ratio_ceil: float = 0.50
    min_largest_model_share_when_partial: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "rule": (
                f"(dataset_ba_reg_ratio < {self.min_dataset_reg_ratio:.2f}) "
                f"or (largest_model_sparse_pts < {self.min_largest_model_sparse_pts}) "
                f"or (dataset_ba_reg_ratio < {self.partial_reg_ratio_ceil:.2f} "
                f"and largest_model_share < {self.min_largest_model_share_when_partial:.2f})"
            ),
        }


DEFAULT_COLLAPSE_CRITERION = CollapseCriterion()


@dataclass(frozen=True)
class BACollapseStats:
    """Observable GT-free statistics extracted purely from COLMAP BA sub-models."""

    total_images: int
    registered_images: int
    dataset_ba_reg_ratio: float
    num_models: int
    largest_model_images: int
    largest_model_share: float
    largest_model_sparse_pts: int
    total_sparse_pts: int
    collapse_triggered: bool
    trigger_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["trigger_reasons"] = list(self.trigger_reasons)
        return d


@dataclass(frozen=True)
class FoldGuardSummary:
    """Result of running the GT-free fold guard & collapse detector on a BA models directory."""

    checked_models: tuple[str, ...]
    flagged_models: tuple[str, ...]
    fold_detected: bool
    n_folded_pred: int
    n_cross_cut_edges_removed: int
    repaired_models_dir: str | None
    ba_collapse_stats: BACollapseStats
    dataset_ba_reg_ratio: float
    collapse_fallback_triggered: bool
    actual_repair_mode: str = "none"  # "dpp" | "crosscut" | "none"
    fallback_reason: str = ""
    repaired_db_path: str | None = None
    warnings: tuple[str, ...] = ()

    @property
    def checked_model(self) -> str | None:
        return self.checked_models[0] if self.checked_models else None


def exact_sign_test_two_sided(n_pos: int, n_neg: int) -> float:
    """Exact two-sided binomial sign test p-value over non-zero pairs (n_pos + n_neg)."""
    n = int(n_pos) + int(n_neg)
    if n <= 0:
        return 1.0
    k = min(int(n_pos), int(n_neg))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return round(float(min(1.0, 2.0 * tail)), 6)


def rot_angle_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    """Geodesic angle in degrees between two 3x3 rotation matrices."""
    tr = float(np.trace(np.asarray(r1, dtype=np.float64) @ np.asarray(r2, dtype=np.float64).T))
    return float(np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))))


def _camera_k_dist(cam: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract (K, distCoeffs) from a pycolmap Camera for cv2.undistortPoints."""
    m = str(cam.model.name) if hasattr(cam.model, "name") else str(cam.model)
    p = [float(x) for x in cam.params]
    if m == "SIMPLE_PINHOLE":
        f, cx, cy = p[:3]
        return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64), np.zeros(4)
    if m == "PINHOLE":
        fx, fy, cx, cy = p[:4]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64), np.zeros(4)
    if m == "SIMPLE_RADIAL":
        f, cx, cy, k1 = p[:4]
        return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64), np.array([k1, 0, 0, 0], dtype=np.float64)
    if m == "RADIAL":
        f, cx, cy, k1, k2 = p[:5]
        return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64), np.array([k1, k2, 0, 0], dtype=np.float64)
    if m in ("OPENCV", "OPENCV_FISHEYE"):
        fx, fy, cx, cy = p[:4]
        d = np.array(p[4:8], dtype=np.float64) if len(p) >= 8 else np.zeros(4)
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64), d
    f, cx, cy = p[0], p[1], p[2]
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64), np.zeros(4)

