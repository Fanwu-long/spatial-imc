"""GT-free rotational fold diagnostics, repair, and BA-statistics collapse package."""
from __future__ import annotations

from spatial_imc.diagnostics._fold.bridge import (
    align_poses_to_reference_sim3,
    apply_sim3_to_w2c_poses,
    unify_fragmented_fold_poses,
)
from spatial_imc.diagnostics._fold.collapse import (
    compute_ba_collapse_stats,
    compute_dataset_ba_reg_ratio,
    evaluate_dataset_ba_collapse,
    run_fold_guarded_clean_ba,
    should_fallback_dataset_collapse,
)
from spatial_imc.diagnostics._fold.constants import (
    COLMAP_PAIR_ID_STRIDE,
    DEFAULT_COLLAPSE_CRITERION,
    DEFAULT_FOLD_BRIDGE_CONSTANTS,
    DEFAULT_FOLD_CONSTANTS,
    BACollapseStats,
    CollapseCriterion,
    FoldGuardSummary,
    _camera_k_dist,
    exact_sign_test_two_sided,
    rot_angle_deg,
)
from spatial_imc.diagnostics._fold.dpp_disambiguator import (
    DoppelgangersPPDisambiguator,
    collect_verified_pairs,
    filter_db_by_pair_probs,
)
from spatial_imc.diagnostics._fold.loops import enumerate_rotation_loops
from spatial_imc.diagnostics._fold.ncut import (
    _max_submodel_overlap,
    detect_fold_for_model,
    normalized_cut_fold_bipartition,
)
from spatial_imc.diagnostics._fold.repair import (
    blacklist_cross_cut_edges,
    blacklist_cross_cut_pairs_multi,
    blacklist_fold_supporting_cross_cut_edges,
    repair_fold_blacklist_all,
    repair_fold_blacklist_supporting,
    repair_fold_split,
    run_deterministic_ba,
)

__all__ = [
    "BACollapseStats",
    "COLMAP_PAIR_ID_STRIDE",
    "CollapseCriterion",
    "DEFAULT_COLLAPSE_CRITERION",
    "DEFAULT_FOLD_BRIDGE_CONSTANTS",
    "DEFAULT_FOLD_CONSTANTS",
    "DoppelgangersPPDisambiguator",
    "FoldGuardSummary",
    "_camera_k_dist",
    "_max_submodel_overlap",
    "align_poses_to_reference_sim3",
    "apply_sim3_to_w2c_poses",
    "blacklist_cross_cut_edges",
    "blacklist_cross_cut_pairs_multi",
    "blacklist_fold_supporting_cross_cut_edges",
    "collect_verified_pairs",
    "compute_ba_collapse_stats",
    "compute_dataset_ba_reg_ratio",
    "detect_fold_for_model",
    "enumerate_rotation_loops",
    "evaluate_dataset_ba_collapse",
    "exact_sign_test_two_sided",
    "filter_db_by_pair_probs",
    "normalized_cut_fold_bipartition",
    "repair_fold_blacklist_all",
    "repair_fold_blacklist_supporting",
    "repair_fold_split",
    "rot_angle_deg",
    "run_deterministic_ba",
    "run_fold_guarded_clean_ba",
    "should_fallback_dataset_collapse",
    "unify_fragmented_fold_poses",
]
