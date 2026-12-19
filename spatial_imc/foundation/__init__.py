"""2025-2026 Feed-Forward 3D Foundation Model backends & graph-partitioned SfM."""
from __future__ import annotations

from spatial_imc.foundation.cgrsb import (
    CGRSBCluster,
    confidence_guided_spectral_bisect,
    fiedler_normalized_cut_bisect,
)
from spatial_imc.foundation.da3_reconstructor import (
    DA3Config,
    DA3ReconstructionResult,
    reconstruct_cluster_da3,
    unproject_depth_to_world_points,
)
from spatial_imc.foundation.hybrid_pipeline import (
    merge_overlapping_submap_poses,
    partition_match_graph_to_clusters,
    run_routed_hybrid_3d,
    split_cluster_with_overlap,
    transform_points_sim3,
    umeyama_sim3_align,
)
from spatial_imc.foundation.orchestrator import (
    EndToEndResult,
    OrchestratorConfig,
    compute_capture_qa,
    run_end_to_end_routed_hybrid,
)

__all__ = [
    "CGRSBCluster",
    "DA3Config",
    "DA3ReconstructionResult",
    "EndToEndResult",
    "OrchestratorConfig",
    "compute_capture_qa",
    "confidence_guided_spectral_bisect",
    "fiedler_normalized_cut_bisect",
    "merge_overlapping_submap_poses",
    "partition_match_graph_to_clusters",
    "reconstruct_cluster_da3",
    "run_end_to_end_routed_hybrid",
    "run_routed_hybrid_3d",
    "split_cluster_with_overlap",
    "transform_points_sim3",
    "umeyama_sim3_align",
    "unproject_depth_to_world_points",
]
