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
    partition_match_graph_to_clusters,
)

__all__ = [
    "CGRSBCluster",
    "DA3Config",
    "DA3ReconstructionResult",
    "confidence_guided_spectral_bisect",
    "fiedler_normalized_cut_bisect",
    "partition_match_graph_to_clusters",
    "reconstruct_cluster_da3",
    "unproject_depth_to_world_points",
]
