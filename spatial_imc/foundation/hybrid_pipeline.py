"""Compatibility facade re-exporting partition, route, and Sim(3) fuse modules.

Core implementations live in:
  - ``spatial_imc.foundation.partition`` (match-graph partitioning, bridges, spectral split)
  - ``spatial_imc.foundation.route``     (topology-aware BA vs. DA3 routing)
  - ``spatial_imc.foundation.fuse``      (Umeyama/RANSAC Sim(3) alignment & submap fusion)
"""
from __future__ import annotations

from spatial_imc.foundation.fuse import (
    fuse_submap_pointclouds_sim3,
    merge_overlapping_submap_poses,
    transform_points_sim3,
    umeyama_sim3_align,
    umeyama_sim3_align_robust,
)
from spatial_imc.foundation.partition import (
    IMAGE_EXTS,
    GraphPartitionResult,
    _find_bridges,
    _split_oversized_component_spectrally,
    list_scene_images,
    partition_match_graph_to_clusters,
    split_cluster_with_overlap,
)
from spatial_imc.foundation.route import (
    FoundationSceneBenchmark,
    RoutingPolicy,
    run_graph_partitioned_foundation_3d,
    run_naive_foundation_3d,
    run_routed_hybrid_3d,
    should_route_pose_conditioned,
)

__all__ = [
    "IMAGE_EXTS",
    "GraphPartitionResult",
    "FoundationSceneBenchmark",
    "RoutingPolicy",
    "_find_bridges",
    "_split_oversized_component_spectrally",
    "list_scene_images",
    "partition_match_graph_to_clusters",
    "split_cluster_with_overlap",
    "umeyama_sim3_align",
    "umeyama_sim3_align_robust",
    "transform_points_sim3",
    "fuse_submap_pointclouds_sim3",
    "merge_overlapping_submap_poses",
    "should_route_pose_conditioned",
    "run_naive_foundation_3d",
    "run_graph_partitioned_foundation_3d",
    "run_routed_hybrid_3d",
]
