"""Strict LightGlue checkpoint migration and SIFT+LightGlue pair matching."""
from __future__ import annotations

from spatial_imc.matching.lightglue_loader import (
    BUFFER,
    FIXED_CONFIG,
    Rejected,
    bytes_equal,
    derived_buffer,
    load_migrated_state_dict,
    offline,
    remap_legacy_state_dict,
    strict_load,
    tensor_bytes,
    validate_and_migrate,
)
from spatial_imc.matching.lightglue_matcher import (
    MatchResult,
    extract_reciprocal_matches,
    match_sift_pair,
    to_lightglue_tensors,
)

__all__ = [
    "BUFFER",
    "FIXED_CONFIG",
    "MatchResult",
    "Rejected",
    "bytes_equal",
    "derived_buffer",
    "extract_reciprocal_matches",
    "load_migrated_state_dict",
    "match_sift_pair",
    "offline",
    "remap_legacy_state_dict",
    "strict_load",
    "tensor_bytes",
    "to_lightglue_tensors",
    "validate_and_migrate",
]
