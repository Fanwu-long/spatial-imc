"""Feature adaptation contracts bridging COLMAP SIFT to learned matchers."""
from __future__ import annotations

from spatial_imc.features.sift_adapter import (
    adapt_features,
    check_contract,
    iter_existing_edges,
    validate_coordinates_contract,
)

__all__ = [
    "adapt_features",
    "check_contract",
    "iter_existing_edges",
    "validate_coordinates_contract",
]
