"""Modular SIFT + LightGlue pair matcher bridging COLMAP features to COLMAP matches."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from collections.abc import Callable

import numpy as np

from spatial_imc.features.sift_adapter import adapt_features


@dataclass(frozen=True)
class MatchResult:
    """Reciprocal match indices and confidence scores for one image pair."""

    matches: np.ndarray  # shape (K, 2), dtype uint32
    scores: np.ndarray   # shape (K,), dtype float32
    stop_layer: int | None = None


def to_lightglue_tensors(
    keypoints: np.ndarray,
    descriptors: np.ndarray,
    image_size: tuple[int, int] | list[int] | np.ndarray,
    torch_module: Any,
    *,
    normalization: str = "L1_ROOT",
    device: str = "cpu",
) -> dict[str, Any]:
    """Adapt COLMAP SIFT arrays into batched ``(1, N, ...)`` LightGlue float32 tensors."""
    adapted = adapt_features(keypoints, descriptors, image_size, normalization=normalization)
    dev = torch_module.device(device)
    return {
        "keypoints": torch_module.from_numpy(adapted["keypoints"]).unsqueeze(0).to(dev),
        "scales": torch_module.from_numpy(adapted["scales"]).unsqueeze(0).to(dev),
        "oris": torch_module.from_numpy(adapted["oris"]).unsqueeze(0).to(dev),
        "descriptors": torch_module.from_numpy(adapted["descriptors"]).unsqueeze(0).to(dev),
        "image_size": torch_module.from_numpy(adapted["image_size"]).unsqueeze(0).to(dev),
    }


def extract_reciprocal_matches(
    output: dict[str, Any],
    n0: int,
    n1: int,
    *,
    min_score: float = 0.0,
) -> MatchResult:
    """Extract sorted reciprocal ``(idx0, idx1)`` pairs from a LightGlue output dict."""
    if not 0.0 <= float(min_score) <= 1.0:
        raise ValueError("min_score must be within [0, 1]")

    m0 = np.asarray(
        output["matches0"].detach().cpu() if hasattr(output["matches0"], "detach") else output["matches0"]
    )
    m1 = np.asarray(
        output["matches1"].detach().cpu() if hasattr(output["matches1"], "detach") else output["matches1"]
    )
    s0 = np.asarray(
        output["matching_scores0"].detach().cpu()
        if hasattr(output["matching_scores0"], "detach")
        else output["matching_scores0"],
        dtype=np.float32,
    )

    if m0.shape != (1, n0) or m1.shape != (1, n1) or s0.shape != (1, n0):
        raise ValueError(
            f"unexpected LightGlue output shapes: m0={m0.shape}, m1={m1.shape}, s0={s0.shape}"
        )

    row0 = m0[0]
    row1 = m1[0]
    scores0 = s0[0]

    valid_i = np.flatnonzero(row0 >= 0)
    if len(valid_i) == 0:
        return MatchResult(
            matches=np.empty((0, 2), dtype=np.uint32),
            scores=np.empty((0,), dtype=np.float32),
            stop_layer=int(output["stop"]) if "stop" in output and output["stop"] is not None else None,
        )

    cand_j = row0[valid_i]
    if np.any(cand_j >= n1):
        raise ValueError("matches0 index out of bounds")
    if not np.array_equal(row1[cand_j], valid_i):
        raise ValueError("nonreciprocal LightGlue matches0/matches1 mapping")

    pair_scores = scores0[valid_i]
    keep = pair_scores >= np.float32(min_score)
    kept_i = valid_i[keep].astype(np.uint32, copy=False)
    kept_j = cand_j[keep].astype(np.uint32, copy=False)
    kept_scores = pair_scores[keep].astype(np.float32, copy=False)
    matches = (
        np.column_stack((kept_i, kept_j)) if len(kept_i) else np.empty((0, 2), dtype=np.uint32)
    )

    stop_layer = int(output["stop"]) if "stop" in output and output["stop"] is not None else None
    return MatchResult(matches=matches, scores=kept_scores, stop_layer=stop_layer)


def match_sift_pair(
    model: Callable[[dict[str, Any]], dict[str, Any]],
    kpts0: np.ndarray,
    desc0: np.ndarray,
    size0: tuple[int, int] | list[int] | np.ndarray,
    kpts1: np.ndarray,
    desc1: np.ndarray,
    size1: tuple[int, int] | list[int] | np.ndarray,
    torch_module: Any,
    *,
    normalization: str = "L1_ROOT",
    device: str = "cpu",
    min_score: float = 0.0,
) -> MatchResult:
    """Adapt two COLMAP SIFT feature sets and run LightGlue matching under inference_mode."""
    n0 = int(np.asarray(kpts0).shape[0])
    n1 = int(np.asarray(kpts1).shape[0])
    if n0 == 0 or n1 == 0:
        # Validate even empty inputs against the adapter contract before short-circuiting.
        adapt_features(kpts0, desc0, size0, normalization=normalization)
        adapt_features(kpts1, desc1, size1, normalization=normalization)
        return MatchResult(
            matches=np.empty((0, 2), dtype=np.uint32),
            scores=np.empty((0,), dtype=np.float32),
            stop_layer=None,
        )

    payload = {
        "image0": to_lightglue_tensors(
            kpts0, desc0, size0, torch_module, normalization=normalization, device=device
        ),
        "image1": to_lightglue_tensors(
            kpts1, desc1, size1, torch_module, normalization=normalization, device=device
        ),
    }
    with torch_module.inference_mode():
        output = model(payload)
    return extract_reciprocal_matches(output, n0, n1, min_score=min_score)
