"""SOTA learned sparse feature extractors + LightGlue matchers (ALIKED / DISK / SIFT).

Uses Kornia's Apache-2.0 ALIKED + LightGlue and DISK + LightGlue pipelines with
thread-safe singleton GPU model caching for low-latency production serving.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

import numpy as np


SUPPORTED_NEURAL_METHODS = ("aliked_lightglue", "disk_lightglue")


@dataclass(frozen=True)
class LocalFeatureSet:
    """Extracted keypoints and descriptors for one image in original pixel coordinates."""

    keypoints: np.ndarray     # (N, 2) float32 (x, y) in original image coords
    descriptors: np.ndarray   # (N, D) float32
    scores: np.ndarray        # (N,) float32
    image_size: tuple[int, int]  # (width, height)


@dataclass(frozen=True)
class PairMatchOutput:
    """Reciprocal feature correspondences and confidence scores."""

    matches: np.ndarray  # (K, 2) uint32
    scores: np.ndarray   # (K,) float32


class _ModelCache:
    """Singleton GPU/CPU cache so web API requests do not reload weights per call."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str], Any] = {}

    def get(self, key: tuple[str, str], factory):
        with self._lock:
            if key not in self._cache:
                self._cache[key] = factory()
            return self._cache[key]

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


MODEL_CACHE = _ModelCache()


def _resolve_device(device: str, torch_mod: Any) -> str:
    if device == "auto":
        return "cuda" if torch_mod.cuda.is_available() else "cpu"
    if device == "cuda" and not torch_mod.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return device


def load_kornia_extractor_and_matcher(method: str, device: str = "auto") -> tuple[Any, Any, str]:
    """Load and cache ``(extractor, matcher, resolved_device)`` for ALIKED/DISK + LightGlue."""
    if method not in SUPPORTED_NEURAL_METHODS:
        raise ValueError(f"Unsupported neural method: {method!r}; expected one of {SUPPORTED_NEURAL_METHODS}")

    import kornia.feature as KF
    import torch

    dev = _resolve_device(device, torch)

    def _build():
        if method == "aliked_lightglue":
            ext = KF.ALIKED.from_pretrained("aliked-n16", max_num_keypoints=2048, device=dev).eval()
            matcher = KF.LightGlue(features="aliked").eval().to(dev)
        else:
            ext = KF.DISK.from_pretrained("depth").eval().to(dev)
            matcher = KF.LightGlue(features="disk").eval().to(dev)
        return ext, matcher

    ext, matcher = MODEL_CACHE.get((method, dev), _build)
    return ext, matcher, dev


def extract_neural_features(
    image_path: Path,
    method: str = "aliked_lightglue",
    *,
    max_image_size: int = 1024,
    max_num_keypoints: int = 2048,
    device: str = "auto",
) -> LocalFeatureSet:
    """Extract ALIKED or DISK keypoints/descriptors scaled back to original image pixels."""
    from PIL import Image
    import torch

    ext, _, dev = load_kornia_extractor_and_matcher(method, device=device)
    with Image.open(image_path) as raw_im:
        im = raw_im.convert("RGB")
    orig_w, orig_h = im.size
    scale = min(1.0, float(max_image_size) / float(max(orig_w, orig_h)))
    if scale < 1.0:
        new_w = max(16, int(round(orig_w * scale)))
        new_h = max(16, int(round(orig_h * scale)))
        # Ensure multiples of 16 for DISK U-Net compatibility
        new_w = max(16, (new_w // 16) * 16)
        new_h = max(16, (new_h // 16) * 16)
        im_resized = im.resize((new_w, new_h), Image.Resampling.BILINEAR)
    else:
        new_w = max(16, (orig_w // 16) * 16)
        new_h = max(16, (orig_h // 16) * 16)
        im_resized = im.resize((new_w, new_h), Image.Resampling.BILINEAR) if (new_w, new_h) != (orig_w, orig_h) else im

    arr = np.asarray(im_resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dev)

    with torch.inference_mode():
        if method == "aliked_lightglue":
            out = ext(tensor)[0]
            kpts = out.keypoints.detach().cpu().numpy().astype(np.float32)
            desc = out.descriptors.detach().cpu().numpy().astype(np.float32)
            sc = out.keypoint_scores.detach().cpu().numpy().astype(np.float32)
        else:
            out = ext(tensor, n=max_num_keypoints, pad_if_not_divisible=True)[0]
            kpts = out.keypoints.detach().cpu().numpy().astype(np.float32)
            desc = out.descriptors.detach().cpu().numpy().astype(np.float32)
            sc = out.detection_scores.detach().cpu().numpy().astype(np.float32)

    if len(kpts) > max_num_keypoints:
        top = np.argsort(-sc)[:max_num_keypoints]
        kpts, desc, sc = kpts[top], desc[top], sc[top]

    # Map keypoints back to original image coordinate system
    sx = float(orig_w) / float(new_w)
    sy = float(orig_h) / float(new_h)
    if len(kpts):
        kpts = kpts.copy()
        kpts[:, 0] *= sx
        kpts[:, 1] *= sy

    return LocalFeatureSet(
        keypoints=kpts,
        descriptors=desc,
        scores=sc,
        image_size=(orig_w, orig_h),
    )


def match_neural_feature_pair(
    feat0: LocalFeatureSet,
    feat1: LocalFeatureSet,
    method: str = "aliked_lightglue",
    *,
    min_score: float = 0.25,
    device: str = "auto",
) -> PairMatchOutput:
    """Match two ``LocalFeatureSet`` objects with Kornia LightGlue and confidence gating."""
    if len(feat0.keypoints) == 0 or len(feat1.keypoints) == 0:
        return PairMatchOutput(
            matches=np.empty((0, 2), dtype=np.uint32),
            scores=np.empty((0,), dtype=np.float32),
        )

    import torch

    _, matcher, dev = load_kornia_extractor_and_matcher(method, device=device)
    payload = {
        "image0": {
            "keypoints": torch.from_numpy(feat0.keypoints).unsqueeze(0).to(dev),
            "descriptors": torch.from_numpy(feat0.descriptors).unsqueeze(0).to(dev),
            "image_size": torch.tensor([[float(feat0.image_size[0]), float(feat0.image_size[1])]], device=dev),
        },
        "image1": {
            "keypoints": torch.from_numpy(feat1.keypoints).unsqueeze(0).to(dev),
            "descriptors": torch.from_numpy(feat1.descriptors).unsqueeze(0).to(dev),
            "image_size": torch.tensor([[float(feat1.image_size[0]), float(feat1.image_size[1])]], device=dev),
        },
    }
    with torch.inference_mode():
        out = matcher(payload)

    matches_list = out["matches"]
    scores_list = out["scores"]
    m_item = (
        matches_list[0]
        if isinstance(matches_list, (list, tuple)) or getattr(matches_list, "ndim", 0) == 3
        else matches_list
    )
    s_item = (
        scores_list[0]
        if isinstance(scores_list, (list, tuple)) or getattr(scores_list, "ndim", 0) == 2
        else scores_list
    )
    m_arr = m_item.detach().cpu().numpy()
    s_arr = s_item.detach().cpu().numpy().astype(np.float32)

    if len(m_arr) == 0:
        return PairMatchOutput(
            matches=np.empty((0, 2), dtype=np.uint32),
            scores=np.empty((0,), dtype=np.float32),
        )

    keep = s_arr >= np.float32(min_score)
    m_kept = m_arr[keep].astype(np.uint32, copy=False)
    s_kept = s_arr[keep].astype(np.float32, copy=False)
    if len(m_kept) == 0:
        return PairMatchOutput(
            matches=np.empty((0, 2), dtype=np.uint32),
            scores=np.empty((0,), dtype=np.float32),
        )
    return PairMatchOutput(matches=m_kept, scores=s_kept)
