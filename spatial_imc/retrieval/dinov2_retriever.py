"""DINOv2 global descriptor extraction and top-K pair retrieval for large-scale SfM.

Replaces O(N^2) exhaustive matching on 100-500+ image scenes with O(N * K)
visual retrieval while supplying visual cosine similarity features to the
match-graph edge pruner.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PairCandidate:
    """One retrieved candidate image pair with global visual similarity."""

    idx0: int
    idx1: int
    name0: str
    name1: str
    similarity: float


def select_topk_pairs(
    embeddings: np.ndarray,
    image_names: list[str],
    *,
    top_k: int = 20,
    min_similarity: float = 0.0,
    exhaustive_below: int = 30,
) -> tuple[list[PairCandidate], np.ndarray]:
    """Select symmetric top-K candidate pairs from L2-normalized image embeddings.

    Returns ``(pairs, sim_matrix)`` where ``pairs`` has ``idx0 < idx1`` sorted by
    descending similarity. For small scenes (``N <= exhaustive_below``), all
    ``N*(N-1)/2`` pairs are returned with their cosine similarities attached.
    """
    emb = np.asarray(embeddings, dtype=np.float32)
    n = len(image_names)
    if emb.ndim != 2 or emb.shape[0] != n:
        raise ValueError(f"embeddings shape {emb.shape} does not match {n} image_names")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = emb / np.maximum(norms, 1e-8)
    sim = np.clip(emb_norm @ emb_norm.T, -1.0, 1.0)
    np.fill_diagonal(sim, -2.0)

    selected: set[tuple[int, int]] = set()
    if n <= exhaustive_below:
        for i in range(n):
            for j in range(i + 1, n):
                if float(sim[i, j]) >= min_similarity:
                    selected.add((i, j))
    else:
        k = min(top_k, max(1, n - 1))
        for i in range(n):
            nbrs = np.argsort(-sim[i])[:k]
            for j in nbrs:
                j_int = int(j)
                if j_int == i or float(sim[i, j_int]) < min_similarity:
                    continue
                lo, hi = (i, j_int) if i < j_int else (j_int, i)
                selected.add((lo, hi))

    pairs = [
        PairCandidate(
            idx0=i,
            idx1=j,
            name0=image_names[i],
            name1=image_names[j],
            similarity=round(float(sim[i, j]), 6),
        )
        for i, j in sorted(selected, key=lambda p: (-float(sim[p[0], p[1]]), p[0], p[1]))
    ]
    np.fill_diagonal(sim, 1.0)
    return pairs, sim


class VisualRetriever:
    """Lazy-loading DINOv2 (timm) or color-histogram fallback global image embedder."""

    def __init__(
        self,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        device: str = "auto",
        image_size: int = 224,
        allow_fallback: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device_pref = device
        self.image_size = image_size
        self.allow_fallback = allow_fallback
        self._model: Any = None
        self._transform: Any = None
        self._device: str = "cpu"
        self._backend: str = "uninitialized"
        self.last_error: str | None = None

    @property
    def backend_name(self) -> str:
        return self._backend

    def _ensure_loaded(self) -> None:
        if self._backend != "uninitialized":
            return
        try:
            import timm
            import torch

            self._device = (
                "cuda"
                if (self.device_pref == "cuda" or (self.device_pref == "auto" and torch.cuda.is_available()))
                else "cpu"
            )
            model = timm.create_model(self.model_name, pretrained=True, num_classes=0)
            model.eval().to(self._device)
            cfg = timm.data.resolve_model_data_config(model)
            self._transform = timm.data.create_transform(**cfg, is_training=False)
            self._model = model
            self._backend = f"timm:{self.model_name}"
            self.last_error = None
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            if not self.allow_fallback:
                raise RuntimeError(
                    f"DINOv2 retriever ({self.model_name}) failed to load and allow_fallback=False: {self.last_error}"
                ) from exc
            self._model = None
            self._backend = "histogram_fallback"

    def embed_images(self, image_paths: list[Path], batch_size: int = 16) -> np.ndarray:
        """Compute L2-normalized global descriptors for ``image_paths``."""
        from PIL import Image

        self._ensure_loaded()
        if not image_paths:
            return np.empty((0, 1), dtype=np.float32)

        if self._model is not None:
            import torch

            vecs = []
            with torch.inference_mode():
                for start in range(0, len(image_paths), batch_size):
                    batch_paths = image_paths[start : start + batch_size]
                    tensors = []
                    for p in batch_paths:
                        with Image.open(p) as raw_im:
                            tensors.append(self._transform(raw_im.convert("RGB")))
                    x = torch.stack(tensors, dim=0).to(self._device)
                    feats = self._model(x).float()
                    feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
                    vecs.append(feats.cpu().numpy())
            return np.vstack(vecs).astype(np.float32)

        # Deterministic offline spatial-color histogram fallback (no network required)
        out = []
        for p in image_paths:
            with Image.open(p) as raw_im:
                arr = np.asarray(raw_im.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
            hists = []
            for ch in range(3):
                h, _ = np.histogram(arr[:, :, ch], bins=32, range=(0.0, 1.0))
                hists.append(h.astype(np.float32))
            # Add 4x4 spatial mean RGB grid (48 dims) -> total 144 dims
            grid = arr.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3)).ravel().astype(np.float32)
            vec = np.concatenate(hists + [grid])
            norm = float(np.linalg.norm(vec))
            out.append(vec / max(norm, 1e-8))
        return np.vstack(out).astype(np.float32)
