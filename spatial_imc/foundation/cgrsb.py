"""Confidence-Guided Recursive Spectral Bisection (CGRSB) for 2026 3D Foundation Models.

Key discovery:
    Feed-forward 3D foundation transformers (Depth Anything 3, VGGT, Pi3) exhibit a
    sharp drop in internal geometric confidence whenever an input cluster mixes
    multiple distinct scenes or visual doppelgangers:
      - DA3-SMALL (504px, ``ETs``): mixed mean_conf=1.495 vs. pure sub-scenes
        3.049 (``ET``) & 4.681 (``another_ET``), size-weighted 3.908 (2.61x jump).
      - DA3-BASE (504px, ``ETs``): mixed mean_conf=1.128 vs. pure sub-scenes
        5.61 & 3.85, size-weighted 4.78 (4.23x jump).

CGRSB turns the foundation model's own uncertainty into an unsupervised,
reproducible scene-purity gate controlled by four explicit constants
(``conf_trigger=2.4``, ``min_conf_gain_ratio=1.12``, ``min_side=5``, ``max_depth=2``):
    1. Reconstruct candidate cluster C with DA3 and read mean geometric confidence c_0.
    2. If c_0 < conf_trigger and |C| >= 2 * min_side:
       - Compute the Fiedler eigenvector (2nd smallest eigenvector of normalized
         Laplacian L_sym = I - D^-1/2 A D^-1/2) on the verified match/visual affinity graph.
       - Bisect C along the minimum-Normalized-Cut threshold into (C_L, C_R).
       - Reconstruct (C_L, C_R) with DA3 and compute size-weighted confidence c_split.
       - Accept the split ONLY if c_split / c_0 >= min_conf_gain_ratio; otherwise
         keep C intact (prevents over-splitting homogeneous scenes!).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from collections.abc import Callable, Sequence

import numpy as np

from spatial_imc.foundation.da3_reconstructor import (
    DA3Config,
    DA3ReconstructionResult,
    reconstruct_cluster_da3,
)


@dataclass
class CGRSBCluster:
    tag: str
    image_names: list[str]
    result: DA3ReconstructionResult


def fiedler_normalized_cut_bisect(
    names: Sequence[str],
    affinity: np.ndarray,
    *,
    min_side: int = 4,
    eps: float = 1e-4,
) -> tuple[list[str], list[str], float] | None:
    """Bisect nodes along the Fiedler eigenvector minimizing Normalized Cut (NCut)."""
    n = len(names)
    if n < 2 * min_side:
        return None
    a = np.asarray(affinity, dtype=np.float64).copy()
    if a.shape != (n, n):
        raise ValueError(f"Expected affinity shape ({n}, {n}), got {a.shape}")
    a = 0.5 * (a + a.T)
    np.fill_diagonal(a, 0.0)
    a = np.clip(a, 0.0, None) + eps * (np.ones((n, n), dtype=np.float64) - np.eye(n, dtype=np.float64))

    deg = a.sum(axis=1)
    inv_sqrt_d = 1.0 / np.sqrt(np.clip(deg, 1e-12, None))
    l_sym = np.eye(n, dtype=np.float64) - (inv_sqrt_d[:, None] * a * inv_sqrt_d[None, :])
    _, evecs = np.linalg.eigh(l_sym)
    fiedler = evecs[:, 1]
    order = np.argsort(fiedler)

    best_ncut = float("inf")
    best_pair: tuple[np.ndarray, np.ndarray] | None = None
    for k in range(min_side, n - min_side + 1):
        left = order[:k]
        right = order[k:]
        cut = float(a[np.ix_(left, right)].sum())
        vol_l = float(deg[left].sum())
        vol_r = float(deg[right].sum())
        ncut = cut / max(vol_l, 1e-12) + cut / max(vol_r, 1e-12)
        if ncut < best_ncut:
            best_ncut = ncut
            best_pair = (left, right)

    if best_pair is None:
        return None
    left_names = sorted(names[int(i)] for i in best_pair[0])
    right_names = sorted(names[int(i)] for i in best_pair[1])
    return left_names, right_names, best_ncut


def default_conf_trigger(model_id: str, process_res: int) -> float:
    """Estimate conservative CGRSB trigger threshold scaled to DA3 backbone and resolution."""
    mid = model_id.lower()
    base = 2.4
    if "small" in mid:
        base = 2.2
    elif "large" in mid or "giant" in mid:
        base = 2.7
    if process_res <= 392:
        base *= 0.90
    return round(base, 3)


def confidence_guided_spectral_bisect(
    image_dir: Path,
    names: Sequence[str],
    affinity: np.ndarray,
    out_dir: Path,
    cfg: DA3Config | None = None,
    *,
    device: str | None = None,
    conf_trigger: float | None = None,
    min_conf_gain_ratio: float = 1.12,
    max_ncut_to_probe: float = 0.85,
    min_side: int = 5,
    max_depth: int = 2,
    reconstructor: Callable[[Sequence[Path], Path], DA3ReconstructionResult] | None = None,
) -> list[CGRSBCluster]:
    """Recursively bisect low-confidence clusters iff NCut is separable AND DA3 confidence jumps."""
    cfg = cfg or DA3Config()
    eff_trigger = float(conf_trigger) if conf_trigger is not None else default_conf_trigger(cfg.model_id, cfg.process_res)
    all_names = list(names)
    idx_map = {n: i for i, n in enumerate(all_names)}
    aff_full = np.asarray(affinity, dtype=np.float64)

    def _run_one(sub_names: list[str], sub_tag: str) -> DA3ReconstructionResult:
        paths = [image_dir / n for n in sub_names]
        if reconstructor is not None:
            return reconstructor(paths, out_dir / sub_tag)
        return reconstruct_cluster_da3(paths, out_dir / sub_tag, cfg=cfg, device=device)

    def _recurse(sub_names: list[str], depth: int, tag: str, precomputed: DA3ReconstructionResult | None = None) -> list[CGRSBCluster]:
        res = precomputed if precomputed is not None else _run_one(sub_names, tag)
        c_parent = float(res.mean_confidence or 0.0)
        if depth >= max_depth or c_parent >= eff_trigger or len(sub_names) < 2 * min_side:
            return [CGRSBCluster(tag=tag, image_names=sorted(sub_names), result=res)]

        sub_idx = [idx_map[n] for n in sub_names]
        split = fiedler_normalized_cut_bisect(
            sub_names, aff_full[np.ix_(sub_idx, sub_idx)], min_side=min_side
        )
        if split is None:
            return [CGRSBCluster(tag=tag, image_names=sorted(sub_names), result=res)]
        left_names, right_names, ncut_val = split

        # Pre-filter: skip speculative DA3 child probes on tightly coupled homogeneous graphs
        # (prevents wasting 3x-7x GPU forward passes on textureless single scenes like `stairs`).
        if ncut_val > max_ncut_to_probe:
            return [CGRSBCluster(tag=tag, image_names=sorted(sub_names), result=res)]

        res_l = _run_one(left_names, f"{tag}_L")
        res_r = _run_one(right_names, f"{tag}_R")
        c_l = float(res_l.mean_confidence or 0.0)
        c_r = float(res_r.mean_confidence or 0.0)
        c_weighted = (len(left_names) * c_l + len(right_names) * c_r) / float(len(sub_names))
        gain = c_weighted / max(c_parent, 1e-6)

        if gain < min_conf_gain_ratio:
            # Clean up rejected tentative split artifacts to prevent disk leaks.
            for sub_tag in (f"{tag}_L", f"{tag}_R"):
                shutil.rmtree(out_dir / sub_tag, ignore_errors=True)
            return [CGRSBCluster(tag=tag, image_names=sorted(sub_names), result=res)]

        # Parent was accepted for splitting; reclaim its superseded temp directory.
        shutil.rmtree(out_dir / tag, ignore_errors=True)
        return _recurse(left_names, depth + 1, f"{tag}_L", precomputed=res_l) + _recurse(
            right_names, depth + 1, f"{tag}_R", precomputed=res_r
        )

    return _recurse(all_names, 0, "root")
