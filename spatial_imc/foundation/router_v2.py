"""Router v2: Monotone, interpretable GT-free per-cluster selection over {BA, DA3, Pi3, Pi3+BA-refine}.

All decision signals are strictly ground-truth-free:
  - BA registration ratio in the cluster
  - BA median reprojection error (px)
  - Pairwise cross-backend relative rotation disagreement (degrees)
  - GT-free rotational fold detector flag on the BA sub-model
  - Cluster size (number of images)

Thresholds are selected strictly via Leave-One-Dataset-Out (LODO) on the 13 IMC25
training collections and frozen for zero-shot evaluation on ETH3D and External E24.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from spatial_imc.diagnostics.fold import rot_angle_deg

PoseMap = dict[str, tuple[np.ndarray, np.ndarray]]
CANDIDATES_V2: tuple[str, ...] = ("BA", "DA3", "Pi3", "Pi3+BA-refine")


def compute_pairwise_pose_disagreement_deg(
    poses_a: PoseMap,
    poses_b: PoseMap,
    *,
    max_pairs: int = 500,
    seed: int = 42,
) -> float | None:
    """GT-free median pairwise relative-rotation disagreement (deg) between two pose estimates."""
    shared = sorted(set(poses_a.keys()) & set(poses_b.keys()))
    n = len(shared)
    if n < 2:
        return None
    pairs: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((i, j))
    if len(pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[int(k)] for k in sorted(idx)]
    errs = []
    for i, j in pairs:
        ni, nj = shared[i], shared[j]
        ra_i, ra_j = poses_a[ni][0], poses_a[nj][0]
        rb_i, rb_j = poses_b[ni][0], poses_b[nj][0]
        r_rel_a = ra_j @ ra_i.T
        r_rel_b = rb_j @ rb_i.T
        errs.append(rot_angle_deg(r_rel_a, r_rel_b))
    return round(float(np.median(errs)), 4) if errs else None


@dataclass(frozen=True)
class ClusterSignalsV2:
    """Strictly GT-free observable signals for one match-graph cluster."""

    cluster_size: int
    ba_reg_ratio: float
    ba_median_reproj_px: float
    ba_fold_detected: bool
    rot_ba_vs_pi3_deg: float | None = None
    rot_pi3_vs_da3_deg: float | None = None
    rot_ba_vs_da3_deg: float | None = None
    pi3_refine_pts: int = 0
    pi3_refine_median_reproj_px: float = 99.0
    rot_pi3_ref_vs_pi3_deg: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RouterV2Policy:
    """Monotone, interpretable cluster-routing policy over {BA, DA3, Pi3, Pi3+BA-refine}.

    Monotonicity guarantees:
      - Higher ``ba_reg_ratio`` and lower ``ba_median_reproj_px`` (with ``ba_fold_detected=False``)
        monotonically increase BA trustworthiness.
      - Setting ``ba_fold_detected=True`` monotonically disqualifies BA.
      - Lower cross-backend disagreement ``rot_ba_vs_pi3_deg`` / ``rot_pi3_vs_da3_deg``
        monotonically favors feed-forward / refined poses.
      - Larger ``cluster_size`` beyond ``ff_max_cluster_size`` monotonically favors BA (when trustworthy).
    """

    prefer_ff_primary: bool = True
    ba_min_reg_ratio: float = 0.60
    ba_max_reproj_px: float = 1.50
    ff_max_cluster_size: int = 64
    cross_agree_max_deg: float = 15.0
    refine_min_pts: int = 100
    refine_max_reproj_px: float = 1.50
    refine_max_rot_shift_deg: float = 15.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_ROUTER_V2_LODO_GRID: list[RouterV2Policy] = [
    RouterV2Policy(
        prefer_ff_primary=pref_ff,
        ba_min_reg_ratio=rho,
        ba_max_reproj_px=reproj,
        ff_max_cluster_size=sz,
        cross_agree_max_deg=deg,
    )
    for pref_ff in (True, False)
    for rho in (0.40, 0.70, 0.90)
    for reproj in (1.20, 2.00)
    for sz in (32, 64, 128)
    for deg in (10.0, 25.0)
]


def _pick_best_ff(sig: ClusterSignalsV2, available: set[str], policy: RouterV2Policy) -> str:
    """Choose best feed-forward / BA-refined candidate monotonically."""
    refine_ok = (
        "Pi3+BA-refine" in available
        and sig.pi3_refine_pts >= policy.refine_min_pts
        and sig.pi3_refine_median_reproj_px <= policy.refine_max_reproj_px
        and (
            sig.rot_pi3_ref_vs_pi3_deg is None
            or sig.rot_pi3_ref_vs_pi3_deg <= policy.refine_max_rot_shift_deg
        )
    )
    if refine_ok:
        return "Pi3+BA-refine"
    if "Pi3" in available:
        return "Pi3"
    if "DA3" in available:
        return "DA3"
    return "BA" if "BA" in available else next(iter(sorted(available)))


def select_cluster_candidate_v2(
    sig: ClusterSignalsV2,
    available: set[str],
    policy: RouterV2Policy,
) -> str:
    """Select one candidate in ``{BA, DA3, Pi3, Pi3+BA-refine}`` using GT-free signals only."""
    if not available:
        raise ValueError("available candidate set must not be empty")

    ba_trustworthy = (
        "BA" in available
        and (not sig.ba_fold_detected)
        and (sig.ba_reg_ratio >= policy.ba_min_reg_ratio)
        and (sig.ba_median_reproj_px <= policy.ba_max_reproj_px)
    )

    if not ba_trustworthy:
        return _pick_best_ff(sig, available, policy)

    # BA is trustworthy (unfolded, high registration, low reprojection error).
    if not policy.prefer_ff_primary:
        return "BA"

    # Partition-first feed-forward primary: prefer Pi3+BA-refine / Pi3 when within
    # cluster-size budget and consistent with BA or DA3; fall back to BA otherwise.
    within_size = sig.cluster_size <= policy.ff_max_cluster_size
    cross_consistent = (
        (sig.rot_ba_vs_pi3_deg is not None and sig.rot_ba_vs_pi3_deg <= policy.cross_agree_max_deg)
        or (sig.rot_pi3_vs_da3_deg is not None and sig.rot_pi3_vs_da3_deg <= policy.cross_agree_max_deg)
    )
    if within_size and cross_consistent and ({"Pi3", "Pi3+BA-refine"} & available):
        return _pick_best_ff(sig, available, policy)
    return "BA"


def scene_clustered_bootstrap_ci(
    deltas_by_cluster: dict[str, list[float]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Clustered bootstrap 95% CI resampling over scene/collection clusters with replacement."""
    keys = sorted(deltas_by_cluster.keys())
    if not keys:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "n_clusters": 0}
    cluster_means = np.array([float(np.mean(deltas_by_cluster[k])) for k in keys], dtype=np.float64)
    obs_mean = float(cluster_means.mean())
    if len(keys) == 1:
        return {
            "mean": round(obs_mean, 4),
            "ci95_lo": round(obs_mean, 4),
            "ci95_hi": round(obs_mean, 4),
            "n_clusters": 1,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(int(n_resamples), len(keys)))
    samples = cluster_means[idx].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {
        "mean": round(obs_mean, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "n_clusters": len(keys),
    }
