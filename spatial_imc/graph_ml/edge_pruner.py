"""Trainable Match-Graph Edge Pruner for Multi-Scene SfM.

Learns P(same_scene | geometric, confidence, visual-retrieval, & graph-topology features)
using strict Leave-One-Dataset-Out Cross-Validation (LODO-CV) to prevent cross-scene
over-merging (e.g. visually similar twin sculptures or multi-landmark PhotoTourism sets)
while preserving weak-texture true edges (e.g. repetitive architectural stairs).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

EDGE_FEATURE_NAMES: tuple[str, ...] = (
    "log_raw_matches",
    "log_inliers",
    "inlier_ratio",
    "conf_mean",
    "conf_median",
    "conf_p90",
    "conf_std",
    "spatial_spread_0",
    "spatial_spread_1",
    "visual_cosine",
    "is_calibrated_geom",
    "deg_min_norm",
    "deg_max_norm",
    "common_neighbors_jaccard",
)

# Physical monotonicity constraints for all 14 features (+1: more evidence -> more likely same scene,
# 0: unconstrained). ``is_calibrated_geom`` is unconstrained per protocol.
DEFAULT_MONOTONE_CST: tuple[int, ...] = (
    1,  # log_raw_matches
    1,  # log_inliers
    1,  # inlier_ratio
    1,  # conf_mean
    1,  # conf_median
    1,  # conf_p90
    1,  # conf_std
    0,  # spatial_spread_0
    0,  # spatial_spread_1
    0,  # visual_cosine
    0,  # is_calibrated_geom (unconstrained)
    1,  # deg_min_norm
    1,  # deg_max_norm
    1,  # common_neighbors_jaccard
)


def fit_monotone_gbdt(
    X: np.ndarray,
    y: np.ndarray,
    monotonic_cst: tuple[int, ...] | list[int] | np.ndarray | None = None,
    *,
    max_iter: int = 200,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 15,
    min_samples_leaf: int = 20,
    l2_regularization: float = 1.0,
    random_state: int = 42,
) -> Any:
    """Fit a 14-D monotone ``HistGradientBoostingClassifier`` for match-graph pruning.

    Uses lazy ``sklearn`` import to satisfy the repository's lightweight import contract.
    Default ``monotonic_cst`` constrains geometric/confidence/topology evidence
    (``log_raw_matches``, ``log_inliers``, ``inlier_ratio``, ``conf_*``, ``deg_*``,
    ``common_neighbors_jaccard``) to ``+1`` and leaves ``is_calibrated_geom``,
    ``spatial_spread_*``, and ``visual_cosine`` unconstrained (``0``).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    if X_arr.ndim != 2 or X_arr.shape[1] != len(EDGE_FEATURE_NAMES):
        raise ValueError(f"Expected X shape (M, {len(EDGE_FEATURE_NAMES)}), got {X_arr.shape}")
    if len(np.unique(y_arr)) < 2:
        raise ValueError("Need both positive (same-scene) and negative (cross-scene) edges to fit")
    cst = list(DEFAULT_MONOTONE_CST if monotonic_cst is None else monotonic_cst)
    if len(cst) != X_arr.shape[1]:
        raise ValueError(f"monotonic_cst length ({len(cst)}) must match feature count ({X_arr.shape[1]})")

    clf = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        monotonic_cst=cst,
        class_weight="balanced",
        random_state=random_state,
    )
    clf.fit(X_arr, y_arr)
    return clf


@dataclass(frozen=True)
class EdgeObservation:
    """Raw measurements for one candidate/verified pair edge in a match graph."""

    dataset: str
    image0: str
    image1: str
    raw_matches: int
    inliers: int
    conf_mean: float
    conf_median: float
    conf_p90: float
    conf_std: float
    spatial_spread_0: float
    spatial_spread_1: float
    visual_cosine: float
    geom_config: int
    same_scene: int | None = None  # Ground truth (1 = same real scene, 0 = cross-scene or outlier)


# Frozen GT-free reference statistics computed strictly from the 13 IMC25 training match graphs
# (never touched or tuned on ETH3D or External E24).
IMC25_GRAPH_REFERENCE_STATS: dict[str, float] = {
    "mean_deg_mean": 18.4381,
    "mean_deg_std": 12.0427,
    "log1p_med_inliers_mean": 5.0498,
    "log1p_med_inliers_std": 1.0736,
    "med_inlier_ratio_mean": 0.9396,
    "med_inlier_ratio_std": 0.0648,
}


def compute_graph_ood_stats(
    edges: list[EdgeObservation],
    *,
    num_images: int | None = None,
    ref: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute strictly GT-free match-graph shift statistics relative to IMC25 train."""
    r = IMC25_GRAPH_REFERENCE_STATS if ref is None else ref
    if not edges:
        return {
            "n_edges": 0.0,
            "n_nodes": float(num_images or 0),
            "mean_deg": 0.0,
            "med_inliers": 0.0,
            "med_inlier_ratio": 0.0,
            "z_deg": 0.0,
            "z_log_inliers": 0.0,
            "z_inlier_ratio": 0.0,
            "ood_shift_z": 0.0,
        }
    nodes: set[str] = set()
    inliers = np.empty(len(edges), dtype=np.float64)
    ratios = np.empty(len(edges), dtype=np.float64)
    for i, e in enumerate(edges):
        nodes.add(e.image0)
        nodes.add(e.image1)
        inliers[i] = float(max(0, e.inliers))
        ratios[i] = float(max(0, e.inliers)) / float(max(1, e.raw_matches))
    n_nodes = max(len(nodes), int(num_images or 0), 1)
    mean_deg = 2.0 * float(len(edges)) / float(n_nodes)
    med_inl = float(np.median(inliers))
    med_rat = float(np.median(ratios))
    z_deg = abs(mean_deg - r["mean_deg_mean"]) / max(1e-6, r["mean_deg_std"])
    z_log_inl = abs(float(np.log1p(med_inl)) - r["log1p_med_inliers_mean"]) / max(1e-6, r["log1p_med_inliers_std"])
    z_rat = abs(med_rat - r["med_inlier_ratio_mean"]) / max(1e-6, r["med_inlier_ratio_std"])
    ood_z = max(z_deg, z_log_inl, z_rat)
    return {
        "n_edges": float(len(edges)),
        "n_nodes": float(n_nodes),
        "mean_deg": round(mean_deg, 4),
        "med_inliers": round(med_inl, 4),
        "med_inlier_ratio": round(med_rat, 4),
        "z_deg": round(z_deg, 4),
        "z_log_inliers": round(z_log_inl, 4),
        "z_inlier_ratio": round(z_rat, 4),
        "ood_shift_z": round(ood_z, 4),
    }


# Frozen GT-free defaults for Drop-Set Clique-Contamination Guard (E31).
# A proposed dropped edge (u, v) is classified as intra-clique when its
# unpruned match-graph common-neighbor Jaccard >= 0.25 and shared neighbor
# count >= 3.  When pruning removes >= 10% of verified edges AND at least
# 45% (12/13 IMC25 LODO optimum; flat external plateau [0.40, 0.55]) of the
# dropped set lies inside dense cliques, pruning automatically backs off.
CLIQUE_GUARD_DEFAULTS: dict[str, float | int] = {
    "clique_min_jaccard": 0.25,
    "clique_min_common_neighbors": 3,
    "min_drop_frac": 0.10,
    "max_clique_contamination": 0.45,
}

# Frozen GT-free defaults for Edge-Level Clique Guard (E34): any edge (u, v)
# supported by CN(u, v) >= t_cn common neighbors AND Jaccard(u, v) >= j_min on
# the unpruned verified match graph is unconditionally exempted from pruning;
# the monotone pruner acts strictly on non-clique weak-link edges.
EDGE_CLIQUE_GUARD_DEFAULTS: dict[str, float | int] = {
    "t_cn": 3,
    "j_min": 0.25,
    "base_threshold": 0.45,
    "min_node_degree": 3,
    "min_rescue_prob": 0.20,
}


def compute_edge_clique_support(
    edges: list[EdgeObservation],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-edge common-neighbor count ``CN(u, v)`` and Jaccard ``J(u, v)``.

    Purely graph-theoretic and GT-free over the unpruned verified match graph
    (edges with ``inliers > 0``). Runs in ``O(sum deg(u))`` (< 5 ms for typical
    200-view SfM graphs).
    """
    n_edges = len(edges)
    if n_edges == 0:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float64)

    adj: dict[str, set[str]] = {}
    for e in edges:
        if e.inliers > 0 and e.image0 != e.image1:
            adj.setdefault(e.image0, set()).add(e.image1)
            adj.setdefault(e.image1, set()).add(e.image0)

    cn_arr = np.empty(n_edges, dtype=np.int32)
    jacc_arr = np.empty(n_edges, dtype=np.float64)
    for idx, e in enumerate(edges):
        u, v = e.image0, e.image1
        n0 = adj.get(u)
        n1 = adj.get(v)
        if not n0 or not n1:
            cn_arr[idx] = 0
            jacc_arr[idx] = 0.0
            continue
        if len(n0) <= len(n1):
            inter = sum(1 for x in n0 if x in n1 and x != u and x != v)
        else:
            inter = sum(1 for x in n1 if x in n0 and x != u and x != v)
        d0 = len(n0) - (1 if v in n0 else 0)
        d1 = len(n1) - (1 if u in n1 else 0)
        union = d0 + d1 - inter
        cn_arr[idx] = inter
        jacc_arr[idx] = float(inter) / float(union) if union > 0 else 0.0
    return cn_arr, jacc_arr


def keep_mask_edge_clique_guard(
    edges: list[EdgeObservation],
    probs: np.ndarray,
    *,
    t_cn: int = 3,
    j_min: float = 0.25,
    base_threshold: float = 0.45,
    min_node_degree: int = 3,
    min_rescue_prob: float = 0.20,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Edge-level clique protection + monotone pruning on non-clique weak links (E34).

    For each verified edge ``e = (u, v)``:
      - If ``CN(u, v) >= t_cn`` AND ``Jaccard(u, v) >= j_min``, exempt ``e``
        unconditionally (keep = True).
      - Otherwise apply the monotone pruner threshold ``probs >= base_threshold``
        with connectivity-safe per-node degree floor rescue on remaining edges
        (``prob >= min_rescue_prob``).

    Purely graph-theoretic and GT-free; CPU overhead is typically < 5 ms.
    """
    import time

    t0 = time.perf_counter()
    n = len(edges)
    if n == 0:
        return np.empty((0,), dtype=bool), {
            "guard_mode": "edge_clique_guard",
            "n_edges": 0,
            "n_clique_protected": 0,
            "n_protected_exempted_from_pruner": 0,
            "edges_kept": 0,
            "edges_dropped": 0,
            "drop_frac": 0.0,
            "t_cn": int(t_cn),
            "j_min": float(j_min),
            "base_threshold": float(base_threshold),
            "guard_overhead_ms": 0.0,
        }
    p_arr = np.asarray(probs, dtype=np.float64)
    if len(p_arr) != n:
        raise ValueError(f"edges ({n}) and probs ({len(p_arr)}) length mismatch")

    cn, jacc = compute_edge_clique_support(edges)
    clique_protected = (cn >= int(t_cn)) & (jacc >= float(j_min))
    pruner_keep = p_arr >= float(base_threshold)
    keep = clique_protected | pruner_keep

    if min_node_degree > 0:
        deg: dict[str, int] = {}
        incident: dict[str, list[tuple[float, int]]] = {}
        for idx, e in enumerate(edges):
            incident.setdefault(e.image0, []).append((float(p_arr[idx]), idx))
            incident.setdefault(e.image1, []).append((float(p_arr[idx]), idx))
            deg.setdefault(e.image0, 0)
            deg.setdefault(e.image1, 0)
            if keep[idx]:
                deg[e.image0] += 1
                deg[e.image1] += 1
        for node in sorted(incident.keys(), key=lambda u: (deg[u], u)):
            if deg[node] >= min_node_degree:
                continue
            for prob, idx in sorted(incident[node], key=lambda item: (-item[0], item[1])):
                if deg[node] >= min_node_degree:
                    break
                if keep[idx] or prob < float(min_rescue_prob):
                    continue
                keep[idx] = True
                e = edges[idx]
                deg[e.image0] += 1
                deg[e.image1] += 1

    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    n_kept = int(keep.sum())
    n_dropped = n - n_kept
    n_exempted = int(np.sum(clique_protected & (~pruner_keep)))
    return keep, {
        "guard_mode": "edge_clique_guard",
        "n_edges": n,
        "n_clique_protected": int(clique_protected.sum()),
        "n_protected_exempted_from_pruner": n_exempted,
        "edges_kept": n_kept,
        "edges_dropped": n_dropped,
        "drop_frac": round(float(n_dropped) / float(n), 4),
        "t_cn": int(t_cn),
        "j_min": float(j_min),
        "base_threshold": float(base_threshold),
        "guard_overhead_ms": ms,
    }


def keep_mask_rule_only_cn_jaccard(
    edges: list[EdgeObservation],
    *,
    min_common_neighbors: int = 1,
    min_jaccard: float = 0.05,
    min_node_degree: int = 3,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pure zero-ML topological bridge pruner using strictly ``CN(u, v)`` and ``Jaccard(u, v)``.

    Keeps an edge iff ``CN(u, v) >= min_common_neighbors`` AND
    ``Jaccard(u, v) >= min_jaccard``, with an optional connectivity-safe degree
    floor that rescues highest-Jaccard/CN incident edges only for low-degree nodes
    (preventing sparse single scenes from shattering while cutting bridges between
    dense communities whose endpoints already satisfy ``deg >= min_node_degree``).
    """
    import time

    t0 = time.perf_counter()
    n = len(edges)
    if n == 0:
        return np.empty((0,), dtype=bool), {
            "guard_mode": "rule_only_cn_jaccard",
            "n_edges": 0,
            "edges_kept": 0,
            "edges_dropped": 0,
            "drop_frac": 0.0,
            "min_common_neighbors": int(min_common_neighbors),
            "min_jaccard": float(min_jaccard),
            "guard_overhead_ms": 0.0,
        }

    cn, jacc = compute_edge_clique_support(edges)
    keep = (cn >= int(min_common_neighbors)) & (jacc >= float(min_jaccard))

    if min_node_degree > 0:
        deg: dict[str, int] = {}
        incident: dict[str, list[tuple[float, int, int]]] = {}
        for idx, e in enumerate(edges):
            item = (float(jacc[idx]), int(cn[idx]), idx)
            incident.setdefault(e.image0, []).append(item)
            incident.setdefault(e.image1, []).append(item)
            deg.setdefault(e.image0, 0)
            deg.setdefault(e.image1, 0)
            if keep[idx]:
                deg[e.image0] += 1
                deg[e.image1] += 1
        for node in sorted(incident.keys(), key=lambda u: (deg[u], u)):
            if deg[node] >= min_node_degree:
                continue
            for _jv, _cv, idx in sorted(incident[node], key=lambda t: (-t[0], -t[1], t[2])):
                if deg[node] >= min_node_degree:
                    break
                if keep[idx]:
                    continue
                keep[idx] = True
                e = edges[idx]
                deg[e.image0] += 1
                deg[e.image1] += 1

    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    n_kept = int(keep.sum())
    n_dropped = n - n_kept
    return keep, {
        "guard_mode": "rule_only_cn_jaccard",
        "n_edges": n,
        "edges_kept": n_kept,
        "edges_dropped": n_dropped,
        "drop_frac": round(float(n_dropped) / float(n), 4),
        "min_common_neighbors": int(min_common_neighbors),
        "min_jaccard": float(min_jaccard),
        "guard_overhead_ms": ms,
    }


def compute_drop_set_clique_contamination(
    edges: list[EdgeObservation],
    keep_mask: np.ndarray,
    *,
    clique_min_jaccard: float = 0.25,
    clique_min_common_neighbors: int = 3,
) -> dict[str, Any]:
    """Audit whether a pruner's proposed drop set is severing dense intra-scene cliques.

    Purely graph-theoretic and GT-free: computes common-neighbor Jaccard and
    triangle support on the unpruned verified match graph, then measures the
    fraction of proposed dropped edges that lie inside dense local cliques.
    """
    n_edges = len(edges)
    if n_edges == 0:
        return {
            "n_edges": 0,
            "n_dropped": 0,
            "drop_frac": 0.0,
            "n_dropped_in_clique": 0,
            "clique_contamination": 0.0,
            "median_dropped_jaccard": 0.0,
            "median_dropped_common_neighbors": 0.0,
        }
    keep_arr = np.asarray(keep_mask, dtype=bool)
    if len(keep_arr) != n_edges:
        raise ValueError(f"edges ({n_edges}) and keep_mask ({len(keep_arr)}) length mismatch")

    drop_indices = np.flatnonzero(~keep_arr)
    n_dropped = int(len(drop_indices))
    drop_frac = float(n_dropped) / float(n_edges)
    if n_dropped == 0:
        return {
            "n_edges": n_edges,
            "n_dropped": 0,
            "drop_frac": 0.0,
            "n_dropped_in_clique": 0,
            "clique_contamination": 0.0,
            "median_dropped_jaccard": 0.0,
            "median_dropped_common_neighbors": 0.0,
        }

    adj: dict[str, set[str]] = {}
    for e in edges:
        if e.inliers > 0:
            adj.setdefault(e.image0, set()).add(e.image1)
            adj.setdefault(e.image1, set()).add(e.image0)

    j_vals = np.empty(n_dropped, dtype=np.float64)
    t_vals = np.empty(n_dropped, dtype=np.float64)
    n_in_clique = 0
    for k, idx in enumerate(drop_indices):
        e = edges[int(idx)]
        n0 = adj.get(e.image0, set())
        n1 = adj.get(e.image1, set())
        inter = len((n0 & n1) - {e.image0, e.image1})
        union = len((n0 | n1) - {e.image0, e.image1})
        jacc = float(inter) / float(union) if union > 0 else 0.0
        j_vals[k] = jacc
        t_vals[k] = float(inter)
        if jacc >= float(clique_min_jaccard) and inter >= int(clique_min_common_neighbors):
            n_in_clique += 1

    return {
        "n_edges": n_edges,
        "n_dropped": n_dropped,
        "drop_frac": round(drop_frac, 4),
        "n_dropped_in_clique": int(n_in_clique),
        "clique_contamination": round(float(n_in_clique) / float(n_dropped), 4),
        "median_dropped_jaccard": round(float(np.median(j_vals)), 4),
        "median_dropped_common_neighbors": round(float(np.median(t_vals)), 2),
    }


def _compute_topology_features(edges: list[EdgeObservation]) -> list[tuple[float, float, float]]:
    """Compute per-edge graph degree & common-neighbor Jaccard within each dataset."""
    by_ds: dict[str, list[tuple[int, EdgeObservation]]] = {}
    for idx, e in enumerate(edges):
        by_ds.setdefault(e.dataset, []).append((idx, e))

    out: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * len(edges)
    for ds_items in by_ds.values():
        adj: dict[str, set[str]] = {}
        for _, e in ds_items:
            if e.inliers > 0:
                adj.setdefault(e.image0, set()).add(e.image1)
                adj.setdefault(e.image1, set()).add(e.image0)
        n_nodes = max(1, len(adj))
        for idx, e in ds_items:
            n0 = adj.get(e.image0, set())
            n1 = adj.get(e.image1, set())
            d0 = len(n0) / n_nodes
            d1 = len(n1) / n_nodes
            union = len((n0 | n1) - {e.image0, e.image1})
            inter = len((n0 & n1) - {e.image0, e.image1})
            jaccard = float(inter) / float(union) if union > 0 else 0.0
            out[idx] = (min(d0, d1), max(d0, d1), jaccard)
    return out


def build_edge_feature_matrix(edges: list[EdgeObservation]) -> np.ndarray:
    """Convert ``EdgeObservation`` records into an ``(M, 14)`` float64 feature matrix."""
    if not edges:
        return np.empty((0, len(EDGE_FEATURE_NAMES)), dtype=np.float64)

    topo = _compute_topology_features(edges)
    rows = []
    for e, (d_min, d_max, jacc) in zip(edges, topo):
        inlier_ratio = float(e.inliers) / float(max(1, e.raw_matches))
        # COLMAP config 2/3 = calibrated/uncalibrated fundamental/essential; 4/5/6 = planar/homography
        is_cal = 1.0 if e.geom_config in (2, 3) else 0.0
        rows.append(
            [
                float(np.log1p(max(0, e.raw_matches))),
                float(np.log1p(max(0, e.inliers))),
                inlier_ratio,
                float(e.conf_mean),
                float(e.conf_median),
                float(e.conf_p90),
                float(e.conf_std),
                float(e.spatial_spread_0),
                float(e.spatial_spread_1),
                float(e.visual_cosine),
                is_cal,
                d_min,
                d_max,
                jacc,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


class MatchGraphEdgePruner:
    """JSON-serializable L2-regularized edge classifier for multi-scene SfM pruning."""

    def __init__(
        self,
        *,
        mean: np.ndarray | None = None,
        scale: np.ndarray | None = None,
        coef: np.ndarray | None = None,
        intercept: float = 0.0,
        threshold: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.mean = mean
        self.scale = scale
        self.coef = coef
        self.intercept = float(intercept)
        self.threshold = float(threshold)
        self.metadata = dict(metadata or {})

    def fit(self, X: np.ndarray, y: np.ndarray, *, C: float = 1.0) -> MatchGraphEdgePruner:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        if X_arr.ndim != 2 or X_arr.shape[1] != len(EDGE_FEATURE_NAMES):
            raise ValueError(f"Expected X shape (M, {len(EDGE_FEATURE_NAMES)}), got {X_arr.shape}")
        if len(np.unique(y_arr)) < 2:
            raise ValueError("Need both positive (same-scene) and negative (cross-scene) edges to fit")

        import inspect

        scaler = StandardScaler().fit(X_arr)
        lr_params = inspect.signature(LogisticRegression.__init__).parameters
        reg_kw = {"alpha": 1.0 / float(C)} if "alpha" in lr_params else {"C": C}
        clf = LogisticRegression(**reg_kw, class_weight="balanced", max_iter=2000)
        clf.fit(scaler.transform(X_arr), y_arr)
        self.mean = scaler.mean_.astype(np.float64)
        self.scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_).astype(np.float64)
        self.coef = clf.coef_[0].astype(np.float64)
        self.intercept = float(clf.intercept_[0])
        return self

    def fit_monotone(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        feature_mask: np.ndarray | None = None,
        lam: float = 0.05,
    ) -> MatchGraphEdgePruner:
        """Fit a physically monotone (non-negative weight) balanced logistic pruner.

        Prevents multicollinearity sign inversions (e.g. negative weights on
        ``log_inliers`` or ``common_neighbors_jaccard``) observed in unconstrained
        logistic regression over correlated match-graph features.
        """
        from scipy.optimize import minimize
        from sklearn.preprocessing import StandardScaler

        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        if X_arr.ndim != 2 or X_arr.shape[1] != len(EDGE_FEATURE_NAMES):
            raise ValueError(f"Expected X shape (M, {len(EDGE_FEATURE_NAMES)}), got {X_arr.shape}")
        if len(np.unique(y_arr)) < 2:
            raise ValueError("Need both positive and negative edges to fit")

        scaler = StandardScaler().fit(X_arr)
        Xs = scaler.transform(X_arr)
        mask = (
            np.asarray(feature_mask, dtype=bool)
            if feature_mask is not None
            else np.ones(X_arr.shape[1], dtype=bool)
        )
        p_pos = float(y_arr.mean())
        w = np.where(y_arr == 1, 0.5 / max(p_pos, 1e-6), 0.5 / max(1.0 - p_pos, 1e-6))

        def _loss(params: np.ndarray) -> float:
            b = params[0]
            coef = params[1:] * mask
            z = np.clip(Xs @ coef + b, -30.0, 30.0)
            nll = float(np.mean(w * (np.logaddexp(0.0, z) - y_arr * z)))
            return nll + 0.5 * float(lam) * float(np.sum(coef ** 2))

        bounds = [(None, None)] + [(0.0, None) if m else (0.0, 0.0) for m in mask]
        res = minimize(_loss, np.zeros(X_arr.shape[1] + 1, dtype=np.float64), bounds=bounds, method="L-BFGS-B")
        self.mean = scaler.mean_.astype(np.float64)
        self.scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_).astype(np.float64)
        self.intercept = float(res.x[0])
        self.coef = (res.x[1:] * mask).astype(np.float64)
        return self

    def predict_proba(self, X: np.ndarray, *, strict_active_features: bool = True) -> np.ndarray:
        if self.mean is None or self.scale is None or self.coef is None:
            raise RuntimeError("MatchGraphEdgePruner is not fitted")
        X_arr = np.asarray(X, dtype=np.float64)
        if len(X_arr) == 0:
            return np.empty((0,), dtype=np.float64)
        if strict_active_features and X_arr.shape[0] >= 4:
            # Fail fast if an active (non-zero coef) feature was silently zero-filled at inference
            for i in range(min(X_arr.shape[1], len(self.coef))):
                if abs(float(self.coef[i])) > 1e-8 and abs(float(self.mean[i])) > 0.1 * max(1.0, float(self.scale[i])):
                    col = X_arr[:, i]
                    if np.all(col == 0.0):
                        fname = EDGE_FEATURE_NAMES[i] if i < len(EDGE_FEATURE_NAMES) else f"col_{i}"
                        raise ValueError(
                            f"Active feature {fname!r} (coef={self.coef[i]:.4f}, train_mean={self.mean[i]:.4f}) "
                            "is identically 0.0 across the batch — refusing silent placeholder inference."
                        )
        z = ((X_arr - self.mean) / self.scale) @ self.coef + self.intercept
        z = np.clip(z, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))

    def keep_mask(self, X: np.ndarray, threshold: float | None = None) -> np.ndarray:
        th = self.threshold if threshold is None else float(threshold)
        return self.predict_proba(X) >= th

    def keep_mask_ood_safe(
        self,
        edges: list[EdgeObservation],
        X: np.ndarray,
        *,
        num_images: int | None = None,
        base_threshold: float = 0.45,
        relaxed_threshold: float = 0.25,
        z_relax: float = 1.00,
        z_skip: float = 1.50,
        min_node_degree: int = 3,
        min_rescue_prob: float = 0.20,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """OOD-safe pruning: relax ``tau`` or skip pruning when GT-free graph stats drift from IMC25."""
        stats = compute_graph_ood_stats(edges, num_images=num_images)
        z = float(stats["ood_shift_z"])
        if z >= float(z_skip):
            mode = "skip_ood"
            eff_th = 0.0
            mask = np.ones(len(edges), dtype=bool)
        elif z >= float(z_relax):
            mode = "relax_ood"
            eff_th = float(relaxed_threshold)
            mask = self.keep_mask_connectivity_safe(
                edges,
                X,
                threshold=eff_th,
                min_node_degree=min_node_degree,
                min_rescue_prob=min_rescue_prob,
            )
        else:
            mode = "standard"
            eff_th = float(base_threshold)
            mask = self.keep_mask_connectivity_safe(
                edges,
                X,
                threshold=eff_th,
                min_node_degree=min_node_degree,
                min_rescue_prob=min_rescue_prob,
            )
        return mask, {
            **stats,
            "ood_mode": mode,
            "effective_threshold": eff_th,
            "edges_kept": int(mask.sum()),
            "edges_dropped": int(len(mask) - int(mask.sum())),
        }

    def keep_mask_clique_guarded(
        self,
        edges: list[EdgeObservation],
        X: np.ndarray,
        *,
        base_threshold: float = 0.45,
        min_node_degree: int = 3,
        min_rescue_prob: float = 0.20,
        min_drop_frac: float = 0.10,
        max_clique_contamination: float = 0.45,
        clique_min_jaccard: float = 0.25,
        clique_min_common_neighbors: int = 3,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Drop-Set Clique-Contamination Guard: skip pruning when dropped edges are dense intra-clique edges.

        Computes the standard connectivity-safe keep mask, audits the proposed drop
        set on the unpruned verified match graph, and automatically falls back to
        unpruned BA (all True) when ``drop_frac >= min_drop_frac`` and
        ``clique_contamination >= max_clique_contamination``.
        """
        base_mask = self.keep_mask_connectivity_safe(
            edges,
            X,
            threshold=float(base_threshold),
            min_node_degree=min_node_degree,
            min_rescue_prob=min_rescue_prob,
        )
        stats = compute_drop_set_clique_contamination(
            edges,
            base_mask,
            clique_min_jaccard=clique_min_jaccard,
            clique_min_common_neighbors=clique_min_common_neighbors,
        )
        if (
            float(stats["drop_frac"]) >= float(min_drop_frac)
            and float(stats["clique_contamination"]) >= float(max_clique_contamination)
        ):
            guard_mode = "skip_clique_contaminated"
            eff_th = 0.0
            final_mask = np.ones(len(edges), dtype=bool)
        else:
            guard_mode = "prune_accepted"
            eff_th = float(base_threshold)
            final_mask = base_mask

        return final_mask, {
            **stats,
            "guard_mode": guard_mode,
            "effective_threshold": eff_th,
            "edges_kept": int(final_mask.sum()),
            "edges_dropped": int(len(final_mask) - int(final_mask.sum())),
            "min_drop_frac": float(min_drop_frac),
            "max_clique_contamination": float(max_clique_contamination),
        }

    def keep_mask_edge_clique_guard(
        self,
        edges: list[EdgeObservation],
        X: np.ndarray,
        *,
        t_cn: int = 3,
        j_min: float = 0.25,
        base_threshold: float = 0.45,
        min_node_degree: int = 3,
        min_rescue_prob: float = 0.20,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Edge-level clique protection: exempt ``CN>=t_cn & Jaccard>=j_min`` edges from pruning."""
        probs = self.predict_proba(X)
        return keep_mask_edge_clique_guard(
            edges,
            probs,
            t_cn=int(t_cn),
            j_min=float(j_min),
            base_threshold=float(base_threshold),
            min_node_degree=int(min_node_degree),
            min_rescue_prob=float(min_rescue_prob),
        )

    def keep_mask_connectivity_safe(
        self,
        edges: list[EdgeObservation],
        X: np.ndarray,
        *,
        threshold: float | None = None,
        min_node_degree: int = 3,
        min_rescue_prob: float = 0.20,
    ) -> np.ndarray:
        """Threshold edges while enforcing a per-node degree floor to prevent collapse.

        Unconstrained edge pruning can shatter wide-baseline single-scene graphs
        (e.g., ``imc2024_lizard_pond``) by disconnecting low-degree views. This
        safeguard keeps all edges with ``p >= threshold`` and rescues the highest-
        probability incident edges (subject to ``p >= min_rescue_prob``) for any
        node whose surviving degree falls below ``min_node_degree``.
        """
        probs = self.predict_proba(X)
        th = self.threshold if threshold is None else float(threshold)
        return select_connectivity_safe_mask(
            edges,
            probs,
            threshold=th,
            min_node_degree=min_node_degree,
            min_rescue_prob=min_rescue_prob,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "feature_names": list(EDGE_FEATURE_NAMES),
            "threshold": self.threshold,
            "mean": self.mean.tolist() if self.mean is not None else None,
            "scale": self.scale.tolist() if self.scale is not None else None,
            "coef": self.coef.tolist() if self.coef is not None else None,
            "intercept": self.intercept,
            "metadata": self.metadata,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> MatchGraphEdgePruner:
        d = json.loads(path.read_text(encoding="utf-8"))
        if tuple(d["feature_names"]) != EDGE_FEATURE_NAMES:
            raise ValueError("Edge pruner feature schema mismatch")
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float64),
            scale=np.asarray(d["scale"], dtype=np.float64),
            coef=np.asarray(d["coef"], dtype=np.float64),
            intercept=float(d["intercept"]),
            threshold=float(d.get("threshold", 0.5)),
            metadata=d.get("metadata", {}),
        )


def select_connectivity_safe_mask(
    edges: list[EdgeObservation],
    probs: np.ndarray,
    *,
    threshold: float = 0.45,
    min_node_degree: int = 3,
    min_rescue_prob: float = 0.20,
) -> np.ndarray:
    """Return boolean keep-mask combining probability gating with a per-node degree floor."""
    n = len(edges)
    if n == 0:
        return np.empty((0,), dtype=bool)
    p_arr = np.asarray(probs, dtype=np.float64)
    if len(p_arr) != n:
        raise ValueError(f"edges ({n}) and probs ({len(p_arr)}) length mismatch")

    keep = p_arr >= float(threshold)
    if min_node_degree <= 0:
        return keep

    deg: dict[str, int] = {}
    incident: dict[str, list[tuple[float, int]]] = {}
    for idx, e in enumerate(edges):
        incident.setdefault(e.image0, []).append((float(p_arr[idx]), idx))
        incident.setdefault(e.image1, []).append((float(p_arr[idx]), idx))
        deg.setdefault(e.image0, 0)
        deg.setdefault(e.image1, 0)
        if keep[idx]:
            deg[e.image0] += 1
            deg[e.image1] += 1

    # Process lowest-degree nodes first so fragile views regain stable triangulation support
    for node in sorted(incident.keys(), key=lambda u: (deg[u], u)):
        if deg[node] >= min_node_degree:
            continue
        for prob, idx in sorted(incident[node], key=lambda item: (-item[0], item[1])):
            if deg[node] >= min_node_degree:
                break
            if keep[idx] or prob < float(min_rescue_prob):
                continue
            keep[idx] = True
            e = edges[idx]
            deg[e.image0] += 1
            deg[e.image1] += 1

    return keep


def evaluate_lodo_cv(
    edges: list[EdgeObservation],
    *,
    C: float = 1.0,
) -> dict[str, Any]:
    """Run strict Leave-One-Dataset-Out Cross-Validation across multi-scene datasets."""
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    X = build_edge_feature_matrix(edges)
    y = np.asarray([int(e.same_scene) for e in edges], dtype=np.int64)
    datasets = np.asarray([e.dataset for e in edges])
    unique_ds = sorted(set(datasets.tolist()))

    oof_proba = np.zeros(len(edges), dtype=np.float64)
    per_dataset: dict[str, dict[str, Any]] = {}

    for holdout in unique_ds:
        va = datasets == holdout
        tr = ~va
        if len(np.unique(y[tr])) < 2:
            continue
        model = MatchGraphEdgePruner().fit(X[tr], y[tr], C=C)
        p = model.predict_proba(X[va])
        oof_proba[va] = p
        entry: dict[str, Any] = {
            "n_edges": int(va.sum()),
            "pos_edges": int(y[va].sum()),
            "neg_edges": int((y[va] == 0).sum()),
        }
        if len(np.unique(y[va])) == 2:
            entry["roc_auc"] = round(float(roc_auc_score(y[va], p)), 4)
            entry["pr_auc"] = round(float(average_precision_score(y[va], p)), 4)
            entry["f1_at_050"] = round(float(f1_score(y[va], p >= 0.5)), 4)
        else:
            entry["recall_at_050"] = round(float((p >= 0.5).mean()), 4)
        per_dataset[holdout] = entry

    return {
        "n_datasets": len(unique_ds),
        "n_edges": len(edges),
        "pos_edges": int(y.sum()),
        "neg_edges": int((y == 0).sum()),
        "oof_roc_auc": round(float(roc_auc_score(y, oof_proba)), 4) if len(np.unique(y)) == 2 else None,
        "oof_pr_auc": round(float(average_precision_score(y, oof_proba)), 4) if len(np.unique(y)) == 2 else None,
        "oof_f1_at_050": round(float(f1_score(y, oof_proba >= 0.5)), 4) if len(np.unique(y)) == 2 else None,
        "per_dataset": per_dataset,
    }
