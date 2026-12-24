"""GT-free rotational fold diagnostics, repair, and BA-statistics collapse trigger.

Core library module powering ``spatial-imc reconstruct --fold-guard`` and the
pre-registered E23 16-collection study (13 IMC25 + 3 unseen ETH3D).

Honest calibration note:
  - Inference uses **zero ground truth**, and cross-cut repair removes all
    detected cross-cut edges (``K = all``).
  - The 13 internal fold-detector constants (``DEFAULT_FOLD_CONSTANTS``) were
    calibrated heuristically after E17 GT audit on the 13 IMC25 collections
    (in-sample on IMC25; frozen zero-shot evaluation on the 3 unseen ETH3D
    collections in E21/E23).
  - The dataset-level BA collapse criterion (``DEFAULT_COLLAPSE_CRITERION``)
    uses strictly BA output statistics — dataset-level registration ratio,
    largest sub-model share, and largest sub-model sparse 3D point count — and
    was pre-registered in ``experiments/E23_gt_free_collapse_and_fold_guard.json``
    prior to E23 execution.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import shutil
import sqlite3
from typing import Any
from collections.abc import Iterable

import numpy as np

COLMAP_PAIR_ID_STRIDE = 2147483647

# Pre-registered E23 / E19 fold-detector constants (heuristic, calibrated in-sample on IMC25)
DEFAULT_FOLD_CONSTANTS: dict[str, Any] = {
    "max_loop_len": 4,
    "max_l4_cycles": 2500,
    "min_inliers_two_view": 15,
    "reproj_inlier_px": 0.7,
    "min_loop_res_deg": 140.0,
    "min_cross_ang_deg": 20.0,
    "min_ang_gap_deg": 15.0,
    "ang_decay_deg": 25.0,
    "unknown_e_factor": 0.35,
    "bad_edge_ang_deg": 120.0,
    "bad_edge_loop_frac": 0.35,
    "bad_edge_loop_ang_deg": 45.0,
    "min_partition_size": 5,
}

# Pre-registered E25 Fold-Bridge constants (GT-free Pi3 Sim(3) re-unification of
# unfolded BA halves that fragmented after cross-cut edge blacklisting).
DEFAULT_FOLD_BRIDGE_CONSTANTS: dict[str, float | int] = {
    "min_parent_retention_no_bridge": 0.80,
    "min_fragment_overlap_views": 5,
    "min_matched_views_per_fragment": 5,
    "max_median_rot_err_deg": 15.0,
    "min_center_inlier_ratio": 0.70,
    "center_inlier_rel_thresh": 0.15,
    "max_bridge_views": 96,
}


@dataclass(frozen=True)
class CollapseCriterion:
    """Pre-registered GT-free dataset-level BA collapse criterion (BA stats only)."""

    min_dataset_reg_ratio: float = 0.40
    min_largest_model_sparse_pts: int = 200
    partial_reg_ratio_ceil: float = 0.50
    min_largest_model_share_when_partial: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "rule": (
                f"(dataset_ba_reg_ratio < {self.min_dataset_reg_ratio:.2f}) "
                f"or (largest_model_sparse_pts < {self.min_largest_model_sparse_pts}) "
                f"or (dataset_ba_reg_ratio < {self.partial_reg_ratio_ceil:.2f} "
                f"and largest_model_share < {self.min_largest_model_share_when_partial:.2f})"
            ),
        }


DEFAULT_COLLAPSE_CRITERION = CollapseCriterion()


@dataclass(frozen=True)
class BACollapseStats:
    """Observable GT-free statistics extracted purely from COLMAP BA sub-models."""

    total_images: int
    registered_images: int
    dataset_ba_reg_ratio: float
    num_models: int
    largest_model_images: int
    largest_model_share: float
    largest_model_sparse_pts: int
    total_sparse_pts: int
    collapse_triggered: bool
    trigger_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["trigger_reasons"] = list(self.trigger_reasons)
        return d


@dataclass(frozen=True)
class FoldGuardSummary:
    """Result of running the GT-free fold guard & collapse detector on a BA models directory."""

    checked_models: tuple[str, ...]
    flagged_models: tuple[str, ...]
    fold_detected: bool
    n_folded_pred: int
    n_cross_cut_edges_removed: int
    repaired_models_dir: str | None
    ba_collapse_stats: BACollapseStats
    dataset_ba_reg_ratio: float
    collapse_fallback_triggered: bool

    @property
    def checked_model(self) -> str | None:
        return self.checked_models[0] if self.checked_models else None


def exact_sign_test_two_sided(n_pos: int, n_neg: int) -> float:
    """Exact two-sided binomial sign test p-value over non-zero pairs (n_pos + n_neg)."""
    n = int(n_pos) + int(n_neg)
    if n <= 0:
        return 1.0
    k = min(int(n_pos), int(n_neg))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return round(float(min(1.0, 2.0 * tail)), 6)


def rot_angle_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    """Geodesic angle in degrees between two 3x3 rotation matrices."""
    tr = float(np.trace(np.asarray(r1, dtype=np.float64) @ np.asarray(r2, dtype=np.float64).T))
    return float(np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))))


def _camera_k_dist(cam: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract (K, distCoeffs) from a pycolmap Camera for cv2.undistortPoints."""
    m = str(cam.model.name) if hasattr(cam.model, "name") else str(cam.model)
    p = [float(x) for x in cam.params]
    if m == "SIMPLE_PINHOLE":
        f, cx, cy = p[:3]
        return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64), np.zeros(4)
    if m == "PINHOLE":
        fx, fy, cx, cy = p[:4]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64), np.zeros(4)
    if m == "SIMPLE_RADIAL":
        f, cx, cy, k1 = p[:4]
        return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64), np.array([k1, 0, 0, 0], dtype=np.float64)
    if m == "RADIAL":
        f, cx, cy, k1, k2 = p[:5]
        return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64), np.array([k1, k2, 0, 0], dtype=np.float64)
    if m in ("OPENCV", "OPENCV_FISHEYE"):
        fx, fy, cx, cy = p[:4]
        d = np.array(p[4:8], dtype=np.float64) if len(p) >= 8 else np.zeros(4)
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64), d
    f, cx, cy = p[0], p[1], p[2]
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64), np.zeros(4)


def enumerate_rotation_loops(
    nodes: list[str],
    adj: dict[str, set[str]],
    r_map: dict[tuple[str, str], np.ndarray],
    *,
    max_len: int = 4,
    max_l4_cycles: int = 2500,
    seed: int = 42,
) -> tuple[float, int, int, dict[tuple[str, str], list[int]]]:
    """Compute exact L=3 triangle residuals and sampled L=4 4-cycle residuals (Zach CVPR 2010)."""
    edge_votes: dict[tuple[str, str], list[int]] = {}
    max_res = 0.0
    n_tot = 0
    n_bad90 = 0

    def _record(cyc: tuple[str, ...], res: float) -> None:
        nonlocal max_res, n_tot, n_bad90
        n_tot += 1
        if res > max_res:
            max_res = res
        b90 = 1 if res > 90.0 else 0
        b140 = 1 if res > 140.0 else 0
        n_bad90 += b90
        k = len(cyc)
        for idx in range(k):
            a, b = cyc[idx], cyc[(idx + 1) % k]
            ek = (a, b) if a < b else (b, a)
            v = edge_votes.setdefault(ek, [0, 0, 0])
            v[0] += 1
            v[1] += b90
            v[2] += b140

    eye = np.eye(3, dtype=np.float64)
    for a in sorted(nodes):
        na = adj.get(a, set())
        for b in sorted(na):
            if b <= a:
                continue
            common = na & adj.get(b, set())
            for c in sorted(common):
                if c <= b:
                    continue
                res = rot_angle_deg(r_map[(a, b)] @ r_map[(b, c)] @ r_map[(c, a)], eye)
                _record((a, b, c), res)

    if max_len >= 4:
        rng = np.random.default_rng(seed)
        edge_list = sorted((u, v) for u in adj for v in adj[u] if u < v)
        seen_l4: set[tuple[str, str, str, str]] = set()
        if edge_list:
            rng.shuffle(edge_list)
            for a, b in edge_list:
                if len(seen_l4) >= max_l4_cycles:
                    break
                nb = adj[b] - {a}
                na = adj[a] - {b}
                if not nb or not na:
                    continue
                nb_l = sorted(nb)
                rng.shuffle(nb_l)
                for c in nb_l[:8]:
                    shared = sorted((adj[c] & na) - {b})
                    for d in shared[:4]:
                        cyc = (a, b, c, d)
                        rots = [cyc[i:] + cyc[:i] for i in range(4)]
                        rev = tuple(reversed(cyc))
                        rots.extend(rev[i:] + rev[:i] for i in range(4))
                        ck = min(rots)
                        if ck in seen_l4:
                            continue
                        seen_l4.add(ck)
                        res = rot_angle_deg(
                            r_map[(a, b)] @ r_map[(b, c)] @ r_map[(c, d)] @ r_map[(d, a)],
                            eye,
                        )
                        _record(cyc, res)
                        if len(seen_l4) >= max_l4_cycles:
                            break
                    if len(seen_l4) >= max_l4_cycles:
                        break

    return round(max_res, 3), n_tot, n_bad90, edge_votes


def normalized_cut_fold_bipartition(
    nodes: list[str],
    w_good: np.ndarray,
    ang_mat: np.ndarray,
    c_cnt: np.ndarray,
    c_err: np.ndarray,
    *,
    max_loop_residual_deg: float,
    min_loop_res_deg: float = 140.0,
    min_cross_ang_deg: float = 20.0,
    min_ang_gap_deg: float = 15.0,
    ang_decay_deg: float = 25.0,
    unknown_e_factor: float = 0.35,
    refine_on_ang: bool = False,
) -> dict[str, Any]:
    """GT-free spectral normalized-cut fold detector on a view graph."""
    n = len(nodes)
    empty = {
        "fold_detected": False,
        "best_k": None,
        "lambda": 0.0,
        "conductance": 1.0,
        "cross_ang_med_deg": 0.0,
        "intra_ang_med_deg": 0.0,
        "ang_gap_deg": 0.0,
        "reproj_err_ratio": 1.0,
        "good_images": sorted(nodes),
        "folded_images": [],
    }
    if n < 10:
        return empty

    known = ang_mat >= 0.0
    factor = np.where(known, np.exp(-np.maximum(ang_mat, 0.0) / ang_decay_deg), unknown_e_factor)
    w_aff = np.asarray(w_good, dtype=np.float64) * factor
    np.fill_diagonal(w_aff, 0.0)
    w_aff = 0.5 * (w_aff + w_aff.T)

    deg = w_aff.sum(axis=1)
    if float(np.sum(deg > 0)) < 10:
        return empty

    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    lap = np.eye(n, dtype=np.float64) - (inv_sqrt[:, None] * w_aff * inv_sqrt[None, :])
    lap = 0.5 * (lap + lap.T)
    evals, evecs = np.linalg.eigh(lap)

    min_part = max(int(DEFAULT_FOLD_CONSTANTS["min_partition_size"]), n // 6)
    best: dict[str, Any] | None = None
    for k_idx in (1, 2):
        if k_idx >= n:
            continue
        fied = evecs[:, k_idx] * inv_sqrt
        order = np.argsort(fied)
        best_phi = 1e9
        best_s = None
        best_t = None
        for cut_pos in range(min_part, n - min_part + 1):
            s_idx = order[:cut_pos]
            t_idx = order[cut_pos:]
            cut_w = float(w_aff[np.ix_(s_idx, t_idx)].sum())
            vol_s = float(deg[s_idx].sum())
            vol_t = float(deg[t_idx].sum())
            phi = cut_w / max(min(vol_s, vol_t), 1e-12)
            if phi < best_phi:
                best_phi = phi
                best_s = s_idx
                best_t = t_idx
        if best_s is None or best_t is None:
            continue
        if len(best_t) > len(best_s):
            best_s, best_t = best_t, best_s
        cross_angs = ang_mat[np.ix_(best_s, best_t)]
        cross_known = cross_angs[cross_angs >= 0.0]
        intra_s = ang_mat[np.ix_(best_s, best_s)]
        intra_t = ang_mat[np.ix_(best_t, best_t)]
        intra_known = np.concatenate([intra_s[intra_s >= 0.0], intra_t[intra_t >= 0.0]])
        cross_med = float(np.median(cross_known)) if len(cross_known) else 0.0
        intra_med = float(np.median(intra_known)) if len(intra_known) else 0.0
        gap = cross_med - intra_med

        c_cross = float(c_cnt[np.ix_(best_s, best_t)].sum())
        e_cross = float(c_err[np.ix_(best_s, best_t)].sum())
        c_intra_s = float(c_cnt[np.ix_(best_s, best_s)].sum())
        c_intra_t = float(c_cnt[np.ix_(best_t, best_t)].sum())
        e_intra_s = float(c_err[np.ix_(best_s, best_s)].sum())
        e_intra_t = float(c_err[np.ix_(best_t, best_t)].sum())
        if c_cross > 0 and c_intra_s > 0 and c_intra_t > 0:
            err_ratio = (e_cross / c_cross) / max(0.5 * (e_intra_s / c_intra_s + e_intra_t / c_intra_t), 1e-6)
        else:
            err_ratio = 1.0

        cand = {
            "best_k": k_idx,
            "lambda": round(float(evals[k_idx]), 5),
            "conductance": round(float(best_phi), 5),
            "cross_ang_med_deg": round(cross_med, 3),
            "intra_ang_med_deg": round(intra_med, 3),
            "ang_gap_deg": round(gap, 3),
            "reproj_err_ratio": round(float(err_ratio), 4),
            "S": best_s,
            "T": best_t,
        }
        if best is None or cand["conductance"] < best["conductance"]:
            best = cand

    if best is None:
        return empty

    detected = bool(
        max_loop_residual_deg >= min_loop_res_deg
        and best["cross_ang_med_deg"] >= min_cross_ang_deg
        and best["ang_gap_deg"] >= min_ang_gap_deg
    )
    if not detected:
        return {
            "fold_detected": False,
            "best_k": best["best_k"],
            "lambda": best["lambda"],
            "conductance": best["conductance"],
            "cross_ang_med_deg": best["cross_ang_med_deg"],
            "intra_ang_med_deg": best["intra_ang_med_deg"],
            "ang_gap_deg": best["ang_gap_deg"],
            "reproj_err_ratio": best["reproj_err_ratio"],
            "good_images": sorted(nodes),
            "folded_images": [],
        }

    s_idx_set = {int(i) for i in best["S"]}
    t_idx_set = {int(i) for i in best["T"]}
    if refine_on_ang:
        labels = np.array([1 if i in s_idx_set else -1 for i in range(n)], dtype=np.int8)
        for _ in range(15):
            moved = False
            for i in range(n):
                same = [j for j in range(n) if j != i and labels[j] == labels[i] and ang_mat[i, j] >= 0.0]
                opp = [j for j in range(n) if j != i and labels[j] != labels[i] and ang_mat[i, j] >= 0.0]
                if len(same) < 2 or len(opp) < 2:
                    continue
                if float(np.median([ang_mat[i, j] for j in same])) > float(np.median([ang_mat[i, j] for j in opp])) + 5.0:
                    labels[i] = -labels[i]
                    moved = True
            if not moved:
                break
        if int(np.sum(labels == 1)) >= 5 and int(np.sum(labels == -1)) >= 5:
            s_idx_set = {i for i in range(n) if labels[i] == 1}
            t_idx_set = {i for i in range(n) if labels[i] == -1}

    g_nodes = sorted(nodes[i] for i in s_idx_set)
    b_nodes = sorted(nodes[i] for i in t_idx_set)
    if len(b_nodes) > len(g_nodes):
        g_nodes, b_nodes = b_nodes, g_nodes

    return {
        "fold_detected": True,
        "best_k": best["best_k"],
        "lambda": best["lambda"],
        "conductance": best["conductance"],
        "cross_ang_med_deg": best["cross_ang_med_deg"],
        "intra_ang_med_deg": best["intra_ang_med_deg"],
        "ang_gap_deg": best["ang_gap_deg"],
        "reproj_err_ratio": best["reproj_err_ratio"],
        "good_images": g_nodes,
        "folded_images": b_nodes,
    }


def _max_submodel_overlap(models_dir: Path, m0_name: str, m0_nodes: set[str]) -> int:
    if not models_dir.is_dir():
        return 0
    import pycolmap

    max_ov = 0
    for sd in sorted(models_dir.iterdir()):
        if not sd.is_dir() or sd.name == m0_name:
            continue
        try:
            r = pycolmap.Reconstruction(str(sd))
            ov = len(m0_nodes & {str(im.name) for im in r.images.values() if im.has_pose})
            max_ov = max(max_ov, ov)
        except Exception:
            continue
    return max_ov


def detect_fold_for_model(
    db_path: Path,
    model_dir: Path,
    *,
    max_loop_len: int = 4,
    max_l4_cycles: int = 2500,
    seed: int = 42,
) -> dict[str, Any]:
    """Run GT-free rotational fold detection directly on a COLMAP BA sub-model + SQLite DB."""
    import cv2
    import pycolmap

    rec = pycolmap.Reconstruction(str(model_dir))
    ba_rots: dict[str, np.ndarray] = {}
    cams: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for im in rec.images.values():
        if not im.has_pose:
            continue
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        ba_rots[str(im.name)] = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
        cams[str(im.name)] = _camera_k_dist(rec.cameras[im.camera_id])

    nodes = sorted(ba_rots.keys())
    n = len(nodes)
    if n < 3 or not db_path.is_file():
        return {
            "n_images": n,
            "n_edges_checked": 0,
            "n_folded_pred": 0,
            "fold_detected": False,
            "max_loop_residual_deg": 0.0,
            "n_loops_total": 0,
            "n_loops_bad_gt90": 0,
            "n_bad_edges": 0,
            "max_submodel_overlap": 0,
            "spectral": {},
            "top_edges": [],
            "folded_images": [],
            "good_images": nodes,
        }

    reproj_thr = float(DEFAULT_FOLD_CONSTANTS["reproj_inlier_px"])
    min_inl_tv = int(DEFAULT_FOLD_CONSTANTS["min_inliers_two_view"])
    idx = {name: i for i, name in enumerate(nodes)}
    c_cnt = np.zeros((n, n), dtype=np.float64)
    c_err = np.zeros((n, n), dtype=np.float64)
    w_good = np.zeros((n, n), dtype=np.float64)
    for p3 in rec.points3D.values():
        err = float(p3.error)
        ns = sorted({str(rec.images[te.image_id].name) for te in p3.track.elements if str(rec.images[te.image_id].name) in idx})
        for i in range(len(ns)):
            a = idx[ns[i]]
            for j in range(i + 1, len(ns)):
                b = idx[ns[j]]
                c_cnt[a, b] += 1.0
                c_cnt[b, a] += 1.0
                c_err[a, b] += err
                c_err[b, a] += err
                if err < reproj_thr:
                    w_good[a, b] += 1.0
                    w_good[b, a] += 1.0

    ang_mat = np.full((n, n), -1.0, dtype=np.float64)
    edges: list[dict[str, Any]] = []
    adj: dict[str, set[str]] = {name: set() for name in nodes}
    r_map: dict[tuple[str, str], np.ndarray] = {}
    kp_cache: dict[int, np.ndarray] = {}

    with closing(sqlite3.connect(str(db_path))) as con:
        id2n = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        rows = con.execute(
            f"SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows >= {min_inl_tv} AND data IS NOT NULL"
        ).fetchall()

        def _get_kp(iid: int) -> np.ndarray:
            if iid not in kp_cache:
                r = con.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (iid,)).fetchone()
                if r is None:
                    kp_cache[iid] = np.zeros((0, 2), dtype=np.float64)
                else:
                    arr = np.frombuffer(r[2], dtype=np.float32).reshape(int(r[0]), int(r[1]))
                    kp_cache[iid] = arr[:, :2].astype(np.float64)
            return kp_cache[iid]

        for pid, nrows, ncols, blob in rows:
            i0, i1 = int(pid) // COLMAP_PAIR_ID_STRIDE, int(pid) % COLMAP_PAIR_ID_STRIDE
            n0, n1 = id2n.get(i0), id2n.get(i1)
            if n0 not in ba_rots or n1 not in ba_rots:
                continue
            matches = np.frombuffer(blob, dtype=np.uint32).reshape(int(nrows), int(ncols))[:, :2]
            kp0_all, kp1_all = _get_kp(i0), _get_kp(i1)
            if len(kp0_all) == 0 or len(kp1_all) == 0:
                continue
            k0 = kp0_all[matches[:, 0]]
            k1 = kp1_all[matches[:, 1]]
            p0 = cv2.undistortPoints(k0.reshape(-1, 1, 2), cams[n0][0], cams[n0][1]).reshape(-1, 2)
            p1 = cv2.undistortPoints(k1.reshape(-1, 1, 2), cams[n1][0], cams[n1][1]).reshape(-1, 2)
            e_est, mask = cv2.findEssentialMat(
                p0, p1, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.999, threshold=0.004
            )
            if e_est is None or e_est.shape != (3, 3):
                continue
            n_inl, r_10, _t_10, _ = cv2.recoverPose(e_est, p0, p1, focal=1.0, pp=(0.0, 0.0), mask=mask)
            r_ba = ba_rots[n1] @ ba_rots[n0].T
            ang = rot_angle_deg(r_ba, r_10)
            a, b = (n0, n1) if n0 < n1 else (n1, n0)
            adj[a].add(b)
            adj[b].add(a)
            r_map[(n0, n1)] = r_10
            r_map[(n1, n0)] = r_10.T
            if n_inl >= 10:
                ia, ib = idx[a], idx[b]
                ang_mat[ia, ib] = ang_mat[ib, ia] = ang
            edges.append(
                {
                    "image0": a,
                    "image1": b,
                    "n_raw": int(nrows),
                    "n_inl": int(n_inl),
                    "ang_ba_vs_e_deg": round(ang, 3),
                }
            )

    max_res, n_loops, n_bad90, votes = enumerate_rotation_loops(
        nodes, adj, r_map, max_len=max_loop_len, max_l4_cycles=max_l4_cycles, seed=seed
    )
    bad_edges: list[dict[str, Any]] = []
    bad_ang = float(DEFAULT_FOLD_CONSTANTS["bad_edge_ang_deg"])
    bad_lf = float(DEFAULT_FOLD_CONSTANTS["bad_edge_loop_frac"])
    bad_la = float(DEFAULT_FOLD_CONSTANTS["bad_edge_loop_ang_deg"])
    for e in edges:
        ek = (e["image0"], e["image1"])
        v = votes.get(ek, [0, 0, 0])
        e["n_loops"] = v[0]
        e["n_loops_bad_gt90"] = v[1]
        e["bad_loop_frac_gt90"] = round(float(v[1]) / float(v[0]), 4) if v[0] > 0 else 0.0
        e["bad_loop_frac_gt140"] = round(float(v[2]) / float(v[0]), 4) if v[0] > 0 else 0.0
        e["fold_score"] = round(e["ang_ba_vs_e_deg"] + 90.0 * e["bad_loop_frac_gt140"], 2)
        if e["ang_ba_vs_e_deg"] >= bad_ang or (
            e["n_loops"] >= 2 and e["bad_loop_frac_gt140"] >= bad_lf and e["ang_ba_vs_e_deg"] >= bad_la
        ):
            bad_edges.append(e)

    sp = normalized_cut_fold_bipartition(
        nodes,
        w_good,
        ang_mat,
        c_cnt,
        c_err,
        max_loop_residual_deg=max_res,
    )
    b_nodes = sp["folded_images"]
    g_nodes = sp["good_images"]
    if sp["fold_detected"]:
        g_set, b_set = set(g_nodes), set(b_nodes)
        cross_edges = [
            e for e in edges
            if (e["image0"] in g_set and e["image1"] in b_set) or (e["image0"] in b_set and e["image1"] in g_set)
        ]
        cross_edges.sort(key=lambda x: (-x["fold_score"], -x["ang_ba_vs_e_deg"], -x["n_raw"]))
        top_edges = cross_edges[:15]
        n_bad_edges = max(len(bad_edges), len(cross_edges))
    else:
        top_edges = sorted(edges, key=lambda x: (-x["fold_score"], -x["ang_ba_vs_e_deg"]))[:15]
        n_bad_edges = len(bad_edges)

    max_ov = _max_submodel_overlap(model_dir.parent, model_dir.name, set(nodes))
    return {
        "n_images": n,
        "n_edges_checked": len(edges),
        "n_folded_pred": len(b_nodes),
        "fold_detected": bool(sp["fold_detected"]),
        "max_loop_residual_deg": max_res,
        "n_loops_total": n_loops,
        "n_loops_bad_gt90": n_bad90,
        "n_bad_edges": int(n_bad_edges),
        "n_contradicting_edges_gt120_or_loop": len(bad_edges),
        "max_submodel_overlap": int(max_ov),
        "spectral": {
            "best_k": sp["best_k"],
            "lambda": sp["lambda"],
            "conductance": sp["conductance"],
            "cross_ang_med_deg": sp["cross_ang_med_deg"],
            "intra_ang_med_deg": sp["intra_ang_med_deg"],
            "ang_gap_deg": sp["ang_gap_deg"],
            "reproj_err_ratio": sp["reproj_err_ratio"],
        },
        "top_edges": top_edges,
        "edge_ba_vs_e_deg": {f"{e['image0']}||{e['image1']}": float(e["ang_ba_vs_e_deg"]) for e in edges},
        "folded_images": b_nodes,
        "good_images": g_nodes,
    }


def blacklist_cross_cut_edges(
    source_db: Path,
    dest_db: Path,
    folded_images: Iterable[str],
    good_images: Iterable[str],
) -> int:
    """Copy a COLMAP SQLite DB and remove all verified edges crossing ``good <-> folded``."""
    return blacklist_cross_cut_pairs_multi(source_db, dest_db, [(set(good_images), set(folded_images))])


def blacklist_cross_cut_pairs_multi(
    source_db: Path,
    dest_db: Path,
    cuts: Iterable[tuple[set[str], set[str]]],
) -> int:
    """Copy a COLMAP SQLite DB and remove all verified edges crossing any ``(good, folded)`` cut."""
    cut_list = [(set(g), set(b)) for g, b in cuts if g and b]
    dest_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_db, dest_db)
    if not cut_list:
        return 0
    removed = 0
    with closing(sqlite3.connect(str(dest_db))) as con:
        id_to_name = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        drop_pids: list[int] = []
        for (pid,) in con.execute("SELECT pair_id FROM two_view_geometries").fetchall():
            pid_i = int(pid)
            n0 = id_to_name.get(pid_i // COLMAP_PAIR_ID_STRIDE)
            n1 = id_to_name.get(pid_i % COLMAP_PAIR_ID_STRIDE)
            if not n0 or not n1:
                continue
            if any((n0 in g and n1 in b) or (n1 in g and n0 in b) for g, b in cut_list):
                drop_pids.append(pid_i)
        if drop_pids:
            con.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", [(p,) for p in drop_pids])
            con.executemany("DELETE FROM matches WHERE pair_id = ?", [(p,) for p in drop_pids])
            con.commit()
            removed = len(drop_pids)
    return removed


def run_deterministic_ba(
    db_path: Path,
    scene_dir: Path,
    models_out_dir: Path,
    *,
    num_threads: int = 1,
    seed: int = 42,
) -> int:
    """Run deterministic COLMAP incremental mapping and write sub-models to ``models_out_dir``."""
    import pycolmap

    if models_out_dir.exists():
        shutil.rmtree(models_out_dir, ignore_errors=True)
    models_out_dir.mkdir(parents=True, exist_ok=True)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = int(num_threads)
    if hasattr(opts, "random_seed"):
        opts.random_seed = int(seed)
    recs = pycolmap.incremental_mapping(str(db_path), str(scene_dir), str(models_out_dir), options=opts)
    for k, rec in recs.items():
        out_m = models_out_dir / str(k)
        out_m.mkdir(parents=True, exist_ok=True)
        rec.write(str(out_m))
    return len(recs)


def repair_fold_blacklist_all(
    source_db: Path,
    scene_dir: Path,
    out_dir: Path,
    cuts: Iterable[tuple[set[str], set[str]]],
    *,
    num_threads: int = 1,
    seed: int = 42,
) -> tuple[Path, int, int]:
    """Repair detected fold(s) by blacklisting all cross-cut edges and re-running deterministic BA."""
    rep_db = out_dir / "database.db"
    rep_models = out_dir / "models"
    n_removed = blacklist_cross_cut_pairs_multi(source_db, rep_db, cuts)
    n_models = run_deterministic_ba(rep_db, scene_dir, rep_models, num_threads=num_threads, seed=seed)
    return rep_models, n_removed, n_models


def blacklist_fold_supporting_cross_cut_edges(
    source_db: Path,
    dest_db: Path,
    cuts: Iterable[tuple[set[str], set[str]]],
    edge_ba_vs_e_deg: dict[tuple[str, str], float],
    *,
    preserve_opposing_min_deg: float = 90.0,
) -> tuple[int, int]:
    """Copy a COLMAP DB and delete ONLY fold-supporting cross-cut edges (``ang(BA, E) < 90 deg``).

    In a 180-degree folded BA sub-model, cross-cut edges whose two-view Essential matrix
    agrees with the folded BA pose (``ang < 90 deg``) are the doppelganger edges that caused
    the fold, whereas cross-cut edges with ``ang >= 90 deg`` oppose the fold and act as true
    geometric bridges. Returns ``(n_removed, n_preserved_bridges)``.
    """
    cut_list = [(set(g), set(b)) for g, b in cuts if g and b]
    dest_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_db, dest_db)
    if not cut_list:
        return 0, 0
    removed = 0
    preserved = 0
    with closing(sqlite3.connect(str(dest_db))) as con:
        id_to_name = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        drop_pids: list[int] = []
        for (pid,) in con.execute("SELECT pair_id FROM two_view_geometries").fetchall():
            pid_i = int(pid)
            n0 = id_to_name.get(pid_i // COLMAP_PAIR_ID_STRIDE)
            n1 = id_to_name.get(pid_i % COLMAP_PAIR_ID_STRIDE)
            if not n0 or not n1:
                continue
            if any((n0 in g and n1 in b) or (n1 in g and n0 in b) for g, b in cut_list):
                ek = (n0, n1) if n0 < n1 else (n1, n0)
                ang = edge_ba_vs_e_deg.get(ek)
                if ang is not None and float(ang) >= float(preserve_opposing_min_deg):
                    preserved += 1
                else:
                    drop_pids.append(pid_i)
        if drop_pids:
            con.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", [(p,) for p in drop_pids])
            con.executemany("DELETE FROM matches WHERE pair_id = ?", [(p,) for p in drop_pids])
            con.commit()
            removed = len(drop_pids)
    return removed, preserved


def repair_fold_blacklist_supporting(
    source_db: Path,
    scene_dir: Path,
    out_dir: Path,
    cuts: Iterable[tuple[set[str], set[str]]],
    edge_ba_vs_e_deg: dict[tuple[str, str], float],
    *,
    preserve_opposing_min_deg: float = 90.0,
    num_threads: int = 1,
    seed: int = 42,
) -> tuple[Path, int, int, int]:
    """Repair fold(s) by deleting fold-supporting cross-cut edges (<90 deg) while keeping opposing bridges (>=90 deg)."""
    rep_db = out_dir / "database.db"
    rep_models = out_dir / "models"
    n_removed, n_preserved = blacklist_fold_supporting_cross_cut_edges(
        source_db,
        rep_db,
        cuts,
        edge_ba_vs_e_deg,
        preserve_opposing_min_deg=preserve_opposing_min_deg,
    )
    n_models = run_deterministic_ba(rep_db, scene_dir, rep_models, num_threads=num_threads, seed=seed)
    return rep_models, n_removed, n_preserved, n_models


def repair_fold_split(
    source_db: Path,
    scene_dir: Path,
    out_dir: Path,
    good_images: Iterable[str],
    folded_images: Iterable[str],
    *,
    num_threads: int = 1,
    seed: int = 42,
) -> dict[str, Path]:
    """Repair a fold by running two disjoint deterministic sub-BAs on ``good`` and ``folded`` halves."""
    out_dirs: dict[str, Path] = {}
    for label, subset in (("half_g", set(good_images)), ("half_b", set(folded_images))):
        sub_root = out_dir / f"split_{label}"
        sub_db = sub_root / "database.db"
        sub_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_db, sub_db)
        with closing(sqlite3.connect(str(sub_db))) as con:
            id_to_name = dict(con.execute("SELECT image_id, name FROM images").fetchall())
            drop_pids = []
            for (pid,) in con.execute("SELECT pair_id FROM two_view_geometries").fetchall():
                pid_i = int(pid)
                n0 = id_to_name.get(pid_i // COLMAP_PAIR_ID_STRIDE)
                n1 = id_to_name.get(pid_i % COLMAP_PAIR_ID_STRIDE)
                if n0 not in subset or n1 not in subset:
                    drop_pids.append((pid_i,))
            if drop_pids:
                con.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", drop_pids)
                con.executemany("DELETE FROM matches WHERE pair_id = ?", drop_pids)
                con.commit()
        sub_models = sub_root / "models"
        run_deterministic_ba(sub_db, scene_dir, sub_models, num_threads=num_threads, seed=seed)
        out_dirs[label] = sub_models
    return out_dirs


def evaluate_dataset_ba_collapse(
    *,
    total_images: int,
    registered_images: int,
    num_models: int,
    largest_model_images: int,
    largest_model_sparse_pts: int,
    total_sparse_pts: int,
    criterion: CollapseCriterion | None = None,
) -> BACollapseStats:
    """Pure numeric evaluator for the pre-registered GT-free BA collapse criterion."""
    crit = criterion or DEFAULT_COLLAPSE_CRITERION
    denom = float(max(1, int(total_images)))
    reg_ratio = float(registered_images) / denom if total_images > 0 else 0.0
    largest_share = float(largest_model_images) / denom if total_images > 0 else 0.0

    reasons: list[str] = []
    if reg_ratio < float(crit.min_dataset_reg_ratio):
        reasons.append(f"dataset_ba_reg_ratio={reg_ratio:.4f} < {crit.min_dataset_reg_ratio:.2f}")
    if int(largest_model_sparse_pts) < int(crit.min_largest_model_sparse_pts):
        reasons.append(
            f"largest_model_sparse_pts={int(largest_model_sparse_pts)} < {int(crit.min_largest_model_sparse_pts)}"
        )
    if reg_ratio < float(crit.partial_reg_ratio_ceil) and largest_share < float(
        crit.min_largest_model_share_when_partial
    ):
        reasons.append(
            f"partial_fragmented(reg_ratio={reg_ratio:.4f} < {crit.partial_reg_ratio_ceil:.2f} "
            f"& largest_share={largest_share:.4f} < {crit.min_largest_model_share_when_partial:.2f})"
        )

    return BACollapseStats(
        total_images=int(total_images),
        registered_images=int(registered_images),
        dataset_ba_reg_ratio=round(reg_ratio, 4),
        num_models=int(num_models),
        largest_model_images=int(largest_model_images),
        largest_model_share=round(largest_share, 4),
        largest_model_sparse_pts=int(largest_model_sparse_pts),
        total_sparse_pts=int(total_sparse_pts),
        collapse_triggered=bool(reasons),
        trigger_reasons=tuple(reasons),
    )


def compute_ba_collapse_stats(
    models_dir: Path,
    total_images: int,
    *,
    criterion: CollapseCriterion | None = None,
) -> BACollapseStats:
    """Extract observable GT-free BA statistics from COLMAP sub-models and apply collapse criterion."""
    if total_images <= 0 or not models_dir.is_dir():
        return evaluate_dataset_ba_collapse(
            total_images=max(0, int(total_images)),
            registered_images=0,
            num_models=0,
            largest_model_images=0,
            largest_model_sparse_pts=0,
            total_sparse_pts=0,
            criterion=criterion,
        )
    import pycolmap

    registered: set[str] = set()
    num_models = 0
    largest_imgs = 0
    largest_pts = 0
    total_pts = 0
    for sub in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        try:
            rec = pycolmap.Reconstruction(str(sub))
            n_reg = int(rec.num_reg_images())
            if n_reg <= 0:
                continue
            n_pts = int(rec.num_points3D())
            num_models += 1
            total_pts += n_pts
            registered.update(str(img.name) for img in rec.images.values() if img.has_pose)
            if (n_reg, n_pts) > (largest_imgs, largest_pts):
                largest_imgs = n_reg
                largest_pts = n_pts
        except Exception:
            continue

    return evaluate_dataset_ba_collapse(
        total_images=int(total_images),
        registered_images=len(registered),
        num_models=num_models,
        largest_model_images=largest_imgs,
        largest_model_sparse_pts=largest_pts,
        total_sparse_pts=total_pts,
        criterion=criterion,
    )


def compute_dataset_ba_reg_ratio(models_dir: Path, total_images: int) -> float:
    """Backwards-compatible wrapper returning dataset-level BA registration ratio."""
    return compute_ba_collapse_stats(models_dir, total_images).dataset_ba_reg_ratio


def should_fallback_dataset_collapse(
    models_dir: Path,
    total_images: int,
    *,
    min_reg_ratio: float = 0.40,
    criterion: CollapseCriterion | None = None,
) -> tuple[bool, float]:
    """Backwards-compatible wrapper returning ``(collapse_triggered, dataset_ba_reg_ratio)``."""
    crit = criterion or CollapseCriterion(min_dataset_reg_ratio=float(min_reg_ratio))
    stats = compute_ba_collapse_stats(models_dir, total_images, criterion=crit)
    return (stats.collapse_triggered, stats.dataset_ba_reg_ratio)


def run_fold_guarded_clean_ba(
    *,
    clean_db_path: Path,
    models_dir: Path,
    scene_dir: Path,
    work_dir: Path,
    total_images: int,
    num_threads: int = 1,
    seed: int = 42,
    criterion: CollapseCriterion | None = None,
) -> FoldGuardSummary:
    """Inspect all COLMAP sub-models (>=10 views) for 180-deg folds, repair via K=all blacklist, and check BA collapse."""
    import pycolmap

    crit = criterion or DEFAULT_COLLAPSE_CRITERION
    stats_before = compute_ba_collapse_stats(models_dir, total_images, criterion=crit)
    sub_models: list[tuple[int, int, Path]] = []
    if models_dir.is_dir():
        for sub in sorted(p for p in models_dir.iterdir() if p.is_dir()):
            try:
                r = pycolmap.Reconstruction(str(sub))
                if r.num_reg_images() >= 10:
                    sub_models.append((int(r.num_reg_images()), int(r.num_points3D()), sub))
            except Exception:
                continue
    sub_models.sort(key=lambda x: (-x[0], -x[1], x[2].name))

    checked: list[str] = []
    flagged: list[str] = []
    cuts: list[tuple[set[str], set[str]]] = []
    n_folded_total = 0

    for _, _, mdir in sub_models:
        checked.append(mdir.name)
        fres = detect_fold_for_model(clean_db_path, mdir, seed=seed)
        if fres.get("fold_detected"):
            flagged.append(mdir.name)
            folded = set(fres.get("folded_images") or [])
            good = set(fres.get("good_images") or (fres.get("spectral") or {}).get("good_images") or [])
            if folded and good:
                cuts.append((good, folded))
                n_folded_total += len(folded)

    if not cuts:
        return FoldGuardSummary(
            checked_models=tuple(checked),
            flagged_models=tuple(flagged),
            fold_detected=False,
            n_folded_pred=0,
            n_cross_cut_edges_removed=0,
            repaired_models_dir=None,
            ba_collapse_stats=stats_before,
            dataset_ba_reg_ratio=stats_before.dataset_ba_reg_ratio,
            collapse_fallback_triggered=stats_before.collapse_triggered,
        )

    rep_dir = work_dir / "fold_repaired_ba"
    rep_models, n_removed, _ = repair_fold_blacklist_all(
        clean_db_path,
        scene_dir,
        rep_dir,
        cuts,
        num_threads=num_threads,
        seed=seed,
    )
    stats_after = compute_ba_collapse_stats(rep_models, total_images, criterion=crit)
    return FoldGuardSummary(
        checked_models=tuple(checked),
        flagged_models=tuple(flagged),
        fold_detected=True,
        n_folded_pred=n_folded_total,
        n_cross_cut_edges_removed=n_removed,
        repaired_models_dir=str(rep_models),
        ba_collapse_stats=stats_after,
        dataset_ba_reg_ratio=stats_after.dataset_ba_reg_ratio,
        collapse_fallback_triggered=stats_after.collapse_triggered,
    )


def align_poses_to_reference_sim3(
    src_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    ref_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    center_inlier_rel_thresh: float = 0.15,
    min_matched_views: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate robust Sim(3) mapping ``src_poses`` into ``ref_poses`` and verify joint rigidity.

    Each pose is ``(R_w2c, t_w2c)`` with camera center ``C = -R^T t``. The estimated
    ``(scale, R, t)`` satisfies ``C_ref ≈ scale * R @ C_src + t`` and ``R_ref ≈ R_src @ R.T``.
    """
    from spatial_imc.foundation.fuse import umeyama_sim3_align_robust

    shared = sorted(set(src_poses.keys()) & set(ref_poses.keys()))
    if len(shared) < max(3, int(min_matched_views)):
        return {
            "ok": False,
            "reason": f"insufficient_shared_views ({len(shared)} < {min_matched_views})",
            "n_shared": len(shared),
        }

    c_src = np.stack(
        [-np.asarray(src_poses[n][0], dtype=np.float64).T @ np.asarray(src_poses[n][1], dtype=np.float64) for n in shared],
        axis=0,
    )
    c_ref = np.stack(
        [-np.asarray(ref_poses[n][0], dtype=np.float64).T @ np.asarray(ref_poses[n][1], dtype=np.float64) for n in shared],
        axis=0,
    )

    diffs = c_ref[:, None, :] - c_ref[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    tri = dists[np.triu_indices(len(shared), k=1)]
    ref_diam = max(float(np.percentile(tri, 90)) if len(tri) > 0 else 1.0, 1e-4)
    inlier_thresh = max(1e-4, float(center_inlier_rel_thresh) * ref_diam)

    try:
        s, r_mat, t_vec, _n_inl, _rmse = umeyama_sim3_align_robust(
            c_src,
            c_ref,
            min_scale=1e-4,
            max_scale=1e4,
            max_ransac_iters=400,
            inlier_thresh=inlier_thresh,
            seed=seed,
        )
    except ValueError as exc:
        return {"ok": False, "reason": f"sim3_degenerate ({exc})", "n_shared": len(shared)}

    s = float(s)
    r_mat = np.asarray(r_mat, dtype=np.float64)
    t_vec = np.asarray(t_vec, dtype=np.float64)
    if not np.isfinite(s) or s <= 1e-8 or not np.isfinite(r_mat).all() or not np.isfinite(t_vec).all():
        return {"ok": False, "reason": "sim3_nonfinite", "n_shared": len(shared)}

    c_pred = (s * (c_src @ r_mat.T)) + t_vec[None, :]
    c_errs = np.linalg.norm(c_pred - c_ref, axis=1)
    inlier_ratio = float(np.mean(c_errs <= inlier_thresh))

    rot_errs = [
        rot_angle_deg(
            np.asarray(src_poses[n][0], dtype=np.float64) @ r_mat.T,
            np.asarray(ref_poses[n][0], dtype=np.float64),
        )
        for n in shared
    ]
    return {
        "ok": True,
        "n_shared": len(shared),
        "scale": s,
        "rotation": r_mat,
        "translation": t_vec,
        "ref_diameter": round(ref_diam, 6),
        "inlier_thresh": round(inlier_thresh, 6),
        "center_inlier_ratio": round(inlier_ratio, 4),
        "center_rmse_norm": round(float(np.sqrt(np.mean(c_errs**2)) / ref_diam), 4),
        "median_rot_err_deg": round(float(np.median(rot_errs)), 4),
        "p90_rot_err_deg": round(float(np.percentile(rot_errs, 90)), 4),
    }


def apply_sim3_to_w2c_poses(
    poses: dict[str, tuple[np.ndarray, np.ndarray]],
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Transform ``{name: (R_w2c, t_w2c)}`` poses by world Sim(3) ``X' = s R X + t``."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    s = float(scale)
    r_rel = np.asarray(rotation, dtype=np.float64)
    t_rel = np.asarray(translation, dtype=np.float64)
    for name, (r_old, t_old) in poses.items():
        r_m = np.asarray(r_old, dtype=np.float64)
        t_v = np.asarray(t_old, dtype=np.float64)
        c_old = -r_m.T @ t_v
        c_new = s * (r_rel @ c_old) + t_rel
        r_new = r_m @ r_rel.T
        t_new = -r_new @ c_new
        out[name] = (r_new, t_new)
    return out


def unify_fragmented_fold_poses(
    *,
    parent_folded_images: set[str],
    repaired_clusters: list[tuple[str, dict[str, tuple[np.ndarray, np.ndarray]]]],
    feedforward_fn: Any,
    constants: dict[str, float | int] | None = None,
    seed: int = 42,
) -> tuple[list[tuple[str, dict[str, tuple[np.ndarray, np.ndarray]]]], dict[str, Any]]:
    """GT-free E25 Fold-Bridge: re-unify unfolded BA halves fragmented by cross-cut blacklisting.

    Invokes ``feedforward_fn(union_image_names)`` ONLY when the flagged parent model fragmented
    across >=2 repaired sub-models, and merges a candidate fragment into the anchor BA frame
    strictly when BOTH anchor and candidate pass the joint center+rotation rigidity gate.
    """
    cfg = {**DEFAULT_FOLD_BRIDGE_CONSTANTS, **(constants or {})}
    min_ov = int(cfg["min_fragment_overlap_views"])
    min_ret = float(cfg["min_parent_retention_no_bridge"])
    min_matched = int(cfg["min_matched_views_per_fragment"])
    max_med_rot = float(cfg["max_median_rot_err_deg"])
    min_inl = float(cfg["min_center_inlier_ratio"])
    rel_thr = float(cfg["center_inlier_rel_thresh"])
    max_views = int(cfg["max_bridge_views"])

    n_parent = len(parent_folded_images)
    if n_parent < 2 * min_ov or len(repaired_clusters) < 2:
        return list(repaired_clusters), {"bridge_invoked": False, "reason": "no_fragmentation_candidate"}

    overlaps: list[tuple[int, int]] = []
    for idx, (_cid, poses) in enumerate(repaired_clusters):
        ov = len(set(poses.keys()) & parent_folded_images)
        if ov >= min_ov:
            overlaps.append((ov, idx))
    overlaps.sort(key=lambda x: (-x[0], x[1]))

    if len(overlaps) < 2:
        return list(repaired_clusters), {"bridge_invoked": False, "reason": "single_surviving_component"}

    top_ov = overlaps[0][0]
    if float(top_ov) / float(max(1, n_parent)) >= min_ret:
        return list(repaired_clusters), {
            "bridge_invoked": False,
            "reason": f"parent_retained ({top_ov}/{n_parent} >= {min_ret:.2f})",
        }

    frag_indices = [idx for _ov, idx in overlaps]
    union_names = sorted({nm for idx in frag_indices for nm in repaired_clusters[idx][1]})
    if len(union_names) > max_views:
        union_names = sorted(
            {nm for idx in frag_indices for nm in repaired_clusters[idx][1] if nm in parent_folded_images}
        )[:max_views]

    ff_poses = feedforward_fn(union_names)
    if not ff_poses:
        return list(repaired_clusters), {"bridge_invoked": True, "merged_count": 0, "reason": "feedforward_empty"}

    anchor_idx = frag_indices[0]
    anchor_cid, anchor_poses_raw = repaired_clusters[anchor_idx]
    anchor_align = align_poses_to_reference_sim3(
        anchor_poses_raw,
        ff_poses,
        center_inlier_rel_thresh=rel_thr,
        min_matched_views=min_matched,
        seed=seed,
    )
    anchor_ok = (
        anchor_align.get("ok", False)
        and float(anchor_align["median_rot_err_deg"]) <= max_med_rot
        and float(anchor_align["center_inlier_ratio"]) >= min_inl
    )
    diag: dict[str, Any] = {
        "bridge_invoked": True,
        "parent_views": n_parent,
        "n_fragments": len(frag_indices),
        "union_views_passed_to_ff": len(union_names),
        "anchor_cluster": anchor_cid,
        "anchor_rigidity": {k: v for k, v in anchor_align.items() if k not in ("rotation", "translation")},
        "anchor_passed_gate": bool(anchor_ok),
        "candidates": [],
        "merged_count": 0,
    }
    if not anchor_ok:
        return list(repaired_clusters), diag

    s0 = float(anchor_align["scale"])
    r0 = np.asarray(anchor_align["rotation"], dtype=np.float64)
    t0 = np.asarray(anchor_align["translation"], dtype=np.float64)

    merged_anchor_poses = dict(anchor_poses_raw)
    absorbed_indices: set[int] = set()

    for cand_idx in frag_indices[1:]:
        cand_cid, cand_poses = repaired_clusters[cand_idx]
        c_align = align_poses_to_reference_sim3(
            cand_poses,
            ff_poses,
            center_inlier_rel_thresh=rel_thr,
            min_matched_views=min_matched,
            seed=seed,
        )
        c_ok = (
            c_align.get("ok", False)
            and float(c_align["median_rot_err_deg"]) <= max_med_rot
            and float(c_align["center_inlier_ratio"]) >= min_inl
        )
        diag["candidates"].append(
            {
                "cluster": cand_cid,
                "n_views": len(cand_poses),
                "rigidity": {k: v for k, v in c_align.items() if k not in ("rotation", "translation")},
                "passed_gate": bool(c_ok),
            }
        )
        if not c_ok:
            continue

        sk = float(c_align["scale"])
        rk = np.asarray(c_align["rotation"], dtype=np.float64)
        tk = np.asarray(c_align["translation"], dtype=np.float64)
        s_rel = sk / s0
        r_rel = r0.T @ rk
        t_rel = (1.0 / s0) * (r0.T @ (tk - t0))
        transformed = apply_sim3_to_w2c_poses(cand_poses, s_rel, r_rel, t_rel)
        for nm, pose in transformed.items():
            if nm not in merged_anchor_poses:
                merged_anchor_poses[nm] = pose
        absorbed_indices.add(cand_idx)
        diag["merged_count"] += 1

    out_clusters: list[tuple[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = []
    for idx, (cid, poses) in enumerate(repaired_clusters):
        if idx in absorbed_indices:
            continue
        if idx == anchor_idx:
            out_clusters.append((cid, merged_anchor_poses))
        else:
            out_clusters.append((cid, poses))
    return out_clusters, diag
