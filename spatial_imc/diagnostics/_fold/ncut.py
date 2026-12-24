"""BA-vs-E angular disagreement, error-weighted normalized cut, and sub-model fold detection."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

from spatial_imc.diagnostics._fold.constants import (
    COLMAP_PAIR_ID_STRIDE,
    DEFAULT_FOLD_CONSTANTS,
    _camera_k_dist,
    rot_angle_deg,
)
from spatial_imc.diagnostics._fold.loops import enumerate_rotation_loops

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
    import time

    import cv2
    import pycolmap

    t0 = time.perf_counter()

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
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }
