"""P0-A — GT-free rotational fold detector (Zach et al. CVPR 2010 + Xiao et al. CVPR 2012).

IMPORTANT: This script is **100% GT-free** — it never imports, reads, or references
``train_labels.csv`` or any ground-truth pose file.

How it detects bimodal 180-degree rotational folds without ground truth:
  1. For every verified edge ``(u, v)`` inside a COLMAP BA reconstruction, undistorts
     matched keypoints (including ``k1``) and estimates local two-view relative rotation
     ``R_uv^(E)`` via ``findEssentialMat`` + ``recoverPose``.
  2. Computes **loop constraints** (exact ``L=3`` triangles + sampled ``L=4`` 4-cycles;
     Zach et al. CVPR 2010): geodesic residual ``angle(prod R^(E), I)`` per cycle and
     per-edge bad-loop vote fractions.
  3. Builds the **quality-weighted covisibility affinity**
     ``W_ij = #(shared 3D pts with reproj err < 0.7 px) * exp(-ang(BA, E) / 25 deg)``
     (falling back to factor ``0.35`` when ``E`` has ``<10`` inliers) and computes the
     smallest non-trivial eigenvectors (``k in {1, 2}``) of the symmetric normalized
     Laplacian ``L_sym = I - D^{-1/2} W D^{-1/2}``.
  4. Sweeps conductance ``phi(S, T) = cut(S, T) / min(vol(S), vol(T))`` along each
     eigenvector and selects the lowest-conductance substantial bipartition
     (``min(|S|, |T|) >= max(5, N // 6)``).
  5. Declares a **fold** only when BOTH independent GT-free criteria fire:
       - ``max_loop_residual_deg >= 140.0`` (cycle inconsistency), AND
       - ``cross_ang_ba_vs_e_median - intra_ang_ba_vs_e_median >= 15.0`` with
         ``cross_ang_ba_vs_e_median >= 20.0`` (two rigid halves disagree across the cut).
     (Also records ``reproj_err_cross_over_intra`` and ``max_submodel_overlap`` as
     corroborating GT-free diagnostics.)

Note: Single-image EXIF 90-degree in-plane rolls are NOT multi-node folds and do not
trigger ``min(|S|, |T|) >= 5`` or the cross-cut disagreement gate.

Outputs ``benchmarks/routing_study/fold_audit.json``.
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
COLMAP_PAIR_ID_STRIDE = 2147483647


def _rot_angle_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    tr = float(np.trace(r1 @ r2.T))
    return float(np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))))


def _camera_k_dist(cam: Any) -> tuple[np.ndarray, np.ndarray]:
    m = cam.model.name if hasattr(cam.model, "name") else str(cam.model)
    p = [float(x) for x in cam.params]
    if m == "SIMPLE_PINHOLE":
        fx, fy, cx, cy, dist = p[0], p[0], p[1], p[2], np.zeros(4, dtype=np.float64)
    elif m == "PINHOLE":
        fx, fy, cx, cy, dist = p[0], p[1], p[2], p[3], np.zeros(4, dtype=np.float64)
    elif m == "SIMPLE_RADIAL":
        fx, fy, cx, cy, dist = p[0], p[0], p[1], p[2], np.array([p[3], 0.0, 0.0, 0.0], dtype=np.float64)
    elif m == "RADIAL":
        fx, fy, cx, cy, dist = p[0], p[0], p[1], p[2], np.array([p[3], p[4], 0.0, 0.0], dtype=np.float64)
    elif m in ("OPENCV", "OPENCV_FISHEYE"):
        fx, fy, cx, cy, dist = p[0], p[1], p[2], p[3], np.array(p[4:8], dtype=np.float64)
    else:
        fx, fy, cx, cy, dist = p[0], p[0], float(cam.width) * 0.5, float(cam.height) * 0.5, np.zeros(4, dtype=np.float64)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K, dist


def _enumerate_loops(
    nodes: list[str],
    adj: dict[str, set[str]],
    r_map: dict[tuple[str, str], np.ndarray],
    *,
    max_len: int = 4,
    max_l4_cycles: int = 2500,
    seed: int = 42,
) -> tuple[float, int, int, dict[tuple[str, str], list[int]]]:
    """Compute exact L=3 triangle residuals and sampled L=4 4-cycle residuals."""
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
        na = adj.get(a, ())
        for b in sorted(na):
            if b <= a:
                continue
            common = na & adj.get(b, set())
            for c in sorted(common):
                if c <= b:
                    continue
                res = _rot_angle_deg(r_map[(a, b)] @ r_map[(b, c)] @ r_map[(c, a)], eye)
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
                        res = _rot_angle_deg(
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
    """Pure GT-free spectral normalized-cut fold detector on a view graph.

    Accepts precomputed symmetric ``(N, N)`` matrices:
      - ``w_good``: count of shared low-error (<0.7 px) 3D points (or positive affinity)
      - ``ang_mat``: ``BA-vs-E`` rotation disagreement in degrees (``-1`` if unavailable)
      - ``c_cnt`` / ``c_err``: total shared 3D point count and summed reprojection error
    """
    N = len(nodes)
    if N < 10:
        return {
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

    known = ang_mat >= 0.0
    factor = np.where(known, np.exp(-np.maximum(ang_mat, 0.0) / ang_decay_deg), unknown_e_factor)
    W_aff = np.asarray(w_good, dtype=np.float64) * factor
    np.fill_diagonal(W_aff, 0.0)
    W_aff = 0.5 * (W_aff + W_aff.T)

    deg = W_aff.sum(axis=1)
    if float(np.sum(deg > 0)) < 10:
        return {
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

    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L = np.eye(N, dtype=np.float64) - (inv_sqrt[:, None] * W_aff * inv_sqrt[None, :])
    L = 0.5 * (L + L.T)
    evals, evecs = np.linalg.eigh(L)

    min_part = max(5, N // 6)
    best: dict[str, Any] | None = None
    for k_idx in (1, 2):
        if k_idx >= N:
            continue
        fied = evecs[:, k_idx] * inv_sqrt
        order = np.argsort(fied)
        best_phi = 1e9
        best_S = None
        best_T = None
        for cut_pos in range(min_part, N - min_part + 1):
            S = order[:cut_pos]
            T = order[cut_pos:]
            cut_w = float(W_aff[np.ix_(S, T)].sum())
            vol_s = float(deg[S].sum())
            vol_t = float(deg[T].sum())
            phi = cut_w / max(min(vol_s, vol_t), 1e-12)
            if phi < best_phi:
                best_phi = phi
                best_S = S
                best_T = T
        if best_S is None or best_T is None:
            continue
        a_x = ang_mat[np.ix_(best_S, best_T)]
        a_x_v = a_x[a_x >= 0.0]
        a_s = ang_mat[np.ix_(best_S, best_S)]
        a_t = ang_mat[np.ix_(best_T, best_T)]
        a_in_v = np.concatenate([a_s[a_s >= 0.0], a_t[a_t >= 0.0]])
        med_x = float(np.median(a_x_v)) if len(a_x_v) else 0.0
        med_in = float(np.median(a_in_v)) if len(a_in_v) else 0.0
        gap = med_x - med_in

        cnt_x = float(c_cnt[np.ix_(best_S, best_T)].sum())
        cnt_s = float(c_cnt[np.ix_(best_S, best_S)].sum())
        cnt_t = float(c_cnt[np.ix_(best_T, best_T)].sum())
        if cnt_x > 0 and cnt_s > 0 and cnt_t > 0:
            e_x = float(c_err[np.ix_(best_S, best_T)].sum()) / cnt_x
            e_in = 0.5 * (
                float(c_err[np.ix_(best_S, best_S)].sum()) / cnt_s
                + float(c_err[np.ix_(best_T, best_T)].sum()) / cnt_t
            )
            e_ratio = e_x / max(e_in, 1e-6)
        else:
            e_ratio = 1.0

        cand = {
            "best_k": int(k_idx),
            "lambda": round(float(evals[k_idx]), 4),
            "conductance": round(float(best_phi), 4),
            "cross_ang_med_deg": round(med_x, 3),
            "intra_ang_med_deg": round(med_in, 3),
            "ang_gap_deg": round(gap, 3),
            "reproj_err_ratio": round(float(e_ratio), 3),
            "S": best_S,
            "T": best_T,
        }
        if best is None or cand["conductance"] < best["conductance"]:
            best = cand

    if best is None:
        return {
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

    is_fold = bool(
        max_loop_residual_deg >= min_loop_res_deg
        and best["cross_ang_med_deg"] >= min_cross_ang_deg
        and best["ang_gap_deg"] >= min_ang_gap_deg
    )
    if not is_fold:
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

    # Optional GT-free local label refinement: move any border node strictly decreasing
    # weighted BA-vs-E intra-group disagreement (never touches disconnected bridges).
    S_idx = set(int(i) for i in best["S"])
    T_idx = set(int(i) for i in best["T"])
    if refine_on_ang:
        labels = np.array([1 if i in S_idx else -1 for i in range(N)], dtype=np.int8)
        for _ in range(15):
            moved = False
            for i in range(N):
                same = [j for j in range(N) if j != i and labels[j] == labels[i] and ang_mat[i, j] >= 0.0]
                opp = [j for j in range(N) if j != i and labels[j] != labels[i] and ang_mat[i, j] >= 0.0]
                if len(same) < 2 or len(opp) < 2:
                    continue
                med_same = float(np.median([ang_mat[i, j] for j in same]))
                med_opp = float(np.median([ang_mat[i, j] for j in opp]))
                # Require a clear margin (>5 deg) so well-placed border nodes stay put
                if med_same > med_opp + 5.0:
                    labels[i] = -labels[i]
                    moved = True
            if not moved:
                break
        if int(np.sum(labels == 1)) >= 5 and int(np.sum(labels == -1)) >= 5:
            S_idx = {i for i in range(N) if labels[i] == 1}
            T_idx = {i for i in range(N) if labels[i] == -1}

    g_nodes = sorted(nodes[i] for i in S_idx)
    b_nodes = sorted(nodes[i] for i in T_idx)
    if len(b_nodes) > len(g_nodes):
        g_nodes, b_nodes = b_nodes, g_nodes

    # Recompute cross-cut metrics after optional refinement
    gi = np.array([nodes.index(n) for n in g_nodes])
    bi = np.array([nodes.index(n) for n in b_nodes])
    a_x = ang_mat[np.ix_(gi, bi)]
    a_xv = a_x[a_x >= 0.0]
    a_in = np.concatenate([ang_mat[np.ix_(gi, gi)][ang_mat[np.ix_(gi, gi)] >= 0.0],
                           ang_mat[np.ix_(bi, bi)][ang_mat[np.ix_(bi, bi)] >= 0.0]])
    med_x = float(np.median(a_xv)) if len(a_xv) else 0.0
    med_in = float(np.median(a_in)) if len(a_in) else 0.0
    cnt_x = float(c_cnt[np.ix_(gi, bi)].sum())
    cnt_in_g = float(c_cnt[np.ix_(gi, gi)].sum())
    cnt_in_b = float(c_cnt[np.ix_(bi, bi)].sum())
    if cnt_x > 0 and cnt_in_g > 0 and cnt_in_b > 0:
        e_ratio = (float(c_err[np.ix_(gi, bi)].sum()) / cnt_x) / max(
            0.5 * (float(c_err[np.ix_(gi, gi)].sum()) / cnt_in_g + float(c_err[np.ix_(bi, bi)].sum()) / cnt_in_b),
            1e-6,
        )
    else:
        e_ratio = best["reproj_err_ratio"]

    return {
        "fold_detected": True,
        "best_k": best["best_k"],
        "lambda": best["lambda"],
        "conductance": best["conductance"],
        "cross_ang_med_deg": round(med_x, 3),
        "intra_ang_med_deg": round(med_in, 3),
        "ang_gap_deg": round(med_x - med_in, 3),
        "reproj_err_ratio": round(float(e_ratio), 3),
        "good_images": g_nodes,
        "folded_images": b_nodes,
    }


def _max_submodel_overlap(models_dir: Path, m0_name: str, m0_nodes: set[str]) -> int:
    import pycolmap

    max_ov = 0
    if not models_dir.is_dir():
        return 0
    for sd in sorted(models_dir.iterdir()):
        if not sd.is_dir() or sd.name == m0_name:
            continue
        try:
            sr = pycolmap.Reconstruction(str(sd))
            ov = len({str(im.name) for im in sr.images.values() if im.has_pose} & m0_nodes)
            if ov > max_ov:
                max_ov = ov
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
    """Run GT-free fold detection on a single COLMAP BA model + SQLite database."""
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
    N = len(nodes)
    if N < 3 or not db_path.is_file():
        return {
            "n_images": N,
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
        }

    idx = {n: i for i, n in enumerate(nodes)}
    c_cnt = np.zeros((N, N), dtype=np.float64)
    c_err = np.zeros((N, N), dtype=np.float64)
    w_good = np.zeros((N, N), dtype=np.float64)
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
                if err < 0.7:
                    w_good[a, b] += 1.0
                    w_good[b, a] += 1.0

    ang_mat = np.full((N, N), -1.0, dtype=np.float64)
    edges: list[dict[str, Any]] = []
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    r_map: dict[tuple[str, str], np.ndarray] = {}
    kp_cache: dict[int, np.ndarray] = {}

    with closing(sqlite3.connect(str(db_path))) as con:
        id2n = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        rows = con.execute(
            "SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows >= 15 AND data IS NOT NULL"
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
            ang = _rot_angle_deg(r_ba, r_10)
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

    max_res, n_loops, n_bad90, votes = _enumerate_loops(
        nodes, adj, r_map, max_len=max_loop_len, max_l4_cycles=max_l4_cycles, seed=seed
    )
    bad_edges: list[dict[str, Any]] = []
    for e in edges:
        ek = (e["image0"], e["image1"])
        v = votes.get(ek, [0, 0, 0])
        e["n_loops"] = v[0]
        e["n_loops_bad_gt90"] = v[1]
        e["bad_loop_frac_gt90"] = round(float(v[1]) / float(v[0]), 4) if v[0] > 0 else 0.0
        e["bad_loop_frac_gt140"] = round(float(v[2]) / float(v[0]), 4) if v[0] > 0 else 0.0
        e["fold_score"] = round(e["ang_ba_vs_e_deg"] + 90.0 * e["bad_loop_frac_gt140"], 2)
        if e["ang_ba_vs_e_deg"] >= 120.0 or (e["n_loops"] >= 2 and e["bad_loop_frac_gt140"] >= 0.35 and e["ang_ba_vs_e_deg"] >= 45.0):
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
    # When a fold is detected, also tag all cross-group edges as fold-crossing edges
    if sp["fold_detected"]:
        g_set, b_set = set(g_nodes), set(b_nodes)
        cross_edges = [
            e for e in edges
            if (e["image0"] in g_set and e["image1"] in b_set) or (e["image0"] in b_set and e["image1"] in g_set)
        ]
        # Rank cross-group edges by fold contradiction
        cross_edges.sort(key=lambda x: (-x["fold_score"], -x["ang_ba_vs_e_deg"], -x["n_raw"]))
        top_edges = cross_edges[:15]
        n_bad_edges = max(len(bad_edges), len(cross_edges))
    else:
        top_edges = sorted(edges, key=lambda x: (-x["fold_score"], -x["ang_ba_vs_e_deg"]))[:15]
        n_bad_edges = len(bad_edges)

    max_ov = _max_submodel_overlap(model_dir.parent, model_dir.name, set(nodes))

    return {
        "n_images": N,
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
        "folded_images": b_nodes,
        "good_images": g_nodes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--e09-runs-dir", type=Path, default=get_settings().resolved_e09_root())
    ap.add_argument("--e09-json", type=Path, default=REPO / "benchmarks" / "routing_study" / "e09_routing_study.json")
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks" / "routing_study" / "fold_audit.json")
    ap.add_argument("--max-loop-len", type=int, default=4)
    ap.add_argument("--max-l4-cycles", type=int, default=2500)
    args = ap.parse_args()

    e09 = json.loads(args.e09_json.read_text(encoding="utf-8"))
    dss = sorted(e09["per_dataset"].keys())
    per_ds: dict[str, Any] = {}
    for ds in dss:
        db = args.e09_runs_dir / ds / "clean_ba" / "database.db"
        m0 = args.e09_runs_dir / ds / "clean_ba" / "models" / "0"
        if not db.is_file() or not m0.is_dir():
            per_ds[ds] = {"status": "missing_artifacts"}
            continue
        res = detect_fold_for_model(db, m0, max_loop_len=args.max_loop_len, max_l4_cycles=args.max_l4_cycles)
        per_ds[ds] = {k: v for k, v in res.items() if k != "good_images"}
        sp = res["spectral"]
        print(
            f"[FOLD AUDIT] {ds:34s} n={res['n_images']:3d} max_lp={res['max_loop_residual_deg']:6.1f}° "
            f"gap={sp.get('ang_gap_deg', 0):5.1f}° e_r={sp.get('reproj_err_ratio', 1):.2f} "
            f"ov={res['max_submodel_overlap']:2d} bad_e={res['n_bad_edges']:3d} "
            f"pred={res['n_folded_pred']:2d} det={res['fold_detected']}",
            flush=True,
        )

    payload = {
        "schema_version": "1.2",
        "gt_free": True,
        "method": "Zach CVPR 2010 loop constraints (L<=4) + BA-vs-E consistency + pure error-weighted normalized-cut bipartition (refine_on_ang=False)",
        "thresholds": {
            "min_loop_res_deg": 140.0,
            "min_cross_ang_deg": 20.0,
            "min_ang_gap_deg": 15.0,
            "min_part_frac": "max(5, N//6)",
        },
        "n_datasets": len(per_ds),
        "n_folded_datasets_detected": sum(1 for r in per_ds.values() if r.get("fold_detected")),
        "per_dataset": per_ds,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[FOLD AUDIT DONE] -> {args.out} (detected {payload['n_folded_datasets_detected']}/{payload['n_datasets']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
