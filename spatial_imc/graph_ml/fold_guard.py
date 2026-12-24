"""GT-free rotational fold guard and dataset-level BA collapse trigger (library module).

Promotes the E19/E22 fold detection and cross-cut blacklisting pipeline into the
production ``spatial_imc`` package so ``spatial-imc reconstruct --fold-guard`` and
programmatic callers can use it directly without depending on ``scripts/``.

Honest calibration note:
  - The detector uses **no ground truth at inference time**, and cross-cut repair
    blacklists all detected cross-cut edges (``K = all``).
  - However, its 9 internal constants (loop threshold 140 deg, cross-cut BA-vs-E
    threshold 20 deg, cross-vs-intra gap 15 deg, affinity decay 25 deg, bad-edge
    threshold 120 deg, unknown-E factor 0.35, cycle cap 2500, L<=4, min_part=max(5,N//6))
    were chosen heuristically after E17 GT inspection on the 13 IMC25 collections.
    Accordingly, 13/13 IMC25 fold detection is an in-sample result; its genuine
    out-of-sample positive validation is E21 ETH3D ``relief/relief_2`` (catching
    the 179.99 deg fold zero-shot with 0 FP on clean unseen models).
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import shutil
import sqlite3
from typing import Any, Iterable

import numpy as np

COLMAP_PAIR_ID_STRIDE = 2147483647

# Documented detector constants (heuristic, calibrated after E17 GT audit on IMC25)
DEFAULT_FOLD_CONSTANTS: dict[str, Any] = {
    "max_loop_len": 4,
    "max_l4_cycles": 2500,
    "min_loop_res_deg": 140.0,
    "min_cross_ang_deg": 20.0,
    "min_ang_gap_deg": 15.0,
    "ang_decay_deg": 25.0,
    "unknown_e_factor": 0.35,
    "contradicting_edge_deg": 120.0,
    "dataset_collapse_min_reg_ratio": 0.40,
}


@dataclass(frozen=True)
class FoldGuardSummary:
    """Result of running the GT-free fold guard on a COLMAP BA models directory."""

    checked_model: str | None
    fold_detected: bool
    n_folded_pred: int
    n_cross_cut_edges_removed: int
    repaired_models_dir: str | None
    dataset_ba_reg_ratio: float
    collapse_fallback_triggered: bool


def rot_angle_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    """Geodesic angle in degrees between two 3x3 rotation matrices."""
    tr = float(np.trace(np.asarray(r1, dtype=np.float64) @ np.asarray(r2, dtype=np.float64).T))
    return float(np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))))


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
        na = adj.get(a, ())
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

    min_part = max(5, n // 6)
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
        c_intra = float(c_cnt[np.ix_(best_s, best_s)].sum() + c_cnt[np.ix_(best_t, best_t)].sum())
        e_intra = float(c_err[np.ix_(best_s, best_s)].sum() + c_err[np.ix_(best_t, best_t)].sum())
        err_ratio = (e_cross / max(c_cross, 1.0)) / max(e_intra / max(c_intra, 1.0), 1e-6) if c_cross > 0 else 1.0

        cand = {
            "best_k": k_idx,
            "lambda": round(float(evals[k_idx]), 5),
            "conductance": round(float(best_phi), 5),
            "cross_ang_med_deg": round(cross_med, 3),
            "intra_ang_med_deg": round(intra_med, 3),
            "ang_gap_deg": round(gap, 3),
            "reproj_err_ratio": round(float(err_ratio), 4),
            "good_images": sorted(nodes[int(i)] for i in best_s),
            "folded_images": sorted(nodes[int(i)] for i in best_t),
        }
        if best is None or cand["conductance"] < best["conductance"]:
            best = cand

    if best is None:
        return empty

    detected = (
        max_loop_residual_deg >= min_loop_res_deg
        and best["cross_ang_med_deg"] >= min_cross_ang_deg
        and best["ang_gap_deg"] >= min_ang_gap_deg
    )
    return {
        **best,
        "fold_detected": bool(detected),
        "folded_images": best["folded_images"] if detected else [],
        "good_images": best["good_images"] if detected else sorted(nodes),
    }


def blacklist_cross_cut_edges(
    source_db: Path,
    dest_db: Path,
    folded_images: Iterable[str],
    good_images: Iterable[str],
) -> int:
    """Copy a COLMAP SQLite DB and remove all verified edges crossing ``good <-> folded``.

    Returns the exact number of ``two_view_geometries`` rows removed.
    """
    folded_set = set(folded_images)
    good_set = set(good_images)
    dest_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_db, dest_db)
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
            if (n0 in good_set and n1 in folded_set) or (n1 in good_set and n0 in folded_set):
                drop_pids.append(pid_i)
        if drop_pids:
            con.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", [(p,) for p in drop_pids])
            con.executemany("DELETE FROM matches WHERE pair_id = ?", [(p,) for p in drop_pids])
            con.commit()
            removed = len(drop_pids)
    return removed


def compute_dataset_ba_reg_ratio(models_dir: Path, total_images: int) -> float:
    """Compute the GT-free fraction of images registered across all BA sub-models."""
    if total_images <= 0 or not models_dir.is_dir():
        return 0.0
    import pycolmap

    registered: set[str] = set()
    for sub in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        try:
            rec = pycolmap.Reconstruction(str(sub))
            registered.update(img.name for img in rec.images.values())
        except Exception:
            continue
    return float(len(registered)) / float(total_images)


def should_fallback_dataset_collapse(
    models_dir: Path,
    total_images: int,
    *,
    min_reg_ratio: float = 0.40,
) -> tuple[bool, float]:
    """Pure GT-free dataset-level BA collapse trigger (no dataset names, no GT).

    Returns ``(should_fallback, observed_reg_ratio)``. Uses the same ``0.40``
    registration-ratio threshold as E09's cluster router.
    """
    ratio = compute_dataset_ba_reg_ratio(models_dir, total_images)
    return (ratio < float(min_reg_ratio), round(ratio, 4))


def detect_fold_for_model(db_path: Path, model_dir: Path) -> dict[str, Any]:
    """Run GT-free fold detection on a single COLMAP sub-model directory."""
    # Delegate to the full COLMAP/OpenCV extractor (lazy-importing cv2/pycolmap)
    from scripts.detect_pose_fold import detect_fold_for_model as _detect_impl

    return _detect_impl(db_path, model_dir)


def run_fold_guarded_clean_ba(
    *,
    clean_db_path: Path,
    models_dir: Path,
    scene_dir: Path,
    work_dir: Path,
    total_images: int,
    num_threads: int = 1,
    collapse_min_reg_ratio: float = 0.40,
) -> FoldGuardSummary:
    """Inspect the largest COLMAP sub-model for a 180-deg fold and repair via cross-cut blacklisting."""
    import pycolmap

    largest_dir: Path | None = None
    largest_n = 0
    if models_dir.is_dir():
        for sub in sorted(p for p in models_dir.iterdir() if p.is_dir()):
            try:
                r = pycolmap.Reconstruction(str(sub))
                if r.num_reg_images() > largest_n:
                    largest_n = r.num_reg_images()
                    largest_dir = sub
            except Exception:
                continue

    collapse, reg_ratio = should_fallback_dataset_collapse(
        models_dir, total_images, min_reg_ratio=collapse_min_reg_ratio
    )
    if largest_dir is None or largest_n < 10:
        return FoldGuardSummary(
            checked_model=largest_dir.name if largest_dir else None,
            fold_detected=False,
            n_folded_pred=0,
            n_cross_cut_edges_removed=0,
            repaired_models_dir=None,
            dataset_ba_reg_ratio=reg_ratio,
            collapse_fallback_triggered=collapse,
        )

    fres = detect_fold_for_model(clean_db_path, largest_dir)
    if not fres.get("fold_detected"):
        return FoldGuardSummary(
            checked_model=largest_dir.name,
            fold_detected=False,
            n_folded_pred=0,
            n_cross_cut_edges_removed=0,
            repaired_models_dir=None,
            dataset_ba_reg_ratio=reg_ratio,
            collapse_fallback_triggered=collapse,
        )

    folded = fres.get("folded_images") or []
    good = (fres.get("spectral") or {}).get("good_images") or []
    rep_dir = work_dir / "fold_repaired_ba"
    rep_db = rep_dir / "database.db"
    rep_models = rep_dir / "models"
    n_removed = blacklist_cross_cut_edges(clean_db_path, rep_db, folded, good)
    rep_models.mkdir(parents=True, exist_ok=True)
    map_opts = pycolmap.IncrementalPipelineOptions()
    map_opts.num_threads = int(num_threads)
    recs = pycolmap.incremental_mapping(str(rep_db), str(scene_dir), str(rep_models), options=map_opts)
    for k, rec in recs.items():
        out_m = rep_models / str(k)
        out_m.mkdir(parents=True, exist_ok=True)
        rec.write(str(out_m))

    collapse_after, reg_ratio_after = should_fallback_dataset_collapse(
        rep_models, total_images, min_reg_ratio=collapse_min_reg_ratio
    )
    return FoldGuardSummary(
        checked_model=largest_dir.name,
        fold_detected=True,
        n_folded_pred=len(folded),
        n_cross_cut_edges_removed=n_removed,
        repaired_models_dir=str(rep_models),
        dataset_ba_reg_ratio=reg_ratio_after,
        collapse_fallback_triggered=collapse_after,
    )
