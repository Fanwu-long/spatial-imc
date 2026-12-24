"""GT-free Fold-Bridge: targeted feed-forward Sim(3) re-unification of fragmented fold repairs."""
from __future__ import annotations

from typing import Any

import numpy as np

from spatial_imc.diagnostics._fold.constants import DEFAULT_FOLD_BRIDGE_CONSTANTS, rot_angle_deg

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
