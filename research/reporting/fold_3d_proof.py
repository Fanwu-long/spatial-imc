"""Render camera-ready 3-column 3D frustum proof of rotational fold repair (300 dpi PDF + PNG).

Layout: 2 rows (amy_gardens, church) x 3 separate columns:
  Col 1: Folded (models/0) — dominant half (#2563EB) vs folded half (#DC2626)
  Col 2: Split-BA          — repaired split sub-model aligned to Col 1 (#2563EB) + removed cams (gray translucent)
  Col 3: Cross-Cut Blacklist — repaired blacklist sub-model aligned to Col 1 (#2563EB) + removed cams (gray translucent)

Every camera is rendered as a true 4-sided pyramid frustum wireframe with unified
viewpoint, unified bounding box, and an explicit 3D scale bar per row.
Strict 3-color palette (#2563EB, #DC2626, grayscale); no hex strings in legends;
all fonts >= 10.8 pt on a 10.5 in figure (>= 7.1 pt at 6.95 in CVPR textwidth).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pycolmap

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from spatial_imc.diagnostics.fold import align_poses_to_reference_sim3, apply_sim3_to_w2c_poses  # noqa: E402
FIG_DIR = REPO / "docs" / "report" / "figures"

BLUE = "#2563EB"
RED = "#DC2626"
INK = "#111827"
DARK = "#374151"
MID = "#6B7280"
GRAY_REMOVED = "#9CA3AF"
PTS_GRAY = "#CBD5E1"
BORDER = "#D1D5DB"
BG = "#FFFFFF"


def _load_model_poses_and_pts(
    model_dir: Path, max_pts: int = 3200
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray]:
    rec = pycolmap.Reconstruction()
    rec.read_binary(str(model_dir))
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for im in rec.images.values():
        if not im.has_pose:
            continue
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        poses[im.name] = (
            np.asarray(cfw.rotation.matrix(), dtype=np.float64),
            np.asarray(cfw.translation, dtype=np.float64),
        )
    pts = np.asarray([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    if len(pts) > 0 and poses:
        centers = np.stack([-r.T @ t for r, t in poses.values()], axis=0)
        med = np.median(centers, axis=0)
        dist = np.linalg.norm(pts - med, axis=1)
        lim = float(np.percentile(dist, 92)) * 1.35 + 1e-6
        pts = pts[dist <= lim]
        if len(pts) > max_pts:
            rng = np.random.default_rng(42)
            pts = pts[rng.choice(len(pts), size=max_pts, replace=False)]
    return poses, pts


def _align_repaired_to_ref(
    rep_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    rep_pts: np.ndarray,
    ref_poses: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Align repaired cameras & 3D points into the folded reference frame via Umeyama Sim(3)."""
    sim3 = align_poses_to_reference_sim3(rep_poses, ref_poses, min_matched_views=3)
    if not sim3 or not sim3.get("ok"):
        return rep_poses, rep_pts
    s = float(sim3["scale"])
    r_mat = np.asarray(sim3["rotation"], dtype=np.float64)
    t_vec = np.asarray(sim3["translation"], dtype=np.float64)
    aligned_poses = apply_sim3_to_w2c_poses(rep_poses, s, r_mat, t_vec)
    aligned_pts = (s * (rep_pts @ r_mat.T)) + t_vec[None, :] if len(rep_pts) else rep_pts
    return aligned_poses, aligned_pts


def _draw_frustum(
    ax: Any,
    r_w2c: np.ndarray,
    t_w2c: np.ndarray,
    scale: float,
    color: str,
    *,
    alpha: float = 0.88,
    lw: float = 0.85,
) -> None:
    """Draw a true 4-sided 3D camera frustum wireframe (apex + 4 rays + rectangular base)."""
    c = -r_w2c.T @ t_w2c
    w, h, z = 0.62 * scale, 0.44 * scale, scale
    corners_cam = np.array([[-w, -h, z], [w, -h, z], [w, h, z], [-w, h, z]], dtype=np.float64)
    cw = (r_w2c.T @ corners_cam.T).T + c[None, :]
    # 4 side rays from apex to image corners
    for i in range(4):
        ax.plot([c[0], cw[i, 0]], [c[1], cw[i, 1]], [c[2], cw[i, 2]], color=color, alpha=alpha, lw=lw)
    # Closed rectangular base
    bx = [cw[0, 0], cw[1, 0], cw[2, 0], cw[3, 0], cw[0, 0]]
    by = [cw[0, 1], cw[1, 1], cw[2, 1], cw[3, 1], cw[0, 1]]
    bz = [cw[0, 2], cw[1, 2], cw[2, 2], cw[3, 2], cw[0, 2]]
    ax.plot(bx, by, bz, color=color, alpha=alpha, lw=lw * 1.1)


def _draw_scale_bar(ax: Any, mid: np.ndarray, rad: float, bar_len: float) -> None:
    """Draw a crisp 3D scale bar along +X at the front-bottom edge of the unified bounding box."""
    p0 = np.array([mid[0] - 0.80 * rad, mid[1] - 0.80 * rad, mid[2] - 0.82 * rad])
    p1 = p0 + np.array([bar_len, 0.0, 0.0])
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=INK, lw=2.2, zorder=10)
    tick = 0.045 * rad
    for px in (p0, p1):
        ax.plot([px[0], px[0]], [px[1], px[1]], [px[2] - tick, px[2] + tick], color=INK, lw=1.6, zorder=10)
    pm = 0.5 * (p0 + p1)
    ax.text(pm[0], pm[1], pm[2] + 0.16 * rad, f"{bar_len:.1f} units", ha="center", va="bottom", fontsize=10.8, color=INK, weight="bold")


def _plot_3d_panel(
    ax: Any,
    poses_main: dict[str, tuple[np.ndarray, np.ndarray]],
    pts: np.ndarray,
    *,
    folded_set: set[str],
    removed_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    mid: np.ndarray,
    rad: float,
    frustum_scale: float,
    bar_len: float,
    title: str,
    subtitle: str,
    elev: float = 22.0,
    azim: float = -55.0,
) -> None:
    ax.set_facecolor(BG)
    if len(pts):
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1.0, c=PTS_GRAY, alpha=0.42, linewidths=0, rasterized=True)

    # Removed / unregistered cameras in semi-transparent gray
    for r_m, t_v in removed_poses.values():
        _draw_frustum(ax, r_m, t_v, frustum_scale, GRAY_REMOVED, alpha=0.28, lw=0.65)

    # Active cameras (dominant/repaired in blue, folded in red)
    for name, (r_m, t_v) in poses_main.items():
        col = RED if name in folded_set else BLUE
        _draw_frustum(ax, r_m, t_v, frustum_scale, col, alpha=0.88, lw=0.85)

    _draw_scale_bar(ax, mid, rad, bar_len)

    ax.set_xlim(mid[0] - rad, mid[0] + rad)
    ax.set_ylim(mid[1] - rad, mid[1] + rad)
    ax.set_zlim(mid[2] - rad, mid[2] + rad)
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=11.4, fontweight="bold", color=INK, pad=2)
    ax.text2D(
        0.5,
        0.01,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10.8,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=BG, ec=BORDER, lw=0.8, alpha=0.94),
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor(BORDER)
        axis.line.set_color(BORDER)
    ax.grid(False)


def main() -> None:
    from spatial_imc.config import get_settings

    settings = get_settings()
    e09_root = settings.resolved_e09_root()
    repair_root = settings.resolved_fold_repair_root()
    e23_root = settings.runs_root / "e23_repair" / "imc25"
    fold_audit = json.loads((REPO / "benchmarks/routing_study/fold_audit.json").read_text(encoding="utf-8"))

    amy_folded = set(fold_audit["per_dataset"]["amy_gardens"]["folded_images"])
    ch_folded = set(fold_audit["per_dataset"]["imc2023_theather_imc2024_church"]["folded_images"])

    # Pick live blacklist models (prefer e23_repair K=all if available, fallback to fold_repair)
    amy_bl_dir = (
        e23_root / "amy_gardens" / "models" / "0"
        if (e23_root / "amy_gardens" / "models" / "0" / "images.bin").is_file()
        else repair_root / "amy_gardens" / "blacklist_k1" / "models" / "0"
    )
    ch_bl_dir = (
        e23_root / "imc2023_theather_imc2024_church" / "models" / "0"
        if (e23_root / "imc2023_theather_imc2024_church" / "models" / "0" / "images.bin").is_file()
        else repair_root / "imc2023_theather_imc2024_church" / "blacklist_no_unreg_bridges" / "models" / "0"
    )

    row_specs = [
        (
            "amy_gardens",
            e09_root / "amy_gardens" / "clean_ba" / "models" / "0",
            repair_root / "amy_gardens" / "split_half_g" / "models" / "0",
            amy_bl_dir,
            amy_folded,
        ),
        (
            "church",
            e09_root / "imc2023_theather_imc2024_church" / "clean_ba" / "models" / "0",
            repair_root / "imc2023_theather_imc2024_church" / "split_noref_half_g_25" / "models" / "0",
            ch_bl_dir,
            ch_folded,
        ),
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(10.5, 6.4), dpi=300, facecolor=BG)

    elev_unified, azim_unified = 22.0, -55.0

    for row_idx, (label, folded_dir, split_dir, bl_dir, fset) in enumerate(row_specs):
        ref_poses, ref_pts = _load_model_poses_and_pts(folded_dir)
        centers = np.stack([-r.T @ t for r, t in ref_poses.values()], axis=0)
        mid = np.median(centers, axis=0)
        rad = max(float(np.percentile(np.linalg.norm(centers - mid, axis=1), 95)) * 1.25, 0.5)
        frustum_scale = 0.14 * rad
        # Clean round scale bar length (~0.5 * rad)
        raw_bar = 0.5 * rad
        bar_len = round(max(0.5, raw_bar), 1) if raw_bar < 5.0 else float(round(raw_bar))

        # Col 1: Folded
        ax1 = fig.add_subplot(2, 3, row_idx * 3 + 1, projection="3d")
        n_ref = len(ref_poses)
        n_fold = sum(1 for n in ref_poses if n in fset)
        _plot_3d_panel(
            ax1,
            ref_poses,
            ref_pts,
            folded_set=fset,
            removed_poses={},
            mid=mid,
            rad=rad,
            frustum_scale=frustum_scale,
            bar_len=bar_len,
            title=f"{label}: Folded (models/0)",
            subtitle=f"{n_ref} cams · {n_fold} folded (~180°)",
            elev=elev_unified,
            azim=azim_unified,
        )

        # Col 2: Split-BA (aligned to ref frame; removed cams in translucent gray)
        sp_poses_raw, sp_pts_raw = _load_model_poses_and_pts(split_dir)
        sp_poses, sp_pts = _align_repaired_to_ref(sp_poses_raw, sp_pts_raw, ref_poses)
        sp_removed = {n: p for n, p in ref_poses.items() if n not in sp_poses}
        ax2 = fig.add_subplot(2, 3, row_idx * 3 + 2, projection="3d")
        _plot_3d_panel(
            ax2,
            sp_poses,
            sp_pts,
            folded_set=set(),
            removed_poses=sp_removed,
            mid=mid,
            rad=rad,
            frustum_scale=frustum_scale,
            bar_len=bar_len,
            title=f"{label}: Split-BA (half_g)",
            subtitle=f"{len(sp_poses)} kept · {len(sp_removed)} split out",
            elev=elev_unified,
            azim=azim_unified,
        )

        # Col 3: Cross-Cut Blacklist (aligned to ref frame; removed cams in translucent gray)
        bl_poses_raw, bl_pts_raw = _load_model_poses_and_pts(bl_dir)
        bl_poses, bl_pts = _align_repaired_to_ref(bl_poses_raw, bl_pts_raw, ref_poses)
        bl_removed = {n: p for n, p in ref_poses.items() if n not in bl_poses}
        ax3 = fig.add_subplot(2, 3, row_idx * 3 + 3, projection="3d")
        _plot_3d_panel(
            ax3,
            bl_poses,
            bl_pts,
            folded_set=set(),
            removed_poses=bl_removed,
            mid=mid,
            rad=rad,
            frustum_scale=frustum_scale,
            bar_len=bar_len,
            title=f"{label}: Cross-Cut Blacklist",
            subtitle=f"{len(bl_poses)} reg · {len(bl_removed)} m0 drop",
            elev=elev_unified,
            azim=azim_unified,
        )

    # Unified figure-level semantic legend (zero hex strings!)
    handles = [
        Line2D([0], [0], color=BLUE, lw=2.0, label="Consistent / repaired frustums"),
        Line2D([0], [0], color=RED, lw=2.0, label="Folded half (~180°)"),
        Line2D([0], [0], color=GRAY_REMOVED, lw=1.6, alpha=0.55, label="Removed / split-out cameras"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        fontsize=11.0,
        frameon=True,
        facecolor=BG,
        edgecolor=BORDER,
        bbox_to_anchor=(0.5, 0.995),
    )
    plt.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.02, wspace=0.03, hspace=0.14)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"fig_fold_3d_proof.{ext}"
        fig.savefig(out, dpi=300, facecolor=BG)
        print("wrote", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
