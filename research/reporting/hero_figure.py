"""Generate the camera-ready 3-panel Hero figure (300 dpi PNG + vector PDF).

Strict 3-color semantic palette:
  - #2563EB : consistent / kept primary structure & cameras
  - #DC2626 : pruned cross-scene bridge edges
  - Grayscale : neutral context (secondary cluster, borders, sparse points)

Panels:
  1. Real COLOR unordered IMC25 input thumbnails (4x4 grid).
  2. Pruned match graph highlighting dropped bridge edges in red dashed lines with count.
  3. Real pycolmap 3D camera frustums (4-sided pyramid wireframes) + sparse 3D points.

All font sizes are >= 10.6 pt on a 10.4 in canvas (>= 7.0 pt at 6.95 in CVPR textwidth).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import networkx as nx
import numpy as np
from PIL import Image, ImageOps
import pycolmap

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from research.studies.routing_study import load_edges  # noqa: E402
from spatial_imc.graph_ml.edge_pruner import MatchGraphEdgePruner, build_edge_feature_matrix  # noqa: E402

BLUE = "#2563EB"
RED = "#DC2626"
INK = "#111827"
DARK = "#374151"
MID = "#6B7280"
LIGHT = "#9CA3AF"
BORDER = "#D1D5DB"
PANEL_BG = "#F9FAFB"
BG = "#FFFFFF"


def _square_color_thumb(path: Path, size: int = 160) -> np.ndarray:
    """Load real RGB color thumbnail (center-cropped, EXIF-transposed)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im.convert("RGB"))
        w, h = im.size
        m = min(w, h)
        im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))
        im = im.resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def _camera_frustum_segments(
    img: pycolmap.Image, scale: float = 0.22
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
    r_mat = np.asarray(pose.rotation.matrix(), dtype=np.float64)
    t_vec = np.asarray(pose.translation, dtype=np.float64)
    center = -r_mat.T @ t_vec
    w, h, z = 0.65 * scale, 0.45 * scale, scale
    corners_cam = np.array(
        [[-w, -h, z], [w, -h, z], [w, h, z], [-w, h, z]],
        dtype=np.float64,
    )
    corners_w = (r_mat.T @ corners_cam.T).T + center[None, :]
    segs = [(center, corners_w[i]) for i in range(4)]
    for i in range(4):
        segs.append((corners_w[i], corners_w[(i + 1) % 4]))
    return center, segs


def build_hero(
    imc_root: Path,
    model_dir: Path,
    out_png: Path,
    *,
    out_pdf: Path | None = None,
    dataset: str = "imc2023_theather_imc2024_church",
) -> None:
    img_dir = imc_root / "raw" / "train" / dataset
    db_path = imc_root / "cluster_runs" / dataset / "aliked_lightglue" / "database.db"
    if not img_dir.is_dir() or not db_path.is_file() or not model_dir.is_dir():
        raise FileNotFoundError(f"Missing real data inputs: img_dir={img_dir}, db={db_path}, model={model_dir}")

    names, obs = load_edges(dataset, db_path)
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
    x_mat = build_edge_feature_matrix(obs)
    keep = pruner.keep_mask_connectivity_safe(obs, x_mat, threshold=0.45, min_node_degree=3, min_rescue_prob=0.20)

    kept_edges: list[tuple[str, str]] = []
    dropped_edges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for o, k in zip(obs, keep):
        u, v = (o.image0, o.image1) if o.image0 < o.image1 else (o.image1, o.image0)
        if (u, v) in seen:
            continue
        seen.add((u, v))
        if k:
            kept_edges.append((u, v))
        else:
            dropped_edges.append((u, v))

    # Deterministic layout on pruned graph so scene clusters separate clearly
    g_kept = nx.Graph()
    g_kept.add_nodes_from(names)
    g_kept.add_edges_from(kept_edges)
    comps = sorted(nx.connected_components(g_kept), key=len, reverse=True)
    main_comp = comps[0] if comps else set(names)
    sec_comp = comps[1] if len(comps) > 1 else set()
    pos: dict[str, np.ndarray] = {}
    if len(comps) >= 2:
        p0 = nx.spring_layout(g_kept.subgraph(sorted(main_comp)), seed=42, k=0.48)
        p1 = nx.spring_layout(g_kept.subgraph(sorted(sec_comp)), seed=42, k=0.48)
        for n, xy in p0.items():
            pos[n] = np.array([xy[0] * 0.42 - 0.56, xy[1] * 0.46])
        for n, xy in p1.items():
            pos[n] = np.array([xy[0] * 0.36 + 0.58, xy[1] * 0.44])
        for idx, n in enumerate(n for n in names if n not in pos):
            pos[n] = np.array([-0.02 + 0.06 * ((idx % 3) - 1), -0.45 + 0.12 * (idx // 3)])
    else:
        pos = {n: np.asarray(xy) for n, xy in nx.spring_layout(g_kept, seed=42).items()}

    # Partition dropped edges into cross-cluster bridges vs intra-cluster pruned
    bridge_dropped = [
        (u, v)
        for u, v in dropped_edges
        if (u in main_comp) != (v in main_comp)
    ]
    intra_dropped = [e for e in dropped_edges if e not in set(bridge_dropped)]
    n_bridge = len(bridge_dropped)
    n_dropped = len(dropped_edges)

    rec = pycolmap.Reconstruction()
    rec.read_binary(str(model_dir))
    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    cam_objs = [im for im in rec.images.values() if im.has_pose]
    lo_p, hi_p = np.percentile(pts, 3, axis=0), np.percentile(pts, 97, axis=0)
    pts_vis = pts[np.all((pts >= lo_p) & (pts <= hi_p), axis=1)]
    origin = np.median(pts_vis, axis=0)
    span = float(np.percentile(np.linalg.norm(pts_vis - origin, axis=1), 90))
    frustum_scale = max(0.085 * span, 0.12)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.facecolor": BG,
        "figure.facecolor": BG,
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(10.4, 3.65), dpi=300, facecolor=BG)
    bg_ax = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    cards = [
        (0.008, 0.03, 0.296, 0.93, "1", "Unordered Color Input", f"N={len(names)} photos (2 scenes)"),
        (
            0.340,
            0.03,
            0.312,
            0.93,
            "2",
            "Pruned Match Graph",
            f"{len(kept_edges):,} kept · {n_dropped} pruned ({n_bridge} bridges)",
        ),
        (0.688, 0.03, 0.304, 0.93, "3", "Repaired 3D Frustums", f"{len(cam_objs)} cameras · {len(pts):,} sparse pts"),
    ]
    for x, y, w, h, num, title, sub in cards:
        bg_ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.003,rounding_size=0.015",
                fc=BG,
                ec=BORDER,
                lw=1.0,
                zorder=1,
            )
        )
        bg_ax.text(
            x + 0.020,
            y + h - 0.056,
            num,
            ha="center",
            va="center",
            fontsize=10.6,
            weight="bold",
            color=BG,
            bbox=dict(boxstyle="circle,pad=0.20", fc=BLUE if num == "3" else INK, ec="none"),
            zorder=3,
        )
        bg_ax.text(x + 0.041, y + h - 0.056, title, ha="left", va="center", fontsize=11.6, weight="bold", color=INK, zorder=3)
        bg_ax.text(x + 0.014, y + 0.036, sub, ha="left", va="center", fontsize=10.6, color=DARK, zorder=3)

    for x0, x1 in ((0.308, 0.336), (0.656, 0.684)):
        bg_ax.add_patch(
            FancyArrowPatch((x0, 0.50), (x1, 0.50), arrowstyle="-|>", mutation_scale=13, lw=1.4, color=MID, zorder=4)
        )

    # --- Panel 1: 4x4 Real COLOR Input Thumbnails ---
    rng = np.random.default_rng(7)
    sample_imgs = list(names)
    rng.shuffle(sample_imgs)
    picked = sample_imgs[:16]
    grid_left, grid_bot, grid_w, grid_h = 0.022, 0.130, 0.268, 0.700
    gap = 0.006
    cw, ch = (grid_w - 3 * gap) / 4.0, (grid_h - 3 * gap) / 4.0
    for idx, fname in enumerate(picked):
        r, c = divmod(idx, 4)
        ax_im = fig.add_axes([grid_left + c * (cw + gap), grid_bot + (3 - r) * (ch + gap), cw, ch], zorder=2)
        ax_im.imshow(_square_color_thumb(img_dir / fname, size=160))
        is_primary = fname in main_comp
        for sp in ax_im.spines.values():
            sp.set_edgecolor(BLUE if is_primary else BORDER)
            sp.set_linewidth(1.1 if is_primary else 0.7)
        ax_im.set_xticks([])
        ax_im.set_yticks([])

    # --- Panel 2: Pruned Match Graph with Red Dashed Dropped Bridge Edges ---
    ax_g = fig.add_axes([0.352, 0.130, 0.288, 0.700], zorder=2)
    ax_g.set_facecolor(PANEL_BG)
    for sp in ax_g.spines.values():
        sp.set_edgecolor(BORDER)
        sp.set_linewidth(0.9)
    ax_g.set_xticks([])
    ax_g.set_yticks([])

    for u, v in kept_edges:
        in_main = (u in main_comp) and (v in main_comp)
        ax_g.plot(
            [pos[u][0], pos[v][0]],
            [pos[u][1], pos[v][1]],
            color=BLUE if in_main else MID,
            lw=0.65 if in_main else 0.55,
            alpha=0.45 if in_main else 0.35,
            zorder=1,
        )
    # Draw intra-cluster dropped in faint gray, and cross-scene bridges in RED DASHED
    for u, v in intra_dropped:
        ax_g.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=LIGHT, lw=0.45, ls=":", alpha=0.45, zorder=2)
    highlight_edges = bridge_dropped if bridge_dropped else dropped_edges
    for u, v in highlight_edges:
        ax_g.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=RED, lw=1.25, ls="--", alpha=0.92, zorder=3)

    xs_m = [pos[n][0] for n in names if n in main_comp]
    ys_m = [pos[n][1] for n in names if n in main_comp]
    xs_o = [pos[n][0] for n in names if n not in main_comp]
    ys_o = [pos[n][1] for n in names if n not in main_comp]
    ax_g.scatter(xs_m, ys_m, s=22, c=BLUE, edgecolors=BG, lw=0.4, zorder=4, label="Kept cluster")
    ax_g.scatter(xs_o, ys_o, s=20, c=MID, edgecolors=BG, lw=0.4, zorder=4, label="Other scene")
    ax_g.plot([], [], color=RED, lw=1.4, ls="--", label=f"Pruned bridges ({len(highlight_edges)})")
    ax_g.set_xlim(-1.14, 1.14)
    ax_g.set_ylim(-0.70, 0.80)
    ax_g.legend(
        loc="upper center",
        ncol=1,
        fontsize=10.6,
        frameon=True,
        facecolor=BG,
        edgecolor=BORDER,
        framealpha=0.94,
        borderpad=0.35,
        handlelength=1.6,
    )

    # --- Panel 3: Real 3D pycolmap Frustums + Sparse Points ---
    ax3 = fig.add_axes([0.696, 0.125, 0.288, 0.710], projection="3d", zorder=2)
    ax3.set_facecolor(BG)
    for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor(BG)
        axis.line.set_color(BORDER)
    ax3.grid(False)
    ax3.set_xticks([])
    ax3.set_yticks([])
    ax3.set_zticks([])

    p_rel = pts_vis - origin
    ax3.scatter(p_rel[:, 0], p_rel[:, 2], -p_rel[:, 1], s=1.8, c=MID, alpha=0.48, linewidths=0, rasterized=True)
    cam_rel = []
    for im_obj in cam_objs:
        c, segs = _camera_frustum_segments(im_obj, scale=frustum_scale)
        cam_rel.append(c - origin)
        for a, b in segs:
            ar, br = a - origin, b - origin
            ax3.plot([ar[0], br[0]], [ar[2], br[2]], [-ar[1], -br[1]], color=BLUE, lw=0.85, alpha=0.90)
    cam_rel_arr = np.asarray(cam_rel)
    ax3.scatter(cam_rel_arr[:, 0], cam_rel_arr[:, 2], -cam_rel_arr[:, 1], s=16, c=BLUE, edgecolors=BG, lw=0.3, zorder=5)

    cam_med = np.median(cam_rel_arr, axis=0)
    cam_dists = np.linalg.norm(cam_rel_arr - cam_med, axis=1)
    core_xyz = np.vstack([p_rel, cam_rel_arr[cam_dists <= np.percentile(cam_dists, 92)]])
    cx = 0.5 * (np.percentile(core_xyz[:, 0], 2) + np.percentile(core_xyz[:, 0], 98))
    cy = 0.5 * (np.percentile(core_xyz[:, 2], 2) + np.percentile(core_xyz[:, 2], 98))
    cz = 0.5 * (np.percentile(-core_xyz[:, 1], 2) + np.percentile(-core_xyz[:, 1], 98))
    half = max(
        0.58 * (np.percentile(core_xyz[:, 0], 98) - np.percentile(core_xyz[:, 0], 2)),
        0.58 * (np.percentile(core_xyz[:, 2], 98) - np.percentile(core_xyz[:, 2], 2)),
        0.62 * (np.percentile(-core_xyz[:, 1], 98) - np.percentile(-core_xyz[:, 1], 2)),
    )
    ax3.set_xlim(cx - half, cx + half)
    ax3.set_ylim(cy - half, cy + half)
    ax3.set_zlim(cz - half * 0.78, cz + half * 0.78)
    ax3.view_init(elev=18, azim=-62)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, facecolor=BG)
    print(f"saved {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, dpi=300, facecolor=BG)
        print(f"saved {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imc-root", type=Path, default=Path(os.environ.get("IMC_DATA_ROOT", str(REPO / "data"))))
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "assets" / "hero_pipeline.png")
    ap.add_argument("--out-pdf", type=Path, default=REPO / "docs" / "report" / "figures" / "fig_hero_pipeline.pdf")
    args = ap.parse_args()
    build_hero(args.imc_root, args.model_dir, args.out, out_pdf=args.out_pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
