"""Generate the real-data 3-panel Hero figure (zero AI art; white bg, single accent #2563EB, grayscale).

Panels:
  Left   : Real unordered IMC25 input thumbnails (imc2023_theather_imc2024_church, 4x4 grid, grayscale).
  Middle : Real verified match graph before vs. after monotone 5-D edge pruning (actual database.db edges).
  Right  : Real pycolmap 3D camera frustums (#2563EB) + sparse 3D point cloud (grayscale) after GT-free repair.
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

from spatial_imc.studies.routing_study import load_edges  # noqa: E402
from spatial_imc.graph_ml.edge_pruner import MatchGraphEdgePruner, build_edge_feature_matrix  # noqa: E402

ACCENT = "#2563EB"
INK = "#111827"
DARK = "#374151"
MID = "#6B7280"
LIGHT = "#D1D5DB"
BORDER = "#E5E7EB"
BG = "#FFFFFF"


def _square_gray_thumb(path: Path, size: int = 128) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    im = ImageOps.exif_transpose(im)
    w, h = im.size
    m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))
    im = im.resize((size, size), Image.Resampling.LANCZOS)
    g = ImageOps.grayscale(im)
    arr = np.asarray(g, dtype=np.float32)
    # Gentle tonal stretch for clean print contrast on white
    lo, hi = np.percentile(arr, [2, 98])
    if hi > lo:
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 245.0
    rgb = np.stack([arr, arr, arr], axis=-1).astype(np.uint8)
    return rgb


def _camera_frustum_segments(img: pycolmap.Image, scale: float = 0.22) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
    R = np.asarray(pose.rotation.matrix(), dtype=np.float64)
    t = np.asarray(pose.translation, dtype=np.float64)
    center = -R.T @ t
    # Four image-plane corners in camera coords (x right, y down, z forward)
    w, h, z = 0.65 * scale, 0.45 * scale, scale
    corners_cam = np.array([
        [-w, -h, z],
        [w, -h, z],
        [w, h, z],
        [-w, h, z],
    ], dtype=np.float64)
    corners_w = (R.T @ corners_cam.T).T + center[None, :]
    segs = [(center, corners_w[i]) for i in range(4)]
    for i in range(4):
        segs.append((corners_w[i], corners_w[(i + 1) % 4]))
    return center, segs


def build_hero(imc_root: Path, model_dir: Path, out_png: Path, dataset: str = "imc2023_theather_imc2024_church") -> None:
    img_dir = imc_root / "raw" / "train" / dataset
    db_path = imc_root / "cluster_runs" / dataset / "aliked_lightglue" / "database.db"
    if not img_dir.is_dir() or not db_path.is_file() or not model_dir.is_dir():
        raise FileNotFoundError(f"Missing real data inputs: img_dir={img_dir}, db={db_path}, model={model_dir}")

    # 1. Load real verified match graph & run shipped monotone pruner
    names, obs = load_edges(dataset, db_path)
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
    X = build_edge_feature_matrix(obs)
    keep = pruner.keep_mask_connectivity_safe(obs, X, threshold=0.45, min_node_degree=3, min_rescue_prob=0.20)

    raw_edges: list[tuple[str, str]] = []
    kept_edges: list[tuple[str, str]] = []
    dropped_edges: list[tuple[str, str]] = []
    seen = set()
    for o, k in zip(obs, keep):
        u, v = (o.image0, o.image1) if o.image0 < o.image1 else (o.image1, o.image0)
        if (u, v) in seen:
            continue
        seen.add((u, v))
        raw_edges.append((u, v))
        if k:
            kept_edges.append((u, v))
        else:
            dropped_edges.append((u, v))

    # Build deterministic layout on the pruned graph so real scene clusters separate cleanly
    g_kept = nx.Graph()
    g_kept.add_nodes_from(names)
    g_kept.add_edges_from(kept_edges)
    comps = sorted(nx.connected_components(g_kept), key=len, reverse=True)
    main_comp = comps[0] if comps else set(names)
    pos: dict[str, np.ndarray] = {}
    if len(comps) >= 2:
        c0 = sorted(comps[0])
        c1 = sorted(comps[1])
        p0 = nx.spring_layout(g_kept.subgraph(c0), seed=42, k=0.45)
        p1 = nx.spring_layout(g_kept.subgraph(c1), seed=42, k=0.45)
        for n, xy in p0.items():
            pos[n] = np.array([xy[0] * 0.42 - 0.56, xy[1] * 0.44])
        for n, xy in p1.items():
            pos[n] = np.array([xy[0] * 0.36 + 0.58, xy[1] * 0.42])
        rest = [n for n in names if n not in pos]
        for idx, n in enumerate(rest):
            pos[n] = np.array([-0.02 + 0.06 * ((idx % 3) - 1), -0.45 + 0.12 * (idx // 3)])
    else:
        pos = {n: np.asarray(xy) for n, xy in nx.spring_layout(g_kept, seed=42).items()}

    # 2. Load real pycolmap reconstruction
    rec = pycolmap.Reconstruction(str(model_dir))
    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    cam_objs = list(rec.images.values())
    # Clip extreme sparse point outliers for crisp framing
    lo_p = np.percentile(pts, 3, axis=0)
    hi_p = np.percentile(pts, 97, axis=0)
    mask = np.all((pts >= lo_p) & (pts <= hi_p), axis=1)
    pts_vis = pts[mask]
    # Center & normalize by scene extent so frustums scale cleanly
    origin = np.median(pts_vis, axis=0)
    span = float(np.percentile(np.linalg.norm(pts_vis - origin, axis=1), 90))
    frustum_scale = max(0.08 * span, 0.12)

    # 3. Compose figure (white bg, single accent #2563EB, grayscale everywhere else)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.facecolor": BG,
        "figure.facecolor": BG,
    })
    fig = plt.figure(figsize=(13.2, 4.35), dpi=220, facecolor=BG)

    # Background panel cards + connecting arrows in figure coordinates
    bg_ax = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    cards = [
        (0.012, 0.04, 0.292, 0.90, "1", "Unordered Multi-Scene Input", f"Real IMC25 photos (N={len(names)}, 2 scenes)"),
        (0.344, 0.04, 0.304, 0.90, "2", "Real Match Graph: Before vs. After", f"{len(raw_edges):,} verified -> {len(kept_edges):,} kept ({len(dropped_edges)} pruned)"),
        (0.688, 0.04, 0.300, 0.90, "3", "Real pycolmap Frustums & Sparse 3D", f"{len(cam_objs)} cameras · {len(pts):,} pts (med. 0.64 deg)"),
    ]
    for x, y, w, h, num, title, sub in cards:
        bg_ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.016",
            fc=BG, ec=BORDER, lw=1.1, zorder=1,
        ))
        bg_ax.text(
            x + 0.018, y + h - 0.048, num, ha="center", va="center",
            fontsize=8.2, weight="bold", color=BG,
            bbox=dict(boxstyle="circle,pad=0.22", fc=ACCENT if num == "3" else INK, ec="none"), zorder=3,
        )
        bg_ax.text(x + 0.036, y + h - 0.048, title, ha="left", va="center", fontsize=9.0, weight="bold", color=INK, zorder=3)
        bg_ax.text(x + 0.014, y + 0.025, sub, ha="left", va="center", fontsize=7.6, color=MID, zorder=3)

    for x0, x1 in ((0.308, 0.340), (0.652, 0.684)):
        bg_ax.add_patch(FancyArrowPatch(
            (x0, 0.49), (x1, 0.49), arrowstyle="-|>", mutation_scale=13, lw=1.5, color=DARK, zorder=4,
        ))

    # --- Panel 1: 4x4 Real Unordered Input Thumbnails (Grayscale) ---
    rng = np.random.default_rng(7)
    sample_imgs = list(names)
    rng.shuffle(sample_imgs)
    picked = sample_imgs[:16]
    grid_left, grid_bot, grid_w, grid_h = 0.026, 0.115, 0.264, 0.725
    cell_gap = 0.006
    cw = (grid_w - 3 * cell_gap) / 4.0
    ch = (grid_h - 3 * cell_gap) / 4.0
    for idx, fname in enumerate(picked):
        r, c = divmod(idx, 4)
        ax_im = fig.add_axes([grid_left + c * (cw + cell_gap), grid_bot + (3 - r) * (ch + cell_gap), cw, ch], zorder=2)
        ax_im.imshow(_square_gray_thumb(img_dir / fname, size=140))
        is_church = fname.lower().startswith("church")
        for sp in ax_im.spines.values():
            sp.set_edgecolor(ACCENT if is_church else BORDER)
            sp.set_linewidth(1.1 if is_church else 0.7)
        ax_im.set_xticks([])
        ax_im.set_yticks([])

    # --- Panel 2: Top = Raw Verified Graph (Before), Bottom = Pruned Clean Graph (After) ---
    for _sub_idx, (y0, label, show_dropped) in enumerate((
        (0.500, "Before pruning (raw verified edges)", True),
        (0.115, "After pruning (clean clusters, #2563EB = primary)", False),
    )):
        ax_g = fig.add_axes([0.356, y0, 0.280, 0.325], zorder=2)
        ax_g.set_facecolor("#FAFAFA")
        for sp in ax_g.spines.values():
            sp.set_edgecolor(BORDER)
            sp.set_linewidth(0.8)
        ax_g.set_xticks([])
        ax_g.set_yticks([])
        # Draw edges
        if show_dropped:
            for u, v in kept_edges:
                ax_g.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=LIGHT, lw=0.45, alpha=0.65, zorder=1)
            for u, v in dropped_edges:
                ax_g.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=MID, lw=0.65, ls="--", alpha=0.75, zorder=2)
        else:
            for u, v in kept_edges:
                in_main = (u in main_comp) and (v in main_comp)
                ax_g.plot(
                    [pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                    color=ACCENT if in_main else DARK,
                    lw=0.55 if in_main else 0.45,
                    alpha=0.45 if in_main else 0.35,
                    zorder=2,
                )
        # Draw nodes
        xs_m = [pos[n][0] for n in names if n in main_comp]
        ys_m = [pos[n][1] for n in names if n in main_comp]
        xs_o = [pos[n][0] for n in names if n not in main_comp]
        ys_o = [pos[n][1] for n in names if n not in main_comp]
        ax_g.scatter(xs_m, ys_m, s=13, c=DARK if show_dropped else ACCENT, edgecolors=BG, lw=0.35, zorder=4)
        ax_g.scatter(xs_o, ys_o, s=13, c=MID if show_dropped else DARK, edgecolors=BG, lw=0.35, zorder=4)
        ax_g.set_xlim(-1.12, 1.12)
        ax_g.set_ylim(-0.66, 0.72)
        ax_g.text(0.03, 0.92, label, transform=ax_g.transAxes, ha="left", va="top",
                  fontsize=7.0, weight="bold", color=INK if not show_dropped else MID)

    # --- Panel 3: Real 3D pycolmap Frustums + Sparse Point Cloud ---
    ax3 = fig.add_axes([0.694, 0.105, 0.288, 0.755], projection="3d", zorder=2)
    ax3.set_facecolor(BG)
    for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor(BG)
        axis.line.set_color(BORDER)
    ax3.grid(False)
    ax3.set_xticks([])
    ax3.set_yticks([])
    ax3.set_zticks([])

    # Sparse 3D structure in clean grayscale (crisp architectural silhouette)
    p_rel = pts_vis - origin
    ax3.scatter(p_rel[:, 0], p_rel[:, 2], -p_rel[:, 1], s=1.9, c=DARK, alpha=0.55, linewidths=0, rasterized=True)

    # Real camera frustums in single accent #2563EB
    cam_rel = []
    for im_obj in cam_objs:
        c, segs = _camera_frustum_segments(im_obj, scale=frustum_scale)
        c_r = c - origin
        cam_rel.append(c_r)
        for a, b in segs:
            ar, br = a - origin, b - origin
            ax3.plot([ar[0], br[0]], [ar[2], br[2]], [-ar[1], -br[1]], color=ACCENT, lw=0.75, alpha=0.88)
    cam_rel_arr = np.asarray(cam_rel)
    ax3.scatter(cam_rel_arr[:, 0], cam_rel_arr[:, 2], -cam_rel_arr[:, 1], s=14, c=ACCENT, edgecolors=BG, lw=0.3, zorder=5)

    # Center & frame tightly on the main 3D cloud + camera arc (robust to 1 distant camera)
    cam_med = np.median(cam_rel_arr, axis=0)
    cam_dists = np.linalg.norm(cam_rel_arr - cam_med, axis=1)
    core_cams = cam_rel_arr[cam_dists <= np.percentile(cam_dists, 92)]
    core_xyz = np.vstack([p_rel, core_cams])
    cx = 0.5 * (np.percentile(core_xyz[:, 0], 2) + np.percentile(core_xyz[:, 0], 98))
    cy = 0.5 * (np.percentile(core_xyz[:, 2], 2) + np.percentile(core_xyz[:, 2], 98))
    cz = 0.5 * (np.percentile(-core_xyz[:, 1], 2) + np.percentile(-core_xyz[:, 1], 98))
    half_x = 0.58 * (np.percentile(core_xyz[:, 0], 98) - np.percentile(core_xyz[:, 0], 2))
    half_y = 0.58 * (np.percentile(core_xyz[:, 2], 98) - np.percentile(core_xyz[:, 2], 2))
    half_z = 0.62 * (np.percentile(-core_xyz[:, 1], 98) - np.percentile(-core_xyz[:, 1], 2))
    half = max(half_x, half_y, half_z)
    ax3.set_xlim(cx - half, cx + half)
    ax3.set_ylim(cy - half, cy + half)
    ax3.set_zlim(cz - half * 0.78, cz + half * 0.78)
    ax3.view_init(elev=18, azim=-62)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"saved {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imc-root", type=Path, default=Path(os.environ.get("IMC_DATA_ROOT", str(REPO / "data"))))
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "assets" / "hero_pipeline.png")
    args = ap.parse_args()
    build_hero(args.imc_root, args.model_dir, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
