"""Generate a 100% real-data hero banner for README and docs/index.html (zero AI illustration).

Composites three genuine pipeline outputs side by side on a clean white gallery canvas:
  1. Real unordered multi-scene input photos (ETH3D 4-Scene Mix: 99 shuffled images + OOD distractors)
  2. Real pycolmap 3D camera frustums showing 180-deg fold detection & repair (amy_gardens Before -> After)
  3. Real downstream gsplat 1.5.3 novel-view renders on unseen ETH3D Kicker (20.25 dB) & IMC25 Heritage Wall (21.99 dB)

Outputs: ``docs/assets/fig_real_hero_v46.png``
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import pycolmap

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "docs" / "assets"


def _fit_tile(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(ImageOps.fit(im.convert("RGB"), size, method=Image.Resampling.LANCZOS))


def _mosaic(paths: list[Path], cols: int, rows: int, cell: tuple[int, int], pad: int = 4) -> np.ndarray:
    w, h = cell
    canvas = np.full((rows * h + (rows + 1) * pad, cols * w + (cols + 1) * pad, 3), 246, dtype=np.uint8)
    for idx, p in enumerate(paths[: cols * rows]):
        r, c = divmod(idx, cols)
        y0 = pad + r * (h + pad)
        x0 = pad + c * (w + pad)
        canvas[y0 : y0 + h, x0 : x0 + w] = _fit_tile(p, cell)
    return canvas


def _load_frustums(model_dir: Path, max_pts: int = 3000):
    rec = pycolmap.Reconstruction(str(model_dir))
    C, D, names = [], [], []
    for img in rec.images.values():
        cfw = img.cam_from_world()
        R = cfw.rotation.matrix()
        t = cfw.translation
        C.append(-R.T @ t)
        D.append(R.T @ np.array([0.0, 0.0, 1.0]))
        names.append(img.name)
    C_arr = np.asarray(C, dtype=np.float64)
    D_arr = np.asarray(D, dtype=np.float64)
    pts = np.asarray([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    med = np.median(C_arr, axis=0)
    dist = np.linalg.norm(pts - med, axis=1)
    pts = pts[dist <= np.percentile(dist, 92) * 1.35 + 1e-6]
    if len(pts) > max_pts:
        pts = pts[np.random.default_rng(42).choice(len(pts), size=max_pts, replace=False)]
    return C_arr, D_arr, names, pts


def main() -> None:
    fold_audit = json.loads((REPO / "benchmarks/routing_study/fold_audit.json").read_text(encoding="utf-8"))
    amy_folded = set(fold_audit["per_dataset"]["amy_gardens"]["folded_images"])

    fig = plt.figure(figsize=(14.4, 4.9), dpi=175, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 1.05], wspace=0.14)

    from spatial_imc.config import get_settings

    settings = get_settings()
    e09_root = settings.resolved_e09_root()
    repair_root = settings.resolved_fold_repair_root()

    # Panel 1: Real shuffled ETH3D input mosaic
    ax0 = fig.add_subplot(gs[0, 0])
    eth_dir = settings.resolved_e21_root() / "runs" / "eth3d_indoor_outdoor_4scene" / "dump" / "images"
    imgs = sorted(eth_dir.glob("*.jpg"))
    step = max(1, len(imgs) // 12)
    ax0.imshow(_mosaic(imgs[::step][:12], cols=4, rows=3, cell=(120, 86)))
    ax0.axis("off")
    ax0.set_title("1. Real Unordered Multi-Scene Input\n99 shuffled ETH3D photos + 12 OOD distractors", fontsize=9.8, fontweight="bold", pad=8)

    # Panel 2: Real 3D pycolmap fold detection & repair (Before top-left / After bottom-right split)
    sub_gs = gs[0, 1].subgridspec(1, 2, wspace=0.04)
    for si, (mdir, fset, sub_t) in enumerate([
        (e09_root / "amy_gardens" / "clean_ba" / "models" / "0", amy_folded, "Folded m0 (19/42 ~178°)"),
        (repair_root / "amy_gardens" / "blacklist_k1" / "models" / "0", set(), "Repaired (0 folded, +4.21)"),
    ]):
        ax = fig.add_subplot(sub_gs[0, si], projection="3d")
        C, D, names, pts = _load_frustums(mdir)
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.9, c="#94a3b8", alpha=0.35, linewidths=0)
        span = max(float(np.ptp(C[:, 0])), float(np.ptp(C[:, 1])), float(np.ptp(C[:, 2])), 1.0)
        alen = 0.15 * span
        is_f = np.array([n in fset for n in names], dtype=bool)
        for mask, col in [(~is_f, "#1d4ed8"), (is_f, "#dc2626")]:
            if np.any(mask):
                ax.scatter(C[mask, 0], C[mask, 1], C[mask, 2], s=18, c=col, edgecolors="white", linewidths=0.3)
                ax.quiver(C[mask, 0], C[mask, 1], C[mask, 2], D[mask, 0] * alen, D[mask, 1] * alen, D[mask, 2] * alen, color=col, alpha=0.8, linewidth=0.85)
        mid = np.median(C, axis=0)
        rad = max(float(np.percentile(np.linalg.norm(C - mid, axis=1), 95)) * 1.25, 0.5)
        ax.set_xlim(mid[0] - rad, mid[0] + rad)
        ax.set_ylim(mid[1] - rad, mid[1] + rad)
        ax.set_zlim(mid[2] - rad, mid[2] + rad)
        ax.view_init(elev=25, azim=-48)
        ax.set_title(sub_t, fontsize=8.4, fontweight="bold", color="#dc2626" if fset else "#059669", pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.grid(False)
    fig.text(0.505, 0.945, "2. Real 3D Camera Frustums: GT-Free Fold Guard", ha="center", fontsize=9.8, fontweight="bold")

    # Panel 3: Real downstream 3DGS renders (unseen ETH3D Kicker + IMC25 Heritage Wall)
    sub_gs3 = gs[0, 2].subgridspec(2, 1, hspace=0.22)
    for ri, (p_rel, lbl) in enumerate([
        ("slider_kicker_render.png", "Unseen ETH3D Kicker — 3DGS 20.25 dB (LPIPS 0.316)"),
        ("slider_heritage_wall_render.png", "IMC25 Heritage Wall — 3DGS 21.99 dB (LPIPS 0.190)"),
    ]):
        ax = fig.add_subplot(sub_gs3[ri, 0])
        ax.imshow(np.asarray(Image.open(ASSETS / p_rel).convert("RGB")))
        ax.axis("off")
        ax.set_title(lbl, fontsize=8.2, fontweight="bold", color="#111318", pad=3)
    fig.text(0.835, 0.945, "3. Real End-to-End 3DGS Outputs", ha="center", fontsize=9.8, fontweight="bold")

    out = ASSETS / "fig_real_hero_v46.png"
    fig.savefig(out, dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
