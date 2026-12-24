"""Render 3D camera-frustum & point-cloud proof of E19/E22 GT-free rotational fold repair.

Compares ``amy_gardens`` and ``church`` BEFORE (folded E09 Clean BA model 0, red = folded
half, blue = dominant half) vs. AFTER (GT-free E19/E22 repair) in 3D world space using
the real pycolmap sparse reconstructions on disk.

Outputs:
  - ``docs/report/figures/fig_fold_3d_proof.png``
  - ``docs/report/figures/fig_fold_3d_proof.pdf``
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap

REPO = Path(__file__).resolve().parents[2]
FIG_DIR = REPO / "docs" / "report" / "figures"


def _load_model_geometry(model_dir: Path, max_pts: int = 3500) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    rec = pycolmap.Reconstruction(str(model_dir))
    centers, dirs, names = [], [], []
    for img in rec.images.values():
        cfw = img.cam_from_world()
        R = cfw.rotation.matrix()
        t = cfw.translation
        C = -R.T @ t
        # Optical axis (+Z in camera frame -> world frame)
        d = R.T @ np.array([0.0, 0.0, 1.0])
        centers.append(C)
        dirs.append(d)
        names.append(img.name)
    C_arr = np.asarray(centers, dtype=np.float64) if centers else np.zeros((0, 3))
    D_arr = np.asarray(dirs, dtype=np.float64) if dirs else np.zeros((0, 3))

    pts = np.asarray([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    if len(pts) > 0:
        # Robust percentile crop to remove outlier points far from camera rig
        med = np.median(C_arr, axis=0) if len(C_arr) else np.median(pts, axis=0)
        dist = np.linalg.norm(pts - med, axis=1)
        lim = np.percentile(dist, 92) * 1.4 + 1e-6
        pts = pts[dist <= lim]
        if len(pts) > max_pts:
            rng = np.random.default_rng(42)
            pts = pts[rng.choice(len(pts), size=max_pts, replace=False)]
    return C_arr, D_arr, names, pts


def _plot_3d_panel(
    ax: Any,
    C: np.ndarray,
    D: np.ndarray,
    names: list[str],
    pts: np.ndarray,
    folded_set: set[str],
    title: str,
    subtitle: str,
    elev: float = 24,
    azim: float = -55,
) -> None:
    if len(pts):
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1.0, c="#94a3b8", alpha=0.35, linewidths=0)

    if len(C):
        span = max(float(np.ptp(C[:, 0])), float(np.ptp(C[:, 1])), float(np.ptp(C[:, 2])), 1.0)
        arrow_len = 0.14 * span
        is_fold = np.array([n in folded_set for n in names], dtype=bool)
        for mask, col, lbl in [(~is_fold, "#1d4ed8", "Dominant half"), (is_fold, "#dc2626", "Folded half (~180°)")]:
            if np.any(mask):
                Cs = C[mask]
                Ds = D[mask]
                ax.scatter(Cs[:, 0], Cs[:, 1], Cs[:, 2], s=26, c=col, alpha=0.92, edgecolors="white", linewidths=0.4, label=lbl)
                ax.quiver(
                    Cs[:, 0], Cs[:, 1], Cs[:, 2],
                    Ds[:, 0] * arrow_len, Ds[:, 1] * arrow_len, Ds[:, 2] * arrow_len,
                    color=col, alpha=0.75, linewidth=0.9, arrow_length_ratio=0.28,
                )
        # Equal-aspect box around cameras
        mid = np.median(C, axis=0)
        rad = max(float(np.percentile(np.linalg.norm(C - mid, axis=1), 95)) * 1.25, 0.5)
        ax.set_xlim(mid[0] - rad, mid[0] + rad)
        ax.set_ylim(mid[1] - rad, mid[1] + rad)
        ax.set_zlim(mid[2] - rad, mid[2] + rad)

    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)
    ax.text2D(0.5, 0.02, subtitle, transform=ax.transAxes, ha="center", va="bottom",
              fontsize=8.5, color="#334155",
              bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.9))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(False)
    if len(folded_set) > 0:
        ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.88)


def main() -> None:
    from spatial_imc.config import get_settings
    settings = get_settings()
    e09_root = settings.resolved_e09_root()
    repair_root = settings.resolved_fold_repair_root()
    fold_audit = json.loads((REPO / "benchmarks/routing_study/fold_audit.json").read_text(encoding="utf-8"))
    e22 = json.loads((REPO / "benchmarks/routing_study/e22_fold_guarded_imc25.json").read_text(encoding="utf-8"))

    amy_folded = set(fold_audit["per_dataset"]["amy_gardens"]["folded_images"])
    ch_folded = set(fold_audit["per_dataset"]["imc2023_theather_imc2024_church"]["folded_images"])

    panels = [
        (
            e09_root / "amy_gardens" / "clean_ba" / "models" / "0",
            amy_folded,
            "amy_gardens — Before (E09 Clean BA m0)",
            f"42 views | 19/42 folded (~178°) | IMC25 {e22['per_dataset']['amy_gardens']['v2_clean_ba_imc25']:.2f}",
            26, -45,
        ),
        (
            repair_root / "amy_gardens" / "blacklist_k1" / "models" / "0",
            set(),
            "amy_gardens — After GT-free repair (K=1)",
            f"32 views | 0 folded (med 0.70°, 100% <5°) | IMC25 {e22['per_dataset']['amy_gardens']['v2_fold_guarded_imc25']:.2f} (+4.21)",
            26, -45,
        ),
        (
            e09_root / "imc2023_theather_imc2024_church" / "clean_ba" / "models" / "0",
            ch_folded,
            "church — Before (E09 Clean BA m0)",
            f"47 views | 20/47 folded (~178°) | IMC25 {e22['per_dataset']['imc2023_theather_imc2024_church']['v2_clean_ba_imc25']:.2f}",
            22, -60,
        ),
        (
            repair_root / "imc2023_theather_imc2024_church" / "split_noref_half_g_25" / "models" / "0",
            set(),
            "church — After GT-free split (half_g)",
            f"25 views | 0 folded (med 0.64°, 100% <5°) | Full blacklist IMC25 {e22['per_dataset']['imc2023_theather_imc2024_church']['v2_fold_guarded_imc25']:.2f} (+7.33)",
            22, -60,
        ),
    ]

    fig = plt.figure(figsize=(11.6, 8.6), dpi=180, facecolor="white")
    for idx, (mdir, fset, title, sub, elev, azim) in enumerate(panels, start=1):
        ax = fig.add_subplot(2, 2, idx, projection="3d")
        C, D, names, pts = _load_model_geometry(mdir)
        _plot_3d_panel(ax, C, D, names, pts, fset, title, sub, elev=elev, azim=azim)

    fig.suptitle(
        "GT-Free 180° Rotational Fold Detection & Repair — 3D Camera Frustums & Sparse Structure (E19 / E22)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"fig_fold_3d_proof.{ext}"
        fig.savefig(out, dpi=180)
        print("wrote", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
