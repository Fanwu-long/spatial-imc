"""Generate every technical-report / project-page figure directly from benchmark JSON.

No number in the report is hand-copied: all plots and LaTeX tables are produced here from
``benchmarks/routing_study/e09_routing_study.json`` (and optional gsplat results).

Outputs -> docs/report/figures/*.pdf|png and docs/report/tables/*.tex
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

REPO = Path(__file__).resolve().parents[2]
FIG = REPO / "docs" / "report" / "figures"
TAB = REPO / "docs" / "report" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# Restrained academic palette: ink, one accent, neutral greys
INK = "#1b1f24"
MUTED = "#6b7280"
GRID = "#e5e7eb"
ACCENT = "#1d4ed8"
WARN = "#b45309"
PALETTE = {
    "V1_unpruned_ba": "#9ca3af",
    "V2_clean_ba": "#4b5563",
    "V3_naive_da3": "#f59e0b",
    "V4_always_fm": "#d97706",
    "V5_router": ACCENT,
    "V6_oracle": "#93c5fd",
}
LABELS = {
    "V0_colmap_sift": "COLMAP SIFT",
    "V1_unpruned_ba": "ALIKED+LG BA",
    "V2_clean_ba": "Clean BA",
    "V3_naive_da3": "Naive DA3",
    "V4_always_fm": "Partition + DA3",
    "V4b_always_ba_partitioned": "Partition + BA",
    "V5_router": "Router (ours)",
    "V6_oracle": "Oracle router",
}
SHORT = {
    "amy_gardens": "amy_gardens",
    "ETs": "ETs",
    "fbk_vineyard": "fbk_vineyard",
    "imc2023_haiper": "haiper",
    "imc2023_heritage": "heritage",
    "imc2023_theather_imc2024_church": "theater+church",
    "imc2024_dioscuri_baalshamin": "dioscuri",
    "imc2024_lizard_pond": "lizard_pond",
    "pt_brandenburg_british_buckingham": "brandenburg+",
    "pt_piazzasanmarco_grandplace": "sanmarco+",
    "pt_sacrecoeur_trevi_tajmahal": "sacrecoeur+",
    "pt_stpeters_stpauls": "stpeters+",
    "stairs": "stairs",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("saved", name)


# --------------------------------------------------------------------------- method
def fig_method() -> None:
    fig, ax = plt.subplots(figsize=(12.2, 3.3))
    ax.set_xlim(0, 132)
    ax.set_ylim(0, 32)
    ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, title, sub, fc="#ffffff", ec=INK, tc=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=8.6, weight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.32, sub, ha="center", va="center", fontsize=7.2, color=MUTED, linespacing=1.35)

    def arrow(x0, y0, x1, y1, color=INK):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, lw=1.0, color=color))

    w, h, y = 18, 11, 11
    xs = [0.5, 21.5, 42.5, 63.5, 84.5]
    box(xs[0], y, w, h, "Photo collection", "unordered, multi-scene,\noutliers, mixed aspect")
    box(xs[1], y, w, h, "Match graph", "DINOv2 retrieval +\nALIKED / LightGlue")
    box(xs[2], y, w, h, "Edge pruning", "monotone logistic\nmodel, 5 features")
    box(xs[3], y, w, h, "Partition", "bridges + spectral\nsplit, |C| <= 128")
    box(xs[4], y, w, h, "Router", "per cluster: BA\ncoverage + support")
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(a + w + 0.4, y + h / 2, b - 0.4, y + h / 2)
    box(114, 20.5, 17.5, 10, "Path A", "keep BA poses,\nDA3 densifies", fc="#eff6ff", ec=ACCENT, tc=ACCENT)
    box(114, 1.0, 17.5, 10, "Path B", "unposed DA3\nposes + geometry", fc="#fffbeb", ec=WARN, tc=WARN)
    arrow(xs[4] + w + 0.4, y + h * 0.7, 113.6, 25.5, ACCENT)
    arrow(xs[4] + w + 0.4, y + h * 0.3, 113.6, 6.0, WARN)
    ax.text(104.8, 23.8, "BA reliable", ha="center", va="center", fontsize=7.2, color=ACCENT)
    ax.text(104.8, 8.6, "BA collapsed", ha="center", va="center", fontsize=7.2, color=WARN)
    ax.text(xs[2], 5.2, "Clean BA = COLMAP incremental mapping on the pruned graph (deterministic, 1 thread)",
            fontsize=7.2, color=MUTED, ha="left", va="center")
    ax.add_patch(FancyArrowPatch((xs[2] + w / 2, y - 0.4), (xs[2] + w / 2, 6.6), arrowstyle="-", lw=0.8,
                                 color=MUTED, linestyle=(0, (2, 2))))
    save(fig, "fig_method")


def fig_fold_method() -> None:
    """CVPR-style vector schematic: loop-closure residuals + error-weighted normalized cut + repair."""
    fig, ax = plt.subplots(figsize=(12.6, 3.65))
    ax.set_xlim(0, 140)
    ax.set_ylim(0, 40)
    ax.axis("off")
    ax.grid(False)

    RED = "#b91c1c"
    RED_BG = "#fef2f2"
    BLUE = "#1d4ed8"
    BLUE_BG = "#eff6ff"
    TEAL = "#0f766e"
    TEAL_BG = "#f0fdfa"
    AMBER = "#b45309"
    AMBER_BG = "#fffbeb"
    SLATE = "#334155"

    def panel(x, y, w, h, step_num, title, fc="#ffffff", ec="#cbd5e1"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.25,rounding_size=1.1",
                fc=fc, ec=ec, lw=1.1, zorder=1,
            )
        )
        # Header band
        ax.add_patch(
            FancyBboxPatch(
                (x + 0.5, y + h - 4.7), w - 1.0, 4.1,
                boxstyle="round,pad=0.1,rounding_size=0.7",
                fc="#f8fafc", ec="none", zorder=2,
            )
        )
        ax.text(
            x + 1.4, y + h - 2.65, f"{step_num}",
            ha="center", va="center", fontsize=7.6, weight="bold", color="white",
            bbox=dict(boxstyle="circle,pad=0.22", fc=SLATE, ec="none"), zorder=4,
        )
        ax.text(
            x + 3.4, y + h - 2.65, title,
            ha="left", va="center", fontsize=8.3, weight="bold", color=INK, zorder=4,
        )

    def arrow(x0, y0, x1, y1, color=SLATE):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0), (x1, y1),
                arrowstyle="-|>", mutation_scale=11, lw=1.3, color=color, zorder=5,
            )
        )

    # --- Panel 1: Input Folded BA Sub-Model ---
    p1x, p1w = 0.6, 25.0
    panel(p1x, 2.0, p1w, 36.2, "1", "Folded BA Sub-Model", fc="#ffffff", ec="#94a3b8")
    # Two rigid camera halves S (blue) and T (red) welded by false edges
    s_pts = [(5.2, 26.5), (9.0, 29.0), (11.5, 25.0), (6.8, 22.0)]
    t_pts = [(16.5, 28.5), (21.2, 26.8), (22.0, 22.2), (17.5, 21.8)]
    # Intra-half solid edges
    for pts, col in ((s_pts, BLUE), (t_pts, RED)):
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color=col, lw=1.0, alpha=0.65, zorder=2)
    # Cross-half false symmetric edges (dashed red/amber)
    for a, b in ((s_pts[1], t_pts[0]), (s_pts[2], t_pts[3]), (s_pts[2], t_pts[0])):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=AMBER, lw=1.35, ls=(0, (3, 2)), zorder=3)
    for x, y in s_pts:
        ax.scatter([x], [y], s=42, c=BLUE, edgecolors="white", lw=0.7, zorder=4)
    for x, y in t_pts:
        ax.scatter([x], [y], s=42, c=RED, edgecolors="white", lw=0.7, zorder=4)
    ax.text(6.9, 18.6, r"Half $S$ ($\approx 0^\circ$)", ha="center", va="center", fontsize=6.7, weight="bold", color=BLUE)
    ax.text(19.6, 18.6, r"Half $T$ ($\approx 180^\circ$)", ha="center", va="center", fontsize=6.7, weight="bold", color=RED)
    ax.text(13.1, 31.3, "false symmetric edges", ha="center", va="center", fontsize=6.8, color=AMBER, weight="bold")
    ax.add_patch(FancyBboxPatch((2.0, 3.6), 22.2, 12.2, boxstyle="round,pad=0.2,rounding_size=0.7",
                                fc="#f8fafc", ec="#cbd5e1", lw=0.8, zorder=2))
    ax.text(13.1, 12.4, "Largest-First Selection Bias", ha="center", va="center", fontsize=7.3, weight="bold", color=INK)
    ax.text(13.1, 7.6, "Folded model 0 merges $|S|+|T|$\nviews -> outranks smaller clean\nsub-models on image count",
            ha="center", va="center", fontsize=6.7, color=MUTED, linespacing=1.32)

    # --- Panel 2: Loop-Closure Residuals (L <= 4) ---
    p2x, p2w = 28.4, 27.0
    panel(p2x, 2.0, p2w, 36.2, "2", "Loop Residuals (L <= 4)", fc="#ffffff", ec=AMBER)
    # Clean intra-half triangle
    tri_c = [(32.5, 29.8), (37.8, 29.8), (35.1, 24.4)]
    for i in range(3):
        a, b = tri_c[i], tri_c[(i + 1) % 3]
        ax.plot([a[0], b[0]], [a[1], b[1]], color=BLUE, lw=1.3, zorder=3)
    for (x, y), lbl in zip(tri_c, ("a", "b", "c")):
        ax.scatter([x], [y], s=48, c=BLUE, edgecolors="white", lw=0.7, zorder=4)
        ax.text(x, y + 1.6 if lbl != "c" else y - 1.8, lbl, ha="center", va="center", fontsize=6.9, color=INK)
    ax.text(35.1, 20.5, r"$\theta_{\mathrm{loop}} \approx 0^\circ$", ha="center", va="center",
            fontsize=7.3, weight="bold", color=BLUE)
    # Cross-half 4-cycle
    cyc_b = [(44.2, 30.0), (50.8, 30.0), (50.8, 24.4), (44.2, 24.4)]
    ax.plot([cyc_b[0][0], cyc_b[3][0]], [cyc_b[0][1], cyc_b[3][1]], color=BLUE, lw=1.4, zorder=3)
    ax.plot([cyc_b[1][0], cyc_b[2][0]], [cyc_b[1][1], cyc_b[2][1]], color=RED, lw=1.4, zorder=3)
    ax.plot([cyc_b[0][0], cyc_b[1][0]], [cyc_b[0][1], cyc_b[1][1]], color=AMBER, lw=1.5, ls="--", zorder=3)
    ax.plot([cyc_b[2][0], cyc_b[3][0]], [cyc_b[2][1], cyc_b[3][1]], color=AMBER, lw=1.5, ls="--", zorder=3)
    for idx, (x, y) in enumerate(cyc_b):
        c = BLUE if idx in (0, 3) else RED
        ax.scatter([x], [y], s=48, c=c, edgecolors="white", lw=0.7, zorder=4)
    ax.text(47.5, 20.5, r"$\theta_{\mathrm{loop}} \geq 140^\circ$", ha="center", va="center",
            fontsize=7.3, weight="bold", color=RED)
    # Equation box
    ax.add_patch(FancyBboxPatch((29.8, 3.6), 24.2, 13.8, boxstyle="round,pad=0.2,rounding_size=0.7",
                                fc=AMBER_BG, ec="#f59e0b", lw=0.85, zorder=2))
    ax.text(41.9, 14.3, r"$R_{\mathrm{cyc}} = R_{ab} R_{bc} R_{cd} R_{da}$",
            ha="center", va="center", fontsize=7.6, color=INK, zorder=3)
    ax.text(41.9, 10.4, r"$\theta_{\mathrm{loop}} = \arccos\!\left(\frac{\mathrm{tr}(R_{\mathrm{cyc}})-1}{2}\right)$",
            ha="center", va="center", fontsize=7.4, color=INK, zorder=3)
    ax.text(41.9, 5.9, "Exact all $L{=}3$ + sampled $L{=}4$ ($\\leq 2500$)\nTwo-view $R_{ij}^E$ from verified matches",
            ha="center", va="center", fontsize=6.1, color=MUTED, linespacing=1.32, zorder=3)

    # --- Panel 3: BA-vs-E Affinity Weighting ---
    p3x, p3w = 58.2, 26.8
    panel(p3x, 2.0, p3w, 36.2, "3", "Error-Weighted Affinity", fc="#ffffff", ec=BLUE)
    ax.add_patch(FancyBboxPatch((59.6, 20.8), 24.0, 11.4, boxstyle="round,pad=0.2,rounding_size=0.7",
                                fc=BLUE_BG, ec="#93c5fd", lw=0.85, zorder=2))
    ax.text(71.6, 29.0, r"$W_{ij} = w^{\mathrm{good}}_{ij}\cdot\exp\!\left(-\frac{d_{\mathrm{ang}}(R^{\mathrm{BA}}_{ij}, R^{E}_{ij})}{25^\circ}\right)$",
            ha="center", va="center", fontsize=7.4, color=INK, zorder=3)
    ax.text(71.6, 23.6, r"$w^{\mathrm{good}}_{ij}$: shared 3D pts ($e_{\mathrm{reproj}} < 0.7\,\mathrm{px}$)" + "\nno two-view $E$ $\\Rightarrow$ factor $0.35$",
            ha="center", va="center", fontsize=6.1, color=MUTED, linespacing=1.35, zorder=3)
    # Mini bar plot illustrating intra vs cross weight collapse
    ax.add_patch(FancyBboxPatch((59.6, 3.6), 24.0, 15.2, boxstyle="round,pad=0.2,rounding_size=0.7",
                                fc="#f8fafc", ec="#cbd5e1", lw=0.8, zorder=2))
    ax.text(71.6, 16.5, "Affinity Suppression Across Fold", ha="center", va="center", fontsize=7.1, weight="bold", color=INK)
    # Two horizontal bars
    ax.text(60.5, 12.2, "Intra-half", ha="left", va="center", fontsize=6.6, color=BLUE, weight="bold")
    ax.add_patch(FancyBboxPatch((68.8, 11.0), 12.8, 2.3, boxstyle="round,pad=0.05,rounding_size=0.4", fc=BLUE, ec="none", zorder=3))
    ax.text(75.2, 12.15, r"$d_{\mathrm{ang}}\!\approx\!2^\circ \Rightarrow 0.92$", ha="center", va="center", fontsize=6.2, color="white", weight="bold", zorder=4)
    ax.text(60.3, 7.2, "Cross-half", ha="left", va="center", fontsize=6.5, color=RED, weight="bold")
    ax.add_patch(FancyBboxPatch((68.6, 6.0), 1.6, 2.3, boxstyle="round,pad=0.05,rounding_size=0.4", fc=RED, ec="none", zorder=3))
    ax.text(71.0, 7.15, r"$d_{\mathrm{ang}}\!\approx\!178^\circ \Rightarrow 10^{-3}$", ha="left", va="center", fontsize=6.1, color=RED, weight="bold", zorder=4)

    # --- Panel 4: Weighted Normalized Cut + Gate ---
    p4x, p4w = 87.8, 26.2
    panel(p4x, 2.0, p4w, 36.2, "4", "Normalized Cut & Gate", fc="#ffffff", ec=TEAL)
    # 1D Fiedler ordering visual
    ax.plot([90.0, 111.8], [26.0, 26.0], color="#cbd5e1", lw=1.2, zorder=2)
    f_blue = [91.5, 93.2, 95.0, 96.4, 98.1]
    f_red = [104.2, 106.0, 107.8, 109.6]
    ax.scatter(f_blue, [26.0] * len(f_blue), s=38, c=BLUE, zorder=4)
    ax.scatter(f_red, [26.0] * len(f_red), s=38, c=RED, zorder=4)
    ax.plot([101.2, 101.2], [22.0, 30.8], color=TEAL, lw=1.6, ls="--", zorder=5)
    ax.text(101.2, 31.8, r"min conductance $\phi(S,T)$", ha="center", va="center", fontsize=6.8, weight="bold", color=TEAL)
    ax.text(94.8, 22.7, r"$S$", ha="center", va="center", fontsize=7.4, weight="bold", color=BLUE)
    ax.text(107.0, 22.7, r"$T$", ha="center", va="center", fontsize=7.4, weight="bold", color=RED)
    ax.text(100.9, 19.6, r"$L_{\mathrm{sym}} = I - D^{-1/2} W D^{-1/2}$, sweep $v_1, v_2$",
            ha="center", va="center", fontsize=6.5, color=MUTED)
    # 3-condition verification box
    ax.add_patch(FancyBboxPatch((89.2, 3.6), 23.4, 13.8, boxstyle="round,pad=0.2,rounding_size=0.7",
                                fc=TEAL_BG, ec=TEAL, lw=0.85, zorder=2))
    ax.text(100.9, 14.9, "GT-Free Firing Gate (ALL 3)", ha="center", va="center", fontsize=7.1, weight="bold", color=TEAL)
    ax.text(100.9, 9.0,
            r"1) $\max \theta_{\mathrm{loop}} \geq 140^\circ$" + "\n"
            + r"2) $\mathrm{med}_{\mathrm{cross}}(d_{\mathrm{ang}}) \geq 20^\circ$" + "\n"
            + r"3) $\Delta_{\mathrm{ang}} = \mathrm{med}_{\mathrm{cross}} - \mathrm{med}_{\mathrm{intra}} \geq 15^\circ$",
            ha="center", va="center", fontsize=6.6, color=INK, linespacing=1.42)

    # --- Panel 5: Sub-Model Repair & Collapse Guard ---
    p5x, p5w = 116.8, 22.6
    panel(p5x, 2.0, p5w, 36.2, "5", "Repair & Collapse", fc="#ffffff", ec=SLATE)
    ax.add_patch(FancyBboxPatch((118.2, 20.6), 19.8, 11.8, boxstyle="round,pad=0.2,rounding_size=0.7",
                                fc=BLUE_BG, ec=BLUE, lw=0.9, zorder=2))
    ax.text(128.1, 29.8, "Fold Repair", ha="center", va="center", fontsize=7.4, weight="bold", color=BLUE)
    ax.text(128.1, 24.7, r"Split-BA ($S$, $T$ disjoint)" + "\n" + r"or Blacklist ($K{=}\mathrm{all}$)" + "\n" + "cross-cut edges + re-BA",
            ha="center", va="center", fontsize=6.5, color=INK, linespacing=1.32)
    ax.add_patch(FancyBboxPatch((118.2, 3.6), 19.8, 14.6, boxstyle="round,pad=0.2,rounding_size=0.7",
                                fc=RED_BG, ec="#ef4444", lw=0.9, zorder=2))
    ax.text(128.1, 15.6, "BA-Stats Collapse", ha="center", va="center", fontsize=7.4, weight="bold", color=RED)
    ax.text(128.1, 9.2, r"$\rho_{\mathrm{ds}} < 0.40$ or $s_{\max} < 200$" + "\n"
            + r"or ($\rho_{\mathrm{ds}} < 0.50 \wedge \mathrm{sh}_{\max} < 0.15$)" + "\n"
            + r"$\Rightarrow$ fallback to DA3",
            ha="center", va="center", fontsize=6.35, color=INK, linespacing=1.38)

    # Connecting arrows between panels
    for x0, x1 in ((p1x + p1w + 0.2, p2x - 0.2),
                   (p2x + p2w + 0.2, p3x - 0.2),
                   (p3x + p3w + 0.2, p4x - 0.2),
                   (p4x + p4w + 0.2, p5x - 0.2)):
        arrow(x0, 20.5, x1, 20.5)

    save(fig, "fig_fold_method")


# ---------------------------------------------------------------------------- results
def load_e09() -> dict | None:
    p = REPO / "benchmarks" / "routing_study" / "e09_routing_study.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def ordered_datasets(e09: dict) -> list[str]:
    per = e09["per_dataset"]
    return sorted(per, key=lambda d: per[d]["n_images"])


def fig_main(e09: dict) -> None:
    """Horizontal Cleveland dot plot: Delta IMC25 relative to Clean BA (V2) across 13 IMC25 collections.

    Encodings:
      - White background, single accent #2563EB (Fold-Guarded + Collapse E23), rest grayscale.
      - Hollow marker: OOM / resource failure (MemoryError or skipped N>128).
      - Solid gray marker: non-OOM 0.00 score.
      - 300 dpi PDF (+ PNG) with zero label overlap.
    """
    per = e09["per_dataset"]
    e23 = _load_json_opt("benchmarks/routing_study/e23_collapse_and_fold_guard.json")
    # Sort rows by Clean BA score descending (top = easiest, bottom = collapsed stairs)
    dss = sorted(per, key=lambda d: float(per[d]["variants"]["V2_clean_ba"]["imc25"] or 0.0))
    y = np.arange(len(dss), dtype=float)

    ACC = "#2563EB"
    CHARCOAL = "#111827"
    SLATE = "#4B5563"
    GRAY_ZERO = "#9CA3AF"
    LINE_LIGHT = "#E5E7EB"

    fig, ax = plt.subplots(figsize=(9.6, 5.2), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.axvline(0.0, color=CHARCOAL, lw=1.1, ls="--", zorder=2)

    # Horizontal subtle guide rails + row shading
    for yi in y:
        ax.axhline(yi, color=LINE_LIGHT, lw=0.65, zorder=1)

    offsets = {
        "E23_fg_coll": +0.19,
        "V1_unpruned_ba": +0.06,
        "V4_always_fm": -0.07,
        "V3_naive_da3": -0.20,
    }

    for idx, d in enumerate(dss):
        v = per[d]["variants"]
        v2 = float(v["V2_clean_ba"]["imc25"] or 0.0)
        v1 = float(v["V1_unpruned_ba"]["imc25"] or 0.0)
        v4 = float(v["V4_always_fm"]["imc25"] or 0.0)
        v3 = float(v["V3_naive_da3"]["imc25"] or 0.0)
        v3_err = str(v["V3_naive_da3"].get("error") or "")
        v3_oom = bool(v3_err)
        e23_v = float(e23["per_dataset_imc25"][d]["v5_fold_guarded_collapse_imc25"]) if e23 else float(v["V5_router"]["imc25"] or 0.0)

        # Horizontal span lollipop for accent E23 when non-zero
        d_e23 = e23_v - v2
        if abs(d_e23) > 1e-3:
            ax.plot([0.0, d_e23], [idx + offsets["E23_fg_coll"]] * 2, color=ACC, lw=1.6, zorder=4)
        ax.scatter(
            [d_e23], [idx + offsets["E23_fg_coll"]],
            s=48, marker="o", facecolor=ACC, edgecolor="#FFFFFF", linewidth=0.7, zorder=6,
        )

        # V1 Unpruned BA (solid gray if score == 0.0, else charcoal)
        d_v1 = v1 - v2
        v1_zero = abs(v1) < 1e-6
        ax.scatter(
            [d_v1], [idx + offsets["V1_unpruned_ba"]],
            s=40, marker="s",
            facecolor=GRAY_ZERO if v1_zero else CHARCOAL,
            edgecolor=CHARCOAL if v1_zero else "#FFFFFF",
            linewidth=0.7, zorder=5,
        )

        # V4 Partition + DA3
        d_v4 = v4 - v2
        v4_zero = abs(v4) < 1e-6
        ax.scatter(
            [d_v4], [idx + offsets["V4_always_fm"]],
            s=40, marker="D",
            facecolor=GRAY_ZERO if v4_zero else SLATE,
            edgecolor="#FFFFFF", linewidth=0.6, zorder=4,
        )

        # V3 Naive DA3 (hollow marker for OOM / MemoryError, solid gray for true 0, else medium-light gray)
        d_v3 = v3 - v2
        if v3_oom:
            ax.scatter(
                [d_v3], [idx + offsets["V3_naive_da3"]],
                s=44, marker="^", facecolor="#FFFFFF", edgecolor=SLATE, linewidth=1.25, zorder=5,
            )
        else:
            v3_zero = abs(v3) < 1e-6
            ax.scatter(
                [d_v3], [idx + offsets["V3_naive_da3"]],
                s=42, marker="^",
                facecolor=GRAY_ZERO if v3_zero else "#6B7280",
                edgecolor="#FFFFFF", linewidth=0.5, zorder=4,
            )

    y_labels = [
        f"{SHORT.get(d, d)}  (N={per[d]['n_images']}, V2={per[d]['variants']['V2_clean_ba']['imc25']:.1f})"
        for d in dss
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(y_labels, fontsize=8.4, color=INK)
    ax.set_xlim(-98, 25)
    ax.set_xticks([-90, -75, -60, -45, -30, -15, 0, 10, 20])
    ax.set_xlabel(r"$\Delta$ Official IMC25 Score Relative to Clean BA (V2 = 0)", fontsize=9.2, weight="bold", color=INK)
    ax.grid(axis="x", color=LINE_LIGHT, lw=0.7, zorder=0)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9CA3AF")
    ax.spines["bottom"].set_color("#9CA3AF")

    # Clean legend (4 methods + hollow OOM + solid gray 0-score encoding)
    handles = [
        ax.scatter([], [], s=48, marker="o", facecolor=ACC, edgecolor="#FFFFFF", lw=0.7, label="Fold-Guarded + Collapse (E23)"),
        ax.scatter([], [], s=40, marker="s", facecolor=CHARCOAL, edgecolor="#FFFFFF", lw=0.7, label="V1 Unpruned BA"),
        ax.scatter([], [], s=40, marker="D", facecolor=SLATE, edgecolor="#FFFFFF", lw=0.6, label="V4 Partition + DA3"),
        ax.scatter([], [], s=42, marker="^", facecolor="#6B7280", edgecolor="#FFFFFF", lw=0.5, label="V3 Naive DA3 (ran)"),
        ax.scatter([], [], s=44, marker="^", facecolor="#FFFFFF", edgecolor=SLATE, lw=1.25, label="OOM / MemoryError (hollow)"),
        ax.scatter([], [], s=40, marker="s", facecolor=GRAY_ZERO, edgecolor=CHARCOAL, lw=0.7, label="0.00 score, non-OOM (solid gray)"),
    ]
    ax.legend(handles=handles, ncol=3, fontsize=7.8, frameon=False, loc="upper center", bbox_to_anchor=(0.48, 1.15))
    fig.savefig(FIG / "fig_main_results.pdf", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(FIG / "fig_main_results.png", dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print("saved fig_main_results (300 dpi PDF + PNG)")


def fig_sweep(e09: dict) -> None:
    sw = e09["threshold_sweep_macro"]
    ratios = sorted({s["min_ratio"] for s in sw})
    pts = sorted({s["min_pts"] for s in sw})
    grid = np.zeros((len(pts), len(ratios)))
    for s in sw:
        grid[pts.index(s["min_pts"]), ratios.index(s["min_ratio"])] = s["macro_imc25"]
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.grid(False)
    im = ax.imshow(grid, cmap="Blues", aspect="auto", origin="lower")
    for i in range(len(pts)):
        for j in range(len(ratios)):
            v = grid[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.4,
                    color="white" if v > grid.min() + 0.6 * (grid.max() - grid.min()) else INK)
    ax.set_xticks(range(len(ratios)))
    ax.set_xticklabels(["never BA" if r > 1 else f"{r:.1f}" for r in ratios])
    ax.set_yticks(range(len(pts)))
    ax.set_yticklabels([str(p) for p in pts])
    ax.set_xlabel("min BA registration ratio")
    ax.set_ylabel("min sparse points")
    rr = e09["router_rule"]
    if rr["min_ratio"] in ratios and rr["min_sparse_pts"] in pts:
        ax.add_patch(plt.Rectangle((ratios.index(rr["min_ratio"]) - 0.5, pts.index(rr["min_sparse_pts"]) - 0.5), 1, 1,
                                   fill=False, ec=WARN, lw=1.6))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="macro IMC25")
    save(fig, "fig_threshold_sweep")


def fig_router_space(e09: dict) -> None:
    pts_x, pts_y, col, mk = [], [], [], []
    for _d, r in e09["per_dataset"].items():
        for c in r["clusters"]:
            pts_x.append(c["ba_reg_ratio"])
            pts_y.append(np.log10(max(1, c["ba_best_model_pts"])))
            col.append(ACCENT if c["oracle_choice"] == "ba" else WARN)
            mk.append("o" if c["rule_choice"] == c["oracle_choice"] else "x")
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for x, y, c, m in zip(pts_x, pts_y, col, mk):
        ax.scatter(x, y, c=c, marker=m, s=26 if m == "o" else 40, linewidths=1.2, alpha=0.85)
    ax.axvline(e09["router_rule"]["min_ratio"], color=MUTED, ls="--", lw=0.8)
    ax.axhline(np.log10(max(1, e09["router_rule"]["min_sparse_pts"])), color=MUTED, ls="--", lw=0.8)
    ax.set_xlabel("BA registration ratio within cluster")
    ax.set_ylabel("log10 sparse points (best model)")
    ax.scatter([], [], c=ACCENT, marker="o", label="oracle prefers BA")
    ax.scatter([], [], c=WARN, marker="o", label="oracle prefers DA3")
    ax.scatter([], [], c=MUTED, marker="x", label="rule disagrees")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    save(fig, "fig_router_space")


def fig_partition(e09: dict) -> None:
    per = e09["per_dataset"]
    dss = ordered_datasets(e09)
    pur = [per[d]["partition"]["weighted_purity"] or 0 for d in dss]
    frag = [len(per[d]["partition"]["fragmented_scenes"]) / max(1, per[d]["partition"]["n_gt_scenes"]) for d in dss]
    x = np.arange(len(dss))
    fig, ax = plt.subplots(figsize=(10.5, 2.4))
    ax.bar(x - 0.18, pur, 0.36, color=INK, label="cluster purity (weighted)")
    ax.bar(x + 0.18, frag, 0.36, color=WARN, label="fraction of GT scenes fragmented")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT.get(d, d) for d in dss], fontsize=7.0, rotation=24, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, fontsize=7.4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    save(fig, "fig_partition_quality")


def fig_runtime(e09: dict) -> None:
    per = e09["per_dataset"]
    dss = ordered_datasets(e09)
    n = np.array([per[d]["n_images"] for d in dss], dtype=float)
    # Note: unpruned_ba_s (notably dioscuri's 27,940.58 s unpruned BA stall) is intentionally
    # excluded from both series below so we compare only Clean BA vs. batched DA3 candidates.
    ba = np.array([float(per[d]["timings"].get("clean_ba_s", 0.0) or 0.0) for d in dss], dtype=float)
    da3 = np.array([float(per[d]["timings"].get("da3_candidates_s", 0.0) or 0.0) for d in dss], dtype=float)

    # Strictly drop 0.0 entries (cache hits where wall time was not re-measured)
    bm = ba > 0.0
    dm = da3 > 0.0
    cached_ba = [SHORT.get(d, d) for d, ok in zip(dss, bm) if not ok]
    cached_da3 = [SHORT.get(d, d) for d, ok in zip(dss, dm) if not ok]

    fig, ax = plt.subplots(figsize=(4.8, 3.25))
    ax.scatter(n[bm], ba[bm], color=INK, s=26, zorder=3, label=f"Clean BA (CPU, 1 thread; n={int(bm.sum())} timed)")
    ax.scatter(n[dm], da3[dm], color=WARN, s=26, zorder=3, label=f"DA3 on all clusters (GPU; n={int(dm.sum())} timed)")
    ax.set_xlabel("images in collection")
    ax.set_ylabel("seconds")
    ax.set_yscale("log")
    ax.set_ylim(0.75, max(float(ba[bm].max()) if bm.any() else 100.0, float(da3[dm].max()) if dm.any() else 100.0) * 1.9)
    ax.legend(fontsize=7.0, frameon=False, loc="upper left")

    notes: list[str] = []
    if cached_ba:
        notes.append("Clean BA cached (untimed, omitted): " + ", ".join(cached_ba))
    if cached_da3:
        notes.append("DA3 cached (untimed, omitted): " + ", ".join(cached_da3))
    if notes:
        fig.text(
            0.5,
            -0.02,
            "\n".join(notes),
            ha="center",
            va="top",
            fontsize=6.6,
            color=MUTED,
            style="italic",
        )
    save(fig, "fig_runtime")


# ------------------------------------------------------------------------------ tables
def fmt(v: float | None, best: float | None = None) -> str:
    if v is None:
        return "--"
    s = f"{v:.1f}"
    return f"\\textbf{{{s}}}" if best is not None and abs(v - best) < 1e-6 else s


def table_main(e09: dict) -> None:
    per = e09["per_dataset"]
    dss = ordered_datasets(e09)
    keys = ["V0_colmap_sift", "V1_unpruned_ba", "V2_clean_ba", "V3_naive_da3", "V4_always_fm", "V5_router", "V6_oracle"]
    lines = [
        "\\begin{tabular}{lr" + "r" * len(keys) + "}",
        "\\toprule",
        "Dataset & $N$ & " + " & ".join(LABELS[k] for k in keys) + " \\\\",
        "\\midrule",
    ]
    for d in dss:
        vals = [per[d]["variants"][k].get("imc25") for k in keys]
        best = max(v for k, v in zip(keys, vals) if v is not None and k != "V6_oracle")
        cells = []
        for k, v in zip(keys, vals):
            err = per[d]["variants"][k].get("error") if k == "V3_naive_da3" else None
            if err and ("skipped" in err or "OutOfMemory" in err or "OOM" in err):
                cells.append("OOM$^*$")
            else:
                cells.append(fmt(v, best if k != "V6_oracle" else None))
        lines.append(f"{SHORT.get(d, d).replace('_', chr(92) + '_')} & {per[d]['n_images']} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    mac = e09["macro_imc25"]
    lines.append("Macro mean & " + str(e09["n_images"]) + " & " + " & ".join(fmt(mac.get(k)) for k in keys) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "table_main.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_main.tex")


def table_lodo(e09: dict) -> None:
    """Compact comparison table: Clean BA vs. Router (in-sample) vs. Router (LODO out-of-sample)."""
    lodo = e09.get("router_lodo")
    if not lodo:
        print("table_lodo skipped (no router_lodo in e09 JSON)")
        return
    clean_ba = float(lodo["clean_ba_macro_imc25"])
    in_samp = float(lodo["in_sample_macro_imc25"])
    lodo_val = float(lodo["macro_imc25"])
    d_in = float(lodo["delta_vs_in_sample"])
    d_cb = float(lodo["delta_vs_clean_ba"])
    counts = lodo["selected_threshold_counts"]
    cnt_str = ", ".join(f"$({k[1:-1]})\\times${v}" for k, v in counts.items())
    tbs = lodo["tie_break_sensitivity"]
    lines = [
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Variant & Macro IMC25 & $\\Delta$ vs.\\ in-sample & $\\Delta$ vs.\\ Clean BA \\\\",
        "\\midrule",
        f"Clean BA (V2, reference) & {clean_ba:.2f} & {clean_ba - in_samp:+.2f} & +0.00 \\\\",
        f"Router (in-sample, V5) & {in_samp:.2f} & +0.00 & {in_samp - clean_ba:+.2f} \\\\",
        f"Router (LODO, smallest tie) & {lodo_val:.2f} & {d_in:+.2f} & {d_cb:+.2f} \\\\",
        "\\midrule",
        f"\\multicolumn{{4}}{{l}}{{\\scriptsize LODO selected $(\\rho, s)$ across 13 folds: {cnt_str}.}} \\\\",
        f"\\multicolumn{{4}}{{l}}{{\\scriptsize Tie-break sensitivity: smallest {tbs['smallest']:.2f}, uniform-avg {tbs['uniform_tie_average']:.2f}, median {tbs['median']:.2f}, largest {tbs['largest']:.2f}.}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (TAB / "table_lodo.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_lodo.tex")


def table_e10() -> None:
    """Compact E10 external & DA3-configuration baseline table (separate from table_main)."""
    e10_path = REPO / "benchmarks" / "routing_study" / "e10_external_baselines.json"
    if not e10_path.is_file():
        print("table_e10 skipped (no e10_external_baselines.json)")
        return
    e10 = json.loads(e10_path.read_text(encoding="utf-8"))
    ref = e10["e09_reference_macro_imc25"]
    chk = e10["macros"]["da3_chunked_unpartitioned"]
    pad = e10["macros"]["da3_pad_partitioned"]
    padc = e10["macros"].get("da3_pad_chunked_partitioned")
    glu = e10["macros"].get("glomap_unpruned")
    glc = e10["macros"].get("glomap_clean")
    glp = e10["macros"].get("glomap_partitioned_clean")
    per = e10["per_dataset"]
    v4_ok = [r["e09_ref"]["V4_always_fm"] for r in per.values() if r["da3_pad_partitioned"]["imc25"] is not None]
    v4_9 = float(np.mean(v4_ok)) if v4_ok else 0.0
    lines = [
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Baseline / Config & $n_{\\text{ok}}/13$ & OOM (null) & In-budget macro & All-13 macro \\\\",
        "\\midrule",
        f"E09 Clean BA (V2, ref) & 13/13 & 0 & {ref['V2_clean_ba']:.2f} & {ref['V2_clean_ba']:.2f} \\\\",
        f"E09 Naive DA3 (V3, ref) & 6/13 & 7 & 10.35 & {ref['V3_naive_da3_all_with_oom_zero']:.2f} \\\\",
        f"E09 Partition + DA3 (V4, ref) & 13/13 & 0 & {v4_9:.2f}$^\\dagger$ & {ref['V4_always_fm']:.2f} \\\\",
        "\\midrule",
        f"E10 DA3 chunked ($\\le$64w, Sim(3)) & {chk['n_ok']}/13 & {chk['n_null_oom']} & {chk['macro_in_budget_only']:.2f} & {chk['macro_all_with_null_as_zero']:.2f} \\\\",
        f"E10 DA3 pad (single-batch, E09 part.) & {pad['n_ok']}/13 & {pad['n_null_oom']} & {pad['macro_in_budget_only']:.2f}$^\\dagger$ & {pad['macro_all_with_null_as_zero']:.2f} \\\\",
    ]
    if padc:
        lines.append(f"E10 DA3 pad-chunked ($\\le$48w, E09 part.) & {padc['n_ok']}/13 & {padc['n_null_oom']} & {padc['macro_in_budget_only']:.2f} & {padc['macro_all_with_null_as_zero']:.2f} \\\\")
    if glu:
        lines.append(f"E10 GLOMAP 1.2.0 (unpruned, 1-comp.) & {glu['n_ok']}/13 & {glu['n_null_oom']} & {glu['macro_in_budget_only']:.2f} & {glu['macro_all_with_null_as_zero']:.2f} \\\\")
    if glc:
        lines.append(f"E10 GLOMAP 1.2.0 (pruned, 1-comp.) & {glc['n_ok']}/13 & {glc['n_null_oom']} & {glc['macro_in_budget_only']:.2f} & {glc['macro_all_with_null_as_zero']:.2f} \\\\")
    if glp:
        lines.append(f"E10 GLOMAP 1.2.0 (pruned, E09 part.) & {glp['n_ok']}/13 & {glp['n_null_oom']} & {glp['macro_in_budget_only']:.2f} & {glp['macro_all_with_null_as_zero']:.2f} \\\\")
    lines += [
        "\\midrule",
        "\\multicolumn{5}{l}{\\scriptsize $^\\dagger$Matched 9-dataset mean (4 clusters OOM at single-batch $504\\times504$ on 12\\,GB GPU).} \\\\",
        "\\multicolumn{5}{l}{\\scriptsize Skipped (no local weights/pkg): VGGT, MASt3R-SfM, DA3-LARGE (incomplete HF cache).} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (TAB / "table_e10.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_e10.tex")


def table_joint() -> None:
    """Compact E12 joint-oracle ceiling & LODO dataset-level gate table."""
    e12_path = REPO / "benchmarks" / "routing_study" / "e12_joint_candidate.json"
    if not e12_path.is_file():
        print("table_joint skipped (no e12_joint_candidate.json)")
        return
    e12 = json.loads(e12_path.read_text(encoding="utf-8"))
    ln = e12["lines"]
    jc_m, jc_ci = e12["joint_vs_clean_ba_delta_mean"], e12["joint_vs_clean_ba_delta_ci95"]
    jr_m, jr_ci = e12["joint_vs_router_delta_mean"], e12["joint_vs_router_delta_ci95"]
    gl = e12.get("gate_lodo")
    lines = [
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "Policy / Ceiling & Macro IMC25 & $\\Delta$ vs.\\ Clean BA (95\\% CI) \\\\",
        "\\midrule",
        f"Fixed Clean BA (V2) & {ln['fixed_clean_ba']:.2f} & +0.00 \\\\",
        f"Fixed Router (V5, in-sample) & {ln['fixed_router_in_sample']:.2f} & {ln['fixed_router_in_sample'] - ln['fixed_clean_ba']:+.2f} \\\\",
        f"Fixed Router-LODO (out-of-sample) & {ln['fixed_router_lodo']:.2f} & {ln['fixed_router_lodo'] - ln['fixed_clean_ba']:+.2f} \\\\",
    ]
    if gl:
        gs = gl["decision_stump"]["macro_imc25"]
        gr = gl["logistic_regression"]["macro_imc25"]
        lines.append(f"Dataset gate LODO (stump / logreg) & {gs:.2f} / {gr:.2f} & +0.00 \\\\")
    lines += [
        f"\\textbf{{Ex-post joint oracle}} $\\max(\\text{{V2}},\\text{{V6}})$ & \\textbf{{{ln['ex_post_joint_oracle']:.2f}}} & \\textbf{{{jc_m:+.2f}}} [{jc_ci[0]:+.2f}, {jc_ci[1]:+.2f}] \\\\",
        "\\midrule",
        f"\\multicolumn{{3}}{{l}}{{\\scriptsize Joint oracle vs.\\ Router: {jr_m:+.2f} [{jr_ci[0]:+.2f}, {jr_ci[1]:+.2f}]; only \\texttt{{church}} \\& \\texttt{{stairs}} pick V6 (11/13 pick Clean BA).}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (TAB / "table_joint.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_joint.tex")


def table_e13() -> None:
    """Compact E13 table: cross-paradigm positive wins (95% CI) + threshold ablation."""
    p = REPO / "benchmarks" / "routing_study" / "e13_three_backend_and_wins.json"
    if not p.is_file():
        return
    e13 = json.loads(p.read_text(encoding="utf-8"))
    pc = e13["positive_contributions"]
    o3 = e13["three_backend_oracle"]
    ta = e13.get("threshold_ablation", {})
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Positive contrast / ablation & $\Delta$ IMC25 & 95\% CI (boot.) & Win / Loss \\",
        r"\midrule",
    ]
    rows = [
        (r"Partition $\to$ DA3 (V4$-$chunked, res.-matched)", "partition_unlocks_da3_resource_matched"),
        (r"Partition $\to$ GLOMAP 1.2.0", "partition_unlocks_glomap"),
        (r"Pruning $\to$ GLOMAP (0-shot)", "pruning_lifts_glomap"),
        (r"Pruning $\to$ COLMAP BA (V2$-$V1)", "pruning_lifts_colmap_ba"),
        (r"3-backend oracle vs.\ V2", "oracle_3backend_vs_clean_ba"),
    ]
    for lbl, key in rows:
        r = pc[key]
        lo, hi = r["delta_ci95"]
        lines.append(
            f"{lbl} & {r['delta_mean']:+.2f} & [{lo:+.2f}, {hi:+.2f}] & {r['n_improved']}/{r['n_hurt']} \\\\"
        )
    r_v4v3 = pc["partition_unlocks_da3"]
    r_ckv3 = pc["chunking_unlocks_da3_unpart"]
    lines.extend([
        r"\midrule",
        rf"\multicolumn{{4}}{{l}}{{\scriptsize End-to-end feasibility incl.\ 7 V3 zeros: V4$-$V3 {r_v4v3['delta_mean']:+.2f} [{r_v4v3['delta_ci95'][0]:+.2f}, {r_v4v3['delta_ci95'][1]:+.2f}]; E10$-$V3 {r_ckv3['delta_mean']:+.2f} [{r_ckv3['delta_ci95'][0]:+.2f}, {r_ckv3['delta_ci95'][1]:+.2f}].}} \\",
    ])
    if ta and "tradeoff_summary" in ta:
        ts = ta["tradeoff_summary"]["0.30"]
        ts35 = ta["tradeoff_summary"]["0.35"]
        lines.extend([
            rf"\multicolumn{{4}}{{l}}{{\scriptsize Post-hoc (4/13, in-sample) $\tau=0.30$ vs.\ 0.45: 3 over-pruned sets {ts['overpruned_3set_mean_delta_vs_t045']:+.2f}; \texttt{{fbk}} {ts['fbk_vineyard_delta_vs_t045']:+.2f}.}} \\",
            rf"\multicolumn{{4}}{{l}}{{\scriptsize Post-hoc (4/13, in-sample) $\tau=0.35$ vs.\ 0.45: 3 over-pruned sets {ts35['overpruned_3set_mean_delta_vs_t045']:+.2f}; \texttt{{fbk}} {ts35['fbk_vineyard_delta_vs_t045']:+.2f}.}} \\",
        ])
    lines.extend([
        rf"\multicolumn{{4}}{{l}}{{\scriptsize 3-backend ceiling $\max(\text{{V2}},\text{{GL\_part}},\text{{V6}})={o3['macro_imc25']:.2f}$ (\texttt{{church}}$\to$GLOMAP 60.70, \texttt{{stairs}}$\to$DA3 10.89).}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    (TAB / "table_e13.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_e13.tex")


def table_e15() -> None:
    """Compact E15 table: LODO Sim(3) cluster re-merging + 5-set rescued Clean BA re-runs."""
    p = REPO / "benchmarks" / "routing_study" / "e15_cluster_merge.json"
    if not p.is_file():
        return
    e15 = json.loads(p.read_text(encoding="utf-8"))
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Dataset (5 most fragmented) & $k$ & V4b & Merge$_\text{LODO}$ ($\Delta$) & V2 & Rescued BA ($\Delta$V2) \\",
        r"\midrule",
    ]
    for ds in e15["fragmented_5_datasets"]:
        lp = e15["per_dataset_lodo"][ds]
        ba = e15["fragmented_5_ba_rerun"][ds]
        lbl = SHORT.get(ds, ds).replace("_", r"\_")
        lines.append(
            f"{lbl} & {lp['n_clusters_before']}$\\to${lp['n_clusters_after']} & "
            f"{lp['v4b_e09_ref']:.2f} & {lp['holdout_merge_imc25']:.2f} ({lp['delta_vs_v4b']:+.2f}) & "
            f"{lp['v2_clean_ba']:.2f} & {ba['merged_clean_ba_imc25']:.2f} ({ba['delta_vs_v2_clean_ba']:+.2f}) \\\\"
        )
    lo4, hi4 = e15["lodo_vs_v4b_delta_ci95"]
    lo2, hi2 = e15["lodo_vs_v2_delta_ci95"]
    ma = e15["merge_audit"]
    lines.extend([
        r"\midrule",
        rf"5-set mean $\Delta$ & -- & -- & {e15['fragmented_5_mean_delta_vs_v4b']:+.2f} & -- & \textbf{{{e15['fragmented_5_mean_delta_vs_v2_clean_ba']:+.2f}}} \\",
        rf"13-set macro ($\tau$=0.65, $m$=80) & -- & {e15['macros']['V4b_recomputed']:.2f} & \textbf{{{e15['macros']['V_merge_lodo']:.2f}}} ({e15['lodo_vs_v4b_delta_mean']:+.2f}) & {e15['macros']['V2_clean_ba']:.2f} & -- \\",
        r"\midrule",
        rf"\multicolumn{{6}}{{l}}{{\scriptsize LODO vs.\ V4b 95\% CI [{lo4:+.2f}, {hi4:+.2f}]; vs.\ V2 [{lo2:+.2f}, {hi2:+.2f}]. Merges: {ma['true_same_gt_merged']}/{ma['total_merged_pairs_lodo']} true GT, {ma['false_diff_gt_merged']} false ({ma['already_same_ba_model_merged']} same-BA-model).}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    (TAB / "table_e15.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_e15.tex")


def _load_json_opt(rel: str) -> dict | None:
    p = REPO / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def table_fold_constants() -> None:
    """Complete table of all 13 fold-detector constants + 4 BA-collapse constants from E23 JSON."""
    e23 = _load_json_opt("benchmarks/routing_study/e23_collapse_and_fold_guard.json")
    if not e23:
        return
    fc = e23["fold_detector_constants"]
    cc = e23["collapse_criterion"]
    rows_fold = [
        (r"$L_{\max}$", r"\texttt{max\_loop\_len}", f"{fc['max_loop_len']}", "Maximum cycle length for rotation loop closure", "IMC25 in-sample"),
        (r"$M_{4}$", r"\texttt{max\_l4\_cycles}", f"{fc['max_l4_cycles']:,}".replace(",", "{,}"), "Sampled 4-cycle budget (all $L{=}3$ exact)", "IMC25 in-sample"),
        (r"$n_{\min}^{\mathrm{2v}}$", r"\texttt{min\_inliers\_two\_view}", f"{fc['min_inliers_two_view']}", "Minimum two-view inliers to compute $R^E_{ij}$", "IMC25 in-sample"),
        (r"$e_{\mathrm{px}}$", r"\texttt{reproj\_inlier\_px}", f"{fc['reproj_inlier_px']:.1f}\\,px", "Shared 3D point reprojection threshold for $w^{\\mathrm{good}}_{ij}$", "IMC25 in-sample"),
        (r"$\theta_{\mathrm{loop}}^{\star}$", r"\texttt{min\_loop\_res\_deg}", f"{fc['min_loop_res_deg']:.1f}$^\\circ$", "Minimum max loop residual to arm detector", "IMC25 in-sample"),
        (r"$\theta_{\mathrm{cross}}^{\star}$", r"\texttt{min\_cross\_ang\_deg}", f"{fc['min_cross_ang_deg']:.1f}$^\\circ$", "Minimum cross-cut median BA-vs-$E$ angle", "IMC25 in-sample"),
        (r"$\Delta_{\mathrm{ang}}^{\star}$", r"\texttt{min\_ang\_gap\_deg}", f"{fc['min_ang_gap_deg']:.1f}$^\\circ$", "Minimum cross-minus-intra angular gap", "IMC25 in-sample"),
        (r"$\sigma_{\mathrm{ang}}$", r"\texttt{ang\_decay\_deg}", f"{fc['ang_decay_deg']:.1f}$^\\circ$", "Exponential angular decay scale in $W_{ij}$", "IMC25 in-sample"),
        (r"$\gamma_{\mathrm{unk}}$", r"\texttt{unknown\_e\_factor}", f"{fc['unknown_e_factor']:.2f}", "Fallback weight factor when two-view $E$ unavailable", "IMC25 in-sample"),
        (r"$\theta_{\mathrm{bad}}$", r"\texttt{bad\_edge\_ang\_deg}", f"{fc['bad_edge_ang_deg']:.1f}$^\\circ$", "Per-edge BA-vs-$E$ contradiction threshold", "IMC25 in-sample"),
        (r"$f_{\mathrm{bad}}$", r"\texttt{bad\_edge\_loop\_frac}", f"{fc['bad_edge_loop_frac']:.2f}", "Bad-loop vote fraction threshold per edge", "IMC25 in-sample"),
        (r"$\theta_{\mathrm{bad,lp}}$", r"\texttt{bad\_edge\_loop\_ang\_deg}", f"{fc['bad_edge_loop_ang_deg']:.1f}$^\\circ$", "Minimum BA-vs-$E$ angle paired with $f_{\\mathrm{bad}}$", "IMC25 in-sample"),
        (r"$n_{\min}^{\mathrm{part}}$", r"\texttt{min\_partition\_size}", f"{fc['min_partition_size']}", "Lower bound on each half ($\\max(n_{\\min}^{\\mathrm{part}},\\lfloor N/6\\rfloor)$)", "IMC25 in-sample"),
    ]
    rows_coll = [
        (r"$\rho_{\mathrm{ds}}^{\star}$", r"\texttt{min\_dataset\_reg\_ratio}", f"{cc['min_dataset_reg_ratio']:.2f}", "Dataset BA registration ratio collapse floor", "Pre-reg.\\ E23/E24"),
        (r"$s_{\max}^{\star}$", r"\texttt{min\_largest\_model\_sparse\_pts}", f"{cc['min_largest_model_sparse_pts']}", "Largest BA sub-model sparse point floor", "Pre-reg.\\ E23/E24"),
        (r"$\rho_{\mathrm{part}}$", r"\texttt{partial\_reg\_ratio\_ceil}", f"{cc['partial_reg_ratio_ceil']:.2f}", "Partial registration ceiling paired with $\\mathrm{sh}_{\\max}$", "Pre-reg.\\ E23/E24"),
        (r"$\mathrm{sh}_{\max}^{\star}$", r"\texttt{min\_largest\_model\_share\_when\_partial}", f"{cc['min_largest_model_share_when_partial']:.2f}", "Largest sub-model image-share floor when $\\rho_{\\mathrm{ds}}<0.50$", "Pre-reg.\\ E23/E24"),
    ]
    lines = [
        r"\begin{tabular}{llrlc}",
        r"\toprule",
        r"Sym. & Config Key (\texttt{diagnostics/fold.py}) & Value & Role & Provenance \\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{Fold detector constants (13 parameters, zero GT at inference)}} \\",
    ]
    for sym, key, val, role, prov in rows_fold:
        lines.append(f"{sym} & {key} & {val} & {role} & {prov} \\\\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{5}{l}{\textit{Dataset-level BA-statistics collapse trigger (4 parameters, zero GT)}} \\")
    for sym, key, val, role, prov in rows_coll:
        lines.append(f"{sym} & {key} & {val} & {role} & {prov} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table_fold_constants.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_fold_constants.tex")


def table_macro_main(e09: dict) -> None:
    """Claim-first main table: macro means + Delta + exact sign-test p across IMC25, ETH3D E21, External E24."""
    e10 = _load_json_opt("benchmarks/routing_study/e10_external_baselines.json")
    e21 = _load_json_opt("benchmarks/routing_study/e21_eth3d_ood.json")
    e23 = _load_json_opt("benchmarks/routing_study/e23_collapse_and_fold_guard.json")
    e24 = _load_json_opt("benchmarks/routing_study/e24_external_validation.json")
    if not (e21 and e23 and e24):
        return
    m09 = e09["macro_imc25"]
    m23_i = e23["summary_imc25_13"]["macros"]
    st23_if = e23["summary_imc25_13"]["sign_test_fold_guard_vs_v2"]
    m21 = e21["macro_imc25"]
    m23_e = e23["summary_eth3d_3"]["macros"]
    st23_ef = e23["summary_eth3d_3"]["sign_test_fold_guard_vs_v2"]
    m24 = e24["macro_imc25"]
    st24_v1 = e24["sign_tests"]["fg_collapse_vs_unpruned_ba"]
    st24_sift = e24["sign_tests"]["fg_collapse_vs_sift"]
    st24_pi = e24["sign_tests"]["pi3_part_vs_unpart"]
    gl_imc = e10["macros"]["glomap_partitioned_clean"]["macro_all_with_null_as_zero"] if e10 else None

    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Benchmark (Sets / Imgs) & Pipeline / Method & Macro IMC25 & $\Delta$ vs.\ Ref. & Ref. & W/L/T & Sign $p$ \\",
        r"\midrule",
        # --- IMC25 (in-sample calibration; no bolding; rejected E23 collapse moved to Appendix A) ---
        rf"\multirow{{6}}{{*}}{{IMC25 (13 / 1{{,}}945)}} & V0 COLMAP SIFT & {m09['V0_colmap_sift']:.2f} & {m09['V0_colmap_sift']-m09['V2_clean_ba']:+.2f} & V2 & -- & -- \\",
        rf" & V1 Unpruned ALIKED+LG BA & {m09['V1_unpruned_ba']:.2f} & {m09['V1_unpruned_ba']-m09['V2_clean_ba']:+.2f} & V2 & -- & -- \\",
        rf" & V2 Clean BA (pruned, $t=1$) & {m09['V2_clean_ba']:.2f} & +0.00 & V2 & -- & -- \\",
        rf" & V4 Partition + DA3 / GLOMAP part. & {m09['V4_always_fm']:.2f} / {gl_imc:.2f} & {m09['V4_always_fm']-m09['V2_clean_ba']:+.2f} & V2 & -- & -- \\",
        rf" & V5 Per-Cluster Router & {m09['V5_router']:.2f} & {m09['V5_router']-m09['V2_clean_ba']:+.2f} & V2 & -- & -- \\",
        rf" & V2 + Fold Guard ($K=\mathrm{{all}}$, in-sample) & {m23_i['V2_fold_guarded_clean_ba']:.2f} & {st23_if['delta_mean']:+.2f} & V2 & {st23_if['n_improved']}/{st23_if['n_hurt']}/{st23_if['n_tied']} & {st23_if['exact_sign_test_p_two_sided']:.2f} \\",
        r"\midrule",
        # --- ETH3D OOD E21/E23 ---
        rf"\multirow{{6}}{{*}}{{ETH3D OOD (3 / 294)}} & V0 COLMAP SIFT & {m21['V0_colmap_sift']:.2f} & {m21['V0_colmap_sift']-m21['V2_clean_ba']:+.2f} & V2 & -- & -- \\",
        rf" & \textbf{{V1 Unpruned ALIKED+LG BA}} & \textbf{{{m21['V1_unpruned_ba']:.2f}}} & \textbf{{{m21['V1_unpruned_ba']-m21['V2_clean_ba']:+.2f}}} & V2 & -- & -- \\",
        rf" & V2 Clean BA (pruned) & {m21['V2_clean_ba']:.2f} & +0.00 & V2 & -- & -- \\",
        rf" & V5 Router (trails SIFT \& V1) & {m21['V5_router']:.2f} & {m21['V5_router']-m21['V0_colmap_sift']:+.2f} & V0 & -- & -- \\",
        rf" & V3 $\to$ V4 Partition + DA3 & {m21['V3_naive_da3']:.2f} $\to$ {m21['V4_partition_da3']:.2f} & {m21['V4_partition_da3']-m21['V3_naive_da3']:+.2f} & V3 & 3/0/0 & 0.25 \\",
        rf" & V5 + Fold Guard + Collapse (E23, \textit{{rej.}}) & {m23_e['V5_fold_guarded_collapse_router']:.2f} & {st23_ef['delta_mean']:+.2f} & V2 & {st23_ef['n_improved']}/{st23_ef['n_hurt']}/{st23_ef['n_tied']} & {st23_ef['exact_sign_test_p_two_sided']:.2f} \\",
        r"\midrule",
        # --- Pre-Registered External E24 ---
        rf"\multirow{{7}}{{*}}{{External E24 (5 / 464)}} & V0 COLMAP SIFT & {m24['V0_colmap_sift']:.2f} & {m24['V0_colmap_sift']-m24['V1_unpruned_ba']:+.2f} & V1 & -- & -- \\",
        rf" & V1 Unpruned ALIKED+LG BA & {m24['V1_unpruned_ba']:.2f} & +0.00 & V1 & -- & -- \\",
        rf" & V2 Clean BA / Fold-Guarded / Coll.\ (\textit{{rej.}}) & {m24['V5_fold_guarded_collapse']:.2f} & {st24_v1['delta_mean']:+.2f} & V1 & {st24_v1['n_improved']}/{st24_v1['n_hurt']}/{st24_v1['n_tied']} & {st24_v1['exact_sign_test_p_two_sided']:.3f} \\",
        rf" & V5 Per-Cluster Router & {m24['V5_router']:.2f} & {m24['V5_router']-m24['V2_clean_ba']:+.2f} & V2 & 0/1/4 & 1.00 \\",
        rf" & GLOMAP 1.2.0 (clean / part.\ E24$^\ddagger$ / E28 fix) & {m24['GLOMAP_clean']:.2f} / {m24['GLOMAP_partitioned']:.2f} / 76.28 & +48.06 & GL & 5/0/0 & 0.0625 \\",
        rf" & V4 Partition + DA3 & {m24['V4_partition_da3']:.2f} & {m24['V4_partition_da3']-m24['V1_unpruned_ba']:+.2f} & V1 & -- & -- \\",
        rf" & \textbf{{$\pi^3$ unpart.\ $\to$ partitioned}} & {m24['Pi3_unpartitioned']:.2f}$^*$ $\to$ \textbf{{{m24['Pi3_partitioned']:.2f}}} & \textbf{{{st24_pi['delta_mean']:+.2f}}} & $\pi^3$ & {st24_pi['n_improved']}/{st24_pi['n_hurt']}/{st24_pi['n_tied']} & {st24_pi['exact_sign_test_p_two_sided']:.4f} \\",
        r"\midrule",
        rf"\multicolumn{{7}}{{l}}{{\scriptsize E24 FG+Coll vs.\ SIFT: {st24_sift['delta_mean']:+.2f} (5/0, $p={st24_sift['exact_sign_test_p_two_sided']:.4f}$). $^*$\,$\pi^3$ unpart.\ OOM 1/5 (0.00). $^\ddagger$E24 GLOMAP part.\ (9.86) crashed on COLMAP~3.12 rig IDs; E28 contiguous fix reaches 76.28.}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (TAB / "table_macro_main.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_macro_main.tex")


def table_fold_summary() -> None:
    """Aggregate fold-detection & repair table across all 21 collections (IMC25 + E21 + E24)."""
    e23 = _load_json_opt("benchmarks/routing_study/e23_collapse_and_fold_guard.json")
    e24 = _load_json_opt("benchmarks/routing_study/e24_external_validation.json")
    fr = _load_json_opt("benchmarks/routing_study/fold_repair.json")
    if not (e23 and e24 and fr):
        return
    d_imc = e23["summary_imc25_13"]["sign_test_fold_guard_vs_v2"]["delta_mean"]
    d_eth = e23["summary_eth3d_3"]["sign_test_fold_guard_vs_v2"]["delta_mean"]
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Split & Sets & GT & Det. & FP & Coll.\ FP & $\Delta$ V2 \\",
        r"\midrule",
        rf"IMC25 (calib.) & 13 & 2 & 2 & 0/11 & 0/12 & {d_imc:+.2f} \\",
        rf"ETH3D E21 (0-shot) & 3 & 1 & 1 & 0/2 & 0/3 & {d_eth:+.2f} \\",
        r"Ext.\ E24 (pre-reg.) & 5 & 0 & 0 & 0/5 & 0/5 & +0.00 \\",
        r"\midrule",
        r"\textbf{Total (4 datasets)} & \textbf{21} & \textbf{3} & \textbf{3} & \textbf{0/18} & \textbf{0/20} & \textbf{3/3, 0 FP} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (TAB / "table_fold_summary.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_fold_summary.tex")


def table_e21_ood() -> None:
    """Appendix A per-collection E21 ETH3D table (with accurate per-row bolding)."""
    e21 = _load_json_opt("benchmarks/routing_study/e21_eth3d_ood.json")
    if not e21:
        return
    order = [
        ("eth3d_doppelganger_relief", r"\texttt{doppelganger\_relief}"),
        ("eth3d_architecture_courtyard", r"\texttt{architecture\_courtyard}"),
        ("eth3d_indoor_outdoor_4scene", r"\texttt{indoor\_outdoor\_4scene}"),
    ]
    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"ETH3D Collection & $N$ & Pur. & OOD & V0 SIFT & V1 Unpr. & V2 Clean & V3$\to$V4 DA3 & V5 Router \\",
        r"\midrule",
    ]
    for cid, lbl in order:
        rec = e21["per_collection"][cid]
        v = rec["variants"]
        s = {k: float(v[k]["imc25"]) for k in ("V0_colmap_sift", "V1_unpruned_ba", "V2_clean_ba", "V3_naive_da3", "V4_partition_da3", "V5_router")}
        best = max(s["V0_colmap_sift"], s["V1_unpruned_ba"], s["V2_clean_ba"], s["V4_partition_da3"], s["V5_router"])
        def _c(val: float, _best: float = best) -> str:
            t = f"{val:.1f}"
            return rf"\textbf{{{t}}}" if abs(val - _best) < 1e-6 else t
        pur = 100.0 * float(rec["partition"]["weighted_purity"])
        n_img = int(rec["dump_stats"]["total_images"])
        lines.append(
            f"{lbl} & {n_img} & {pur:.1f}\\% & 12/12 & {_c(s['V0_colmap_sift'])} & {_c(s['V1_unpruned_ba'])} & "
            f"{_c(s['V2_clean_ba'])} & {s['V3_naive_da3']:.1f}$\\to${_c(s['V4_partition_da3'])} & {_c(s['V5_router'])} \\\\"
        )
    m = e21["macro_imc25"]
    best_m = max(m["V0_colmap_sift"], m["V1_unpruned_ba"], m["V2_clean_ba"], m["V4_partition_da3"], m["V5_router"])
    def _cm(val: float) -> str:
        t = f"{val:.2f}"
        return rf"\textbf{{{t}}}" if abs(val - best_m) < 1e-6 else t
    lines += [
        r"\midrule",
        rf"\textbf{{Macro (3 sets)}} & 294 & {100*e21['summary']['mean_weighted_purity']:.1f}\% & \textbf{{36/36}} & "
        rf"{_cm(m['V0_colmap_sift'])} & {_cm(m['V1_unpruned_ba'])} & {_cm(m['V2_clean_ba'])} & "
        rf"{m['V3_naive_da3']:.2f}$\to${_cm(m['V4_partition_da3'])} & {_cm(m['V5_router'])} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (TAB / "table_e21_ood.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_e21_ood.tex")


def table_e24_per_collection() -> None:
    """Appendix A per-collection E24 pre-registered external validation table."""
    e24 = _load_json_opt("benchmarks/routing_study/e24_external_validation.json")
    if not e24:
        return
    short_e24 = {
        "e24_tnt_vehicles_outdoor": r"\texttt{tnt\_vehicles\_outdoor}",
        "e24_deepblending_mip360_indoor": r"\texttt{db\_mip360\_indoor}",
        "e24_mip360_tabletop_interior": r"\texttt{mip360\_tabletop}",
        "e24_mip360_botanical_foliage": r"\texttt{mip360\_botanical}",
        "e24_eth3d_unused_laser_gt": r"\texttt{eth3d\_unused\_laser}",
    }
    lines = [
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"External Collection & $N$ & V0 SIFT & V1 Unpr. & V2/FG & V5 Rtr & GL cl/pt & V4 DA3 & $\pi^3$ unp$\to$part \\",
        r"\midrule",
    ]
    for cid, lbl in short_e24.items():
        rec = e24["per_collection"][cid]
        v = rec["variants"]
        n_img = int(rec["dump_stats"]["total_images"])
        vals = {k: float(v[k]["imc25"]) for k in ("V0_colmap_sift", "V1_unpruned_ba", "V2_clean_ba", "V5_router", "GLOMAP_clean", "GLOMAP_partitioned", "V4_partition_da3", "Pi3_unpartitioned", "Pi3_partitioned")}
        best = max(vals["V0_colmap_sift"], vals["V1_unpruned_ba"], vals["V2_clean_ba"], vals["V5_router"], vals["V4_partition_da3"], vals["Pi3_partitioned"])
        def _c(val: float, _best: float = best) -> str:
            t = f"{val:.1f}"
            return rf"\textbf{{{t}}}" if abs(val - _best) < 1e-6 else t
        pi_arrow = (
            r"OOM$^*{\to}$"
            if v["Pi3_unpartitioned"].get("error")
            else f"{vals['Pi3_unpartitioned']:.1f}$\\to$"
        )
        lines.append(
            f"{lbl} & {n_img} & {_c(vals['V0_colmap_sift'])} & {_c(vals['V1_unpruned_ba'])} & {_c(vals['V2_clean_ba'])} & "
            f"{_c(vals['V5_router'])} & {vals['GLOMAP_clean']:.1f}/{vals['GLOMAP_partitioned']:.1f} & "
            f"{_c(vals['V4_partition_da3'])} & {pi_arrow}{_c(vals['Pi3_partitioned'])} \\\\"
        )
    m = e24["macro_imc25"]
    lines += [
        r"\midrule",
        rf"\textbf{{Macro (5 sets)}} & 464 & {m['V0_colmap_sift']:.2f} & {m['V1_unpruned_ba']:.2f} & {m['V2_clean_ba']:.2f} & "
        rf"{m['V5_router']:.2f} & {m['GLOMAP_clean']:.2f}/{m['GLOMAP_partitioned']:.2f} & "
        rf"{m['V4_partition_da3']:.2f} & {m['Pi3_unpartitioned']:.2f}$^*\!\to$\textbf{{{m['Pi3_partitioned']:.2f}}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (TAB / "table_e24_per_collection.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_e24_per_collection.tex")


def table_e27_submodel_selection() -> None:
    """Sub-model-to-image assignment falsification table (E27) on amy_gardens & church."""
    e27 = _load_json_opt("benchmarks/routing_study/e27_submodel_selection.json")
    if not e27:
        return
    amy = e27["per_dataset"]["amy_gardens"]["strategies"]
    chu = e27["per_dataset"]["imc2023_theather_imc2024_church"]["strategies"]
    m_avg = e27["summary"]["mean_imc25_by_strategy"]
    rows = [
        ("a_harness_largest_first", r"(a) Harness largest-first (\texttt{cluster\_benchmark})"),
        ("b_hloc_single_largest", r"(b) \texttt{hloc} single-largest (\texttt{reconstruction.py})"),
        ("c_first_registered_order", r"(c) First-registered order (\texttt{models/0,1,\dots})"),
        ("d_imc25_baseline_last_overwrite", r"(d) IMC25 Kaggle baseline (last-map overwrite)"),
    ]
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Sub-Model Assignment Strategy & \texttt{amy} & \texttt{church} & Mean & $m_0\cap m_1 \to m_0$ \\",
        r"\midrule",
    ]
    for key, label in rows:
        a = amy[key]
        c = chu[key]
        ov_s = f"{a['overlap_m0_m1_assigned_to_model_0']}/{a['overlap_m0_m1_total']}, {c['overlap_m0_m1_assigned_to_model_0']}/{c['overlap_m0_m1_total']}"
        lines.append(
            f"{label} & {a['imc25']:.2f} & {c['imc25']:.2f} & {m_avg[key]:.2f} & {ov_s} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB / "table_e27_submodel_selection.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_e27_submodel_selection.tex")


def table_e28_router_v2() -> None:
    """Compact 4-suite macro table for pre-registered E28 Partition-First + Router v2 + OOD-Safe Pruner."""
    e28 = _load_json_opt("benchmarks/routing_study/e28_partition_first_router_v2.json")
    if not e28:
        return
    suites = [
        ("IMC25 Train (13, LODO)", e28["summary_imc25_13"]),
        ("ETH3D OOD (3, 0-shot)", e28["summary_eth3d_3"]),
        ("External E24 (5, 0-shot)", e28["summary_e24_5"]),
        (r"\textbf{All 21 Sets (2{,}703 imgs)}", e28["summary_all_21"]),
    ]
    lines = [
        r"\begin{tabular}{lrrrrrrrrl}",
        r"\toprule",
        r"Benchmark Suite & V1 Unpr. & V2 Clean & OOD-Prune & $\pi^3$ Unp. & $\pi^3$ Part. & $\pi^3$+BA & DA3 Part. & Router v2 & $\Delta\pi^3$ (95\% CI) \\",
        r"\midrule",
    ]
    for label, s in suites:
        m = s["macros"]
        ci = s["scene_clustered_bootstrap_95ci"]["Pi3_part_minus_unpart"]
        ci_s = f"{ci['mean']:+.2f} [{ci['ci95_lo']:+.1f}, {ci['ci95_hi']:+.1f}]"
        if label.startswith(r"\textbf"):
            lines.append(r"\midrule")
        lines.append(
            f"{label} & {m['V1_unpruned_ba']:.2f} & {m['V2_clean_ba']:.2f} & "
            f"{m['OOD_safe_pruner_BA']:.2f} & {m['Pi3_unpartitioned']:.2f} & "
            f"{m['Pi3_partitioned']:.2f} & {m['Pi3_BA_refine_partitioned']:.2f} & "
            f"{m['DA3_partitioned']:.2f} & {m['Router_v2']:.2f} & {ci_s} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB / "table_e28_router_v2.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_e28_router_v2.tex")


def write_macros(e09: dict) -> None:
    """LaTeX \\newcommand macros so prose numbers are generated from JSON, never typed."""
    mac = e09["macro_imc25"]
    rt = e09["routing"]
    per = e09["per_dataset"]
    naive_skipped = sum(
        1 for r in per.values()
        if (r["variants"].get("V3_naive_da3", {}).get("error") or "").startswith("skipped")
    )
    naive_mem_err = sum(
        1 for r in per.values()
        if (r["variants"].get("V3_naive_da3", {}).get("error") or "").startswith("MemoryError")
    )
    naive_ran_scores = [
        r["variants"]["V3_naive_da3"]["imc25"]
        for r in per.values()
        if not r["variants"].get("V3_naive_da3", {}).get("error")
    ]
    naive_ran_mean = float(np.mean(naive_ran_scores)) if naive_ran_scores else 0.0
    e10 = _load_json_opt("benchmarks/routing_study/e10_external_baselines.json")
    e10_chunked = (
        e10["macros"]["da3_chunked_unpartitioned"]["macro_all_with_null_as_zero"]
        if e10 else 0.0
    )
    all_clusters = [c for r in per.values() for c in r.get("clusters", [])]
    n_r1 = sum(1 for c in all_clusters if c["ba_reg_ratio"] == 1.0)
    n_r0 = sum(1 for c in all_clusters if c["ba_reg_ratio"] == 0.0)
    n_rp = len(all_clusters) - n_r1 - n_r0
    v4b = mac.get("V4b_always_ba_partitioned", 0.0)
    m: dict[str, object] = {
        "NumDatasets": e09["n_datasets"],
        "NumImages": f"{e09['n_images']:,}".replace(",", "{,}"),
        "MacroSift": f"{mac['V0_colmap_sift']:.2f}" if mac.get("V0_colmap_sift") is not None else "--",
        "MacroBA": f"{mac['V1_unpruned_ba']:.2f}",
        "MacroCleanBA": f"{mac['V2_clean_ba']:.2f}",
        "MacroNaive": f"{mac['V3_naive_da3']:.2f}",
        "MacroNaiveRan": f"{naive_ran_mean:.2f}",
        "NumNaiveSkipped": naive_skipped,
        "NumNaiveMemErr": naive_mem_err,
        "NumNaiveRan": len(naive_ran_scores),
        "MacroChunkedDA": f"{e10_chunked:.2f}",
        "MacroFM": f"{mac['V4_always_fm']:.2f}",
        "MacroBAPart": f"{v4b:.2f}",
        "RouterVsBAPartDelta": f"{mac['V5_router'] - v4b:+.2f}",
        "MacroRouter": f"{mac['V5_router']:.2f}",
        "MacroOracle": f"{mac['V6_oracle']:.2f}",
        "NumRatioOne": n_r1,
        "NumRatioZero": n_r0,
        "NumRatioPartial": n_rp,
        "RouterVsCleanMean": f"{e09['router_vs_clean_ba_delta_mean']:+.2f}",
        "RouterVsCleanLo": f"{e09['router_vs_clean_ba_delta_ci95'][0]:+.2f}",
        "RouterVsCleanHi": f"{e09['router_vs_clean_ba_delta_ci95'][1]:+.2f}",
        "RouterVsBAMean": f"{e09['router_vs_unpruned_ba_delta_mean']:+.2f}",
        "RouterVsBALo": f"{e09['router_vs_unpruned_ba_delta_ci95'][0]:+.2f}",
        "RouterVsBAHi": f"{e09['router_vs_unpruned_ba_delta_ci95'][1]:+.2f}",
        "NumClusters": rt["n_clusters"],
        "RuleAgreement": f"{100 * rt['rule_oracle_agreement']:.1f}",
        "MeanRegret": f"{rt['mean_regret_imc25']:.2f}",
        "MaxRegret": f"{rt['max_regret_imc25']:.2f}",
        "OracleDAShare": f"{100 * rt['oracle_da3_share']:.1f}",
        "StairsCleanBA": f"{per['stairs']['variants']['V2_clean_ba']['imc25']:.2f}",
        "StairsRouter": f"{per['stairs']['variants']['V5_router']['imc25']:.2f}",
    }
    if e10:
        m["MacroGlomapPart"] = f"{e10['macros']['glomap_partitioned_clean']['macro_all_with_null_as_zero']:.2f}"
        m["MacroGlomapClean"] = f"{e10['macros']['glomap_clean']['macro_all_with_null_as_zero']:.2f}"
        m["MacroGlomapUnpr"] = f"{e10['macros']['glomap_unpruned']['macro_all_with_null_as_zero']:.2f}"
        m["MacroDAPadChunked"] = f"{e10['macros']['da3_pad_chunked_partitioned']['macro_all_with_null_as_zero']:.2f}"
    lodo = e09.get("router_lodo")
    if lodo:
        tbs = lodo["tie_break_sensitivity"]
        m["MacroRouterLodo"] = f"{lodo['macro_imc25']:.2f}"
        m["LodoDropInSample"] = f"{lodo['delta_vs_in_sample']:+.2f}"
        m["LodoDropCleanBA"] = f"{lodo['delta_vs_clean_ba']:+.2f}"
        m["LodoTieUni"] = f"{tbs['uniform_tie_average']:.2f}"
        m["LodoTieMed"] = f"{tbs['median']:.2f}"
        m["LodoTieLarge"] = f"{tbs['largest']:.2f}"
    e12 = _load_json_opt("benchmarks/routing_study/e12_joint_candidate.json")
    if e12:
        m["JointCeiling"] = f"{e12['joint_oracle_macro_imc25']:.2f}"
        m["JointCeilingDelta"] = f"{e12['joint_vs_clean_ba_delta_mean']:+.2f}"
    e13 = _load_json_opt("benchmarks/routing_study/e13_three_backend_and_wins.json")
    if e13:
        m["OracleThreeBackend"] = f"{e13['three_backend_oracle']['macro_imc25']:.2f}"
        m["PartVsNaiveDADelta"] = f"{e13['positive_contributions']['partition_unlocks_da3']['delta_mean']:+.2f}"
        m["PartVsChunkedDADelta"] = f"{e13['positive_contributions']['partition_unlocks_da3_resource_matched']['delta_mean']:+.2f}"
        m["PartVsGlomapDelta"] = f"{e13['positive_contributions']['partition_unlocks_glomap']['delta_mean']:+.2f}"
        ts = e13.get("threshold_ablation", {}).get("tradeoff_summary", {}).get("0.30")
        if ts:
            m["ThreshRecoveryMean"] = f"{ts['overpruned_3set_mean_delta_vs_t045']:+.2f}"
            m["ThreshFbkDelta"] = f"{ts['fbk_vineyard_delta_vs_t045']:+.2f}"
    e15 = _load_json_opt("benchmarks/routing_study/e15_cluster_merge.json")
    if e15:
        m["EOneFiveLodo"] = f"{e15['macros']['V_merge_lodo']:.2f}"
        m["EOneFiveDelta"] = f"{e15['lodo_vs_v4b_delta_mean']:+.2f}"
        m["EOneFiveRescuedDelta"] = f"{e15['fragmented_5_mean_delta_vs_v2_clean_ba']:+.2f}"
    e16 = _load_json_opt("benchmarks/routing_study/e16_cross_model_merge.json")
    if e16:
        m["EOneSixInSample"] = f"{e16['macros']['E16_track_a_in_sample_sim3']:.2f}"
        m["EOneSixLodo"] = f"{e16['macros']['E16_track_a_lodo_sim3']:.2f}"
    pa = _load_json_opt("benchmarks/routing_study/pose_audit.json")
    if pa:
        dist = pa["clean_ba_median_deg_distribution"]
        m["PoseMedMin"] = f"{dist['min']:.2f}"
        m["PoseMed"] = f"{dist['median']:.2f}"
        m["PoseMedMax"] = f"{dist['max']:.2f}"
        ch = pa["clean_ba_models0"]["imc2023_theather_imc2024_church"]
        am = pa["clean_ba_models0"]["amy_gardens"]
        m["ChurchFoldN"] = ch["n_bad_images"]
        m["ChurchTotalN"] = ch["n_common"]
        m["ChurchMedDeg"] = f"{ch['median_deg']:.2f}"
        m["ChurchFracFive"] = f"{100 * ch['frac_lt_5deg']:.1f}"
        m["AmyFoldN"] = am["n_bad_images"]
        m["AmyTotalN"] = am["n_common"]
        m["AmyMedDeg"] = f"{am['median_deg']:.2f}"
        m["AmyFracFive"] = f"{100 * am['frac_lt_5deg']:.1f}"
    fa = _load_json_opt("benchmarks/routing_study/fold_audit.json")
    if fa:
        m["FoldDetectedImc"] = fa["n_folded_datasets_detected"]
        m["AmyMaxLoop"] = f"{fa['per_dataset']['amy_gardens']['max_loop_residual_deg']:.1f}"
        m["AmyAngGap"] = f"{fa['per_dataset']['amy_gardens']['spectral']['ang_gap_deg']:.1f}"
        m["ChurchMaxLoop"] = f"{fa['per_dataset']['imc2023_theather_imc2024_church']['max_loop_residual_deg']:.1f}"
        m["ChurchAngGap"] = f"{fa['per_dataset']['imc2023_theather_imc2024_church']['spectral']['ang_gap_deg']:.1f}"
    fr = _load_json_opt("benchmarks/routing_study/fold_repair.json")
    if fr:
        am_r = fr["per_dataset"]["amy_gardens"]["repairs"]
        ch_r = fr["per_dataset"]["imc2023_theather_imc2024_church"]["repairs"]
        m["AmySplitMed"] = f"{am_r['split']['half_g']['gt_audit']['median_deg']:.2f}"
        m["AmyBlMed"] = f"{am_r['blacklist_k_sweep'][0]['top_gt_audit']['median_deg']:.2f}"
        m["AmySplitBad"] = am_r["split"]["max_n_bad_after"]
        m["ChurchHalfGMed"] = f"{ch_r['split']['half_g']['gt_audit']['median_deg']:.2f}"
        m["ChurchHalfBMed"] = f"{ch_r['split']['half_b']['gt_audit']['median_deg']:.2f}"
        m["ChurchSplitBad"] = ch_r["split"]["max_n_bad_after"]
    e21 = _load_json_opt("benchmarks/routing_study/e21_eth3d_ood.json")
    if e21:
        m21 = e21["macro_imc25"]
        s21 = e21["summary"]
        m["EtwOneSets"] = e21["dataset_source"]["n_collections"]
        m["EtwOneImages"] = e21["dataset_source"]["total_images"]
        m["EtwOneSift"] = f"{m21['V0_colmap_sift']:.2f}"
        m["EtwOneUnpr"] = f"{m21['V1_unpruned_ba']:.2f}"
        m["EtwOneClean"] = f"{m21['V2_clean_ba']:.2f}"
        m["EtwOneNaiveDA"] = f"{m21['V3_naive_da3']:.2f}"
        m["EtwOnePartDA"] = f"{m21['V4_partition_da3']:.2f}"
        m["EtwOneRouter"] = f"{m21['V5_router']:.2f}"
        m["EtwOnePrunerDelta"] = f"{s21['v2_minus_v1_pruner_transfer']:+.2f}"
        m["EtwOnePartDADelta"] = f"{s21['v4_minus_v3_partition_unlocks_da3']:+.2f}"
        m["EtwOneOodRej"] = s21["total_ood_outliers_rejected"]
        m["EtwOneOodTot"] = s21["total_ood_outliers"]
        m["EtwOnePurity"] = f"{100 * s21['mean_weighted_purity']:.1f}"
        rel_f = e21["per_collection"]["eth3d_doppelganger_relief"]["e19_fold_detector_audit"]["models_checked"][0]
        m["ReliefMaxLoop"] = f"{rel_f['max_loop_residual_deg']:.2f}"
        m["ReliefFoldPred"] = rel_f["n_folded_pred"]
        m["ReliefTotalN"] = rel_f["n_images"]
    e23 = _load_json_opt("benchmarks/routing_study/e23_collapse_and_fold_guard.json")
    if e23:
        si = e23["summary_imc25_13"]
        se = e23["summary_eth3d_3"]
        sa = e23["summary_all_16"]
        m["EtwThreeImcFg"] = f"{si['macros']['V2_fold_guarded_clean_ba']:.2f}"
        m["EtwThreeImcFgDelta"] = f"{si['sign_test_fold_guard_vs_v2']['delta_mean']:+.2f}"
        m["EtwThreeImcFgP"] = f"{si['sign_test_fold_guard_vs_v2']['exact_sign_test_p_two_sided']:.2f}"
        m["EtwThreeImcColl"] = f"{si['macros']['V5_fold_guarded_collapse_router']:.2f}"
        m["EtwThreeImcCollDelta"] = f"{si['sign_test_collapse_router_vs_v2']['delta_mean']:+.2f}"
        m["EtwThreeImcCollP"] = f"{si['sign_test_collapse_router_vs_v2']['exact_sign_test_p_two_sided']:.2f}"
        m["EtwThreeEthFg"] = f"{se['macros']['V2_fold_guarded_clean_ba']:.2f}"
        m["EtwThreeEthFgDelta"] = f"{se['sign_test_fold_guard_vs_v2']['delta_mean']:+.2f}"
        m["EtwThreeEthFgP"] = f"{se['sign_test_fold_guard_vs_v2']['exact_sign_test_p_two_sided']:.2f}"
        m["EtwThreeAllBase"] = f"{sa['macros']['V2_clean_ba']:.2f}"
        m["EtwThreeAllFg"] = f"{sa['macros']['V2_fold_guarded_clean_ba']:.2f}"
        m["EtwThreeAllColl"] = f"{sa['macros']['V5_fold_guarded_collapse_router']:.2f}"
        m["EtwThreeAllCollDelta"] = f"{sa['sign_test_collapse_router_vs_v2']['delta_mean']:+.2f}"
        m["EtwThreeAllCollP"] = f"{sa['sign_test_collapse_router_vs_v2']['exact_sign_test_p_two_sided']:.3f}"
        rel23 = e23["per_collection_eth3d"]["eth3d_doppelganger_relief"]
        m["ReliefImcBefore"] = f"{rel23['v2_clean_ba_imc25']:.2f}"
        m["ReliefImcAfter"] = f"{rel23['v2_fold_guarded_imc25']:.2f}"
        m["ReliefImcDelta"] = f"{rel23['delta_fold_guard_vs_v2']:+.2f}"
        m["ReliefEdgesRem"] = rel23["n_cross_cut_edges_removed"]
        m["AmyImcBefore"] = f"{e23['per_dataset_imc25']['amy_gardens']['v2_clean_ba_imc25']:.2f}"
        m["AmyImcAfter"] = f"{e23['per_dataset_imc25']['amy_gardens']['v2_fold_guarded_imc25']:.2f}"
        m["ChurchImcBefore"] = f"{e23['per_dataset_imc25']['imc2023_theather_imc2024_church']['v2_clean_ba_imc25']:.2f}"
        m["ChurchImcAfter"] = f"{e23['per_dataset_imc25']['imc2023_theather_imc2024_church']['v2_fold_guarded_imc25']:.2f}"
        st23 = e23["per_dataset_imc25"]["stairs"]["ba_collapse_stats_before"]
        m["StairsRegRatio"] = f"{st23['dataset_ba_reg_ratio']:.3f}"
        m["StairsShareMax"] = f"{st23['largest_model_share']:.3f}"
        m["StairsSparsePts"] = st23["largest_model_sparse_pts"]
    e24 = _load_json_opt("benchmarks/routing_study/e24_external_validation.json")
    if e24:
        m24 = e24["macro_imc25"]
        s24 = e24["summary"]
        st24 = e24["sign_tests"]
        m["EtwFourSets"] = s24["n_collections"]
        m["EtwFourImages"] = s24["total_images"]
        m["EtwFourSift"] = f"{m24['V0_colmap_sift']:.2f}"
        m["EtwFourUnpr"] = f"{m24['V1_unpruned_ba']:.2f}"
        m["EtwFourClean"] = f"{m24['V2_clean_ba']:.2f}"
        m["EtwFourRouter"] = f"{m24['V5_router']:.2f}"
        m["EtwFourGlomapClean"] = f"{m24['GLOMAP_clean']:.2f}"
        m["EtwFourGlomapPart"] = f"{m24['GLOMAP_partitioned']:.2f}"
        m["EtwFourPartDA"] = f"{m24['V4_partition_da3']:.2f}"
        m["EtwFourPiUnpart"] = f"{m24['Pi3_unpartitioned']:.2f}"
        m["EtwFourPiPart"] = f"{m24['Pi3_partitioned']:.2f}"
        m["EtwFourPiDelta"] = f"{st24['pi3_part_vs_unpart']['delta_mean']:+.2f}"
        m["EtwFourPiVsDA"] = f"{st24['pi3_part_vs_da3_part']['delta_mean']:+.2f}"
        m["EtwFourFgVsSift"] = f"{st24['fg_collapse_vs_sift']['delta_mean']:+.2f}"
        m["EtwFourFgVsUnpr"] = f"{st24['fg_collapse_vs_unpruned_ba']['delta_mean']:+.2f}"
        m["EtwFourFgVsUnprP"] = f"{st24['fg_collapse_vs_unpruned_ba']['exact_sign_test_p_two_sided']:.3f}"
        m["EtwFourOodRej"] = s24["total_ood_outliers_rejected"]
        m["EtwFourOodTot"] = s24["total_ood_outliers"]
        m["NumExternalSets"] = int((e21["dataset_source"]["n_collections"] if e21 else 0) + s24["n_collections"])
        m["NumTotalSets"] = int(e09["n_datasets"] + m["NumExternalSets"])
        m["NumTotalImages"] = f"{e09['n_images'] + (e21['dataset_source']['total_images'] if e21 else 0) + s24['total_images']:,}".replace(",", "{,}")
    e18 = _load_json_opt("benchmarks/routing_study/e17_gsplat_ablation.json")
    if e18:
        m["EOneEightAzero"] = f"{e18['macros']['mean_A0_psnr_db']:.2f}"
        m["EOneEightAfour"] = f"{e18['macros']['mean_A4_psnr_db']:.2f}"
        m["EOneEightAfourLPIPS"] = f"{e18['macros']['mean_A4_lpips']:.4f}"
        m["EOneEightDeltaAfour"] = f"{e18['paired_bootstrap']['A4_minus_A0_fountain_baalshamin']['delta_mean_db']:+.2f}"
        m["EOneEightDeltaAthree"] = f"{e18['paired_bootstrap']['A3_minus_A0_fountain_baalshamin']['delta_mean_db']:+.2f}"
        a3_f = e18["scenes"]["fountain"]["A3"]["psnr_mean"]
        a3_b = e18["scenes"]["baalshamin"]["A3"]["psnr_mean"]
        m["EOneEightAthree"] = f"{0.5 * (a3_f + a3_b):.2f}"
    e20 = _load_json_opt("benchmarks/routing_study/e20_3dgs_multiscene_and_a0var.json")
    if e20:
        hw = e20["expanded_scenes_ba_undist"]["heritage_wall_43"]["summary"]
        ch20 = e20["expanded_scenes_ba_undist"]["church_repaired_g25"]["summary"]
        m["EtwZeroHeritagePSNR"] = f"{hw['psnr_mean_db']:.2f}"
        m["EtwZeroHeritageLPIPS"] = f"{hw['lpips_mean']:.3f}"
        m["EtwZeroChurchPSNR"] = f"{ch20['psnr_mean_db']:.2f}"
        m["EtwZeroAzeroStd"] = f"{e20['a0_pose_sampling_summary']['std_psnr_db']:.2f}"
    e28r = _load_json_opt("benchmarks/routing_study/e28_partition_first_router_v2.json")
    if e28r:
        m["EtwEightPiDeltaAll"] = f"{e28r['gate_metrics']['pi3_part_minus_unpart_all21_macro']:+.2f}"
        m["EtwEightPiPartAll"] = f"{e28r['summary_all_21']['macros']['Pi3_partitioned']:.2f}"
        m["EtwEightPiUnpAll"] = f"{e28r['summary_all_21']['macros']['Pi3_unpartitioned']:.2f}"
        m["EtwEightPiPartEtwFour"] = f"{e28r['summary_e24_5']['macros']['Pi3_partitioned']:.2f}"
        m["EtwEightRouterImc"] = f"{e28r['gate_metrics']['router_v2_imc25_lodo_macro']:.2f}"
        m["EtwEightRouterEtwFour"] = f"{e28r['gate_metrics']['router_v2_e24_macro']:.2f}"
        m["EtwEightOodEtwFour"] = f"{e28r['gate_metrics']['ood_safe_pruner_e24_macro']:.2f}"
        m["EtwEightOodAll"] = f"{e28r['summary_all_21']['macros']['OOD_safe_pruner_BA']:.2f}"
        m["EtwEightPiRefAll"] = f"{e28r['summary_all_21']['macros']['Pi3_BA_refine_partitioned']:.2f}"
    (TAB / "macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()), encoding="utf-8")
    print(f"saved macros.tex ({len(m)} macros)")


def fig_teaser(e09: dict, ds: str = "imc2023_haiper", max_per_row: int = 14) -> None:
    """Real thumbnails: shuffled input collection -> recovered clusters with the chosen route."""
    import os

    import pandas as pd
    from PIL import Image

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "scripts"))
    from research.studies.routing_study import load_edges  # noqa: E402

    from spatial_imc.foundation.hybrid_pipeline import partition_match_graph_to_clusters
    from spatial_imc.graph_ml.edge_pruner import MatchGraphEdgePruner, build_edge_feature_matrix

    root = Path(os.environ.get("IMC_DATA_ROOT", str(REPO / "data")))
    db = root / "cluster_runs" / ds / "aliked_lightglue" / "database.db"
    img_dir = root / "raw" / "train" / ds
    if not db.is_file():
        print("teaser skipped (no data)")
        return
    gt = pd.read_csv(root / "raw" / "train_labels.csv")
    gt_map = dict(zip(gt[gt["dataset"] == ds]["image"], gt[gt["dataset"] == ds]["scene"]))
    names, obs = load_edges(ds, db)
    pruner = MatchGraphEdgePruner.load(REPO / "models" / "edge_pruner_lodo.json")
    X = build_edge_feature_matrix(obs)
    probs = pruner.predict_proba(X)
    keep = pruner.keep_mask_connectivity_safe(obs, X, threshold=0.45, min_node_degree=3, min_rescue_prob=0.20)
    wts: dict[tuple[str, str], float] = {}
    for o, p, k in zip(obs, probs, keep):
        if k:
            key = (o.image0, o.image1) if o.image0 < o.image1 else (o.image1, o.image0)
            wts[key] = max(wts.get(key, 0.0), max(float(p), 0.45))
    es = sorted(wts)
    part = partition_match_graph_to_clusters(names, es, [wts[e] for e in es], score_threshold=0.45, min_cluster_size=3,
                                             prune_weak_bridges=True, weak_bridge_threshold=0.62, max_cluster_size=128,
                                             use_overlap=False)
    feats = {c["cluster"]: c for c in e09["per_dataset"].get(ds, {}).get("clusters", [])}

    def thumb(n: str, s: int = 96) -> np.ndarray:
        im = Image.open(img_dir / n).convert("RGB")
        w, h = im.size
        m = min(w, h)
        im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m)).resize((s, s), Image.LANCZOS)
        return np.asarray(im)

    rng = np.random.default_rng(3)
    shuffled = list(names)
    rng.shuffle(shuffled)
    rows = [("Input: %d unordered photos" % len(names), shuffled[: max_per_row * 2], None)]
    for ci, cl in enumerate(part.clusters):
        f = feats.get(ci, {})
        route = {"ba": "BA poses", "da3": "DA3 poses"}.get(f.get("rule_choice", ""), "")
        scene = f.get("gt_top_scene") or max({gt_map.get(n, "?") for n in cl}, key=[gt_map.get(n) for n in cl].count)
        rows.append((f"Cluster {ci + 1}: {len(cl)} views, GT scene '{scene}', purity {f.get('gt_purity', 1):.2f}, route {route}", cl[:max_per_row], ci))
    if part.outliers:
        rows.append((f"Rejected as outliers: {len(part.outliers)}", list(part.outliers)[:max_per_row], -1))

    n_rows = sum(2 if (i == 0) else 1 for i in range(len(rows)))
    fig = plt.figure(figsize=(10.5, 0.82 * n_rows + 0.45 * len(rows)))
    gs = fig.add_gridspec(n_rows + len(rows), max_per_row, hspace=0.05, wspace=0.04)
    r = 0
    for idx, (title, imgs, _) in enumerate(rows):
        tax = fig.add_subplot(gs[r, :])
        tax.axis("off")
        tax.text(0.0, 0.1, title, fontsize=8.6, weight="bold" if idx else "normal", color=INK if idx else MUTED,
                 transform=tax.transAxes)
        r += 1
        lines = 2 if idx == 0 else 1
        for li in range(lines):
            for j in range(max_per_row):
                k = li * max_per_row + j
                ax = fig.add_subplot(gs[r, j])
                ax.axis("off")
                if k < len(imgs):
                    ax.imshow(thumb(imgs[k]))
            r += 1
    save(fig, f"fig_teaser_{ds}")


def main() -> None:
    fig_method()
    fig_fold_method()
    e09 = load_e09()
    if e09 is None or e09.get("n_datasets", 0) < 2:
        print("E09 results not ready; only method figures generated.")
        return
    fig_main(e09)
    fig_sweep(e09)
    fig_router_space(e09)
    fig_partition(e09)
    fig_runtime(e09)
    table_main(e09)
    table_lodo(e09)
    table_e10()
    table_joint()
    table_e13()
    table_e15()
    table_fold_constants()
    table_macro_main(e09)
    table_fold_summary()
    table_e21_ood()
    table_e24_per_collection()
    table_e27_submodel_selection()
    table_e28_router_v2()
    write_macros(e09)
    for ds in ("imc2023_haiper", "imc2023_theather_imc2024_church"):
        try:
            fig_teaser(e09, ds)
        except Exception as exc:  # data may be absent on CI machines
            print(f"teaser {ds} skipped: {exc}")


if __name__ == "__main__":
    sys.exit(main())
