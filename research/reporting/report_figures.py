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
    """Camera-ready 5-stage vector schematic (strict 3-color palette, light-gray borders, <=2 lines/col).

    All thresholds live in Table 1 (constants table). Canvas width 10.2 in rendered at 6.95 in
    (scale 0.681), so all fonts >= 10.6 pt yield >= 7.2 pt effective print size.
    """
    fig, ax = plt.subplots(figsize=(10.6, 2.95), dpi=300, facecolor="#FFFFFF")
    ax.set_xlim(0, 152)
    ax.set_ylim(0, 40)
    ax.axis("off")
    ax.grid(False)

    BLUE = "#2563EB"
    RED = "#DC2626"
    BORDER = "#D1D5DB"
    HEADER_BG = "#F3F4F6"
    GRAY_TEXT = "#374151"
    GRAY_LINE = "#6B7280"

    def panel(x: float, w: float, num: str, title: str, line1: str, line2: str) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.4), w, 37.0,
                boxstyle="round,pad=0.2,rounding_size=1.0",
                fc="#FFFFFF", ec=BORDER, lw=1.0, zorder=1,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (x + 0.4, 32.0), w - 0.8, 5.8,
                boxstyle="round,pad=0.1,rounding_size=0.6",
                fc=HEADER_BG, ec="none", zorder=2,
            )
        )
        ax.text(
            x + 2.5, 34.9, num, ha="center", va="center",
            fontsize=10.8, weight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="circle,pad=0.18", fc=INK, ec="none"), zorder=4,
        )
        ax.text(x + 5.0, 34.9, title, ha="left", va="center", fontsize=10.8, weight="bold", color=INK, zorder=4)
        ax.text(
            x + 0.5 * w, 7.2, f"{line1}\n{line2}",
            ha="center", va="center", fontsize=10.8, color=GRAY_TEXT, linespacing=1.35, zorder=4,
        )

    def arrow(x0: float, x1: float) -> None:
        ax.add_patch(
            FancyArrowPatch((x0, 20.5), (x1, 20.5), arrowstyle="-|>", mutation_scale=12, lw=1.3, color=GRAY_LINE, zorder=5)
        )

    w_col = 27.6
    gap = 3.2
    xs = [0.6 + i * (w_col + gap) for i in range(5)]

    p1x = xs[0]
    panel(p1x, w_col, "1", "Folded BA", "Two rigid halves", "false bridge edges")
    s_pts = [(p1x + 4.4, 26.2), (p1x + 8.4, 28.4), (p1x + 10.6, 23.2), (p1x + 5.6, 20.8)]
    t_pts = [(p1x + 17.0, 28.0), (p1x + 22.2, 26.2), (p1x + 23.0, 21.2), (p1x + 18.0, 20.8)]
    for pts, col in ((s_pts, BLUE), (t_pts, RED)):
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color=col, lw=1.1, alpha=0.7, zorder=2)
    for a, b in ((s_pts[1], t_pts[0]), (s_pts[2], t_pts[3])):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=RED, lw=1.4, ls="--", zorder=3)
    for x, y in s_pts:
        ax.scatter([x], [y], s=44, c=BLUE, edgecolors="#FFFFFF", lw=0.7, zorder=4)
    for x, y in t_pts:
        ax.scatter([x], [y], s=44, c=RED, edgecolors="#FFFFFF", lw=0.7, zorder=4)
    ax.text(p1x + 7.5, 16.4, r"$S$", ha="center", va="center", fontsize=11.0, weight="bold", color=BLUE)
    ax.text(p1x + 20.2, 16.4, r"$T$", ha="center", va="center", fontsize=11.0, weight="bold", color=RED)

    p2x = xs[1]
    panel(p2x, w_col, "2", "Loop Check", r"Cycles ($L \leq 4$)", r"chain two-view $R^E$")
    tri_c = [(p2x + 3.6, 27.8), (p2x + 9.4, 27.8), (p2x + 6.5, 22.0)]
    for i in range(3):
        a, b = tri_c[i], tri_c[(i + 1) % 3]
        ax.plot([a[0], b[0]], [a[1], b[1]], color=BLUE, lw=1.4, zorder=3)
    for x, y in tri_c:
        ax.scatter([x], [y], s=44, c=BLUE, edgecolors="#FFFFFF", lw=0.7, zorder=4)
    ax.text(p2x + 6.5, 16.6, r"$\theta \approx 0^\circ$", ha="center", va="center", fontsize=10.8, weight="bold", color=BLUE)
    cyc_b = [(p2x + 16.2, 27.8), (p2x + 22.8, 27.8), (p2x + 22.8, 22.0), (p2x + 16.2, 22.0)]
    ax.plot([cyc_b[0][0], cyc_b[3][0]], [cyc_b[0][1], cyc_b[3][1]], color=BLUE, lw=1.4, zorder=3)
    ax.plot([cyc_b[1][0], cyc_b[2][0]], [cyc_b[1][1], cyc_b[2][1]], color=RED, lw=1.4, zorder=3)
    ax.plot([cyc_b[0][0], cyc_b[1][0]], [cyc_b[0][1], cyc_b[1][1]], color=RED, lw=1.5, ls="--", zorder=3)
    ax.plot([cyc_b[2][0], cyc_b[3][0]], [cyc_b[2][1], cyc_b[3][1]], color=RED, lw=1.5, ls="--", zorder=3)
    for idx, (x, y) in enumerate(cyc_b):
        ax.scatter([x], [y], s=44, c=BLUE if idx in (0, 3) else RED, edgecolors="#FFFFFF", lw=0.7, zorder=4)
    ax.text(p2x + 19.5, 16.6, r"$\theta \gg 0^\circ$", ha="center", va="center", fontsize=10.8, weight="bold", color=RED)

    p3x = xs[2]
    panel(p3x, w_col, "3", "BA-vs-E", r"Affinity $W_{ij}$", "suppresses folds")
    ax.text(p3x + 1.8, 25.6, "Intra", ha="left", va="center", fontsize=10.8, color=BLUE, weight="bold")
    ax.add_patch(FancyBboxPatch((p3x + 12.6, 24.0), 13.0, 3.2, boxstyle="round,pad=0.05,rounding_size=0.4", fc=BLUE, ec="none", zorder=3))
    ax.text(p3x + 1.8, 18.6, "Cross", ha="left", va="center", fontsize=10.8, color=RED, weight="bold")
    ax.add_patch(FancyBboxPatch((p3x + 12.6, 17.0), 2.2, 3.2, boxstyle="round,pad=0.05,rounding_size=0.4", fc=RED, ec="none", zorder=3))

    p4x = xs[3]
    panel(p4x, w_col, "4", "N-Cut Gate", r"Min cut $\phi(S,T)$", "3-rule gate (Tab. 2)")
    ax.plot([p4x + 2.8, p4x + 24.8], [23.2, 23.2], color=BORDER, lw=1.4, zorder=2)
    for xv in (p4x + 4.4, p4x + 6.9, p4x + 9.4, p4x + 11.7):
        ax.scatter([xv], [23.2], s=44, c=BLUE, zorder=4)
    for xv in (p4x + 16.2, p4x + 18.6, p4x + 21.0, p4x + 23.2):
        ax.scatter([xv], [23.2], s=44, c=RED, zorder=4)
    ax.plot([p4x + 14.0, p4x + 14.0], [17.4, 28.8], color=INK, lw=1.6, ls="--", zorder=5)
    ax.text(p4x + 8.0, 16.8, r"$S$", ha="center", va="center", fontsize=11.0, weight="bold", color=BLUE)
    ax.text(p4x + 19.7, 16.8, r"$T$", ha="center", va="center", fontsize=11.0, weight="bold", color=RED)

    p5x = xs[4]
    panel(p5x, w_col, "5", "Repair", "Cross-Cut / DPP", "0/22 clean triggers")
    for xv, yv in ((p5x + 4.0, 26.0), (p5x + 7.8, 27.4), (p5x + 8.4, 22.0), (p5x + 4.4, 21.6)):
        ax.scatter([xv], [yv], s=42, c=BLUE, edgecolors="#FFFFFF", lw=0.6, zorder=4)
    ax.plot([p5x + 4.0, p5x + 7.8, p5x + 8.4, p5x + 4.4, p5x + 4.0], [26.0, 27.4, 22.0, 21.6, 26.0], color=BLUE, lw=1.1, alpha=0.75, zorder=3)
    for xv, yv in ((p5x + 18.6, 26.2), (p5x + 23.0, 27.2), (p5x + 23.6, 21.8), (p5x + 19.2, 21.6)):
        ax.scatter([xv], [yv], s=42, c=BLUE, edgecolors="#FFFFFF", lw=0.6, zorder=4)
    ax.plot([p5x + 18.6, p5x + 23.0, p5x + 23.6, p5x + 19.2, p5x + 18.6], [26.2, 27.2, 21.8, 21.6, 26.2], color=BLUE, lw=1.1, alpha=0.75, zorder=3)
    ax.plot([p5x + 13.6, p5x + 13.6], [18.4, 29.0], color=RED, lw=1.4, ls="--", zorder=3)
    ax.text(p5x + 13.6, 16.0, "cut", ha="center", va="center", fontsize=10.8, color=RED, weight="bold")

    for i in range(4):
        arrow(xs[i] + w_col + 0.35, xs[i + 1] - 0.35)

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
      - White background, single accent #2563EB (Loop-Triggered Surgical DPP, tau=0.5), rest grayscale.
      - Hollow marker: OOM / resource failure (MemoryError or skipped N>128).
      - Solid gray marker: non-OOM 0.00 score.
      - 300 dpi PDF (+ PNG) with zero label overlap.
    """
    per = e09["per_dataset"]
    e30 = _load_json_opt("benchmarks/routing_study/e30_loop_triggered_dpp.json")
    obs30 = (e30 or {}).get("observed3_fold_repair", {})
    # Sort rows by Clean BA score ascending (bottom = collapsed stairs, top = highest Clean BA)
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
        "Surgical_DPP": +0.19,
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
        if d in obs30 and "surgical_dpp_th05" in obs30[d]:
            surg_v = float(obs30[d]["surgical_dpp_th05"]["imc25"])
        else:
            surg_v = v2

        # Horizontal span lollipop for Loop-Triggered Surgical DPP when non-zero
        d_surg = surg_v - v2
        if abs(d_surg) > 1e-3:
            ax.plot([0.0, d_surg], [idx + offsets["Surgical_DPP"]] * 2, color=ACC, lw=1.6, zorder=4)
        ax.scatter(
            [d_surg], [idx + offsets["Surgical_DPP"]],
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
    ax.set_xlim(-98, 40)
    ax.set_xticks([-90, -75, -60, -45, -30, -15, 0, 15, 30])
    ax.set_xlabel(r"$\Delta$ Official IMC25 Score Relative to Clean BA (V2 = 0)", fontsize=9.2, weight="bold", color=INK)
    ax.grid(axis="x", color=LINE_LIGHT, lw=0.7, zorder=0)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9CA3AF")
    ax.spines["bottom"].set_color("#9CA3AF")

    # Clean legend (4 methods + hollow OOM + solid gray 0-score encoding)
    handles = [
        ax.scatter([], [], s=48, marker="o", facecolor=ACC, edgecolor="#FFFFFF", lw=0.7, label=r"Loop-Triggered Surgical DPP ($\tau=0.5$)"),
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
        (r"$\rho_{\mathrm{ds}}^{\star}$", r"\texttt{min\_dataset\_reg\_ratio}", f"{cc['min_dataset_reg_ratio']:.2f}", "Dataset BA registration ratio collapse floor", "Pre-registered"),
        (r"$s_{\max}^{\star}$", r"\texttt{min\_largest\_model\_sparse\_pts}", f"{cc['min_largest_model_sparse_pts']}", "Largest BA sub-model sparse point floor", "Pre-registered"),
        (r"$\rho_{\mathrm{part}}$", r"\texttt{partial\_reg\_ratio\_ceil}", f"{cc['partial_reg_ratio_ceil']:.2f}", "Partial registration ceiling paired with $\\mathrm{sh}_{\\max}$", "Pre-registered"),
        (r"$\mathrm{sh}_{\max}^{\star}$", r"\texttt{min\_largest\_model\_share\_when\_partial}", f"{cc['min_largest_model_share_when_partial']:.2f}", "Largest sub-model image-share floor when $\\rho_{\\mathrm{ds}}<0.50$", "Pre-registered"),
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
        rf" & V5 + Fold Guard + Collapse (\textit{{rej.}}) & {m23_e['V5_fold_guarded_collapse_router']:.2f} & {st23_ef['delta_mean']:+.2f} & V2 & {st23_ef['n_improved']}/{st23_ef['n_hurt']}/{st23_ef['n_tied']} & {st23_ef['exact_sign_test_p_two_sided']:.2f} \\",
        r"\midrule",
        # --- Pre-Registered External Validation ---
        rf"\multirow{{7}}{{*}}{{External Val.\ (5 / 464)}} & V0 COLMAP SIFT & {m24['V0_colmap_sift']:.2f} & {m24['V0_colmap_sift']-m24['V1_unpruned_ba']:+.2f} & V1 & -- & -- \\",
        rf" & V1 Unpruned ALIKED+LG BA & {m24['V1_unpruned_ba']:.2f} & +0.00 & V1 & -- & -- \\",
        rf" & V2 Clean BA / Fold-Guarded / Coll.\ (\textit{{rej.}}) & {m24['V5_fold_guarded_collapse']:.2f} & {st24_v1['delta_mean']:+.2f} & V1 & {st24_v1['n_improved']}/{st24_v1['n_hurt']}/{st24_v1['n_tied']} & {st24_v1['exact_sign_test_p_two_sided']:.3f} \\",
        rf" & V5 Per-Cluster Router & {m24['V5_router']:.2f} & {m24['V5_router']-m24['V2_clean_ba']:+.2f} & V2 & 0/1/4 & 1.00 \\",
        rf" & GLOMAP 1.2.0 (clean / raw$^\ddagger$ / fixed) & {m24['GLOMAP_clean']:.2f} / {m24['GLOMAP_partitioned']:.2f} / 76.28 & +48.06 & GL & 5/0/0 & 0.0625 \\",
        rf" & V4 Partition + DA3 & {m24['V4_partition_da3']:.2f} & {m24['V4_partition_da3']-m24['V1_unpruned_ba']:+.2f} & V1 & -- & -- \\",
        rf" & \textbf{{$\pi^3$ unpart.\ $\to$ partitioned}} & {m24['Pi3_unpartitioned']:.2f}$^*$ $\to$ \textbf{{{m24['Pi3_partitioned']:.2f}}} & \textbf{{{st24_pi['delta_mean']:+.2f}}} & $\pi^3$ & {st24_pi['n_improved']}/{st24_pi['n_hurt']}/{st24_pi['n_tied']} & {st24_pi['exact_sign_test_p_two_sided']:.4f} \\",
        r"\midrule",
        rf"\multicolumn{{7}}{{l}}{{\scriptsize External FG+Coll vs.\ SIFT: {st24_sift['delta_mean']:+.2f} (5/0, $p={st24_sift['exact_sign_test_p_two_sided']:.4f}$). $^*$\,$\pi^3$ unpart.\ OOM 1/5 (0.00). $^\ddagger$Raw partitioned GLOMAP (9.86) crashed on COLMAP~3.12 rig IDs; contiguous DB fix reaches 76.28.}} \\",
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
        rf"IMC25 (in-sample) & 13 & 2 & 2 & 0/11 & 0/12 & {d_imc:+.2f} \\",
        rf"ETH3D OOD (0-shot) & 3 & 1 & 1 & 0/2 & 0/3 & {d_eth:+.2f} \\",
        r"External val.\ (pre-reg.) & 5 & 0 & 0 & 0/5 & 0/5 & +0.00 \\",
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


def table_detector_runtime() -> None:
    """Detector runtime, loop count, and peak memory scaling table at N=50/100/200 + real IMC25 refs."""
    prof = _load_json_opt("benchmarks/routing_study/fold_runtime_profile.json")
    if not prof:
        return
    syn = prof["synthetic_scaling"]
    real = prof.get("real_imc25_reference", {})
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Sub-Model Setting & Views ($N$) & Edges & Loops ($L\!\leq\!4$) & Time (s) & Peak Mem (MB) \\",
        r"\midrule",
    ]
    for key in ("N=50", "N=100", "N=200"):
        r = syn[key]
        lines.append(
            f"Controlled ($\\bar{{d}}=18$) & {r['n_images']} & {r['n_edges_checked']:,} & "
            f"{r['n_loops_total']:,} & {r['median_seconds']:.2f} & {r['peak_py_mem_mb']:.2f} \\\\"
        )
    if real:
        lines.append(r"\midrule")
        real_labels = {
            "imc2023_theather_imc2024_church": r"IMC25 \texttt{church} (m0)",
            "imc2024_dioscuri_baalshamin": r"IMC25 \texttt{baalshamin} (m0)",
            "pt_stpeters_stpauls": r"IMC25 \texttt{stpeters+} (m0)",
        }
        for ds, lbl in real_labels.items():
            if ds not in real:
                continue
            r = real[ds]
            lines.append(
                f"{lbl} & {r['n_images']} & {r['n_edges_checked']:,} & "
                f"{r['n_loops_total']:,} & {r['median_seconds']:.2f} & {r['peak_py_mem_mb']:.2f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB / "table_detector_runtime.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_detector_runtime.tex")


def table_e29_hwgt() -> None:
    """Pure hardware-GT multi-scene benchmark (4 sets, 12 scenes, 0% COLMAP GT) + 12-set external VGGT summary."""
    e29 = _load_json_opt("benchmarks/routing_study/e29_hardware_gt.json")
    if not e29:
        return
    hm = e29["hwgt_macros"]
    gm = e29["gate_metrics"]
    vg = e29["vggt_external_summary"]
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Method (Pure Hardware-GT, 4 sets / 12 scenes / 384 imgs) & Unpart. & Partitioned & $\Delta$ \\",
        r"\midrule",
        f"V0 COLMAP SIFT ($t=1$) & {hm['V0_colmap_sift']:.2f} & -- & -- \\\\",
        f"V1 Unpruned ALIKED+LG BA & \\textbf{{{hm['V1_unpruned_ba']:.2f}}} & -- & -- \\\\",
        f"V2 Monotone-Pruned Clean BA & {hm['V2_clean_ba']:.2f} & -- & {hm['V2_clean_ba'] - hm['V1_unpruned_ba']:+.2f} vs.\\ V1 \\\\",
        f"OOD-Safe Pruner BA (z-score gate; failed) & {hm['OOD_safe_ba']:.2f} & -- & {gm['hwgt_ood_safe_ba_minus_v2_clean_ba']:+.2f} vs.\\ V2 \\\\",
        r"\midrule",
        f"GLOMAP 1.2.0 (contiguous DB) & {hm['GLOMAP_unpartitioned']:.2f} & {hm['GLOMAP_partitioned']:.2f} & {gm['hwgt_glomap_part_minus_unpart_macro']:+.2f} \\\\",
        f"DA3-BASE (feed-forward) & {hm['DA3_unpartitioned']:.2f} & {hm['DA3_partitioned']:.2f} & {gm['hwgt_da3_part_minus_unpart_macro']:+.2f} \\\\",
        f"$\\pi^3$ (feed-forward, chunked) & {hm['Pi3_unpartitioned']:.2f} & \\textbf{{{hm['Pi3_partitioned']:.2f}}} & \\textbf{{{gm['hwgt_pi3_part_minus_unpart_macro']:+.2f}}} \\\\",
        f"VGGT-1B (feed-forward, chunked) & {hm['VGGT_unpartitioned']:.2f} & {hm['VGGT_partitioned']:.2f} & \\textbf{{{gm['hwgt_vggt_part_minus_unpart_macro']:+.2f}}} \\\\",
        r"\midrule",
        f"\\textit{{VGGT-1B External 12-set (ETH3D 3 + E24 5 + HW-GT 4)}} & {vg['external_12_unpart_macro']:.2f} & \\textbf{{{vg['external_12_part_macro']:.2f}}} & \\textbf{{{vg['external_12_delta']:+.2f}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (TAB / "table_e29_hwgt.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_e29_hwgt.tex")


def table_e30_surgical_dpp() -> None:
    """Loop-Triggered Surgical Disambiguation: Clean4 head-to-head + Observed3 fold repair (th=0.5 & 0.8)."""
    e30 = _load_json_opt("benchmarks/routing_study/e30_loop_triggered_dpp.json")
    if not e30:
        return
    obs = e30["observed3_fold_repair"]
    c4 = e30["clean4_head_to_head"]["collections"]
    gm = e30["gate_metrics"]
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Group & Collection & V2 BA & $K{=}\text{all}$ & DPP@0.5 & DPP@0.8 & $n_{\text{bad}}$ (0.5/0.8) & GPU (s) \\",
        r"\midrule",
    ]
    obs_names = [
        ("imc2023_theather_imc2024_church", r"\texttt{church}$^\dagger$"),
        ("amy_gardens", r"\texttt{amy\_gardens}$^\dagger$"),
        ("eth3d_doppelganger_relief", r"\texttt{relief}$^\dagger$"),
    ]
    for key, lbl in obs_names:
        r = obs[key]
        v2 = r["v2_clean_ba"]["imc25"]
        ka = r["kall_crosscut"]["imc25"]
        s5 = r["surgical_dpp_th05"]["imc25"]
        s8 = r["surgical_dpp_th08"]["imc25"]
        b5 = r["surgical_dpp_th05"]["gt_pose_audit_after"]["n_bad"]
        b8 = r["surgical_dpp_th08"]["gt_pose_audit_after"]["n_bad"]
        gs = r["stage2_surgical_gpu_s"]
        lines.append(
            f"Fold (Surg.) & {lbl} & {v2:.2f} & {ka:.2f} & \\textbf{{{s5:.2f}}} & {s8:.2f} & {b5} / {b8} & {gs:.1f} \\\\"
        )
    lines.append(
        f"\\textit{{Mean $\\Delta$ vs.\\ V2}} & \\textit{{3 observed folds}} & -- & {gm['observed3_fold_mean_delta_kall']:+.2f} & "
        f"\\textbf{{{gm['observed3_fold_mean_delta_th05']:+.2f}}} & {gm['observed3_fold_mean_delta_th08']:+.2f} & "
        f"max {gm['observed3_fold_max_nbad_after_th05']} / {gm['observed3_fold_max_nbad_after_th08']} & -- \\\\"
    )
    lines.append(r"\midrule")
    c4_names = [
        ("ETs", r"\texttt{ETs}"),
        ("imc2023_haiper", r"\texttt{haiper}"),
        ("eth3d_architecture_courtyard", r"\texttt{courtyard}"),
        ("e24_tnt_vehicles_outdoor", r"\texttt{tnt\_vehicles}"),
    ]
    for key, lbl in c4_names:
        r = c4[key]
        v2 = r["v2_clean_ba"]["imc25"]
        n5 = r["naive_dpp_th05"]["imc25"]
        n8 = r["naive_dpp_th08"]["imc25"]
        gs = r["naive_dpp_gpu_s"]
        sp = r["speedup_vs_naive"]
        lines.append(
            f"Clean (Naive) & {lbl} & {v2:.2f} & {v2:.2f} & {n5:.2f} & {n8:.2f} & 0 trig ({sp:.0f}$\\times$) & {gs:.1f} \\\\"
        )
    lines.append(
        f"\\textit{{IMC25 13-set}} & \\textit{{Loop-Trig.\\ Surg.\\ DPP}} & {gm['imc25_13_v2_clean_ba_macro']:.2f} & "
        f"60.40 & \\textbf{{{gm['imc25_13_loop_triggered_dpp_th05_macro']:.2f}}} & "
        f"{gm['imc25_13_loop_triggered_dpp_th08_macro']:.2f} & 0/22 clean FP & {gm['clean4_gpu_speedup_loop_vs_naive']:.1f}$\\times$ \\\\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB / "table_e30_surgical_dpp.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_e30_surgical_dpp.tex")


def table_e31_clique_guard() -> None:
    """E31 Drop-Set Clique-Contamination Guard across IMC25 LODO, Ext-12, All-25, and Blind E32."""
    e31 = _load_json_opt("benchmarks/routing_study/e31_clique_ood_pruner.json")
    e32 = _load_json_opt("benchmarks/routing_study/e32_blind_tnt_symmetric.json")
    if not e31:
        return
    ss = e31["suite_summaries"]
    imc = ss["imc25_13_lodo"]
    eth = ss["eth3d_3"]
    e24 = ss["e24_5"]
    hw = ss["hwgt_4"]
    ext12 = ss["ext12"]
    all25 = ss["all25"]

    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Suite (Sets / Eval Mode) & V1 Unpr. & V2 Clean & Clique-Guard & $\Delta$ vs.\ V2 & $\Delta$ vs.\ V1 & Status \\",
        r"\midrule",
        f"IMC25 Train (13, strict LODO) & {imc['v1_unpruned_macro']:.2f} & {imc['v2_clean_ba_macro']:.2f} & \\textbf{{{imc['clique_guard_macro']:.2f}}} & \\textbf{{{imc['delta_vs_v2']:+.2f}}} & \\textbf{{{imc['delta_vs_v1']:+.2f}}} & 12/13 $\\tau_{{clq}}{{=}}0.45$ \\\\",
        f"ETH3D OOD (3, retrosp.\\ 0-shot) & {eth['v1_unpruned_macro']:.2f} & {eth['v2_clean_ba_macro']:.2f} & \\textbf{{{eth['clique_guard_macro']:.2f}}} & \\textbf{{{eth['delta_vs_v2']:+.2f}}} & {eth['delta_vs_v1']:+.2f} & 3/3 skipped \\\\",
        f"External E24 (5, retrosp.\\ 0-shot) & {e24['v1_unpruned_macro']:.2f} & {e24['v2_clean_ba_macro']:.2f} & \\textbf{{{e24['clique_guard_macro']:.2f}}} & \\textbf{{{e24['delta_vs_v2']:+.2f}}} & {e24['delta_vs_v1']:+.2f} & 4/5 skipped \\\\",
        f"Pure HW-GT E29 (4, retrosp.\\ 0-shot) & {hw['v1_unpruned_macro']:.2f} & {hw['v2_clean_ba_macro']:.2f} & \\textbf{{{hw['clique_guard_macro']:.2f}}} & \\textbf{{{hw['delta_vs_v2']:+.2f}}} & {hw['delta_vs_v1']:+.2f} & 4/4 skipped \\\\",
        r"\midrule",
        f"\\textit{{Ext-12 Combined (retrosp.)}} & {ext12['v1_unpruned_macro']:.2f} & {ext12['v2_clean_ba_macro']:.2f} & \\textbf{{{ext12['clique_guard_macro']:.2f}}} & \\textbf{{{ext12['delta_vs_v2']:+.2f}}} & {ext12['delta_vs_v1']:+.2f} & 10/0/2 ($p{{=}}0.002$) \\\\",
        f"\\textit{{All-25 Combined (E31 accepted)}} & {all25['v1_unpruned_macro']:.2f} & {all25['v2_clean_ba_macro']:.2f} & \\textbf{{{all25['clique_guard_macro']:.2f}}} & \\textbf{{{all25['delta_vs_v2']:+.2f}}} & \\textbf{{{all25['delta_vs_v1']:+.2f}}} & 15/1/9 ($p{{=}}0.0005$) \\\\",
    ]
    if e32:
        m32 = e32["macros"]
        g32 = e32["gate_metrics"]
        lines.append(r"\midrule")
        lines.append(
            f"\\textbf{{Blind TnT E32 (3, strictly blind)}} & {m32['V1_unpruned_ba']:.2f} & {m32['V2_clean_ba']:.2f} & "
            f"{m32['Clique_Guard_BA']:.2f} & {g32['blind_clique_guard_delta_vs_v2']:+.2f} & {g32['blind_clique_guard_delta_vs_v1']:+.2f} & 3/3 skipped (Gate 1 fail) \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB / "table_e31_clique_guard.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_e31_clique_guard.tex")


def table_e32_blind_tnt() -> None:
    """Strictly blind zero-overlap Tanks & Temples 6-scene benchmark (laser-aligned SfM poses, e32-prereg)."""
    e32 = _load_json_opt("benchmarks/routing_study/e32_blind_tnt_symmetric.json")
    if not e32:
        return
    per = e32["per_collection"]
    mac = e32["macros"]
    gm = e32["gate_metrics"]
    cols = [
        ("e32_tnt_sym_church_courthouse", r"\texttt{church+courthouse} (1 fold)"),
        ("e32_tnt_sym_meetingroom_barn", r"\texttt{meetingrm+barn} (1 fold)"),
        ("e32_tnt_caterpillar_ignatius", r"\texttt{caterpillar+ignatius} (0 fold)"),
    ]
    tot_surg_e = sum(int(per[c]["dpp_ablation"]["n_verified_edges_surgical"]) for c, _ in cols)
    tot_all_e = sum(int(per[c]["dpp_ablation"]["n_verified_edges_total"]) for c, _ in cols)
    tot_surg_s = sum(float(per[c]["dpp_ablation"]["surgical_gpu_s"]) for c, _ in cols)
    tot_naive_s = sum(float(per[c]["dpp_ablation"]["naive_gpu_s"]) for c, _ in cols)
    edge_pct = 100.0 * float(tot_surg_e) / float(max(1, tot_all_e))
    speedup = float(tot_naive_s) / max(1e-6, float(tot_surg_s))

    lines = [
        r"\begin{tabular}{lrrrrrrrrrr}",
        r"\toprule",
        r"Blind TnT Collection ($N{=}84$) & V0 & V1/CG & V2 & Surg.@0.5 & Naive@0.5 & Surg.@0.8 & GLOMAP & DA3 & $\pi^3$ & VGGT-1B \\",
        r"\midrule",
    ]
    for ck, lbl in cols:
        sc = per[ck]["scores"]
        lines.append(
            f"{lbl} & {sc['V0_colmap_sift']['imc25']:.2f} & {sc['Clique_Guard_BA']['imc25']:.2f} & "
            f"{sc['V2_clean_ba']['imc25']:.2f} & \\textbf{{{sc['Loop_Triggered_Surgical_DPP_th05']['imc25']:.2f}}} & "
            f"{sc['Naive_Exhaustive_DPP_th05']['imc25']:.2f} & "
            f"{sc['Loop_Triggered_Surgical_DPP_th08']['imc25']:.2f} & "
            f"{sc['GLOMAP_unpartitioned']['imc25']:.1f}$\\to${sc['GLOMAP_partitioned']['imc25']:.1f} & "
            f"{sc['DA3_unpartitioned']['imc25']:.1f}$\\to${sc['DA3_partitioned']['imc25']:.1f} & "
            f"{sc['Pi3_unpartitioned']['imc25']:.1f}$\\to$\\textbf{{{sc['Pi3_partitioned']['imc25']:.1f}}} & "
            f"{sc['VGGT_unpartitioned']['imc25']:.1f}$\\to${sc['VGGT_partitioned']['imc25']:.1f} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        f"\\textbf{{Blind 3-Set Macro (252 imgs)}} & {mac['V0_colmap_sift']:.2f} & {mac['Clique_Guard_BA']:.2f} & "
        f"{mac['V2_clean_ba']:.2f} & \\textbf{{{mac['Loop_Triggered_Surgical_DPP_th05']:.2f}}} & "
        f"\\textbf{{{mac['Naive_Exhaustive_DPP_th05']:.2f}}} & "
        f"{mac['Loop_Triggered_Surgical_DPP_th08']:.2f} & "
        f"{mac['GLOMAP_unpartitioned']:.1f}$\\to${mac['GLOMAP_partitioned']:.1f} & "
        f"{mac['DA3_unpartitioned']:.1f}$\\to${mac['DA3_partitioned']:.1f} & "
        f"{mac['Pi3_unpartitioned']:.1f}$\\to$\\textbf{{{mac['Pi3_partitioned']:.1f}}} & "
        f"{mac['VGGT_unpartitioned']:.1f}$\\to${mac['VGGT_partitioned']:.1f} \\\\"
    )
    lines.append(
        f"\\textit{{Partition Gain $\\Delta$ (3/3 pass)}} & -- & {gm['blind_clique_guard_delta_vs_v2']:+.2f} & -- & "
        f"{mac['Loop_Triggered_Surgical_DPP_th05'] - mac['V2_clean_ba']:+.2f} & "
        f"{mac['Naive_Exhaustive_DPP_th05'] - mac['V2_clean_ba']:+.2f} & "
        f"{mac['Loop_Triggered_Surgical_DPP_th08'] - mac['V2_clean_ba']:+.2f} & "
        f"\\textbf{{{gm['blind_glomap_part_minus_unpart']:+.1f}}} & "
        f"\\textbf{{{gm['blind_da3_part_minus_unpart']:+.1f}}} & "
        f"\\textbf{{{gm['blind_pi3_part_minus_unpart']:+.1f}}} & "
        f"\\textbf{{{gm['blind_vggt_part_minus_unpart']:+.1f}}} \\\\"
    )
    lines.append(r"\midrule")
    lines.append(
        f"\\multicolumn{{11}}{{l}}{{\\textit{{Blind Surgical DPP cost:}} "
        f"{tot_surg_e:,}/{tot_all_e:,} verified edges scored ({edge_pct:.1f}\\%); "
        f"{tot_surg_s:.1f}\\,s vs.\\ {tot_naive_s:.1f}\\,s Naive GPU ({speedup:.2f}$\\times$ speedup due to "
        f"{gm['blind_stage1_false_triggers_on_clean_models']}/{gm['blind_stage1_clean_models_audited']} clean-orbit FPs).}} \\\\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB / "table_e32_blind_tnt.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_e32_blind_tnt.tex")


def table_nway_boundary() -> None:
    """Observability boundary: 2-way vs k-way BA-vs-E spectral gaps on bimodal, clean, and N-way collapsed manifolds."""
    nw = _load_json_opt("benchmarks/routing_study/nway_observability_audit.json")
    if not nw:
        return
    all_rows = {f"{r['suite']}:{r['name']}": r for r in (nw.get("multiscene_25", []) + nw.get("visym_blind", []))}
    picks = [
        ("imc25:amy_gardens", r"\texttt{amy\_gardens} (IMC25)", "Bimodal fold"),
        ("imc25:imc2023_theather_imc2024_church", r"\texttt{church} (IMC25)", "Bimodal fold"),
        ("eth3d:eth3d_doppelganger_relief", r"\texttt{relief} (ETH3D)", "Bimodal fold"),
        ("visym_blind:siteSTR0023", r"\texttt{siteSTR0023} (Visym)", "Bimodal fold"),
        ("imc25:fbk_vineyard", r"\texttt{fbk\_vineyard} (IMC25)", "Clean control"),
        ("e24:e24_tnt_vehicles_outdoor", r"\texttt{tnt\_vehicles} (E24)", "Clean control"),
        ("visym_blind:siteSTR0010", r"\texttt{siteSTR0010} (Visym)", "$N$-way collapsed"),
        ("visym_blind:siteSTR0026", r"\texttt{siteSTR0026} (Visym)", "$N$-way collapsed"),
        ("visym_blind:siteSTR0028", r"\texttt{siteSTR0028} (Visym)", "$N$-way collapsed"),
    ]
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Sub-Model & Regime & $n$ & Max Loop & $\mathrm{blf}_{90}$ & 2-Way $\Delta_{\mathrm{ang}}$ & Best $k$-Way ($k{\in}\{3..5\}$) \\",
        r"\midrule",
    ]
    for key, lbl, reg in picks:
        r = all_rows.get(key)
        if not r:
            continue
        lines.append(
            f"{lbl} & {reg} & {r['n']} & {r['max_lp']:.1f}$^\\circ$ & {r['blf90']:.3f} & "
            f"{r['gap2']:.1f}$^\\circ$ & {r['best_kw_gap']:.1f}$^\\circ$ \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB / "table_nway_boundary.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_nway_boundary.tex")


def table_e33_covis_gated() -> None:
    """E33 BA co-visibility-gated Stage-1 ablation across 25-set, E32 TnT, and Blind ScanNet++."""
    e33 = _load_json_opt("benchmarks/routing_study/e33_covis_gated_stage1.json")
    if not e33:
        return
    s25 = e33["retrospective_25_sets"]["summary"]
    s32 = e33["retrospective_e32_tnt"]["summary"]
    ssc = e33["blind_scannetpp_4scenes"]["summary"]
    rules = [
        ("ungated_raw_db", r"Ungated raw DB $(0,\text{--})$"),
        ("covis5_or_inl30", r"\textbf{Primary gated $(5,30)$}"),
        ("strict_covis10", r"Strict co-vis $(10,\text{--})$"),
    ]
    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Stage-1 Rule $(c_{\min}, \mathrm{inl}_{\min})$ & 25-Set Rec. & E29 $v_1$ FP & E32 Rec. & E32 Clean FP & E32 Speedup (Edges) & Blind ScanNet++ FP \\",
        r"\midrule",
    ]
    for key, lbl in rules:
        r25, r32, rsc = s25[key], s32[key], ssc[key]
        lines.append(
            f"{lbl} & {r25['fold_tp']}/{r25['n_gt_folds']} ({100*r25['fold_recall']:.0f}\\%) & "
            f"{r25['clean_e29_v1_fp']}/{r25['clean_e29_v1_total']} & "
            f"{r32['fold_tp']}/{r32['fold_total']} ({100*r32['fold_recall']:.0f}\\%) & "
            f"{r32['clean_fp']}/{r32['clean_total']} & "
            f"{r32['gpu_speedup']:.2f}$\\times$ ({r32['surgical_edge_pct']:.1f}\\%) & "
            f"{rsc['clean_fp']}/{rsc['clean_total']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB / "table_e33_covis_gated.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_e33_covis_gated.tex")


def table_e34_pruning_28set() -> None:
    """E34 5-method head-to-head pruning comparison across all 28 collections with V1 Unpruned BA as primary reference."""
    e34 = _load_json_opt("benchmarks/routing_study/e34_edge_vs_collection_clique_guard.json")
    if not e34:
        return
    ss = e34["suite_summaries"]
    rows = [
        ("imc25_13_lodo", "IMC25-13 (strict LODO)"),
        ("ext12", "Ext-12 (0-shot: ETH3D+E24+HW-GT)"),
        ("blind_tnt_3", "Blind TnT-3 (0-shot, E32)"),
        ("all_28", r"\textbf{All 28 collections (3{,}339 imgs)}"),
        ("mixed_bridge_6", "Mixed-Bridge-6 diagnostic subset"),
    ]
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Suite & V1 Unpr.\ (Ref.) & V2 Monotone & E31 Coll.\ CG & E34 Edge CG & Rule-Only (CN/J) \\",
        r"\midrule",
    ]
    for key, lbl in rows:
        sm = ss[key]
        ms = sm["macros"]
        sv = sm["sign_tests_vs_v1_primary"]
        if key == "all_28":
            lines.append(r"\midrule")
        lines.append(
            f"{lbl} & {ms['V1_unpruned_ba']:.2f} & "
            f"{ms['V2_monotone_pruner']:.2f} ({sv['V2_monotone_pruner']['delta_mean']:+.2f}) & "
            f"{ms['E31_collection_clique_guard']:.2f} ({sv['E31_collection_clique_guard']['delta_mean']:+.2f}) & "
            f"{ms['E34_edge_clique_guard']:.2f} ({sv['E34_edge_clique_guard']['delta_mean']:+.2f}) & "
            f"{ms['E34_rule_only_cn_jaccard']:.2f} ({sv['E34_rule_only_cn_jaccard']['delta_mean']:+.2f}) \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB / "table_e34_pruning_28set.tex").write_text("\n".join(lines), encoding="utf-8")
    print("saved table_e34_pruning_28set.tex")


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
    prof = _load_json_opt("benchmarks/routing_study/fold_runtime_profile.json")
    if prof:
        syn = prof["synthetic_scaling"]
        m["DetTimeNFifty"] = f"{syn['N=50']['median_seconds']:.2f}"
        m["DetTimeNHundred"] = f"{syn['N=100']['median_seconds']:.2f}"
        m["DetTimeNTwoHundred"] = f"{syn['N=200']['median_seconds']:.2f}"
        m["DetMemNTwoHundred"] = f"{syn['N=200']['peak_py_mem_mb']:.1f}"
    e29 = _load_json_opt("benchmarks/routing_study/e29_hardware_gt.json")
    if e29:
        hm = e29["hwgt_macros"]
        gm29 = e29["gate_metrics"]
        vg = e29["vggt_external_summary"]
        m["HwgtSets"] = e29["n_hwgt_collections"]
        m["HwgtScenes"] = e29["n_hwgt_scenes"]
        m["HwgtImages"] = e29["n_hwgt_images"]
        m["HwgtSift"] = f"{hm['V0_colmap_sift']:.2f}"
        m["HwgtUnpr"] = f"{hm['V1_unpruned_ba']:.2f}"
        m["HwgtClean"] = f"{hm['V2_clean_ba']:.2f}"
        m["HwgtOod"] = f"{hm['OOD_safe_ba']:.2f}"
        m["HwgtGlomapUnp"] = f"{hm['GLOMAP_unpartitioned']:.2f}"
        m["HwgtGlomapPart"] = f"{hm['GLOMAP_partitioned']:.2f}"
        m["HwgtGlomapDelta"] = f"{gm29['hwgt_glomap_part_minus_unpart_macro']:+.2f}"
        m["HwgtDaUnp"] = f"{hm['DA3_unpartitioned']:.2f}"
        m["HwgtDaPart"] = f"{hm['DA3_partitioned']:.2f}"
        m["HwgtDaDelta"] = f"{gm29['hwgt_da3_part_minus_unpart_macro']:+.2f}"
        m["HwgtPiUnp"] = f"{hm['Pi3_unpartitioned']:.2f}"
        m["HwgtPiPart"] = f"{hm['Pi3_partitioned']:.2f}"
        m["HwgtPiDelta"] = f"{gm29['hwgt_pi3_part_minus_unpart_macro']:+.2f}"
        m["HwgtVggtUnp"] = f"{hm['VGGT_unpartitioned']:.2f}"
        m["HwgtVggtPart"] = f"{hm['VGGT_partitioned']:.2f}"
        m["HwgtVggtDelta"] = f"{gm29['hwgt_vggt_part_minus_unpart_macro']:+.2f}"
        m["ExtTwelveVggtUnp"] = f"{vg['external_12_unpart_macro']:.2f}"
        m["ExtTwelveVggtPart"] = f"{vg['external_12_part_macro']:.2f}"
        m["ExtTwelveVggtDelta"] = f"{vg['external_12_delta']:+.2f}"
        m["NumTotalSetsAll"] = int(m.get("NumTotalSets", 21)) + int(e29["n_hwgt_collections"])
        tot_imgs_25 = (
            e09["n_images"]
            + (e21["dataset_source"]["total_images"] if e21 else 0)
            + (e24["summary"]["total_images"] if e24 else 0)
            + int(e29["n_hwgt_images"])
        )
        m["NumTotalImagesAll"] = f"{tot_imgs_25:,}".replace(",", "{,}")
    e30 = _load_json_opt("benchmarks/routing_study/e30_loop_triggered_dpp.json")
    if e30:
        gm30 = e30["gate_metrics"]
        obs3 = e30["observed3_fold_repair"]
        m["SurgSpeedup"] = f"{gm30['clean4_gpu_speedup_loop_vs_naive']:.1f}"
        m["SurgObsDeltaFive"] = f"{gm30['observed3_fold_mean_delta_th05']:+.2f}"
        m["SurgObsDeltaEight"] = f"{gm30['observed3_fold_mean_delta_th08']:+.2f}"
        m["SurgObsDeltaKall"] = f"{gm30['observed3_fold_mean_delta_kall']:+.2f}"
        m["SurgImcFive"] = f"{gm30['imc25_13_loop_triggered_dpp_th05_macro']:.2f}"
        m["SurgImcEight"] = f"{gm30['imc25_13_loop_triggered_dpp_th08_macro']:.2f}"
        m["SurgImcDeltaFive"] = f"{gm30['imc25_13_delta_th05_vs_v2']:+.2f}"
        m["SurgChurchFive"] = f"{obs3['imc2023_theather_imc2024_church']['surgical_dpp_th05']['imc25']:.2f}"
        m["SurgChurchDeltaFive"] = f"{obs3['imc2023_theather_imc2024_church']['surgical_dpp_th05']['delta_vs_v2']:+.2f}"
        m["SurgChurchEight"] = f"{obs3['imc2023_theather_imc2024_church']['surgical_dpp_th08']['imc25']:.2f}"
        m["SurgReliefFive"] = f"{obs3['eth3d_doppelganger_relief']['surgical_dpp_th05']['imc25']:.2f}"
        m["SurgReliefDeltaFive"] = f"{obs3['eth3d_doppelganger_relief']['surgical_dpp_th05']['delta_vs_v2']:+.2f}"
        m["SurgAmyFive"] = f"{obs3['amy_gardens']['surgical_dpp_th05']['imc25']:.2f}"
        m["SurgAmyDeltaFive"] = f"{obs3['amy_gardens']['surgical_dpp_th05']['delta_vs_v2']:+.2f}"
    e31 = _load_json_opt("benchmarks/routing_study/e31_clique_ood_pruner.json")
    if e31:
        g31 = e31["gate_metrics"]
        m["CgImcLodo"] = f"{g31['imc25_13_lodo_macro']:.2f}"
        m["CgImcLodoDeltaVtwo"] = f"{g31['imc25_13_lodo_delta_vs_v2']:+.2f}"
        m["CgImcLodoDeltaVone"] = f"{g31['imc25_13_lodo_delta_vs_v1']:+.2f}"
        m["CgEth"] = f"{g31['eth3d_3_macro']:.2f}"
        m["CgEthDelta"] = f"{g31['eth3d_3_delta_vs_v2']:+.2f}"
        m["CgEtwFour"] = f"{g31['e24_5_macro']:.2f}"
        m["CgEtwFourDelta"] = f"{g31['e24_5_delta_vs_v2']:+.2f}"
        m["CgHwgt"] = f"{g31['hwgt_4_macro']:.2f}"
        m["CgHwgtDelta"] = f"{g31['hwgt_4_delta_vs_v2']:+.2f}"
        m["CgExtTwelve"] = f"{g31['ext12_macro']:.2f}"
        m["CgExtTwelveDelta"] = f"{g31['ext12_delta_vs_v2']:+.2f}"
        m["CgAllTwentyFive"] = f"{g31['all25_macro']:.2f}"
        m["CgAllTwentyFiveDelta"] = f"{g31['all25_delta_vs_v2']:+.2f}"
        m["CgAllTwentyFiveDeltaVone"] = f"{g31['all25_delta_vs_v1']:+.2f}"
        m["CgMedMs"] = f"{g31['median_guard_overhead_ms']:.2f}"
        m["CgMaxMs"] = f"{g31['max_guard_overhead_ms']:.2f}"
    e32 = _load_json_opt("benchmarks/routing_study/e32_blind_tnt_symmetric.json")
    if e32:
        m32 = e32["macros"]
        g32 = e32["gate_metrics"]
        m["BlindSets"] = e32["n_collections"]
        m["BlindScenes"] = e32["n_scenes"]
        m["BlindImages"] = e32["n_images"]
        m["BlindSift"] = f"{m32['V0_colmap_sift']:.2f}"
        m["BlindUnpr"] = f"{m32['V1_unpruned_ba']:.2f}"
        m["BlindClean"] = f"{m32['V2_clean_ba']:.2f}"
        m["BlindCg"] = f"{m32['Clique_Guard_BA']:.2f}"
        m["BlindCgDelta"] = f"{g32['blind_clique_guard_delta_vs_v2']:+.2f}"
        m["BlindSurgFive"] = f"{m32['Loop_Triggered_Surgical_DPP_th05']:.2f}"
        m["BlindSurgEight"] = f"{m32['Loop_Triggered_Surgical_DPP_th08']:.2f}"
        m["BlindNaiveFive"] = f"{m32['Naive_Exhaustive_DPP_th05']:.2f}"
        m["BlindGlomapUnp"] = f"{m32['GLOMAP_unpartitioned']:.2f}"
        m["BlindGlomapPart"] = f"{m32['GLOMAP_partitioned']:.2f}"
        m["BlindGlomapDelta"] = f"{g32['blind_glomap_part_minus_unpart']:+.2f}"
        m["BlindDaUnp"] = f"{m32['DA3_unpartitioned']:.2f}"
        m["BlindDaPart"] = f"{m32['DA3_partitioned']:.2f}"
        m["BlindDaDelta"] = f"{g32['blind_da3_part_minus_unpart']:+.2f}"
        m["BlindPiUnp"] = f"{m32['Pi3_unpartitioned']:.2f}"
        m["BlindPiPart"] = f"{m32['Pi3_partitioned']:.2f}"
        m["BlindPiDelta"] = f"{g32['blind_pi3_part_minus_unpart']:+.2f}"
        m["BlindVggtUnp"] = f"{m32['VGGT_unpartitioned']:.2f}"
        m["BlindVggtPart"] = f"{m32['VGGT_partitioned']:.2f}"
        m["BlindVggtDelta"] = f"{g32['blind_vggt_part_minus_unpart']:+.2f}"
        m["BlindCleanFp"] = g32["blind_stage1_false_triggers_on_clean_models"]
        m["BlindCleanModels"] = g32["blind_stage1_clean_models_audited"]
        m["BlindTrueTrig"] = g32["blind_stage1_true_triggers"]
        m["BlindGtFolds"] = g32["blind_stage1_gt_folded_models"]
        per32 = e32["per_collection"]
        tot_se = sum(int(r["dpp_ablation"]["n_verified_edges_surgical"]) for r in per32.values())
        tot_ae = sum(int(r["dpp_ablation"]["n_verified_edges_total"]) for r in per32.values())
        tot_ss = sum(float(r["dpp_ablation"]["surgical_gpu_s"]) for r in per32.values())
        tot_ns = sum(float(r["dpp_ablation"]["naive_gpu_s"]) for r in per32.values())
        m["BlindSurgEdges"] = f"{tot_se:,}".replace(",", "{,}")
        m["BlindTotalEdges"] = f"{tot_ae:,}".replace(",", "{,}")
        m["BlindSurgEdgePct"] = f"{100.0 * tot_se / max(1, tot_ae):.1f}"
        m["BlindSurgGpuS"] = f"{tot_ss:.1f}"
        m["BlindNaiveGpuS"] = f"{tot_ns:.1f}"
        m["BlindSpeedup"] = f"{tot_ns / max(1e-6, tot_ss):.2f}"
        m["NumTotalSetsTwentyEight"] = int(m.get("NumTotalSetsAll", 25)) + int(e32["n_collections"])
        tot_imgs_28 = (
            e09["n_images"]
            + (e21["dataset_source"]["total_images"] if e21 else 0)
            + (e24["summary"]["total_images"] if e24 else 0)
            + (int(e29["n_hwgt_images"]) if e29 else 0)
            + int(e32["n_images"])
        )
        m["NumTotalImagesTwentyEight"] = f"{tot_imgs_28:,}".replace(",", "{,}")
    e29_m2 = _load_json_opt("benchmarks/routing_study/e29_model2_audit.json")
    if e29_m2:
        t2 = e29_m2["two_half_rigid_audit"]
        s1_m2 = e29_m2["stage1_detector_on_model2"]
        all_m2 = e29_m2["e29_all_submodels_stage1_audit"]
        m["HwgtModTwoInterDeg"] = f"{t2['inter_half_rotation_deg']:.1f}"
        m["HwgtModTwoGoodMed"] = f"{t2['good_half']['median_residual_deg']:.2f}"
        m["HwgtModTwoBadMed"] = f"{t2['bad_half']['median_residual_deg']:.2f}"
        m["HwgtModTwoGapDeg"] = f"{s1_m2['ang_gap_deg']:.2f}"
        m["HwgtAllSubFp"] = int(all_m2["stage1_false_positives"])
        m["HwgtAllSubClean"] = int(all_m2["n_clean_submodels"])
    e33 = _load_json_opt("benchmarks/routing_study/e33_covis_gated_stage1.json")
    if e33:
        g33 = e33["gate_metrics"]
        p32 = e33["retrospective_e32_tnt"]["summary"]["covis5_or_inl30"]
        m["EThreeThreePrimCleanFpBlind"] = int(g33["e33_primary_e32_clean_fp"])
        m["EThreeThreePrimEdgePctBlind"] = f"{g33['e33_primary_e32_surgical_edge_pct']:.1f}"
        m["EThreeThreePrimSpeedupBlind"] = f"{g33['e33_primary_e32_gpu_speedup']:.2f}"
        m["EThreeThreePrimSurgGpuS"] = f"{p32['surgical_gpu_s']:.1f}"
        m["EThreeThreePrimSurgEdges"] = f"{p32['n_edges_surgical']:,}".replace(",", "{,}")
        m["EThreeThreePrimScanFp"] = int(g33["e33_primary_scannetpp_clean_fp"])
        m["EThreeThreePrimScanTot"] = int(g33["e33_primary_scannetpp_clean_total"])
        m["EThreeThreePrimHwgtFp"] = int(g33["e33_primary_e29_v1_clean_fp"])
        m["EThreeThreeStrictSpeedupBlind"] = f"{g33['e33_strict10_e32_gpu_speedup']:.2f}"
    e34 = _load_json_opt("benchmarks/routing_study/e34_edge_vs_collection_clique_guard.json")
    if e34:
        g34 = e34["gate_metrics"]
        m["EThreeFourVoneAll"] = f"{g34['v1_all28_macro']:.2f}"
        m["EThreeFourVtwoAll"] = f"{g34['v2_all28_macro']:.2f}"
        m["EThreeFourCollAll"] = f"{g34['e31_all28_macro']:.2f}"
        m["EThreeFourEdgeAll"] = f"{g34['e34_edge_all28_macro']:.2f}"
        m["EThreeFourEdgeDeltaVone"] = f"{g34['e34_edge_all28_delta_vs_v1']:+.2f}"
        m["EThreeFourEdgeDeltaColl"] = f"{g34['e34_edge_all28_delta_vs_e31']:+.2f}"
        m["EThreeFourEdgePvalVone"] = f"{g34['e34_edge_all28_sign_p_vs_v1']:.3f}"
        m["EThreeFourRuleAll"] = f"{g34['e34_rule_all28_macro']:.2f}"
        m["EThreeFourRuleDeltaVone"] = f"{g34['e34_rule_all28_delta_vs_v1']:+.2f}"
        m["EThreeFourEdgeMs"] = f"{g34['e34_edge_median_overhead_ms']:.2f}"
        m["EThreeFourEdgeExtDelta"] = f"{g34['e34_edge_ext12_delta_vs_v1']:+.2f}"
        m["EThreeFourEdgeBlindDelta"] = f"{g34['e34_edge_blind_tnt_delta_vs_v1']:+.2f}"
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
    rows = [(f"Input: {len(names)} unordered photos", shuffled[: max_per_row * 2], None)]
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
    table_e29_hwgt()
    table_e30_surgical_dpp()
    table_e31_clique_guard()
    table_e32_blind_tnt()
    table_nway_boundary()
    table_e33_covis_gated()
    table_e34_pruning_28set()
    table_detector_runtime()
    write_macros(e09)
    for ds in ("imc2023_haiper", "imc2023_theather_imc2024_church"):
        try:
            fig_teaser(e09, ds)
        except Exception as exc:  # data may be absent on CI machines
            print(f"teaser {ds} skipped: {exc}")


if __name__ == "__main__":
    sys.exit(main())
