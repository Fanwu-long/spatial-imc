"""Generate camera-ready 2-panel figure docs/report/figures/fig_fold_audit.{pdf,png}
directly from benchmarks/routing_study/{fold_audit,pose_audit,fold_repair}.json.

Strict 3-color semantic palette (#2563EB, #DC2626, grayscale), 300 dpi PDF + PNG,
and >= 7.0 pt effective font size at 6.95 in CVPR textwidth (all fonts >= 8.4 pt on 8.2 in canvas).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]

BLUE = "#2563EB"
RED = "#DC2626"
RED_LIGHT = "#FEE2E2"
INK = "#111827"
DARK = "#374151"
MID = "#6B7280"
LIGHT = "#D1D5DB"
BG = "#FFFFFF"

SHORT = {
    "ETs": "ETs",
    "amy_gardens": "amy_gardens",
    "fbk_vineyard": "fbk",
    "imc2023_haiper": "haiper",
    "imc2023_heritage": "heritage",
    "imc2023_theather_imc2024_church": "church",
    "imc2024_dioscuri_baalshamin": "baalshamin",
    "imc2024_lizard_pond": "lizard_pond",
    "pt_brandenburg_british_buckingham": "brandenburg+",
    "pt_piazzasanmarco_grandplace": "sanmarco+",
    "pt_sacrecoeur_trevi_tajmahal": "sacrecoeur+",
    "pt_stpeters_stpauls": "stpeters+",
    "stairs": "stairs",
}


def main() -> int:
    fa = json.loads((REPO / "benchmarks/routing_study/fold_audit.json").read_text(encoding="utf-8"))
    pa = json.loads((REPO / "benchmarks/routing_study/pose_audit.json").read_text(encoding="utf-8"))["clean_ba_models0"]
    fr = json.loads((REPO / "benchmarks/routing_study/fold_repair.json").read_text(encoding="utf-8"))["per_dataset"]

    th_lp = float(fa["thresholds"]["min_loop_res_deg"])
    th_gap = float(fa["thresholds"]["min_ang_gap_deg"])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "pdf.fonttype": 42,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.25), gridspec_kw={"width_ratios": [1.32, 1.0]}, facecolor=BG)

    rect = plt.Rectangle((th_lp, th_gap), 192 - th_lp, 34 - th_gap, facecolor=RED_LIGHT, edgecolor="none", alpha=0.55, zorder=0)
    ax1.add_patch(rect)
    ax1.axvline(th_lp, color=RED, ls="--", lw=1.0, zorder=1)
    ax1.axhline(th_gap, color=RED, ls="--", lw=1.0, zorder=1)

    offsets = {
        "amy_gardens": (-8, 2, "right"),
        "church": (-8, -12, "right"),
        "lizard_pond": (7, -2, "left"),
        "baalshamin": (-6, 5, "right"),
        "sanmarco+": (-6, 6, "right"),
        "stairs": (-6, -10, "right"),
    }
    for ds, r in sorted(fa["per_dataset"].items()):
        x = float(r["max_loop_residual_deg"])
        y = float(r["spectral"]["ang_gap_deg"])
        det = bool(r["fold_detected"])
        lbl = SHORT.get(ds, ds)
        gt_b = int(pa[ds].get("n_bad_images", 0))
        color = RED if det else (MID if gt_b > 0 else BLUE)
        marker = "D" if det else ("^" if gt_b > 0 else "o")
        ax1.scatter(x, y, s=64 if det else 36, c=color, marker=marker, edgecolor=BG, linewidth=0.7, zorder=3)
        if lbl in offsets:
            dx, dy, ha = offsets[lbl]
            txt = f"{lbl} ({r['n_folded_pred']}/{gt_b})" if det else lbl
            ax1.annotate(
                txt,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.6,
                ha=ha,
                fontweight="bold" if det else "normal",
                color=RED if det else DARK,
            )

    ax1.set_xlim(15, 192)
    ax1.set_ylim(-3, 32)
    ax1.set_xlabel(r"Max $L \leq 4$ loop residual ($^\circ$)")
    ax1.set_ylabel(r"Cross $-$ intra gap $\Delta_{\mathrm{ang}}$ ($^\circ$)")
    ax1.set_title("(a) 13-dataset GT-free decision plane", fontweight="bold", color=INK)
    ax1.grid(True, ls=":", lw=0.6, color=LIGHT, alpha=0.8)
    for sp in ax1.spines.values():
        sp.set_edgecolor(LIGHT)
    handles = [
        plt.Line2D([0], [0], marker="D", color="w", label="Folded (2/2 detected)", markerfacecolor=RED, markersize=7.0),
        plt.Line2D([0], [0], marker="^", color="w", label="EXIF 90° only (0/3 FP)", markerfacecolor=MID, markersize=7.0),
        plt.Line2D([0], [0], marker="o", color="w", label="Clean (0/8 FP)", markerfacecolor=BLUE, markersize=6.5),
    ]
    ax1.legend(handles=handles, loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=8.4, frameon=True, facecolor=BG, edgecolor=LIGHT, framealpha=0.95)

    labels = ["amy_gardens\n(n=42)", "church\n(n=47)"]
    keys = ["amy_gardens", "imc2023_theather_imc2024_church"]
    base = [int(fr[k]["baseline_m0_gt_audit"]["n_bad_images"]) for k in keys]
    split_max = [int(fr[k]["repairs"]["split"]["max_n_bad_after"]) for k in keys]
    bl_best = [
        min(int(b["top_gt_audit"]["n_bad_images"]) for b in fr[k]["repairs"]["blacklist_k_sweep"] if b.get("top_gt_audit"))
        for k in keys
    ]
    x = np.arange(len(labels))
    w = 0.25
    b1 = ax2.bar(x - w, base, w, label="Baseline m0", color=RED, edgecolor=BG)
    b2 = ax2.bar(x, split_max, w, label="Split-BA", color=BLUE, edgecolor=BG)
    b3 = ax2.bar(x + w, bl_best, w, label="Blacklist", color=MID, edgecolor=BG)
    ax2.axhline(2, color=INK, ls="--", lw=1.0, label=r"Gate ($\leq 2$)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() * 0.5, h + 0.5, f"{int(h)}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 31)
    ax2.set_ylabel("Folded views (GT diagnostic)")
    ax2.set_title("(b) Pose repair ablation", fontweight="bold", color=INK)
    ax2.grid(True, axis="y", ls=":", lw=0.6, color=LIGHT, alpha=0.8)
    for sp in ax2.spines.values():
        sp.set_edgecolor(LIGHT)
    ax2.legend(loc="upper center", ncol=2, fontsize=8.4, frameon=True, facecolor=BG, edgecolor=LIGHT, framealpha=0.95)

    fig.tight_layout(w_pad=1.6)
    out_dir = REPO / "docs/report/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_fold_audit.pdf", dpi=300, bbox_inches="tight", facecolor=BG)
    fig.savefig(out_dir / "fig_fold_audit.png", dpi=300, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"[FIG FOLD AUDIT] wrote {out_dir / 'fig_fold_audit.pdf'} and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
