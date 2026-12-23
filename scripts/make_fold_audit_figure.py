"""Generate publication-grade 2-panel figure docs/report/figures/fig_fold_audit.{pdf,png}
directly from benchmarks/routing_study/{fold_audit,pose_audit,fold_repair}.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]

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

    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: GT-free decision plane (max loop residual vs cross-intra BA-vs-E gap)
    ax1.axvspan(th_lp, 192, ymin=0, ymax=1, color="#fee2e2", alpha=0.0, zorder=0)
    rect = plt.Rectangle((th_lp, th_gap), 192 - th_lp, 34 - th_gap, facecolor="#fee2e2", edgecolor="none", alpha=0.65, zorder=0)
    ax1.add_patch(rect)
    ax1.axvline(th_lp, color="#b91c1c", ls="--", lw=0.9, zorder=1)
    ax1.axhline(th_gap, color="#b91c1c", ls="--", lw=0.9, zorder=1)

    offsets = {
        "amy_gardens": (-8, 2, "right"),
        "church": (-8, -12, "right"),
        "lizard_pond": (7, -2, "left"),
        "baalshamin": (-6, 5, "right"),
        "sanmarco+": (-6, 6, "right"),
        "stairs": (-6, -10, "right"),
        "haiper": (5, -9, "left"),
        "heritage": (5, 4, "left"),
        "fbk": (5, -8, "left"),
        "brandenburg+": (0, 6, "center"),
        "stpeters+": (5, 5, "left"),
        "sacrecoeur+": (5, -9, "left"),
        "ETs": (5, 4, "left"),
    }
    for ds, r in sorted(fa["per_dataset"].items()):
        x = float(r["max_loop_residual_deg"])
        y = float(r["spectral"]["ang_gap_deg"])
        det = bool(r["fold_detected"])
        lbl = SHORT.get(ds, ds)
        gt_b = int(pa[ds].get("n_bad_images", 0))
        color = "#dc2626" if det else ("#d97706" if gt_b > 0 else "#1e3a5f")
        marker = "D" if det else ("^" if gt_b > 0 else "o")
        size = 58 if det else 32
        ax1.scatter(x, y, s=size, c=color, marker=marker, edgecolor="white", linewidth=0.6, zorder=3)
        if lbl in ("amy_gardens", "church", "lizard_pond", "baalshamin", "stairs", "sanmarco+"):
            dx, dy, ha = offsets.get(lbl, (4, 4, "left"))
            txt = f"{lbl} ({r['n_folded_pred']}/{gt_b})" if det else lbl
            ax1.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.2,
                         ha=ha, fontweight="bold" if det else "normal", color="#7f1d1d" if det else "#334155")

    ax1.set_xlim(15, 192)
    ax1.set_ylim(-3, 32)
    ax1.set_xlabel(r"Max $L \leq 4$ loop residual ($^\circ$, Zach 2010)")
    ax1.set_ylabel(r"Cross $-$ intra BA-vs-E gap $\Delta\mathrm{ang}$ ($^\circ$)")
    ax1.set_title("(a) 13-dataset GT-free fold decision plane")
    ax1.grid(True, ls=":", lw=0.5, alpha=0.5)
    # Compact legend
    handles = [
        plt.Line2D([0], [0], marker="D", color="w", label="Folded (detected, 2/2)", markerfacecolor="#dc2626", markersize=6.5),
        plt.Line2D([0], [0], marker="^", color="w", label="EXIF 90° outlier only (0/3 FP)", markerfacecolor="#d97706", markersize=6.5),
        plt.Line2D([0], [0], marker="o", color="w", label="Clean (0/8 FP)", markerfacecolor="#1e3a5f", markersize=6.0),
    ]
    ax1.legend(handles=handles, loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=6.8, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: Repair ablation n_bad before vs after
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
    b1 = ax2.bar(x - w, base, w, label="Baseline m0", color="#94a3b8", edgecolor="white")
    b2 = ax2.bar(x, split_max, w, label="Split (max half)", color="#0284c7", edgecolor="white")
    b3 = ax2.bar(x + w, bl_best, w, label="Blacklist (best K)", color="#d97706", edgecolor="white")
    ax2.axhline(2, color="#16a34a", ls="--", lw=1.0, label=r"Hard gate ($\leq 2$)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() * 0.5, h + 0.4, f"{int(h)}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 31)
    ax2.set_ylabel("Folded views (n_bad, GT diagnostic)")
    ax2.set_title("(b) Fold repair ablation (hard gate ≤ 2)")
    ax2.grid(True, axis="y", ls=":", lw=0.5, alpha=0.5)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.5, frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout(w_pad=1.8)
    out_dir = REPO / "docs/report/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_fold_audit.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_fold_audit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG FOLD AUDIT] wrote {out_dir / 'fig_fold_audit.pdf'} and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
