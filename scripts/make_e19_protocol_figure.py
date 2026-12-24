"""Generate publication-grade 2-panel figure docs/report/figures/fig_e19_protocol.{pdf,png}
directly from benchmarks/routing_study/e19_protocol_control.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    src = REPO / "benchmarks/routing_study/e19_protocol_control.json"
    if not src.is_file():
        print(f"[SKIP] missing {src}")
        return 0
    d = json.loads(src.read_text(encoding="utf-8"))
    arms = d.get("arms", {})

    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: A0 protocol-factor isolation
    a0_keys = ["A0_v2_ctrl", "A0_iters30k", "A0_sh3", "A0_warmup1000"]
    a0_lbls = ["v2 ctrl\n(20k/SH2/w700)", "+30k\niters", "+SH-3", "+warmup\n1000"]
    present_a0 = [(k, l) for k, l in zip(a0_keys, a0_lbls) if k in arms]
    if present_a0:
        xs = np.arange(len(present_a0))
        means = [arms[k]["summary"]["psnr_mean_db"] for k, _ in present_a0]
        stds = [arms[k]["summary"]["psnr_std_db"] for k, _ in present_a0]
        bars = ax1.bar(xs, means, yerr=stds, capsize=3, width=0.55, color=["#1e3a5f", "#3b82f6", "#3b82f6", "#3b82f6"], edgecolor="white")
        ax1.axhline(13.91, color="#dc2626", ls="--", lw=1.0, label="Legacy E08b v2 (13.91 dB, BA poses)")
        for b, m in zip(bars, means):
            ax1.text(b.get_x() + b.get_width() / 2, m + 0.25, f"{m:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax1.set_xticks(xs)
        ax1.set_xticklabels([l for _, l in present_a0], fontsize=7.5)
        ax1.set_ylim(10.0, 15.2)
        ax1.set_ylabel("Held-out PSNR (dB, 3 seeds)")
        ax1.set_title("(a) A0 protocol-factor isolation (fountain)")
        ax1.grid(True, axis="y", ls=":", lw=0.5, alpha=0.5)
        ax1.legend(loc="upper right", fontsize=6.6, frameon=True, facecolor="white")

    # Panel B: A3 single-factor recipe ablation
    a3_keys = ["A3_v2_ctrl", "A3_fixed_bg", "A3_antialiased", "A3_cap300k", "A3_exposure"]
    a3_lbls = ["A3 v2 ctrl\n(20k/SH2)", "+fixed\nbg", "+anti-\naliased", "+300k\ncap", "+per-view\nexposure"]
    present_a3 = [(k, l) for k, l in zip(a3_keys, a3_lbls) if k in arms]
    if present_a3:
        ref = arms["A3_v2_ctrl"]["summary"]["psnr_mean_db"] if "A3_v2_ctrl" in arms else present_a3[0][0]
        xs = np.arange(len(present_a3))
        means = [arms[k]["summary"]["psnr_mean_db"] for k, _ in present_a3]
        stds = [arms[k]["summary"]["psnr_std_db"] for k, _ in present_a3]
        colors = ["#0284c7" if i == 0 else ("#16a34a" if m >= ref else "#ea580c") for i, m in enumerate(means)]
        bars = ax2.bar(xs, means, yerr=stds, capsize=3, width=0.55, color=colors, edgecolor="white")
        ax2.axhline(ref, color="#475569", ls=":", lw=0.9)
        ax2.axhline(18.0, color="#b91c1c", ls="--", lw=0.9, label="Usability gate (18.0 dB)")
        for b, m, sd, (k, _) in zip(bars, means, stds, present_a3):
            dl = m - ref
            lbl = f"{m:.2f}\n({dl:+.2f})" if k != "A3_v2_ctrl" else f"{m:.2f}"
            ax2.text(b.get_x() + b.get_width() / 2, m + sd + 0.14, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax2.set_xticks(xs)
        ax2.set_xticklabels([l for _, l in present_a3], fontsize=7.5)
        ax2.set_ylim(10.0, 19.2)
        ax2.set_ylabel("Held-out PSNR (dB, 3 seeds)")
        ax2.set_title("(b) A3 single-factor recipe ablation (one change/arm)")
        ax2.grid(True, axis="y", ls=":", lw=0.5, alpha=0.5)
        ax2.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=1.8)
    out_dir = REPO / "docs/report/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_e19_protocol.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_e19_protocol.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG E19 PROTOCOL] wrote {out_dir / 'fig_e19_protocol.pdf'} and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
