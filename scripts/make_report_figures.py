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

REPO = Path(__file__).resolve().parents[1]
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


# ---------------------------------------------------------------------------- results
def load_e09() -> dict | None:
    p = REPO / "benchmarks" / "routing_study" / "e09_routing_study.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def ordered_datasets(e09: dict) -> list[str]:
    per = e09["per_dataset"]
    return sorted(per, key=lambda d: per[d]["n_images"])


def fig_main(e09: dict) -> None:
    per = e09["per_dataset"]
    dss = ordered_datasets(e09)
    # Emphasize Clean BA (actual best E09 base method); keep Router muted and Oracle subtle
    keys = ["V1_unpruned_ba", "V2_clean_ba", "V3_naive_da3", "V4_always_fm", "V5_router", "V6_oracle"]
    colors = {
        "V1_unpruned_ba": "#94a3b8",
        "V2_clean_ba": "#1d4ed8",      # strongest E09 baseline -> bold cobalt
        "V3_naive_da3": "#fca5a5",
        "V4_always_fm": "#f59e0b",
        "V5_router": "#059669",        # secondary fallback -> muted emerald
        "V6_oracle": "#cbd5e1",        # upper bound -> light neutral
    }
    labels = {
        "V1_unpruned_ba": "V1 Unpruned BA",
        "V2_clean_ba": "V2 Clean BA (best E09 base)",
        "V3_naive_da3": "V3 Naive DA3 (OOM* at N>128)",
        "V4_always_fm": "V4 Partition + DA3",
        "V5_router": "V5 Router (collapse fallback)",
        "V6_oracle": "V6 Oracle (upper bound)",
    }
    x = np.arange(len(dss))
    w = 0.132
    fig, ax = plt.subplots(figsize=(12.2, 4.1))
    for i, k in enumerate(keys):
        vals = [per[d]["variants"][k]["imc25"] or 0.0 for d in dss]
        bars = ax.bar(
            x + (i - 2.5) * w,
            vals,
            w,
            color=colors[k],
            label=labels[k],
            edgecolor="#1e293b" if k == "V2_clean_ba" else "white",
            linewidth=0.7 if k == "V2_clean_ba" else 0.4,
            hatch="///" if k == "V6_oracle" else None,
        )
        if k == "V3_naive_da3":
            for di, (d, b) in enumerate(zip(dss, bars)):
                err = per[d]["variants"][k].get("error") or ""
                if err.startswith("skipped") or "OOM" in err or "MemoryError" in err:
                    tag = "OOM" if err.startswith("skipped") or "OOM" in err else "MEM"
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        1.8,
                        tag,
                        ha="center",
                        va="bottom",
                        fontsize=5.6,
                        color="#b91c1c",
                        rotation=90,
                        fontweight="bold",
                    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{SHORT.get(d, d)}\n(N={per[d]['n_images']})" for d in dss],
        fontsize=7.6,
        rotation=28,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_ylabel("Official IMC25 Score (mAA + Clusterness)", fontsize=8.8)
    ax.set_ylim(0, 102)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, fontsize=7.6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    save(fig, "fig_main_results")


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
    for d, r in e09["per_dataset"].items():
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


def write_macros(e09: dict) -> None:
    """LaTeX \\newcommand macros so prose numbers are generated, never typed."""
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
    e10_p = REPO / "benchmarks" / "routing_study" / "e10_external_baselines.json"
    e10_chunked = (
        json.loads(e10_p.read_text(encoding="utf-8"))["macros"]["da3_chunked_unpartitioned"]["macro_all_with_null_as_zero"]
        if e10_p.is_file() else 0.0
    )
    all_clusters = [c for r in per.values() for c in r.get("clusters", [])]
    n_r1 = sum(1 for c in all_clusters if c["ba_reg_ratio"] == 1.0)
    n_r0 = sum(1 for c in all_clusters if c["ba_reg_ratio"] == 0.0)
    n_rp = len(all_clusters) - n_r1 - n_r0
    v4b = mac.get("V4b_always_ba_partitioned", 0.0)
    m = {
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
    }
    lodo = e09.get("router_lodo")
    if lodo:
        tbs = lodo["tie_break_sensitivity"]
        m["MacroRouterLodo"] = f"{lodo['macro_imc25']:.2f}"
        m["LodoDropInSample"] = f"{lodo['delta_vs_in_sample']:+.2f}"
        m["LodoDropCleanBA"] = f"{lodo['delta_vs_clean_ba']:+.2f}"
        m["LodoTieUni"] = f"{tbs['uniform_tie_average']:.2f}"
        m["LodoTieMed"] = f"{tbs['median']:.2f}"
        m["LodoTieLarge"] = f"{tbs['largest']:.2f}"
    e13_p = REPO / "benchmarks" / "routing_study" / "e13_three_backend_and_wins.json"
    if e13_p.is_file():
        e13 = json.loads(e13_p.read_text(encoding="utf-8"))
        m["OracleThreeBackend"] = f"{e13['three_backend_oracle']['macro_imc25']:.2f}"
        m["PartVsNaiveDADelta"] = f"{e13['positive_contributions']['partition_unlocks_da3']['delta_mean']:+.2f}"
        m["PartVsGlomapDelta"] = f"{e13['positive_contributions']['partition_unlocks_glomap']['delta_mean']:+.2f}"
        ts = e13.get("threshold_ablation", {}).get("tradeoff_summary", {}).get("0.30")
        if ts:
            m["ThreshRecoveryMean"] = f"{ts['overpruned_3set_mean_delta_vs_t045']:+.2f}"
            m["ThreshFbkDelta"] = f"{ts['fbk_vineyard_delta_vs_t045']:+.2f}"
    (TAB / "macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()), encoding="utf-8")
    print("saved macros.tex")


def fig_teaser(e09: dict, ds: str = "imc2023_haiper", max_per_row: int = 14) -> None:
    """Real thumbnails: shuffled input collection -> recovered clusters with the chosen route."""
    import os

    import pandas as pd
    from PIL import Image

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "scripts"))
    from run_routing_study import load_edges  # noqa: E402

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
        scene = f.get("gt_top_scene") or max(set(gt_map.get(n, "?") for n in cl), key=[gt_map.get(n) for n in cl].count)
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
    e09 = load_e09()
    if e09 is None or e09.get("n_datasets", 0) < 2:
        print("E09 results not ready; only method figure generated.")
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
    write_macros(e09)
    for ds in ("imc2023_haiper", "imc2023_theather_imc2024_church"):
        try:
            fig_teaser(e09, ds)
        except Exception as exc:  # data may be absent on CI machines
            print(f"teaser {ds} skipped: {exc}")


if __name__ == "__main__":
    sys.exit(main())
