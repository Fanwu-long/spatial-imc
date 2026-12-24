"""Generate LaTeX tables for E21 (Unseen ETH3D OOD) and E22 (Fold-Guarded IMC25) directly from JSON."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TBL_DIR = REPO / "docs" / "report" / "tables"


def main() -> None:
    TBL_DIR.mkdir(parents=True, exist_ok=True)

    # E21 OOD table
    e21 = json.loads((REPO / "benchmarks/routing_study/e21_eth3d_ood.json").read_text(encoding="utf-8"))
    short = {
        "eth3d_doppelganger_relief": r"\texttt{doppelganger\_relief}",
        "eth3d_architecture_courtyard": r"\texttt{architecture\_courtyard}",
        "eth3d_indoor_outdoor_4scene": r"\texttt{indoor\_outdoor\_4scene}",
    }
    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Unseen ETH3D Collection & $N$ & Pur. & OOD & V0 & V1 & V2 & V3$\to$V4 & V5 \\",
        r"\midrule",
    ]
    for ck, cd in e21["per_collection"].items():
        v = cd["variants"]
        p = cd["partition"]
        lines.append(
            f"{short[ck]} & {cd['dump_stats']['total_images']} & {p['weighted_purity']*100:.1f}\\% & "
            f"{p['gt_outliers_rejected']}/{p['gt_outliers']} & "
            f"{v['V0_colmap_sift']['imc25']:.1f} & {v['V1_unpruned_ba']['imc25']:.1f} & "
            f"{v['V2_clean_ba']['imc25']:.1f} & {v['V3_naive_da3']['imc25']:.1f}$\\to${v['V4_partition_da3']['imc25']:.1f} & "
            f"\\textbf{{{v['V5_router']['imc25']:.1f}}} \\\\"
        )
    m = e21["macro_imc25"]
    s = e21["summary"]
    lines.extend([
        r"\midrule",
        f"\\textbf{{Macro (3 unseen sets)}} & {e21['dataset_source']['total_images']} & {s['mean_weighted_purity']*100:.1f}\\% & "
        f"\\textbf{{{s['total_ood_outliers_rejected']}/{s['total_ood_outliers']}}} & "
        f"{m['V0_colmap_sift']:.2f} & {m['V1_unpruned_ba']:.2f} & {m['V2_clean_ba']:.2f} & "
        f"{m['V3_naive_da3']:.2f}$\\to$\\textbf{{{m['V4_partition_da3']:.2f}}} & \\textbf{{{m['V5_router']:.2f}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    p21 = TBL_DIR / "table_e21_ood.tex"
    p21.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", p21)

    # E22 Fold-Guarded IMC25 table
    e22 = json.loads((REPO / "benchmarks/routing_study/e22_fold_guarded_imc25.json").read_text(encoding="utf-8"))
    mc = e22["macros"]
    b_ba = e22["paired_bootstrap"]["fold_guarded_ba_vs_v2_clean_ba"]
    b_rt = e22["paired_bootstrap"]["fold_guarded_collapse_router_vs_v2_clean_ba"]
    lines2 = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Pipeline (13 IMC25 sets, $t=1$) & Macro & $\Delta$ V2 & Sign $p$ & W/L/T & Trigger \\",
        r"\midrule",
        f"V2 Clean BA (E09 baseline) & {mc['V2_clean_ba']:.2f} & $+0.00$ & -- & -- & none \\\\",
        f"V2 + E22 Fold Guard ($K$=all, in-sample cal.) & \\textbf{{{mc['V2_fold_guarded_clean_ba']:.2f}}} & "
        f"\\textbf{{{b_ba['delta_mean']:+.2f}}} & {b_ba['sign_test_p_two_sided']:.2f} & "
        f"{b_ba['n_improved']}/{b_ba['n_hurt']}/{b_ba['n_tied']} & fold flag \\\\",
        f"V2 + E22 Guard + Collapse DA3 & \\textbf{{{mc['V5_fold_guarded_collapse_router']:.2f}}} & "
        f"\\textbf{{{b_rt['delta_mean']:+.2f}}} & {b_rt['sign_test_p_two_sided']:.2f} & "
        f"{b_rt['n_improved']}/{b_rt['n_hurt']}/{b_rt['n_tied']} & $\\rho_{{\\text{{ds}}}}<0.40$ \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    p22 = TBL_DIR / "table_e22_fold_guarded.tex"
    p22.write_text("\n".join(lines2) + "\n", encoding="utf-8")
    print("wrote", p22)


if __name__ == "__main__":
    main()
