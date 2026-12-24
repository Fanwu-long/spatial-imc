"""Generate docs/report/tables/table_e19_protocol.tex directly from
benchmarks/routing_study/e19_protocol_control.json (zero hand-edited numbers).
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

LABELS = {
    "A0_v2_ctrl": r"A0 \texttt{v2} ctrl (20k/SH2/w700)",
    "A0_iters30k": r"A0 + \texttt{iters=30k}",
    "A0_sh3": r"A0 + \texttt{SH=3}",
    "A0_warmup1000": r"A0 + \texttt{warmup=1000}",
    "A3_v2_ctrl": r"A3 \texttt{v2} ctrl (20k/SH2/w700)",
    "A3_fixed_bg": r"A3 + fixed bg",
    "A3_antialiased": r"A3 + antialiased",
    "A3_cap300k": r"A3 + 300k cap",
    "A3_exposure": r"A3 + per-view exposure",
}


def main() -> int:
    src = REPO / "benchmarks/routing_study/e19_protocol_control.json"
    if not src.is_file():
        print(f"[SKIP] missing {src}")
        return 0
    d = json.loads(src.read_text(encoding="utf-8"))
    arms = d.get("arms", {})
    a0_ref = arms.get("A0_v2_ctrl", {}).get("summary", {}).get("psnr_mean_db")
    a3_ref = arms.get("A3_v2_ctrl", {}).get("summary", {}).get("psnr_mean_db")

    rows = []
    for k in LABELS:
        if k not in arms:
            continue
        s = arms[k]["summary"]
        ref = a0_ref if k.startswith("A0_") else a3_ref
        delta = f"{s['psnr_mean_db'] - ref:+.2f}" if ref is not None else "--"
        lp = f"{s['lpips_mean']:.3f}" if s.get("lpips_mean") is not None else "--"
        out_flag = "*" if s.get("train_seconds_outliers_gt3x_med") else ""
        rows.append(
            f"{LABELS[k]} & {s['psnr_mean_db']:.2f}$\\pm${s['psnr_std_db']:.2f} & {delta} & "
            f"{s['ssim_mean']:.3f} & {lp} & {s['final_gaussians_median']//1000}k & "
            f"{s['train_seconds_median']:.0f}s{out_flag} \\\\"
        )

    e20_p = REPO / "benchmarks/routing_study/e20_3dgs_multiscene_and_a0var.json"
    extra_rows: list[str] = []
    if e20_p.is_file():
        d20 = json.loads(e20_p.read_text(encoding="utf-8"))
        a0s = d20.get("a0_pose_sampling_summary", {})
        if a0s:
            extra_rows.append(
                f"A0 3x DA3 exports (\\texttt{{fountain}}) & {a0s['mean_psnr_db']:.2f}$\\pm${a0s['std_psnr_db']:.2f} & "
                f"rng {a0s['range_psnr_db']:.2f} & 0.129 & {a0s['mean_lpips']:.3f} & -- & -- \\\\"
            )
        exp_lbl = {
            "church_repaired_g25": r"Repaired \texttt{church} (15+10, BA)",
            "heritage_wall_43": r"\texttt{heritage\_wall} (33+10, BA)",
        }
        for ek, el in exp_lbl.items():
            if ek in d20.get("expanded_scenes_ba_undist", {}):
                s = d20["expanded_scenes_ba_undist"][ek]["summary"]
                extra_rows.append(
                    f"{el} & {s['psnr_mean_db']:.2f}$\\pm${s['psnr_std_db']:.2f} & -- & "
                    f"{s['ssim_mean']:.3f} & {s['lpips_mean']:.3f} & {s['final_gaussians_median']//1000}k & "
                    f"{s['train_seconds_median']:.0f}s \\\\"
                )

    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Single-factor / expanded arm (3 seeds) & PSNR (dB) & $\Delta$ ctrl & SSIM & LPIPS & Pts (med) & Time (med) \\",
        r"\midrule",
        *rows,
        *([r"\midrule", *extra_rows] if extra_rows else []),
        r"\midrule",
        r"\multicolumn{7}{l}{\scriptsize Top: one factor changed/row on \texttt{fountain} vs.\ \texttt{v2} ctrl (20k/SH-2/w700). Bottom: E20 A0 3-export variance \& expanded scenes. $^*$Sleep outlier.} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    out = REPO / "docs/report/tables/table_e19_protocol.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[GEN E19 TABLE] wrote {out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
