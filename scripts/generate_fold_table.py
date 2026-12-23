"""Generate docs/report/tables/table_fold_audit.tex directly from JSON (zero hand-edited numbers)."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _esc(s: str) -> str:
    return s.replace("_", r"\_")


def _short(ds: str) -> str:
    m = {
        "imc2023_theather_imc2024_church": "theater+church",
        "imc2024_dioscuri_baalshamin": "dioscuri+baalsh.",
        "pt_brandenburg_british_buckingham": "brandenburg+",
        "pt_piazzasanmarco_grandplace": "sanmarco+",
        "pt_sacrecoeur_trevi_tajmahal": "sacrecoeur+",
        "pt_stpeters_stpauls": "stpeters+",
    }
    return m.get(ds, ds)


def main() -> int:
    fa = json.loads((REPO / "benchmarks/routing_study/fold_audit.json").read_text(encoding="utf-8"))["per_dataset"]
    pa = json.loads((REPO / "benchmarks/routing_study/pose_audit.json").read_text(encoding="utf-8"))["clean_ba_models0"]
    fr_p = REPO / "benchmarks/routing_study/fold_repair.json"
    fr = json.loads(fr_p.read_text(encoding="utf-8"))["per_dataset"] if fr_p.is_file() else {}

    rows = []
    tot_gt_bad = 0
    tot_pred = 0
    tot_tp = 0
    for ds in sorted(fa.keys()):
        f = fa[ds]
        p = pa[ds]
        sp = f.get("spectral", {})
        gt_b = int(p.get("n_bad_images", 0))
        pred_b = int(f.get("n_folded_pred", 0))
        gt_set = set(p.get("bad_images", []))
        pr_set = set(f.get("folded_images", []))
        tp = len(gt_set & pr_set) if f.get("fold_detected") else 0
        tot_gt_bad += gt_b if f.get("fold_detected") else 0
        tot_pred += pred_b
        tot_tp += tp
        det = "YES" if f.get("fold_detected") else "no"
        after_s = "--"
        if ds in fr:
            sr = fr[ds]["repairs"]["split"]
            blr = fr[ds]["repairs"]["blacklist_k_sweep"]
            best_bl = min(
                (b["top_gt_audit"]["n_bad_images"] for b in blr if b.get("top_gt_audit") is not None),
                default=None,
            )
            sp_max = sr.get("max_n_bad_after")
            parts = []
            if sp_max is not None:
                parts.append(f"S:{sp_max}")
            if best_bl is not None:
                parts.append(f"B:{best_bl}")
            if parts:
                after_s = "/".join(parts)
        rows.append(
            f"\\texttt{{{_esc(_short(ds))}}} & {p['n_common']} & {p['median_deg']:.2f} & "
            f"{gt_b} & {f['max_loop_residual_deg']:.1f} & {sp.get('ang_gap_deg', 0.0):.1f} & "
            f"{pred_b} ({det}) & {after_s} \\\\"
        )

    dist = json.loads((REPO / "benchmarks/routing_study/pose_audit.json").read_text(encoding="utf-8"))[
        "clean_ba_median_deg_distribution"
    ]
    n_tot_bad_all = sum(int(pa[d].get("n_bad_images", 0)) for d in sorted(fa.keys()))
    n_folded_ds = sum(1 for d in fa if fa[d].get("fold_detected"))
    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Dataset (\texttt{m0}) & $n$ & Med.\ ($^\circ$) & GT bad & Max lp ($^\circ$) & $\Delta\text{ang}$ ($^\circ$) & Pred & Repaired \\",
        r"\midrule",
        *rows,
        r"\midrule",
        (
            f"\\multicolumn{{8}}{{l}}{{\\scriptsize Med.\\ dist.: min {dist['min']:.2f}$^\\circ$, "
            f"Q25 {dist['q25']:.2f}$^\\circ$, med {dist['median']:.2f}$^\\circ$, Q75 {dist['q75']:.2f}$^\\circ$, "
            f"max {dist['max']:.2f}$^\\circ$. Total GT bad={n_tot_bad_all}; fold recall={tot_tp}/{tot_gt_bad} "
            f"({100.0 * tot_tp / max(tot_gt_bad, 1):.1f}\\%) across {n_folded_ds}/13 detected datasets.}} \\\\"
        ),
        r"\multicolumn{8}{l}{\scriptsize Repaired column: S = split (\texttt{max n\_bad} across two halves), B = best blacklist $K$-sweep \texttt{m0 n\_bad}.} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    out = REPO / "docs/report/tables/table_fold_audit.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[GEN FOLD TABLE] wrote {out} ({len(rows)} rows, recall={tot_tp}/{tot_gt_bad})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
