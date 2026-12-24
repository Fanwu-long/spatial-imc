"""Package multi-scene official gsplat 1.5.3 side-by-side comparisons into docs assets, page block & LaTeX macros."""
from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
import shutil

REPO = Path(__file__).resolve().parents[2]

SCENES = [
    ("fountain", "Fountain (23 views)", "imc2023_haiper", "54 mixed views (fountain + bike + chairs)"),
    ("church", "Church (50 views)", "imc2023_theather_imc2024_church", "76 mixed views (church + theater)"),
    ("baalshamin", "Baalshamin (49 views, mixed-aspect)", "imc2024_dioscuri_baalshamin", "60 mixed views (baalshamin + dioscuri + outliers)"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("SPATIAL_IMC_GSPLAT_ROOT", str(REPO / "runs" / "gsplat_sbs"))),
    )
    ap.add_argument(
        "--v2-protocol",
        action="store_true",
        help="Write >=10-view / 20k-iter / LPIPS results into e08b_gsplat_showcase.json['v2_protocol'] without modifying legacy v1 fields.",
    )
    ap.add_argument(
        "--default-iters",
        type=int,
        default=20000,
    )
    ap.add_argument(
        "--default-num-test-views",
        type=int,
        default=10,
    )
    args = ap.parse_args()

    assets = REPO / "docs" / "assets"
    media = REPO / "docs" / "media"
    bench = REPO / "benchmarks" / "routing_study"
    tables = REPO / "docs" / "report" / "tables"
    for d in (assets, media, bench, tables):
        d.mkdir(parents=True, exist_ok=True)

    if args.v2_protocol:
        e08b_path = bench / "e08b_gsplat_showcase.json"
        existing = json.loads(e08b_path.read_text(encoding="utf-8")) if e08b_path.is_file() else {}
        v2_scenes = {}
        for key, label, dataset, naive_desc in SCENES:
            d = args.root / key
            mp = d / "metrics.json"
            if not mp.is_file():
                continue
            m = json.loads(mp.read_text(encoding="utf-8"))
            if m["clean"]["init_gaussians"] != m["naive"]["init_gaussians"]:
                raise RuntimeError(
                    f"Refusing unequal init_gaussians on {key}: "
                    f"clean={m['clean']['init_gaussians']} vs naive={m['naive']['init_gaussians']}"
                )
            m["label"] = label
            m["dataset"] = dataset
            m["naive_desc"] = naive_desc
            v2_scenes[key] = m
        if not v2_scenes:
            raise RuntimeError(f"No v2 scene metrics found under {args.root}")
        vals = list(v2_scenes.values())
        lp_c = [m["clean"]["test_lpips"] for m in vals if m["clean"].get("test_lpips") is not None]
        lp_n = [m["naive"]["test_lpips"] for m in vals if m["naive"].get("test_lpips") is not None]
        avg_c_psnr = round(sum(m["clean"]["test_psnr_db"] for m in vals) / len(vals), 2)
        avg_n_psnr = round(sum(m["naive"]["test_psnr_db"] for m in vals) / len(vals), 2)
        avg_dp = round(sum(m["psnr_delta_db"] for m in vals) / len(vals), 2)
        avg_c_ssim = round(sum(m["clean"]["test_ssim"] for m in vals) / len(vals), 4)
        avg_n_ssim = round(sum(m["naive"]["test_ssim"] for m in vals) / len(vals), 4)
        avg_c_lpips = round(sum(lp_c) / len(lp_c), 4) if lp_c else None
        avg_n_lpips = round(sum(lp_n) / len(lp_n), 4) if lp_n else None
        existing["v2_protocol"] = {
            "iterations": vals[0]["iterations"],
            "num_test_views_requested": vals[0].get("num_test_views_requested", args.default_num_test_views),
            "lpips_backend": vals[0].get("lpips_backend"),
            "equal_init_verified": all(m["clean"]["init_gaussians"] == m["naive"]["init_gaussians"] for m in vals),
            "n_scenes": len(v2_scenes),
            "mean_clean_psnr_db": avg_c_psnr,
            "mean_naive_psnr_db": avg_n_psnr,
            "mean_psnr_delta_db": avg_dp,
            "mean_clean_ssim": avg_c_ssim,
            "mean_naive_ssim": avg_n_ssim,
            "mean_clean_lpips": avg_c_lpips,
            "mean_naive_lpips": avg_n_lpips,
            "scenes": v2_scenes,
        }
        e08b_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        # Also refresh macros_3dgs.tex and table_3dgs.tex from the canonical v2_protocol!
        first_m = vals[0]
        macros = {
            "GsplatNumScenes": str(len(vals)),
            "GsplatIters": f"{first_m['iterations']:,}".replace(",", "{,}"),
            "GsplatNumTestViews": str(first_m.get("num_test_views_requested", args.default_num_test_views)),
            "GsplatVideoSec": f"{first_m['video_seconds']:.0f}",
            "GsplatMeanCleanPSNR": f"{avg_c_psnr:.2f}",
            "GsplatMeanNaivePSNR": f"{avg_n_psnr:.2f}",
            "GsplatMeanCleanSSIM": f"{avg_c_ssim:.4f}",
            "GsplatMeanNaiveSSIM": f"{avg_n_ssim:.4f}",
            "GsplatMeanDeltaPSNR": f"{avg_dp:+.2f}",
            "GsplatMeanCleanLPIPS": f"{avg_c_lpips:.4f}" if avg_c_lpips is not None else "n/a",
            "GsplatMeanNaiveLPIPS": f"{avg_n_lpips:.4f}" if avg_n_lpips is not None else "n/a",
        }
        (tables / "macros_3dgs.tex").write_text(
            "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n",
            encoding="utf-8",
        )
        tlines = [
            r"\begin{tabular}{lrrrrrrr}",
            r"\toprule",
            r"Scene & Clean $V$ & Naive $V$ & Init $N$ & Clean PSNR & Naive PSNR & $\Delta$PSNR & SSIM (C/N) \\",
            r"\midrule",
        ]
        for k, m in v2_scenes.items():
            c, n = m["clean"], m["naive"]
            tlines.append(
                f"{k.capitalize()} & {c['num_train_views']}+{c['num_test_views']} & "
                f"{n['num_train_views']}+{n['num_test_views']} & {c['init_gaussians']//1000}k & "
                f"{c['test_psnr_db']:.2f} & {n['test_psnr_db']:.2f} & "
                f"{m['psnr_delta_db']:+.2f} & {c['test_ssim']:.3f}/{n['test_ssim']:.3f} \\\\"
            )
        tlines += [
            r"\midrule",
            f"Mean ({len(vals)} scenes) & -- & -- & -- & {avg_c_psnr:.2f} & {avg_n_psnr:.2f} & "
            f"{avg_dp:+.2f} & {avg_c_ssim:.3f}/{avg_n_ssim:.3f} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
        ]
        (tables / "table_3dgs.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")
        print(f"Packaged v2_protocol ({len(v2_scenes)} scenes) -> {e08b_path}, macros_3dgs.tex, table_3dgs.tex (v1 fields preserved)")
        return

    items = []
    for key, label, dataset, naive_desc in SCENES:
        d = args.root / key
        mp = d / "metrics.json"
        if not mp.is_file():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        shutil.copy2(d / "compare.mp4", media / f"sbs_{key}.mp4")
        shutil.copy2(d / "heldout_gt.png", assets / f"sbs_{key}_gt.png")
        shutil.copy2(d / "heldout_clean.png", assets / f"sbs_{key}_clean.png")
        shutil.copy2(d / "heldout_naive.png", assets / f"sbs_{key}_naive.png")
        m["compare_mp4"] = f"docs/media/sbs_{key}.mp4"
        m["label"] = label
        m["dataset"] = dataset
        m["naive_desc"] = naive_desc
        items.append((key, m))

    if not items:
        raise RuntimeError(f"No completed scene metrics found under {args.root}")

    e08b_path = bench / "e08b_gsplat_showcase.json"
    summary: dict = {"n_scenes": len(items), "scenes": {k: m for k, m in items}}
    if e08b_path.is_file():
        prev = json.loads(e08b_path.read_text(encoding="utf-8"))
        if "v2_protocol" in prev:
            summary["v2_protocol"] = prev["v2_protocol"]
    e08b_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Compute macro averages across the multi-scene 3DGS evaluation
    avg_c_psnr = sum(m["clean"]["test_psnr_db"] for _, m in items) / len(items)
    avg_n_psnr = sum(m["naive"]["test_psnr_db"] for _, m in items) / len(items)
    avg_c_ssim = sum(m["clean"]["test_ssim"] for _, m in items) / len(items)
    avg_n_ssim = sum(m["naive"]["test_ssim"] for _, m in items) / len(items)
    avg_dp = avg_c_psnr - avg_n_psnr
    first_k, first_m = items[0]

    # Write LaTeX macros
    macros = {
        "GsplatNumScenes": str(len(items)),
        "GsplatIters": f"{first_m['iterations']:,}".replace(",", "{,}"),
        "GsplatVideoSec": f"{first_m['video_seconds']:.0f}",
        "GsplatMeanCleanPSNR": f"{avg_c_psnr:.2f}",
        "GsplatMeanNaivePSNR": f"{avg_n_psnr:.2f}",
        "GsplatMeanCleanSSIM": f"{avg_c_ssim:.4f}",
        "GsplatMeanNaiveSSIM": f"{avg_n_ssim:.4f}",
        "GsplatMeanDeltaPSNR": f"{avg_dp:+.2f}",
    }
    (tables / "macros_3dgs.tex").write_text(
        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n",
        encoding="utf-8",
    )

    # Write LaTeX table for the 3-scene 3DGS comparison
    tlines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Scene (dataset) & Clean $V$ & Naive $V$ & Clean PSNR & Naive PSNR & $\Delta$PSNR & Clean / Naive SSIM \\",
        r"\midrule",
    ]
    for k, m in items:
        c, n = m["clean"], m["naive"]
        tlines.append(
            f"{k.capitalize()} & {c['num_train_views']}+{c['num_test_views']} & "
            f"{n['num_train_views']}+{n['num_test_views']} & "
            f"{c['test_psnr_db']:.2f} & {n['test_psnr_db']:.2f} & "
            f"{m['psnr_delta_db']:+.2f} & {c['test_ssim']:.3f} / {n['test_ssim']:.3f} \\\\"
        )
    tlines += [
        r"\midrule",
        f"Mean ({len(items)} scenes) & -- & -- & {avg_c_psnr:.2f} & {avg_n_psnr:.2f} & "
        f"{avg_dp:+.2f} & {avg_c_ssim:.3f} / {avg_n_ssim:.3f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (tables / "table_3dgs.tex").write_text("\n".join(tlines) + "\n", encoding="utf-8")

    # Build HTML switcher buttons + table + side-by-side video + interactive drag sliders
    btns = []
    rows_html = []
    for idx, (k, m) in enumerate(items):
        c, n = m["clean"], m["naive"]
        w, h = m["resolution"]
        cap = (
            f"{m['label']}: slow {m['video_seconds']:.0f} s side-by-side flythrough. "
            f"Left: {m['naive_desc']} ({n['test_psnr_db']:.2f} dB / SSIM {n['test_ssim']:.3f}). "
            f"Right: Spatial-IMC da3_unposed ({c['test_psnr_db']:.2f} dB / SSIM {c['test_ssim']:.3f})."
        )
        dcap = f"Drag to compare shared held-out view ({m['primary_view']}) under identical {m['iterations']:,}-iteration gsplat optimization."
        btns.append(
            f'<button type="button" aria-pressed="{"true" if idx == 0 else "false"}" '
            f'data-src="media/sbs_{k}.mp4" '
            f'data-poster="assets/sbs_{k}_clean.png" '
            f'data-cap="{html.escape(cap)}" '
            f'data-clean="assets/sbs_{k}_clean.png" '
            f'data-naive="assets/sbs_{k}_naive.png" '
            f'data-gt="assets/sbs_{k}_gt.png" '
            f'data-ar="{w}/{h}" '
            f'data-lblc="da3_unposed ({c["test_psnr_db"]:.1f} dB)" '
            f'data-lbln="Naive mixed ({n["test_psnr_db"]:.1f} dB)" '
            f'data-dcap="{html.escape(dcap)}">{html.escape(m["label"])}</button>'
        )
        rows_html.append(
            f"<tr><td>{html.escape(m['label'])}</td>"
            f"<td>{c['num_train_views']}+{c['num_test_views']}</td>"
            f"<td>{n['num_train_views']}+{n['num_test_views']}</td>"
            f'<td class="best">{c["test_psnr_db"]:.2f} dB / {c["test_ssim"]:.3f}</td>'
            f'<td>{n["test_psnr_db"]:.2f} dB / {n["test_ssim"]:.3f}</td>'
            f'<td class="best">{m["psnr_delta_db"]:+.2f} dB</td></tr>'
        )

    w0, h0 = first_m["resolution"]
    c0, n0 = first_m["clean"], first_m["naive"]
    cap0 = (
        f"{first_m['label']}: slow {first_m['video_seconds']:.0f} s side-by-side flythrough. "
        f"Left: {first_m['naive_desc']} ({n0['test_psnr_db']:.2f} dB / SSIM {n0['test_ssim']:.3f}). "
        f"Right: Spatial-IMC da3_unposed ({c0['test_psnr_db']:.2f} dB / SSIM {c0['test_ssim']:.3f})."
    )
    dcap0 = f"Drag to compare shared held-out view ({first_m['primary_view']}) under identical {first_m['iterations']:,}-iteration gsplat optimization."

    html_block = f"""
<section class="wide" id="rendering">
  <div class="col">
    <h2>Downstream 3D Gaussian Splatting ({len(items)} scenes)</h2>
    <p>Pose benchmarks do not score rendered appearance. Across {len(items)} distinct multi-scene IMC25 collections, we train official <code>gsplat</code> (SH degree&nbsp;{first_m['sh_degree']}, <code>DefaultStrategy</code> densification, anisotropy regularization, {first_m['iterations']:,}&nbsp;iterations) on both the separated clean cluster and the unpartitioned mixed collection, evaluating both on the exact same held-out camera views. Across all {len(items)} scenes, multi-scene separation lifts mean held-out PSNR from <b>{avg_n_psnr:.2f}&nbsp;dB</b> to <b>{avg_c_psnr:.2f}&nbsp;dB</b> (<b>{avg_dp:+.2f}&nbsp;dB</b>) and SSIM from <b>{avg_n_ssim:.3f}</b> to <b>{avg_c_ssim:.3f}</b>.</p>
  </div>
  <div class="col" style="margin-bottom:6px">
    <div class="seg" data-seg="sbs-vid">{"".join(btns)}</div>
  </div>
  <figure id="sbs-vid" style="max-width:1040px;margin:0 auto">
    <video controls muted loop playsinline preload="metadata" poster="assets/sbs_{first_k}_clean.png" src="media/sbs_{first_k}.mp4"></video>
    <figcaption id="sbs-vid-cap">{html.escape(cap0)}</figcaption>
  </figure>
  <div class="pair" style="max-width:1040px;margin:28px auto 0">
    <figure>
      <div class="compare" id="cmp-cn" style="--ar:{w0}/{h0}">
        <img src="assets/sbs_{first_k}_naive.png" alt="Unpartitioned naive 3DGS render">
        <img class="top" src="assets/sbs_{first_k}_clean.png" alt="Spatial-IMC da3_unposed 3DGS render">
        <div class="handle"></div>
        <span class="lab l">da3_unposed ({c0['test_psnr_db']:.1f} dB)</span>
        <span class="lab r">Naive mixed ({n0['test_psnr_db']:.1f} dB)</span>
        <input type="range" min="0" max="100" value="50" aria-label="Compare da3_unposed vs naive mixed render">
      </div>
      <figcaption id="cmp-cap">{html.escape(dcap0)}</figcaption>
    </figure>
    <figure>
      <div class="compare" id="cmp-cg" style="--ar:{w0}/{h0}">
        <img src="assets/sbs_{first_k}_gt.png" alt="Ground truth held-out image">
        <img class="top" src="assets/sbs_{first_k}_clean.png" alt="Spatial-IMC da3_unposed 3DGS render">
        <div class="handle"></div>
        <span class="lab l">Clean 3DGS</span>
        <span class="lab r">Ground truth</span>
        <input type="range" min="0" max="100" value="50" aria-label="Compare clean 3DGS render vs ground truth">
      </div>
      <figcaption>da3_unposed render against the original photograph. No post-processing or colour matching applied.</figcaption>
    </figure>
  </div>
  <div style="max-width:1040px;margin:24px auto 0">
    <div class="tbl-wrap"><table>
      <thead><tr><th>Scene</th><th>Clean (tr+te)</th><th>Naive (tr+te)</th><th>Clean PSNR / SSIM</th><th>Naive PSNR / SSIM</th><th>&Delta;PSNR</th></tr></thead>
      <tbody>{"".join(rows_html)}</tbody>
      <tfoot><tr><td>Mean ({len(items)} scenes)</td><td>&ndash;</td><td>&ndash;</td><td>{avg_c_psnr:.2f} dB / {avg_c_ssim:.3f}</td><td>{avg_n_psnr:.2f} dB / {avg_n_ssim:.3f}</td><td>{avg_dp:+.2f} dB</td></tr></tfoot>
    </table></div>
  </div>
</section>
"""
    (bench / "gsplat_page_block.json").write_text(
        json.dumps({"html": html_block, "summary_json": "benchmarks/routing_study/e08b_gsplat_showcase.json"}, indent=2),
        encoding="utf-8",
    )
    print(f"Packaged {len(items)} scenes -> e08b_gsplat_showcase.json, gsplat_page_block.json, macros_3dgs.tex, table_3dgs.tex")


if __name__ == "__main__":
    main()
