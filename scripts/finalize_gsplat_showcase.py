"""Package official gsplat 1.5.3 showcase outputs into repo assets, page block JSON, and LaTeX macros."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--clean-dir",
        type=Path,
        default=Path(os.environ.get("SPATIAL_IMC_GSPLAT_CLEAN", str(REPO / "runs" / "gsplat_clean"))),
    )
    ap.add_argument(
        "--naive-dir",
        type=Path,
        default=Path(os.environ.get("SPATIAL_IMC_GSPLAT_NAIVE", str(REPO / "runs" / "gsplat_naive"))),
    )
    args = ap.parse_args()

    mc = json.loads((args.clean_dir / "metrics.json").read_text(encoding="utf-8"))
    mn = json.loads((args.naive_dir / "metrics.json").read_text(encoding="utf-8"))

    assets = REPO / "docs" / "assets"
    media = REPO / "docs" / "media"
    bench = REPO / "benchmarks" / "routing_study"
    tables = REPO / "docs" / "report" / "tables"
    for d in (assets, media, bench, tables):
        d.mkdir(parents=True, exist_ok=True)

    shutil.copy2(args.clean_dir / "heldout_gt.png", assets / "gsplat_fountain_gt.png")
    shutil.copy2(args.clean_dir / "heldout_render.png", assets / "gsplat_fountain_render.png")
    shutil.copy2(args.naive_dir / "heldout_render.png", assets / "gsplat_naive_render.png")
    shutil.copy2(args.clean_dir / "flythrough.mp4", media / "fountain_gsplat.mp4")

    # Prefer apples-to-apples primary held-out view (same camera across both runs)
    pc = float(mc.get("primary_heldout_psnr_db", mc["test_psnr_db"]))
    sc = float(mc.get("primary_heldout_ssim", mc["test_ssim"]))
    pn = float(mn.get("primary_heldout_psnr_db", mn["test_psnr_db"]))
    sn = float(mn.get("primary_heldout_ssim", mn["test_ssim"]))
    view_name = mc.get("primary_heldout_view", "fountain_image_000.png")
    w, h = mc["resolution"]
    dp = pc - pn

    # Save canonical summary JSON for experiment ledger / provenance
    summary = {
        "view": view_name,
        "resolution": [w, h],
        "iterations": mc["iterations"],
        "sh_degree": mc["sh_degree"],
        "renderer": mc["renderer"],
        "clean": mc,
        "naive": mn,
        "same_view_psnr_delta_db": round(dp, 2),
        "same_view_ssim_delta": round(sc - sn, 4),
    }
    (bench / "e08b_gsplat_showcase.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write LaTeX macros (zero hand-copied numbers in report)
    macros = {
        "GsplatIters": f"{mc['iterations']:,}".replace(",", "{,}"),
        "GsplatRes": f"{w}$\\times${h}",
        "GsplatCleanPSNR": f"{pc:.2f}",
        "GsplatCleanSSIM": f"{sc:.4f}",
        "GsplatCleanGaussians": f"{mc['final_gaussians']:,}".replace(",", "{,}"),
        "GsplatCleanSec": f"{mc['train_seconds']:.1f}",
        "GsplatNaivePSNR": f"{pn:.2f}",
        "GsplatNaiveSSIM": f"{sn:.4f}",
        "GsplatNaiveGaussians": f"{mn['final_gaussians']:,}".replace(",", "{,}"),
        "GsplatNaiveSec": f"{mn['train_seconds']:.1f}",
        "GsplatDeltaPSNR": f"{dp:+.2f}",
        "GsplatCleanAllPSNR": f"{mc['test_psnr_db']:.2f}",
        "GsplatCleanAllSSIM": f"{mc['test_ssim']:.4f}",
        "GsplatNaiveAllPSNR": f"{mn['test_psnr_db']:.2f}",
        "GsplatNaiveAllSSIM": f"{mn['test_ssim']:.4f}",
    }
    (tables / "macros_3dgs.tex").write_text(
        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n",
        encoding="utf-8",
    )

    # Academic white-page HTML block (zero dark neon cards)
    html_block = f"""
<section class="wide" id="rendering">
  <div class="col">
    <h2>Downstream 3D Gaussian Splatting</h2>
    <p>Pose benchmarks do not score rendered appearance. As an end-to-end check on <code>imc2023_haiper</code>, we train official <code>gsplat</code> (SH degree&nbsp;{mc['sh_degree']}, <code>DefaultStrategy</code> densification, {mc['iterations']:,}&nbsp;iterations at {w}&times;{h}) on both the clean separated <code>fountain</code> cluster ({mc['num_train_views']}&nbsp;train views) and the unpartitioned mixed collection ({mn['num_train_views']}&nbsp;train views), holding out the exact same camera view (<code>{view_name}</code>).</p>
    <p>On that shared held-out view, clean separation reaches <b>{pc:.2f}&nbsp;dB PSNR / {sc:.4f}&nbsp;SSIM</b> ({mc['final_gaussians']:,}&nbsp;Gaussians, {mc['train_seconds']:.1f}&nbsp;s) versus <b>{pn:.2f}&nbsp;dB / {sn:.4f}</b> ({mn['final_gaussians']:,}&nbsp;Gaussians, {mn['train_seconds']:.1f}&nbsp;s) for the unpartitioned input&mdash;a gain of <b>{dp:+.2f}&nbsp;dB</b> from multi-scene separation alone. Across all held-out views in each run: clean {mc['test_psnr_db']:.2f}&nbsp;dB / {mc['test_ssim']:.4f}&nbsp;SSIM vs. naive {mn['test_psnr_db']:.2f}&nbsp;dB / {mn['test_ssim']:.4f}&nbsp;SSIM.</p>
  </div>
  <div class="pair">
    <figure>
      <div class="compare" style="--ar:{w}/{h}">
        <img src="assets/gsplat_naive_render.png" alt="Unpartitioned mixed 3DGS render">
        <img class="top" src="assets/gsplat_fountain_render.png" alt="Clean routed 3DGS render">
        <div class="handle"></div>
        <span class="lab l">Clean routed ({pc:.2f} dB)</span>
        <span class="lab r">Naive mixed ({pn:.2f} dB)</span>
        <input type="range" min="0" max="100" value="50" aria-label="Compare clean routed vs naive mixed render">
      </div>
      <figcaption>Drag to compare the exact same held-out view (<code>{view_name}</code>): clean routed cluster vs. unpartitioned mixed dump, identical optimizer and iteration budget.</figcaption>
    </figure>
    <figure>
      <div class="compare" style="--ar:{w}/{h}">
        <img src="assets/gsplat_fountain_gt.png" alt="Ground truth held-out image">
        <img class="top" src="assets/gsplat_fountain_render.png" alt="Clean routed 3DGS render">
        <div class="handle"></div>
        <span class="lab l">3DGS render</span>
        <span class="lab r">Ground truth</span>
        <input type="range" min="0" max="100" value="50" aria-label="Compare clean 3DGS render vs ground truth">
      </div>
      <figcaption>Same held-out view against the original photograph. No post-processing or colour matching applied.</figcaption>
    </figure>
  </div>
  <figure style="max-width:720px;margin:28px auto 0">
    <video controls muted loop playsinline preload="metadata" poster="assets/gsplat_fountain_render.png">
      <source src="media/fountain_gsplat.mp4" type="video/mp4">
    </video>
    <figcaption>Smooth SLERP camera-ring flythrough rendered from the clean routed <code>gsplat</code> model ({mc['final_gaussians']:,}&nbsp;Gaussians, {w}&times;{h}, H.264).</figcaption>
  </figure>
</section>
"""
    (bench / "gsplat_page_block.json").write_text(
        json.dumps({"html": html_block, "summary_json": "benchmarks/routing_study/e08b_gsplat_showcase.json"}, indent=2),
        encoding="utf-8",
    )
    print("Wrote assets, e08b_gsplat_showcase.json, gsplat_page_block.json, macros_3dgs.tex")


if __name__ == "__main__":
    main()
