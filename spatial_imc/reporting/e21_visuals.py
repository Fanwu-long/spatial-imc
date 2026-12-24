"""Generate E21 unseen ETH3D OOD visual walkthrough plates, benchmark chart, and downstream 3DGS renders.

Produces:
  1. ``docs/report/figures/fig_e21_ood_results.{png,pdf}``:
       6-variant IMC25 bar chart across all 3 unseen ETH3D OOD multi-scene collections.
  2. ``docs/report/figures/fig_ood_{relief,courtyard,indoor}.png``:
       3-panel end-to-end visual walkthrough per unseen OOD collection:
       (a) Shuffled raw unordered input photos,
       (b) Separated scene clusters + rejected genuine OOD distractors,
       (c) Reconstructed 3D sparse point cloud & camera frustums from Clean BA.
  3. Downstream 3DGS (``gsplat 1.5.3``, 20k iters, SH-2, fixed_bg, cap 300k, undistorted BA)
     on 3 reconstructed unseen ETH3D scenes (``courtyard``, ``kicker``, ``delivery_area``)
     PLUS crisp held-out Render vs. GT slider PNGs for ``docs/index.html`` across 5 scenes
     (``heritage_wall``, ``courtyard``, ``kicker``, ``delivery_area``, ``church_repaired``),
     recorded in ``benchmarks/routing_study/e21_ood_3dgs_showcase.json`` and plated into
     ``docs/report/figures/fig_ood_3dgs_gallery.{png,pdf}``.

All ETH3D visual derivatives are low-resolution thumbnails/renders credited to
Schops et al. (CVPR 2017, CC BY-NC-SA 4.0); no full-resolution raw ETH3D archives
are committed to the repository.
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import pycolmap

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

FIG_DIR = REPO / "docs" / "report" / "figures"
ASSETS_DIR = REPO / "docs" / "assets"
E21_JSON = REPO / "benchmarks" / "routing_study" / "e21_eth3d_ood.json"
OOD_3DGS_JSON = REPO / "benchmarks" / "routing_study" / "e21_ood_3dgs_showcase.json"


def _thumb(path: Path, size: tuple[int, int] = (140, 100)) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        fitted = ImageOps.fit(im, size, method=Image.Resampling.LANCZOS)
        return np.asarray(fitted)


def _make_mosaic(paths: list[Path], cols: int = 4, rows: int = 3, cell: tuple[int, int] = (130, 92), pad: int = 4) -> np.ndarray:
    w, h = cell
    canvas = np.full((rows * h + (rows + 1) * pad, cols * w + (cols + 1) * pad, 3), 245, dtype=np.uint8)
    for idx, p in enumerate(paths[: cols * rows]):
        r, c = divmod(idx, cols)
        y0 = pad + r * (h + pad)
        x0 = pad + c * (w + pad)
        canvas[y0 : y0 + h, x0 : x0 + w] = _thumb(p, cell)
    return canvas


def _find_best_model_for_gt_scene(models_dir: Path, manifest: dict[str, Any], target_scene: str) -> tuple[Path | None, int, float]:
    best_p, best_n, best_purity = None, 0, 0.0
    if not models_dir.is_dir():
        return None, 0, 0.0
    for mdir in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        try:
            rec = pycolmap.Reconstruction(str(mdir))
        except Exception:
            continue
        names = [img.name for img in rec.images.values()]
        if not names:
            continue
        cnt = sum(1 for n in names if manifest.get(n, {}).get("gt_scene") == target_scene)
        pur = cnt / float(len(names))
        if cnt > best_n or (cnt == best_n and pur > best_purity):
            best_p, best_n, best_purity = mdir, cnt, pur
    return best_p, best_n, best_purity


def make_ood_walkthrough_plate(col_name: str, slug: str, col_data: dict[str, Any], work_root: Path) -> Path:
    col_dir = work_root / "runs" / col_name
    img_dir = col_dir / "dump" / "images"
    meta = json.loads((col_dir / "dump" / "dump_meta.json").read_text(encoding="utf-8"))
    manifest = meta["manifest"]
    all_imgs = sorted(img_dir.glob("*.jpg"))

    fig = plt.figure(figsize=(14.0, 4.9), dpi=165, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.18, 1.05], wspace=0.14)

    # Panel 1: Shuffled Raw Input
    ax0 = fig.add_subplot(gs[0, 0])
    step = max(1, len(all_imgs) // 12)
    sample_in = all_imgs[::step][:12]
    ax0.imshow(_make_mosaic(sample_in, cols=4, rows=3))
    ax0.axis("off")
    ds = col_data["dump_stats"]
    ax0.set_title(
        f"1. Unordered Input ({ds['total_images']} shuffled photos)\n"
        f"{ds['n_gt_scenes']} unseen ETH3D scenes + {ds['n_gt_outliers']} OOD distractors",
        fontsize=9.5,
        fontweight="bold",
        pad=6,
    )

    # Panel 2: Separated Scene Clusters + Rejected Outliers
    ax1 = fig.add_subplot(gs[0, 1])
    models_dir = col_dir / "v2_clean_ba" / "models"
    targets = sorted(ds["per_scene_counts"].keys())
    palette = ["#1d4ed8", "#059669", "#7c3aed", "#d97706"]
    strip_rows = []
    labels = []
    colors = []
    for ti, sc in enumerate(targets[:4]):
        mp, cnt, pur = _find_best_model_for_gt_scene(models_dir, manifest, sc)
        if mp is not None:
            rec = pycolmap.Reconstruction(str(mp))
            c_names = sorted(img.name for img in rec.images.values())
            picks = [img_dir / c_names[int(k)] for k in np.linspace(0, len(c_names) - 1, min(4, len(c_names)), dtype=int)]
            strip_rows.append(picks)
            labels.append(f"Cluster → {sc} ({cnt}/{ds['per_scene_counts'][sc]} reg, {pur*100:.0f}% pure)")
            colors.append(palette[ti % len(palette)])
    # Add rejected OOD distractors row
    reg_all: set[str] = set()
    if models_dir.is_dir():
        for mdir in models_dir.iterdir():
            if mdir.is_dir():
                try:
                    r = pycolmap.Reconstruction(str(mdir))
                    reg_all.update(img.name for img in r.images.values())
                except Exception:
                    pass
    rej_ood = [img_dir / n for n, info in sorted(manifest.items()) if info["gt_scene"] == "outliers" and n not in reg_all]
    if rej_ood:
        strip_rows.append(rej_ood[:4])
        pdiag = col_data["partition"]
        labels.append(f"Rejected OOD distractors ({len(rej_ood)}/{ds['n_gt_outliers']} excluded from BA; part. {pdiag['gt_outliers_rejected']}/{pdiag['gt_outliers']})")
        colors.append("#dc2626")

    ax1.axis("off")
    n_rows = len(strip_rows)
    if n_rows > 0:
        sub_gs = gs[0, 1].subgridspec(n_rows, 1, hspace=0.38)
        for ri, (picks, lbl, col) in enumerate(zip(strip_rows, labels, colors)):
            sax = fig.add_subplot(sub_gs[ri, 0])
            row_img = _make_mosaic(picks, cols=4, rows=1, cell=(120, 72), pad=3)
            sax.imshow(row_img)
            sax.set_xticks([])
            sax.set_yticks([])
            for sp in sax.spines.values():
                sp.set_edgecolor(col)
                sp.set_linewidth(2.0)
            sax.set_title(lbl, fontsize=7.8, fontweight="bold", color=col, loc="left", pad=2)
    pdiag = col_data["partition"]
    ax1.set_title(
        f"2. Zero-Shot Separation (Purity {pdiag['weighted_purity']*100:.1f}%, Frag {pdiag['fragmented_gt_fraction']*100:.0f}%)",
        fontsize=9.5,
        fontweight="bold",
        pad=14,
    )

    # Panel 3: Reconstructed 3D Point Cloud + Camera Frustums of largest scene model
    ax2 = fig.add_subplot(gs[0, 2], projection="3d")
    best_model = None
    best_sz = 0
    best_sc_name = ""
    for sc in targets:
        mp, cnt, _ = _find_best_model_for_gt_scene(models_dir, manifest, sc)
        if mp is not None and cnt > best_sz:
            best_model, best_sz, best_sc_name = mp, cnt, sc
    if best_model is not None:
        rec = pycolmap.Reconstruction(str(best_model))
        C = np.asarray([-img.cam_from_world().rotation.matrix().T @ img.cam_from_world().translation for img in rec.images.values()])
        D = np.asarray([img.cam_from_world().rotation.matrix().T @ np.array([0.0, 0.0, 1.0]) for img in rec.images.values()])
        pts = np.asarray([p.xyz for p in rec.points3D.values()], dtype=np.float64)
        cols_rgb = np.asarray([p.color for p in rec.points3D.values()], dtype=np.float64) / 255.0
        med = np.median(C, axis=0)
        dist = np.linalg.norm(pts - med, axis=1)
        lim = np.percentile(dist, 92) * 1.35 + 1e-6
        keep = dist <= lim
        pts, cols_rgb = pts[keep], cols_rgb[keep]
        if len(pts) > 4500:
            sel = np.random.default_rng(42).choice(len(pts), size=4500, replace=False)
            pts, cols_rgb = pts[sel], cols_rgb[sel]
        ax2.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1.4, c=np.clip(cols_rgb, 0, 1), alpha=0.65, linewidths=0)
        span = max(float(np.ptp(C[:, 0])), float(np.ptp(C[:, 1])), float(np.ptp(C[:, 2])), 1.0)
        alen = 0.14 * span
        ax2.scatter(C[:, 0], C[:, 1], C[:, 2], s=22, c="#1d4ed8", edgecolors="white", linewidths=0.4)
        ax2.quiver(C[:, 0], C[:, 1], C[:, 2], D[:, 0] * alen, D[:, 1] * alen, D[:, 2] * alen, color="#1d4ed8", alpha=0.75, linewidth=0.9)
        rad = max(float(np.percentile(np.linalg.norm(C - med, axis=1), 95)) * 1.25, 0.5)
        ax2.set_xlim(med[0] - rad, med[0] + rad)
        ax2.set_ylim(med[1] - rad, med[1] + rad)
        ax2.set_zlim(med[2] - rad, med[2] + rad)
        ax2.view_init(elev=22, azim=-50)
        rot_info = col_data["v2_clean_ba_gt_rot_audit"].get(best_sc_name, {})
        med_deg = rot_info.get("median_deg")
        rot_txt = f"GT rot med {med_deg:.2f}°" if med_deg is not None else ""
        v2_imc = col_data["variants"]["V2_clean_ba"]["imc25"]
        ax2.set_title(
            f"3. 3D Output ({best_sc_name}: {best_sz} cams, {rec.num_points3D():,} pts)\n"
            f"Clean BA IMC25={v2_imc:.1f} | {rot_txt}",
            fontsize=9.2,
            fontweight="bold",
            pad=4,
        )
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_zticks([])
    ax2.xaxis.pane.fill = False
    ax2.yaxis.pane.fill = False
    ax2.zaxis.pane.fill = False
    ax2.grid(False)

    fig.suptitle(f"Unseen Non-IMC25 OOD Walkthrough — {col_data['label']} (ETH3D, CC BY-NC-SA 4.0)", fontsize=11.0, fontweight="bold", y=0.99)
    out = FIG_DIR / f"fig_ood_{slug}.png"
    fig.savefig(out, dpi=165, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)
    return out


def make_e21_bar_chart(e21: dict[str, Any]) -> None:
    cols = list(e21["per_collection"].keys())
    short = {
        "eth3d_doppelganger_relief": "Doppelganger Relief\n(relief + relief_2 + kicker)",
        "eth3d_architecture_courtyard": "Architecture Mix\n(courtyard + terrace + delivery)",
        "eth3d_indoor_outdoor_4scene": "4-Scene Heterogeneous\n(office + pipes + meadow + terrains)",
    }
    variants = [
        ("V0_colmap_sift", "V0 COLMAP SIFT", "#94a3b8"),
        ("V1_unpruned_ba", "V1 Unpruned BA", "#60a5fa"),
        ("V2_clean_ba", "V2 Clean BA (0-shot)", "#1d4ed8"),
        ("V3_naive_da3", "V3 Naive DA3", "#fca5a5"),
        ("V4_partition_da3", "V4 Partition + DA3", "#f59e0b"),
        ("V5_router", "V5 Router (0-shot)", "#059669"),
    ]
    x = np.arange(len(cols) + 1)
    w = 0.125
    fig, ax = plt.subplots(figsize=(11.5, 4.4), dpi=180, facecolor="white")
    for vi, (vk, vlbl, vcol) in enumerate(variants):
        vals = [e21["per_collection"][c]["variants"][vk]["imc25"] for c in cols] + [e21["macro_imc25"][vk]]
        offs = (vi - (len(variants) - 1) / 2.0) * w
        bars = ax.bar(x + offs, vals, width=w * 0.92, label=vlbl, color=vcol, edgecolor="white", linewidth=0.5)
        for b, val in zip(bars, vals):
            if val >= 2.0:
                ax.text(b.get_x() + b.get_width() / 2.0, val + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=6.8, rotation=90 if val < 25 else 0)
    ax.set_xticks(x)
    ax.set_xticklabels([short[c] for c in cols] + ["Macro Mean\n(3 unseen OOD sets)"], fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Official IMC25 Score (mAA + Clusterness)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False, fontsize=8.3)
    ax.set_title("E21 Zero-Shot Generalization on Unseen Non-IMC25 ETH3D Multi-Scene Collections (Exact Laser GT Poses)", fontsize=10.8, fontweight="bold", pad=34)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"fig_e21_ood_results.{ext}"
        fig.savefig(out, dpi=180, bbox_inches="tight")
        print("wrote", out)
    plt.close(fig)


def run_ood_3dgs_showcase(e21: dict[str, Any], work_root: Path, iters: int = 15000) -> dict[str, Any]:
    """Export 3 reconstructed unseen ETH3D scenes + heritage_wall + church_repaired to 3DGS and save Render vs GT PNGs."""
    import torch
    from spatial_imc.rendering.gsplat_compare import _patch_win_msvc_jit, _try_build_lpips
    from spatial_imc.studies.e19_protocol import _run_config
    from spatial_imc.studies.p0b_multiscene import _select_equispaced

    _patch_win_msvc_jit()
    lpips_fn, lpips_backend = _try_build_lpips(torch.device("cuda"))

    # Select 3 unseen ETH3D scenes directly from E21 v2_clean_ba reconstructions!
    ood_targets = [
        ("courtyard", "eth3d_architecture_courtyard", "ETH3D Courtyard (unseen OOD)"),
        ("delivery_area", "eth3d_architecture_courtyard", "ETH3D Delivery Area (unseen OOD)"),
        ("kicker", "eth3d_doppelganger_relief", "ETH3D Kicker (unseen OOD)"),
    ]
    scenes_out: dict[str, Any] = {}
    if OOD_3DGS_JSON.is_file():
        prev = json.loads(OOD_3DGS_JSON.read_text(encoding="utf-8"))
        scenes_out = prev.get("scenes", {})

    ws_base = work_root / "ood_3dgs_ws"
    ws_base.mkdir(parents=True, exist_ok=True)
    renders_base = work_root / "ood_3dgs_renders"
    renders_base.mkdir(parents=True, exist_ok=True)

    # 1. Unseen ETH3D reconstructed scenes
    for sc_key, col_name, label in ood_targets:
        if sc_key in scenes_out and (ASSETS_DIR / f"slider_{sc_key}_render.png").is_file() and (ASSETS_DIR / f"slider_{sc_key}_gt.png").is_file():
            print(f"[3DGS cache] {sc_key}", flush=True)
            continue
        col_dir = work_root / "runs" / col_name
        meta = json.loads((col_dir / "dump" / "dump_meta.json").read_text(encoding="utf-8"))
        mp, cnt, pur = _find_best_model_for_gt_scene(col_dir / "v2_clean_ba" / "models", meta["manifest"], sc_key)
        if mp is None or cnt < 15:
            print(f"[3DGS skip] {sc_key}: model={mp} cnt={cnt}", flush=True)
            continue
        ws_dir = ws_base / sc_key
        if not (ws_dir / "transforms.json").is_file():
            cmd = [
                sys.executable,
                str(REPO / "scripts" / "export_colmap_to_3dgs.py"),
                "--model-dir", str(mp),
                "--image-dir", str(col_dir / "dump" / "images"),
                "--out-dir", str(ws_dir),
                "--undistort",
            ]
            subprocess.run(cmd, check=True)
        tr = json.loads((ws_dir / "transforms.json").read_text(encoding="utf-8"))
        names = sorted(Path(f["file_path"]).name for f in tr["frames"])
        n_test = min(10, max(4, len(names) // 4))
        test_views = _select_equispaced(names, n_test)
        rdir = renders_base / sc_key
        res = _run_config(
            ws_dir,
            set(test_views),
            seed=42,
            iters=iters,
            sh_degree=2,
            sh_warmup=700,
            max_side=560,
            fixed_bg=True,
            antialiased=False,
            exposure=False,
            refine_stop_iter=None,
            max_gaussians=300_000,
            depth_dir=None,
            depth_weight=0.0,
            lpips_fn=lpips_fn,
            save_renders_dir=rdir,
        )
        # Pick median-PSNR held-out view (honest, non-cherry-picked!) for slider asset
        pv = res["per_view"]
        ordered = sorted(pv.items(), key=lambda kv: kv[1]["psnr_db"])
        med_name, med_metrics = ordered[len(ordered) // 2]
        stem = Path(med_name).stem
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        Image.open(rdir / f"{stem}_render.png").save(ASSETS_DIR / f"slider_{sc_key}_render.png")
        Image.open(rdir / f"{stem}_gt.png").save(ASSETS_DIR / f"slider_{sc_key}_gt.png")
        scenes_out[sc_key] = {
            "label": label,
            "source_collection": col_name,
            "is_unseen_ood": True,
            "iters": iters,
            "recipe": "BA + undistort + SH-2 + fixed_bg + cap300k (E20 winning single-factors)",
            "model_purity": round(pur, 4),
            "test_views": test_views,
            "median_view_for_slider": med_name,
            "median_view_metrics": med_metrics,
            "slider_render_rel": f"assets/slider_{sc_key}_render.png",
            "slider_gt_rel": f"assets/slider_{sc_key}_gt.png",
            "run": res,
        }
        print(f"[3DGS OOD] {sc_key}: PSNR={res['test_psnr_db']:.2f} dB, SSIM={res['test_ssim']:.3f}, LPIPS={res['test_lpips']} ({res['train_seconds']:.1f}s)", flush=True)

    # 2. Also render slider pairs for IMC25 heritage_wall_43 and church_repaired_g25 (from E20 workspaces)
    e18_ws = get_settings().runs_root / "e18_ws"
    for sc_key, ws_dir, label in [
        ("heritage_wall", e18_ws / "heritage_wall_ba", "IMC25 Heritage Wall (Clean BA, 43 views)"),
        ("church_repaired", e18_ws / "church_repaired_g25", "IMC25 Church (E19 Fold-Repaired half_g, 25 views)"),
    ]:
        if sc_key in scenes_out and (ASSETS_DIR / f"slider_{sc_key}_render.png").is_file() and (ASSETS_DIR / f"slider_{sc_key}_gt.png").is_file():
            print(f"[3DGS cache] {sc_key}", flush=True)
            continue
        if not (ws_dir / "transforms.json").is_file():
            continue
        tr = json.loads((ws_dir / "transforms.json").read_text(encoding="utf-8"))
        names = sorted(Path(f["file_path"]).name for f in tr["frames"])
        test_views = _select_equispaced(names, 10)
        rdir = renders_base / sc_key
        res = _run_config(
            ws_dir,
            set(test_views),
            seed=42,
            iters=iters,
            sh_degree=2,
            sh_warmup=700,
            max_side=560,
            fixed_bg=True,
            antialiased=False,
            exposure=False,
            refine_stop_iter=None,
            max_gaussians=300_000,
            depth_dir=None,
            depth_weight=0.0,
            lpips_fn=lpips_fn,
            save_renders_dir=rdir,
        )
        pv = res["per_view"]
        ordered = sorted(pv.items(), key=lambda kv: kv[1]["psnr_db"])
        med_name, med_metrics = ordered[len(ordered) // 2]
        stem = Path(med_name).stem
        Image.open(rdir / f"{stem}_render.png").save(ASSETS_DIR / f"slider_{sc_key}_render.png")
        Image.open(rdir / f"{stem}_gt.png").save(ASSETS_DIR / f"slider_{sc_key}_gt.png")
        scenes_out[sc_key] = {
            "label": label,
            "source_collection": "imc2023_heritage" if sc_key == "heritage_wall" else "imc2023_theather_imc2024_church",
            "is_unseen_ood": False,
            "iters": iters,
            "recipe": "BA + undistort + SH-2 + fixed_bg + cap300k",
            "test_views": test_views,
            "median_view_for_slider": med_name,
            "median_view_metrics": med_metrics,
            "slider_render_rel": f"assets/slider_{sc_key}_render.png",
            "slider_gt_rel": f"assets/slider_{sc_key}_gt.png",
            "run": res,
        }
        print(f"[3DGS IMC] {sc_key}: PSNR={res['test_psnr_db']:.2f} dB, SSIM={res['test_ssim']:.3f}, LPIPS={res['test_lpips']} ({res['train_seconds']:.1f}s)", flush=True)

    ood_only = [v["run"]["test_psnr_db"] for v in scenes_out.values() if v.get("is_unseen_ood")]
    ood_ssim = [v["run"]["test_ssim"] for v in scenes_out.values() if v.get("is_unseen_ood")]
    ood_lp = [v["run"]["test_lpips"] for v in scenes_out.values() if v.get("is_unseen_ood") and v["run"].get("test_lpips") is not None]
    out_payload = {
        "schema_version": "1.0",
        "lpips_backend": lpips_backend,
        "selection_policy": "median-PSNR held-out test view per scene (never cherry-picked max view)",
        "unseen_ood_mean_psnr_db": round(float(np.mean(ood_only)), 4) if ood_only else None,
        "unseen_ood_mean_ssim": round(float(np.mean(ood_ssim)), 4) if ood_ssim else None,
        "unseen_ood_mean_lpips": round(float(np.mean(ood_lp)), 4) if ood_lp else None,
        "scenes": scenes_out,
    }
    OOD_3DGS_JSON.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print("wrote", OOD_3DGS_JSON)

    # Render combined 5-scene gallery plate
    order = [k for k in ["heritage_wall", "courtyard", "delivery_area", "kicker", "church_repaired"] if k in scenes_out]
    if order:
        fig, axes = plt.subplots(len(order), 2, figsize=(11.0, 2.9 * len(order)), dpi=165, facecolor="white")
        if len(order) == 1:
            axes = np.array([axes])
        for ri, k in enumerate(order):
            s = scenes_out[k]
            r = s["run"]
            im_r = np.asarray(Image.open(REPO / "docs" / s["slider_render_rel"]).convert("RGB"))
            im_g = np.asarray(Image.open(REPO / "docs" / s["slider_gt_rel"]).convert("RGB"))
            axes[ri, 0].imshow(im_r)
            axes[ri, 0].axis("off")
            lp_s = f"{r['test_lpips']:.3f}" if r.get("test_lpips") is not None else "n/a"
            axes[ri, 0].set_title(
                f"{s['label']}\nRender: PSNR {r['test_psnr_db']:.2f} dB | SSIM {r['test_ssim']:.3f} | LPIPS {lp_s}",
                fontsize=8.6,
                fontweight="bold",
                pad=4,
            )
            axes[ri, 1].imshow(im_g)
            axes[ri, 1].axis("off")
            axes[ri, 1].set_title(
                f"Held-out Ground Truth (median test view)\n{r['num_train_views']} train + {r['num_test_views']} test views",
                fontsize=8.6,
                color="#475569",
                pad=4,
            )
        fig.suptitle("End-to-End BA -> Undistort -> 3DGS Showcase (Median Held-Out Views; Non-SOTA Quantitative Ablation)", fontsize=11.0, fontweight="bold", y=0.992)
        plt.tight_layout(rect=[0.01, 0.0, 0.99, 0.978], w_pad=2.2, h_pad=1.6)
        for ext in ("png", "pdf"):
            out = FIG_DIR / f"fig_ood_3dgs_gallery.{ext}"
            fig.savefig(out, dpi=165, bbox_inches="tight")
            print("wrote", out)
        plt.close(fig)
    return out_payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work-root", type=Path, default=get_settings().resolved_e21_root())
    ap.add_argument("--iters", type=int, default=15000)
    ap.add_argument("--skip-3dgs", action="store_true")
    args = ap.parse_args()

    e21 = json.loads(E21_JSON.read_text(encoding="utf-8"))
    make_e21_bar_chart(e21)
    slugs = {
        "eth3d_doppelganger_relief": "relief",
        "eth3d_architecture_courtyard": "courtyard",
        "eth3d_indoor_outdoor_4scene": "indoor",
    }
    for col_name, slug in slugs.items():
        if col_name in e21["per_collection"]:
            make_ood_walkthrough_plate(col_name, slug, e21["per_collection"][col_name], args.work_root)
    if not args.skip_3dgs:
        run_ood_3dgs_showcase(e21, args.work_root, iters=args.iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
