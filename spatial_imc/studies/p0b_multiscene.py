"""P0-B extension — (1) 3 independent DA3-unposed A0 exports on fountain (pose-sampling variance)
and (2) 4-scene 3DGS expansion adding repaired church (25 views, n_bad=0) and heritage_wall
(43 views, med=0.260 deg, <1deg=100%).

Run AFTER ``scripts/run_e19_protocol_control.py`` finishes. Uses ``DA3_SRC_PATH`` (default
``$DA3_SRC_PATH``) when exporting new DA3 point clouds.
Outputs ``benchmarks/routing_study/e20_3dgs_multiscene_and_a0var.json``.
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))


def _select_equispaced(names: list[str], n_test: int = 10) -> list[str]:
    sn = sorted(names)
    k = min(n_test, len(sn))
    idx = np.linspace(0, len(sn) - 1, num=k, dtype=int)
    return sorted({sn[int(i)] for i in idx})


def _export_da3_unposed_variant(
    image_dir: Path,
    image_names: list[str],
    out_dir: Path,
    *,
    process_res: int,
    max_points: int = 100_000,
    seed: int = 42,
) -> Path:
    if (out_dir / "transforms.json").is_file() and ((out_dir / "model.ply").is_file() or (out_dir / "points3d_init.ply").is_file()):
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    da3_src = str(get_settings().resolved_da3_src().parent)
    if da3_src and str(Path(da3_src) / "src") not in sys.path:
        sys.path.insert(0, str(Path(da3_src) / "src"))
    if da3_src and da3_src not in sys.path:
        sys.path.insert(0, da3_src)

    from spatial_imc.foundation.hybrid_pipeline import DA3Config, reconstruct_cluster_da3
    import shutil

    img_paths = [image_dir / n for n in sorted(image_names)]
    cfg = DA3Config(
        model_id="depth-anything/DA3-BASE",
        process_res=process_res,
        max_points=max_points,
        da3_src_path=da3_src,
        export_3dgs=True,
    )
    reconstruct_cluster_da3(img_paths, out_dir, cfg=cfg)
    img_out = out_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    for p in img_paths:
        dst = img_out / p.name
        if not dst.is_file():
            shutil.copy2(p, dst)
    return out_dir


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    ps = [r["test_psnr_db"] for r in runs]
    ss = [r["test_ssim"] for r in runs]
    lps = [r["test_lpips"] for r in runs if r["test_lpips"] is not None]
    ts = [r["train_seconds"] for r in runs]
    med_t = float(statistics.median(ts))
    return {
        "n_runs": len(runs),
        "psnr_mean_db": round(float(np.mean(ps)), 4),
        "psnr_std_db": round(float(np.std(ps)), 4),
        "ssim_mean": round(float(np.mean(ss)), 4),
        "lpips_mean": round(float(np.mean(lps)), 4) if lps else None,
        "train_seconds_median": round(med_t, 2),
        "train_seconds_outliers_gt3x_med": [r["seed"] for r in runs if r["train_seconds"] > 3.0 * max(med_t, 1.0)],
        "final_gaussians_median": int(statistics.median(r["final_gaussians"] for r in runs)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ws-root", type=Path, default=get_settings().runs_root / "e18_ws")
    ap.add_argument("--raw-dir", type=Path, default=get_settings().resolved_raw_dir() / "train")
    ap.add_argument("--e08b-json", type=Path, default=REPO / "benchmarks/routing_study/e08b_gsplat_showcase.json")
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks/routing_study/e20_3dgs_multiscene_and_a0var.json")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--sh-degree", type=int, default=2)
    ap.add_argument("--max-side", type=int, default=560)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    e08b = json.loads(args.e08b_json.read_text(encoding="utf-8"))
    fountain_test = set(e08b["v2_protocol"]["scenes"]["fountain"]["shared_test_views"])
    fountain_tr = json.loads((args.ws_root / "fountain" / "A0_da3_unposed" / "transforms.json").read_text(encoding="utf-8"))
    fountain_names = sorted(Path(f["file_path"]).name for f in fountain_tr["frames"])

    church_ws = args.ws_root / "church_repaired_g25"
    church_tr = json.loads((church_ws / "transforms.json").read_text(encoding="utf-8"))
    church_names = sorted(Path(f["file_path"]).name for f in church_tr["frames"])
    church_test = _select_equispaced(church_names, 10)

    wall_ws = args.ws_root / "heritage_wall_ba"
    wall_tr = json.loads((wall_ws / "transforms.json").read_text(encoding="utf-8"))
    wall_names = sorted(Path(f["file_path"]).name for f in wall_tr["frames"])
    wall_test = _select_equispaced(wall_names, 10)

    if args.dry_run:
        print(f"[DRY-RUN] fountain: {len(fountain_names)} views, 10 test | 3 independent A0 exports (res 392/504/560)")
        print(f"[DRY-RUN] church_repaired_g25: {len(church_names)} views ({len(church_names)-len(church_test)}+{len(church_test)}) | ws={church_ws.is_dir()}")
        print(f"[DRY-RUN] heritage_wall_ba: {len(wall_names)} views ({len(wall_names)-len(wall_test)}+{len(wall_test)}) | ws={wall_ws.is_dir()}")
        return 0

    import torch
    from spatial_imc.rendering.gsplat_compare import _patch_win_msvc_jit, _try_build_lpips
    from spatial_imc.studies.e19_protocol import _run_config

    _patch_win_msvc_jit()
    lpips_fn, lpips_backend = _try_build_lpips(torch.device("cuda"))

    out_data: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment_id": "E20_3dgs_multiscene_and_a0var",
        "lpips_backend": lpips_backend,
        "iters": args.iters,
        "sh_degree": args.sh_degree,
        "max_side": args.max_side,
        "seeds": list(args.seeds),
        "a0_pose_sampling_variance": {},
        "expanded_scenes_ba_undist": {},
    }
    if args.out.is_file():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        out_data["a0_pose_sampling_variance"] = prev.get("a0_pose_sampling_variance", {})
        out_data["expanded_scenes_ba_undist"] = prev.get("expanded_scenes_ba_undist", {})

    base_kw = dict(
        iters=args.iters,
        sh_degree=args.sh_degree,
        sh_warmup=700,
        max_side=args.max_side,
        fixed_bg=False,
        antialiased=False,
        exposure=False,
        refine_stop_iter=None,
        max_gaussians=None,
        depth_dir=None,
        depth_weight=0.0,
        lpips_fn=lpips_fn,
    )

    # 1. 3 independent DA3-unposed A0 exports on fountain (res 392 / 504 / 560)
    for res, exp_seed in ((392, 101), (504, 42), (560, 202)):
        tag = f"fountain_da3_res{res}_s{exp_seed}"
        if tag in out_data["a0_pose_sampling_variance"]:
            print(f"[SKIP cached] {tag}", flush=True)
            continue
        if res == 504 and exp_seed == 42:
            ws = args.ws_root / "fountain" / "A0_da3_unposed"
        else:
            ws = _export_da3_unposed_variant(
                args.raw_dir / "imc2023_haiper",
                fountain_names,
                args.ws_root / "fountain" / f"A0_da3_res{res}_s{exp_seed}",
                process_res=res,
                seed=exp_seed,
            )
        r = _run_config(ws, fountain_test, seed=42, **base_kw)
        out_data["a0_pose_sampling_variance"][tag] = {"process_res": res, "export_seed": exp_seed, "run": r}
        print(f"[E20 A0-VAR] {tag} PSNR={r['test_psnr_db']:.2f} SSIM={r['test_ssim']:.3f} LPIPS={r['test_lpips']} ({r['train_seconds']:.1f}s)", flush=True)
        args.out.write_text(json.dumps(out_data, indent=2), encoding="utf-8")

    # 2. Expanded scenes (repaired church 25 views + heritage_wall 43 views, 3 seeds each, BA+undist sparse init)
    for sc_name, ws, t_views in (
        ("church_repaired_g25", church_ws, church_test),
        ("heritage_wall_43", wall_ws, wall_test),
    ):
        if sc_name in out_data["expanded_scenes_ba_undist"] and len(out_data["expanded_scenes_ba_undist"][sc_name].get("runs", [])) == len(args.seeds):
            print(f"[SKIP cached] {sc_name}", flush=True)
            continue
        runs = []
        for s in args.seeds:
            r = _run_config(ws, set(t_views), seed=s, **base_kw)
            runs.append(r)
            print(f"[E20 EXPAND] {sc_name:20s} s={s} PSNR={r['test_psnr_db']:.2f} SSIM={r['test_ssim']:.3f} LPIPS={r['test_lpips']} ({r['train_seconds']:.1f}s)", flush=True)
        out_data["expanded_scenes_ba_undist"][sc_name] = {
            "test_views": t_views,
            "summary": _summarize(runs),
            "runs": runs,
        }
        args.out.write_text(json.dumps(out_data, indent=2), encoding="utf-8")

    print(f"[E20 DONE] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
