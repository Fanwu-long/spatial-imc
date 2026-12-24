"""P0-B — 3DGS protocol-control & single-factor attribution runner.

Reproduces the exact protocol shift between E08b v2 (20k / SH-2 / warmup 700) and E18
(30k / SH-3 / warmup 1000) on ``fountain`` (``A0`` & ``A3``), changing **one factor at a time**,
and optionally runs single-factor recipe ablations (fixed bg, antialiased, max-cap, exposure,
depth reg, refine_stop) — never bundling multiple changes in one arm.

Also reports **median** ``train_seconds`` (flagging sleep outliers > 3x median).
Writes ``benchmarks/routing_study/e19_protocol_control.json``.
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))


def _run_config(
    ws: Path,
    test_names: set[str],
    seed: int,
    *,
    iters: int,
    sh_degree: int,
    sh_warmup: int,
    max_side: int,
    fixed_bg: bool,
    antialiased: bool,
    exposure: bool,
    refine_stop_iter: int | None,
    max_gaussians: int | None,
    depth_dir: Path | None,
    depth_weight: float,
    lpips_fn: Any | None,
    save_renders_dir: Path | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from gsplat import DefaultStrategy, rasterization

    from spatial_imc.rendering.gsplat_compare import SH_C0, _gaussian_window, _knn_init_scales, _load_ws, _ssim
    from spatial_imc.studies.e17_gsplat_ablation import EVAL_BG, _cap_gaussians, _scale_shift_inv_depth_loss

    device = torch.device("cuda")
    torch.manual_seed(seed)
    np.random.seed(seed)
    views, pts, cols, ply_name = _load_ws(ws, max_side, device, apply_frame_undistort=True)
    if len(pts) > 100_000:
        rng0 = np.random.default_rng(seed)
        idx = np.sort(rng0.choice(len(pts), size=100_000, replace=False))
        pts, cols = pts[idx], cols[idx]

    use_depth = depth_dir is not None and depth_dir.is_dir() and depth_weight > 0.0
    if use_depth:
        for v in views:
            dp = depth_dir / f"{Path(v['name']).stem}.npy"
            if dp.is_file():
                d_np = np.load(dp).astype(np.float32)
                d_t = torch.tensor(d_np, device=device)[None, None]
                v["mono_depth"] = F.interpolate(d_t, size=(v["h"], v["w"]), mode="bilinear", align_corners=False)[0, 0]
            else:
                v["mono_depth"] = None

    test_idx = [i for i, v in enumerate(views) if v["name"] in test_names]
    train_idx = [i for i in range(len(views)) if i not in test_idx]
    centers = np.array([v["c2w_cv"][:3, 3] for v in views], dtype=np.float32)
    scene_scale = float(max(1.0, np.max(np.linalg.norm(centers - centers.mean(0, keepdims=True), axis=1)) * 1.1))

    n_sh = (sh_degree + 1) ** 2
    sh0 = ((np.clip(cols, 0.0, 1.0) - 0.5) / SH_C0).astype(np.float32)[:, None, :]
    shN = np.zeros((len(pts), n_sh - 1, 3), dtype=np.float32)
    q_init = np.zeros((len(pts), 4), dtype=np.float32)
    q_init[:, 0] = 1.0
    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.tensor(pts, dtype=torch.float32, device=device)),
            "scales": torch.nn.Parameter(torch.tensor(_knn_init_scales(pts), dtype=torch.float32, device=device)),
            "quats": torch.nn.Parameter(torch.tensor(q_init, dtype=torch.float32, device=device)),
            "opacities": torch.nn.Parameter(torch.logit(torch.full((len(pts),), 0.15, device=device))),
            "sh0": torch.nn.Parameter(torch.tensor(sh0, dtype=torch.float32, device=device)),
            "shN": torch.nn.Parameter(torch.tensor(shN, dtype=torch.float32, device=device)),
        }
    )
    base_lr = 1.6e-4 * scene_scale
    optimizers = {
        "means": torch.optim.Adam([{"params": params["means"], "lr": base_lr, "name": "means"}], eps=1e-15, fused=True),
        "scales": torch.optim.Adam([{"params": params["scales"], "lr": 5e-3, "name": "scales"}], eps=1e-15, fused=True),
        "quats": torch.optim.Adam([{"params": params["quats"], "lr": 1e-3, "name": "quats"}], eps=1e-15, fused=True),
        "opacities": torch.optim.Adam([{"params": params["opacities"], "lr": 5e-2, "name": "opacities"}], eps=1e-15, fused=True),
        "sh0": torch.optim.Adam([{"params": params["sh0"], "lr": 2.5e-3, "name": "sh0"}], eps=1e-15, fused=True),
        "shN": torch.optim.Adam([{"params": params["shN"], "lr": 2.5e-3 / 20.0, "name": "shN"}], eps=1e-15, fused=True),
    }
    exp_gain = torch.ones(len(views), 1, 1, 3, device=device, requires_grad=exposure)
    exp_bias = torch.zeros(len(views), 1, 1, 3, device=device, requires_grad=exposure)
    exp_opt = torch.optim.Adam([exp_gain, exp_bias], lr=1e-3, fused=True) if exposure else None

    eff_stop = refine_stop_iter if refine_stop_iter is not None else min(int(iters * 0.72), 7000)
    raster_mode = "antialiased" if antialiased else "classic"
    render_mode = "RGB+ED" if use_depth else "RGB"
    bg_fixed = torch.tensor(EVAL_BG, device=device)

    strategy = DefaultStrategy(
        verbose=False,
        refine_start_iter=300,
        refine_stop_iter=eff_stop,
        refine_every=100,
        reset_every=3000,
        grow_grad2d=0.0004,
        prune_opa=0.01,
    )
    strategy.check_sanity(params, optimizers)
    strat_state = strategy.initialize_state(scene_scale=scene_scale)
    win = _gaussian_window(11, 1.5, str(device))

    def _render(viewmat, K, w, h, cur_sh, bg, mode, sc_exp):
        colors = torch.cat([params["sh0"], params["shN"]], dim=1)
        bg_pass = bg[None] if mode == "RGB" else None
        renders, alphas, info = rasterization(
            means=params["means"],
            quats=F.normalize(params["quats"], dim=-1),
            scales=sc_exp,
            opacities=torch.sigmoid(params["opacities"]),
            colors=colors,
            viewmats=viewmat[None],
            Ks=K[None],
            width=w,
            height=h,
            sh_degree=cur_sh,
            packed=False,
            rasterize_mode=raster_mode,
            render_mode=mode,
            backgrounds=bg_pass,
        )
        out = renders[0]
        if mode != "RGB":
            rgb = out[..., :3] + (1.0 - alphas[0]) * bg
            return torch.cat([rgb, out[..., 3:]], dim=-1), info
        return out, info

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    pool: list[int] = []
    for step in range(iters):
        cur_sh = min(sh_degree, step // max(1, sh_warmup))
        frac = step / float(max(1, iters))
        optimizers["means"].param_groups[0]["lr"] = base_lr * (0.01**frac)
        if not pool:
            pool = list(train_idx)
            rng.shuffle(pool)
        vi = pool.pop()
        vw = views[vi]
        bg = bg_fixed if fixed_bg else torch.rand(3, device=device)
        sc_exp = torch.exp(params["scales"].clamp(-10.0, 1.5))
        raw_out, info = _render(vw["viewmat"], vw["K"], vw["w"], vw["h"], cur_sh, bg, render_mode, sc_exp)
        pred, pred_d = (raw_out[..., :3], raw_out[..., 3]) if use_depth else (raw_out, None)
        if exposure:
            pred = (pred * exp_gain[vi] + exp_bias[vi]).clamp(0.0, 1.0)
        gt = vw["image"]
        l1 = F.l1_loss(pred, gt)
        ssim_v = _ssim(pred.clamp(0.0, 1.0), gt, win)
        aniso = sc_exp.max(dim=-1).values / sc_exp.min(dim=-1).values.clamp_min(1e-6)
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim_v) + 0.01 * F.relu(aniso - 5.0).mean()
        if exposure:
            loss = loss + 0.01 * ((exp_gain[vi] - 1.0).pow(2).mean() + exp_bias[vi].pow(2).mean())
        if use_depth and pred_d is not None and vw.get("mono_depth") is not None:
            loss = loss + float(depth_weight) * _scale_shift_inv_depth_loss(pred_d, vw["mono_depth"])

        strategy.step_pre_backward(params=params, optimizers=optimizers, state=strat_state, step=step, info=info)
        loss.backward()
        strategy.step_post_backward(params=params, optimizers=optimizers, state=strat_state, step=step, info=info, packed=False)
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if exp_opt is not None:
            exp_opt.step()
            exp_opt.zero_grad(set_to_none=True)
        if max_gaussians is not None and (step + 1) % 100 == 0 and params["means"].shape[0] > max_gaussians:
            _cap_gaussians(params, optimizers, strat_state, max_gaussians)

    torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    ps, ss, lps = [], [], []
    per_view = {}
    with torch.no_grad():
        sc_eval = torch.exp(params["scales"].clamp(-10.0, 1.5))
        for vi in test_idx:
            vw = views[vi]
            pr, _ = _render(vw["viewmat"], vw["K"], vw["w"], vw["h"], sh_degree, bg_fixed, "RGB", sc_eval)
            pr = pr.clamp(0.0, 1.0)
            mse = float(F.mse_loss(pr, vw["image"]).item())
            psnr = -10.0 * math.log10(max(mse, 1e-8))
            sv = float(_ssim(pr, vw["image"], win).item())
            lp = float(lpips_fn(pr, vw["image"])) if lpips_fn is not None else None
            ps.append(psnr)
            ss.append(sv)
            if lp is not None:
                lps.append(lp)
            per_view[vw["name"]] = {"psnr_db": round(psnr, 4), "ssim": round(sv, 4), "lpips": round(lp, 4) if lp is not None else None}
            if save_renders_dir is not None:
                from PIL import Image as _PILImage

                save_renders_dir.mkdir(parents=True, exist_ok=True)
                stem = Path(vw["name"]).stem
                pr_u8 = (pr.detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                gt_u8 = (vw["image"].detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                _PILImage.fromarray(pr_u8).save(save_renders_dir / f"{stem}_render.png")
                _PILImage.fromarray(gt_u8).save(save_renders_dir / f"{stem}_gt.png")
    return {
        "seed": seed,
        "ply_file": ply_name,
        "init_gaussians": int(len(pts)),
        "final_gaussians": int(params["means"].shape[0]),
        "num_train_views": len(train_idx),
        "num_test_views": len(test_idx),
        "train_seconds": round(train_s, 2),
        "test_psnr_db": round(float(np.mean(ps)), 4),
        "test_ssim": round(float(np.mean(ss)), 4),
        "test_lpips": round(float(np.mean(lps)), 4) if lps else None,
        "per_view": per_view,
    }


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    ps = [r["test_psnr_db"] for r in runs]
    ss = [r["test_ssim"] for r in runs]
    lps = [r["test_lpips"] for r in runs if r["test_lpips"] is not None]
    ts = [r["train_seconds"] for r in runs]
    med_t = float(statistics.median(ts))
    outliers = [r["seed"] for r in runs if r["train_seconds"] > 3.0 * max(med_t, 1.0)]
    return {
        "n_seeds": len(runs),
        "psnr_mean_db": round(float(np.mean(ps)), 4),
        "psnr_std_db": round(float(np.std(ps)), 4),
        "ssim_mean": round(float(np.mean(ss)), 4),
        "lpips_mean": round(float(np.mean(lps)), 4) if lps else None,
        "train_seconds_median": round(med_t, 2),
        "train_seconds_outliers_gt3x_med": outliers,
        "final_gaussians_median": int(statistics.median(r["final_gaussians"] for r in runs)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ws-root", type=Path, default=get_settings().runs_root / "e18_ws")
    ap.add_argument("--e08b-json", type=Path, default=REPO / "benchmarks/routing_study/e08b_gsplat_showcase.json")
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks/routing_study/e19_protocol_control.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--max-side", type=int, default=560)
    ap.add_argument("--dry-run", action="store_true", help="Validate JSON keys, test views, and workspace paths without launching CUDA.")
    args = ap.parse_args()

    e08b = json.loads(args.e08b_json.read_text(encoding="utf-8"))
    fountain_test = set(e08b["v2_protocol"]["scenes"]["fountain"]["shared_test_views"])

    # Single-factor matrix starting from exact E08b v2 protocol (20k / SH-2 / warmup 700)
    configs = [
        ("A0_v2_ctrl", "A0_da3_unposed", dict(iters=20000, sh_degree=2, sh_warmup=700, fixed_bg=False, antialiased=False, exposure=False, refine_stop_iter=None, max_gaussians=None, depth_weight=0.0)),
        ("A0_iters30k", "A0_da3_unposed", dict(iters=30000, sh_degree=2, sh_warmup=700, fixed_bg=False, antialiased=False, exposure=False, refine_stop_iter=None, max_gaussians=None, depth_weight=0.0)),
        ("A0_sh3", "A0_da3_unposed", dict(iters=20000, sh_degree=3, sh_warmup=700, fixed_bg=False, antialiased=False, exposure=False, refine_stop_iter=None, max_gaussians=None, depth_weight=0.0)),
        ("A0_warmup1000", "A0_da3_unposed", dict(iters=20000, sh_degree=2, sh_warmup=1000, fixed_bg=False, antialiased=False, exposure=False, refine_stop_iter=None, max_gaussians=None, depth_weight=0.0)),
        ("A3_v2_ctrl", "A3_ba_undist_da3pc", dict(iters=20000, sh_degree=2, sh_warmup=700, fixed_bg=False, antialiased=False, exposure=False, refine_stop_iter=None, max_gaussians=None, depth_weight=0.0)),
        ("A3_fixed_bg", "A3_ba_undist_da3pc", dict(iters=20000, sh_degree=2, sh_warmup=700, fixed_bg=True, antialiased=False, exposure=False, refine_stop_iter=None, max_gaussians=None, depth_weight=0.0)),
        ("A3_antialiased", "A3_ba_undist_da3pc", dict(iters=20000, sh_degree=2, sh_warmup=700, fixed_bg=False, antialiased=True, exposure=False, refine_stop_iter=None, max_gaussians=None, depth_weight=0.0)),
        ("A3_cap300k", "A3_ba_undist_da3pc", dict(iters=20000, sh_degree=2, sh_warmup=700, fixed_bg=False, antialiased=False, exposure=False, refine_stop_iter=None, max_gaussians=300000, depth_weight=0.0)),
        ("A3_exposure", "A3_ba_undist_da3pc", dict(iters=20000, sh_degree=2, sh_warmup=700, fixed_bg=False, antialiased=False, exposure=True, refine_stop_iter=None, max_gaussians=None, depth_weight=0.0)),
    ]

    out_data: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment_id": "E19_protocol_control",
        "scene": "fountain",
        "lpips_backend": None,
        "seeds": list(args.seeds),
        "max_side": args.max_side,
        "arms": {},
    }
    if args.out.is_file():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        out_data["arms"] = prev.get("arms", {})

    depth_dir = args.ws_root / "fountain" / "A3_ba_undist_da3pc" / "depths"
    if args.dry_run:
        for arm_name, ws_sub, _kw in configs:
            ws = args.ws_root / "fountain" / ws_sub
            tr = json.loads((ws / "transforms.json").read_text(encoding="utf-8"))
            names = {Path(fr["file_path"]).name for fr in tr["frames"]}
            hit = len(names & fountain_test)
            ply_cands = [p.name for p in ws.glob("*.ply")]
            print(f"[DRY-RUN] {arm_name:16s} ws={ws_sub:20s} frames={len(names):2d} test_hit={hit}/10 ply={ply_cands}")
        print(f"[DRY-RUN] depths={len(list(depth_dir.glob('*.npy'))) if depth_dir.is_dir() else 0} npy | OK")
        return 0

    from spatial_imc.rendering.gsplat_compare import _patch_win_msvc_jit, _try_build_lpips
    import torch

    _patch_win_msvc_jit()
    lpips_fn, lpips_backend = _try_build_lpips(torch.device("cuda"))
    out_data["lpips_backend"] = lpips_backend
    for arm_name, ws_sub, kw in configs:
        if arm_name in out_data["arms"] and len(out_data["arms"][arm_name].get("runs", [])) == len(args.seeds):
            print(f"[SKIP cached] {arm_name}", flush=True)
            continue
        ws = args.ws_root / "fountain" / ws_sub
        runs = []
        for s in args.seeds:
            r = _run_config(ws, fountain_test, s, max_side=args.max_side, depth_dir=depth_dir, lpips_fn=lpips_fn, **kw)
            runs.append(r)
            print(f"[E19] {arm_name:16s} s={s} PSNR={r['test_psnr_db']:.2f} SSIM={r['test_ssim']:.3f} LPIPS={r['test_lpips']} ({r['train_seconds']:.1f}s)", flush=True)
        out_data["arms"][arm_name] = {"config": kw, "summary": _summarize(runs), "runs": runs}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"[E19 DONE] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
