"""E18 — Controlled 3DGS ablation (3 scenes x 5 arms + A4-depth x 3 seeds x 30,000 iters).

Arms:
  A0          : DA3-unposed poses + 100k DA3 pts + legacy trainer schedule (rand train bg, classic, stop=7k)
  A1          : BA raw (pinhole, NO undistort) + BA sparse pts
  A2          : BA + --undistort (newK=K) + BA sparse pts
  A3          : A2 + pose-conditioned DA3 100k dense pts
  A4          : A3 + sparse-view stack (DA3 depth loss + depth-normal consistency + antialiased +
                refine_stop=0.7*iters + max_gaussians cap 300k + fixed train/eval bg + per-view exposure)
  A4_no_depth : exact A4 with depth_loss_weight=0.0 and normal_loss_weight=0.0 (component ablation)

All runs use seeds {42, 43, 44}, sh_degree=3, max_side=560, lpips_alex, and resumable per-run caching.
Writes ``benchmarks/routing_study/e17_gsplat_ablation.json`` with per-view mean±std and paired
bootstrap 95% CIs (1,000 resamples, seed=0).
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from spatial_imc.rendering.gsplat_compare import (
    SH_C0,
    _gaussian_window,
    _knn_init_scales,
    _load_ws,
    _patch_win_msvc_jit,
    _ssim,
    _try_build_lpips,
)

DEFAULT_SCENES = ("fountain", "baalshamin", "church")
DEFAULT_ARMS = ("A0", "A1", "A2", "A3", "A4", "A4_no_depth")
DEFAULT_SEEDS = (42, 43, 44)
EVAL_BG = (0.92, 0.93, 0.95)


def _scale_shift_inv_depth_loss(pred_depth: torch.Tensor, target_depth: torch.Tensor) -> torch.Tensor:
    """Scale-and-shift invariant inverse-depth L1 + edge-aware smoothness surrogate."""
    p = pred_depth.clamp_min(1e-3)
    t = target_depth.clamp_min(1e-3)
    valid = torch.isfinite(p) & torch.isfinite(t) & (t > 1e-3)
    if valid.sum() < 64:
        return torch.zeros((), device=pred_depth.device)
    ip = 1.0 / p[valid]
    it = 1.0 / t[valid]
    # Robust normalize (median / MAD) -> invariant to arbitrary SfM/DA3 scale & shift
    ip_n = (ip - ip.median()) / (ip - ip.median()).abs().mean().clamp_min(1e-4)
    it_n = (it - it.median()) / (it - it.median()).abs().mean().clamp_min(1e-4)
    return F.l1_loss(ip_n.clamp(-5.0, 5.0), it_n.clamp(-5.0, 5.0))


def _depth_normal_cosine_loss(pred_depth: torch.Tensor, target_depth: torch.Tensor) -> torch.Tensor:
    """Cosine loss between unit normals derived from depth gradients (fast, scale-robust)."""
    def _nrm(d: torch.Tensor) -> torch.Tensor:
        dx = d[:, 1:] - d[:, :-1]
        dy = d[1:, :] - d[:-1, :]
        dx = dx[:-1, :]
        dy = dy[:, :-1]
        n = torch.stack([-dx, -dy, torch.ones_like(dx)], dim=-1)
        return F.normalize(n, dim=-1, eps=1e-6)

    np_ = _nrm(pred_depth.clamp_min(1e-3))
    nt_ = _nrm(target_depth.clamp_min(1e-3))
    return (1.0 - (np_ * nt_).sum(dim=-1)).clamp(0.0, 2.0).mean()


def _cap_gaussians(
    params: torch.nn.ParameterDict,
    optimizers: dict[str, torch.optim.Optimizer],
    strat_state: dict[str, Any],
    max_gaussians: int,
) -> None:
    """Keep top ``max_gaussians`` Gaussians by opacity and resync Adam/strategy states."""
    n = params["means"].shape[0]
    if n <= max_gaussians:
        return
    with torch.no_grad():
        keep = torch.topk(params["opacities"].detach().squeeze(-1), k=max_gaussians, sorted=False).indices
        keep = torch.sort(keep).values
    for name, p in list(params.items()):
        new_p = torch.nn.Parameter(p.detach()[keep].contiguous())
        params[name] = new_p
        opt = optimizers[name]
        old_state = opt.state.get(p, {})
        opt.param_groups[0]["params"] = [new_p]
        opt.state.pop(p, None)
        if old_state:
            ns = {"step": old_state["step"]}
            for k in ("exp_avg", "exp_avg_sq"):
                if k in old_state:
                    ns[k] = old_state[k][keep].contiguous()
            opt.state[new_p] = ns
    # Resync DefaultStrategy state tensors of length N
    for k, v in list(strat_state.items()):
        if isinstance(v, torch.Tensor) and v.shape[:1] == (n,):
            strat_state[k] = v[keep].contiguous()


def _paired_bootstrap_ci(diffs: np.ndarray, *, n_resamples: int = 1000, seed: int = 0) -> tuple[float, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    if n == 0:
        return 0.0, [0.0, 0.0]
    boot = [float(np.mean(diffs[rng.integers(0, n, size=n)])) for _ in range(n_resamples)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return round(float(np.mean(diffs)), 4), [round(float(lo), 4), round(float(hi), 4)]


def _train_single_run(
    ws: Path,
    arm: str,
    test_names: set[str],
    seed: int,
    *,
    iters: int,
    sh_degree: int,
    max_side: int,
    lpips_fn: Any | None,
    depth_dir: Path | None = None,
    depth_weight: float = 0.05,
    normal_weight: float = 0.02,
    max_gaussians: int = 300_000,
) -> dict[str, Any]:
    from gsplat import DefaultStrategy, rasterization

    device = torch.device("cuda")
    torch.manual_seed(seed)
    np.random.seed(seed)
    # A1 explicitly disables undistortion so it stays true pinhole-without-undistortion
    views, pts, cols, ply_name = _load_ws(
        ws, max_side, device, apply_frame_undistort=(arm != "A1")
    )
    if len(pts) > 100_000:
        rng0 = np.random.default_rng(seed)
        idx = np.sort(rng0.choice(len(pts), size=100_000, replace=False))
        pts, cols = pts[idx], cols[idx]

    # Attach DA3 monocular depth maps when needed (A4 only)
    use_depth = arm == "A4" and depth_dir is not None and depth_dir.is_dir() and (depth_weight > 0.0 or normal_weight > 0.0)
    if use_depth:
        for v in views:
            dp = depth_dir / f"{Path(v['name']).stem}.npy"
            if dp.is_file():
                d_np = np.load(dp).astype(np.float32)
                d_t = torch.tensor(d_np, device=device)[None, None]
                d_rs = F.interpolate(d_t, size=(v["h"], v["w"]), mode="bilinear", align_corners=False)[0, 0]
                v["mono_depth"] = d_rs
            else:
                v["mono_depth"] = None

    test_idx = [i for i, v in enumerate(views) if v["name"] in test_names]
    if not test_idx:
        raise RuntimeError(f"No matching test views found in {ws} for arm {arm}")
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

    is_a4 = arm in ("A4", "A4_no_depth")
    base_lr = 1.6e-4 * scene_scale
    optimizers = {
        "means": torch.optim.Adam([{"params": params["means"], "lr": base_lr, "name": "means"}], eps=1e-15, fused=True),
        "scales": torch.optim.Adam([{"params": params["scales"], "lr": 5e-3, "name": "scales"}], eps=1e-15, fused=True),
        "quats": torch.optim.Adam([{"params": params["quats"], "lr": 1e-3, "name": "quats"}], eps=1e-15, fused=True),
        "opacities": torch.optim.Adam([{"params": params["opacities"], "lr": 5e-2, "name": "opacities"}], eps=1e-15, fused=True),
        "sh0": torch.optim.Adam([{"params": params["sh0"], "lr": 2.5e-3, "name": "sh0"}], eps=1e-15, fused=True),
        "shN": torch.optim.Adam([{"params": params["shN"], "lr": 2.5e-3 / 20.0, "name": "shN"}], eps=1e-15, fused=True),
    }

    # Optional per-view affine exposure compensation (A4/A4_no_depth only, regularized toward identity)
    exp_gain = torch.ones(len(views), 1, 1, 3, device=device, requires_grad=is_a4)
    exp_bias = torch.zeros(len(views), 1, 1, 3, device=device, requires_grad=is_a4)
    exp_opt = torch.optim.Adam([exp_gain, exp_bias], lr=1e-3, fused=True) if is_a4 else None

    eff_refine_stop = int(0.70 * iters) if is_a4 else min(int(iters * 0.72), 7000)
    raster_mode = "antialiased" if is_a4 else "classic"
    render_mode = "RGB+ED" if use_depth else "RGB"
    bg_fixed = torch.tensor(EVAL_BG, device=device)

    strategy = DefaultStrategy(
        verbose=False,
        refine_start_iter=300,
        refine_stop_iter=eff_refine_stop,
        refine_every=100,
        reset_every=3000,
        grow_grad2d=0.0004,
        prune_opa=0.01,
    )
    strategy.check_sanity(params, optimizers)
    strat_state = strategy.initialize_state(scene_scale=scene_scale)
    win = _gaussian_window(11, 1.5, str(device))

    def _render(viewmat: torch.Tensor, K: torch.Tensor, w: int, h: int, cur_sh: int, bg: torch.Tensor, mode: str, sc_exp: torch.Tensor):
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
        cur_sh = min(sh_degree, step // 1000)
        frac = step / float(max(1, iters))
        optimizers["means"].param_groups[0]["lr"] = base_lr * (0.01**frac)
        if not pool:
            pool = list(train_idx)
            rng.shuffle(pool)
        vi = pool.pop()
        vw = views[vi]
        bg = bg_fixed if is_a4 else torch.rand(3, device=device)
        sc_exp = torch.exp(params["scales"].clamp(-10.0, 1.5))
        raw_out, info = _render(vw["viewmat"], vw["K"], vw["w"], vw["h"], cur_sh, bg, render_mode, sc_exp)
        if use_depth:
            pred, pred_d = raw_out[..., :3], raw_out[..., 3]
        else:
            pred, pred_d = raw_out, None
        if is_a4:
            pred = (pred * exp_gain[vi] + exp_bias[vi]).clamp(0.0, 1.0)
        gt = vw["image"]
        l1 = F.l1_loss(pred, gt)
        ssim_v = _ssim(pred.clamp(0.0, 1.0), gt, win)
        aniso = sc_exp.max(dim=-1).values / sc_exp.min(dim=-1).values.clamp_min(1e-6)
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim_v) + 0.01 * F.relu(aniso - 5.0).mean()
        if is_a4:
            loss = loss + 0.01 * ((exp_gain[vi] - 1.0).pow(2).mean() + exp_bias[vi].pow(2).mean())
        if use_depth and pred_d is not None and vw.get("mono_depth") is not None:
            md = vw["mono_depth"]
            if depth_weight > 0.0:
                loss = loss + float(depth_weight) * _scale_shift_inv_depth_loss(pred_d, md)
            if normal_weight > 0.0:
                loss = loss + float(normal_weight) * _depth_normal_cosine_loss(pred_d, md)

        strategy.step_pre_backward(params=params, optimizers=optimizers, state=strat_state, step=step, info=info)
        loss.backward()
        strategy.step_post_backward(params=params, optimizers=optimizers, state=strat_state, step=step, info=info, packed=False)
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if exp_opt is not None:
            exp_opt.step()
            exp_opt.zero_grad(set_to_none=True)
        if is_a4 and (step + 1) % 100 == 0 and params["means"].shape[0] > max_gaussians:
            _cap_gaussians(params, optimizers, strat_state, max_gaussians)

    torch.cuda.synchronize()
    train_s = time.perf_counter() - t0

    per_view: dict[str, dict[str, float | None]] = {}
    ps, ss, lps = [], [], []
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
            per_view[vw["name"]] = {
                "psnr_db": round(psnr, 4),
                "ssim": round(sv, 4),
                "lpips": round(lp, 4) if lp is not None else None,
            }

    return {
        "arm": arm,
        "seed": seed,
        "iters": iters,
        "sh_degree": sh_degree,
        "num_train_views": len(train_idx),
        "num_test_views": len(test_idx),
        "init_gaussians": int(len(pts)),
        "final_gaussians": int(params["means"].shape[0]),
        "ply_name": ply_name,
        "train_seconds": round(train_s, 1),
        "test_psnr_db": round(float(np.mean(ps)), 4),
        "test_ssim": round(float(np.mean(ss)), 4),
        "test_lpips": round(float(np.mean(lps)), 4) if lps else None,
        "per_view": per_view,
    }


def main() -> int:
    _patch_win_msvc_jit()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ws-root", type=Path, default=get_settings().runs_root / "e18_ws")
    ap.add_argument("--cache-dir", type=Path, default=get_settings().runs_root / "e18_ablation")
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks" / "routing_study" / "e17_gsplat_ablation.json")
    ap.add_argument("--scenes", nargs="*", default=list(DEFAULT_SCENES))
    ap.add_argument("--arms", nargs="*", default=list(DEFAULT_ARMS))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--iters", type=int, default=30_000)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--max-side", type=int, default=560)
    ap.add_argument("--max-gaussians", type=int, default=300_000)
    ap.add_argument("--depth-weight", type=float, default=0.05)
    ap.add_argument("--normal-weight", type=float, default=0.02)
    args = ap.parse_args()

    e08b = json.loads((REPO / "benchmarks" / "routing_study" / "e08b_gsplat_showcase.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.ws_root / "manifest.json").read_text(encoding="utf-8"))
    lpips_fn, lpips_backend = _try_build_lpips(torch.device("cuda"))

    arm_ws_map = {
        "A0": "A0_da3_unposed",
        "A1": "A1_ba_raw",
        "A2": "A2_ba_undist",
        "A3": "A3_ba_undist_da3pc",
        "A4": "A3_ba_undist_da3pc",
        "A4_no_depth": "A3_ba_undist_da3pc",
    }

    all_runs: dict[str, dict[str, dict[str, Any]]] = {}
    for sc in args.scenes:
        all_runs[sc] = {}
        if sc == "church":
            test_list = list(manifest["church"]["church_test_views_v2"])
        else:
            test_list = list(e08b["v2_protocol"]["scenes"][sc]["shared_test_views"])
        test_set = set(test_list)
        depth_dir = args.ws_root / sc / "A3_ba_undist_da3pc" / "depths"
        for arm in args.arms:
            ws = args.ws_root / sc / arm_ws_map[arm]
            all_runs[sc][arm] = {}
            for sd in args.seeds:
                cj = args.cache_dir / sc / f"{arm}_s{sd}.json"
                if cj.is_file():
                    rec = json.loads(cj.read_text(encoding="utf-8"))
                    print(f"[CACHE] {sc:10s} {arm:11s} s={sd} PSNR={rec['test_psnr_db']:.2f} LPIPS={rec['test_lpips']} ({rec['train_seconds']}s)", flush=True)
                else:
                    print(f"[RUN]   {sc:10s} {arm:11s} s={sd} iters={args.iters} ...", flush=True)
                    rec = _train_single_run(
                        ws, arm, test_set, sd,
                        iters=args.iters,
                        sh_degree=args.sh_degree,
                        max_side=args.max_side,
                        lpips_fn=lpips_fn,
                        depth_dir=depth_dir if arm == "A4" else None,
                        depth_weight=args.depth_weight if arm == "A4" else 0.0,
                        normal_weight=args.normal_weight if arm == "A4" else 0.0,
                        max_gaussians=args.max_gaussians,
                    )
                    cj.parent.mkdir(parents=True, exist_ok=True)
                    cj.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                    print(
                        f"  -> {sc:10s} {arm:11s} s={sd} PSNR={rec['test_psnr_db']:.2f} "
                        f"SSIM={rec['test_ssim']:.3f} LPIPS={rec['test_lpips']} "
                        f"G={rec['init_gaussians']}->{rec['final_gaussians']} ({rec['train_seconds']}s)",
                        flush=True,
                    )
                    torch.cuda.empty_cache()
                all_runs[sc][arm][str(sd)] = rec

    # Aggregate per-scene mean ± std across seeds, and per-view paired bootstrap CIs
    scene_summary: dict[str, dict[str, Any]] = {}
    for sc in args.scenes:
        scene_summary[sc] = {}
        for arm in args.arms:
            recs = [all_runs[sc][arm][str(sd)] for sd in args.seeds]
            ps = [float(r["test_psnr_db"]) for r in recs]
            ss = [float(r["test_ssim"]) for r in recs]
            lp = [float(r["test_lpips"]) for r in recs if r["test_lpips"] is not None]
            scene_summary[sc][arm] = {
                "num_train_views": recs[0]["num_train_views"],
                "num_test_views": recs[0]["num_test_views"],
                "init_gaussians": recs[0]["init_gaussians"],
                "final_gaussians_mean": int(round(np.mean([r["final_gaussians"] for r in recs]))),
                "train_seconds_mean": round(float(np.mean([r["train_seconds"] for r in recs])), 1),
                "psnr_mean": round(float(np.mean(ps)), 4),
                "psnr_std": round(float(np.std(ps, ddof=1)) if len(ps) > 1 else 0.0, 4),
                "ssim_mean": round(float(np.mean(ss)), 4),
                "ssim_std": round(float(np.std(ss, ddof=1)) if len(ss) > 1 else 0.0, 4),
                "lpips_mean": round(float(np.mean(lp)), 4) if lp else None,
                "lpips_std": round(float(np.std(lp, ddof=1)) if len(lp) > 1 else 0.0, 4) if lp else None,
                "allow_unequal_init": arm in ("A1", "A2"),
            }

    def _per_view_paired_deltas(arm_a: str, arm_b: str, scenes_subset: list[str]) -> tuple[float, list[float], int]:
        diffs: list[float] = []
        for sc in scenes_subset:
            v_names = sorted(all_runs[sc][arm_a][str(args.seeds[0])]["per_view"].keys())
            for vn in v_names:
                # Average across seeds per view (paired per view!)
                pa = float(np.mean([all_runs[sc][arm_a][str(sd)]["per_view"][vn]["psnr_db"] for sd in args.seeds]))
                pb = float(np.mean([all_runs[sc][arm_b][str(sd)]["per_view"][vn]["psnr_db"] for sd in args.seeds]))
                diffs.append(pa - pb)
        m, ci = _paired_bootstrap_ci(np.asarray(diffs, dtype=np.float64), n_resamples=1000, seed=0)
        return m, ci, len(diffs)

    all_sc = list(args.scenes)
    primary_2sc = [s for s in ("fountain", "baalshamin") if s in all_sc]
    a4_a0_all, a4_a0_all_ci, n_v_all = _per_view_paired_deltas("A4", "A0", all_sc)
    a4_a0_2sc, a4_a0_2sc_ci, n_v_2sc = _per_view_paired_deltas("A4", "A0", primary_2sc)
    a4_nd_all, a4_nd_all_ci, _ = _per_view_paired_deltas("A4", "A4_no_depth", all_sc)

    mean_a4_psnr_all = round(float(np.mean([scene_summary[s]["A4"]["psnr_mean"] for s in all_sc])), 4)
    mean_a4_lpips_all = round(float(np.mean([scene_summary[s]["A4"]["lpips_mean"] for s in all_sc])), 4)
    mean_a0_psnr_all = round(float(np.mean([scene_summary[s]["A0"]["psnr_mean"] for s in all_sc])), 4)
    n_sc_ge18 = sum(1 for s in all_sc if scene_summary[s]["A4"]["psnr_mean"] >= 18.0)

    # Gates (per exact E18 spec!)
    g_delta = (mean_a4_psnr_all - mean_a0_psnr_all >= 3.0) and (a4_a0_all_ci[0] > 0.0)
    g_abs = (mean_a4_psnr_all >= 18.0) and (n_sc_ge18 >= 2) and (mean_a4_lpips_all <= 0.45)
    g_comp = a4_nd_all_ci[0] > 0.0
    all_pass = bool(g_delta and g_abs and g_comp)
    verdict = (
        "PASS — A4 clears all E18 ablation gates (quantitative ablation, non-SOTA)"
        if all_pass
        else f"FAIL — quantitative ablation (non-SOTA / not usable): mean A4={mean_a4_psnr_all:.2f} dB, LPIPS={mean_a4_lpips_all:.4f}, delta={a4_a0_all:+.2f} dB [{a4_a0_all_ci[0]:+.2f}, {a4_a0_all_ci[1]:+.2f}]"
    )

    out = {
        "schema_version": "1.0",
        "experiment_id": "E18_gsplat_ablation",
        "protocol": {
            "iters": args.iters,
            "sh_degree": args.sh_degree,
            "max_side": args.max_side,
            "packed": False,
            "fused_adam": True,
            "seeds": list(args.seeds),
            "lpips_backend": lpips_backend,
            "eval_bg": list(EVAL_BG),
            "a4_max_gaussians": args.max_gaussians,
            "a4_depth_weight": args.depth_weight,
            "a4_normal_weight": args.normal_weight,
            "church_note": "20 folded poses (~178 deg) excluded per E17.2; 10 test views re-selected from 27 kept -> 17 train (<20) + 10 test. Not directly comparable to E08b v2 church.",
        },
        "church_test_views_v2": manifest.get("church", {}).get("church_test_views_v2", []),
        "church_train_views_v2": manifest.get("church", {}).get("church_train_views_v2"),
        "scenes": scene_summary,
        "paired_bootstrap": {
            "n_resamples": 1000,
            "seed": 0,
            "A4_minus_A0_all3": {"delta_mean_db": a4_a0_all, "ci95": a4_a0_all_ci, "n_views": n_v_all},
            "A4_minus_A0_fountain_baalshamin": {"delta_mean_db": a4_a0_2sc, "ci95": a4_a0_2sc_ci, "n_views": n_v_2sc},
            "A4_minus_A4_no_depth_all3": {"delta_mean_db": a4_nd_all, "ci95": a4_nd_all_ci, "n_views": n_v_all},
        },
        "macros": {
            "mean_A0_psnr_db": mean_a0_psnr_all,
            "mean_A4_psnr_db": mean_a4_psnr_all,
            "mean_A4_lpips": mean_a4_lpips_all,
            "n_scenes_A4_ge_18db": n_sc_ge18,
            "mean_A4_minus_A0_db": round(mean_a4_psnr_all - mean_a0_psnr_all, 4),
        },
        "gates": {
            "primary_delta_ge_3db_ci_gt_0": g_delta,
            "absolute_psnr_ge_18_lpips_le_045": g_abs,
            "component_ablation_depth_ci_gt_0": g_comp,
            "all_passed": all_pass,
            "verdict": verdict,
        },
        "runs": all_runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== E18 SUMMARY ===")
    print(json.dumps({"macros": out["macros"], "paired_bootstrap": out["paired_bootstrap"], "gates": out["gates"]}, indent=2))
    print(f"[E18 DONE] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
