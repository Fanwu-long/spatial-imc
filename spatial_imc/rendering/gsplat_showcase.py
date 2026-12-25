"""High-quality official gsplat 3DGS trainer & showcase renderer for Spatial-IMC.

Trains a real SH-degree-3 3D Gaussian Splatting model with adaptive densification
(DefaultStrategy: clone/split/prune) directly from a Spatial-IMC ``export_to_3dgs.py``
workspace (``transforms.json`` + ``points3d_init.ply`` + ``images/``), using the
official CUDA-accelerated ``gsplat`` rasterizer.

Exports:
  - ``metrics.json`` (init vs final held-out novel-view PSNR/SSIM, Gaussians, train time)
  - ``heldout_gt.png`` / ``heldout_render.png`` (for before/after drag-slider comparison)
  - ``flythrough.mp4`` (smooth real-camera-ring SLERP H.264 video)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
import torch
import torch.nn.functional as F

SH_C0 = 0.28209479177387814


def _read_ply_xyz_rgb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    marker = b"end_header\n"
    pos = raw.find(marker)
    if pos < 0:
        raise ValueError(f"Invalid PLY header: {path}")
    lines = raw[:pos].decode("ascii", errors="ignore").splitlines()
    is_bin = any("binary_little_endian" in ln for ln in lines)
    n_verts = 0
    props: list[tuple[str, str]] = []
    in_v = False
    for ln in lines:
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "element":
            in_v = parts[1] == "vertex"
            if in_v:
                n_verts = int(parts[2])
        elif parts[0] == "property" and in_v:
            props.append((parts[1], parts[2]))
    if is_bin:
        tmap = {"float": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4", "uint": "<u4"}
        dt = np.dtype([(name, tmap[tp]) for tp, name in props])
        arr = np.frombuffer(raw[pos + len(marker) : pos + len(marker) + n_verts * dt.itemsize], dtype=dt)
        pts = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
        if "red" in arr.dtype.names:
            cols = np.stack([arr["red"], arr["green"], arr["blue"]], axis=1).astype(np.float32) / 255.0
        else:
            cols = np.full((n_verts, 3), 0.7, dtype=np.float32)
        return pts, cols
    body = raw[pos + len(marker) :].decode("ascii", errors="ignore").splitlines()[:n_verts]
    pts_l, cols_l = [], []
    for ln in body:
        v = ln.split()
        pts_l.append([float(v[0]), float(v[1]), float(v[2])])
        cols_l.append([float(v[3]) / 255.0, float(v[4]) / 255.0, float(v[5]) / 255.0] if len(v) >= 6 else [0.7, 0.7, 0.7])
    return np.asarray(pts_l, dtype=np.float32), np.asarray(cols_l, dtype=np.float32)


def _knn_init_scales(pts: np.ndarray, k: int = 3) -> np.ndarray:
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=min(k + 1, len(pts)))
    avg = np.sqrt(np.mean(np.square(dists[:, 1:]), axis=1))
    avg = np.clip(avg, 1e-4, np.percentile(avg, 98) * 1.5)
    return np.log(avg[:, None].repeat(3, axis=1)).astype(np.float32)


def _rgb_to_sh(rgb: np.ndarray) -> np.ndarray:
    return (rgb - 0.5) / SH_C0


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, device: str = "cuda") -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    win2d = g[:, None] * g[None, :]
    return win2d.expand(3, 1, window_size, window_size).contiguous()


def _ssim(img1: torch.Tensor, img2: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    # img1, img2: (H, W, 3) in [0, 1]
    x = img1.permute(2, 0, 1).unsqueeze(0)
    y = img2.permute(2, 0, 1).unsqueeze(0)
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=3)
    mu_y = F.conv2d(y, window, padding=pad, groups=3)
    sig_x = (F.conv2d(x * x, window, padding=pad, groups=3) - mu_x * mu_x).clamp_min(0.0)
    sig_y = (F.conv2d(y * y, window, padding=pad, groups=3) - mu_y * mu_y).clamp_min(0.0)
    sig_xy = F.conv2d(x * y, window, padding=pad, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = ((mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)).clamp_min(1e-6)
    return (num / den).clamp(-1.0, 1.0).mean()


def _load_workspace(workspace: Path, max_side: int, device: torch.device) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    tr = json.loads((workspace / "transforms.json").read_text(encoding="utf-8"))
    gl_to_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    views: list[dict[str, Any]] = []
    for fr in tr["frames"]:
        ip = workspace / fr["file_path"]
        if not ip.is_file():
            continue
        with Image.open(ip) as raw_im:
            im = raw_im.convert("RGB")
        ow, oh = im.size
        sc = min(1.0, float(max_side) / float(max(ow, oh)))
        nw = max(16, (int(round(ow * sc)) // 2) * 2)
        nh = max(16, (int(round(oh * sc)) // 2) * 2)
        arr = np.asarray(im.resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        sx, sy = float(nw) / float(fr.get("w") or ow), float(nh) / float(fr.get("h") or oh)
        K = np.array(
            [
                [float(fr["fl_x"]) * sx, 0.0, float(fr["cx"]) * sx],
                [0.0, float(fr["fl_y"]) * sy, float(fr["cy"]) * sy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        c2w_cv = np.asarray(fr["transform_matrix"], dtype=np.float64).reshape(4, 4) @ gl_to_cv
        w2c_cv = np.linalg.inv(c2w_cv).astype(np.float32)
        views.append(
            {
                "name": Path(fr["file_path"]).name,
                "w": nw,
                "h": nh,
                "K": torch.tensor(K, device=device),
                "viewmat": torch.tensor(w2c_cv, device=device),
                "c2w_cv": c2w_cv,
                "image": torch.tensor(arr, device=device),
            }
        )
    pts, cols = _read_ply_xyz_rgb(workspace / "points3d_init.ply")
    return views, pts, cols


def train_gsplat(
    workspace: Path,
    out_dir: Path,
    *,
    iters: int = 3500,
    max_side: int = 720,
    sh_degree: int = 3,
    holdout_every: int = 8,
    force_test_name: str | None = None,
    max_init_pts: int = 60_000,
    video_frames: int = 120,
    fps: int = 24,
    ffmpeg_path: str = "ffmpeg",
) -> dict[str, Any]:
    # Work around PyTorch cpp_extension OEM/cp1 decoding and gsplat GCC flag bugs on Windows MSVC.
    import os as _os
    import torch.utils.cpp_extension as _ce
    _ce.SUBPROCESS_DECODE_ARGS = ("utf-8", "replace")
    if _os.name == "nt":
        _orig_jit = _ce._jit_compile
        def _win_jit_compile(*args, **kwargs):
            if kwargs.get("extra_cflags"):
                fixed = []
                for fl in kwargs["extra_cflags"]:
                    if fl == "-Wno-attributes":
                        continue
                    fixed.append("/O2" if fl == "-O3" else ("/Od" if fl == "-O0" else fl))
                fixed += ["/DWIN32_LEAN_AND_MEAN", "/DNOMINMAX"]
                kwargs["extra_cflags"] = fixed
            # Also handle positional extra_cflags (index 2 in _jit_compile signature)
            args_l = list(args)
            if len(args_l) > 2 and isinstance(args_l[2], list):
                fixed = []
                for fl in args_l[2]:
                    if fl == "-Wno-attributes":
                        continue
                    fixed.append("/O2" if fl == "-O3" else ("/Od" if fl == "-O0" else fl))
                fixed += ["/DWIN32_LEAN_AND_MEAN", "/DNOMINMAX"]
                args_l[2] = fixed
            return _orig_jit(*args_l, **kwargs)
        _ce._jit_compile = _win_jit_compile
    from gsplat import DefaultStrategy, rasterization

    device = torch.device("cuda")
    out_dir.mkdir(parents=True, exist_ok=True)
    views, pts, cols = _load_workspace(workspace, max_side=max_side, device=device)
    if len(pts) > max_init_pts:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(len(pts), size=max_init_pts, replace=False))
        pts, cols = pts[idx], cols[idx]

    test_idx = [i for i in range(len(views)) if i % holdout_every == 0]
    if force_test_name:
        match = [i for i, v in enumerate(views) if v["name"] == force_test_name]
        for mi in match:
            if mi not in test_idx:
                test_idx.append(mi)
        test_idx = sorted(test_idx)
    train_idx = [i for i in range(len(views)) if i not in test_idx]
    if not train_idx:
        train_idx, test_idx = list(range(len(views) - 1)), [len(views) - 1]

    centers = np.array([v["c2w_cv"][:3, 3] for v in views], dtype=np.float32)
    scene_scale = float(max(1.0, np.max(np.linalg.norm(centers - np.mean(centers, axis=0, keepdims=True), axis=1)) * 1.1))

    n_sh = (sh_degree + 1) ** 2
    sh0 = _rgb_to_sh(np.clip(cols, 0.0, 1.0)).astype(np.float32)[:, None, :]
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

    # Standard Kerbl / gsplat learning rates scaled to scene radius
    base_means_lr = 1.6e-4 * scene_scale
    optimizers = {
        "means": torch.optim.Adam([{"params": params["means"], "lr": base_means_lr, "name": "means"}], eps=1e-15),
        "scales": torch.optim.Adam([{"params": params["scales"], "lr": 5e-3, "name": "scales"}], eps=1e-15),
        "quats": torch.optim.Adam([{"params": params["quats"], "lr": 1e-3, "name": "quats"}], eps=1e-15),
        "opacities": torch.optim.Adam([{"params": params["opacities"], "lr": 5e-2, "name": "opacities"}], eps=1e-15),
        "sh0": torch.optim.Adam([{"params": params["sh0"], "lr": 2.5e-3, "name": "sh0"}], eps=1e-15),
        "shN": torch.optim.Adam([{"params": params["shN"], "lr": 2.5e-3 / 20.0, "name": "shN"}], eps=1e-15),
    }

    strategy = DefaultStrategy(
        verbose=False,
        refine_start_iter=300,
        refine_stop_iter=int(iters * 0.72),
        refine_every=100,
        reset_every=1500,
        grow_grad2d=0.00025,
        prune_opa=0.01,
    )
    strategy.check_sanity(params, optimizers)
    strat_state = strategy.initialize_state(scene_scale=scene_scale)
    win = _gaussian_window(11, 1.5, str(device))

    def _render(viewmat: torch.Tensor, K: torch.Tensor, w: int, h: int, cur_sh: int, bg_rgb: torch.Tensor):
        colors = torch.cat([params["sh0"], params["shN"]], dim=1)
        renders, alphas, info = rasterization(
            means=params["means"],
            quats=F.normalize(params["quats"], dim=-1),
            scales=torch.exp(params["scales"].clamp(-10.0, 1.5)),
            opacities=torch.sigmoid(params["opacities"]),
            colors=colors,
            viewmats=viewmat[None],
            Ks=K[None],
            width=w,
            height=h,
            sh_degree=cur_sh,
            packed=False,
            backgrounds=bg_rgb[None],
        )
        return renders[0], alphas[0], info

    def _eval(idxs: list[int], cur_sh: int) -> tuple[float, float, list[tuple[str, np.ndarray, np.ndarray, float, float]]]:
        ps, ss, samples = [], [], []
        bg_eval = torch.tensor([0.85, 0.87, 0.89], device=device)
        with torch.no_grad():
            for vi in idxs:
                vw = views[vi]
                pr, _, _ = _render(vw["viewmat"], vw["K"], vw["w"], vw["h"], cur_sh, bg_eval)
                pr = pr.clamp(0.0, 1.0)
                mse = F.mse_loss(pr, vw["image"]).item()
                psnr = -10.0 * math.log10(max(mse, 1e-8))
                sv = float(_ssim(pr, vw["image"], win).item())
                ps.append(psnr)
                ss.append(sv)
                samples.append((vw["name"], vw["image"].cpu().numpy(), pr.cpu().numpy(), psnr, sv))
        return float(np.mean(ps)), float(np.mean(ss)), samples

    init_psnr, init_ssim, _ = _eval(test_idx, 0)
    print(f"[gsplat step    0/{iters}] INIT PSNR={init_psnr:.2f} dB | SSIM={init_ssim:.4f} | N={len(params['means']):,}", flush=True)

    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    pool: list[int] = []
    for step in range(iters):
        cur_sh = min(sh_degree, step // 600)
        frac = step / float(max(1, iters))
        optimizers["means"].param_groups[0]["lr"] = base_means_lr * (0.01 ** frac)
        if not pool:
            pool = list(train_idx)
            rng.shuffle(pool)
        vw = views[pool.pop()]
        bg = torch.rand(3, device=device)
        pred, _, info = _render(vw["viewmat"], vw["K"], vw["w"], vw["h"], cur_sh, bg)
        gt = vw["image"]
        l1 = F.l1_loss(pred, gt)
        ssim_v = _ssim(pred.clamp(0.0, 1.0), gt, win)
        # Anisotropy hinge regularizer: keeps splats crisp on walls/bushes while killing >5:1 needle spikes
        sc_exp = torch.exp(params["scales"].clamp(-10.0, 1.5))
        aniso = sc_exp.max(dim=-1).values / sc_exp.min(dim=-1).values.clamp_min(1e-6)
        aniso_reg = 0.01 * F.relu(aniso - 5.0).mean()
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim_v) + aniso_reg

        strategy.step_pre_backward(params=params, optimizers=optimizers, state=strat_state, step=step, info=info)
        loss.backward()
        strategy.step_post_backward(params=params, optimizers=optimizers, state=strat_state, step=step, info=info, packed=False)

        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)

        if (step + 1) % 500 == 0 or step == iters - 1:
            p_cur, s_cur, _ = _eval(test_idx, cur_sh)
            print(
                f"[gsplat step {step+1:4d}/{iters}] loss={loss.item():.4f} | "
                f"Test PSNR={p_cur:.2f} dB | SSIM={s_cur:.4f} | N={len(params['means']):,} | sh={cur_sh}",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    final_psnr, final_ssim, samples = _eval(test_idx, sh_degree)

    # Save primary held-out GT & render (prefer force_test_name when present)
    chosen = samples[0]
    if force_test_name:
        for s in samples:
            if s[0] == force_test_name:
                chosen = s
                break
    primary_name, gt0, pr0, p0, s0 = chosen
    Image.fromarray((np.clip(gt0, 0, 1) * 255).astype(np.uint8)).save(out_dir / "heldout_gt.png")
    Image.fromarray((np.clip(pr0, 0, 1) * 255).astype(np.uint8)).save(out_dir / "heldout_render.png")
    held_dir = out_dir / "heldout"
    held_dir.mkdir(exist_ok=True)
    for n, gti, pri, _, _ in samples:
        stem = Path(n).stem
        Image.fromarray((np.clip(gti, 0, 1) * 255).astype(np.uint8)).save(held_dir / f"{stem}_gt.png")
        Image.fromarray((np.clip(pri, 0, 1) * 255).astype(np.uint8)).save(held_dir / f"{stem}_render.png")

    # Render smooth SLERP video along the real ordered camera ring
    frames_dir = out_dir / "_frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    rots = np.array([v["c2w_cv"][:3, :3] for v in views])
    c_mean = centers.mean(axis=0)
    rel = centers - c_mean[None, :]
    _, _, vt = np.linalg.svd(rel, full_matrices=False)
    order = np.argsort(np.arctan2(rel @ vt[1], rel @ vt[0]))
    ord_c = centers[order]
    ord_r = rots[order]
    ref_v = views[int(order[len(order) // 2])]
    knots = np.linspace(0.0, 1.0, len(ord_c))
    slerp = Slerp(knots, Rotation.from_matrix(ord_r))
    half = video_frames // 2
    ts = np.concatenate([np.linspace(0.0, 1.0, half, endpoint=False), np.linspace(1.0, 0.0, video_frames - half, endpoint=False)])
    bg_vid = torch.tensor([0.92, 0.93, 0.95], device=device)

    with torch.no_grad():
        for fi, t_val in enumerate(ts):
            tf = float(np.clip(t_val, 0.0, 1.0))
            pos = np.array([np.interp(tf, knots, ord_c[:, k]) for k in range(3)], dtype=np.float64)
            rc2w = slerp([tf]).as_matrix()[0]
            w2c = np.eye(4, dtype=np.float32)
            w2c[:3, :3] = rc2w.T.astype(np.float32)
            w2c[:3, 3] = (-rc2w.T @ pos).astype(np.float32)
            fr, _, _ = _render(torch.tensor(w2c, device=device), ref_v["K"], ref_v["w"], ref_v["h"], sh_degree, bg_vid)
            u8 = (np.clip(fr.cpu().numpy(), 0.0, 1.0) * 255).astype(np.uint8)
            Image.fromarray(u8).save(frames_dir / f"f_{fi:03d}.png")

    mp4_path = out_dir / "flythrough.mp4"
    subprocess.run(
        [
            ffmpeg_path, "-y", "-framerate", str(fps),
            "-i", str(frames_dir / "f_%03d.png"),
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
            str(mp4_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    shutil.rmtree(frames_dir, ignore_errors=True)

    metrics = {
        "workspace": str(workspace),
        "renderer": "gsplat_1.5.3_DefaultStrategy",
        "sh_degree": sh_degree,
        "resolution": [views[0]["w"], views[0]["h"]],
        "num_train_views": len(train_idx),
        "num_test_views": len(test_idx),
        "iterations": iters,
        "init_gaussians": int(len(pts)),
        "final_gaussians": int(len(params["means"])),
        "train_seconds": round(train_sec, 1),
        "init_test_psnr_db": round(init_psnr, 2),
        "init_test_ssim": round(init_ssim, 4),
        "test_psnr_db": round(final_psnr, 2),
        "test_ssim": round(final_ssim, 4),
        "primary_heldout_view": primary_name,
        "primary_heldout_psnr_db": round(p0, 2),
        "primary_heldout_ssim": round(s0, 4),
        "per_test_view": [{"name": n, "psnr_db": round(p, 2), "ssim": round(s, 4)} for n, _, _, p, s in samples],
        "flythrough_mp4": str(mp4_path),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[DONE gsplat] {workspace.name}: {init_psnr:.2f} -> {final_psnr:.2f} dB | SSIM {init_ssim:.4f} -> {final_ssim:.4f} | N={metrics['final_gaussians']:,} | {train_sec:.1f}s", flush=True)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Train official gsplat 3DGS from a Spatial-IMC workspace.")
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=3500)
    ap.add_argument("--max-side", type=int, default=720)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--max-init-pts", type=int, default=60_000)
    ap.add_argument("--force-test-name", default=None)
    ap.add_argument("--video-frames", type=int, default=120)
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    args = ap.parse_args()
    train_gsplat(
        args.workspace,
        args.out_dir,
        iters=args.iters,
        max_side=args.max_side,
        sh_degree=args.sh_degree,
        force_test_name=args.force_test_name,
        max_init_pts=args.max_init_pts,
        video_frames=args.video_frames,
        ffmpeg_path=args.ffmpeg,
    )


if __name__ == "__main__":
    main()
