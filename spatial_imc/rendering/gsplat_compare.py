"""Paired official gsplat 1.5.3 trainer + slow cinematic side-by-side comparison video renderer.

Trains BOTH a ``da3_unposed`` (deprecated alias: ``clean``) workspace and an unpartitioned ``naive`` workspace under identical
optimizer/regularizer/iteration budgets, holding out the EXACT SAME shared camera view(s).
Renders a slow, constant-arc-length, cubic-eased side-by-side H.264 comparison video
(``Naive unpartitioned`` | ``Spatial-IMC routed``) so geometry stability and artifacts are
immediately visible to human viewers.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
import torch
import torch.nn.functional as F

SH_C0 = 0.28209479177387814


def _patch_win_msvc_jit() -> None:
    import torch.utils.cpp_extension as _ce

    _ce.SUBPROCESS_DECODE_ARGS = ("utf-8", "replace")
    if os.name == "nt":
        orig = _ce._jit_compile

        def _win_jit(*args, **kwargs):
            def _fix(flags):
                out = []
                for fl in flags:
                    if fl == "-Wno-attributes":
                        continue
                    out.append("/O2" if fl == "-O3" else ("/Od" if fl == "-O0" else fl))
                return out + ["/DWIN32_LEAN_AND_MEAN", "/DNOMINMAX"]

            if kwargs.get("extra_cflags"):
                kwargs["extra_cflags"] = _fix(kwargs["extra_cflags"])
            al = list(args)
            if len(al) > 2 and isinstance(al[2], list):
                al[2] = _fix(al[2])
            return orig(*al, **kwargs)

        _ce._jit_compile = _win_jit


def _read_ply_xyz_rgb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    marker = b"end_header\n"
    pos = raw.find(marker)
    lines = raw[:pos].decode("ascii", errors="ignore").splitlines()
    is_bin = any("binary_little_endian" in ln for ln in lines)
    n_verts, props, in_v = 0, [], False
    for ln in lines:
        p = ln.split()
        if not p:
            continue
        if p[0] == "element":
            in_v = p[1] == "vertex"
            if in_v:
                n_verts = int(p[2])
        elif p[0] == "property" and in_v:
            props.append((p[1], p[2]))
    if is_bin:
        tmap = {"float": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4", "uint": "<u4"}
        dt = np.dtype([(nm, tmap[tp]) for tp, nm in props])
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
    hi = float(np.percentile(avg, 98)) * 1.5
    avg = np.clip(avg, 1e-4, max(hi, 1e-3))
    return np.log(avg[:, None].repeat(3, axis=1)).astype(np.float32)


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, device: str = "cuda") -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g /= g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, window_size, window_size).contiguous()


def _ssim(img1: torch.Tensor, img2: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    x = img1.permute(2, 0, 1).unsqueeze(0)
    y = img2.permute(2, 0, 1).unsqueeze(0)
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=3)
    mu_y = F.conv2d(y, window, padding=pad, groups=3)
    sig_x = (F.conv2d(x * x, window, padding=pad, groups=3) - mu_x * mu_x).clamp_min(0.0)
    sig_y = (F.conv2d(y * y, window, padding=pad, groups=3) - mu_y * mu_y).clamp_min(0.0)
    sig_xy = F.conv2d(x * y, window, padding=pad, groups=3) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = ((mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)).clamp_min(1e-6)
    return (num / den).clamp(-1.0, 1.0).mean()


def _load_ws(
    ws: Path,
    max_side: int,
    device: torch.device,
    target_wh: tuple[int, int] | None = None,
    *,
    apply_frame_undistort: bool = True,
):
    tr = json.loads((ws / "transforms.json").read_text(encoding="utf-8"))
    gl_to_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    views = []
    for fr in tr["frames"]:
        ip = ws / fr["file_path"]
        if not ip.is_file():
            continue
        with Image.open(ip) as raw_im:
            im = raw_im.convert("RGB")
        ow, oh = im.size
        fx_orig = float(fr["fl_x"])
        fy_orig = float(fr["fl_y"])
        cx_orig = float(fr["cx"])
        cy_orig = float(fr["cy"])
        k1 = float(fr.get("k1", 0.0) or 0.0)
        k2 = float(fr.get("k2", 0.0) or 0.0)
        p1 = float(fr.get("p1", 0.0) or 0.0)
        p2 = float(fr.get("p2", 0.0) or 0.0)
        already_undist = bool(fr.get("undistorted", False))
        if apply_frame_undistort and not already_undist and any(abs(c) > 1e-12 for c in (k1, k2, p1, p2)):
            import cv2

            rgb_np = np.asarray(im, dtype=np.uint8)
            K_raw = np.array([[fx_orig, 0.0, cx_orig], [0.0, fy_orig, cy_orig], [0.0, 0.0, 1.0]], dtype=np.float64)
            dist = np.array([k1, k2, p1, p2], dtype=np.float64)
            map1, map2 = cv2.initUndistortRectifyMap(K_raw, dist, None, K_raw, (ow, oh), cv2.CV_32FC1)
            rgb_np = cv2.remap(rgb_np, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            im = Image.fromarray(rgb_np, mode="RGB")
        if target_wh is not None:
            nw, nh = target_wh
        else:
            sc = min(1.0, float(max_side) / float(max(ow, oh)))
            nw = max(16, (int(round(ow * sc)) // 2) * 2)
            nh = max(16, (int(round(oh * sc)) // 2) * 2)
        arr = np.asarray(im.resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        sx, sy = float(nw) / float(fr.get("w") or ow), float(nh) / float(fr.get("h") or oh)
        K = np.array(
            [
                [fx_orig * sx, 0.0, cx_orig * sx],
                [0.0, fy_orig * sy, cy_orig * sy],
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
                "dist": (k1, k2, p1, p2),
                "undistorted": already_undist or (apply_frame_undistort and any(abs(c) > 1e-12 for c in (k1, k2, p1, p2))),
                "viewmat": torch.tensor(w2c_cv, device=device),
                "c2w_cv": c2w_cv,
                "image": torch.tensor(arr, device=device),
            }
        )
    ply_path = ws / tr.get("ply_file_path", "points3d_init.ply")
    if not ply_path.is_file():
        for cand in ("points3d_init.ply", "model.ply"):
            if (ws / cand).is_file():
                ply_path = ws / cand
                break
    pts, cols = _read_ply_xyz_rgb(ply_path)
    return views, pts, cols, ply_path.name


def _build_slow_trajectory(views: list[dict], n_frames: int, max_span: int = 12) -> list[dict]:
    """Constant-arc-length, cubic-eased smooth forward-and-back SLERP camera path."""
    centers = np.array([v["c2w_cv"][:3, 3] for v in views], dtype=np.float64)
    rots = np.array([v["c2w_cv"][:3, :3] for v in views], dtype=np.float64)
    rel = centers - centers.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(rel, full_matrices=False)
    order = np.argsort(np.arctan2(rel @ vt[1], rel @ vt[0]))
    ord_c, ord_r = centers[order], rots[order]

    # Pick a clean contiguous arc around the densest region (avoid wild 360 jumps on sparse sets)
    if len(ord_c) > max_span:
        start = max(0, (len(ord_c) - max_span) // 2)
        ord_c = ord_c[start : start + max_span]
        ord_r = ord_r[start : start + max_span]
    ref_v = views[int(order[len(order) // 2])]

    # Constant arc-length parameterization!
    seg = np.linalg.norm(np.diff(ord_c, axis=0), axis=1)
    seg = np.maximum(seg, 1e-4)
    knots = np.concatenate([[0.0], np.cumsum(seg) / seg.sum()])
    knots[0] = 0.0
    knots[-1] = 1.0
    slerp = Slerp(knots, Rotation.from_matrix(ord_r))

    half = n_frames // 2
    u_fwd = np.linspace(0.0, 1.0, half, endpoint=False)
    u_bwd = np.linspace(0.0, 1.0, n_frames - half, endpoint=False)
    # Cosine ease-in-out so turnaround is velvety smooth (zero jerk!)
    t_fwd = 0.5 - 0.5 * np.cos(np.pi * u_fwd)
    t_bwd = 0.5 + 0.5 * np.cos(np.pi * u_bwd)
    ts = np.concatenate([t_fwd, t_bwd])

    traj = []
    for tf in ts:
        tf = float(np.clip(tf, knots[0], knots[-1]))
        pos = np.array([np.interp(tf, knots, ord_c[:, k]) for k in range(3)], dtype=np.float64)
        rc2w = slerp([tf]).as_matrix()[0]
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = rc2w.T.astype(np.float32)
        w2c[:3, 3] = (-rc2w.T @ pos).astype(np.float32)
        traj.append({"w2c": w2c, "K": ref_v["K"].cpu().numpy(), "w": ref_v["w"], "h": ref_v["h"]})
    return traj


def _try_build_lpips(device: torch.device) -> tuple[Any | None, str | None]:
    """Return ``(fn, backend_name)`` where ``fn(pred_hwc, gt_hwc) -> float``, or ``(None, None)``."""
    try:
        import lpips  # type: ignore[import-not-found]

        model = lpips.LPIPS(net="alex").to(device).eval()

        def _score_lpips(pr: torch.Tensor, gt: torch.Tensor) -> float:
            x = pr.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
            y = gt.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
            with torch.no_grad():
                return float(model(x, y).item())

        return _score_lpips, "lpips_alex"
    except Exception:
        pass
    try:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity  # type: ignore[import-not-found]

        metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device).eval()

        def _score_tm(pr: torch.Tensor, gt: torch.Tensor) -> float:
            x = pr.permute(2, 0, 1).unsqueeze(0).clamp(0.0, 1.0)
            y = gt.permute(2, 0, 1).unsqueeze(0).clamp(0.0, 1.0)
            with torch.no_grad():
                return float(metric(x, y).item())

        return _score_tm, "torchmetrics_lpips_alex"
    except Exception:
        return None, None


def _select_equispaced_test_views(shared: list[str], primary: str, num_test_views: int) -> list[str]:
    """Pick ``num_test_views`` equispaced views from ``shared``, always including ``primary``."""
    k = max(1, min(int(num_test_views), len(shared)))
    if k >= len(shared):
        return sorted(shared)
    # Uniformly spaced indices over sorted shared list
    idx = np.linspace(0, len(shared) - 1, num=k, dtype=int)
    chosen = {shared[int(i)] for i in idx}
    chosen.add(primary)
    # Trim or fill to hit exactly k while keeping primary
    while len(chosen) > k:
        rem = [n for n in sorted(chosen) if n != primary]
        chosen.remove(rem[-1])
    if len(chosen) < k:
        for n in shared:
            if n not in chosen:
                chosen.add(n)
                if len(chosen) == k:
                    break
    return sorted(chosen)


def _fit_and_render(
    views: list[dict],
    pts: np.ndarray,
    cols: np.ndarray,
    test_names: set[str],
    *,
    iters: int,
    sh_degree: int,
    max_init_pts: int,
    seed: int = 42,
    lpips_fn: Any | None = None,
    refine_start_iter: int = 300,
    refine_stop_iter: int | None = None,
    refine_every: int = 100,
    reset_every: int = 3000,
    grow_grad2d: float = 0.0004,
    prune_opa: float = 0.01,
):
    from gsplat import DefaultStrategy, rasterization

    device = torch.device("cuda")
    if len(pts) > max_init_pts:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(pts), size=max_init_pts, replace=False))
        pts, cols = pts[idx], cols[idx]

    test_idx = [i for i, v in enumerate(views) if v["name"] in test_names]
    if not test_idx:
        test_idx = [0]
    train_idx = [i for i in range(len(views)) if i not in test_idx]
    if not train_idx:
        train_idx = list(range(len(views)))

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
        "means": torch.optim.Adam([{"params": params["means"], "lr": base_lr, "name": "means"}], eps=1e-15),
        "scales": torch.optim.Adam([{"params": params["scales"], "lr": 5e-3, "name": "scales"}], eps=1e-15),
        "quats": torch.optim.Adam([{"params": params["quats"], "lr": 1e-3, "name": "quats"}], eps=1e-15),
        "opacities": torch.optim.Adam([{"params": params["opacities"], "lr": 5e-2, "name": "opacities"}], eps=1e-15),
        "sh0": torch.optim.Adam([{"params": params["sh0"], "lr": 2.5e-3, "name": "sh0"}], eps=1e-15),
        "shN": torch.optim.Adam([{"params": params["shN"], "lr": 2.5e-3 / 20.0, "name": "shN"}], eps=1e-15),
    }
    eff_refine_stop = int(refine_stop_iter) if refine_stop_iter is not None else min(int(iters * 0.72), 7000)
    strategy = DefaultStrategy(
        verbose=False,
        refine_start_iter=refine_start_iter,
        refine_stop_iter=eff_refine_stop,
        refine_every=refine_every,
        reset_every=reset_every,
        grow_grad2d=grow_grad2d,
        prune_opa=prune_opa,
    )
    strategy.check_sanity(params, optimizers)
    strat_state = strategy.initialize_state(scene_scale=scene_scale)
    win = _gaussian_window(11, 1.5, str(device))

    def _render(viewmat: torch.Tensor, K: torch.Tensor, w: int, h: int, cur_sh: int, bg: torch.Tensor):
        colors = torch.cat([params["sh0"], params["shN"]], dim=1)
        renders, _, info = rasterization(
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
            backgrounds=bg[None],
        )
        return renders[0], info

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    pool: list[int] = []
    for step in range(iters):
        cur_sh = min(sh_degree, step // 700)
        frac = step / float(max(1, iters))
        optimizers["means"].param_groups[0]["lr"] = base_lr * (0.01**frac)
        if not pool:
            pool = list(train_idx)
            rng.shuffle(pool)
        vw = views[pool.pop()]
        bg = torch.rand(3, device=device)
        pred, info = _render(vw["viewmat"], vw["K"], vw["w"], vw["h"], cur_sh, bg)
        gt = vw["image"]
        l1 = F.l1_loss(pred, gt)
        ssim_v = _ssim(pred.clamp(0.0, 1.0), gt, win)
        sc_exp = torch.exp(params["scales"].clamp(-10.0, 1.5))
        aniso = sc_exp.max(dim=-1).values / sc_exp.min(dim=-1).values.clamp_min(1e-6)
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim_v) + 0.01 * F.relu(aniso - 5.0).mean()

        strategy.step_pre_backward(params=params, optimizers=optimizers, state=strat_state, step=step, info=info)
        loss.backward()
        strategy.step_post_backward(params=params, optimizers=optimizers, state=strat_state, step=step, info=info, packed=False)
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)

    train_s = time.perf_counter() - t0
    bg_eval = torch.tensor([0.92, 0.93, 0.95], device=device)
    ps, ss, lps, renders = [], [], [], {}
    with torch.no_grad():
        for vi in test_idx:
            vw = views[vi]
            pr, _ = _render(vw["viewmat"], vw["K"], vw["w"], vw["h"], sh_degree, bg_eval)
            pr = pr.clamp(0.0, 1.0)
            mse = F.mse_loss(pr, vw["image"]).item()
            psnr = -10.0 * math.log10(max(mse, 1e-8))
            sv = float(_ssim(pr, vw["image"], win).item())
            lp = float(lpips_fn(pr, vw["image"])) if lpips_fn is not None else None
            ps.append(psnr)
            ss.append(sv)
            if lp is not None:
                lps.append(lp)
            renders[vw["name"]] = (
                (vw["image"].cpu().numpy() * 255).astype(np.uint8),
                (pr.cpu().numpy() * 255).astype(np.uint8),
                round(psnr, 2),
                round(sv, 4),
            )

    def _render_traj(traj: list[dict], out_w: int, out_h: int) -> list[np.ndarray]:
        frames = []
        with torch.no_grad():
            for pose in traj:
                # Adjust K if view aspect differs
                sx, sy = float(out_w) / float(pose["w"]), float(out_h) / float(pose["h"])
                K = pose["K"].copy()
                K[0, :] *= sx
                K[1, :] *= sy
                fr, _ = _render(
                    torch.tensor(pose["w2c"], device=device),
                    torch.tensor(K, device=device),
                    out_w,
                    out_h,
                    sh_degree,
                    bg_eval,
                )
                frames.append((fr.clamp(0.0, 1.0).cpu().numpy() * 255).astype(np.uint8))
        return frames

    meta = {
        "num_train_views": len(train_idx),
        "num_test_views": len(test_idx),
        "init_gaussians": int(len(pts)),
        "final_gaussians": int(len(params["means"])),
        "train_seconds": round(train_s, 1),
        "test_psnr_db": round(float(np.mean(ps)), 2),
        "test_ssim": round(float(np.mean(ss)), 4),
        "test_lpips": round(float(np.mean(lps)), 4) if lps else None,
    }
    return meta, renders, _render_traj


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates: list[Path] = []
    windir = os.environ.get("WINDIR")
    if windir:
        fonts_dir = Path(windir) / "Fonts"
        candidates.extend(fonts_dir / fn for fn in ("segoeui.ttf", "arial.ttf", "calibri.ttf"))
    candidates.extend([
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ])
    for p in candidates:
        if p.is_file():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def _compose_side_by_side_video(
    left_frames: list[np.ndarray],
    right_frames: list[np.ndarray],
    left_label: str,
    right_label: str,
    out_mp4: Path,
    fps: int,
    ffmpeg_path: str,
) -> None:
    tmp = out_mp4.parent / "_sbs_frames"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    h, w = right_frames[0].shape[:2]
    bar_h = 44
    gap = 4
    total_w = w * 2 + gap
    total_h = h + bar_h
    font = _load_font(14)

    for i, (lf, rf) in enumerate(zip(left_frames, right_frames)):
        canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)
        canvas[:h, :w] = lf
        canvas[:h, w + gap :] = rf
        # Hairline divider
        canvas[:h, w : w + gap] = 229
        im = Image.fromarray(canvas)
        dr = ImageDraw.Draw(im)
        dr.text((12, h + 14), left_label, fill=(86, 96, 112), font=font)
        dr.text((w + gap + 12, h + 14), right_label, fill=(20, 23, 28), font=font)
        im.save(tmp / f"f_{i:04d}.png")

    proc = subprocess.run(
        [
            ffmpeg_path, "-y", "-framerate", str(fps),
            "-i", str(tmp / "f_%04d.png"),
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-preset", "fast", "-crf", "24",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr[-600:]}")
    shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-ws", type=Path, required=True)
    ap.add_argument("--naive-ws", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--scene-name", required=True)
    ap.add_argument("--naive-label", default="Naive unpartitioned DA3")
    ap.add_argument("--clean-label", default="Spatial-IMC routed")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--num-test-views", type=int, default=10)
    ap.add_argument("--skip-video", action="store_true", help="Skip rendering comparison MP4 (faster metrics-only v2 run).")
    ap.add_argument("--max-side", type=int, default=560)
    ap.add_argument("--sh-degree", type=int, default=2)
    ap.add_argument("--max-init-pts", type=int, default=100_000)
    ap.add_argument("--allow-unequal-init", action="store_true", help="Disable hard equal init_gaussians check (not recommended).")
    ap.add_argument("--refine-start-iter", type=int, default=300)
    ap.add_argument("--refine-stop-iter", type=int, default=None, help="Defaults to min(int(iters*0.72), 7000) to avoid sparse-view over-densification.")
    ap.add_argument("--refine-every", type=int, default=100)
    ap.add_argument("--reset-every", type=int, default=3000)
    ap.add_argument("--grow-grad2d", type=float, default=0.0004)
    ap.add_argument("--prune-opa", type=float, default=0.01)
    ap.add_argument("--video-seconds", type=float, default=12.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    ap.add_argument("--force-test-name", default=None)
    ap.add_argument("--max-arc-views", type=int, default=14)
    args = ap.parse_args()

    _patch_win_msvc_jit()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    cv, cp, cc, clean_ply_name = _load_ws(args.clean_ws, args.max_side, device)
    cw, ch = cv[0]["w"], cv[0]["h"]
    # Render naive workspace at the same resolution for crisp side-by-side layout
    nv, np_, nc, naive_ply_name = _load_ws(args.naive_ws, args.max_side, device, target_wh=(cw, ch))

    raw_clean_pts = int(len(cp))
    raw_naive_pts = int(len(np_))
    shared_init_budget = min(raw_clean_pts, raw_naive_pts, int(args.max_init_pts))
    if shared_init_budget < 100:
        raise RuntimeError(f"Insufficient init points: clean={raw_clean_pts}, naive={raw_naive_pts}")
    if (not args.allow_unequal_init) and (raw_clean_pts < 10_000 or raw_naive_pts < 10_000):
        raise RuntimeError(
            f"Refusing sparse init workspace: clean={raw_clean_pts} ({clean_ply_name}), "
            f"naive={raw_naive_pts} ({naive_ply_name}). Pass dense DA3 exports (>=10k pts) "
            "or --allow-unequal-init explicitly."
        )
    eff_refine_stop = int(args.refine_stop_iter) if args.refine_stop_iter is not None else min(int(args.iters * 0.72), 7000)

    shared = sorted({v["name"] for v in cv} & {v["name"] for v in nv})
    if not shared:
        raise RuntimeError(f"No shared image names between {args.clean_ws} and {args.naive_ws}")
    primary = args.force_test_name if (args.force_test_name in shared) else shared[0]
    # Hold out >=10 equispaced shared views (identical view names for both clean & naive)
    test_list = _select_equispaced_test_views(shared, primary, args.num_test_views)
    test_names = set(test_list)
    lpips_fn, lpips_backend = _try_build_lpips(device)
    print(f"[{args.scene_name}] LPIPS backend: {lpips_backend or 'unavailable (recording null)'}", flush=True)

    n_frames = max(48, int(round(args.video_seconds * args.fps)))
    clean_traj = _build_slow_trajectory(cv, n_frames, max_span=args.max_arc_views)
    naive_traj = _build_slow_trajectory(nv, n_frames, max_span=args.max_arc_views)

    print(
        f"[{args.scene_name}] Clean={len(cv)} views ({cw}x{ch}, raw={raw_clean_pts} {clean_ply_name}), "
        f"Naive={len(nv)} views (raw={raw_naive_pts} {naive_ply_name}), "
        f"shared_init_budget={shared_init_budget}, shared_test={len(test_list)}, iters={args.iters}, "
        f"refine_stop={eff_refine_stop}, reset_every={args.reset_every}, grow_grad2d={args.grow_grad2d}",
        flush=True,
    )
    sched_kw = {
        "refine_start_iter": args.refine_start_iter,
        "refine_stop_iter": eff_refine_stop,
        "refine_every": args.refine_every,
        "reset_every": args.reset_every,
        "grow_grad2d": args.grow_grad2d,
        "prune_opa": args.prune_opa,
    }
    c_meta, c_ren, c_rtraj = _fit_and_render(
        cv, cp, cc, test_names, iters=args.iters, sh_degree=args.sh_degree,
        max_init_pts=shared_init_budget, lpips_fn=lpips_fn, **sched_kw,
    )
    clean_frames = [] if args.skip_video else c_rtraj(clean_traj, cw, ch)
    print(f"[{args.scene_name}] CLEAN done: init={c_meta['init_gaussians']:,} PSNR={c_meta['test_psnr_db']} dB SSIM={c_meta['test_ssim']} LPIPS={c_meta['test_lpips']} N={c_meta['final_gaussians']:,} ({c_meta['train_seconds']}s)", flush=True)

    n_meta, n_ren, n_rtraj = _fit_and_render(
        nv, np_, nc, test_names, iters=args.iters, sh_degree=args.sh_degree,
        max_init_pts=shared_init_budget, lpips_fn=lpips_fn, **sched_kw,
    )
    naive_frames = [] if args.skip_video else n_rtraj(naive_traj, cw, ch)
    print(f"[{args.scene_name}] NAIVE done: init={n_meta['init_gaussians']:,} PSNR={n_meta['test_psnr_db']} dB SSIM={n_meta['test_ssim']} LPIPS={n_meta['test_lpips']} N={n_meta['final_gaussians']:,} ({n_meta['train_seconds']}s)", flush=True)

    if (not args.allow_unequal_init) and (c_meta["init_gaussians"] != n_meta["init_gaussians"]):
        raise RuntimeError(
            f"Equal init_gaussians violation: clean={c_meta['init_gaussians']} vs naive={n_meta['init_gaussians']}"
        )

    gt_u8, c_u8, c_p0, c_s0 = c_ren[primary]
    _, n_u8, n_p0, n_s0 = n_ren[primary]
    Image.fromarray(gt_u8).save(args.out_dir / "heldout_gt.png")
    Image.fromarray(c_u8).save(args.out_dir / "heldout_clean.png")
    Image.fromarray(n_u8).save(args.out_dir / "heldout_naive.png")

    mp4_path = args.out_dir / "compare.mp4"
    if not args.skip_video:
        _compose_side_by_side_video(
            naive_frames,
            clean_frames,
            f"{args.naive_label}  ({n_meta['test_psnr_db']:.1f} dB / SSIM {n_meta['test_ssim']:.3f})",
            f"{args.clean_label}  ({c_meta['test_psnr_db']:.1f} dB / SSIM {c_meta['test_ssim']:.3f})",
            mp4_path,
            args.fps,
            args.ffmpeg,
        )

    lpips_delta = (
        round(c_meta["test_lpips"] - n_meta["test_lpips"], 4)
        if (c_meta["test_lpips"] is not None and n_meta["test_lpips"] is not None)
        else None
    )
    out = {
        "scene": args.scene_name,
        "resolution": [cw, ch],
        "video_seconds": args.video_seconds,
        "fps": args.fps,
        "frames": n_frames,
        "iterations": args.iters,
        "sh_degree": args.sh_degree,
        "num_test_views_requested": int(args.num_test_views),
        "shared_test_views": test_list,
        "shared_init_budget": shared_init_budget,
        "clean_ply_path": clean_ply_name,
        "naive_ply_path": naive_ply_name,
        "clean_raw_ply_points": raw_clean_pts,
        "naive_raw_ply_points": raw_naive_pts,
        "schedule": sched_kw,
        "lpips_backend": lpips_backend,
        "primary_view": primary,
        "primary_clean_psnr_db": c_p0,
        "primary_clean_ssim": c_s0,
        "primary_naive_psnr_db": n_p0,
        "primary_naive_ssim": n_s0,
        "psnr_delta_db": round(c_meta["test_psnr_db"] - n_meta["test_psnr_db"], 2),
        "ssim_delta": round(c_meta["test_ssim"] - n_meta["test_ssim"], 4),
        "lpips_delta": lpips_delta,
        "clean": c_meta,
        "naive": n_meta,
        "compare_mp4": str(mp4_path) if not args.skip_video else None,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE {args.scene_name}] ΔPSNR={out['psnr_delta_db']:+.2f} dB | ΔSSIM={out['ssim_delta']:+.4f} | -> {mp4_path}", flush=True)


if __name__ == "__main__":
    main()
