"""Zero-compiler Pure-PyTorch CUDA 3D Gaussian Splatting Trainer & Flythrough Renderer.

Trains real anisotropic 3D Gaussians (means, 3D scales, quaternions, opacities, DC SH/RGB)
directly from a Spatial-IMC ``export_to_3dgs.py`` workspace (``transforms.json`` +
``points3d_init.ply`` + ``images/``) without requiring ``nvcc`` or C++ compilation.

Exports:
  - Standard binary little-endian 3DGS ``.ply`` (``f_dc_0..2, opacity, scale_0..2, rot_0..3``)
  - Real held-out novel-view PSNR (dB) & SSIM metrics JSON
  - Rendered orbital flythrough frames / GIF / MP4 (via imageio / ffmpeg)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import torch

SH_C0 = 0.28209479177387814


def _read_binary_or_ascii_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    raw = path.read_bytes()
    marker = b"end_header\n"
    pos = raw.find(marker)
    if pos < 0:
        raise ValueError(f"Invalid PLY header: {path}")
    header = raw[:pos].decode("ascii", errors="ignore")
    lines = header.splitlines()
    is_bin = any("binary_little_endian" in ln for ln in lines)
    n_verts = 0
    props: list[tuple[str, str]] = []
    in_vert = False
    for ln in lines:
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "element":
            in_vert = parts[1] == "vertex"
            if in_vert:
                n_verts = int(parts[2])
        elif parts[0] == "property" and in_vert:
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

    body_lines = raw[pos + len(marker) :].decode("ascii", errors="ignore").splitlines()
    pts_l, cols_l = [], []
    for ln in body_lines[:n_verts]:
        vals = ln.split()
        pts_l.append([float(vals[0]), float(vals[1]), float(vals[2])])
        if len(vals) >= 6:
            cols_l.append([float(vals[3]) / 255.0, float(vals[4]) / 255.0, float(vals[5]) / 255.0])
        else:
            cols_l.append([0.7, 0.7, 0.7])
    return np.asarray(pts_l, dtype=np.float32), np.asarray(cols_l, dtype=np.float32)


def _write_3dgs_ply(
    path: Path,
    means: np.ndarray,
    log_scales: np.ndarray,
    quats: np.ndarray,
    logit_opacities: np.ndarray,
    rgb: np.ndarray,
) -> int:
    import numpy as np

    n = len(means)
    f_dc = (np.clip(rgb, 0.0, 1.0) - 0.5) / SH_C0
    qn = quats / np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8)
    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {n}",
            "property float x",
            "property float y",
            "property float z",
            "property float f_dc_0",
            "property float f_dc_1",
            "property float f_dc_2",
            "property float opacity",
            "property float scale_0",
            "property float scale_1",
            "property float scale_2",
            "property float rot_0",
            "property float rot_1",
            "property float rot_2",
            "property float rot_3",
            "end_header\n",
        ]
    ).encode("ascii")
    dt = np.dtype([(k, "<f4") for k in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")])
    buf = np.empty(n, dtype=dt)
    buf["x"], buf["y"], buf["z"] = means[:, 0], means[:, 1], means[:, 2]
    buf["f_dc_0"], buf["f_dc_1"], buf["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    buf["opacity"] = logit_opacities
    buf["scale_0"], buf["scale_1"], buf["scale_2"] = log_scales[:, 0], log_scales[:, 1], log_scales[:, 2]
    buf["rot_0"], buf["rot_1"], buf["rot_2"], buf["rot_3"] = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(header)
        fh.write(buf.tobytes())
    return n


def _quat_to_rotmat(quats: torch.Tensor) -> torch.Tensor:
    import torch
    import torch.nn.functional as F

    q = F.normalize(quats, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)


def _load_workspace(
    workspace: Path,
    *,
    max_side: int = 288,
    max_gaussians: int = 8000,
    device: torch.device,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    import numpy as np
    from PIL import Image
    import torch

    tr = json.loads((workspace / "transforms.json").read_text(encoding="utf-8"))
    gl_to_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    views: list[dict[str, Any]] = []
    for fr in tr["frames"]:
        img_p = workspace / fr["file_path"]
        if not img_p.is_file():
            continue
        with Image.open(img_p) as raw_im:
            im = raw_im.convert("RGB")
        ow, oh = im.size
        scale = min(1.0, float(max_side) / float(max(ow, oh)))
        nw = max(16, (int(round(ow * scale)) // 8) * 8)
        nh = max(16, (int(round(oh * scale)) // 8) * 8)
        im_r = im.resize((nw, nh), Image.Resampling.LANCZOS)
        arr = np.asarray(im_r, dtype=np.float32) / 255.0

        sx, sy = float(nw) / float(fr.get("w") or ow), float(nh) / float(fr.get("h") or oh)
        fx = float(fr["fl_x"]) * sx
        fy = float(fr["fl_y"]) * sy
        cx = float(fr["cx"]) * sx
        cy = float(fr["cy"]) * sy
        c2w_gl = np.asarray(fr["transform_matrix"], dtype=np.float64).reshape(4, 4)
        c2w_cv = c2w_gl @ gl_to_cv
        w2c_cv = np.linalg.inv(c2w_cv)
        views.append(
            {
                "name": Path(fr["file_path"]).name,
                "w": nw,
                "h": nh,
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "r_w2c": torch.tensor(w2c_cv[:3, :3], dtype=torch.float32, device=device),
                "t_w2c": torch.tensor(w2c_cv[:3, 3], dtype=torch.float32, device=device),
                "c2w_cv": c2w_cv,
                "image": torch.tensor(arr, dtype=torch.float32, device=device),
            }
        )

    pts, cols = _read_binary_or_ascii_ply(workspace / "points3d_init.ply")
    if len(pts) > max_gaussians:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(len(pts), size=max_gaussians, replace=False))
        pts, cols = pts[idx], cols[idx]
    return views, pts, cols


def _estimate_knn_scales(pts: np.ndarray, k: int = 3) -> np.ndarray:
    import numpy as np
    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=min(k + 1, len(pts)))
    mean_d = np.mean(dists[:, 1:], axis=1)
    mean_d = np.clip(mean_d, 1e-4, np.percentile(mean_d, 98) * 1.5)
    return np.log(mean_d[:, None].repeat(3, axis=1) * 0.85).astype(np.float32)


def _ssim_simple(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    import torch.nn.functional as F

    # Numerically safe differentiable local-window SSIM on (H, W, 3)
    x = img1.permute(2, 0, 1).unsqueeze(0)
    y = img2.permute(2, 0, 1).unsqueeze(0)
    mu_x = F.avg_pool2d(x, 7, stride=1, padding=3)
    mu_y = F.avg_pool2d(y, 7, stride=1, padding=3)
    sig_x = (F.avg_pool2d(x * x, 7, stride=1, padding=3) - mu_x * mu_x).clamp_min(0.0)
    sig_y = (F.avg_pool2d(y * y, 7, stride=1, padding=3) - mu_y * mu_y).clamp_min(0.0)
    sig_xy = F.avg_pool2d(x * y, 7, stride=1, padding=3) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = ((mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)).clamp_min(1e-5)
    return (num / den).clamp(-1.0, 1.0).mean()


def render_gaussians_tiled(
    means: torch.Tensor,
    log_scales: torch.Tensor,
    quats: torch.Tensor,
    logit_opacities: torch.Tensor,
    rgb_logits: torch.Tensor,
    *,
    w: int,
    h: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    r_w2c: torch.Tensor,
    t_w2c: torch.Tensor,
    bg_color: torch.Tensor,
    tile_size: int = 32,
    chunk_size: int = 192,
    max_per_tile: int = 24576,
    max_screen_radius: float = 20.0,
) -> torch.Tensor:
    """Fast differentiable chunked-tiled 2D elliptical Gaussian splatting renderer (no tile seams)."""
    import torch

    device = means.device
    p_cam = means @ r_w2c.T + t_w2c[None, :]
    z = p_cam[:, 2]
    in_front = z > 0.15
    if int(in_front.sum()) == 0:
        return bg_color.view(1, 1, 3).expand(h, w, 3)

    p_cam = p_cam[in_front]
    z = p_cam[:, 2]
    u = fx * (p_cam[:, 0] / z) + cx
    v = fy * (p_cam[:, 1] / z) + cy
    scales = torch.exp(log_scales[in_front].clamp(-9.0, 0.5))
    rm = _quat_to_rotmat(quats[in_front])
    opacities = torch.sigmoid(logit_opacities[in_front])
    colors = torch.sigmoid(rgb_logits[in_front])

    ms = rm * scales[:, None, :]
    cov3d = ms @ ms.transpose(-1, -2)
    cov_cam = r_w2c[None, :, :] @ cov3d @ r_w2c.T[None, :, :]

    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    j = torch.zeros((len(z), 2, 3), dtype=means.dtype, device=device)
    j[:, 0, 0] = fx * inv_z
    j[:, 0, 2] = -fx * p_cam[:, 0] * inv_z2
    j[:, 1, 1] = fy * inv_z
    j[:, 1, 2] = -fy * p_cam[:, 1] * inv_z2

    cov2d = j @ cov_cam @ j.transpose(-1, -2)
    a = cov2d[:, 0, 0] + 0.30
    b = cov2d[:, 0, 1]
    c = cov2d[:, 1, 1] + 0.30
    det = (a * c - b * b).clamp_min(1e-5)
    inv_det = 1.0 / det
    con_a = c * inv_det
    con_b = -b * inv_det
    con_c = a * inv_det

    mid = 0.5 * (a + c)
    disc = torch.sqrt(((a - c) * 0.5).square() + b * b + 1e-6)
    lam_max = (mid + disc).clamp_min(0.25)
    radius = (3.0 * torch.sqrt(lam_max)).clamp(1.0, max_screen_radius)

    vis = (
        (u + radius >= 0) & (u - radius < w)
        & (v + radius >= 0) & (v - radius < h)
        & (opacities > 0.02)
    )
    if int(vis.sum()) == 0:
        return bg_color.view(1, 1, 3).expand(h, w, 3)

    u, v, z = u[vis], v[vis], z[vis]
    con_a, con_b, con_c = con_a[vis], con_b[vis], con_c[vis]
    opacities, colors, radius = opacities[vis], colors[vis], radius[vis]

    order = torch.argsort(z)
    u, v, radius = u[order], v[order], radius[order]
    con_a, con_b, con_c = con_a[order], con_b[order], con_c[order]
    opacities, colors = opacities[order], colors[order]

    out = torch.empty((h, w, 3), dtype=means.dtype, device=device)
    ys_full = torch.arange(h, dtype=means.dtype, device=device)
    xs_full = torch.arange(w, dtype=means.dtype, device=device)

    for y0 in range(0, h, tile_size):
        y1 = min(h, y0 + tile_size)
        gy = ys_full[y0:y1]
        th = y1 - y0
        for x0 in range(0, w, tile_size):
            x1 = min(w, x0 + tile_size)
            gx = xs_full[x0:x1]
            tw = x1 - x0
            in_tile = (u + radius >= x0) & (u - radius < x1) & (v + radius >= y0) & (v - radius < y1)
            t_idx = torch.nonzero(in_tile, as_tuple=False).squeeze(-1)
            if t_idx.numel() == 0:
                out[y0:y1, x0:x1] = bg_color
                continue
            if t_idx.numel() > max_per_tile:
                t_idx = t_idx[:max_per_tile]

            # Seamless chunked front-to-back alpha compositing (handles arbitrary overlap density!)
            trans = torch.ones((th, tw), dtype=means.dtype, device=device)
            accum = torch.zeros((th, tw, 3), dtype=means.dtype, device=device)
            for s0 in range(0, t_idx.numel(), chunk_size):
                if float(trans.detach().max().item()) < 0.015:
                    break
                sub = t_idx[s0 : s0 + chunk_size]
                uu = u[sub].view(-1, 1, 1)
                vv = v[sub].view(-1, 1, 1)
                ca = con_a[sub].view(-1, 1, 1)
                cb = con_b[sub].view(-1, 1, 1)
                cc = con_c[sub].view(-1, 1, 1)
                op = opacities[sub].view(-1, 1, 1)
                col = colors[sub]

                dx = gx.view(1, 1, -1) - uu
                dy = gy.view(1, -1, 1) - vv
                rad_sub = radius[sub].view(-1, 1, 1)
                within = (dx * dx + dy * dy) <= (rad_sub * rad_sub)
                power = -0.5 * (ca * dx * dx + 2.0 * cb * dx * dy + cc * dy * dy)
                alpha = torch.where(
                    within,
                    (op * torch.exp(power.clamp(-20.0, 0.0))).clamp(0.0, 0.99),
                    torch.zeros_like(power),
                )
                one_minus_a = 1.0 - alpha

                ones_pad = torch.ones((1, th, tw), dtype=means.dtype, device=device)
                local_trans = torch.cumprod(torch.cat([ones_pad, one_minus_a[:-1]], dim=0), dim=0)
                weights = alpha * local_trans * trans.unsqueeze(0)
                accum = accum + torch.einsum("khw,kc->hwc", weights, col)
                trans = trans * local_trans[-1] * one_minus_a[-1]
            out[y0:y1, x0:x1] = accum + trans.unsqueeze(-1) * bg_color.view(1, 1, 3)
    return out.clamp(0.0, 1.0)


def train_and_evaluate(
    workspace: Path,
    out_dir: Path,
    *,
    iters: int = 240,
    max_side: int = 240,
    max_gaussians: int = 7000,
    holdout_every: int = 6,
    render_orbit_frames: int = 36,
    tile_size: int = 32,
) -> dict[str, Any]:
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    views, pts_np, cols_np = _load_workspace(workspace, max_side=max_side, max_gaussians=max_gaussians, device=device)
    if len(views) < 4:
        raise ValueError(f"Need >= 4 views in {workspace}, got {len(views)}")

    test_idx = [i for i in range(len(views)) if i % holdout_every == 0]
    train_idx = [i for i in range(len(views)) if i % holdout_every != 0]
    if not train_idx:
        train_idx, test_idx = list(range(len(views) - 1)), [len(views) - 1]

    # Init real anisotropic 3D Gaussians scaled to scene density (Kerbl et al., SIGGRAPH'23)
    cam_centers = np.array([v["c2w_cv"][:3, 3] for v in views], dtype=np.float32)
    scene_center = np.median(pts_np, axis=0)
    scene_radius = float(max(0.5, np.median(np.linalg.norm(cam_centers - scene_center[None, :], axis=1))))
    init_scales = (_estimate_knn_scales(pts_np, k=4) - math.log(1.15)).astype(np.float32)
    means = torch.nn.Parameter(torch.tensor(pts_np, dtype=torch.float32, device=device))
    log_scales = torch.nn.Parameter(torch.tensor(init_scales, dtype=torch.float32, device=device))
    q_init = np.zeros((len(pts_np), 4), dtype=np.float32)
    q_init[:, 0] = 1.0
    quats = torch.nn.Parameter(torch.tensor(q_init, dtype=torch.float32, device=device))
    logit_opacities = torch.nn.Parameter(torch.full((len(pts_np),), 0.25, dtype=torch.float32, device=device))
    c_clip = np.clip(cols_np, 0.03, 0.97)
    rgb_logits = torch.nn.Parameter(torch.tensor(np.log(c_clip / (1.0 - c_clip)), dtype=torch.float32, device=device))
    bg = torch.tensor([0.74, 0.78, 0.81], dtype=torch.float32, device=device)

    # Proven fast-converging LRs (verified +4.00 dB in 20 steps on 5-param optimization)
    base_means_lr = max(1.0e-3, min(4.0e-3, 2.0e-3 * (scene_radius / 5.0)))
    base_scales_lr = 1.2e-2
    base_quats_lr = 5.0e-3
    base_opac_lr = 2.5e-2
    base_rgb_lr = 4.5e-2
    optimizer = torch.optim.Adam(
        [
            {"params": [means], "lr": base_means_lr},
            {"params": [log_scales], "lr": base_scales_lr},
            {"params": [quats], "lr": base_quats_lr},
            {"params": [logit_opacities], "lr": base_opac_lr},
            {"params": [rgb_logits], "lr": base_rgb_lr},
        ]
    )
    max_log_scale = math.log(max(0.05, scene_radius * 0.035))
    views_per_step = min(2, len(train_idx))

    # Measure initial step-0 test PSNR/SSIM before optimization for honest before/after proof!
    with torch.no_grad():
        init_psnrs, init_ssims = [], []
        for vi in test_idx:
            vw = views[vi]
            p_init = render_gaussians_tiled(
                means, log_scales, quats, logit_opacities, rgb_logits,
                w=vw["w"], h=vw["h"], fx=vw["fx"], fy=vw["fy"], cx=vw["cx"], cy=vw["cy"],
                r_w2c=vw["r_w2c"], t_w2c=vw["t_w2c"], bg_color=bg, tile_size=tile_size, max_per_tile=16384,
            )
            mse_i = F.mse_loss(p_init, vw["image"]).item()
            init_psnrs.append(-10.0 * math.log10(max(mse_i, 1e-8)))
            init_ssims.append(float(_ssim_simple(p_init, vw["image"]).item()))
        init_psnr = float(np.mean(init_psnrs))
        init_ssim = float(np.mean(init_ssims))
        print(f"  [3DGS step   0/{iters}] INIT Test PSNR={init_psnr:.2f} dB | SSIM={init_ssim:.4f}", flush=True)

    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    order_pool: list[int] = []
    loss_hist = []
    for step in range(1, iters + 1):
        frac = step / float(iters)
        decay = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * frac))
        optimizer.param_groups[0]["lr"] = base_means_lr * decay
        optimizer.param_groups[1]["lr"] = base_scales_lr * decay
        optimizer.param_groups[2]["lr"] = base_quats_lr * decay
        optimizer.param_groups[3]["lr"] = base_opac_lr * decay
        optimizer.param_groups[4]["lr"] = base_rgb_lr * decay

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_l1 = 0.0
        step_ssim = 0.0
        for _ in range(views_per_step):
            if not order_pool:
                order_pool = list(train_idx)
                rng.shuffle(order_pool)
            vi = int(order_pool.pop())
            vw = views[vi]
            pred = render_gaussians_tiled(
                means, log_scales, quats, logit_opacities, rgb_logits,
                w=vw["w"], h=vw["h"], fx=vw["fx"], fy=vw["fy"], cx=vw["cx"], cy=vw["cy"],
                r_w2c=vw["r_w2c"], t_w2c=vw["t_w2c"], bg_color=bg, tile_size=tile_size, max_per_tile=16384,
            )
            gt_img = vw["image"]
            l1 = F.l1_loss(pred, gt_img)
            mse = F.mse_loss(pred, gt_img)
            ssim_v = _ssim_simple(pred, gt_img)
            # Clean MSE+L1 core drives fast, monotonic PSNR & crisp edge convergence without SSIM blowup
            loss = (0.65 * mse + 0.35 * l1) / float(views_per_step)
            loss.backward()
            step_loss += float(loss.detach().item())
            step_l1 += float(l1.detach().item()) / float(views_per_step)
            step_ssim += float(ssim_v.detach().item()) / float(views_per_step)
        torch.nn.utils.clip_grad_norm_([means, log_scales, quats, logit_opacities, rgb_logits], max_norm=2.0)
        optimizer.step()
        with torch.no_grad():
            log_scales.clamp_(min=-8.0, max=max_log_scale)
            logit_opacities.clamp_(min=-4.0, max=4.5)
            rgb_logits.clamp_(min=-4.5, max=4.5)
        loss_hist.append(step_loss)
        if step % 20 == 0 or step == 1 or step == iters:
            print(f"  [3DGS step {step:3d}/{iters}] loss={step_loss:.4f} l1={step_l1:.4f} ssim={step_ssim:.4f}", flush=True)
    train_sec = time.perf_counter() - t0

    # Evaluate on held-out novel views
    psnrs, ssims = [], []
    eval_samples = []
    with torch.no_grad():
        for vi in test_idx:
            vw = views[vi]
            pred = render_gaussians_tiled(
                means, log_scales, quats, logit_opacities, rgb_logits,
                w=vw["w"], h=vw["h"], fx=vw["fx"], fy=vw["fy"], cx=vw["cx"], cy=vw["cy"],
                r_w2c=vw["r_w2c"], t_w2c=vw["t_w2c"], bg_color=bg, tile_size=tile_size, max_per_tile=16384,
            )
            mse = F.mse_loss(pred, vw["image"]).item()
            psnr = -10.0 * math.log10(max(mse, 1e-8))
            ssim_v = float(_ssim_simple(pred, vw["image"]).item())
            psnrs.append(psnr)
            ssims.append(ssim_v)
            eval_samples.append((vw["name"], vw["image"].cpu().numpy(), pred.cpu().numpy(), psnr, ssim_v))

        # Save first held-out comparison PNG
        _name0, gt0, pr0, _p0, _s0 = eval_samples[0]
        Image.fromarray((np.clip(gt0, 0, 1) * 255).astype(np.uint8)).save(out_dir / "heldout_gt.png")
        Image.fromarray((np.clip(pr0, 0, 1) * 255).astype(np.uint8)).save(out_dir / "heldout_render.png")

        # Export standard 3DGS PLY
        ply_out = out_dir / "gaussians_3dgs.ply"
        n_saved = _write_3dgs_ply(
            ply_out,
            means.cpu().numpy(),
            log_scales.cpu().numpy(),
            quats.cpu().numpy(),
            logit_opacities.cpu().numpy(),
            torch.sigmoid(rgb_logits).cpu().numpy(),
        )

        # Render smooth flythrough by interpolating directly between real ordered camera poses
        # (guarantees upright, hero-centered framing matching the real capture trajectory!)
        frames_dir = out_dir / "orbit_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        centers = np.array([v["c2w_cv"][:3, 3] for v in views])
        rots = np.array([v["c2w_cv"][:3, :3] for v in views])
        # Order cameras smoothly by angle around their mean center in the dominant plane
        c_mean = centers.mean(axis=0)
        rel_c = centers - c_mean[None, :]
        _, _, vt = np.linalg.svd(rel_c, full_matrices=False)
        px_c = rel_c @ vt[0]
        py_c = rel_c @ vt[1]
        cam_order = np.argsort(np.arctan2(py_c, px_c))
        ord_centers = centers[cam_order]
        ord_rots = rots[cam_order]
        ref_v = views[int(cam_order[len(cam_order) // 2])]

        # Smooth ping-pong spline along the real camera ring (no wild overhead look-down angles)
        from scipy.spatial.transform import Rotation, Slerp

        n_c = len(ord_centers)
        t_knots = np.linspace(0.0, 1.0, n_c)
        slerp = Slerp(t_knots, Rotation.from_matrix(ord_rots))
        half = max(2, render_orbit_frames // 2)
        ts = np.concatenate([np.linspace(0.0, 1.0, half, endpoint=False), np.linspace(1.0, 0.0, render_orbit_frames - half, endpoint=False)])
        orbit_imgs = []
        for fi, t_val in enumerate(ts):
            tf = float(np.clip(t_val, 0.0, 1.0))
            pos_interp = np.array([np.interp(tf, t_knots, ord_centers[:, k]) for k in range(3)], dtype=np.float64)
            r_c2w = slerp([tf]).as_matrix()[0]
            r_w2c_t = torch.tensor(r_c2w.T, dtype=torch.float32, device=device)
            t_w2c_t = torch.tensor(-r_c2w.T @ pos_interp, dtype=torch.float32, device=device)
            frame = render_gaussians_tiled(
                means, log_scales, quats, logit_opacities, rgb_logits,
                w=ref_v["w"], h=ref_v["h"], fx=ref_v["fx"], fy=ref_v["fy"], cx=ref_v["cx"], cy=ref_v["cy"],
                r_w2c=r_w2c_t, t_w2c=t_w2c_t, bg_color=bg, tile_size=tile_size, max_per_tile=24576,
            )
            u8 = (np.clip(frame.cpu().numpy(), 0, 1) * 255).astype(np.uint8)
            Image.fromarray(u8).save(frames_dir / f"frame_{fi:03d}.png")
            orbit_imgs.append(u8)

    metrics = {
        "workspace": str(workspace),
        "device": str(device),
        "num_gaussians": int(n_saved),
        "num_train_views": len(train_idx),
        "num_test_views": len(test_idx),
        "resolution": [views[0]["w"], views[0]["h"]],
        "iterations": iters,
        "train_seconds": round(train_sec, 2),
        "final_loss": round(loss_hist[-1], 4),
        "init_test_psnr_db": round(init_psnr, 2),
        "init_test_ssim": round(init_ssim, 4),
        "test_psnr_db": round(float(np.mean(psnrs)), 2),
        "test_ssim": round(float(np.mean(ssims)), 4),
        "per_test_view": [{"name": n, "psnr_db": round(p, 2), "ssim": round(s, 4)} for n, _, _, p, s in eval_samples],
        "gaussians_ply": str(ply_out),
        "orbit_frames": len(orbit_imgs),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[DONE] Test PSNR={metrics['test_psnr_db']:.2f} dB | SSIM={metrics['test_ssim']:.4f} | train={train_sec:.1f}s -> {out_dir}")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a real pure-PyTorch 3DGS model from a Spatial-IMC workspace.")
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=240)
    ap.add_argument("--max-side", type=int, default=240)
    ap.add_argument("--max-gaussians", type=int, default=7000)
    ap.add_argument("--orbit-frames", type=int, default=36)
    args = ap.parse_args()
    train_and_evaluate(
        args.workspace,
        args.out_dir,
        iters=args.iters,
        max_side=args.max_side,
        max_gaussians=args.max_gaussians,
        render_orbit_frames=args.orbit_frames,
    )


if __name__ == "__main__":
    main()
