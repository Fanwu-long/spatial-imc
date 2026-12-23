# 3DGS `v2_protocol` Debug Note (`E08b`)

## 1. Root Cause 1 — Wrong Clean Workspace (`init_gaussians` & Missing Views)

The initial `E08b` `v2_protocol` run used COLMAP sparse workspaces instead of the dense `100k` DA3 exports used in `v1` (documented in `REPRODUCIBILITY.md`):

| Scene | Wrong v2 `--clean-ws` | Source PLY & Vertex Count | Views | Correct Dense DA3 `--clean-ws` | Source PLY & Vertex Count | Views | Naive `--naive-ws` |
|---|---|---:|---:|---|---:|---:|---|
| `church` | `gsplat_ws/church_clean` | `points3d_init.ply` (`7,412` COLMAP sparse pts) | `47` (`37+10`) | `gsplat_ws/church_clean_da3` | `model.ply` (`100,000` DA3 pts) | `50` (`40+10`) | `gsplat_ws/church_naive` (`model.ply`, `80,000` pts, `76` views) |
| `baalshamin` | `gsplat_ws/baalshamin_clean` | `points3d_init.ply` (`6,552` COLMAP sparse pts) | `49` (`39+10`) | `gsplat_ws/baalshamin_clean_da3` | `model.ply` (`100,000` DA3 pts) | `49` (`39+10`) | `gsplat_ws/baalshamin_naive` (`model.ply`, `80,000` pts, `60` views) |
| `fountain` | `e08_3dgs_closure/gs_clean_fountain` | `points3d_init.ply` (`100,000` DA3 pts) | `23` (`13+10`) | *(same)* | `100,000` DA3 pts | `23` (`13+10`) | `e08_3dgs_closure/gs_naive_mixed` (`points3d_init.ply`, `100,000` pts, `54` views) |

- **`church` `37+10=47 != 50` explained**: `church_clean` came from COLMAP BA, which left `3` of the `50` views unregistered (`47` frames written to `transforms.json`). `_select_equispaced_test_views` worked correctly on the intersection of `47` and `76` views; switching back to `church_clean_da3` restores all `50` views (`40` train + `10` test = `50`).
- **Equal-budget mismatch explained**: `church` and `baalshamin` naive arms have `80,000` valid DA3 points while `*_clean_da3` arms have `100,000`. Previously `train_gsplat_compare.py` capped each arm independently at `--max-init-pts 100000` without verifying parity across arms, allowing `7,412` vs `80,000` (a `10.8x` gap) and `6,552` vs `80,000` (a `12.2x` gap) to pass silently.

## 2. Root Cause 2 — Why PSNR Dropped at `20,000` Iterations (`12.96 → 12.47 dB`)

In the original `scripts/train_gsplat_compare.py` schedule:

| Hyperparameter | At `3,500` iters (`v1`) | At `20,000` iters (initial `v2`) | Effect on Sparse Tourist Views (`13–44` train views) |
|---|---|---|---|
| `refine_stop_iter = int(iters * 0.72)` | `2,520` (`~22` cycles) | `14,400` (`~141` cycles) | **6.4x** more split/clone cycles; `final_gaussians` exploded from `149k–544k` to `763k–1.78M` |
| `reset_every` | `1,500` (`1` opacity reset) | `1,500` (`9` opacity resets) | Repeatedly destabilizes opacities right before/after each densification burst |
| `grow_grad2d` | `0.00025` (fixed) | `0.00025` (fixed) | Aggressive growth on few noisy views fits view-dependent floaters |
| `means` LR decay `base_lr * 0.01**(step/iters)` | Decays `100x` in `3.5k` steps | Decays `100x` over `20k` steps | Stays high for `~5.7x` longer in absolute step count |

Under only `13–39` held-in tourist images (wide baselines, varying exposure/lighting, transient people), unchecked densification to `>1.3M` Gaussians memorizes training views and creates view-inconsistent floaters that degrade held-out PSNR and SSIM.

## 3. Fixes Applied in `scripts/train_gsplat_compare.py`

1. **Equal-budget hard guard**: computes `shared_init_budget = min(len(clean), len(naive), max_init_pts)`, rejects sparse workspaces (`<10,000` raw points unless `--allow-unequal-init` is passed), and raises `RuntimeError` if `clean.init_gaussians != naive.init_gaussians`. Records `shared_init_budget`, `clean_ply_path`, `naive_ply_path`, `clean_raw_ply_points`, and `naive_raw_ply_points` in `metrics.json`.
2. **Sparse-view-safe default schedule** (explicitly CLI-configurable and recorded in `metrics.json["schedule"]`): `refine_start_iter=300`, `refine_stop_iter=min(int(iters * 0.72), 7000)`, `refine_every=100`, `reset_every=3000`, `grow_grad2d=0.0004`, `prune_opa=0.01`.
3. **Dense DA3 clean workspaces**: re-run `church` on `church_clean_da3` (`50` views, `80k/80k`), `baalshamin` on `baalshamin_clean_da3` (`49` views, `80k/80k`), and `fountain` on `gs_clean_fountain` (`23` views, `100k/100k`).
4. **Perceptual metric (`LPIPS`)**: added `lpips>=0.1.4` to `pyproject.toml` `[project.optional-dependencies].vision` and installed `lpips-0.1.4` in the GPU environment (`TORCH_HOME` cached AlexNet weights).

## 4. Verified Equal-Budget Re-Run (`20,000` iters, `10` shared views, `lpips_alex`)

| Scene | Clean `tr+te` | Naive `tr+te` | `init_gaussians` (C/N) | `final_gaussians` (C/N) | Clean PSNR / SSIM / LPIPS | Naive PSNR / SSIM / LPIPS | ΔPSNR / ΔLPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fountain` | `13+10=23` | `44+10=54` | **`100k / 100k`** | `524k / 546k` | `13.91 / 0.309 / 0.470` | `9.07 / 0.125 / 0.794` | **`+4.84 dB / -0.324`** |
| `church` | `40+10=50` | `66+10=76` | **`80k / 80k`** | `419k / 247k` | `11.34 / 0.358 / 0.701` | `10.14 / 0.347 / 0.797` | **`+1.20 dB / -0.096`** |
| `baalshamin` | `39+10=49` | `50+10=60` | **`80k / 80k`** | `171k / 148k` | `12.18 / 0.386 / 0.715` | `12.68 / 0.429 / 0.625` | **`-0.50 dB / +0.090`** |
| **Mean (3)** | — | — | **Equal on 3/3** | `371k / 314k` | **`12.48 / 0.351 / 0.628`** | **`10.63 / 0.301 / 0.739`** | **`+1.85 dB / -0.110`** |

**Key findings**:
- Controlled densification reduced `final_gaussians` by `2.6x–6.5x` (`1.36M–1.78M` → `148k–546k`) and cut clean/naive runtime roughly in half (`fountain`: `268.7s / 267.9s`; `baalshamin`: `188.4s / 165.7s`; `church` naive: `203.1s`; note `church` clean `train_seconds=53,524.2s` spanned an overnight host sleep and is not a compute benchmark).
- Once `init_gaussians` is equalized to `80k / 80k`, the previously reported `+0.43 dB` win on mixed-aspect `baalshamin` disappears and reverts to **`-0.50 dB`** (`LPIPS +0.090`), confirming that the earlier `3/3` positive result was an artifact of the `6,552` vs `80,000` mismatch and over-densification.
- Because all three scenes remain **≤13.91 dB PSNR** (and `e08_3dgs_closure` is no longer present on disk, so legacy `fountain` `13.91 dB` is permanently **non-reproducible**), legacy `E08b v2` is strictly a historical **quantitative ablation (non-SOTA / not a contribution)**; under sparse IMC25 tourist views, absolute `gsplat` rendering quality is unusable.
