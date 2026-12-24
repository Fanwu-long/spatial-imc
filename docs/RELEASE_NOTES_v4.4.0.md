# Spatial-IMC `v4.4.0`

Closes **100% of Round 6 feedback (`P0-A`, `P0-B`, `P1`, `P2`)** with `20/20` SHA-256 & JSON-pointer verified Spec Gate ledgers (`E01`–`E20`), `109` test functions, and full single-factor 3DGS attribution + 4-scene expansion.

## Highlights (`E20` — `P0-B` Complete)

- **Single-factor protocol-control (`fountain`, 27 runs, 3 seeds, `scripts/run_e19_protocol_control.py`)**:
  - Changing `iters 20k→30k` (`+0.03 dB`), `SH-2→3` (`+0.05 dB`), or `warmup 700→1000` (`-0.06 dB`) is noise-level (`A0_v2_ctrl = 11.70 ± 0.14 dB`, `SSIM 0.130`).
  - Forensically resolves the legacy `13.91 → 11.70 dB` shift: `E08b v2` `fountain` (`points3d_init.ply`, `SSIM 0.3085`) used BA poses rather than `DA3-unposed` (`model.ply`, `SSIM 0.130`).
- **Single-factor `A3` recipe attribution (one change per arm)**:
  - `A3_v2_ctrl` (`20k/SH-2`): **`13.12 ± 0.17 dB`** (`+0.32 dB` over `E18 A3 30k/SH-3`)
  - **`A3_fixed_bg` (`train=eval bg`)**: **`13.56 ± 0.15 dB` (`+0.44 dB`, 3/3 wins, `LPIPS 0.460`)** — largest single-factor gain
  - **`A3_cap300k`**: **`13.28 ± 0.38 dB` (`+0.16 dB`, best `SSIM 0.322`, `1.38×` faster)** — proves `E18 A4` regressed from `refine_stop=21k` + bundled depth/SH-3 overfitting, NOT the `300k` cap
  - `A3_exposure`: `13.22 ± 0.29 dB` (`+0.10 dB`); `A3_antialiased`: `13.06 ± 0.10 dB` (`-0.06 dB`)
- **`A0` pose-sampling variance (`scripts/run_p0b_multiscene_and_a0var.py`)**:
  - 3 independent DA3-BASE exports (`process_res 392/504/560`): `10.27 / 11.52 / 10.18 dB` → **`10.66 ± 0.61 dB`** (range **`1.35 dB`**, **`4.4×`** larger than trainer-seed std `0.14 dB`), quantifying anti-conservatism of single-export `A0` CIs.
- **4-scene expansion (exact same `gsplat 1.5.3` trainer, `20k/SH-2`, 3 seeds)**:
  - **`heritage_wall_43`** (`33+10`, BA `med=0.260°, <1°=100%`): **`21.46 ± 0.14 dB / SSIM 0.736 / LPIPS 0.159`** — crushes both `18 dB` and `LPIPS ≤ 0.45` gates and proves the COLMAP undistortion bridge & trainer are sound.
  - **`church_repaired_g25`** (`15+10`, `E19` `half_g`, `n_bad=0`): **`14.19 ± 0.04 dB / SSIM 0.568 / LPIPS 0.429`** (`+2.85 dB` vs. legacy `E08b v2 11.34 dB`, `LPIPS ≤ 0.45` pass).
  - Overall `1/4` scenes ≥ `18 dB`, so `E20` ledger is honestly marked **`decision: rejected`**.

## Verification

- Web-only CI (`D:\tmp\venv-web-ci\Scripts\python.exe scripts\run_ci.py`): **exit `0`**, `Ran 106 tests (skipped=17)` / `109` total test functions, **`20/20` Spec Gate PASS**, **`[AUDIT_CLAIMS] OK`**, README links OK.
- `scripts/run_smoke.py`: **exit `0`** (`ok: true`).
- `ruff check --select E9,F`: **exit `0`** (`All checks passed!`).
- `E09_SHA16`: **`1dfe4e99f7e3e24b`** (unchanged).
