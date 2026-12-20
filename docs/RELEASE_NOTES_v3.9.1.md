# Release Notes — `spatial-imc v3.9.1`

> **CI run `50651035810` — all green** (`test-full-cpu-core`, `test-web-and-contracts (3.10)`, `test-web-and-contracts (3.12)`, and `pages build and deployment` `50651033925` all `success`).

## Highlights

`v3.9.1` focuses on **scientific honesty, external baseline completeness, packaging, and reproducibility**:

- **Fixed web-only CI (`[web,distributed]`, Python 3.10/3.12)**: lazy-imported `torch`/`numpy`/`PIL` in `scripts/train_3dgs_pytorch.py`, guarded torch-dependent test in `tests/test_3dgs_trainer_helpers.py`, and added `httpx>=0.27` to the `web` extra.
- **LODO out-of-sample routing thresholds + `church` case study**: added `--threshold-lodo` to `scripts/run_routing_study.py` (`57.70` smallest-tie vs. `58.47` in-sample, `-0.77`; uniform-tie-avg `57.89`, median `58.45`, largest `57.87`). Verified `church` cluster 0 (`oracle_choice="da3"`) is a genuine pose win (`79/188` vs. `66/188`, `+4.8496` IMC25), not metric non-additivity (`docs/CASE_STUDY_church.md`).
- **New `E10` external & configuration baselines (13 IMC25 collections, 1,945 images)**:
  - `DA3` chunked (`<=64` views, Sim(3)): **13/13 ok (0 OOM)**, macro **`15.76`** (vs. E09 `V3` `4.78`).
  - `DA3` pad-chunked (`504×504`, no crop): **13/13 ok (0 OOM)**, macro **`21.05`** (vs. E09 `V4` `23.06`).
  - Official **GLOMAP 1.2.0**: unpruned **`28.12`**, pruned 1-comp. **`28.88`**, E09-partitioned **`44.18`** (beats Clean BA `53.02` on `church` with **`60.70`**).
- **New `E11` monotone GBDT pruner check**: 14-D monotone `HistGradientBoostingClassifier` scored pooled ROC-AUC **`0.9364 [0.9296, 0.9425]`** vs. shipped 5-D logreg **`0.9447 [0.9405, 0.9490]`** (`neg>=30` tied at **`0.6073`**) — shipped model retained (`decision="rejected"`).
- **Upgraded `E08b` 3DGS `v2_protocol` (`20,000` iters, `10` shared views, optional LPIPS)**: Clean/Naive mean PSNR **`12.47 / 10.02 dB`** (**`+2.45 dB`**), SSIM **`0.3743 / 0.2611`** (**`+0.1133`**), `3/3` positive; `lpips=null` (package absent). Legacy v1 fields preserved and labeled as a qualitative pilot.
- **Packaging & throughput**: SPDX license metadata, `[project.urls]`, `keywords`, `classifiers` in `pyproject.toml` (clean sdist + wheel build); `docs/THROUGHPUT.md` generated from E09 timings; `CHANGELOG.md`; clean-venv verification recorded in `REPRODUCIBILITY.md`.

## Verification Summary
- `python -m spatial_imc.cli check-specs`: **12/12 PASS** (`E01`–`E11`).
- `python scripts/run_ci.py` (clean `[web]` venv): exit `0` (zero errors; torch tests cleanly skipped).
- `python scripts/run_smoke.py`: exit `0` (`{"ok": true, "distributed_job_status": "completed"}`).
- `python -m build --no-isolation`: built `spatial_imc-3.9.1.tar.gz` and `spatial_imc-3.9.1-py3-none-any.whl` with zero warnings.
- Technical report: `docs/report/spatial_imc_report.pdf` (6 pages, clean MiKTeX compile).

## Known Limitations
- `vggt`, `mast3r_sfm`, and `DA3-LARGE` (empty local HF cache) are not yet benchmarked.
- `lpips` / `torchmetrics` are not installed in the reference venv (`v2_protocol` records `null`).
- `imc25` pose scores leave dense Path A geometry unscored; absolute 3DGS PSNR on sparse IMC25 tourist views remains `10.75–13.78 dB`.
- Full details in `CHANGELOG.md` and `REPRODUCIBILITY.md`.
