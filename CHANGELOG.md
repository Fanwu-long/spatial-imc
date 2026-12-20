# Changelog

All notable changes to `spatial-imc` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.9.1] — 2026-12-20

### Added
- **LODO out-of-sample router threshold evaluation** (`scripts/run_routing_study.py --threshold-lodo`): computes leave-one-dataset-out threshold selection directly from cached `threshold_sweep` grids and appends `router_lodo` to `benchmarks/routing_study/e09_routing_study.json` without altering existing fields (`57.70` under lexicographic-smallest tie-breaking, `-0.77` vs. in-sample `58.47`; uniform-tie-average `57.89`, median `58.45`, largest `57.87`). Added `docs/report/tables/table_lodo.tex`.
- **Church cluster-0 disagreement case study** (`scripts/case_study_church.py`, `docs/CASE_STUDY_church.md`): exact integer mAA decomposition proving `oracle_choice="da3"` on `imc2023_theather_imc2024_church` cluster 0 is a genuine pose-accuracy win (`79/188` vs. `66/188`, `+4.8496` IMC25), not harmonic-mean non-additivity.
- **External & configuration baselines (`E10`)** (`scripts/run_external_baselines.py`, `benchmarks/routing_study/e10_external_baselines.json`, `experiments/E10_external_baselines.json`, `docs/report/tables/table_e10.tex`):
  - `da3_chunked_unpartitioned` (`<=64` views, `>=8` overlap, BFS + Umeyama Sim(3)): **13/13** ok (0 OOM), macro **`15.7552`** (`+10.98` vs. E09 `V3` `4.78`).
  - `da3_pad_partitioned` (single-batch `504×504`, no crop): `9/13` ok (`4` CUDA OOM recorded as `null`), in-budget **`18.7215`** / all-13 **`12.9610`**.
  - `da3_pad_chunked_partitioned` (`<=48` views + Sim(3) on OOM clusters): **13/13** ok (0 OOM), macro **`21.0482`** (`-2.01` vs. E09 `V4` `23.0609`).
  - Official **GLOMAP 1.2.0** global SfM across all 13 collections: unpruned 1-comp. **`28.1222`**, monotone-pruned 1-comp. **`28.8796`** (pruner helped `9/13` sets), E09-partitioned **`44.1822`** (`60.70` vs. Clean BA `53.02` on `church`).
  - Dynamic availability probe records `vggt`, `mast3r_sfm`, and empty-cache `da3_large` honestly as `skipped` with exact reasons.
- **Monotone GBDT edge pruner comparison (`E11`)** (`spatial_imc/graph_ml/edge_pruner.py:fit_monotone_gbdt`, `scripts/run_13scene_monotone_lodo.py --compare-gbdt`, `benchmarks/cluster_13scenes/monotone_gbdt_vs_logreg.json`, `experiments/E11_pruner_gbdt_lodo.json`): 14-D monotone `HistGradientBoostingClassifier` scored pooled ROC-AUC `0.9364 [0.9296, 0.9425]` vs. shipped 5-D logreg `0.9447 [0.9405, 0.9490]` (`Δ = -0.0083 [-0.0135, -0.0041]`), `neg>=30` tied at `0.6073`. Decision: `rejected` (shipped `models/edge_pruner_lodo.json` retained).
- **3DGS `v2_protocol` (`E08b`)** (`scripts/train_gsplat_compare.py`, `scripts/finalize_gsplat_multi.py --v2-protocol`): raised defaults to `20,000` iterations and `>=10` equispaced shared held-out views with optional LPIPS (`lpips`/`torchmetrics`, recorded honestly as `null` when absent). Appended `v2_protocol` to `benchmarks/routing_study/e08b_gsplat_showcase.json` (mean Clean/Naive PSNR `12.47 / 10.02 dB`, Δ `+2.45 dB`; SSIM `0.3743 / 0.2611`, Δ `+0.1133`; `3/3` positive). Legacy v1 fields preserved intact.
- **Throughput & VRAM report** (`scripts/benchmark_throughput.py`, `docs/THROUGHPUT.md`): summarizes per-dataset `clean_ba_s`, `naive_da3_s`, `da3_candidates_s`, `wall_seconds`, `s/img`, and peak VRAM from `e09_routing_study.json` (omitting `0.0` cached entries).
- **Stale & hygiene cleanup (v3.9.1 finalization)**: unified `V3` reporting across README, PDF, and project page (`4.78` = 13 sets with 7 zeros [5 OOM-skipped + 2 host `MemoryError`]; `6/13` ok mean `10.35`; E10 chunked DA3 = `15.76`; removed `7.76` / `8 within budget`); updated `limitations.tex` and `conclusion.tex` to cite E10 GLOMAP 1.2.0; removed unused `httpx2` dependency from `pyproject.toml`; scrubbed hardcoded `D:\` paths from `e10_external_baselines.json` and `scripts/run_external_baselines.py`; unified test count wording (`93 test functions; [web,distributed] collects 90, 13 skipped; [all] 93/93`); finalized `docs/RELEASE_NOTES_v3.9.1.md` with green CI run `50651035810`.
- **Packaging & release readiness**: added `[project.urls]`, `keywords`, `classifiers`, and SPDX `license = "MIT"` / `license-files = ["LICENSE"]` in `pyproject.toml` (clean warning-free sdist + wheel build); added `docs/RELEASE_NOTES_v3.9.1.md` and `.gitignore` rules for `docs/report/*.{aux,log,out,toc}`.

### Fixed
- **Web-only CI compatibility (`test-web-and-contracts`)**: moved `torch`, `numpy`, and `PIL` imports inside functions in `scripts/train_3dgs_pytorch.py` to satisfy `tests/test_import_contract.py`; guarded `test_write_3dgs_ply_binary_schema` with `@unittest.skipUnless(HAVE_TORCH, ...)` in `tests/test_3dgs_trainer_helpers.py`; added `"httpx>=0.27"` to `[project.optional-dependencies].web` in `pyproject.toml`.
- **DA3 host-RAM spikes & Windows notes**: added sequential `input_processor` and `processed_images` float64 bypass in `scripts/run_external_baselines.py`; verified `DA3-LARGE` HF cache contains actual weight files before reporting `ready`; documented `SPATIAL_IMC_API_KEY`, `docker compose` worker service name, and Windows clean-venv install notes in `README.md`, `README_zh.md`, and `REPRODUCIBILITY.md`.

### Changed
- **Strict honesty & Table-1 consistency**: rewrote technical report Abstract/Contributions (`docs/report/spatial_imc_report.tex`), `README.md`, `README_zh.md`, and `docs/index.html` so Clean BA (`59.41`) is stated as the strongest deployable baseline, Router (`58.47`, CI `[-3.50, +1.48]`) as a collapse fallback, legacy 3DGS (`3,500` iters, `3` views) as a `qualitative pilot (3 scenes, 3 views each)`, and Spec Gate counts reflect all `12/12` ledgers (`E01`–`E11`). Added pruner AUC 95% CIs to Limitations.
- Updated `e08b_gsplat_showcase.json` `compare_mp4` fields from machine-local paths to relative `docs/media/sbs_*.mp4` paths.

## [3.9.0] — 2026-12-20
- Initial 13-dataset controlled dual-candidate routing study (`E09`), 3-scene official `gsplat 1.5.3` showcase (`E08b`), 5-page LaTeX technical report, white academic GitHub Pages site, and `REPRODUCIBILITY.md`.
