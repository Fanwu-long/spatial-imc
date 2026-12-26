# Changelog

All notable changes to `spatial-imc` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [6.0.0] — 2026-12-26

### Drop-Set Clique-Contamination OOD-Safe Pruner (`E31` / `E31b`, `accepted` 5/5 gates)
- **Production `--prune-mode clique_guard` (`spatial_imc/graph_ml/edge_pruner.py`)**: Computes the fraction $f_{\mathrm{clq}}$ of proposed dropped edges embedded inside dense local triangles ($J \ge 0.25$, common neighbors $\ge 3$); when `drop_frac >= 0.10` and `f_clq > 0.45`, backs off to unpruned BA (`skip_clique_contaminated`) in **`1.125 ms`** median CPU time (`max 6.75 ms`). Wired across `OrchestratorConfig`, `spatial-imc reconstruct`, FastAPI `POST /api/reconstruct`, and `tests/test_clique_guard_pruner.py` (4 new tests, 155 total).
- **25-collection evaluation (`e31_clique_ood_pruner.json`)**: Lifts IMC25 strict 13-fold LODO BA from `59.41 → 61.68` (`+2.27` vs V2, `+3.75` vs V1; 12/13 folds pick `tau_clq=0.45`; flat plateau `[0.40, 0.55]`), retrospective Ext-12 by `+4.41` (`72.36 → 76.77`, `10/0/2`, `p=0.00195`; ETH3D `74.96`, E24 `78.68`, pure hardware-GT E29 `69.03 → 75.73`, `+6.70`), and All-25 by `+3.34` (`65.63 → 68.97`, `p=0.00052`).

### Strictly Blind Zero-Overlap 6-Scene Tanks & Temples 3D-GT Benchmark (`E32` / `e32-prereg`, `rejected` 3/5 gates)
- **Pre-registered zero-overlap benchmark (`e32-prereg` @ `a319c1f`, `e32_blind_tnt_symmetric.json`)**: Downloaded and evaluated 6 untouched Tanks & Temples scenes (`Church`, `Courthouse`, `Meeting Room`, `Barn`, `Caterpillar`, `Ignatius`; 3 multi-scene collections, 252 images, 36 disjoint non-TnT singleton OOD distractors, 0 EXIF bytes) strictly after pre-registration. Coordinate-frame audit verified GT-vs-GT `= 100.00` on 3/3 sets and non-folded V1 BA median error `0.16°–1.00°`.
- **Partitioning passes 3/3 solver gates by `2.5×–4.5×` margin**: GLOMAP 1.2.0 `32.79 → 70.53 (+37.74)`, DA3 `12.08 → 80.05 (+67.97)`, $\pi^3$ `39.81 → 94.16 (+54.36)`, VGGT-1B `30.76 → 70.27 (+39.52)` (15/15 external partitioning wins across all 4 external suites).
- **Blind fold catch & repair**: Both symmetric architectural scenes folded under BA (`Church` `10/34`, `Meeting Room` `16/36` @ `179.36°`); Stage-1+Surgical DPP `@0.5` caught 2/2 zero-shot and eliminated both to `n_bad=0`, reaching the top blind macro **`94.22`** (`church+courthouse 78.34 → 82.67`, `meetingrm+barn 84.46 → 100.00`; reproducing `@0.5 > @0.8` sensitivity: `94.22` vs `92.59`).
- **Truthful pre-registered gate failures (`decision: rejected`)**: (1) Clique-Guard skipped 3/3 sets (`f_clq = 0.85–0.93`) and trailed V2 by `-0.61` (`87.60` vs `88.21`) due to `meetingrm+barn` (`84.46` vs `87.42`) prior to Stage-2 Surgical DPP (`100.00`); (2) Stage-1 false-triggered on `3/4` clean $360^\circ$ TnT orbit sub-models (`Courthouse`, `Barn`, $0.17^\circ$-clean `Caterpillar`) due to unpruned opposite-side aliases remaining in `database.db`, with `0.00` Surgical DPP drop on `caterpillar+ignatius` (`100.00 → 100.00`).

### Observability Boundary Analysis & CVPR Paper (`v6.0.0`)
- **Formal $N$-way spectral observability boundary (`nway_observability_audit.json`)**: Audited 2-way vs $k$-way ($k \in \{3,4,5\}$) BA-vs-$E$ spectral clustering across 24 multi-scene models + 5 blind VisymScenes sites, proving collapsed $N$-way manifolds (`siteSTR0010/26/28`, gaps `0.8°–10.9°`) are indistinguishable from clean controls (`fbk_vineyard 10.5°`) without pre-BA visual/3D cues.
- **Engineering & release closure**: Added Windows `mmap=True` + `assign=True` loading to `VGGTBackend` and optional multi-thread SIFT extraction/matching (`match_threads`) while keeping deterministic `num_threads=1` BA; moved downstream 3DGS ablations strictly to `docs/RESULTS.md` (clean CVPR-focused PDF with zero warnings/overfull boxes); **155 test functions**, **43/43 Spec Gate PASS** (`E01..E32b`), 23-rule `ruff` 0 warnings.

## [5.0.0] — 2026-12-25

### Pillar 1: Pre-Registered Pure Hardware-GT External Benchmark & VGGT-1B 12-Set Completion (`E29` / `e29-prereg`)
- **Zero COLMAP pseudo-GT external benchmark (`E29` / `E29b`, 4 mutually disjoint collections, 12 scenes, 384 images, 48/48 singleton OOD distractors rejected)**: Evaluated strictly against optical MoCap (7 TUM RGB-D scenes) and KinectFusion RGB-D tracking (5 Microsoft 7-Scenes scenes) at physical metric thresholds (`0.025–0.25m`, plus `0.05–0.50m` sensitivity check). Partitioning unlocks all four modern paradigms on pure hardware GT: **GLOMAP 1.2.0** `35.06 → 72.32 (+37.26)`, **DA3** `26.30 → 69.50 (+43.20)`, **$\pi^3$** `36.35 → 74.66 (+38.31)`, and **VGGT-1B** `23.43 → 72.07 (+48.64)`.
- **VGGT-1B 12-collection external completion (1,142 images)**: Across ETH3D (3 sets: `21.74 → 63.57`, `+41.83`), E24 (5 sets: `17.24 → 87.52`, `+70.28`, beating V1 BA `79.06` by `+8.46`), and E29 pure hardware GT (4 sets: `23.43 → 72.07`, `+48.64`), partitioning lifts VGGT-1B from **`20.43 → 76.38 (+55.96, 12/12 wins)`**.
- **Truthful negative-gate audit (`E29b decision: rejected`)**: Three of four pre-registered gates passed by `2–3×` margin, while Gate 3 (`OOD_safe_ba - V2_clean_ba > 0.0`) failed at `0.00` because the z-score OOD heuristic remained in `standard` mode on indoor RGB-D captures where V2 over-pruned V1 by `-6.70` (`75.73 → 69.03`).

### Pillar 2: Pre-Registered Loop-Triggered Surgical Disambiguation & Blind VisymScenes (`E30` / `e30-prereg`, `accepted` 4/4 gates)
- **25-collection multi-scene trigger audit (3,087 images)**: Stage 1 flags `3/25` folded collections (`church`, `amy_gardens`, `eth3d_doppelganger_relief`) with **`0/22` false triggers** on clean collections, reducing GPU-scored verified edges from `~20,500` to `860` (`4.2%`).
- **Clean4 head-to-head (`ETs`, `haiper`, `courtyard`, `tnt_vehicles`)**: Loop-Triggered Surgical DPP runs **`77.5×` faster** than exhaustive Naive Doppelgangers++ (`5.39 s` CPU vs `417.6 s` GPU) with **`0.00` over-pruning drop** (Naive DPP hurts `ETs` by `-5.62` at `0.5` / `-7.60` at `0.8`, while helping cross-scene merges on `courtyard` `+34.01` at `183.1 s` GPU).
- **Observed-3 fold repair (`th=0.5` & paper-default `th=0.8` reported side-by-side)**: Surgical DPP @ `th=0.5` eliminates all 3 folds (`n_bad = 0` on 3/3) with mean **`+13.26`** vs `K=all +4.03` (`church`: `53.02 → 86.18`, `+33.16`; `amy_gardens`: `15.67 → 19.89`, `+4.21`; unseen ETH3D `relief`: `64.11 → 66.52`, `+2.41`, overturning `K=all -0.83`), lifting **IMC25 13-set macro from `59.41 → 62.28 (+2.87)`** (surpassing the 2-backend ex-post oracle `60.53`). At paper-default `th=0.8`, `church` drops to `65.38` (`n_bad=19`).
- **Blind VisymScenes test sites (5 unseen sites, 250 imgs)**: Stage 1 flags `siteSTR0023` zero-shot in `0.87 s` CPU and Stage 2 surgical DPP removes `4/4` GT doppelganger negative edges while retaining `16/17` (`94.1%`) GT positive edges; extreme $N$-way symmetry sites (`siteSTR0010/26/28`) with $2.5\times$–$13\times$ more negative than positive edges delineate the bimodal cut scope boundary.

### Engineering: 61× Fold-Detector Acceleration & Full-Stack Productization
- **61× BLAS + vectorized fold detector (`spatial_imc/diagnostics/_fold/{loops,ncut}.py`)**: Replaced $O(P\cdot N^2)$ Python co-visibility loop with 3 BLAS incidence matmuls, vectorized $L\le 4$ rotation traces via `np.einsum`/`np.bincount`, and parallelized OpenCV essential-matrix solving across CPU threads — slashing synthetic `N=200` runtime from **`43.66 s → 0.715 s`** (`N=50/100`: `0.23 / 0.42 s`; real IMC25 `church`: `0.60 s`, `stpeters+`: `1.49 s`) with bit-exact mathematical parity.
- **Full-stack backend & surgical repair wiring**: Productized `--foundation-backend {da3,pi3,vggt}`, `--prune-mode {monotone,ood_safe,off}`, and `--fold-repair {crosscut,dpp}` (lazy-loaded `DoppelgangersPPDisambiguator` with direct BF16 GPU logits) across `OrchestratorConfig`, `spatial-imc reconstruct` CLI, FastAPI `POST /api/reconstruct`, and Redis `DistributedJobSpec`.
- **Verification & Governance**: **151 test functions** (`tests/test_v5_productization.py`), **39/39 Spec Gate PASS** (`E01..E30b`), 23-rule `ruff` 0 warnings, and rewritten 2-pillar CVPR-style technical report PDF (`v5.0.0`).

## [4.8.0] — 2026-12-24

### Scholarly Calibration, Verified Citations & Pre-Registered Audits (E27 & E28)
- **Claim scoping & Clopper–Pearson CIs**: Replaced `"primary overlooked failure mode"` with `"a recurring failure mode in multi-scene IMC-style pipelines"` across paper, READMEs, project page, and `CITATION.cff`; reported explicit fold denominators (`3/21`: IMC25 `2/13` in-sample, ETH3D `1/3`, E24 `0/5`) with exact Clopper–Pearson 95% CIs (`recall 3/3 [29.2%, 100.0%]`, `prevalence 14.3% [3.0%, 36.3%]`, `FPR 0/18 [0.0%, 18.5%]`); de-bolded in-sample IMC25 numbers and moved rejected E23 collapse macro (`61.16`) strictly to Appendix A / `RESULTS.md`.
- **Verified classic SfM disambiguation literature**: Corrected `\bibitem{xiao2012}` → `\bibitem{jiang2012}` (**N. Jiang, P. Tan, L.-F. Cheong**, CVPR 2012); added web-verified citations for **Roberts et al. (CVPR 2011)**, **Wilson & Snavely (ICCV 2013)**, **Heinly et al. (ECCV 2014)**, **Yan et al. (CVPR 2017)**, and **GLUEMAP (Pan, Schönberger, Pollefeys, CVPR 2026, arXiv:2605.26103)** with a Related Work comparison table (`Table 1`).
- **E27 Pre-Registered Sub-Model Assignment Falsification Audit (commit `296ce77`, `accepted`)**: Verified upstream COLMAP `multiple_models=true` + `max_model_overlap=20` (`incremental_pipeline.h#L33-L47`, `.cc#L706-L710`), `hloc/reconstruction.py#L117-L139`, and IMC25 Kaggle baseline overwrite loop on identical cached `amy_gardens` and `church` models. Both `hloc` (`15.67 / 32.04`, mean `23.86`) and COLMAP first-registered order (`15.67 / 53.02`, mean `34.35`) assign `20/20` overlaps to folded `model 0`; IMC25 last-overwrite rescues `amy_gardens` (`19.89`) but degrades `church` (`53.02 → 47.41`, mean `33.65`).
- **E28 Pre-Registered GLOMAP 1.2.0 SQLite Fix & E24 Threshold Sensitivity Audit (commit `820ec3c`, `accepted`)**: Fixed COLMAP 3.12+ SQLite `Check failed: existing_rig.RefSensorId() == rig.RefSensorId()` crash in `_extract_cluster_sqlite_db` via contiguous `1..N` camera/image re-indexing, restoring E24 partitioned GLOMAP 1.2.0 from buggy `9.86` to **`76.28`** (`+48.06` over unpartitioned `28.22`, `5/0/0`, `0` failed clusters). Re-scoring E24 under official-style fixed thresholds (`0.025..1.0`) shifts macros by `< 0.10` points (`V0 -0.07`, `V1 +0.09`, `V2 0.00`, `GLOMAP +0.02`).

### Engineering & Packaging Closure
- **Wheel / Research Decoupling**: Moved non-library `studies/` and `reporting/` out of `spatial_imc/` into repo-root `research/`, so `pip install spatial-imc` ships only clean core reconstruction, diagnostics, and FastAPI web code.
- **Modular `fold` package**: Split `spatial_imc/diagnostics/fold.py` (`1,256` L) into `spatial_imc/diagnostics/_fold/{constants,loops,ncut,repair,bridge,collapse}.py` (all `≤ 400` L) behind a `74`-line public `fold.py` facade (preserving 100% Spec Gate & import compatibility) and added wall-clock `elapsed_seconds` timing to `detect_fold_for_model`.
- **OOD pruning control, invariants, preflight & hygiene**: Added `--prune-mode {monotone,off}` to `OrchestratorConfig`, `spatial-imc reconstruct`, FastAPI `POST /api/reconstruct`, and Redis `DistributedJobSpec`; added `__post_init__` invariant checks (`0 <= registered_images <= total_images`, `0 <= maa_score <= 1`) on `SceneMethodMetrics` and fixed `tests/test_ablation.py`; added dependency preflight check (exit code `2`) to `scripts/run_ci.py`; removed the last hardcoded `if ds == "ETs"` branch in `routed_hybrid_bench.py`.
- **Security, correctness & submission closure**: Fixed Zip-slip sibling-prefix bypass in `spatial_imc/web/distributed.py` (`is_relative_to`), forwarded `fold_guard` & `prune_mode` to Redis workers, enforced `work_root` containment on `/fused.ply` & `/bundle.zip` artifact downloads, added `weights_only=True` to `VGGTBackend` `torch.load`, fixed `aliked_matcher.py` 2D/3D tensor indexing (`RUF034`) and `external_validity.py` boolean precedence (`RUF021`), closed PIL `Image.open` handles with context managers, added XSS escaping & `URL.revokeObjectURL` cleanup in `web/static/app.js`, synced `docs/index.html` / `docs/RESULTS.md` / `web/static/index.html` to `v4.8.0` with CI parity checks, upgraded `ruff` CI to 23 rules (0 warnings), polished the CVPR-style technical report (0 internal `E*` IDs in main body, `N=50/100/200` detector runtime scaling table, 3-color 300 dpi vector figures), and expanded the test suite to **147 test functions** and **35/35 Spec Gate PASS**.

## [4.7.0] — 2026-12-24

### Pre-Registered Repair Ablations (E25 & E26) & Audit Closure
- **E25 Pre-Registered `Fold-Bridge` (`Pi3` Sim(3) re-unification, commit `b23825f`, `rejected`)**: Evaluated GT-free targeted `Pi3` Sim(3) re-unification strictly on fragmented fold repairs across all 21 collections (`2,703` images). Discovered that `Pi3` itself exhibits `176.73°` p90 rotational folding on symmetric ETH3D `relief` (`60%` center inliers) and `25.81°` median rotation error on `amy_gardens`; the frozen joint center+rotation rigidity gate safely rejected both merges (`0` harmful merges).
- **E26 Pre-Registered Selective `<90°` Blacklisting (commit `59bedab`, `rejected`)**: Deleting only fold-supporting (`ang(BA,E) < 90°`) cross-cut edges while preserving opposing (`≥90°`) bridges underperformed `K=all` on both `church` (`60.35` vs. `61.73`, `-1.38`, reproducing legacy E22's exact `60.3491` and resolving the E22/E23 gap) and ETH3D `relief` (`61.68` vs. `63.28`, `-1.60`), confirming `K=all` as the strongest single-stage deletion policy.
- **Content-Verifying Result Ledgers (`29/29` Spec Gate PASS)**: Added `E24b_external_validation_results.json`, `E25b_fold_bridge_results.json`, and `E26b_selective_blacklist_results.json` binding SHA-256 prefixes and JSON pointers without modifying immutable `E24.json`, `E25_fold_bridge_unification.json`, or `E26_selective_fold_blacklist.json`.

### Architecture, Productization & Documentation Sync
- **Single source of truth for fold diagnostics**: Deduplicated `spatial_imc/diagnostics/detect_fold_runner.py` to delegate directly to `spatial_imc/diagnostics/fold.py`; removed orphan `docs/report/tables/table_e22_fold_guarded.tex`.
- **Full-stack `--fold-guard` productization**: Exposed `fold_guard: bool = Form(False)` on FastAPI `POST /api/reconstruct` (`routes/jobs.py` → `jobs/execution.py` → `OrchestratorConfig`) and upgraded `spatial_imc/web/static/index.html` & `app.js` from stale `v3.7` / `CGRSB` labels to `v4.7` with a live Fold Guard toggle.
- **Library refactor, packaging & CI hardening**: Centralized paths in `spatial_imc/config.py` (`pydantic-settings`, 0 drive letters in `scripts/` & `spatial_imc/`), split `server.py` (130 L, lazy `app`) and `hybrid_pipeline.py` (54 L), sank all research scripts (`scripts/*.py` ≤ 136 L), fixed wheel `web/static/*` packaging, added `CITATION.cff`, updated `.zenodo.json` / `docs/index.html` / 8-page report PDF, expanded tests to `134` functions, and enforced 15-rule `ruff` linting in CI.

## [4.6.0] — 2026-12-24

### Fixed (Full External Audit Closure — §2.1 through §2.12)
- **Eliminated hardcoded `ds == "stairs"` in `E22` (`scripts/run_e22_fold_guarded_imc25.py`)**: replaced with a genuine GT-free observable dataset-level BA collapse trigger (`should_fallback_dataset_collapse(models_dir, n_images, min_reg_ratio=0.40)` -> fires solely on `stairs` at `reg_ratio=0.333` vs. `>=0.598` on the other 12 sets, zero dataset-name checks).
- **Promoted fold guard into production library (`spatial_imc/graph_ml/fold_guard.py`)**: exposed via `OrchestratorConfig(enable_fold_guard=True)` and CLI `spatial-imc reconstruct --fold-guard`; added 4 synthetic 3D geometric unit tests (`tests/test_fold_guard.py`: 180-deg fold detection, clean rig 0 FP, 90-deg EXIF roll 0 FP, SQLite cross-cut edge blacklisting).
- **Corrected overstatements & statistical rigor**:
  - Replaced inaccurate no-hyperparameter claims with explicit documentation of the 13 heuristic detector constants calibrated in-sample on IMC25 after E17 GT audit (marking 13/13 IMC25 detection as in-sample, with E21/E23 ETH3D `relief/relief_2` as genuine OOD evaluation).
  - Added exact two-sided sign-test p-values to E22 (`p=0.50` for 2/0 fold guard, `p=0.25` for 3/0 combined) and harmonized bootstrap resamples to `2,000` in `spatial_imc_report.tex` (fixing `5,000` vs. `2,000` mismatch).
  - Reframed E21 headline honestly around the negative OOD finding (`V5 Router 70.46`, `V2 Clean BA 70.18` < `V0 SIFT 71.48` < `V1 Unpruned BA 74.96`), clarified that E21/E22 Spec Gate rules were authored post-hoc to verify artifact/JSON integrity via 64-bit SHA-256 prefixes (16 hex chars), and removed legacy non-reproducible `E08b v2` from the README headline gains table.
- **Report & Visuals**:
  - Rewrote technical report Abstract to cover E21 & E22 accurately (`v4.6.0`, 10-page PDF); fixed README stale `"6-page PDF"` and `"v4.0.0"` headings.
  - Replaced AI-generated hero banner with 100% real pipeline outputs (`docs/assets/fig_real_hero_v46.png` via `scripts/make_real_hero.py`); explicitly labeled conceptual Nano Banana diagrams in `#method` and `#folds` as AI schematics (not reconstructed geometry).
  - Fixed `fig_main_results.png`: bold cobalt emphasis on `V2 Clean BA` (actual best E09 base), clear `OOM`/`MEM` markers on `V3 Naive DA3`, and non-overlapping x-axis labels.

## [4.5.0] — 2026-12-24

### Added & Verified
- **E22 — End-to-End IMC25 Lift from GT-Free-at-Inference Fold Repair (`decision: accepted`, superseded by pre-registered E23)** (`scripts/run_e22_fold_guarded_imc25.py`, `benchmarks/routing_study/e22_fold_guarded_imc25.json`, `experiments/E22_fold_guarded_imc25.json`):
  - Wiring E19's 100% GT-free fold detector + `K=all` cross-cut edge blacklisting directly into Clean BA lifts 13-collection IMC25 macro score from **`59.41 → 60.30 (+0.89`, 95% CI `[0.00, +2.34]`, `2` improved: `amy_gardens 15.67 → 19.89`, `church 53.02 → 60.35`; `0` hurt; all `11` clean collections untouched)**.
  - Combining the GT-free fold guard with dataset-level BA-collapse DA3 fallback (`stairs: 1.10 → 10.89`) reaches **`61.05 (+1.64`, 95% CI `[0.00, +3.57]`, `3` improved, `0` hurt)**.
  - Added real 3D camera-frustum & sparse point-cloud before/after proof (`scripts/make_fold_3d_proof.py` → `docs/report/figures/fig_fold_3d_proof.{png,pdf}`) and forwarded `is_folded_fn` through `_score_reconstructions_imc25`.
- **E21 — Zero-Shot Validation on 3 Completely Unseen Non-IMC25 ETH3D Collections (`decision: accepted`)** (`scripts/run_e21_eth3d_ood_benchmark.py`, `scripts/make_e21_visuals_and_3dgs.py`, `benchmarks/routing_study/e21_eth3d_ood.json`, `benchmarks/routing_study/e21_ood_3dgs_showcase.json`, `experiments/E21_eth3d_ood.json`):
  - Built 3 independent unseen multi-scene collections from 10 ETH3D DSLR scenes (294 EXIF-stripped photos, laser-scanned millimeter GT poses, `36` genuine cross-scene OOD distractors with `0%` same-scene leakage).
  - With zero retraining/retuning: **`36/36 (100%)`** OOD distractors rejected; match-graph partitioning lifts DA3 from **`24.86 → 55.19 (+30.33)`** across all 3 sets; `V5 Router` hits **`88.68`** on `eth3d_indoor_outdoor_4scene` (`+37.54` vs. COLMAP SIFT `51.14`); E19 GT-free fold detector catches the real `179.99°` `relief/relief_2` doppelganger fold zero-shot with `0` false positives on clean models.
  - Honest OOD failure-mode reporting: on clean DSLR scenes the IMC25 pruner (`τ=0.45`) slightly over-prunes (`V2 70.18` vs. `V1 74.96`, `-4.78`), and learned matching aliases adjacent ETH Zurich facades vs. 10× slower exhaustive SIFT.
  - End-to-end downstream `gsplat 1.5.3` renders (15k iters, BA+undistort+`fixed_bg`+`cap300k`, median held-out views; non-SOTA) average **`18.76 dB` / SSIM `0.686` / LPIPS `0.345`** across 3 unseen ETH3D scenes (`kicker 20.25 dB`, `courtyard 18.91 dB`, `delivery_area 17.13 dB`) alongside `heritage_wall` **`21.99 dB / LPIPS 0.190`**.
- **Showcase & Aesthetic Redesign (`gemini-frontend-design` + Nano Banana)**:
  - Generated 3 unified Swiss-editorial scientific illustrations via Nano Banana (`docs/assets/hero_overview_v45.jpg`, `docs/assets/routing_arch_v45.jpg`, `docs/assets/fold_concept_v45.jpg`, zero garbled text) and 4 real OOD walkthrough/benchmark plates (`fig_ood_{indoor,relief,courtyard}.png`, `fig_e21_ood_results.png`, `fig_ood_3dgs_gallery.png`).
  - Redesigned `scripts/build_project_page.py` → `docs/index.html` with an interactive 6-case multi-scene switcher (`#cases`) and an interactive 5-scene 3DGS Render-vs-GT slider workbench (`#rendering`), plus fixed legacy E08b table header (`Clean` → `da3_unposed`).
  - Upgraded to **`22/22` Spec Gate**, **`112` test functions** (`tests/test_e21_e22_contracts.py`), and recompiled technical report PDF with `table_e21_ood.tex` & `table_e22_fold_guarded.tex`.

## [4.4.0] — 2026-12-24

### Added & Closed (100% of Round 6 `P0-B` Complete)
- **E20 — Single-factor 3DGS protocol control, `A0` pose-sampling variance, & 4-scene expansion (`decision: rejected` vs `>=2/4 scenes >=18 dB`)** (`scripts/run_e19_protocol_control.py`, `scripts/run_p0b_multiscene_and_a0var.py`, `scripts/generate_e19_protocol_table.py`, `scripts/make_e19_protocol_figure.py`, `benchmarks/routing_study/e19_protocol_control.json`, `benchmarks/routing_study/e20_3dgs_multiscene_and_a0var.json`, `experiments/E20_3dgs_protocol_and_multiscene.json`):
  - **Protocol-factor isolation (`fountain`, 3 seeds, 27 runs)**: changing `iters 20k→30k` (`+0.03 dB`), `SH-2→3` (`+0.05 dB`), or `warmup 700→1000` (`-0.06 dB`) is noise-level (`A0_v2_ctrl = 11.70 ± 0.14 dB`, `SSIM 0.130`). Forensically proves legacy `E08b v2` `fountain` (`13.91 dB / 0.3085 SSIM`) used `points3d_init.ply` BA poses rather than `model.ply` DA3-unposed poses.
  - **Single-factor `A3` recipe attribution (one change per arm)**: `fixed_bg` (`+0.44 dB`, `13.56 ± 0.15 dB`, `LPIPS 0.460`, 3/3 wins) and `cap300k` (`+0.16 dB`, `13.28 dB`, best `SSIM 0.322`, `1.38×` faster) both help — proving `E18 A4` regressed due to `refine_stop=21k` + bundled depth/SH-3 overfitting, NOT the `300k` cap.
  - **`A0` pose-sampling variance (3 independent DA3-BASE exports `res 392/504/560`)**: `10.27 / 11.52 / 10.18 dB` → mean `10.66 ± 0.61 dB` (range **`1.35 dB`**, **`4.4×`** larger than trainer-seed std `0.14 dB`), quantifying why single-export `A0` CIs are anti-conservative.
  - **4-scene expansion (exact same `gsplat 1.5.3` trainer, `20k/SH-2`, 3 seeds)**: **`heritage_wall_43`** (`33+10` views, consistent exposure, BA `med=0.260°, <1°=100%`) reaches **`21.46 ± 0.14 dB / SSIM 0.736 / LPIPS 0.159`** (crushing both `18 dB` and `LPIPS ≤ 0.45` gates and proving the COLMAP undistortion bridge & trainer are sound!), and repaired **`church_repaired_g25`** (`15+10`, `n_bad=0`) reaches **`14.19 ± 0.04 dB / SSIM 0.568 / LPIPS 0.429`** (`+2.85 dB` vs. legacy `11.34 dB`, `LPIPS ≤ 0.45` pass). Overall `1/4` scenes ≥ `18 dB`, so `E20` ledger is honestly marked `rejected`.
- **Fold-aware submodel ranker (`f4ff770`)**: added GT-free `is_folded_fn` hook to `rank_reconstruction_dirs`, verified on real `amy_gardens` and `church` sub-models.
- **Spec Gate upgraded to `20/20` (`E01`–`E20`)**, `109` test functions, 9-page PDF (`fig_e19_protocol.pdf` + `table_e19_protocol.tex`), `docs/index.html` synced.

## [4.3.1] — 2026-12-23

### Improved & Verified
- **P0-A — Pure normalized-cut fold detector (`refine_on_ang=False`) passes BOTH hard gates (`E19` → `decision: accepted`)**:
  - Removing the ad-hoc `refine_on_ang` local swap cuts `church` false positives `3 → 2` (`20/20 TP, 2 FP, FN=0, F1=0.952`; `amy_gardens` stays `19/19 TP, 0 FP, FN=0, F1=1.000`; `0/11` dataset-level FP).
  - Re-running deterministic single-thread `split` repair on `church` (`25/22`) moves `church_00035.png` back into its rigid half, cutting `half_g` median error **`8.62° → 0.64°` (`<5°=100.0%`, `n_bad=0`)** and `half_b` **`n_bad: 3 → 2`** — passing the hard gate **`n_bad <= 2`** on **both** `amy_gardens` (`0/0`) and `church` (`0/2`)!
  - Diagnosed & proved the 2-hop bridge mechanism for `church` blacklist failure: `church_00041`, `church_00046`, and `church_00047` (unregistered views in `database.db`) connect `G` and `B` transitively (`9↔7`, `11↔10`, `5↔1`). Removing those 3 views + cross edges collapses `church` largest-model blacklist `n_bad` **`21 → 0`** (`model 1`: `24` views, `med=0.689°`, `<5°=100%`, `n_bad=0`; `model 0`: `23` views, `n_bad=3`; `model 2`: `8` views, `med=8.616°`, `n_bad=0`).
- **Visualization & claim-evidence coverage**:
  - Added publication-grade 2-panel `docs/report/figures/fig_fold_audit.{pdf,png}` (embedded in both PDF report and `docs/index.html` `#folds` section).
  - Updated `docs/index.html` (`19/19` Spec Gate, `#folds`, `GLUEMAP`, `amy_gardens` `V5 < V2`, EXIF 90°, `e08_3dgs_closure` non-reproducible, CI does not cover 3DGS).
  - Extended `docs/CLAIM_EVIDENCE_MATRIX.md` with 8 `E19` JSON-pointer assertions (verified by `tests/test_claim_evidence_matrix.py`).

## [4.3.0] — 2026-12-23

### Added & Fixed
- **P0-A — 100% GT-free rotational fold detection & repair ablation (`E19`, honest `rejected` overall gate)**:
  - Added `scripts/detect_pose_fold.py` (`Zach CVPR 2010` `L<=4` loop constraints + `Xiao CVPR 2012` BA-vs-E + error-weighted normalized cut; strictly GT-free, verified by `tests/test_detect_pose_fold.py`): detects **both** folded collections across 13 IMC25 datasets (`amy_gardens`: `19/19 TP, 0 FP`; `church`: `20/20 TP, 3 FP`; **100% fold recall, 0/11 dataset-level FP**).
  - Added `scripts/repair_fold.py` → `benchmarks/routing_study/fold_repair.json`: on `amy_gardens`, both `split` (`0/0`) and single-edge `blacklist K=1` (`med=0.70°, <5°=100%, n_bad=0`) **PASS**. On `church`, `split` yields `half_g n_bad=0` / `half_b n_bad=3` (3 FP boundary frames > 2) and direct cross-edge `blacklist (K=1..261)` stays at `n_bad=21` due to 2-hop transitive bridges through the 3 extra unregistered views in `database.db` (so overall `E19` ledger is honestly marked `rejected`). `edge_feedforward` probed `pi3=False`, `vggt=False`, `da3=False` (in `venv-wn`), GPU occupied by external job.
  - Added `scripts/generate_fold_table.py` → `docs/report/tables/table_fold_audit.tex` (13 rows with explicit `GT bad`, `Pred`, and `Repaired` columns).
- **P1 — Novelty repositioning vs. `GLUEMAP` (Pan/Schönberger/Pollefeys, arXiv 2605.26103, CVPR 2026)**:
  - Added `GLUEMAP`, `Zach 2010`, and `Xiao 2012` to Related Work and bibliography; rewrote Contributions around (a) IMC25 multi-scene routing/clustering, (b) verifiable GT-free fold detector, and (c) "when to trust BA" cost model.
- **P2 — Engineering closure & report restoration**:
  - Restored `fig_method.pdf` and `fig_3dgs_v2.pdf` into the report (`7` pages, `~1.72 MB`); cleaned dead `\GsplatVideoSec{12}` macro from `tables/macros_3dgs.tex`.
  - Documented permanently that legacy `e08_3dgs_closure` (`13.91 dB` v2) is gone / non-reproducible, CPU/web-only CI does **not** cover GPU 3DGS, `amy_gardens` `V5 = V6 = 10.35 < V2 = 15.67` ("routing can underperform fixed BA"), and Phototourism `≈90.0°` outliers are EXIF 90° in-plane rolls (`|z|=1.00`, not 4-fold 3D symmetry).
  - Prepared `scripts/run_e19_protocol_control.py` for `P0-B` single-factor 3DGS protocol control (pending GPU availability).
  - Spec Gate upgraded to **`19/19`** (`E01`–`E19`), `108` test functions.

## [4.2.0] — 2026-12-23

### Added & Fixed
- **E17 — 3DGS audit, `k1` undistortion fix & `da3_unposed` rename** (`4aa75ca`):
  - Fixed `SIMPLE_RADIAL`/`RADIAL`/`OPENCV` `k1/k2/p1/p2` truncation and added `--undistort` (`cv2.initUndistortRectifyMap` + `remap`, `newK=K`) in `scripts/export_colmap_to_3dgs.py` + `tests/test_export_colmap_3dgs.py` (`k1=0.30` reprojection median `< 0.5 px`).
  - Added `scripts/audit_pose_vs_gt.py` → `benchmarks/routing_study/pose_audit.json` & `church_pose_excluded.json` (diagnostic only; `church` BA `model0`: `20/47` folded ~178°; 13-set median `min=0.078°, Q25=0.198°, med=0.260°, Q75=4.295°, max=178.228°`).
  - Renamed E08b 3DGS `clean` arm → `da3_unposed` (retaining `clean` as deprecated alias in JSON), banned `clean routed` / `clean arm` in `scripts/audit_claims.py`.
- **E18 — Controlled 3DGS quantitative ablation (non-SOTA, `rejected`)** (`8ba9bb2`):
  - `scripts/prepare_e18_workspaces.py` + `scripts/run_e17_gsplat_ablation.py` → `benchmarks/routing_study/e17_gsplat_ablation.json` & `experiments/E18_gsplat_ablation.json` (`18/18` Spec Gate).
  - `30,000` iters, `SH-3`, `560 px`, `lpips_alex`, `seeds {42,43,44}`, `fused=True` Adam (`packed=False`, benchmarked `1.56×` faster than `packed=True` on RTX 5070 Ti).
  - `church` excluded per pre-registered rule (`20/47` folded → `17 train < 20` + `10 test`, `church_test_views_v2` recorded).
  - 2-scene mean (`fountain` + `baalshamin`, 36 runs): `A0=11.94 dB`, `A3=13.69 dB` (`+1.76 dB [+0.32, +3.40]`), `A4=13.37 dB` / `LPIPS=0.5341` (`A4−A0 = +1.43 dB [+0.43, +2.64]`), `A4−no_depth = +0.17 dB [-0.39, +0.69]`. All 3 E18 gates failed (`still <15 dB / not usable`).
- **E19 — GPU smoke test & reproducibility delivery**:
  - Added `tests/test_3dgs_smoke.py` (12 frames / 200 iters, verified `8.61 s` on RTX 5070 Ti; skips cleanly on CPU CI).
  - Added `REPRODUCIBILITY.md` section `"3DGS ablation (v4.2)"`; updated report, `README.md`, `README_zh.md`, and `docs/index.html` to `v4.2.0` (`18/18` Spec Gate, `105` test functions).

## [4.1.0] — 2026-12-21

### Added
- **Cross-BA-model Sim(3) pose-frame fusion & edge-rescue study (`E16`, honest `rejected` LODO negative result)** (`spatial_imc/graph_ml/cluster_merge.py`, `scripts/run_e16_cross_model_merge.py`, `tests/test_cluster_merge.py`, `benchmarks/routing_study/e16_cross_model_merge.json`, `experiments/E16_cross_model_merge.json`):
  - Extended `cluster_merge.py` with `ransac_sim3_fit`, `invert_sim3`, `compose_sim3`, `transform_w2c_pose_by_sim3`, and `align_submodels_sim3` (exact pose-equivariance verified by unit tests).
  - Fixed `'0'` vs `'ba_model_0'` sub-model key mismatch caught by diagnostic ablation (prevented a false `0.00` result!).
  - **In-sample Sim(3) works geometrically**: `(tau_cross=0.50, m_cross=3)` lifts `imc2023_heritage` (`55.02 → 61.52`, **`+6.50`**) and `imc2024_lizard_pond` (`38.89 → 40.91`, **`+2.03`**) to macro **`59.4869`** (**`+0.6558`** vs. `E15 58.8311`, **`+0.0787`** vs. Clean BA `V2 59.4082`, `0` false merges); ablation *without* Sim(3) pose transform stays at `58.8311` (`+0.0000`).
  - **Strict 13-fold LODO collapses to `58.8311` (`+0.0000` vs. `E15`, `decision: rejected`)**: `11/13` folds choose `(0.50, 3)`, but holding out `heritage` (`m=3`) shifts `m_cross → 5` and holding out `lizard_pond` (`τ=0.50`) shifts `tau_cross → 0.70`, missing the other's sole positive signal. Track B cross-model edge rescue on `amy_gardens` (`46` vs. `35` dropped edges) stays at `19.89` (`+0.00` vs. `E15`, `+4.21` vs. `V2`).
  - Spec Gate upgraded to **`17/17` (`E01`–`E16`)** (`E16` recorded honestly as `decision: rejected`).
- **Consolidated `v4.0.1` hygiene & full 13-set `DA3-LARGE`**:
  - Full 13-dataset `DA3-LARGE` evaluation (`E10` extension, `scripts/run_da3_large_all13.py`): `V4` `23.06 → 34.24` (`+11.18 [+6.88, +15.86]`, `12/13` improved, `0` errors), `V5` Router `58.47 → 58.85` (`+0.38 [0.00, +1.15]`; vs. `V2` `-0.56 [-3.41, +2.78]`).
  - Resource-matched DA3 contrast (`E13`): `V4 − da3_chunked_unpartitioned` = **`+7.31 [+2.00, +13.35]`** (`9/3`, `1` tie); demoted `V4 − V3` (`+18.29`) and `E10 − V3` (`+10.98`) to end-to-end feasibility footnotes; moved `dioscuri` `451.24×` solver-stall anomaly into `excluded_anomaly`.
  - Docker static contract tests (`tests/test_docker_config.py`), Ruff `E9,F` cleanup (`45 → 0`), and strengthened `scripts/audit_claims.py` regex/parity gates.

## [4.0.0] — 2026-12-21

### Summary
Stable citable release consolidating the reproducible measurement & negative-results study, dual-candidate evaluation protocol, and LODO-verified Sim(3) cluster re-merging engine (`E15`). See [`docs/RELEASE_NOTES_v4.0.0.md`](docs/RELEASE_NOTES_v4.0.0.md) and [`docs/CLAIM_EVIDENCE_MATRIX.md`](docs/CLAIM_EVIDENCE_MATRIX.md).

### Added
- **Claim–evidence matrix & automated test** (`docs/CLAIM_EVIDENCE_MATRIX.md`, `tests/test_claim_evidence_matrix.py`): 27 headline claims verified directly against JSON pointers on every CI run.
- **Release metadata & Zenodo draft** (`.zenodo.json`, `docs/RELEASE_NOTES_v4.0.0.md`, `pyproject.toml` / `spatial_imc.__version__` bumped to `4.0.0`).
- **Consolidated milestones from `v3.9.1`–`v3.12.1`**: `E10` (chunked DA3 `15.76`, GLOMAP 1.2.0 `44.18`, `DA3-LARGE` 5-set `V4 36.88`), `E11` (monotone GBDT `0.9364`, rejected), `E12` (2-backend ceiling `60.53` & LODO gate `59.41`), `E13` (cross-paradigm partition CIs, 3-backend oracle `60.75`, deterministic threshold ablation `τ=0.30`), `E14` (non-IMC25 ETH3D external validity, purity `0.8947`), `E15` (verified Sim(3) cluster re-merging, LODO `58.83`, `+1.12` vs. `V4b`, `9/9` true / `0` false merges), `E08b v2` (equal-budget 3DGS pilot w/ `lpips_alex`), and `scripts/audit_claims.py` CI gate (`16/16` Spec Gate PASS).

## [3.12.1] — 2026-12-21

### Added
- **`DA3-LARGE` dual-candidate evaluation on 5 representative IMC25 sets (`E10` extension)** (`scripts/run_da3_large_dual.py`, `benchmarks/routing_study/e10_external_baselines.json#/da3_large_dual_candidate_5sets`, `experiments/E10_external_baselines.json`):
  - Downloaded `depth-anything/DA3-LARGE` (`1,643.8 MB` `model.safetensors`, ungated) and ran the exact E09 partition + dual-candidate protocol (`process_res=504`, `0` errors / `0` OOMs; greedy coordinate ascent on `dioscuri` `k=8`, exhaustive on the other 4 sets).
  - Unanimous 5/5 gain over `DA3-BASE`: `V4` mean **`36.88` vs. `24.13` (`+12.75`)** (`ETs` `3.70→10.34`, `haiper` `25.70→54.18`, `church` **`44.01→61.39`**, `dioscuri` `36.36→42.62`, `stairs` `10.89→15.89`); `V5` Router **`52.47` vs. `51.47` (`+1.00`)**; `V6` Oracle **`56.92` vs. `52.44` (`+4.47`)** (`church` **`71.85`**).
  - Updated `vggt` and `mast3r_sfm` `skipped` reasons to exact measured probes (`find_spec(...) is None`; `5.03 GB` / `2.75 GB` public weights not downloaded locally).

## [3.12.0] — 2026-12-21

### Added
- **Verified 3D-3D RANSAC Sim(3) cluster re-merging (`E15` — upgraded to main result)** (`spatial_imc/graph_ml/cluster_merge.py`, `scripts/run_cluster_merge_study.py`, `tests/test_cluster_merge.py`, `benchmarks/routing_study/e15_cluster_merge.json`, `experiments/E15_cluster_merge.json`, `docs/report/tables/table_e15.tex`):
  - Exact 13-fold LODO selects identical `(tau=0.65, min_inliers=80)` on every fold (`0.0000` in-sample vs. out-of-sample gap).
  - Lifts partitioned Clean BA (`V4b`) from `57.7142` to **`58.8311`** (**`+1.1169 [0.0000, +2.4629]`**), closing 66% of the `V2 − V4b` gap with **`9/9` true same-GT merges and `0` false merges** (honestly audited: all `9/9` pairs were already inside the same COLMAP BA sub-model).
  - Real deterministic single-thread Clean BA re-run rescuing Sim(3)-verified dropped edges on the 5 most-fragmented collections averages **`+0.8075` vs. `V2_clean_ba`** (`+2.9039` vs. `V4b`; `amy_gardens`: `15.67 → 19.89`, **`+4.21`**).
  - Passed both pre-registered go/no-go criteria (`f5_mean_delta_v2 > 0` and `lodo_vs_v4b >= +0.5`); promoted into report Abstract, Conclusion, `table_e15.tex`, README EN/ZH, and `docs/index.html`.
  - Spec Gate upgraded to **16/16 PASS** (`E01`–`E15`; `E08` + `E08b` share slot 8).

## [3.9.5] — 2026-12-21

### Added
- **Non-IMC25 external validity benchmark (`E14`)** (`scripts/run_external_validity.py`, `benchmarks/routing_study/e14_external_validity.json`, `experiments/E14_external_validity.json`):
  - Numbered `E14` because `E13` is occupied by `E13_three_backend_and_wins.json`.
  - Evaluated unmodified `routed_hybrid` (zero GT, `100.05s`, 0 crashes) on a shuffled, anonymized, EXIF-stripped (`0` bytes), `<=1600px` 79-image dump from **ETH3D Multi-View Training DSLR JPG** (`pipes` 14, `office` 26, `meadow` 15; `CC BY-NC-SA 4.0`, no photos committed) plus 24 synthetic outliers (14 portrait / 65 landscape).
  - Result: **`3/3` clusters**, weighted purity **`0.8947`**, fragmented GT **`0.0%`**, `0` cross-scene merges, **`18/24` (`75.0%`)** outliers rejected; all 3 clusters routed to Path A BA + pose-conditioned DA3 (peak VRAM ≤`2.14 GB`; `office` cluster registered `25` vs. official COLMAP SIFT+exhaustive pseudo-ref `20/26`, `941` sparse pts).
  - Honestly recorded: 4/26 `office` views dropped, 6 same-scene-derived synthetic distractors leaked into `office`/`meadow`, and DA3 mixed-aspect crop warnings fired on all 3 clusters.
  - Spec Gate upgraded to **15/15 PASS** (`E01`–`E14`); added `E14` compact table to report Limitations and README EN/ZH.

## [3.9.4] — 2026-12-21

### Fixed
- **3DGS `v2_protocol` equal-budget & view-count bugs (`E08b`)** (`docs/NOTE_3dgs_v2_debug.md`, `scripts/train_gsplat_compare.py`, `scripts/finalize_gsplat_multi.py`):
  - Root cause 1: prior v2 run passed COLMAP sparse workspaces (`church_clean`: `7,412` pts, `47` views missing `3` unregistered; `baalshamin_clean`: `6,552` pts) instead of dense DA3 exports (`church_clean_da3`: `100k` pts, `50` views; `baalshamin_clean_da3`: `100k` pts, `49` views).
  - Root cause 2: at `20,000` iters, scaling `refine_stop_iter=int(iters*0.72)=14,400` with `reset_every=1500` and `grow_grad2d=0.00025` caused `141` refine cycles and `9` opacity resets, exploding `final_gaussians` to `1.36M–1.78M` and degrading PSNR.
  - Added hard equal-budget enforcement (`shared_init_budget = min(clean, naive, max_init_pts)` + `<10k` sparse rejection + `RuntimeError` on mismatch) and sparse-view-safe defaults (`refine_stop_iter=min(int(iters*0.72), 7000)`, `reset_every=3000`, `grow_grad2d=0.0004`).
  - Added `lpips>=0.1.4` to `[project.optional-dependencies].vision` and installed `lpips-0.1.4` with cached AlexNet weights (`lpips_alex`).
  - Verified equal-budget re-run (`20,000` iters, `10` shared views): `fountain` `100k/100k` (`13.91 / 9.07 dB`, **`+4.84 dB`**, LPIPS `0.4698 / 0.7937`), `church` `80k/80k` (`40+10=50` views, `11.34 / 10.14 dB`, **`+1.20 dB`**, LPIPS `0.7010 / 0.7973`), `baalshamin` `80k/80k` (`12.18 / 12.68 dB`, **`-0.50 dB`**, LPIPS `0.7145 / 0.6248`). Mean: `12.48 / 10.63 dB` (`+1.85 dB`), SSIM `0.3509 / 0.3005`, LPIPS `0.6284 / 0.7386`.
  - Updated `E08b` (`0e0b8b990a29e177`) and `E13` (`96a040522d5551b2`) ledgers, downgraded report 3DGS table to `fig_3dgs_v2` + explicit disclaimer (`3DGS 仅 qualitative pilot，IMC25 稀疏游客视角下 gsplat 绝对质量不可用`), and synced all docs to `20,000` iters (legacy v1 kept only in JSON & Appendix).

## [3.9.3] — 2026-12-21

### Added
- **Cross-paradigm positive contributions, 3-backend oracle & edge-threshold ablation (`E13`)** (`scripts/run_three_backend_study.py --ablate-threshold`, `benchmarks/routing_study/e13_three_backend_and_wins.json`, `experiments/E13_three_backend_and_wins.json`, `docs/report/tables/table_e13.tex`):
  - Paired bootstrap 95% CIs (13 sets, 2,000 resamples, `seed=0`) prove the three core positive wins strictly above zero: partition unlocks DA3 (`V4−V3` = **`+18.29 [+11.11, +25.20]`**, `13/0`), chunking + Sim(3) eliminates DA3 OOMs (`E10−V3` = **`+10.98 [+6.02, +15.89]`**, `10/1`), and the same partition unlocks official GLOMAP 1.2.0 (`E10` = **`+15.30 [+4.59, +26.16]`**, `7/5`, `church` hits `60.70` vs. Clean BA `53.02`).
  - Zero-shot monotone pruner transfer to GLOMAP 1.2.0 improves `9/13` collections (`28.12 → 28.88`, `+0.76`).
  - 3-backend oracle `max(V2, GL_part, V6)` reaches **`60.7521`** (`+1.3439 [0.00, +3.28]` vs. Clean BA; `church→GLOMAP 60.70`, `stairs→DA3 10.89`, `11/13→Clean BA`).
  - Real deterministic single-thread BA threshold ablation (`0.30` and `0.35` vs. shipped `0.45`): lowering to `0.30` recovers **`+5.15`** mean IMC25 across the 3 over-pruned sets (`amy_gardens +4.83`, `lizard_pond +9.08`, `haiper +1.54`; at `0.35`, `haiper` reaches `61.71`) while costing only **`-0.79`** on the high-drop positive control `fbk_vineyard` (`54.12`, still `+19.53` above unpruned `34.59`).
  - Spec Gate upgraded to **14/14 PASS** (`E01`–`E13`).
- **Automated claims-to-JSON CI gate** (`scripts/audit_claims.py`, wired into `scripts/run_ci.py`): pure-stdlib check validating headline numbers in `README.md`, `README_zh.md`, `docs/index.html`, and `docs/report/tables/macros.tex` against JSON pointers, banning stale strings (`7.76`, `httpx2`, hardcoded `D:\` paths), enforcing Router/Clean-BA/CI co-occurrence, and checking release version & spec-gate badge parity.

### Changed
- **Project page (`scripts/build_project_page.py` → `docs/index.html`)**: added dedicated **Where Spatial-IMC delivers measurable gains** table, live `E10`, `E12`/`E13` routing ceilings, deterministic threshold-ablation table, and `E08b v2_protocol` (`20k` iters, `10` shared views, `3/3` positive, `+2.45 dB` PSNR) table — all JSON-driven.
- Synced `README.md`, `README_zh.md`, `REPRODUCIBILITY.md`, and `docs/report/` to `v3.9.3` with the positive-contributions table front-and-center.

## [3.9.2] — 2026-12-21

### Added
- **Ex-post routing ceiling & LODO dataset-level gate (`E12`)** (`scripts/run_joint_oracle.py --gate`, `benchmarks/routing_study/e12_joint_candidate.json`, `experiments/E12_joint_candidate.json`, `docs/report/tables/table_joint.tex`):
  - Four lines across all 13 IMC25 collections: fixed Clean BA **`59.4082`**, fixed Router (in-sample) **`58.4675`**, fixed Router-LODO **`57.6997`**, and ex-post joint oracle `max(V2, V6)` = **`60.5345`** (only `church` `53.02→57.87` and `stairs` `1.10→10.89` pick `V6`; 11/13 pick Clean BA).
  - Paired bootstrap (13 datasets, 2,000 resamples, `seed=0`): `joint_oracle - Clean BA` = **`+1.1263 [0.0000, +2.9989]`**; `joint_oracle - Router` = **`+2.0671 [+0.4859, +4.1081]`**; `joint_oracle - Router_LODO` = **`+2.8349 [+0.9099, +5.0437]`**.
  - Dataset-level LODO gate (`n_images`, `n_clusters`, `frac_ratio_zero`, `mean_ratio`, `edge_drop_rate`, `max_cluster_size`): both decision stump (`59.4082`) and logistic regression (`59.4082`) match Clean BA (`+0.0000`, honest negative result: Router beats Clean BA only on `stairs`).
  - Synced exact ceiling statement across report Abstract/Conclusion, `README.md`, `README_zh.md`, `docs/index.html`, and `REPRODUCIBILITY.md`; Spec Gate upgraded to **13/13 PASS**.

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
