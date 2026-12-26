<div align="center">

# Spatial-IMC

**English** | [简体中文](README_zh.md) | [**Technical Paper (PDF)**](docs/report/spatial_imc_report.pdf) | [**Full Results**](docs/RESULTS.md) | [**Project Page**](https://fanwu-long.github.io/spatial-imc/) | [**Reproducibility**](REPRODUCIBILITY.md)

![Release](https://img.shields.io/badge/release-v6.0.0-2563EB)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-374151)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-47%2F47%20valid-111827)
![License](https://img.shields.io/badge/license-MIT-6B7280)

</div>

**Spatial-IMC v6.0** is an inference-time GT-free multi-scene 3D reconstruction pipeline evaluated across **28 multi-scene collections (3,339 images)** and **5 blind VisymScenes test sites**. It combines (1) **match-graph partitioning** ahead of GLOMAP 1.2.0, DA3, $\pi^3$, and VGGT-1B (improving all 4 solver families on pure hardware-GT MoCap + KinectFusion and strictly blind Tanks & Temples `e32-prereg` [laser-aligned SfM poses from TnT official `COLMAP_SfM.log`]: $\pi^3$ `39.81 → 94.16`, VGGT-1B `+39.52`, GLOMAP `+37.74`, DA3 `+67.97`), (2) a **drop-set clique-contamination guard** (`1.12 ms` CPU, `--prune-mode clique_guard`, IMC25 strict LODO `59.41 → 61.68`, retrospective Ext-12 `+4.41` vs. V2, `p=0.002`; strictly blind TnT `-0.61` vs. V2; pre-registered 28-set V1-anchored comparison `e34-prereg`, `rejected` 2/6: V1 Unpruned BA `69.25` vs. V2 `68.05` [`-1.21`, `p=0.015`], E31 Collection `70.92` [`+1.67`, `p=1.000`], E34 Edge-Level `69.10` [`-0.15`, `p=0.607`, `1.18 ms`], zero-ML Rule-Only CN/Jaccard `69.33` [`+0.08`, `p=1.000`]), and (3) **loop-triggered surgical disambiguation** (`61×`-accelerated CPU detector, `0.71 s` at `N=200`, `77.5×` faster than exhaustive Doppelgangers++ on Clean4), catching `6/6` bimodal folds across all 28 sets (incl. E29 `tum_fr2_pioneer_360` `m2` in `e29_model2_audit.json`) and eliminating observed (`n_bad=0`, IMC25 `59.41 → 62.28`) and blind TnT folds (`Church`, `Meeting Room` → `n_bad=0`, **`94.22`** vs. Naive DPP@0.5 **`94.57`**), while reporting clean $360^\circ$-orbit false triggers (`3/4` on blind TnT → `1,967/2,358 = 83.4%` edges scored, `1.21×` real blind GPU speedup `758.1 s vs. 914.5 s`, `0.00` drop; `4/10` on unpruned E29 `v1` sub-models), pre-registered BA co-visibility gating (`e33-prereg`, `rejected` 3/5: hybrid `(5, 30)` preserves `6/6` recall, yields `0/4` FP on strictly blind 4-scene ScanNet++, and lifts E32 speedup to `1.55×` by removing clean `Caterpillar`, whereas strict `(10, None)` collapses E32 fold recall to `0/2`), and $N$-way spectral unobservability.

![Real IMC25 unordered input thumbnails, before/after match-graph pruning, and pycolmap 3D camera frustums](docs/assets/hero_pipeline.png)

## Core Results (Macro IMC25)

| Benchmark (Sets / Imgs) | Reference BA | Clean BA → Clique-Guard / Surgical DPP (`t=1`) | Feed-Forward / Router Contrast | Gate Verdict |
|---|---:|---:|---:|---|
| **Blind TnT E32** (`e32-prereg`, 3 / 252, laser-aligned SfM poses) | `V1 87.60` · `V0 72.67` | `V2 88.21` · `CG 87.60` (`-0.61`) → **Surg. DPP `94.22`** vs. **Naive@0.5 `94.57`** (`83.4%` edges, `1.21×` `758.1s/914.5s`, `τ=0.8`: `92.59`) | **`Pi3 39.81 → 94.16` (`+54.36`)** · `DA3 +67.97` · `VGGT +39.52` · `GLOMAP +37.74` | **Rejected** (3/5 pass; CG `-0.61`, `3/4` clean-orbit FP) |
| **Pure Hardware-GT E29** (4 / 384, `0%` COLMAP GT) | **`V1 75.73`** · `V0 60.36` | `V2 69.03` → **Clique-Guard `75.73`** (`+6.70`, retrosp. E31) | **`Pi3 36.35 → 74.66` (`+38.31`)** · **`VGGT 23.43 → 72.07` (`+48.64`)** · `DA3 +43.20` · `GLOMAP +37.26` | E29 **Rejected** (OOD-z `0.00`); **E31 Accepted** (`5/5`) |
| **External E24** (5 / 464, `73592b5`) | **`V1 79.06`** · `V0 59.77` | `V2/FG 76.33` → **Clique-Guard `78.68`** (`+2.35`, E31) | **`VGGT 17.24 → 87.52`** · **`Pi3 26.41 → 81.16` (E24) / `89.42` (E28)** · `GLOMAP 76.28` | **Rejected** (E24 6/7; E28 3/4) |
| **ETH3D OOD** (E21/E23/E30/E31, 3 / 294) | **`V1 74.96`** · `V0 71.48` | `V2 70.18` → `CG 74.96` · `K=all 69.90` → **Surg. DPP `70.98`** (`relief +2.41`) | `V5 Router 70.46` (`< SIFT`) · `VGGT 21.74 → 63.57` · `Pi3 0.00 → 61.02` · `DA3 +30.33` | E23 **Rejected**; **E30/E31 Accepted** |
| IMC25 Train (13 / 1,945; in-sample calib.) | `V1 57.94` · `V0 51.55` | `V2 59.41` → **CG LODO `61.68`** (`+2.27`) · `K=all 60.40` → **Surg. DPP `62.28`** (`+2.87`) | `V5 58.47` (`[-3.50, +1.48]` vs V2) · `GLOMAP 44.18` · `VGGT Ext-12 20.43 → 76.38` | **E30/E31 Accepted** (`n_bad=0`, `1.12 ms` CG) |

> Full per-collection tables, paired CIs, LODO, Sim(3) re-merging, 3DGS quantitative ablations, and negative results are in **[`docs/RESULTS.md`](docs/RESULTS.md)**.

## Quick Start

```bash
git clone https://github.com/Fanwu-long/spatial-imc && cd spatial-imc
pip install -e ".[web]"
python scripts/run_ci.py       # 169 test functions ([web,distributed] 166 collected, 20 skipped) + 47/47 Spec Gate + audit_claims + ruff
python scripts/run_smoke.py    # Zero-data synthetic pipeline smoke test
spatial-imc serve --host 127.0.0.1 --port 8080

# GPU reconstruction on your own unordered photo folder (zero GT required)
pip install -e ".[all]"
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git" && pip install einops safetensors torchvision
spatial-imc reconstruct /path/to/your_photos --method routed_hybrid --foundation-backend pi3 --prune-mode clique_guard --fold-guard --fold-repair dpp --out-dir out_3d
```

## Documentation

- [**Technical Paper (PDF)**](docs/report/spatial_imc_report.pdf): Partition-first multi-scene reconstruction, clique-guarded pruning, loop-triggered surgical disambiguation, and blind TnT / $N$-way observability boundary (Appendices A–C)
- [**`docs/RESULTS.md`**](docs/RESULTS.md): Complete per-collection tables (E09–E34), pure hardware-GT E29, surgical DPP E30, clique-guard E31, blind TnT E32, co-visibility gating & blind ScanNet++ E33, 28-set pruning vs. V1 E34, 3DGS ablations, and determinism audit
- [**`docs/CLAIM_EVIDENCE_MATRIX.md`**](docs/CLAIM_EVIDENCE_MATRIX.md): JSON-pointer audit matrix verified by CI (`tests/test_claim_evidence_matrix.py`)
- [**`REPRODUCIBILITY.md`**](REPRODUCIBILITY.md) · [**`docs/THROUGHPUT.md`**](docs/THROUGHPUT.md) · [**`docs/CASE_STUDY_church.md`**](docs/CASE_STUDY_church.md) · [**`docs/ENGINEERING_DESIGN.md`**](docs/ENGINEERING_DESIGN.md) · [**`CHANGELOG.md`**](CHANGELOG.md)

```bibtex
@techreport{long2026spatialimc,
  title   = {Partition-First Multi-Scene 3D Reconstruction, Clique-Guarded Pruning, and Loop-Triggered Surgical Disambiguation},
  author  = {Long, Fanwu},
  year    = {2026},
  version = {6.0.0},
  url     = {https://github.com/Fanwu-long/spatial-imc}
}
```

MIT License ([`LICENSE`](LICENSE)). Third-party model licenses are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
