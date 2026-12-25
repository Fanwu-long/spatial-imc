<div align="center">

# Spatial-IMC

**English** | [简体中文](README_zh.md) | [**8-Page Paper (PDF)**](docs/report/spatial_imc_report.pdf) | [**Full Results**](docs/RESULTS.md) | [**Project Page**](https://fanwu-long.github.io/spatial-imc/) | [**Reproducibility**](REPRODUCIBILITY.md)

![Release](https://img.shields.io/badge/release-v4.8.0-2563EB)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-374151)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-35%2F35%20valid-111827)
![License](https://img.shields.io/badge/license-MIT-6B7280)

</div>

In unordered multi-scene SfM, **bimodal rotational pose folds** combined with **largest-sub-model-first selection** constitute a recurring failure mode in multi-scene IMC-style pipelines; Spatial-IMC provides inference-time GT-free loop-residual and error-weighted normalized-cut detection, cross-cut repair (`--fold-guard`), and external validation across 21 collections (2,703 images; 3/21 fold positives: IMC25 2/13 in-sample, ETH3D 1/3, E24 0/5; recall 3/3, Clopper–Pearson 95% CI [29.2%, 100.0%]).

![Real IMC25 unordered input thumbnails, before/after match-graph pruning, and pycolmap 3D camera frustums](docs/assets/hero_pipeline.png)

## Core Results (Macro IMC25)

| Benchmark (Sets / Imgs) | Reference BA | Clean BA → Fold-Guarded (`t=1`) | Feed-Forward / Router Contrast | Gate Verdict |
|---|---:|---:|---:|---|
| **External E24** (5 / 464, `73592b5`) | **`V1 79.06`** · `V0 59.77` | `V2/FG 76.33` → `OOD-Prune 77.86` (E28, `+1.53`) | **`Pi3` `26.41 → 81.16` (E24) / `89.42` (E28)** · `Router v2 76.33` · `GLOMAP 76.41` | **Rejected** (E24 6/7; E28 3/4) |
| **ETH3D OOD** (E21/E23, 3 / 294) | **`V1 74.96`** · `V0 71.48` | `V2 70.18` → `69.90` (`-0.28`, `p=1.00`, `0/3` coll. FP) | `V5 Router 70.46` (`< SIFT`) · `Pi3 0.00 → 61.02` · `DA3 24.86 → 55.19` | **Rejected** (1/1 fold caught, `-0.83` split) |
| IMC25 Train (13 / 1,945; in-sample calib.) | `V1 57.94` · `V0 51.55` | `V2 59.41` → `60.40` (`+0.99`, `p=0.50`) | `Router v2 LODO 59.98` · `V5 58.47` (`[-3.50, +1.48]` vs V2) · `Pi3 7.02 → 32.50` · `GLOMAP 44.18` | In-sample calib.; 2/2 folds caught; E28 All-21 `Pi3` `+39.49` |

> Full per-collection tables, paired CIs, LODO, Sim(3) re-merging, 3DGS quantitative ablations, and negative results are in **[`docs/RESULTS.md`](docs/RESULTS.md)**.

## Quick Start

```bash
git clone https://github.com/Fanwu-long/spatial-imc && cd spatial-imc
pip install -e ".[web]"
python scripts/run_ci.py       # 147 test functions ([web,distributed] 144 collected, 19 skipped) + 35/35 Spec Gate + audit_claims + ruff
python scripts/run_smoke.py    # Zero-data synthetic pipeline smoke test
spatial-imc serve --host 127.0.0.1 --port 8080

# GPU reconstruction on your own unordered photo folder (zero GT required)
pip install -e ".[all]"
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git" && pip install einops safetensors torchvision
spatial-imc reconstruct /path/to/your_photos --method routed_hybrid --fold-guard --prune-mode off --out-dir out_3d
```

## Documentation

- [**CVPR-Style Technical Paper (PDF)**](docs/report/spatial_imc_report.pdf) — Single-claim failure analysis, fold schematic, 17-constant & runtime-scaling tables, and Appendices A–D
- [**`docs/RESULTS.md`**](docs/RESULTS.md) — Complete per-collection tables (E09–E28), Delta dot plot, 3DGS ablations, and determinism audit
- [**`docs/CLAIM_EVIDENCE_MATRIX.md`**](docs/CLAIM_EVIDENCE_MATRIX.md) — JSON-pointer audit matrix verified by CI (`tests/test_claim_evidence_matrix.py`)
- [**`REPRODUCIBILITY.md`**](REPRODUCIBILITY.md) · [**`docs/THROUGHPUT.md`**](docs/THROUGHPUT.md) · [**`docs/CASE_STUDY_church.md`**](docs/CASE_STUDY_church.md) · [**`docs/ENGINEERING_DESIGN.md`**](docs/ENGINEERING_DESIGN.md) · [**`CHANGELOG.md`**](CHANGELOG.md)

```bibtex
@techreport{long2026spatialimc,
  title   = {Rotational Pose Folds and Largest-Sub-Model Selection in Unordered Multi-Scene SfM: GT-Free Detection, Repair, and External Validation},
  author  = {Long, Fanwu},
  year    = {2026},
  version = {4.8.0},
  url     = {https://github.com/Fanwu-long/spatial-imc}
}
```

MIT License ([`LICENSE`](LICENSE)). Third-party model licenses are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
