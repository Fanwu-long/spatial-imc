<div align="center">

# Spatial-IMC

**English** | [简体中文](README_zh.md) | [**Technical Paper (PDF)**](docs/report/spatial_imc_report.pdf) | [**Full Results**](docs/RESULTS.md) | [**Project Page**](https://fanwu-long.github.io/spatial-imc/) | [**Reproducibility**](REPRODUCIBILITY.md)

![Release](https://img.shields.io/badge/release-v5.0.0-2563EB)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-374151)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-39%2F39%20valid-111827)
![License](https://img.shields.io/badge/license-MIT-6B7280)

</div>

In unordered multi-scene 3D reconstruction, **Spatial-IMC v5.0** combines two inference-time GT-free pillars across **25 multi-scene collections (3,087 images)** plus **5 blind VisymScenes test sites**: (1) **partition-first multi-scene reconstruction** unlocking GLOMAP 1.2.0, DA3, $\pi^3$, and VGGT-1B (`20.43 → 76.38`, `+55.96` across 12 external collections) including strictly non-COLMAP pure hardware-GT captures (MoCap + KinectFusion); and (2) **loop-triggered surgical disambiguation** (`61×`-accelerated CPU loop detector, `0.72 s` at `N=200`, `0/22` clean false triggers, `77.5×` faster than exhaustive Doppelgangers++) eliminating all 3 observed rotational folds (`n_bad=0` at `τ=0.5`, lifting IMC25 Clean BA `59.41 → 62.28`).

![Real IMC25 unordered input thumbnails, before/after match-graph pruning, and pycolmap 3D camera frustums](docs/assets/hero_pipeline.png)

## Core Results (Macro IMC25)

| Benchmark (Sets / Imgs) | Reference BA | Clean BA → Fold-Guarded (`t=1`) | Feed-Forward / Router Contrast | Gate Verdict |
|---|---:|---:|---:|---|
| **Pure Hardware-GT E29** (4 / 384, `0%` COLMAP GT) | **`V1 75.73`** · `V0 60.36` | `V2 69.03` · `OOD-Prune 69.03` (`-6.70` vs V1) | **`Pi3 36.35 → 74.66` (`+38.31`)** · **`VGGT 23.43 → 72.07` (`+48.64`)** · `DA3 +43.20` · `GLOMAP +37.26` | **Rejected** (3/4 gates 2–3× pass; OOD-z `0.00`) |
| **External E24** (5 / 464, `73592b5`) | **`V1 79.06`** · `V0 59.77` | `V2/FG 76.33` → `OOD-Prune 77.86` (E28, `+1.53`) | **`VGGT 17.24 → 87.52`** · **`Pi3 26.41 → 81.16` (E24) / `89.42` (E28)** · `GLOMAP 76.41` | **Rejected** (E24 6/7; E28 3/4) |
| **ETH3D OOD** (E21/E23/E30, 3 / 294) | **`V1 74.96`** · `V0 71.48` | `V2 70.18` → `K=all 69.90` → **Surg. DPP `70.98`** (`relief +2.41`) | `V5 Router 70.46` (`< SIFT`) · `VGGT 21.74 → 63.57` · `Pi3 0.00 → 61.02` · `DA3 24.86 → 55.19` | E23 **Rejected** (`-0.83` split); **E30 Accepted** (`4/4`) |
| IMC25 Train (13 / 1,945; in-sample calib.) | `V1 57.94` · `V0 51.55` | `V2 59.41` → `K=all 60.40` → **Surg. DPP `62.28`** (`+2.87`, `τ=0.8`: `60.70`) | `V5 58.47` (`[-3.50, +1.48]` vs V2) · `GLOMAP 44.18` · `Pi3 7.02 → 32.50` · `Clean4 77.5×` | **E30 Accepted** (`4/4`, `0/22` clean FP, `n_bad=0`) |

> Full per-collection tables, paired CIs, LODO, Sim(3) re-merging, 3DGS quantitative ablations, and negative results are in **[`docs/RESULTS.md`](docs/RESULTS.md)**.

## Quick Start

```bash
git clone https://github.com/Fanwu-long/spatial-imc && cd spatial-imc
pip install -e ".[web]"
python scripts/run_ci.py       # 151 test functions ([web,distributed] 148 collected, 19 skipped) + 39/39 Spec Gate + audit_claims + ruff
python scripts/run_smoke.py    # Zero-data synthetic pipeline smoke test
spatial-imc serve --host 127.0.0.1 --port 8080

# GPU reconstruction on your own unordered photo folder (zero GT required)
pip install -e ".[all]"
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git" && pip install einops safetensors torchvision
spatial-imc reconstruct /path/to/your_photos --method routed_hybrid --foundation-backend pi3 --fold-guard --fold-repair dpp --prune-mode off --out-dir out_3d
```

## Documentation

- [**CVPR-Style Technical Paper (PDF)**](docs/report/spatial_imc_report.pdf) — Two-pillar Partition-First & Loop-Triggered Surgical Disambiguation study (E09–E30, 61× runtime scaling, and Appendices A–D)
- [**`docs/RESULTS.md`**](docs/RESULTS.md) — Complete per-collection tables (E09–E30), pure hardware-GT E29, surgical DPP E30, 3DGS ablations, and determinism audit
- [**`docs/CLAIM_EVIDENCE_MATRIX.md`**](docs/CLAIM_EVIDENCE_MATRIX.md) — JSON-pointer audit matrix verified by CI (`tests/test_claim_evidence_matrix.py`)
- [**`REPRODUCIBILITY.md`**](REPRODUCIBILITY.md) · [**`docs/THROUGHPUT.md`**](docs/THROUGHPUT.md) · [**`docs/CASE_STUDY_church.md`**](docs/CASE_STUDY_church.md) · [**`docs/ENGINEERING_DESIGN.md`**](docs/ENGINEERING_DESIGN.md) · [**`CHANGELOG.md`**](CHANGELOG.md)

```bibtex
@techreport{long2026spatialimc,
  title   = {Partition-First Multi-Scene 3D Reconstruction and Loop-Triggered Surgical Disambiguation: Pure Hardware-GT and Blind External Validation},
  author  = {Long, Fanwu},
  year    = {2026},
  version = {5.0.0},
  url     = {https://github.com/Fanwu-long/spatial-imc}
}
```

MIT License ([`LICENSE`](LICENSE)). Third-party model licenses are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
