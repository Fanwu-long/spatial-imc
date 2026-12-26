<div align="center">

# Spatial-IMC

[English](README.md) | **简体中文** | [**技术论文 (PDF)**](docs/report/spatial_imc_report.pdf) | [**完整实验结果**](docs/RESULTS.md) | [**学术展示页**](https://fanwu-long.github.io/spatial-imc/) | [**复现指南**](REPRODUCIBILITY.md)

![Release](https://img.shields.io/badge/release-v5.0.0-2563EB)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-374151)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-39%2F39%20valid-111827)
![License](https://img.shields.io/badge/license-MIT-6B7280)

</div>

面向无序多场景 3D 重建，**Spatial-IMC v5.0** 在 **25 个多场景集合（3,087 张图）** + **5 个盲测 VisymScenes 对称测试站点**上提出两大无 GT 支柱：(1) **分区优先多场景重建**，在纯硬件 GT（光学动捕 + KinectFusion，0% COLMAP 伪 GT）上全面解锁 GLOMAP 1.2.0、DA3、$\pi^3$ 与 VGGT-1B（12 套外部集 VGGT-1B `20.43 → 76.38`，`+55.96`）；(2) **环触发手术式消歧**（`61×` 向量化加速 CPU 环检测器，`N=200` 仅 `0.72 s`，`0/22` 干净集误触发，较全量 Doppelgangers++ 快 `77.5×`），在 `τ=0.5` 彻底消除全部 3 个已知折叠（`n_bad=0`，IMC25 Clean BA `59.41 → 62.28`）。

![真实 IMC25 输入缩略图、剪枝前后匹配图与 pycolmap 3D 相机视锥及稀疏点云](docs/assets/hero_pipeline.png)

## 核心结果（宏平均 IMC25）

| 基准集合（集数 / 图数） | 参考 BA | Clean BA → 折叠守卫（`t=1`） | 前馈 / 路由对照 | 预注册门禁 |
|---|---:|---:|---:|---|
| **纯硬件 GT E29** (4 / 384, `0%` COLMAP GT) | **`V1 75.73`** · `V0 60.36` | `V2 69.03` · `OOD-Prune 69.03`（较 V1 `-6.70`） | **`Pi3 36.35 → 74.66` (`+38.31`)** · **`VGGT 23.43 → 72.07` (`+48.64`)** · `DA3 +43.20` · `GLOMAP +37.26` | **未通过**（3/4 门槛 2–3× 达标；OOD-z `0.00`） |
| **外部验证 E24** (5 / 464, `73592b5`) | **`V1 79.06`** · `V0 59.77` | `V2/FG 76.33` → `OOD-Prune 77.86`（E28, `+1.53`） | **`VGGT 17.24 → 87.52`** · **`Pi3 26.41 → 81.16`（E24）/ `89.42`（E28）** · `GLOMAP 76.41` | **未通过**（E24 6/7；E28 3/4） |
| **ETH3D OOD** (E21/E23/E30, 3 / 294) | **`V1 74.96`** · `V0 71.48` | `V2 70.18` → `K=all 69.90` → **手术 DPP `70.98`**（`relief +2.41`） | `V5 Router 70.46`（`< SIFT`）· `VGGT 21.74 → 63.57` · `Pi3 0.00 → 61.02` · `DA3 24.86 → 55.19` | E23 **未通过**（`-0.83`）；**E30 通过**（`4/4`） |
| IMC25 训练集 (13 / 1,945；样本内校准) | `V1 57.94` · `V0 51.55` | `V2 59.41` → `K=all 60.40` → **手术 DPP `62.28`**（`+2.87`, `τ=0.8`: `60.70`） | `V5 58.47`（`[-3.50, +1.48]` vs V2）· `GLOMAP 44.18` · `Pi3 7.02 → 32.50` · `Clean4 77.5×` | **E30 通过**（`4/4`, `0/22` 误报, `n_bad=0`） |

> 完整逐集合表格、置信区间、LODO、Sim(3) 重合并、3DGS 定量消融与负面结果均移至 **[`docs/RESULTS.md`](docs/RESULTS.md)**。

## 快速开始

```bash
git clone https://github.com/Fanwu-long/spatial-imc && cd spatial-imc
pip install -e ".[web]"
python scripts/run_ci.py       # 151 个测试函数（[web,distributed] 148 收集、19 跳过）+ 39/39 Spec Gate + audit_claims + ruff
python scripts/run_smoke.py    # 零数据合成冒烟测试
spatial-imc serve --host 127.0.0.1 --port 8080

# GPU 重建任意无序照片目录（推理期无需任何 GT）
pip install -e ".[all]"
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git" && pip install einops safetensors torchvision
spatial-imc reconstruct /path/to/your_photos --method routed_hybrid --foundation-backend pi3 --fold-guard --fold-repair dpp --prune-mode off --out-dir out_3d
```

## 文档导航

- [**CVPR 风格技术论文 (PDF)**](docs/report/spatial_imc_report.pdf) — 双支柱论文（分区优先 + 环触发手术式消歧、E09–E30、61× 向量化耗时表与附录 A–D）
- [**`docs/RESULTS.md`**](docs/RESULTS.md) — E09–E30 完整逐集合明细、纯硬件 GT E29、手术消歧 E30、3DGS 消融与确定性审计
- [**`docs/CLAIM_EVIDENCE_MATRIX.md`**](docs/CLAIM_EVIDENCE_MATRIX.md) — CI 自动核验的 JSON pointer 证据矩阵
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

源码采用 MIT 协议（[`LICENSE`](LICENSE)），第三方模型权重许可见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
