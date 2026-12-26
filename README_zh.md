<div align="center">

# Spatial-IMC

[English](README.md) | **简体中文** | [**技术论文 (PDF)**](docs/report/spatial_imc_report.pdf) | [**完整实验结果**](docs/RESULTS.md) | [**学术展示页**](https://fanwu-long.github.io/spatial-imc/) | [**复现指南**](REPRODUCIBILITY.md)

![Release](https://img.shields.io/badge/release-v6.0.0-2563EB)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-374151)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-47%2F47%20valid-111827)
![License](https://img.shields.io/badge/license-MIT-6B7280)

</div>

**Spatial-IMC v6.0** 是面向无序多场景 3D 重建的推理期无 GT 管线，在 **28 个多场景集合（3,339 张图）** 与 **5 个盲测 VisymScenes 站点**上系统评估三类视图拓扑失效：(1) **匹配图分区前置**，在纯硬件 GT（光学动捕 + KinectFusion，0% COLMAP 伪 GT）及严格盲测 Tanks & Temples（`e32-prereg`，激光配准 SfM 位姿 `COLMAP_SfM.log`）上持续提升 GLOMAP 1.2.0、DA3、$\pi^3$ 与 VGGT-1B（盲测 $\pi^3$ `39.81 → 94.16`、VGGT-1B `+39.52`、GLOMAP `+37.74`、DA3 `+67.97`）；(2) **丢弃边团污染守卫**（`1.12 ms` CPU，`--prune-mode clique_guard`），IMC25 严格 13 折 LODO `59.41 → 61.68`、回顾性 12 套外部集较 V2 `+4.41`（`p=0.002`）、严格盲测 TnT `-0.61`；预注册 28 集以 V1 为主参照对比（`e34-prereg`，`rejected` 2/6：V1 `69.25` vs. V2 `68.05` [`-1.21`, `p=0.015`]、E31 集合级 `70.92` [`+1.67`, `p=1.000`]、E34 边级 `69.10` [`-0.15`, `p=0.607`, `1.18 ms`]、纯 CN/Jaccard 无学习规则 `69.33` [`+0.08`, `p=1.000`]）；(3) **环触发手术式消歧**（`61×` 向量化 CPU 检测器，`N=200` 耗时 `0.71 s`，Clean4 较全量 Doppelgangers++ 快 `77.5×`），全 28 集子模型共检出 `6/6` 双模态折叠（含 E29 `tum_fr2_pioneer_360` `m2`，见 `e29_model2_audit.json`），消除已知折叠（`n_bad=0`，IMC25 `59.41 → 62.28`）与盲测 TnT 两例折叠（`Church`、`Meeting Room` → `n_bad=0`，**`94.22`** vs. 全量 Naive DPP@0.5 **`94.57`**），并如实刻画干净 $360^\circ$ 环拍误触发（盲测 TnT `3/4` 误触发 → 实打 `1,967/2,358 = 83.4%` 边，真实盲测 GPU 加速 `1.21×`，`758.1 s vs. 914.5 s`，零精度损伤；E29 未剪枝 `v1` 子模型 `4/10` 误触发）、预注册 BA 共视门控消融（`e33-prereg`，`rejected` 3/5：混合门控 `(5, 30)` 保持 `6/6` 召回、在全新严格盲测 4 场景 ScanNet++ 上 `0/4` 误报、消除干净 `Caterpillar` 并将 E32 加速提至 `1.55×`，而严格 `(10, None)` 导致 E32 召回塌缩至 `0/2`）与坍缩 $N$ 重对称谱不可观测边界。

![真实 IMC25 输入缩略图、剪枝前后匹配图与 pycolmap 3D 相机视锥及稀疏点云](docs/assets/hero_pipeline.png)

## 核心结果（宏平均 IMC25）

| 基准集合（集数 / 图数） | 参考 BA | Clean BA → 团守卫 / 手术 DPP（`t=1`） | 前馈 / 路由对照 | 预注册门禁 |
|---|---:|---:|---:|---|
| **严格盲测 TnT E32**（`e32-prereg`, 3 / 252，激光配准 SfM 位姿） | `V1 87.60` · `V0 72.67` | `V2 88.21` · `CG 87.60`（`-0.61`）→ **手术 DPP `94.22`** vs. **Naive@0.5 `94.57`**（`83.4%` 边，`1.21×` `758.1s/914.5s`, `τ=0.8`: `92.59`） | **`Pi3 39.81 → 94.16`（`+54.36`）** · `DA3 +67.97` · `VGGT +39.52` · `GLOMAP +37.74` | **未通过**（3/5 达标；CG `-0.61`, `3/4` 环拍误报） |
| **纯硬件 GT E29**（4 / 384, `0%` COLMAP GT） | **`V1 75.73`** · `V0 60.36` | `V2 69.03` → **团守卫 `75.73`**（`+6.70`，回顾性 E31） | **`Pi3 36.35 → 74.66`（`+38.31`）** · **`VGGT 23.43 → 72.07`（`+48.64`）** · `DA3 +43.20` · `GLOMAP +37.26` | E29 **未通过**（OOD-z `0.00`）；**E31 通过**（`5/5`） |
| **外部验证 E24**（5 / 464, `73592b5`） | **`V1 79.06`** · `V0 59.77` | `V2/FG 76.33` → **团守卫 `78.68`**（`+2.35`, E31） | **`VGGT 17.24 → 87.52`** · **`Pi3 26.41 → 81.16`（E24）/ `89.42`（E28）** · `GLOMAP 76.28` | **未通过**（E24 6/7；E28 3/4） |
| **ETH3D OOD**（E21/E23/E30/E31, 3 / 294） | **`V1 74.96`** · `V0 71.48` | `V2 70.18` → `CG 74.96` · `K=all 69.90` → **手术 DPP `70.98`**（`relief +2.41`） | `V5 Router 70.46`（`< SIFT`）· `VGGT 21.74 → 63.57` · `Pi3 0.00 → 61.02` · `DA3 +30.33` | E23 **未通过**；**E30/E31 通过** |
| IMC25 训练集（13 / 1,945；样本内校准） | `V1 57.94` · `V0 51.55` | `V2 59.41` → **团守卫 LODO `61.68`**（`+2.27`）· `K=all 60.40` → **手术 DPP `62.28`**（`+2.87`） | `V5 58.47`（`[-3.50, +1.48]` vs V2）· `GLOMAP 44.18` · `VGGT 外部12集 20.43 → 76.38` | **E30/E31 通过**（`n_bad=0`, `1.12 ms` CG） |

> 完整逐集合表格、置信区间、LODO、Sim(3) 重合并、3DGS 定量消融与负面结果均移至 **[`docs/RESULTS.md`](docs/RESULTS.md)**。

## 快速开始

```bash
git clone https://github.com/Fanwu-long/spatial-imc && cd spatial-imc
pip install -e ".[web]"
python scripts/run_ci.py       # 169 个测试函数（[web,distributed] 166 收集、20 跳过）+ 47/47 Spec Gate + audit_claims + ruff
python scripts/run_smoke.py    # 零数据合成冒烟测试
spatial-imc serve --host 127.0.0.1 --port 8080

# GPU 重建任意无序照片目录（推理期无需任何 GT）
pip install -e ".[all]"
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git" && pip install einops safetensors torchvision
spatial-imc reconstruct /path/to/your_photos --method routed_hybrid --foundation-backend pi3 --prune-mode clique_guard --fold-guard --fold-repair dpp --out-dir out_3d
```

## 文档导航

- [**技术论文 (PDF)**](docs/report/spatial_imc_report.pdf)：匹配图分区前置、团污染剪枝守卫、环触发手术式消歧与盲测 TnT / $N$ 重对称观测边界（附录 A–C）
- [**`docs/RESULTS.md`**](docs/RESULTS.md)：E09–E34 完整逐集合明细、纯硬件 GT E29、手术消歧 E30、团守卫 E31、盲测 TnT E32、共视门控与盲测 ScanNet++ E33、28 集剪枝对照 V1 E34、3DGS 消融与确定性审计
- [**`docs/CLAIM_EVIDENCE_MATRIX.md`**](docs/CLAIM_EVIDENCE_MATRIX.md)：CI 自动核验的 JSON pointer 证据矩阵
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

源码采用 MIT 协议（[`LICENSE`](LICENSE)），第三方模型权重许可见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
