<div align="center">

# Spatial-IMC

[English](README.md) | **简体中文** | [**8 页论文 (PDF)**](docs/report/spatial_imc_report.pdf) | [**完整实验结果**](docs/RESULTS.md) | [**学术展示页**](https://fanwu-long.github.io/spatial-imc/) | [**复现指南**](REPRODUCIBILITY.md)

![Release](https://img.shields.io/badge/release-v4.8.0-2563EB)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-374151)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-39%2F39%20valid-111827)
![License](https://img.shields.io/badge/license-MIT-6B7280)

</div>

在无序多场景 SfM 中，**双峰旋转折叠**叠加**最大子模型优先选择**是多场景 IMC 风格管线中反复出现的失败模式；Spatial-IMC 提供推理期无 GT 的环残差 + 误差加权归一化割检测器、跨割修复（`--fold-guard`）及覆盖 21 个集合（2,703 张图；折叠阳性 3/21：IMC25 样本内 2/13、ETH3D 1/3、E24 0/5；召回率 3/3，Clopper–Pearson 95% CI [29.2%, 100.0%]）的外部验证。

![真实 IMC25 输入缩略图、剪枝前后匹配图与 pycolmap 3D 相机视锥及稀疏点云](docs/assets/hero_pipeline.png)

## 核心结果（宏平均 IMC25）

| 基准集合（集数 / 图数） | 参考 BA | Clean BA → 折叠守卫（`t=1`） | 前馈 / 路由对照 | 预注册门禁 |
|---|---:|---:|---:|---|
| **外部验证 E24** (5 / 464, `73592b5`) | **`V1 79.06`** · `V0 59.77` | `V2/FG 76.33` → `OOD-Prune 77.86`（E28, `+1.53`） | **`Pi3` `26.41 → 81.16`（E24）/ `89.42`（E28）** · `Router v2 76.33` · `GLOMAP 76.41` | **未通过**（E24 6/7；E28 3/4） |
| **ETH3D OOD** (E21/E23, 3 / 294) | **`V1 74.96`** · `V0 71.48` | `V2 70.18` → `69.90`（`-0.28`, `p=1.00`, `0/3` 崩溃误报） | `V5 Router 70.46`（`< SIFT`）· `Pi3 0.00 → 61.02` · `DA3 24.86 → 55.19` | **未通过**（1/1 折叠检出，`-0.83` 切分回退） |
| IMC25 训练集 (13 / 1,945；样本内校准) | `V1 57.94` · `V0 51.55` | `V2 59.41` → `60.40`（`+0.99`, `p=0.50`） | `Router v2 LODO 59.98` · `V5 58.47`（`[-3.50, +1.48]` vs V2）· `Pi3 7.02 → 32.50` · `GLOMAP 44.18` | 样本内校准；2/2 折叠检出；E28 21 集 `Pi3 +39.49` |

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
spatial-imc reconstruct /path/to/your_photos --method routed_hybrid --fold-guard --prune-mode off --out-dir out_3d
```

## 文档导航

- [**CVPR 风格技术论文 (PDF)**](docs/report/spatial_imc_report.pdf) — 单主张失败分析、折叠检测示意图、17 常数与运行时间缩放表及附录 A–D
- [**`docs/RESULTS.md`**](docs/RESULTS.md) — E09–E28 完整逐集合明细、Delta 点图、3DGS 消融与确定性审计
- [**`docs/CLAIM_EVIDENCE_MATRIX.md`**](docs/CLAIM_EVIDENCE_MATRIX.md) — CI 自动核验的 JSON pointer 证据矩阵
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

源码采用 MIT 协议（[`LICENSE`](LICENSE)），第三方模型权重许可见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
