<div align="center">

# Spatial-IMC

**何时该信任光束法平差？面向无序多场景照片集的拓扑感知路由与 3DGS 接入引擎**

[English](README.md) | **简体中文** | [**白底学术展示页**](https://fanwu-long.github.io/spatial-imc/) | [**技术报告 (PDF)**](docs/report/spatial_imc_report.pdf) | [**复现手册**](REPRODUCIBILITY.md) | [工程架构文档](docs/ENGINEERING_DESIGN.md)

![Release](https://img.shields.io/badge/release-v4.6.0-0ea5e9)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-24%2F24%20valid%20%7C%20E07%E2%80%93E24%2064b--sha256-10b981)
![License](https://img.shields.io/badge/license-MIT-64748b)

<br/>

![Spatial-IMC 真实端到端输出总览](docs/assets/fig_real_hero_v46.png)

</div>

---

## 一、项目落脚点与核心问题

手机、无人机和巡检机器人拍回来的无序照片文件夹，往往混杂了**多个地标、相似干扰物、离群废片、弱纹理白墙和横竖屏混拍**。现有两类主流三维重建范式单独使用都会失效：

| 范式 | 混杂场景下的真实失效模式 | 在 Spatial-IMC 中的角色 |
|---|---|---|
| **增量式 SfM**（`COLMAP` + `ALIKED/LightGlue`） | 纹理好时精度可达亚度级，但遇到重复/弱纹理室内直接崩塌（`stairs`：`0/51` 注册），且仅输出稀疏点云 | **Path A**：在可靠簇上保留确定性 BA 位姿，并用位姿条件 DA3 稠密升维 |
| **前馈 3D 大模型**（`Depth Anything 3`） | 永远不会"注册失败"，但在混拍输入下会把不相关场景强行拼成同一帧（未切图宏平均仅 **`4.78`**），且超过 ~128 图会触发 12 GB 显存上限 | **Path B**：图切分隔离后，仅在 BA 崩塌簇上作为兜底（`stairs`：`0.00 → 10.89`） |

**核心结论（v4.6.0）**：
- **IMC25 13 集（1,945 图）**：剪枝后的确定性 **Clean BA（`59.41`）** 仍是最强基础流水线；按簇 **Router（`58.47`** vs Clean BA `59.41`，配对 95% CI **`[-3.50, +1.48]`**）是 BA 崩塌时的兜底（`stairs`：`1.10 → 10.89`，占相对 `V4b=57.71` `+0.75` 的 100%）。给定 E09 切分，双/三后端上限为 **`60.53`**（`E12`）与 **`60.75`**（`E13`）。
- **预注册无 GT BA 统计量崩塌判据与折叠守卫（`E23`，`spatial_imc.diagnostics.fold`，CLI `--fold-guard`，`decision: rejected`）**：在评测前独立提交 commit `9201858` 冻结仅依赖 BA 输出统计量的崩塌判据（`dataset_ba_reg_ratio < 0.40` 或 `largest_model_sparse_pts < 200` 或 `dataset_ba_reg_ratio < 0.50 且 largest_model_share < 0.15`）及 13 个折叠检测启发式常数（IMC25 样本内标定、推理零 GT、`K=all` 跨割黑名单），并在 **全部 16 集合（13 IMC25 + 3 ETH3D）** 实时联合评测（精确双侧符号检验）：
  - **IMC25（13 集）**：折叠守卫将 Clean BA 从 `59.41` 提至 **`60.40`（`+0.99`，2/0/11：`amy_gardens +4.21`、`church +8.71`，精确符号检验 `p = 0.50`）**；叠加 BA 统计量崩塌触发器（仅 `stairs` 触发：`reg=0.333 / share=0.176 / pts=436`）达 **`61.16`（`+1.75`，3/0/10，符号检验 `p = 0.25`）**。
  - **未知 ETH3D OOD（3 集）**：崩塌触发器 **`0/3` 误触**，零样本捕获 `eth3d_doppelganger_relief` 折叠（干净模型 0 误报），但实时 `K=all` 剔边使 `eth3d_doppelganger_relief` 从 `64.11` 降至 **`63.28`（`-0.83`**：`clusterness 64.21 → 77.78` `+13.57`，但 4 子模型分裂使 `mAA 64.00 → 53.33`），ETH3D 宏平均 **`69.90`（`-0.28`，0/1/2，`p = 1.00`）**、16 集总宏平均 **`62.80`（`+1.37`，3/1/12，`p = 0.625`）**——未通过预注册的 `total_n_hurt == 0` 门槛，如实标记为 `rejected`。
- **预注册外部验证（`E24`，5 个全新未用集合、16 个互不重叠场景：Tanks & Temples / Deep Blending / Mip-NeRF 360 / 未使用 ETH3D，464 图，11 条对照组含 GLOMAP 1.2.0 与 $\pi^3$；`experiments/E24.json` 在 `73592b5` 冻结未改，`verdict: rejected`）**：5 集宏平均下 **分区 $\pi^3$（`81.16`）** 居全部 11 臂第一（较未分区 $\pi^3$ `26.41` 提升 **`+54.75`**，`5/0`，精确符号检验 `p=0.0625`；较分区 DA3 `70.92` 高 `+10.24`，`5/0`）；`V5 Fold-Guarded + Collapse` / `V2 Clean BA`（`76.33`）胜过 `V0 SIFT`（`59.77`，`+16.56`，`5/0`，`p=0.0625`）与 `GLOMAP`（`28.22 / 9.86`），且 `60/60 (100%)` OOD 干扰拒识、纯度 `1.000`、`0/5` 折叠误报、`0/5` 崩塌误触——**但落后于未剪枝 `V1 BA`（`79.06`，`-2.72`，`0/4/1`，`p=0.125`）**，未过预注册的 `>= V1` 门槛，如实判 `rejected`。

### 实测机制与对照总表（`E13` / `E21` / `E23` · 精确双侧符号检验 / 配对 Bootstrap）

| 机制 / 对照 | 分数变化 | 均值 Δ | 统计检验（精确符号检验 / 95% CI） | 胜 / 负 |
|---|---:|---:|---:|---:|
| **E23 预注册折叠守卫 + BA 统计量崩塌（IMC25 13 集）** | `59.41 → 61.16` | **`+1.75`** | 精确符号 `p=0.25`（仅折叠守卫：`60.40`，`p=0.50`） | **`3/0`**（10 集不变） |
| **E23 同一管线零样本迁至 ETH3D 3 集（`rejected`）** | `70.18 → 69.90` | `-0.28` | 精确符号 `p=1.00`（`0/3` 误触崩塌；`relief -0.83`） | `0/1`（2 集不变） |
| **E23 全部 16 集合联合宏平均（2,239 图）** | `61.43 → 62.80` | `+1.37` | 精确符号 `p=0.625`（未过预注册 `n_hurt==0`） | `3/1`（12 集不变） |
| **E21 未知 ETH3D OOD：图切分解锁 DA3（仍低于 BA）** | `24.86 → 55.19` | **`+30.33`** | `36/36 (100%)` OOD 拒识 | **`3/0`**（零调参） |
| **匹配图切分解锁 DA3（资源对齐）**（`V4 − E10 分块 DA3`） | `15.76 → 23.06` | **`+7.31`** | **`[+2.00, +13.35]`** | **`9/3`（1 平）** |
| **同一切分解锁 GLOMAP 1.2.0**（`E10`） | `28.88 → 44.18` | **`+15.30`** | **`[+4.59, +26.16]`** | **`7/5`**（`church`：`60.70`） |
| **单调 5 维剪枝器零样本迁移至 GLOMAP** | `28.12 → 28.88` | `+0.76` | `[-1.60, +2.89]` | `9/2` |
| **单调 5 维剪枝器提升 COLMAP BA**（`V2 − V1`） | `57.94 → 59.41` | `+1.47` | `[-4.01, +8.03]` | `5/7`（`stpeters +27.68`，`fbk +20.32`） |
| **阈值消融实证（`τ=0.30` vs `0.45`，post-hoc，4/13 集，in-sample）** | 3 个过剪枝集 | **`+5.15`** 均值 | `fbk_vineyard`：`-0.79`（`54.12`） | `3/3` 挽回 |
| **三后端 Oracle 天花板** `max(V2, GL_part, V6)`（`E13`） | `59.41 → 60.75` | `+1.34` | `[0.00, +3.28]` | `church→GL`, `stairs→DA3` |

> <sup>†</sup> 端到端可行性（含 `V3` 的 7 个资源失败零分 = 5 个 `OOM*` 跳过 + 2 个主机 `MemoryError`）：`V4 − V3` = **`+18.29`**（`[+11.11, +25.20]`，`13/0`）；`E10 分块 − V3` = **`+10.98`**（`[+6.02, +15.89]`，`10/1`）。

---

## 二、方法与系统架构

```mermaid
flowchart LR
    IN["无序照片集<br/>(多场景 · 离群 · 横竖混拍)"] --> S1["1. 验证匹配图<br/>DINOv2 检索 + ALIKED/LightGlue"]
    S1 --> S2["2. 单调非负边剪枝<br/>5 维逻辑回归 (w>=0) + 连通度保底"]
    S2 --> S3["3. 图切分<br/>Tarjan 弱桥切割 + 谱二分 (|C| <= 128)"]
    S3 --> R{"4. 簇级路由器<br/>注册率>=0.40 且 稀疏点>=200?"}
    R -- "是 (Path A)" --> PA["保留确定性 BA 位姿<br/>+ 位姿条件 DA3 稠密升维"]
    R -- "否 (Path B)" --> PB["CGRSB (可选纯度切分)<br/>+ 无位姿 DA3 兜底"]
    PA --> OUT["交付输出<br/>Binary .PLY · transforms.json<br/>sparse_txt/ · fused_global.ply · QA"]
    PB --> OUT
```

1. **单调非负边剪枝器（`models/edge_pruner_lodo.json`）**：对类别加权逻辑回归施加 `w ≥ 0` 约束，确保更多几何证据不会反而降低边置信度（消除无约束拟合在共线特征上的符号反转）。**14 维 schema 中实际生效 5 维**：`log_inliers`、`inlier_ratio`、`deg_min_norm`、`deg_max_norm`、`common_neighbors_jaccard`；其余 9 维显式置零并由 `predict_proba` 活跃特征契约守卫。
2. **匹配图切分与 Two-Pass Clean BA**：在单线程确定性 COLMAP 建图（`num_threads=1`）**之前**净化 `two_view_geometries`，切断弱桥并对超大分量做谱二分（`|C| ≤ 128`）。
3. **拓扑感知路由器**：按簇评估 BA 注册率（`ρ_C`）与最佳子模型稀疏点数（`s_C`），默认阈值 `ρ* = 0.40`、`s* = 200`。Path A 复用 BA 位姿并调用 DA3 输出稠密点云和法线；Path B 回退至无位姿 DA3（可选开启 CGRSB 纯度切分）。
4. **几何与生产工程化**：混长宽比批处理 center-crop 内参精确反算（`ply_exporter.py`）、深度梯度真实表面法线、超大场景 RANSAC Umeyama Sim(3) 子图融合、单机 SQLite WAL（阶段级取消/心跳/watchdog/孤儿 GC）与分布式 Redis/S3 租约队列（`RPOPLPUSH` + TTL 续租 + 指数退避 + DLQ + 幂等键）。

---

## 三、`v4.6.0` 实测结果（全部由 JSON 自动生成）

所有头条数字的 JSON pointer 映射与自动化校验见 [`docs/CLAIM_EVIDENCE_MATRIX.md`](docs/CLAIM_EVIDENCE_MATRIX.md)（由 `tests/test_claim_evidence_matrix.py` 与 `scripts/audit_claims.py` 强制核对）。说明：`24/24` Spec Gate 校验 64 位 SHA-256 前缀与账本自洽（`E23` 与 `E24` 系评测前独立 commit `9201858`/`73592b5` 预注册并诚实判 `rejected`；更早 E07–E22 门槛系事后记录）。

[8 页 CVPR 风格技术报告 PDF](docs/report/spatial_imc_report.pdf) 与 [白底学术展示页](https://fanwu-long.github.io/spatial-imc/) 中的每一张图、每一张表均直接由 [`e09_routing_study.json`](benchmarks/routing_study/e09_routing_study.json)、[`e10_external_baselines.json`](benchmarks/routing_study/e10_external_baselines.json)、[`e12_joint_candidate.json`](benchmarks/routing_study/e12_joint_candidate.json)、[`e13_three_backend_and_wins.json`](benchmarks/routing_study/e13_three_backend_and_wins.json)、[`e21_eth3d_ood.json`](benchmarks/routing_study/e21_eth3d_ood.json) 与 [`e23_collapse_and_fold_guard.json`](benchmarks/routing_study/e23_collapse_and_fold_guard.json) 自动生成。**一句话总结**：Clean BA（`59.41`）是最强 E09 基线；Router（`58.47`，vs Clean BA 配对 95% CI `[-3.50, +1.48]`）是 BA 崩溃时的兜底，相对同分区全 BA（`57.71`）的 `+0.75` 增益 100% 来自 `stairs`（`1.10 → 10.89`）。

### A. 全量 13 数据集受控路由研究（`E09` · 1,945 图 · 75 簇 · 官方 IMC25）

| 数据集 | `N` | `V0` SIFT | `V1` 未剪枝 BA | `V2` Clean BA | `V3` Naive DA3 | `V4` 切分+DA3 | `V5` Router | `V6` Oracle | 簇数 `k` / 纯度 / 碎片化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ETs` | 22 | **64.94** | 63.16 | 63.16 | 3.68 | 3.70 | 63.16 | 63.16 | `1 / 0.53 / 0/2` |
| `stairs` | 51 | 0.00 | 0.00 | 1.10 | 0.00 | **10.89** | **10.89** | 10.89 | `1 / 0.51 / 0/2` |
| `imc2023_haiper` | 54 | 58.30 | **61.12** | 57.74 | 7.84 | 25.70 | 57.74 | 57.74 | `2 / 0.72 / 0/3` |
| `theater + church` | 76 | 44.44 | **54.92** | 53.02 | 15.66 | 44.01 | 53.02 | 57.87 | `2 / 1.00 / 0/2` |
| `dioscuri + baalshamin` | 138 | 68.49 | **76.57** | 75.50 | 18.64 | 36.36 | 72.57 | 72.57 | `8 / 1.00 / 1/2` |
| `fbk_vineyard` | 163 | 0.64 | 34.59 | **54.91** | 11.54 | 14.69 | 54.57 | 54.57 | `2 / 0.56 / 1/3` |
| `sanmarco + grandplace` | 168 | 80.99 | 83.24 | **84.18** | `OOM*` | 19.50 | **84.18** | 84.18 | `3 / 1.00 / 1/2` |
| `amy_gardens` | 200 | 8.74 | **23.12** | 15.67 | 4.71 | 7.10 | 10.35 | 10.35 | `20 / 1.00 / 1/1` |
| `stpeters + stpauls` | 200 | 84.52 | 61.55 | **89.22** | `OOM*` | 32.94 | **89.22** | 89.22 | `2 / 1.00 / 0/2` |
| `imc2023_heritage` | 209 | **76.44** | 55.02 | 56.14 | 0.00 | 3.86 | 55.02 | 55.02 | `11 / 1.00 / 2/3` |
| `imc2024_lizard_pond` | 214 | 14.65 | **61.77** | 43.77 | `OOM*` | 22.90 | 31.48 | 31.48 | `17 / 1.00 / 2/2` |
| `brandenburg+` | 225 | 80.50 | **87.06** | 86.91 | `OOM*` | 36.52 | 86.91 | 86.91 | `3 / 1.00 / 0/3` |
| `sacrecoeur+` | 225 | 87.43 | **91.05** | 90.98 | `OOM*` | 41.61 | 90.98 | 90.98 | `3 / 1.00 / 0/3` |
| **13 集宏平均** | **1,945** | **51.55** | **57.94** | **59.41** | **4.78** | **23.06** | **58.47** | **58.84** | **`74/75 (98.7%)` 一致** |

- <sup>*</sup>E09 `V3` = `4.78`（13 集，7 个 0 分 = 5 个 `OOM*` skipped（`N > 128`）+ 2 个主机 `MemoryError`（`stairs`/`heritage`）；`6/13` ok 均值 `10.35`）；配置对齐的分块 DA3（`E10`）= `15.76`（13/13 ok，0 OOM）。
- **核心路由统计**：Router（`58.47`）vs Clean BA（`59.41`，配对 95% CI **`[-3.50, +1.48]`**）；Router 与 Oracle（`58.84`）在 **`74/75`（`98.7%`）个簇上决策一致**，平均遗憾 **`0.37`**。唯一分歧是 `church` 簇（`size=50`，`ratio=0.94`，`7,412` pts，`oracle=DA3`，regret `4.85`）。75 个簇中 `56` 个 `ba_reg_ratio=1.0`、`9` 个 `=0.0`、`10` 个部分注册；阈值扫描 `(0.4, 0)` 与 `(0.4, 200)` 同为 `58.4675`（`min_pts` 不生效）。
- **配对 bootstrap 95% 置信区间**：Router（`58.47`）vs Clean BA（`59.41`）为 **`-0.94 [-3.50, +1.48]`**；Router（`58.47`）vs 未剪枝 BA（`57.94`）为 **`+0.53 [-6.67, +8.18]`**；Router（`58.47`）相对同分区全 BA（`V4b=57.71`）高 **`+0.75`**，100% 来自 `stairs`（`1.10 → 10.89`）。

### B. 下游 3DGS 定量消融（`E18`，non-SOTA / `rejected`）与旧 `E08b v2`

> **Quantitative ablation（non-SOTA / not a contribution）：`E18` 三条 gate 全未过（`still <15 dB / not usable`）。**

经 E17 审计（[`pose_audit.json`](benchmarks/routing_study/pose_audit.json)），`E08b v2` 两臂（`da3_unposed` [旧别名 `clean`] 与 `naive`；均值 `12.48` vs `10.63 dB`，`+1.85 dB`，`20,000` iters，`SH-2`）均使用 `pose_conditioned=false` DA3 自预测位姿，未使用 BA 位姿。受控 `E18` 消融（[`e17_gsplat_ablation.json`](benchmarks/routing_study/e17_gsplat_ablation.json)：`30,000` iters，`SH-3`，`560 px`，`seeds {42,43,44}`，`lpips_alex`）覆盖 `fountain`（`13+10`）与 `baalshamin`（`39+10`）；`church`（剔除 `20/47` 张 folded 后剩 `17 train < 20` + `10 test`）按预注册规则排除：**`A0` `11.94 dB` → `A3`（`BA+undist+DA3 pc 100k`）`13.69 dB`（`+1.76 dB [+0.32, +3.40]`）→ `A4`（全套稀疏增强）`13.37 dB` / LPIPS `0.5341`（`A4−A0 = +1.43 dB [+0.43, +2.64]`，`A4−no_depth = +0.17 dB [-0.39, +0.69]`）**。

![遗留等预算 E08b v2 3DGS 对比（non-SOTA，DA3 无位姿）](docs/report/figures/fig_3dgs_v2.png)

*（`docs/media/sbs_*.mp4` 与 JSON 中 v1 字段仅作历史归档保留；详见[在线展示页](https://fanwu-long.github.io/spatial-imc/#rendering)。）*

### C. BA 确定性审计（`n=5` 次重复）

| 数据集 | 未剪枝 | 8 线程 (`mean ± std`) | **1 线程 (`mean ± std`)** | 结论 |
|---|---:|---:|---:|---|
| `ETs`（删 1 边） | `59.46` | `60.57 ± 1.66` (`[59.46, 63.16]`) | **`63.16 ± 0.00`** | 多线程存在真实非确定方差；单线程比特级完全复现 |
| `imc2023_haiper`（删 163 边） | `60.82` | `57.74 ± 0.00` | **`57.74 ± 0.00`** | `-3.08` 回退为确定性过剪枝所致，非噪声 |

### D. 坦诚的负面结果与已知边界

- **图切分过碎片化伤害 BA**：`amy_gardens`（`k=20`，较未剪枝 `-12.77`）、`lizard_pond`（`k=17`，`-30.29`）和 `dioscuri`（`-4.00`）拉低了路由均值，导致 Router（`58.47`）相对 Clean BA（`59.41`）的 95% CI 跨越 0（`[-3.50, +1.48]`）。
- **DA3 混长宽比中心裁切**：当竖图、横图和全景图同批输入时（`baalshamin`），DA3 会把全批统一中心裁切至最小尺寸（`224×336` / `168×252`），严重伤害无位姿建图与下游 3DGS（`-0.84 dB`）。
- **单调剪枝器容量上限**：非负约束把 14 维中的 9 维压成精确 0；在三分类 13 折 LODO 基准（`19,701` 条边）上，现出厂 5 维单调逻辑回归汇总 ROC-AUC 为 `0.9447`（**95% CI `[0.9405, 0.9490]`**）、macro-dataset `0.8713`，≥30 条真负边的 3 集均值 `0.6073`。对比 14 维单调 `HistGradientBoostingClassifier`（`E11`，DB 中 7 维非零）：汇总 `0.9364`（**95% CI `[0.9296, 0.9425]`**，Δ `-0.0083 [-0.0135, -0.0041]`）、macro-dataset `0.8721`（Δ `+0.0008 [-0.0198, +0.0241]`）、`neg≥30` 仍为 `0.6073`，因此保留原模型。`deg_max_norm > 0` 仍存在保留高度数 doppelganger 节点的风险。
- **IMC25 仅评位姿与外部基线**：Path A 上的稠密点云与法线不改变 IMC25 分数；遗留 `E08b v2`（`20,000` iters、`10` 共享视角、等预算 `init_gaussians`、`lpips_alex`）实为 DA3 自预测位姿（`12.48` vs `10.63 dB`，`e08_3dgs_closure` 工作目录已移除、不可原样复现），且受控 3-seed `E18` 消融三条门禁全未过（`still <15 dB / not usable`）。**注：CI 仅运行 CPU/web-only 检查，不覆盖 GPU 3DGS（`tests/test_3dgs_smoke.py` 在无 CUDA+`gsplat` 时跳过）。** `E10` 已补齐官方 GLOMAP 1.2.0（`28.12` / `28.88` / 分簇 `44.18`）、DA3 chunked（`15.76`）、DA3 pad-chunked（`21.05`）、**5 代表集 `DA3-LARGE` 双候选实测**（`V4` 均值 **`36.88` vs `DA3-BASE` `24.13`, `+12.75`**，`0` 报错；`church` **`61.39`**、`stairs` **`15.89`**，`V5` **`52.47` vs `51.47`**、`V6` **`56.92` vs `52.44`**）以及 **全量 13 集 `DA3-LARGE`（E09 切分）**（`V4` **`34.24` vs `DA3-BASE` `23.06`, `+11.18 [+6.88, +15.86]`**，`12/13` 提升、`0` 报错；`V5` **`58.85` vs Clean BA `59.41`**，CI `[-3.41, +2.78]`）。`VGGT`（未安装包，`5.03 GB` 未下载）、`MASt3R-SfM`（未安装包，`2.75 GB` 未下载）、`pi3`（未安装包）与 `mapanything`（未安装包）按实测状态保持 `skipped`。

### E. 外部合理性检查 — 非 IMC25 混合相册（`n=79`, `E14` · ETH3D · 仅发布元数据）

*（因 `E13` 已被 `E13_three_backend_and_wins.json` 占用，本次新实验编号为 **`E14`**。）* 从 **ETH3D Multi-View Training DSLR JPG**（Schöps et al., CVPR 2017；`CC BY-NC-SA 4.0`；不发布原图）构建去 EXIF（剩余 `0` 字节）、`≤1600px`、匿名乱序混合包：`pipes`（14）、`office`（26）、`meadow`（15）+ 24 张合成干扰图（模糊 8、低纹理条带 6、欠曝 5、过曝 5；竖图 `14` / 横图 `65`；**其中 6 张为同场景退化变体，非 OOD**）。未改动 `routed_hybrid`（`100.05s`，**0 崩溃**，零 GT）准确恢复 **`3/3` 簇**、加权纯度 **`0.8947`**、碎片化比例 **`0.0%`**、`0` 跨场景合并、拒绝 **`18/24`（`75.0%`）** 干扰图（3 簇全部走 Path A BA + 位姿条件 DA3，峰值显存 ≤`2.14 GB`）：

| 簇（ETH3D 场景） | 规模（`GT/废片`） | 纯度 | 路由（`注册数 / 稀疏点`） | 峰值显存 |
|---|---:|---:|---:|---:|
| `0`（`office`；官方 SIFT+穷举参考：`20/26`, `941` 点） | `27` (`22/5`) | `0.8148` | `ba_pose_conditioned_da3` (`25 / 1,796`) | `2.14 GB` |
| `1`（`meadow`） | `16` (`15/1`) | `0.9375` | `ba_pose_conditioned_da3` (`16 / 1,016`) | `1.88 GB` |
| `2`（`pipes`） | `14` (`14/0`) | `1.0000` | `ba_pose_conditioned_da3` (`14 / 1,596`) | `1.77 GB` |

**坦诚边界**：`4/26` 张真实 `office` 视图被当成孤立废片剔除；`6/24` 张干扰图漏入 `office`/`meadow` 簇（因属于同场景退化变体，非 OOD，共享局部特征匹配）；3 簇均触发 DA3 横竖混排中心裁切警告（`336×504 + 504×364 → 336×364`）。完整元数据见 [`e14_external_validity.json`](benchmarks/routing_study/e14_external_validity.json)。

### F. 3D-3D RANSAC Sim(3) 验证重合并（`E15` · 13 折 LODO）

[`spatial_imc/graph_ml/cluster_merge.py`](spatial_imc/graph_ml/cluster_merge.py) 对存在跨簇验证匹配边的簇对做 3D-3D RANSAC Umeyama Sim(3) 校验（`rel_tol=0.08`）。全部 `13/13` 个 LODO 折一致选中 `(τ=0.65, m=80)`，将切分后 Clean BA（`V4b`）从 **`57.71`** 提升至 **`58.83`**（**`+1.12`**，95% CI `[0.00, +2.46]`；**`9/9` 真同场景合并、`0` 误合并**，且 9 对均原本属同一 COLMAP BA 子模型），并在 5 个最碎片化集合的真实救回重跑 Clean BA 上相对 `V2` 平均提升 **`+0.81`**（driven by `amy_gardens` `+4.21`; `lizard_pond` `-0.18`; `3/5` unchanged (`0.00`)）。

| 数据集（5 个最碎片化） | `k` 前→后 | `V4b` | `Merge_LODO`（`ΔV4b`） | `V2` Clean BA | 救回边重跑 BA（`ΔV2`） |
|---|---:|---:|---:|---:|---:|
| `imc2024_lizard_pond` | `17→14` | `31.48` | **`38.89`（`+7.41`）** | `43.77` | `43.60`（`-0.18`） |
| `amy_gardens` | `20→16` | `10.35` | **`15.24`（`+4.89`）** | `15.67` | **`19.89`（`+4.21`）** |
| `imc2024_dioscuri_baalshamin` | `8→7` | `72.57` | **`74.78`（`+2.22`）** | `75.50` | `75.50`（`+0.00`） |
| `imc2023_heritage` | `11→10` | `55.02` | `55.02`（`+0.00`） | `56.14` | `56.14`（`+0.00`） |
| `fbk_vineyard` | `2→2` | `54.57` | `54.57`（`+0.00`） | `54.91` | `54.91`（`+0.00`） |
| **5 集均值 `Δ` / 13 集宏平均** | — | `57.71` | **`58.83`（`+1.12`）** | `59.41` | **`+0.81` vs V2** |

### G. 跨 BA 子模型 Sim(3) 位姿融合与重合并（`E16` · 坦诚 LODO 负结果 · `rejected`）

[`scripts/run_e16_cross_model_merge.py`](scripts/run_e16_cross_model_merge.py) 在 `E15` 基础上增加跨不同 COLMAP BA 子模型的显式 3D-3D RANSAC Umeyama Sim(3) 位姿变换（同子模型固定为 `E15` `(0.65, 80)`；跨子模型在 `tau_cross ∈ {0.40..1.01}`、`m_cross ∈ {3..20}` 上做严格 13 折 LODO 选参）。**样本内与样本外对照**：样本内 `(0.50, 3)` 可达 **`59.49`**（`heritage` `55.02→61.52`，`+6.50`；`lizard_pond` `38.89→40.91`，`+2.03`；较 `E15` **`+0.66`**，`0` 误合并；关闭 Sim(3) 位姿变换则仍为 `58.83`），**但严格 13 折 LODO 回落至 `58.83`（较 `E15` `+0.00`，较 `V2` `-0.58 [-1.38, -0.09]`，`decision: rejected`）**。11/13 折选 `(0.50, 3)`，但留出 `heritage`（`m=3`）时保守平局打破推高 `m_cross→5`、留出 `lizard_pond`（`τ=0.50`）时推高 `tau_cross→0.70`，恰错失对方的唯一正样本。Track B 在 `amy_gardens` 额外救回 11 条跨模型边（`46` vs `35`），重跑 BA 仍为 `19.89`（较 `E15` `+0.00`）。详见 [`e16_cross_model_merge.json`](benchmarks/routing_study/e16_cross_model_merge.json)。

### H. 全新未知非 IMC25 ETH3D 多集合零样本验证（`E21` · 10 场景 · 294 图 · 激光 GT）

**OOD 核心结论（负结果）**：在**零重训、零调参**条件下，3 个未知 ETH3D DSLR 多场景集合（36 张跨场景真实 OOD 干扰、0% 泄露、0 字节 EXIF、官方 `metric.py` 对比激光扫描 GT 位姿）上，**剪枝/路由流水线（`V5 Router 70.46`、`V2 Clean BA 70.18`）并未超过 2016 年 COLMAP SIFT（`71.48`）或未剪枝 BA（`74.96`）**——IMC25 剪枝器（`τ=0.45`）在干净 DSLR 边上过剪 `-4.78`，学习型匹配在 `courtyard` 相邻墙面上发生别名混叠（`58.59` vs SIFT `92.04`）。仍有三项能力零样本成立：`36/36 (100%)` OOD 干扰拒识、图切分解锁 DA3 `+30.33`（`24.86 → 55.19`，仍低于 BA）、以及 `E19` 首次样本外阳性（零样本抓到 `179.99°` `relief/relief_2` 真折叠且干净模型 0 误报）：

| 未知 ETH3D 集合 | `N` | 纯度 | OOD 拒识 | `V0` SIFT | `V1` 未剪枝 | `V2` Clean BA | `V3` Naive DA3 | `V4` 切分+DA3 | `V5` Router | E19 折叠审计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `eth3d_doppelganger_relief`（`relief`+`relief_2`+`kicker`） | 96 | `68.7%` | **`12 of 12`** | `71.26` | `64.96` | `64.11` | `24.42` | **`56.01`** | `64.11` | **抓到 179.99° 真折叠** |
| `eth3d_architecture_courtyard`（`courtyard`+`terrace`+`delivery`） | 99 | `73.6%` | **`12 of 12`** | **`92.04`** | `66.68` | `58.59` | `20.72` | `36.94` | `58.59` | `0` 误报 |
| `eth3d_indoor_outdoor_4scene`（`office`+`pipes`+`meadow`+`terrains`） | 99 | **`100.0%`** | **`12 of 12`** | `51.14` | `93.24` | `87.85` | `29.45` | `72.61` | **`88.68`** | `0` 误报 |
| **3 个未知 OOD 集合宏平均** | **294** | **`80.7%`** | **`36/36 (100%)`** | `71.48` | **`74.96`** | `70.18` | `24.86` | **`55.19`（`+30.33`）** | `70.46` | **`1` 真折叠，`0` 误报** |

![E21 未知 ETH3D 4 场景全流程案例](docs/report/figures/fig_ood_indoor.png)

**坦诚的 OOD 发现**：在干净高清 DSLR 场景上，IMC25 训练的 5 维剪枝器（`τ=0.45`）存在轻微过剪枝（`V2 70.18` vs `V1 74.96`，`-4.78`），且学习型匹配在相邻同材质建筑外立面上比慢 10 倍的穷举 SIFT 更易别名混淆。下游 `gsplat 1.5.3`（15k iters、BA+去畸变+`fixed_bg`+`cap300k`、中位测试视角，non-SOTA）在 3 个未知 ETH3D 场景均值达 **`18.76 dB` / SSIM `0.686` / LPIPS `0.345`**（`kicker 20.25 dB`、`courtyard 18.91 dB`、`delivery_area 17.13 dB`），`heritage_wall` 达 **`21.99 dB / LPIPS 0.190`**。可交互前后对比滑块见[在线展示页](https://fanwu-long.github.io/spatial-imc/#rendering)。

### I. 预注册外部验证（`E24` · 5 个从未使用的多场景集合 · 16 独立场景 · 464 图 · 11 基线 · `rejected`）

在评测前由独立不可变提交 `73592b5`（[`experiments/E24.json`](experiments/E24.json)，提交后零修改）冻结全部超参（剪枝 `0.45`、Router `0.40/200`、fold 9 常数、BA 崩溃 3 统计量），并在 5 个本项目从未涉足的公开多场景集合上一次性评测（覆盖 **Tanks & Temples**、**Deep Blending**、**Mip-NeRF 360** 与 **未用 ETH3D 激光 GT**；`60/60` 真实跨场景 OOD 干扰、`0%` 泄露、`0` 字节 EXIF、零重调；原始输出见 [`e24_external_validation.json`](benchmarks/routing_study/e24_external_validation.json)）：

| 未知外部集合（`N`） | 纯度 / OOD 拒识 | `V0` SIFT | `V1` 未剪枝 | `V2` Clean / FG | `V5` Router | `GLOMAP`（清 / 切） | `V4` 切分+DA3 | **`Pi3` 整包 → 切分** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `e24_tnt_vehicles_outdoor` (96) | `1.00 / 12 of 12` | `51.49` | `81.89` | `80.95` | `80.95` | `25.51 / 18.70` | `90.71` | `35.19 →` **`99.33`** |
| `e24_deepblending_mip360_indoor` (96) | `1.00 / 12 of 12` | `19.05` | `33.33` | `31.46` | `31.46` | `33.33 / 6.34` | `36.51` | `0.00* →` **`47.72`** |
| `e24_mip360_tabletop_interior` (96) | `1.00 / 12 of 12` | `96.01` | **`100.00`** | **`100.00`** | **`100.00`** | `33.33 / 0.00` | `96.19` | `36.66 → 99.33` |
| `e24_mip360_botanical_foliage` (92) | `1.00 / 12 of 12` | `62.20` | **`90.10`** | `82.25` | `71.39` | `25.00 / 24.27` | `66.67` | `29.96 → 71.70` |
| `e24_eth3d_unused_laser_gt` (84) | `1.00 / 12 of 12` | `70.10` | **`89.96`** | `87.00` | `87.00` | `23.92 / 0.00` | `64.52` | `30.25 → 87.75` |
| **5 集宏平均（464 图）** | **`1.00 / 60/60`** | `59.77` | `79.06` | `76.33` | `74.16` | `28.22 / 9.86` | `70.92` | `26.41 →` **`81.16`** |

- <sup>*</sup>`Pi3_unpartitioned` 在 96 图 `e24_deepblending_mip360_indoor` 触发 CUDA OOM（`12 GB` 显存，如实计 `0.00`；其余 4 集非 OOM 均值 `33.02 → 89.53`，`+56.51`）。
- **预注册判定（`rejected`，6/7 门禁通过）**：`V5 Fold-Guarded + Collapse`（`76.33`，`0/5` 折叠误报、`0/5` 崩溃误报）优于 `V0 SIFT`（`+16.56`，`5/0`，精确符号检验 `p=0.0625`）与 `GLOMAP`，且图切分将 $\pi^3$ 提升 **`+54.75`**（`5/0`，`p=0.0625`，并以 `+10.24` 全面胜过切分版 DA3 `70.92`，`5/0`，`p=0.0625`）；**但在 1/7 门禁上失败：落后于 `V1 未剪枝 BA`（`79.06`，`-2.72`，`0/4/1`，`p=0.125`）**，原因仍是 IMC25 剪枝器（`τ=0.45`）在干净 360° 拍摄上过剪。

---

## 四、怎么用？（可直接套用于你自己的照片）

### 1. 零数据验证与本地看板（纯 CPU，20 秒）
```bash
git clone https://github.com/Fanwu-long/spatial-imc && cd spatial-imc
pip install -e ".[web]"
python scripts/run_ci.py       # 120 个测试函数；[web,distributed] 收集 117 个、跳过 17 个；[all] 120/120 + 24/24 Spec Gate + audit_claims + 链接核验
python scripts/run_smoke.py    # 合成端到端冒烟（内参反算、反投影、PLY、Sim(3)、队列）
spatial-imc serve --host 127.0.0.1 --port 8080
```
> **Windows PowerShell 5.1 提示**：把 `&&` 换成 `;`（例如 `git clone https://github.com/Fanwu-long/spatial-imc; cd spatial-imc`）。

### 2. 跑你自己的无序照片文件夹（GPU，无需任何标注）
```bash
pip install -e ".[all]"
# 必须加 --no-deps：Depth-Anything-3 锁定了 numpy<2、xformers、open3d、moviepy==1.0.3 与 requires-python<=3.13。
# Python 3.14 下如 pip 拦截版本限制，可附加 --ignore-requires-python。
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
# 补装 --no-deps 跳过的 DA3 运行时依赖（若环境尚未安装）：
pip install einops safetensors torchvision

spatial-imc reconstruct /path/to/your_photos --method routed_hybrid --fold-guard --out-dir out_3d

# 导出与原图分辨率严格对齐的 3DGS / Nerfstudio 工作空间（PowerShell 换行符用反引号 `）
python scripts/export_to_3dgs.py \
  --cluster-dir out_3d/clusters/cluster_0 \
  --images-dir /path/to/your_photos \
  --out-dir gs_workspace
```
> **离线 / 本地源码**：可跳过 `git+https` 安装，直接设置 `DA3_SRC_PATH=/path/to/depth-anything-3/src`（缓存好 `DA3-BASE` 后可加 `HF_HOME` 与 `HF_HUB_OFFLINE=1`）。

### 3. 生产服务与水平扩展
| 部署形态 | 启动命令 | 架构 |
|---|---|---|
| **CPU 看板** | `SPATIAL_IMC_API_KEY=<key> docker compose up -d spatial-imc-dashboard` | 非 root 容器，浏览 API、3D Studio 与评测 |
| **单机 GPU** | `SPATIAL_IMC_API_KEY=<key> docker compose --profile full up -d` | SQLite WAL + 共享 `gpu_lock` + API Key / 限流 / `/api/metrics` |
| **多机分布式** | `SPATIAL_IMC_API_KEY=<key> MINIO_ROOT_USER=<u> MINIO_ROOT_PASSWORD=<p> docker compose --profile distributed up -d` | 无状态 API + `RedisJobQueue`（租约/重试/DLQ/幂等）+ `MinIO/S3` + `spatial-imc-gpu-worker` 服务 |

`docker-compose.yml` 要求即使纯 CPU 看板也必须设置 `SPATIAL_IMC_API_KEY`（PowerShell：`$env:SPATIAL_IMC_API_KEY="<key>"; docker compose ...`）。本机未安装 Docker，上述 Compose 配置仅做静态核验。

---

## 五、可泛用性指南（迁移到新场景怎么调参）

推理阶段**无需任何 GT 标签**，可直接用于手机混拍、无人机航拍、室内漫游、文物扫描等无序图像集：

| 参数（`spatial-imc reconstruct`） | 默认值 | 何时调整 |
|---|---|---|
| `--fold-guard` | `False` | 启用 `spatial_imc.diagnostics.fold` 180° 折叠检测修复 + 无 GT BA 统计量崩塌兜底 |
| `--edge-threshold` | `0.45` | 密集单地标被过剪枝时（如 `haiper`/`lizard_pond`）降至 `0.30–0.35` |
| `--max-cluster-size` | `64` | 12 GB+ 显存可升至 `128` 减少谱切分（对齐 E09）；`< 8 GB` 显存降至 `32–48` |
| `--process-res` | `504` | 快速预览或显存吃紧时降至 `378` |
| `--no-cgrsb` / `--no-ba` | 默认开启 | 传入 `--no-cgrsb` 关闭纯度切分，或 `--no-ba` 跳过 COLMAP BA 走快速检索+DA3 |
| **BA 确定性 / 簇路由阈值** | `t=1` / `0.40, 200` | 单线程 BA 为固定默认；簇级路由阈值 `(0.40, 200)` 在 Python `RoutingPolicy` 中配置 |

**最擅长场景**：多地标混杂集、纹理丰富的室内外环拍、含离群废片的采集包、弱纹理救活（`stairs`）。**需谨慎场景**：弱几何重复植被（`amy_gardens`、`lizard_pond`）及横竖混拍+强光照变化的网络照片集（`baalshamin`）。

---

## 六、可复现性与仓库导航

完整版本锁定、Windows MSVC `gsplat` 编译兼容说明、离线 HuggingFace 环境变量、干净虚拟环境实测记录及“脚本 → 产物 → 校验台账”映射表，详见 **[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)**。另见 [`CHANGELOG.md`](CHANGELOG.md)、[`docs/THROUGHPUT.md`](docs/THROUGHPUT.md) 与 [`docs/CASE_STUDY_church.md`](docs/CASE_STUDY_church.md)。

```text
spatial-imc/
├── spatial_imc/            # 核心库（图 ML、切分、CGRSB、DA3、Sim(3)、队列、FastAPI）
├── models/                 # 出厂单调 5 维 LODO 边剪枝器 (edge_pruner_lodo.json)
├── experiments/            # 24 个内容校验 Spec Gate JSON 台账 (E01–E24；E23/E24 为独立预注册)
├── benchmarks/             # 可复现原始 JSON 结果 (E09, E10, E08b, E11–E24)
├── scripts/                # 评测、未知 OOD (E21)、预注册折叠/崩塌守卫 (E23)、折叠检测/修复、3DGS、制图、页面生成、audit_claims、CI 与冒烟脚本
├── tests/                  # 120 个测试函数；[web,distributed] 收集 117 个、跳过 17 个；[all] 120/120
├── CHANGELOG.md            # 版本变更日志（至 v4.6.0）
├── .zenodo.json            # Zenodo 元数据配置（v4.6.0；未接入 Zenodo 自动归档前不生成 DOI）
├── docs/
│   ├── index.html          # 白底学术展示页 (GitHub Pages)
│   ├── THROUGHPUT.md       # E09 逐集耗时、s/img 与峰值 VRAM 汇总
│   ├── CASE_STUDY_church.md# church 簇 0 唯一分歧的精确整数分解报告
│   ├── report/             # 8 页 CVPR 风格单主张 LaTeX 技术报告源码、自动生成的宏/表格/矢量图与 PDF
│   ├── media/              # 3 段 12s 慢速并排分屏 gsplat 对比 MP4 (共 8.0 MB)
│   └── adr/                # 架构决策记录 (0001–0003)
├── REPRODUCIBILITY.md      # 完整复现手册与产物溯源表
└── THIRD_PARTY_NOTICES.md  # 第三方模型商用许可核查清单
```

---

## 七、引用与许可

```bibtex
@techreport{long2026spatialimc,
  title  = {When to Trust Bundle Adjustment? Topology-Aware Routing Between
            Incremental SfM and Feed-Forward 3D Foundation Models},
  author = {Long, Fanwu},
  year   = {2026},
  version = {4.6.0},
  url    = {https://github.com/Fanwu-long/spatial-imc}
}
```

源码采用 **MIT License**（[`LICENSE`](LICENSE)）；第三方模型权重（`DA3-SMALL/BASE`、`DINOv2`、`ALIKED`、`LightGlue`）遵守各自协议，详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
