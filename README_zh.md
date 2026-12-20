<div align="center">

# Spatial-IMC

**面向无序多场景照片集的工业级三维重建 & 3DGS 数据接入引擎**

融合 **Depth Anything 3 (ICLR 2026)** · **单调非负 LODO Two-Pass Clean BA** · **CGRSB 置信度谱二分** · **RANSAC Sim(3) 子图融合** · **FastAPI / Redis / S3 生产服务**

[English](README.md) | **简体中文** | [**白底学术展示页**](https://fanwu-long.github.io/spatial-imc/) | [**技术报告 (PDF)**](docs/report/spatial_imc_report.pdf) | [工程架构文档](docs/ENGINEERING_DESIGN.md)

![Version](https://img.shields.io/badge/version-v3.9-0ea5e9)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-10%2F10%20valid%20%7C%20E07%E2%80%93E09%20sha256-10b981)
![License](https://img.shields.io/badge/license-MIT-64748b)

<br/>

> **v3.9 重磅更新 —《何时该信任光束法平差？》**：已完成全量 **13 数据集（1,945 张图，75 个簇）** 双候选可控路由研究（`E09`）、**3 组真实多场景官方 `gsplat 1.5.3` 慢速 12s 并排分屏 3DGS 对比**（`E08b`）与编译好的 **5 页 LaTeX 技术报告**：**Naive DA3 `4.78` → Partition+DA3 `23.06`（`4.82×`），SIFT `51.55`，Unpruned BA `57.94`，Clean BA `59.41`，Router `58.47` vs Oracle `58.84`（74/75 簇一致 = `98.7%`，均值遗憾 `0.37`）。** 查看 [技术报告 PDF](docs/report/spatial_imc_report.pdf) 或访问 [在线展示页](https://fanwu-long.github.io/spatial-imc/)。

<br/>

![Spatial-IMC v3.8.0 系统全景流程与四大商业应用场景](docs/assets/v38_system_blueprint.png)

</div>

---

## 一、这个项目拿来做什么？（What & Why）

在真实业务中，手机、无人机或巡检机器人拍回来的往往不是“干净的单物体环拍”，而是**混杂了多个地点、相似干扰物、离群废片、弱纹理白墙和横竖屏混拍的无序照片文件夹**。现有两类主流方案会各自失效：

| 方案类型 | 典型代表 | 真实场景的致命痛点 | Spatial-IMC 实测表现 |
|---|---|---|---|
| **传统增量式 SfM** | `COLMAP SIFT` / `ALIKED + LightGlue` | 遇到白墙、重复阶梯等弱纹理室内直接崩塌（`stairs` 注册 `0/51`）；点云稀疏（仅几千点），无法直接用于三维展示或建模 | 纹理场景走 **Path A** 保留 `0.30°` BA 精度并稠密升维至百万级点；弱纹理自动走 **Path B** 救活 |
| **前馈 3D 大模型** | 原生 `Depth Anything 3` / `VGGT` | 默认所有输入图属于同一个场景；混杂多地标时跨场景注意力互相污染（`ETs` 跌至 **`0.00`**），大图集显存飙升 | 先用图切分 + Two-Pass Clean BA 净化分簇，再按需触发 CGRSB 与 Sim(3) 子图融合 |

**一句话定位**：丢给 `spatial-imc` 一堆无序混拍照片，它自动**拆出纯净子场景、踢掉离群废片、标出弱连通补拍点**，并直接交付：
- **带真实表面法线的二进制彩色点云**（`model.ply`，可直接拖入 MeshLab / CloudCompare / Blender）
- **原图分辨率严格对齐的 3DGS / Nerfstudio 训练包**（`transforms.json` + `sparse_txt/` + `cameras.json`）
- **超大单场景 Sim(3) 全局融合点云**（`fused_global.ply`）与一键打包的 **`bundle.zip`**

---

## 二、核心创新点在哪里？（Verified Innovations）

本项目不堆空洞术语，每一项改进都有源码实现、单元测试与 RTX 5070 Ti 实测消融支撑：

1. **单调非负 5 维几何 + 拓扑 LODO 边剪枝器（`models/edge_pruner_lodo.json`）**：
   修复了无约束逻辑回归在共线特征上的符号反转（`log_inliers: -3.19 → +0.95`、`jaccard: -0.19 → +0.10`），**实际生效 5 维且权重全部 $\ge 0$**：`log_inliers`、`inlier_ratio`、`deg_min_norm`、`deg_max_norm`、`common_neighbors_jaccard`；其余 9 维显式置零并在 `predict_proba` 内设**活跃特征全零 Fail-Fast 契约守卫**。**三分类 13 折留一法**（剔除 `285` 条 `unknown/outlier` 边，`1.43%`）：**`macro-ds ROC = 0.8713`**（10 集）、**`pooled ROC = 0.9447 [0.9405, 0.9490]`**、**`macro-ds ROC (≥30 真负样本, n=3) = 0.6073`**（`fbk_vineyard 0.7200`、`haiper 0.5885`、`stairs 0.5134`）。*边界说明：`haiper` 剪枝实测确定性回退 `-3.08`（删 163 边），`lizard_pond` 仍为负收益（`61.77 → 43.77`）。*
2. **Two-Pass Clean BA + 多 BA 子模型完整保留（`orchestrator.py` / `hybrid_pipeline.py`）**：
   在 COLMAP 增量建图**之前**先净化 `two_view_geometries`（`theater+church` 单场景暴涨 **`+8.82` IMC25** 至 `63.75`）；当干扰边把两个物体并进同一连通分量时，自动保留并独立路由**所有有效 BA 子模型**（修复 `ETs` 丢失第二个玩偶簇的问题）。
3. **CGRSB 置信度谱二分 — *Path B / 无位姿兜底纯度切分器*（`cgrsb.py`）**：
   **定位说明**：在默认 `routed_hybrid` 模式下，`ETs / haiper / theater+church` 均满足 BA 覆盖 ≥40% 并直通 Path A，因此 **`47.48` 头条分并非由 CGRSB 贡献**；CGRSB 仅在 BA 失效（Path B）或纯无位姿 `graph_da3` 模式下按需启用，并配 **NCut 预过滤（`max_ncut_to_probe=0.85`）** 避免浪费 GPU 前向。*受控消融验证*（[`cgrsb_and_sim3_ablation.json`](benchmarks/foundation_4gen/cgrsb_and_sim3_ablation.json)，纯无位姿 `DA3-BASE 504px` 关闭 Path A）：`ETs` 无 CGRSB **`3.68`（`RRA@5=43.2%`, `6.20°`, `conf=1.13`）** → 启用 CGRSB **`14.13`（`RRA@5=100%`, `1.35°`, `w_conf=3.22`, `2.85×`）**。
4. **混长宽比批处理 center-crop 内参精确反算（`ply_exporter.py` / `da3_reconstructor.py`）**：
   严格对照 DA3 `InputProcessor` 前向预处理逻辑（缩放 + 14px 对齐 + 批内最小 `(min_w, min_h)` 中心裁切），将预测内参无损反算回**源图真实分辨率**。消除此前混拍横竖图时 33% 的焦距拉伸误差（实测 `resolution_mismatches=0`，`theater+church` `2/2` 簇自动补偿）。
5. **深度梯度真实表面法线 + 单遍 `float32` 极速反投影**：
   用相机空间深度有限差分叉乘 $\partial P/\partial v \times \partial P/\partial u$（边缘跳变安全回退至视线方向）替代近似视线法线，并消除对 400 万+ 像素做 `float64` 全量反投影的 CPU 瓶颈（`ETs` 10 图热态端到端仅 **`1.195s`**，峰值显存 `1.77 GB`）。
6. **RANSAC Umeyama Sim(3) 重叠子图融合（*独立大图能力演示，未计入 4 场景 IMC25 评分*）+ 可水平扩展架构**：
   超大单场景带 halo 边界重叠谱分块并经 RANSAC Sim(3) 自动剔除噪声重叠视角后融合位姿与点云（`theater+church` 2×28 图 / **12 张重叠视图**：`inliers=8/12`、`scale=0.6472`、`rmse=0.1025`、`merged_cams=44`；2×24 图 / 6 重叠视图：`inliers=4/6`、`rmse=0.0202`、`fused_pts=100,000`）。服务层同时支持**单机 SQLite WAL + 共享 `gpu_lock`** 与 **多机 `Redis + S3/MinIO + spatial-imc worker` 水平扩展**。

![Spatial-IMC v3.8.0 端到端实测对比与单调剪枝器审计图](docs/assets/v38_breakthrough_dashboard.png)

---

## 三、完整工作流程是怎么做的？（How It Works）

```mermaid
flowchart LR
    IN["无序混拍照片<br/>(多地标 + 离群 + 弱纹理 + 横竖混拍)"] --> S1["1. DINOv2 检索<br/>+ ALIKED/LightGlue 几何验证"]
    S1 --> S2["2. 单调非负 LODO 剪枝<br/>+ Two-Pass Clean BA"]
    S2 --> S3["3. 迭代 Tarjan 弱桥切割<br/>+ 重叠谱分块 (max=64)"]
    S3 --> R{"拓扑路由 (按子模型)<br/>覆盖率≥40% 且稀疏点≥200?"}
    R -- "是 (Path A)" --> PA["保留全部有效 BA 子模型<br/>位姿条件注入 DA3 稠密升维"]
    R -- "否 (Path B)" --> PB["CGRSB (NCut 预过滤 + 置信度闭环)<br/>+ 无位姿 DA3 救活"]
    PA --> FUSE["4. RANSAC Sim(3) 融合<br/>+ 真实表面法线 + 裁切内参反算"]
    PB --> FUSE
    FUSE --> OUT["交付资产<br/>Binary .PLY · transforms.json<br/>sparse_txt/ · fused_global.ply · QA 雷达"]
```

### 720p 实测对比视频与动态效果（点击卡片直达在线 3D 展示台）

<table>
  <tr>
    <td width="33%" align="center">
      <a href="https://fanwu-long.github.io/spatial-imc/#videos">
        <img src="docs/assets/video_card_ets.png" alt="播放 ETs 3D 对比视频" width="100%"/>
      </a>
      <sub><b>ETs（22图）</b> · 原生 <code>0.00</code> → 双簇 <code>10+9 / 0.30°</code></sub>
    </td>
    <td width="33%" align="center">
      <a href="https://fanwu-long.github.io/spatial-imc/#videos">
        <img src="docs/assets/video_card_stairs.png" alt="播放 stairs 救活对比视频" width="100%"/>
      </a>
      <sub><b>stairs（51图）</b> · SfM <code>0.00</code> → <code>10.89 / 477万原始点</code></sub>
    </td>
    <td width="33%" align="center">
      <a href="https://fanwu-long.github.io/spatial-imc/#videos">
        <img src="docs/assets/video_card_church.png" alt="播放 church+theater 对比视频" width="100%"/>
      </a>
      <sub><b>church+theater（76图）</b> · Clean BA <code>54.92 → 63.75 (+8.82)</code></sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/ets_3d_turntable.gif" width="49%" alt="ETs 3D 旋转对比"/>
  <img src="docs/assets/stairs_3d_rescue.gif" width="49%" alt="stairs 弱纹理救活对比"/>
</p>

### 真实混拍图集 → `spatial-imc` → 真实 3DGS 管线冒烟验证（实验 [`E08`](experiments/E08_real_3dgs_end_to_end_closure.json) · `decision: hold`）

将 `imc2023_haiper` 的 54 张无序混拍图（`bike` 15 + `chairs` 16 + `fountain` 23）直接丢入系统，`spatial-imc v3.8.0` 自动分离出 **`cluster_1`（`23/23` 张纯 `fountain`，纯度 `1.00`，`1440×1920` 原图内参零失真）**，再用零编译纯 PyTorch CUDA 3DGS 训练器（[`scripts/train_3dgs_pytorch.py`](scripts/train_3dgs_pytorch.py)，有限差分 `gradcheck` 已固化于 [`tests/test_3dgs_renderer_autograd.py`](tests/test_3dgs_renderer_autograd.py)）验证端到端闭环：

![真实混拍到 3DGS 端到端闭环对比](docs/assets/real_3dgs_fountain_compare.png)

<p align="center">
  <img src="docs/assets/fountain_3dgs_flythrough.gif" width="240" alt="fountain 真实 3DGS 环绕渲染"/>
  <br/>
  <sub><b>48 帧 SLERP 真实相机环平滑环绕渲染</b>（<code>14,000</code> 各向异性高斯 · <a href="docs/media/demo_fountain_3dgs.mp4">H.264 MP4</a>）</sub>
</p>

| 管线（`176×240` 评估 · `14k` 高斯） | 迭代数 | 最终 Loss | 初始 → 最终 `fountain` PSNR | 初始 → 最终 `fountain` SSIM |
|---|---:|---:|---:|---:|
| **未分区混拍 54 图 → DA3 → 3DGS** | `180` | `0.0832` | `11.67 → 11.32 dB` *(fountain-3)* | `0.1958 → 0.1967` *(all-9: `12.39 dB / 0.1998`)* |
| **Spatial-IMC 自动隔离 → 3DGS（`E08`）** | `220` | **`0.0425`** | **`13.42 → 13.46 dB`** | **`0.2721 → 0.3930`** *(train SSIM `0.247 → 0.511`)* |

> **为何诚实标为 `decision: hold`**：`E08` 已验证端到端打通并捕获了 3D `voxel` 掏空前景雕像的真实坑（改像素空间 `random` 采样后单视角命中数 `16,868 → 44,437`，`2.63×`）；但由于两边迭代数（`220 vs 180`）与每视角高斯预算不等，正式画质对比结论暂缓，待等迭代 + 官方 `gsplat` 基线重跑后转正。

---

## 四、实测量化结果（RTX 5070 Ti · 官方 IMC25 评测脚本）

### 1. 统一单入口端到端 4 场景基准（实验 [`E07`](experiments/E07_v38_monotone_clean_ba_and_crop.json) · `DA3-BASE 504px`）

| 数据集 | 图片数 | 未剪枝 BA | Clean BA（单调 5 维） | **`v3.8.0` 路由混合** | 相对未剪枝 Δ | `RRA@5°` | 旋转中位误差 | 原始稠密点数 | **端到端耗时（DA3 前向）** | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ETs` | 22 | `59.46` | `57.53` | **`57.53`**（`10+9` 双簇） | **`-1.93`** | `100.0%` | `0.30°` | `1,872,321` | `16.9s` (`2.27s`) | `2.19 GB` |
| `stairs` | 51 | `0.00` | `1.10` | **`10.89`**（自动 Path B） | **`+10.89`** | `19.49%` | `12.15°` | `4,772,833` | `21.6s` (`2.56s`) | `3.89 GB` |
| `imc2023_haiper` | 54 | `60.82` | `57.74` | **`57.74`** | **`-3.08`** | `88.28%` | `0.30°` | `6,169,438` | `36.7s` (`3.74s`) | `3.12 GB` |
| `imc2023_theather_imc2024_church` | 76 | `54.92` | **`63.75`** | **`63.75`**（`crop_fix=2/2`） | **`+8.82`** | `52.00%` | `2.09°` | `7,005,161` | `157.2s` (`3.68s`) | `3.30 GB` |
| **4 场景宏平均** | **203** | **`43.80`** | **`45.03`** | **`47.48`** | **`+3.68`** | — | — | **`19,819,753`** | **`232.4s` (`12.25s`)** | **`≤3.89 GB`** |

> **实测 COLMAP BA 方差审计**（[`scripts/measure_ba_variance.py`](scripts/measure_ba_variance.py) → [`ba_variance_audit.json`](benchmarks/foundation_4gen/ba_variance_audit.json)，`n=5` 次重复）：
> - **`ETs`**（未剪枝 `59.46`，删 1 边）：`num_threads=8` 为 **`60.57 ± 1.66`**（范围 `[59.46, 63.16]`，确实存在非确定方差）；**`num_threads=1`** 为 **`63.16 ± 0.00`**（零方差完全复现）。
> - **`imc2023_haiper`**（未剪枝 `60.82`，删 163 边）：`t=1` 与 `t=8` 均为 **`57.74 ± 0.00`**（确定性 `-3.08` 过剪枝回退，非噪声）。
> - **默认已切换**：`run_pruned_sfm_from_db` 默认 `num_threads=1` 作为确定性基准口径；更多架构权衡见 [`docs/adr/`](docs/adr/0001-sqlite-wal-and-lease-queue.md)。

> **增益诚实分解（为什么不是“处处提分”？）**：
> - 由于 IMC25 仅评估位姿，Path A 的位姿条件 DA3 直接复用 BA 位姿，因此 **`DA3` 仅在 `stairs` 上改变 IMC25 分数**（贡献 `+10.89` 单场景 / `+2.72` 宏平均）；另外 3 场景的 DA3 作用是**稠密几何升维与真实表面法线 `.PLY` / 3DGS 导出**。
> - **Two-Pass Clean BA** 在 `theater+church` 上 **`+8.82`**，但在 `ETs`（`-1.93`）和 `haiper`（`-3.08`）上为**负收益**（另一次独立 BA 复现中 `ETs` 得 `64.94`，反映 COLMAP 多线程初始化方差）。宏平均净增 `+3.68` 由 `theater+church (+2.21)` + `stairs (+2.72)` 抵消 `ETs/haiper (-1.25)` 得到。
> - **`stairs` 统一口径**：以 `E07 v3.8.0` 的 **`10.89`** 为唯一主口径（历史上 `E04` 独立无位姿 `graph_partitioned_da3 504px` 为 `13.46`、`E06 392px` 为 `9.09`，均系旧/并行路径）。
> - **端到端耗时**：主耗时在 CPU 端 COLMAP BA（如 `theater+church` 含 BA 总计 `157.2s`），DA3 GPU 前向仅占 **`12.25s`**。

<details>
<summary>展开查看：全量 13 数据集（1,945 张真实照片）· 新旧剪枝器对照与可复现入口</summary>

<br/>

**可复现入口**：[`scripts/run_13scene_monotone_lodo.py`](scripts/run_13scene_monotone_lodo.py) → [`monotone_13scenes_summary.json`](benchmarks/cluster_13scenes/monotone_13scenes_summary.json)（三分类标签剔除 `285` 条 `unknown/outlier` 边 [`1.43%`]：**`macro-ds ROC = 0.8713`**、**`pooled ROC = 0.9447 [0.9405, 0.9490]`**、**`macro-ds ROC (≥30 真负样本, n=3) = 0.6073`**、`Rec@FPR20% = 0.9199`；`dioscuri 0.9789`、`lizard_pond 0.9256`、`heritage 0.9885`、`fbk_vineyard 0.7200`、`haiper 0.5885`、`stairs 0.5134`）。

**单调 5 维剪枝器真实 COLMAP BA 复测（4 个关键集）**：
- `ETs`：`59.46 → 64.94 (+5.48)`（注：见 `E07` 同参数另一运行为 `57.53`，反映多线程 BA 方差）
- `fbk_vineyard`：`39.99 → 54.91 (+14.92)`
- `imc2023_theather_imc2024_church`：`54.92 → 63.75 (+8.82)`
- `imc2024_lizard_pond`：`61.77 → 43.77 (-18.00)`（比旧版无约束 `39.63` 高 `+4.14`，但仍显著低于未剪枝）

![全量 13 数据集 IMC25 实测与历史 LODO 边剪枝审计](docs/assets/cluster_13scenes_lodo.png)

*下方全表保留 **`E05` 历史快照**（旧版无约束剪枝器 `ROC 0.8392`，`stairs 13.46` 为 `E04` 独立路径）：*

| 数据集 | 图片数 | COLMAP SIFT | DINOv2 + ALIKED + LG | + 旧版 LODO | 注册视图（ALG） | 加速比 |
|---|---:|---:|---:|---:|---:|---:|
| `ETs` | 22 | `64.94` | `59.46`（门控 `70.00`） | `57.53` | `19 / 22` | `0.6×` |
| `stairs` | 51 | `0.00` | `0.00` → `13.46` *(E04)* | `1.10` | `40 / 51` | `5.0×` |
| `imc2023_haiper` | 54 | `58.30` | **`60.82`** | `60.21` | `54 / 54` | `1.9×` |
| `imc2023_theather_imc2024_church` | 76 | `44.44` | `54.92` | **`63.41`** | `74 / 76` | `1.0×` |
| `imc2024_dioscuri_baalshamin` | 138 | `68.49` | **`76.04`** | `72.00` | `129 / 138` | `3.1×` |
| `fbk_vineyard` | 163 | `0.64` | `39.99` | **`57.22`** | `160 / 163` | `1.5×` |
| `pt_piazzasanmarco_grandplace` | 168 | `80.99` | **`84.18`** | `83.97` | `167 / 168` | `3.9×` |
| `amy_gardens` | 200 | `8.74` | **`23.12`** | `19.68` | `143 / 200` | `6.8×` |
| `pt_stpeters_stpauls` | 200 | `84.52` | **`88.90`** | `88.83` | `200 / 200` | `2.6×` |
| `imc2023_heritage` | 209 | `76.44` | `54.64` | `54.64` | `121 / 209` | `4.1×` |
| `imc2024_lizard_pond` | 214 | `14.65` | **`61.77`** | `39.63` | `154 / 214` | **`10.9×`** |
| `pt_brandenburg_british_buckingham` | 225 | `80.50` | `86.54` | **`86.84`** | `224 / 225` | `6.8×` |
| `pt_sacrecoeur_trevi_tajmahal` | 225 | `87.43` | **`91.05`** | **`91.05`** | `225 / 225` | `5.4×` |
| **13 场景宏平均** | **1,945** | **`51.55`**（`4.18h`） | **`60.11`** | `59.70` | — | **`4.2×`** |

![CGRSB 置信度跃升实测](docs/assets/cgrsb_visual_proof.png)
![RTX 5070 Ti 延迟与显存扩展](docs/assets/system_profile_scaling.png)

</details>

---

## 五、可以怎么应用？怎么落地部署？（Applications & Deployment）

### 四大典型商业与工程场景

1. **3DGS / Nerfstudio 上游清洗与数据接入引擎**
   上传混拍素材 → 自动分簇剔除废片 → 精确反算原图内参 → 一键运行 [`scripts/export_to_3dgs.py`](scripts/export_to_3dgs.py) 生成无畸变、尺寸严格对齐的训练目录，直接启动 `ns-train splatfacto` / `gsplat`。
2. **外业采集质检雷达（Capture-and-Verify QA）**
   `compute_capture_qa` 自动扫描存活匹配图中的**单边弱桥、度数 ≤2 脆弱视角与孤立废片**，通过 FastAPI 和 3D Studio 输出 0–100% 覆盖分与可执行的补拍建议，在离开现场前消除空洞与漂移隐患。
3. **室内装修 / 工地巡检 / 仓储弱纹理三维重建**
   白墙、走廊、重复阶梯不再卡死在 COLMAP `0` 注册；自动切换 Path B 用 `DA3-BASE` 恢复稠密三维结构，单张 12 GB 消费级显卡即可在数秒内完成推理。
4. **文旅遗产 / 无人机多区域批量建图**
   混杂多地标的航拍照片集自动拆簇独立建图；超大单区域自动启用重叠谱分块与 **RANSAC Sim(3)** 融合回统一坐标系并导出 `fused_global.ply`。

### 30 秒快速上手

```bash
# 1. 轻量看板、API 与本地 CI 验证（纯 CPU，15 秒完成）
pip install -e ".[web]"
python scripts/run_ci.py                    # 全量 86 项测试 + 8/8 Spec Gate + 链接核验
spatial-imc serve --host 127.0.0.1 --port 8080

# 2. 完整 GPU 视觉与 Depth Anything 3 重建栈
pip install -e ".[all]"
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
spatial-imc reconstruct <scene_dir> --method routed_hybrid --out-dir out_3d

# 3. 3DGS / Nerfstudio 一键桥接（自动校验/回算原图分辨率与防 Zip-Slip）
python scripts/export_to_3dgs.py --cluster-dir out_3d/clusters/cluster_0 --images-dir <scene_dir> --out-dir gs_workspace
ns-train splatfacto --data gs_workspace
```

### 单机与多机水平扩展部署

| 部署形态 | 启动命令 | 适用规模与特性 |
|---|---|---|
| **单机轻量看板（CPU）** | `docker compose up -d spatial-imc-dashboard` | 演示、评测浏览、历史 3D 点云与诊断看板（非 root 容器） |
| **单机 GPU 全栈** | `docker compose --profile full up -d` | 中小团队；SQLite WAL + 共享 `gpu_lock` + 鉴权/限流/Prometheus `/api/metrics` |
| **多机水平扩展** | `docker compose --profile distributed up -d` | 生产高并发；无状态 API 多副本 + `RedisJobQueue`（重试/DLQ）+ `MinIO/S3` + `spatial-imc worker` |

### 生产 API 概览（已加固）

| 端点 | 功能 | 安全与稳定性 |
|---|---|---|
| `POST /api/reconstruct` | 提交 3–50 张照片异步重建 | 分块流式限额、40 MP 解压炸弹拦截、API Key、IP 限流 |
| `POST /api/match/live` | 实时双图特征匹配预览 | 共享 `gpu_lock` 防并发 CUDA OOM（忙时返回 `503`） |
| `GET /api/jobs/{id}` / `DELETE /api/jobs/{id}` | 查询状态、Capture QA、取消/清理 | 支持 SQLite WAL 与 Redis 双后端，返回预签名 URL |
| `GET /api/jobs/{id}/fused.ply` / `bundle.zip` | 下载 Sim(3) 融合全局点云或全簇包 | 含 `model.ply`（真实法线）、`transforms.json`、`sparse_txt/` |
| `GET /api/jobs/{id}/filename_map.json` | 原始文件名 ↔ 安全命名映射 | 无路径穿越风险的同时保留照片溯源 |
| `GET /api/metrics` | Prometheus 文本指标 | 队列深度、任务状态计数、`gpu_locked` |

---

## 六、开源协议与文档导航

- 本项目源码采用 [MIT License](LICENSE)；第三方模型（`DA3-SMALL/BASE`、`DINOv2`、`ALIKED`、`LightGlue`）商用合规核查清单见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
- 详细系统架构图与论文脉络见 [`docs/ENGINEERING_DESIGN.md`](docs/ENGINEERING_DESIGN.md)；实验治理规范见 [`WORKFLOW.md`](WORKFLOW.md)。
