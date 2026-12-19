# Spatial-IMC

[English](README.md) | **简体中文** | [**在线交互式 3D 与视频展示台（中文 / EN）**](https://fanwu-long.github.io/spatial-imc/)

面向无序多场景照片集的图切分三维重建工程，融合 **Depth Anything 3 (ICLR 2026)**、置信度引导谱二分算法（**CGRSB**）与传统 Bundle Adjustment，支持 FastAPI Web 服务与标准 `.ply` 点云 / `cameras.json` 位姿导出。

**这个工程解决什么问题？**  
输入一个混杂了多个地点、相似干扰物、离群废片和弱纹理室内的无序照片文件夹，`spatial-imc` 会自动拆出纯净子场景并重建出稠密彩色三维点云与精确相机轨迹，同时避免传统 SfM 在弱纹理场景崩塌、以及前馈三维大模型在混杂场景下把多个物体揉成一团的问题。

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-7%2F7%20verified-1f6feb)

![Spatial-IMC 多场景三维重建工程封面](docs/assets/imc_studio_cover.png)

### 高清 720p 对比演示视频（点击任意卡片直接在线播放）

<table>
  <tr>
    <td width="33%" align="center">
      <a href="https://fanwu-long.github.io/spatial-imc/#videos">
        <img src="docs/assets/video_card_ets.png" alt="播放 ETs 3D 对比视频" width="100%"/>
      </a>
      <sub><b>ETs（22图）</b> · 原生 <code>0.00</code> → <code>12万点 / 0.29°</code>（1.3s）</sub>
    </td>
    <td width="33%" align="center">
      <a href="https://fanwu-long.github.io/spatial-imc/#videos">
        <img src="docs/assets/video_card_stairs.png" alt="播放 stairs 救活对比视频" width="100%"/>
      </a>
      <sub><b>stairs（51图）</b> · SfM <code>0点</code> → <code>18万点</code>（3.5s）</sub>
    </td>
    <td width="33%" align="center">
      <a href="https://fanwu-long.github.io/spatial-imc/#videos">
        <img src="docs/assets/video_card_church.png" alt="播放 church+theater 对比视频" width="100%"/>
      </a>
      <sub><b>church+theater（76图）</b> · <code>29.4s → 4.6s</code>（快 6.3×）</sub>
    </td>
  </tr>
</table>

![Spatial-IMC 输入、现有方案痛点与系统输出总览](docs/assets/overview_input_output.png)

---

## 一眼看懂实际效果（RTX 5070 Ti · 504px GPU 实测）

### 1. 混杂多场景照片（`ETs`，22 张实拍 · 含两个相似玩偶与 3 张离群图）

把混杂照片直接送入 `Depth Anything 3 (ICLR 2026)`，模型把两个不同场景与 3 张离群图揉进同一簇，Sim(3) 对齐无法同时拟合两套坐标系导致 `IMC25 = 0.00`（尽管簇内 `RRA@5° = 51.9%`）。先做匹配图切分可使无位姿 `DA3` 升至 `20.69`（`RRA@5° = 100%`、`0.94°` 旋转误差、`1.4s`）；进一步采用 BA 位姿条件 `DA3` 稠密提升（`11.4s` BA + `1.3s` `DA3` 前向 = 端到端 `12.7s`），保留 `0.29°` 精度（`59.46` / 门控 LG `70.00`）并按每簇 `60,000` 顶点上限均匀随机导出稠密彩色 `.PLY`（两簇共 `120,000` 顶点）。

![ETs 3D 旋转对比：原生 DA3 崩塌 vs Spatial-IMC 混合重建](docs/assets/ets_3d_turntable.gif)

### 2. 弱纹理重复室内（`stairs`，51 张实拍 · 大面积白墙与重复楼梯）

传统特征点方案 `COLMAP SIFT`（`0/51` 张注册）与 `ALIKED + LightGlue`（`0.00` 分）全部失效。前馈 `DA3-BASE`（`504px`）恢复了三维楼梯结构：原生 `DA3` 已达 `12.62`（`4.8s`），图切分 `DA3` 进一步提升至 **`13.46`（较原生 `+0.84`，`3.5s`）**，并将**簇内**旋转中位误差从 `85.1°` 降至 **`7.23°`**（注：切分为 3 个子簇会使全局所有像对 `RRA@5°` 从 `13.5%` 变为 `10.6%`，因为跨簇像对无相对位姿定义）。

![stairs 3D 救活对比：传统 SfM 0 点失败 vs Spatial-IMC DA3 稠密楼梯](docs/assets/stairs_3d_rescue.gif)

### 3. 四类真实场景前后对比（`ETs`、`stairs`、`church+theater`、`vineyard / lizard_pond`）

![四类真实场景前后效果对比](docs/assets/real_examples_before_after.png)

> **在线视频与 3D 展示台：** 直接访问 **[fanwu-long.github.io/spatial-imc](https://fanwu-long.github.io/spatial-imc/)** 观看 3 组 720p 实测对比视频、鼠标拖拽旋转真实三维点云，并一键下载真实 `.PLY` 样本文件。

---

## 为什么现有方法会失败？我们做了哪些工程与算法改进？

1. **传统增量式 SfM（COLMAP SIFT / ALIKED+LightGlue）的局限**：在纹理丰富的室外地标上相机位姿精度高，但遇到白墙、重复阶梯等弱纹理室内场景时完全无法匹配（`stairs` 注册 `0/51`），且输出的稀疏点云只有几千个点，无法直接用于下游三维展示或建模。
2. **前馈三维大模型（Depth Anything 3）的局限**：虽然几秒就能出稠密点云，但默认所有输入图属于同一个场景。在真实无序混合照片中，跨场景全局注意力会互相污染（`ETs` 掉到 `0.00` 分），且 76 张混合图耗时飙升至 `29.4 秒`。
3. **Spatial-IMC 的三层解法**：
   - **匹配图清洗与桥边切断**（[`hybrid_pipeline.py`](spatial_imc/foundation/hybrid_pipeline.py)、[`edge_pruner.py`](spatial_imc/graph_ml/edge_pruner.py)）：先通过 `DINOv2` 检索 + `ALIKED/LightGlue` 几何验证建图，使用严格跨数据集留一法（LODO）边剪枝器与 Tarjan 弱桥切割，切断相似物体之间的错误跨场景连边。
   - **CGRSB 置信度引导谱二分**（[`cgrsb.py`](spatial_imc/foundation/cgrsb.py)）：用相对几何置信度验收判据（`conf_trigger=2.4`、`min_conf_gain_ratio=1.12`）替代依赖特定数据集的内点数阈值。在 `ETs` 上：`DA3-SMALL` 从 `1.495` 跃升至 `3.908`（`2.61×`），`DA3-BASE 504px` 从 `1.128` 跃升至加权 `4.78`（`5.61 / 3.85`，`4.23×`）。
   - **显式拓扑路由混合重建**（[`run_routed_hybrid_3d`](spatial_imc/foundation/hybrid_pipeline.py)、[`da3_reconstructor.py`](spatial_imc/foundation/da3_reconstructor.py)）：明确路由判据（注册率 `≥ 40%` 且稀疏点数 `≥ 200`）——纹理场景走 Path A（BA 精位姿经 `input_extrinsics` 注入 `DA3` 做稠密 `.PLY` 提升，保留 BA 位姿精度）；弱纹理崩塌场景走 Path B（无位姿 `DA3` 兜底）。

![CGRSB 在真实 ETs 数据上的图切分与置信度跃升验证](docs/assets/cgrsb_visual_proof.png)

![Spatial-IMC 系统整体架构图](docs/assets/architecture_v35_pipeline.png)

```mermaid
flowchart LR
    IN["无序混杂照片<br/>(多地标 + 离群图)"] --> S1["Stage 1: DINOv2 + ALIKED + LightGlue<br/>+ COLMAP 稀疏 BA"]
    S1 --> S2["Stage 2: 保底连通度 LODO 剪枝<br/>+ 迭代 Tarjan 弱桥切割 + 谱分块"]
    S2 --> R{"拓扑路由: BA 注册率≥40%<br/>且稀疏点≥200?"}
    R -- "是 (Path A)" --> PA["BA 位姿条件注入 DA3<br/>保留 0.29° 精度 + 稠密升维"]
    R -- "否 (Path B)" --> PB["CGRSB 置信度闭环 (c₀<2.4→谱二分<br/>→增益≥1.12×) + 无位姿 DA3 救活"]
    PA --> OUT["多场景资产交付<br/>Binary .PLY (+法线) · transforms.json<br/>COLMAP sparse_txt · bundle.zip"]
    PB --> OUT
```

*完整算法闭环图与 FastAPI GPU 串行服务架构图详见 [`docs/ENGINEERING_DESIGN.md`](docs/ENGINEERING_DESIGN.md)。*

---

## 实测量化结果

### 四代方案横向对比（RTX 5070 Ti · 504px GPU · 官方 IMC25 评测脚本）

| 方案代际 | 4 场景 IMC25 均分 | 场景聚类纯度 | `RRA@5°` | 簇内旋转中位误差 | 导出点数（每簇上限 60k） | 说明 |
|---|---:|---:|---:|---:|---:|---|
| Gen 1 (2016) · COLMAP SIFT（CPU） | `41.92`（`stairs = 0.00`） | `92.2%` | `48.3%` | — | `3,000`（稀疏） | 均耗时 `74.6s` |
| Gen 2 (2023) · DINOv2 + ALIKED + LightGlue | `43.80`（`stairs = 0.00`） | `78.4%` | `60.0%` | — | `5,029`（稀疏） | 均耗时 `71.5s` |
| Gen 3 (2026) · 原生 `DA3-BASE`（`504px`） | `9.12`（单混合簇） | `44.1%` | `28.3%` | `47.0°` | `60,000`（1 簇上限） | 仅 DA3 `10.2s` |
| **Gen 4a (2026) · 图切分无位姿 `DA3`** | **`26.33`（原生 `2.9×`）** | **`78.4%`** | **`57.0%`** | **`6.23°`（降 `7.5×`）** | 每簇上限 `60k`（共 `120k–180k`） | 仅 DA3 `3.4s` |
| **Gen 4 拓扑路由混合（BA+DA3 / DA3 兜底）** | **`47.17`（超 COLMAP `+5.25`）** | **`78.4%`** | **`57.0%`** | `0.29°–7.23°` | 每簇上限 `60k`（共 `120k–180k`） | 3 纹理场景保留 BA 位姿 + `stairs` 用 DA3 |

*口径说明：上表 504px 组合行（`47.17`）对应 Gen 2 BA 位姿与 Gen 4a `stairs`（`13.46`）的路由组合。为实现 100% 单入口端到端实测可复现，实验 **`E06`**（[`scripts/run_routed_hybrid_benchmark.py`](scripts/run_routed_hybrid_benchmark.py) → [`routed_hybrid_summary.json`](benchmarks/foundation_4gen/routed_hybrid_summary.json)）在 RTX 5070 Ti 上直接调用统一的 `run_routed_hybrid_3d`（含单子模型 BA 一致性门控 + CGRSB，`DA3-BASE 392px`），单命令端到端实测 **4 场景宏平均 `45.98`**（`ETs 59.46`、`haiper 60.82`、`theater+church 54.55`、`stairs 9.09` 全自动路由至 Path B，无人工拼接），**截断前真实原始反投影点数达 `12,069,921`（1,207 万点）**，4 场景总 DA3 GPU 前向仅耗时 **`6.01 秒`**（峰值显存 `≤ 2.18 GB`）。同时已补齐带法线的二进制 `.PLY` 导出（[`ets_hybrid_sample_binary.ply`](docs/data/ets_hybrid_sample_binary.ply)，`32.7 KB` vs ASCII `270 KB`）及保底连通度剪枝消融（[`lizard_pond_safe_pruner_ablation.json`](benchmarks/cluster_13scenes/lizard_pond_safe_pruner_ablation.json)，`lizard_pond` `+0.53` 分、`+9` 张注册图）。*

![四代方案实测柱状对比图](docs/assets/foundation_4gen_breakthrough.png)

### 全量 13 数据集多场景集群评测（1,945 张真实照片 · RTX 5070 Ti）

在全部 13 个 IMC25 多场景数据集（**1,945 张真实照片**、**19,986 条几何验证边**）上，**GPU 版 `DINOv2 + ALIKED + LightGlue`** 相比 **CPU 版 `COLMAP SIFT`** 将宏平均 IMC25 从 **`51.55` 提升至 `60.11`（`+8.56`）**，总耗时从 `4.18 小时` 缩短至 `1.00 小时`（**提速 `4.2×`**）；叠加 `DA3` 救活弱纹理 `stairs` 后达到 **`61.15`（`+9.60`）**。严格 13 折留一法（LODO，`p=0.50`）边剪枝器达到 `ROC-AUC = 0.8392`、`PR-AUC = 0.9885`，在 `fbk_vineyard`（`+17.23`）和 `theater+church`（`+8.49`）大幅提分，但因 `lizard_pond` 跨域过度剪枝（`61.77 → 39.63`），**13 场景宏平均净变化为 `-0.41`（`60.11 → 59.70`）**；仓库导出的推理权重 `models/edge_pruner_lodo.json`（默认阈值 `0.45`）为 LODO 验证后的全量 13 集重训版本（[`E05`](experiments/E05_cluster_13scenes_lodo.json)）。

![全量 13 数据集 IMC25 实测与 LODO 边剪枝审计](docs/assets/cluster_13scenes_lodo.png)

<details>
<summary>展开查看：全量 13/13 数据集逐项结果（1,945 张真实照片）</summary>

<br/>

| 数据集 | 图片数 | COLMAP SIFT | DINOv2 + ALIKED + LG | + LODO 边剪枝 | 注册视图（ALG） | 加速比 |
|---|---:|---:|---:|---:|---:|---:|
| `ETs` | 22 | `64.94` | `59.46`（门控 `70.00`） | `57.53` | `19 / 22` | `0.6×` |
| `stairs` | 51 | `0.00` | `0.00` → **`13.46` (DA3)** | `1.10` | `40 / 51` (DA3) | `5.0×` (DA3) |
| `imc2023_haiper` | 54 | `58.30` | **`60.82`** | `60.21` | `54 / 54` | `1.9×` |
| `imc2023_theather_imc2024_church` | 76 | `44.44` | `54.92` | **`63.41`（`+8.49`）** | `74 / 76` | `1.0×` |
| `imc2024_dioscuri_baalshamin` | 138 | `68.49` | **`76.04`** | `72.00` | `129 / 138` | `3.1×` |
| `fbk_vineyard` | 163 | `0.64` | `39.99` | **`57.22`（`+17.23`）** | `160 / 163` | `1.5×` |
| `pt_piazzasanmarco_grandplace` | 168 | `80.99` | **`84.18`** | `83.97` | `167 / 168` | `3.9×` |
| `amy_gardens` | 200 | `8.74` | **`23.12`** | `19.68` | `143 / 200` | `6.8×` |
| `pt_stpeters_stpauls` | 200 | `84.52` | **`88.90`** | `88.83` | `200 / 200` | `2.6×` |
| `imc2023_heritage` | 209 | `76.44` | `54.64` | `54.64` | `121 / 209` | `4.1×` |
| `imc2024_lizard_pond` | 214 | `14.65` | **`61.77`（`+47.12`）** | `39.63` | `154 / 214` | **`10.9×`** |
| `pt_brandenburg_british_buckingham` | 225 | `80.50` | `86.54` | **`86.84`** | `224 / 225` | `6.8×` |
| `pt_sacrecoeur_trevi_tajmahal` | 225 | `87.43` | **`91.05`** | **`91.05`** | `225 / 225` | `5.4×` |
| **13 场景宏平均** | **1,945** | **`51.55`**（`4.18h`） | **`60.11`（含 DA3 `61.15`）** | `59.70` | — | **`4.2×` 提速** |

</details>

---

## 系统性能剖析（GPU 延迟与峰值显存扩展性）

基于 RTX 5070 Ti（12 GB 显存，CUDA 12.8，`DA3-BASE 504px` 含 `.PLY` 导出，数据存于 [`benchmarks/system_profile.json`](benchmarks/system_profile.json)，接口 `GET /api/system/profile`）：
- **冷启动加载**：`3.30s`；**热态吞吐**：`10.0–11.1 张/秒`（16–76 图，混长宽比中心裁切 `378×378`）。
- **图切分显著约束峰值显存**：将 76 张实拍拆分为两簇（`38 + 38`）后，峰值 CUDA 显存从 **`4.83 GB` 降至 `3.34 GB`（节省 `31.0%`）**，热态延迟从 `7.62s` 降至 `6.73s`（`1.13×`；注：`summary.json` 中的 `29.4s → 4.7s` 包含 4 代对比脚本中的首轮未预热与跨簇开销）。

![RTX 5070 Ti GPU 延迟与显存扩展实测](docs/assets/system_profile_scaling.png)

---

## 工程部署、Docker、`.PLY` / 3DGS 导出与 30 秒快速上手

本项目通过统一编排器（[`orchestrator.py`](spatial_imc/foundation/orchestrator.py)）打通 CLI 与加固版 **FastAPI 服务**（[`server.py`](spatial_imc/web/server.py)）：
- **SQLite 持久化 + 单 Worker GPU 串行队列**：重启不丢任务状态、原子入队（消除并发竞态，`max_queued=8`）、单图 20 MB / 单任务 150 MB 限额、Pillow 图像真伪校验与过期工作区自动清理；
- **全量多场景资产交付**：默认输出体素均匀下采样 + 视角一致法线的 **Binary `.PLY`**、`cameras.json`、**Nerfstudio / 3DGS 标准 `transforms.json`**、**COLMAP `sparse_txt/`** 及全簇打包 **`bundle.zip`**（`GET /api/jobs/{job_id}/bundle.zip`）；
- **显存保护与容器化**：支持 CUDA OOM 自动降分辨率回退（`504 → 392 → 280`），多阶段 Docker（`--target dashboard` 轻量看板 / `--target full --build-arg INSTALL_DA3=1` GPU 全栈）并在 `docker-compose.yml` 中配置 NVIDIA GPU 透传。

### 模式选择指南（不知道选哪个看这里）

| 模式（`--method`） | 适用场景 | 硬件需求 | 导出产物 |
|---|---|---|---|
| **`routed_hybrid`** *（默认推荐）* | 真实无序混拍（多地标 + 相似干扰 + 弱纹理室内） | CUDA GPU（≥ 8 GB） | Binary `.PLY`（含法线）、`cameras.json`、`transforms.json`、`sparse_txt/`、`bundle.zip` |
| **`graph_da3`** | 无需稀疏 BA 的极速多场景稠密预览 | CUDA GPU（≥ 6 GB） | 同上（图切分 + CGRSB + 无位姿 DA3） |
| **`aliked_lightglue`** | 仅需稀疏高精度 SfM 位姿与点云 | CUDA GPU / CPU | Binary `.PLY` + `cameras.json` |
| **`colmap_sift`** | 纹理丰富场景的传统经典基线 | 纯 CPU | Binary `.PLY` + `cameras.json` |

### 快速运行

```bash
# 1. 轻量看板、API 与本地 CI 验证（纯 CPU，15 秒完成）
pip install -e ".[web]"
python scripts/run_ci.py                    # 单元/API 契约测试 + 6/6 Spec Gate + 链接核验
spatial-imc serve --host 127.0.0.1 --port 8080

# 2. 完整 GPU 视觉与 Depth Anything 3 重建栈
pip install -e ".[all]"
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
spatial-imc reconstruct <scene_dir> --method routed_hybrid --out-dir out_3d
```

### 下游 3DGS / Nerfstudio / Blender 一键联动

重建完成后，每个纯净子场景位于 `out_3d/clusters/cluster_k/`（或通过 `/api/jobs/{job_id}/bundle.zip` 一键下载）：
- **MeshLab / CloudCompare / Blender**：直接拖入 `model.ply`（小端二进制 + RGB + 视角一致法线）；
- **Nerfstudio / gsplat / 3DGS 一键桥接**：运行 [`scripts/export_to_3dgs.py`](scripts/export_to_3dgs.py) 自动过滤离群废片并生成可直接训练的 3DGS 工作区：

```bash
python scripts/export_to_3dgs.py --cluster-dir out_3d/clusters/cluster_0 --images-dir <scene_dir> --out-dir gs_workspace
ns-train splatfacto --data gs_workspace
```

> **`v3.8.0` 生产化与实测新纪录（实验 [`E07`](experiments/E07_v38_monotone_clean_ba_and_crop.json) → [`v38_full_benchmark.json`](benchmarks/foundation_4gen/v38_full_benchmark.json)）**：
> - **端到端统一流水线创新高（RTX 5070 Ti · `DA3-BASE 504px`）**：未剪枝 BA **`43.80`** → 单调非负 LODO **Two-Pass Clean BA `45.03`**（`theater+church` 单场景暴涨 **`+8.82`** 至 `63.75`）→ **`v3.8.0` 拓扑路由混合 `47.48`**（超 `COLMAP SIFT` `+5.56`、超 `E06` `+1.50`；`ETs 57.53 / RRA@5=100%`、`stairs 10.89 / 12.15°`、`haiper 57.74`、`theater+church 63.75`），截断前原始稠密点 **`19,819,753`（1,982 万点）**，总 DA3 GPU 前向仅 `12.25s`（峰值显存 `≤ 3.89 GB`）。
> - **真实几何与 3DGS 精度闭环**：深度梯度叉乘真实表面法线（替代视线近似法线）、精确反算 DA3 混长宽比批处理 center-crop 内参至原图分辨率（`resolution_mismatches=0`，`theater+church` `2/2` 簇命中裁切补偿）、单调非负 LODO 剪枝器（`pooled ROC-AUC 0.8392 → 0.8451`，零符号反转）、`run_routed_hybrid_3d` 多 BA 子模型完整保留。
> - **真 Sim(3) 融合 + 多机水平扩展**：`theater+church`（2×24 图、6 重叠视角）实测 RANSAC Umeyama Sim(3) 自动剔除 2 个噪声视角（`inliers=4/6`、`scale=1.1478`、`rmse=0.0202`、`fused_pts=100,000`）；新增可选 `RedisJobQueue` + `S3/MinIO` `ArtifactStore` + `spatial-imc worker` 与 `docker-compose.yml --profile distributed`、SQLite WAL、共享 `gpu_lock`、API Key 鉴权、限流、Prometheus `/api/metrics` 与 `THIRD_PARTY_NOTICES.md`。
