# Spatial-IMC

[English](README.md) | **简体中文** | [**在线交互式 3D 与视频展示台（中文 / EN）**](https://fanwu-long.github.io/spatial-imc/)

面向无序多场景照片集的图切分三维重建工程，融合 **Depth Anything 3 (ICLR 2026)**、置信度引导谱二分算法（**CGRSB**）与传统 Bundle Adjustment，支持 FastAPI Web 服务与标准 `.ply` 点云 / `cameras.json` 位姿导出。

**这个工程解决什么问题？**  
输入一个混杂了多个地点、相似干扰物、离群废片和弱纹理室内的无序照片文件夹，`spatial-imc` 会自动拆出纯净子场景并重建出稠密彩色三维点云与精确相机轨迹，同时避免传统 SfM 在弱纹理场景崩塌、以及前馈三维大模型在混杂场景下把多个物体揉成一团的问题。

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
![Tests](https://img.shields.io/badge/tests-40%20passing-2ea043)
![Spec Gate](https://img.shields.io/badge/spec--gate-5%2F5%20verified-1f6feb)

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

把混杂照片直接送入 `Depth Anything 3 (ICLR 2026)`，模型会把无关场景强行融合为一团噪声（`IMC25 = 0.00`）。经过 `Spatial-IMC` 的匹配图切分与 BA 位姿条件注入后，**仅需 `1.3 秒`即可重建出 `120,000` 个彩色三维点（稀疏 SfM 的 `67.8 倍`），相机旋转中位误差仅 `0.29°`**。

![ETs 3D 旋转对比：原生 DA3 崩塌 vs Spatial-IMC 混合重建](docs/assets/ets_3d_turntable.gif)

### 2. 弱纹理重复室内（`stairs`，51 张实拍 · 大面积白墙与重复楼梯）

传统特征点方案 `COLMAP SIFT`（`0/51` 张注册）与 `ALIKED + LightGlue`（`0.00` 分）全部崩溃。`Spatial-IMC` 检测到 SfM 失败后自动路由至图切分无位姿 `DA3`，**`3.5 秒`恢复完整三维楼梯结构（`IMC25 0.00 → 13.46`，`180,000` 稠密彩色点，旋转中位误差从 `85.1°` 降至 `7.23°`，降低 `11.8×`）**。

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
   - **CGRSB 置信度引导谱二分**（[`cgrsb.py`](spatial_imc/foundation/cgrsb.py)）：我们实测发现 `DA3` 内部几何置信度天然区分混合图集（`1.0–1.5`）与纯净单场景（`3.0–4.7`）。当某簇置信度偏低时，算法自动沿归一化拉普拉斯矩阵的 Fiedler 特征向量做最小割二分，仅当加权几何置信度跃升 `≥ 1.12×` 时接受切分——**彻底摆脱手工调内点阈值**。在 `ETs` 上置信度从 `1.495` 跃升至 `3.908`（`2.61×`），自动切出 `100%` 纯净的 `[10, 9]` + `3` 离群图。
   - **拓扑路由混合重建**（[`da3_reconstructor.py`](spatial_imc/foundation/da3_reconstructor.py)）：纹理充足的场景先做亚像素 BA 求精位姿，再注入 `DA3` 做位姿条件稠密提升（`0.29°` 精度 + `12×–68×` 点云密度）；传统 SfM 崩塌的弱纹理场景自动走无位姿 `DA3` 兜底救活。

![CGRSB 在真实 ETs 数据上的图切分与置信度跃升验证](docs/assets/cgrsb_visual_proof.png)

![Spatial-IMC 系统整体架构图](docs/assets/architecture_v35_pipeline.png)

---

## 实测量化结果

### 四代方案横向对比（RTX 5070 Ti · 504px GPU · 官方 IMC25 评测脚本）

| 方案代际 | 4 场景 IMC25 均分 | 场景聚类纯度 | `RRA@5°` | 旋转中位误差 | 平均三维点数 | GPU 耗时 |
|---|---:|---:|---:|---:|---:|---:|
| Gen 1 (2016) · COLMAP SIFT | `41.92`（`stairs = 0.00`） | `92.2%` | `48.3%` | — | `3,000` | `74.6s` |
| Gen 2 (2023) · DINOv2 + ALIKED + LightGlue | `43.80`（`stairs = 0.00`） | `78.4%` | `60.0%` | — | `5,029` | `71.5s` |
| Gen 3 (2026) · 原生 `DA3-BASE`（`504px`） | `9.12`（混合崩塌） | `44.1%` | `28.3%` | `47.0°` | `60,000` | `10.2s` |
| Gen 4a (2026) · 图切分 `DA3` | `26.33`（原生 `2.9×`） | `78.4%` | `57.0%` | `6.23°`（降 `7.5×`） | `135,000` | `3.4s` |
| **Gen 4 拓扑路由混合（`Spatial-IMC`）** | **`47.17`（超 COLMAP `+5.25`，零崩塌）** | **`78.4%`** | **`57.0%`** | **`0.29°–7.23°`** | **`135,000`（`26.8×`）** | **`13.7s`** |

![四代方案实测柱状对比图](docs/assets/foundation_4gen_breakthrough.png)

### 全量 13 数据集多场景集群评测（1,945 张真实照片 · RTX 5070 Ti）

在全部 13 个 IMC25 多场景数据集（**1,945 张真实照片**、**19,986 条几何验证边**）上，`DINOv2 + ALIKED + LightGlue` 将宏平均 IMC25 从 **`51.55` 提升至 `60.11`（`+8.56`）**，总耗时从 `4.18 小时` 缩短至 `1.00 小时`（**提速 `4.2×`**）；叠加 `DA3` 救活弱纹理 `stairs` 后，13 场景宏平均达到 **`61.15`（较 COLMAP SIFT `+9.60`）**。严格 13 折留一法（LODO）边剪枝器（`ROC-AUC = 0.8392`，`PR-AUC = 0.9885`）在跨场景噪声严重的 `fbk_vineyard`（`39.99 → 57.22`，`+17.23`）与 `theater+church`（`54.92 → 63.41`，`+8.49`）上大幅提分，同时也诚实暴露了固定阈值 `p=0.50` 在跨域 `lizard_pond` 上过度剪枝的问题——这正是我们设计 **CGRSB 无监督置信度自检二分**的直接动机（[`E05`](experiments/E05_cluster_13scenes_lodo.json)）。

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
- **冷启动加载**：`3.30s`；**持续吞吐**：`10.0–11.1 张/秒`（16–76 图）。
- **图切分显著约束峰值显存**：将 76 张混合实拍拆分为两个纯场景子簇（`38 + 38`）后，峰值 CUDA 显存从 **`4.83 GB` 降至 `3.34 GB`（节省 `31.0%`）**，热态推理延迟从 `7.62s` 降至 `6.73s`（跨长宽比多地标端到端提速 `6.3×`）。

![RTX 5070 Ti GPU 延迟与显存扩展实测](docs/assets/system_profile_scaling.png)

---

## 工程部署、Docker、`.PLY` 导出与快速运行

本项目已封装为标准可安装 Python 包与 **FastAPI 三维重建后端**（[`spatial_imc/web/server.py`](spatial_imc/web/server.py)），支持上传照片异步重建并直接下载 `.ply` 点云（可用 MeshLab / CloudCompare / Blender 直接打开）和 `cameras.json` 相机位姿。端到端 HTTP 实测（4 张 `ETs` 实拍图）：GPU 前向 `1.48s`（端到端 `7.56s`），稳定输出 `2.34 MB` / `60,000` 顶点 ASCII `.ply` 文件。

```bash
# 安装核心库与 Web 服务依赖
pip install -e ".[web]"

# 运行 40 项单元测试与 5 项 Spec Gate 实验审计
python -m unittest discover -s tests -v
spatial-imc check-specs

# 启动本地 FastAPI 三维重建 Web 服务
spatial-imc serve --host 127.0.0.1 --port 8080
```
