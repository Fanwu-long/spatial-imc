# Third-Party Notices & Model License Inventory

Spatial-IMC's own source code is released under the **MIT License** (`LICENSE`).
When deploying commercially, review the licenses of the upstream dependencies and
pretrained model checkpoints used by your chosen runtime profile:

| Component | Upstream Repository / Source | License | Commercial Use Notes |
|---|---|---|---|
| **Depth Anything 3 (`DA3-SMALL`, `DA3-BASE`)** | `ByteDance-Seed/Depth-Anything-3` (`depth-anything/DA3-SMALL`, `DA3-BASE`) | **Apache-2.0** | Commercial use permitted with attribution. Verify individual checkpoint cards before switching to `DA3-LARGE` / `DA3-GIANT`. |
| **DINOv2 (`vit_small_patch14_dinov2.lvd142m`)** | Meta AI (`timm` / `facebookresearch/dinov2`) | **Apache-2.0** | Commercial use permitted with attribution. |
| **ALIKED + LightGlue** | Kornia (`kornia.feature.ALIKED` / `LightGlue`) & `cvg/LightGlue` | **Apache-2.0** | Code & standard pretrained weights Apache-2.0; confirm `LightGlue` checkpoint license if vendoring custom weights. |
| **COLMAP / pycolmap** | `colmap/colmap` / `colmap/pycolmap` | **New BSD (BSD-3-Clause)** | Commercial use permitted. |
| **FastAPI / Uvicorn / NumPy / SciPy / scikit-learn / Pillow** | Standard PyPI ecosystem | **MIT / BSD / HPND** | Commercial use permitted. |

> **Action for Commercial Deployments**: Pin exact model revision hashes (`HF_HUB_OFFLINE=1` or explicit `revision=...`) and container digests in production CI/CD, and review the `Depth-Anything-3` checkpoint model card whenever changing `model_id`.
