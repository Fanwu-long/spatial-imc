"""Centralized environment-driven configuration for Spatial-IMC (pydantic-settings).

All dataset, model-cache, binary, and run-directory paths are resolved from
environment variables (or optional ``.env`` files) with portable repo-relative
defaults—never hardcoded Windows drive letters.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[1]


class SpatialImcSettings(BaseSettings):
    """Runtime & experiment paths configurable via environment variables or ``.env``."""

    model_config = SettingsConfigDict(
        env_prefix="SPATIAL_IMC_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Core repository & data directories
    repo_root: Path = Field(default=REPO_ROOT)
    data_root: Path = Field(
        default=REPO_ROOT / "data",
        validation_alias=AliasChoices("SPATIAL_IMC_DATA_ROOT", "IMC_DATA_ROOT"),
    )
    raw_dir: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_RAW_DIR", "IMC_RAW_DIR"),
    )
    cluster_runs_dir: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_CLUSTER_RUNS_DIR", "IMC_CLUSTER_RUNS_DIR"),
    )
    runs_root: Path = Field(
        default=REPO_ROOT / "runs",
        validation_alias=AliasChoices("SPATIAL_IMC_RUNS_ROOT", "SPATIAL_IMC_RUNS_DIR"),
    )
    e09_root: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_E09_ROOT", "E09_RUNS_DIR"),
    )
    e21_root: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_E21_ROOT", "E21_RUNS_DIR"),
    )
    e23_work_dir: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_E23_WORK", "E23_WORK_DIR"),
    )
    e24_raw_scenes: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_E24_RAW_SCENES", "E24_RAW_SCENES"),
    )
    e24_work_root: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_E24_WORK_ROOT", "E24_WORK_ROOT"),
    )
    fold_repair_root: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_FOLD_REPAIR_ROOT", "FOLD_REPAIR_ROOT"),
    )
    metric_dir: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_METRIC_DIR", "IMC_METRIC_DIR"),
    )
    eth3d_downloads_dir: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_ETH3D_DOWNLOADS", "ETH3D_DOWNLOADS_DIR"),
    )

    # Third-party backbones & binaries
    da3_src_path: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_DA3_SRC_PATH", "DA3_SRC_PATH"),
    )
    pi3_src_path: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_PI3_SRC_PATH", "PI3_SRC_PATH"),
    )
    pi3_ckpt_path: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_PI3_CKPT_PATH", "PI3_CKPT_PATH"),
    )
    glomap_bin: str = Field(
        default="glomap",
        validation_alias=AliasChoices("SPATIAL_IMC_GLOMAP_BIN", "GLOMAP_BIN"),
    )
    hf_home: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_HF_HOME", "HF_HOME"),
    )

    # Web / service security & scaling settings
    api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_API_KEY"),
    )
    cors_origins: str = Field(
        default="http://127.0.0.1:8080,http://localhost:8080",
        validation_alias=AliasChoices("SPATIAL_IMC_CORS_ORIGINS"),
    )
    rate_limit_rpm: int = Field(
        default=60,
        validation_alias=AliasChoices("SPATIAL_IMC_RATE_LIMIT_RPM"),
    )
    max_upload_mb: int = Field(
        default=512,
        validation_alias=AliasChoices("SPATIAL_IMC_MAX_UPLOAD_MB"),
    )
    redis_url: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_IMC_REDIS_URL"),
    )

    # Derived portable path helpers (never embed OS-specific drive letters)
    def resolved_raw_dir(self) -> Path:
        return self.raw_dir if self.raw_dir is not None else self.data_root / "raw"

    def resolved_train_labels(self) -> Path:
        return self.resolved_raw_dir() / "train_labels.csv"

    def resolved_cluster_runs_dir(self) -> Path:
        return self.cluster_runs_dir if self.cluster_runs_dir is not None else self.data_root / "cluster_runs"

    def resolved_e09_root(self) -> Path:
        return self.e09_root if self.e09_root is not None else self.runs_root / "e09"

    def resolved_e21_root(self) -> Path:
        return self.e21_root if self.e21_root is not None else self.runs_root / "e21_eth3d_ood"

    def resolved_e23_work(self) -> Path:
        return self.e23_work_dir if self.e23_work_dir is not None else self.runs_root / "e23_repair"

    def resolved_e24_raw_scenes(self) -> Path:
        return self.e24_raw_scenes if self.e24_raw_scenes is not None else self.runs_root / "e24_external" / "raw_scenes"

    def resolved_e24_work_root(self) -> Path:
        return self.e24_work_root if self.e24_work_root is not None else self.runs_root / "e24_external" / "work"

    def resolved_fold_repair_root(self) -> Path:
        return self.fold_repair_root if self.fold_repair_root is not None else self.runs_root / "fold_repair"

    def resolved_metric_dir(self) -> Path:
        return self.metric_dir if self.metric_dir is not None else self.runs_root / "imc25_metric"

    def resolved_eth3d_downloads(self) -> Path:
        return self.eth3d_downloads_dir if self.eth3d_downloads_dir is not None else self.runs_root / "eth3d_downloads"

    def resolved_da3_src(self) -> Path:
        return self.da3_src_path if self.da3_src_path is not None else self.data_root / "third_party" / "depth-anything-3" / "src"

    def resolved_pi3_src(self) -> Path:
        return self.pi3_src_path if self.pi3_src_path is not None else self.data_root / "third_party" / "Pi3"

    def resolved_pi3_ckpt(self) -> Path:
        base = self.hf_home if self.hf_home is not None else self.data_root / "hf-models"
        return self.pi3_ckpt_path if self.pi3_ckpt_path is not None else base / "pi3_model.safetensors"


@lru_cache(maxsize=1)
def get_settings() -> SpatialImcSettings:
    """Return cached process-wide settings (call ``get_settings.cache_clear()`` in tests)."""
    return SpatialImcSettings()


def load_settings() -> SpatialImcSettings:
    """Return a fresh uncached ``SpatialImcSettings`` instance reflecting current ``os.environ``."""
    return SpatialImcSettings()
