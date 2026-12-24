"""Thin CLI wrapper delegating to ``spatial_imc.rendering.export_workspace``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from spatial_imc.rendering.export_workspace import (  # noqa: E402
    _rescale_colmap_cameras_txt,
    _rescale_frame_to_image_size,
    _safe_extract_zip,
    main,
    prepare_3dgs_workspace,
)

__all__ = [
    "_rescale_colmap_cameras_txt",
    "_rescale_frame_to_image_size",
    "_safe_extract_zip",
    "main",
    "prepare_3dgs_workspace",
]

if __name__ == "__main__":
    raise SystemExit(main())
