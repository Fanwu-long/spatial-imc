"""Thin CLI wrapper delegating to ``spatial_imc.rendering.export_colmap``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from spatial_imc.rendering.export_colmap import (  # noqa: E402
    _camera_intrinsics,
    _write_binary_ply,
    export_model,
    main,
)

__all__ = ["_camera_intrinsics", "_write_binary_ply", "export_model", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
