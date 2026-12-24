"""Thin CLI wrapper delegating to ``spatial_imc.rendering.pytorch_3dgs``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from spatial_imc.rendering.pytorch_3dgs import _write_3dgs_ply, _ssim_simple, main  # noqa: E402

__all__ = ['_write_3dgs_ply', '_ssim_simple', 'main']

if __name__ == "__main__":
    raise SystemExit(main())
