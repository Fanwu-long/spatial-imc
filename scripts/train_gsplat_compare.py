"""Thin CLI wrapper delegating to ``spatial_imc.rendering.gsplat_compare``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from spatial_imc.rendering.gsplat_compare import (  # noqa: E402
    _load_ws,
    _patch_win_msvc_jit,
    _select_equispaced_test_views,
    main,
)

__all__ = ["_load_ws", "_patch_win_msvc_jit", "_select_equispaced_test_views", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
