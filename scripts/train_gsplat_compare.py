"""Thin CLI wrapper delegating to ``spatial_imc.rendering.gsplat_compare``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from spatial_imc.rendering.gsplat_compare import _select_equispaced_test_views, _load_ws, main  # noqa: E402

__all__ = ['_select_equispaced_test_views', '_load_ws', 'main']

if __name__ == "__main__":
    raise SystemExit(main())
