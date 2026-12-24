"""Thin CLI wrapper delegating to ``spatial_imc.reporting.hero_figure``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from spatial_imc.reporting.hero_figure import build_hero, main  # noqa: E402

__all__ = ['build_hero', 'main']

if __name__ == "__main__":
    raise SystemExit(main())
