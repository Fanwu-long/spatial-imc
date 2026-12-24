"""Thin CLI wrapper delegating to ``research.reporting.throughput``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from research.reporting.throughput import (  # noqa: E402
    DEFAULT_E09,
    DEFAULT_OUT,
    build_markdown,
    main,
)

__all__ = ["DEFAULT_E09", "DEFAULT_OUT", "build_markdown", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
