"""Thin CLI wrapper for E27 sub-model selection falsification audit."""
from __future__ import annotations

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.studies.e27_submodel_selection import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
