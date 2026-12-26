"""CLI wrapper for pre-registered E33 co-visibility-gated Stage-1 evaluation."""
from __future__ import annotations

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.studies.e33_covis_gated_stage1 import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
