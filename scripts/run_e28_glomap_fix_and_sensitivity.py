"""Thin CLI wrapper for E28 GLOMAP 1.2.0 SQLite-fix rerun and E24 threshold sensitivity audit."""
from __future__ import annotations

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.studies.e28_glomap_fix_and_sensitivity import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
