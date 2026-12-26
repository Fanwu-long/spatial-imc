"""Thin CLI wrapper for E31 Drop-Set Clique-Contamination OOD-safe pruner study."""
from __future__ import annotations

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.studies.e31_clique_ood_pruner import main

if __name__ == "__main__":
    raise SystemExit(main())
