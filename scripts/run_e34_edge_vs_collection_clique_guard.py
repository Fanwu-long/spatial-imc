"""Thin CLI wrapper for E34: Edge-Level vs Collection-Level Clique-Guard & Rule-Only Bridge Pruning."""
from __future__ import annotations

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.studies.e34_edge_vs_collection_clique_guard import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
