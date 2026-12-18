"""Read-only match-graph topology diagnostics (bridges, articulation points, components)."""
from __future__ import annotations

from spatial_imc.diagnostics.match_graph import (
    CONFIG_LABELS,
    CONFIG_SOURCE,
    analyze_files,
    analyze_report,
    graph_summary,
)

__all__ = [
    "CONFIG_LABELS",
    "CONFIG_SOURCE",
    "analyze_files",
    "analyze_report",
    "graph_summary",
]
