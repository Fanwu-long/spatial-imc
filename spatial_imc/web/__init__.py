"""Interactive FastAPI + 3D Canvas studio for Spatial-IMC."""
from __future__ import annotations

__all__ = ["create_app"]


def __getattr__(name: str):
    if name in ("create_app", "app"):
        from spatial_imc.web import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
