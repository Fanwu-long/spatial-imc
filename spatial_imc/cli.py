"""Unified command-line interface for Spatial-IMC.

Subcommands:
    spatial-imc serve        Launch the FastAPI + 3D Canvas Studio
    spatial-imc ablate       Run COLMAP SIFT vs SIFT+LightGlue scene ablation
    spatial-imc check-specs  Validate spec-driven experiment records & artifacts
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from spatial_imc import __version__
from spatial_imc.governance import spec_gate
from spatial_imc.reconstruction import ablation


def _run_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as exc:
        print(
            "uvicorn and fastapi are required for `spatial-imc serve`. "
            "Install with: pip install -e '.[web]'",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc

    from spatial_imc.web.server import create_app

    if args.reload:
        uvicorn.run(
            "spatial_imc.web.server:app",
            host=args.host,
            port=args.port,
            reload=True,
        )
    else:
        app = create_app(runs_dir=args.runs_dir)
        uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spatial-imc",
        description="Spatial-IMC: 3D SfM, LightGlue matching, topology diagnostics & studio.",
    )
    parser.add_argument("--version", action="version", version=f"spatial-imc {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_serve = subparsers.add_parser("serve", help="Launch the FastAPI 3D Studio web server")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_serve.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Directory containing ablation benchmark runs (default: benchmarks/gpu_ablation)",
    )
    p_serve.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    p_serve.set_defaults(handler=_run_serve)

    p_ablate = subparsers.add_parser(
        "ablate", help="Run COLMAP SIFT vs SIFT+LightGlue 3D SfM ablation on a scene"
    )
    ablation.add_ablate_arguments(p_ablate)
    p_ablate.set_defaults(handler=ablation.run_from_namespace)

    p_specs = subparsers.add_parser(
        "check-specs", help="Validate spec-driven experiment JSON records and artifact paths"
    )
    spec_gate.add_check_specs_arguments(p_specs)
    p_specs.set_defaults(handler=spec_gate.run_from_namespace)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
