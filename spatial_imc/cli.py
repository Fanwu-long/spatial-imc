"""Unified command-line interface for Spatial-IMC.

Subcommands:
    spatial-imc serve        Launch the FastAPI + 3D Canvas Studio
    spatial-imc reconstruct  Run 3D reconstruction (routed_hybrid | graph_da3 | naive_da3 | aliked_lightglue | colmap_sift)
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


def _run_reconstruct(args: argparse.Namespace) -> int:
    import json
    from spatial_imc.foundation.da3_reconstructor import DA3Config
    from spatial_imc.foundation.hybrid_pipeline import (
        RoutingPolicy,
        list_scene_images,
        partition_match_graph_to_clusters,
        run_naive_foundation_3d,
        run_routed_hybrid_3d,
    )

    scene_dir = Path(args.scene_dir)
    out_dir = Path(args.out_dir)
    if not scene_dir.is_dir():
        print(f"Scene directory not found: {scene_dir}", file=sys.stderr)
        return 2
    images = list_scene_images(scene_dir)
    if len(images) < 2:
        print(f"Need at least 2 images in {scene_dir}", file=sys.stderr)
        return 2

    cfg = DA3Config(
        model_id=args.model_id,
        process_res=args.process_res,
        max_points=args.max_points,
    )
    if args.method == "naive_da3":
        bench, _ = run_naive_foundation_3d(scene_dir.name, scene_dir, out_dir, cfg=cfg, device=args.device)
    else:
        # Build retrieval/match graph when vision stack is available; fallback to single connected component
        names = [p.name for p in images]
        edges: list[tuple[str, str]] = []
        edge_weights: dict[tuple[str, str], float] = {}
        try:
            from spatial_imc.retrieval.dinov2_retriever import VisualRetriever, select_topk_pairs

            retriever = VisualRetriever(device=args.device or "auto")
            embs = retriever.embed_images(images)
            cands, _ = select_topk_pairs(embs, names, top_k=min(15, len(names) - 1))
            for c in cands:
                key = (c.name0, c.name1) if c.name0 < c.name1 else (c.name1, c.name0)
                edges.append(key)
                edge_weights[key] = float(max(0.0, c.similarity))
        except Exception:
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    edges.append((names[i], names[j]))
                    edge_weights[(names[i], names[j])] = 1.0

        part = partition_match_graph_to_clusters(
            names,
            edges,
            [edge_weights[e] for e in edges],
            score_threshold=args.edge_threshold,
            min_cluster_size=min(3, len(names)),
        )
        pol = RoutingPolicy(use_cgrsb=bool(args.use_cgrsb))
        bench, _ = run_routed_hybrid_3d(
            scene_dir.name,
            scene_dir,
            part,
            out_dir,
            edge_weights=edge_weights,
            cfg=cfg,
            policy=pol,
            device=args.device,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "reconstruct_summary.json"
    summary_path.write_text(json.dumps(bench.__dict__, indent=2, default=str), encoding="utf-8")
    print(f"Reconstruction complete ({bench.mode}): {bench.num_clusters} clusters, {bench.total_points3d} exported pts -> {summary_path}")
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

    p_recon = subparsers.add_parser(
        "reconstruct", help="Run multi-scene 3D reconstruction (routed_hybrid | graph_da3 | naive_da3)"
    )
    p_recon.add_argument("scene_dir", type=Path, help="Folder of input images")
    p_recon.add_argument("--out-dir", type=Path, default=Path("reconstruct_out"), help="Output directory")
    p_recon.add_argument(
        "--method",
        choices=("routed_hybrid", "graph_da3", "naive_da3"),
        default="routed_hybrid",
        help="Reconstruction pipeline (default: routed_hybrid)",
    )
    p_recon.add_argument("--model-id", default="depth-anything/DA3-BASE", help="DA3 HuggingFace model id")
    p_recon.add_argument("--process-res", type=int, default=504, help="Inference resolution")
    p_recon.add_argument("--max-points", type=int, default=60000, help="Exported PLY vertex cap per cluster")
    p_recon.add_argument("--edge-threshold", type=float, default=0.35, help="Retrieval graph edge threshold")
    p_recon.add_argument("--use-cgrsb", action="store_true", default=True, help="Enable CGRSB spectral bisection")
    p_recon.add_argument("--no-cgrsb", dest="use_cgrsb", action="store_false", help="Disable CGRSB")
    p_recon.add_argument("--device", default=None, help="Device override (cuda | cpu)")
    p_recon.set_defaults(handler=_run_reconstruct)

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
