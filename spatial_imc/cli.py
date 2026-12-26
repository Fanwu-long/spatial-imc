"""Unified command-line interface for Spatial-IMC.

Subcommands:
    spatial-imc serve        Launch the FastAPI + 3D Canvas Studio
    spatial-imc worker       Run a stateless Redis-backed GPU worker daemon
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


def _run_worker(args: argparse.Namespace) -> int:
    from spatial_imc.web.distributed import run_gpu_worker_loop

    handled = run_gpu_worker_loop(
        args.redis_url,
        work_root=args.work_root,
        worker_id=args.worker_id,
        poll_interval=args.poll_interval,
        max_jobs=args.max_jobs,
    )
    print(f"Worker exited cleanly after handling {handled} job(s).")
    return 0


def _run_reconstruct(args: argparse.Namespace) -> int:
    import json
    from spatial_imc.foundation.orchestrator import (
        OrchestratorConfig,
        run_end_to_end_routed_hybrid,
    )

    scene_dir = Path(args.scene_dir)
    out_dir = Path(args.out_dir)
    if not scene_dir.is_dir():
        print(f"Scene directory not found: {scene_dir}", file=sys.stderr)
        return 2

    cfg = OrchestratorConfig(
        method=args.method,
        foundation_backend=str(args.foundation_backend),
        model_id=args.model_id,
        process_res=args.process_res,
        max_points=args.max_points,
        edge_threshold=args.edge_threshold,
        use_cgrsb=bool(args.use_cgrsb),
        enable_sparse_ba=not bool(args.no_ba),
        enable_fold_guard=bool(args.fold_guard),
        fold_repair=str(args.fold_repair),
        dpp_threshold=float(args.dpp_threshold),
        prune_mode=str(args.prune_mode),
        binary_ply=not bool(args.ascii_ply),
        sampling_method=args.sampling,
        export_3dgs=not bool(args.no_3dgs),
        max_cluster_size=args.max_cluster_size,
        device=args.device,
    )
    try:
        res = run_end_to_end_routed_hybrid(scene_dir.name, scene_dir, out_dir, cfg=cfg)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    bench = res.benchmark
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        **bench.__dict__,
        "frontend_mode": res.frontend_mode,
        "pruner_applied": res.pruner_applied,
        "bundle_zip_path": res.bundle_zip_path,
        "diagnostics": res.diagnostics,
    }
    summary_path = out_dir / "reconstruct_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, default=str), encoding="utf-8")
    print(
        f"Reconstruction complete ({bench.mode} · frontend={res.frontend_mode}): "
        f"{bench.num_clusters} clusters, {bench.total_points3d} exported pts -> {summary_path}"
    )
    if res.diagnostics.get("warnings"):
        for w in res.diagnostics["warnings"]:
            print(f"[WARN] {w}", file=sys.stderr)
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

    p_worker = subparsers.add_parser("worker", help="Run a Redis-backed distributed GPU reconstruction worker")
    p_worker.add_argument("--redis-url", default="redis://127.0.0.1:6379/0", help="Redis URL")
    p_worker.add_argument("--work-root", type=Path, default=Path("/data/spatial_imc_jobs"), help="Local artifact root fallback")
    p_worker.add_argument("--worker-id", default=None, help="Explicit worker identity")
    p_worker.add_argument("--poll-interval", type=float, default=1.0, help="Queue poll interval (seconds)")
    p_worker.add_argument("--max-jobs", type=int, default=None, help="Stop after N jobs (useful for testing)")
    p_worker.set_defaults(handler=_run_worker)

    p_recon = subparsers.add_parser(
        "reconstruct",
        help="Run multi-scene 3D reconstruction (routed_hybrid | partition_ff | graph_da3 | naive_da3)",
    )
    p_recon.add_argument("scene_dir", type=Path, help="Folder of input images")
    p_recon.add_argument("--out-dir", type=Path, default=Path("reconstruct_out"), help="Output directory")
    p_recon.add_argument(
        "--method",
        choices=("routed_hybrid", "partition_ff", "partition_only", "graph_da3", "naive_da3"),
        default="routed_hybrid",
        help="Reconstruction pipeline (routed_hybrid | partition_ff | graph_da3 | naive_da3; default: routed_hybrid)",
    )
    p_recon.add_argument(
        "--foundation-backend",
        choices=("da3", "pi3", "vggt"),
        default="da3",
        help="Per-cluster feed-forward 3D backend (da3 | pi3 | vggt; default: da3)",
    )
    p_recon.add_argument("--model-id", default="depth-anything/DA3-BASE", help="DA3 HuggingFace model id")
    p_recon.add_argument("--process-res", type=int, default=504, help="Inference resolution")
    p_recon.add_argument("--max-points", type=int, default=60000, help="Exported PLY vertex cap per cluster")
    p_recon.add_argument("--edge-threshold", type=float, default=0.45, help="Pruned match-graph edge threshold")
    p_recon.add_argument("--use-cgrsb", action="store_true", default=True, help="Enable CGRSB spectral bisection")
    p_recon.add_argument("--no-cgrsb", dest="use_cgrsb", action="store_false", help="Disable CGRSB")
    p_recon.add_argument("--no-ba", action="store_true", help="Skip sparse ALIKED+BA frontend (retrieval+DA3 only)")
    p_recon.add_argument(
        "--fold-guard",
        action="store_true",
        default=False,
        help="Run GT-free 180-deg rotational fold detector on Clean BA and repair flagged folds",
    )
    p_recon.add_argument(
        "--fold-repair",
        choices=("crosscut", "dpp"),
        default="crosscut",
        help="Fold repair strategy when --fold-guard triggers: crosscut (K=all CPU blacklist) or dpp (surgical Doppelgangers++)",
    )
    p_recon.add_argument(
        "--dpp-threshold",
        type=float,
        default=0.5,
        help="Doppelgangers++ keep probability threshold when --fold-repair dpp (default: 0.5)",
    )
    p_recon.add_argument(
        "--prune-mode",
        choices=("monotone", "ood_safe", "clique_guard", "edge_clique_guard", "off"),
        default="clique_guard",
        help="Match-graph edge pruning mode: clique_guard (default, collection drop-set backoff), edge_clique_guard (per-edge CN+Jaccard exemption), monotone (IMC25 5-D pruner), ood_safe (z-score), or off",
    )
    p_recon.add_argument("--ascii-ply", action="store_true", help="Write ASCII PLY instead of compact Binary PLY + normals")
    p_recon.add_argument("--sampling", choices=("voxel", "random"), default="voxel", help="Point cloud downsampling mode")
    p_recon.add_argument("--no-3dgs", action="store_true", help="Skip Nerfstudio transforms.json & COLMAP text export")
    p_recon.add_argument("--max-cluster-size", type=int, default=64, help="Spectral split cap per cluster to bound VRAM")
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
