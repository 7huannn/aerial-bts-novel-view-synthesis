from __future__ import annotations

import argparse
from pathlib import Path

from .common.layout import default_nerfstudio_python
from .pipelines.phase1_real.prepare_env_gsplat import prepare_phase1_real_env
from .pipelines.phase1_real.runner_splatfacto import run_phase1_real
from .pipelines.scaffold.bootstrap_sample_scene import bootstrap_sample_dataset
from .pipelines.scaffold.import_colmap import import_colmap_scene
from .pipelines.scaffold.runner import run_phase1


def main() -> None:
    parser = argparse.ArgumentParser(description="BTS NVS pipelines")
    parser.add_argument("command", choices=["bootstrap-sample", "phase1", "import-colmap", "phase1-real", "phase1-real-prepare"])
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--source-scene")
    parser.add_argument("--scene-id")
    parser.add_argument("--max-frames", type=int, default=24)
    parser.add_argument("--resize-factor", type=float, default=1.0)
    parser.add_argument("--ns-python")
    parser.add_argument("--max-num-iterations", type=int, default=2000)
    parser.add_argument("--output-tag", default="phase1-real-safe")
    parser.add_argument("--safe-profile", default="4060-laptop")
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    if args.command == "bootstrap-sample":
        bootstrap_sample_dataset(project_root)
        return
    if args.command == "import-colmap":
        if not args.source_scene or not args.scene_id:
            raise SystemExit("--source-scene and --scene-id are required for import-colmap")
        import_colmap_scene(project_root=project_root, source_scene=Path(args.source_scene).resolve(), scene_id=args.scene_id, max_frames=args.max_frames, resize_factor=args.resize_factor)
        return
    if args.command == "phase1-real-prepare":
        prepare_phase1_real_env(
            project_root=project_root,
            ns_python=Path(args.ns_python).resolve() if args.ns_python else default_nerfstudio_python(),
            output_tag=args.output_tag,
            safe_profile=args.safe_profile,
            max_jobs=args.max_jobs,
        )
        return
    if args.command == "phase1-real":
        run_phase1_real(
            project_root=project_root,
            scene_id=args.scene_id,
            ns_python=Path(args.ns_python).resolve() if args.ns_python else default_nerfstudio_python(),
            max_num_iterations=args.max_num_iterations,
            output_tag=args.output_tag,
            skip_train=args.skip_train,
            skip_prepare=args.skip_prepare,
            safe_profile=args.safe_profile,
            max_jobs=args.max_jobs,
        )
        return
    run_phase1(project_root)
