from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from .common.layout import default_nerfstudio_python, pipeline_root, runs_root, vai_nvs_data_root
from .pipelines.big3dgs_gate.runner import run_big3dgs_gate
from .pipelines.phase1_real.prepare_env_gsplat import prepare_phase1_real_env
from .pipelines.phase1_real.runner_splatfacto import run_phase1_real
from .pipelines.phase2_real.runner_splatfacto import PHASE2_PROFILES, run_phase2_real
from .pipelines.phase3_final.finalize_submission import run_phase3_finalize
from .pipelines.roi_finetune.runner import run_phase2_real_roi_stageb
from .pipelines.scaffold.bootstrap_sample_scene import bootstrap_sample_dataset
from .pipelines.scaffold.import_colmap import import_colmap_scene, import_vai_phase1_scene
from .pipelines.scaffold.runner import run_phase1
from .pipelines.scaffold.stage_01_inventory import rewrite_processed_splits
from scripts.report_artifact_cleanup import build_report, render_markdown
from .common.io import write_json, write_text


def cli_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return Path.cwd() / path


def main() -> None:
    parser = argparse.ArgumentParser(description="BTS NVS pipelines")
    parser.add_argument("command", choices=["bootstrap-sample", "phase1", "import-colmap", "import-vai-scene", "rewrite-splits", "phase1-real", "phase1-real-prepare", "phase2-real", "phase2-real-roi-stageb", "phase3-finalize", "package-submission", "artifact-cleanup", "big3dgs-gate"])
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--source-scene")
    parser.add_argument("--scene-id")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--resize-factor", type=float, default=1.0)
    parser.add_argument("--ns-python")
    parser.add_argument("--max-num-iterations", type=int, default=2000)
    parser.add_argument("--refinement-num-iterations", type=int)
    parser.add_argument("--output-tag", default="phase1-real-safe")
    parser.add_argument("--safe-profile", default="4060-laptop")
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument(
        "--gate-name",
        default="local-smoke",
        choices=["local-smoke", "a5000-smoke", "public-proof", "private-focus", "validate-only"],
    )
    parser.add_argument(
        "--gate-profile",
        default="local-4060-big-smoke",
        choices=["local-4060-big-smoke", "a5000-big"],
    )
    parser.add_argument("--phase2-profile", default="aa", choices=sorted(PHASE2_PROFILES))
    parser.add_argument("--baseline-output-tag", default="phase1-real-qfix-10k")
    parser.add_argument("--base-output-tag")
    parser.add_argument("--base-checkpoint-path")
    parser.add_argument("--roi-manifest-path", default="optimize/roi_manifest.json")
    parser.add_argument("--stageb-dataset-mode", default="full-frame-selected", choices=["roi-crop", "full-frame-selected"])
    parser.add_argument("--hard-heldout-count", type=int, default=8)
    parser.add_argument("--per-anchor-top-k", type=int, default=2)
    parser.add_argument("--min-selected-frames", type=int, default=24)
    parser.add_argument("--max-selected-frames", type=int, default=48)
    parser.add_argument("--pipeline-name", default="phase1_real")
    parser.add_argument("--final-dir", default="final")
    parser.add_argument("--skip-missing-scenes", action="store_true")
    parser.add_argument("--clean-final-scene", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--production-all-images",
        action="store_true",
        help="Train the final production model on both train and heldout organizer images.",
    )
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
    if args.command == "import-vai-scene":
        if not args.source_scene or not args.scene_id:
            raise SystemExit("--source-scene and --scene-id are required for import-vai-scene")
        import_vai_phase1_scene(project_root=project_root, source_scene=Path(args.source_scene).resolve(), scene_id=args.scene_id, max_frames=args.max_frames, resize_factor=args.resize_factor)
        return
    if args.command == "rewrite-splits":
        rewrite_processed_splits(project_root=project_root, scene_id=args.scene_id)
        return
    if args.command == "phase1-real-prepare":
        prepare_phase1_real_env(
            project_root=project_root,
            ns_python=cli_path(args.ns_python) if args.ns_python else default_nerfstudio_python(),
            output_tag=args.output_tag,
            safe_profile=args.safe_profile,
            max_jobs=args.max_jobs,
        )
        return
    if args.command == "phase1-real":
        run_phase1_real(
            project_root=project_root,
            scene_id=args.scene_id,
            ns_python=cli_path(args.ns_python) if args.ns_python else default_nerfstudio_python(),
            max_num_iterations=args.max_num_iterations,
            output_tag=args.output_tag,
            skip_train=args.skip_train,
            skip_prepare=args.skip_prepare,
            safe_profile=args.safe_profile,
            max_jobs=args.max_jobs,
            production_all_images=args.production_all_images,
        )
        return
    if args.command == "phase2-real":
        run_phase2_real(
            project_root=project_root,
            scene_id=args.scene_id,
            ns_python=cli_path(args.ns_python) if args.ns_python else default_nerfstudio_python(),
            max_num_iterations=args.max_num_iterations,
            output_tag=args.output_tag,
            skip_train=args.skip_train,
            skip_prepare=args.skip_prepare,
            safe_profile=args.safe_profile,
            max_jobs=args.max_jobs,
            phase2_profile=args.phase2_profile,
            baseline_output_tag=args.baseline_output_tag,
            base_output_tag=args.base_output_tag,
            base_checkpoint_path=cli_path(args.base_checkpoint_path) if args.base_checkpoint_path else None,
            refinement_num_iterations=args.refinement_num_iterations,
            production_all_images=args.production_all_images,
        )
        return
    if args.command == "phase2-real-roi-stageb":
        if not args.scene_id:
            raise SystemExit("--scene-id is required for phase2-real-roi-stageb")
        if not args.base_output_tag:
            raise SystemExit("--base-output-tag is required for phase2-real-roi-stageb")
        roi_manifest_path = Path(args.roi_manifest_path)
        if not roi_manifest_path.is_absolute():
            roi_manifest_path = project_root / roi_manifest_path
        run_phase2_real_roi_stageb(
            project_root=project_root,
            scene_id=args.scene_id,
            ns_python=cli_path(args.ns_python) if args.ns_python else default_nerfstudio_python(),
            additional_iterations=args.max_num_iterations,
            output_tag=args.output_tag,
            skip_train=args.skip_train,
            skip_prepare=args.skip_prepare,
            safe_profile=args.safe_profile,
            max_jobs=args.max_jobs,
            phase2_profile=args.phase2_profile,
            base_output_tag=args.base_output_tag,
            roi_manifest_path=roi_manifest_path.resolve(),
            dataset_mode=args.stageb_dataset_mode,
            hard_heldout_count=args.hard_heldout_count,
            per_anchor_top_k=args.per_anchor_top_k,
            min_selected_frames=args.min_selected_frames,
            max_selected_frames=args.max_selected_frames,
        )
        return
    if args.command == "phase3-finalize":
        run_phase3_finalize(
            project_root=project_root,
            scene_id=args.scene_id,
            output_tag=args.output_tag,
            pipeline_name=args.pipeline_name,
            final_dir_name=args.final_dir,
            skip_missing_scenes=args.skip_missing_scenes,
            clean_final_scene=args.clean_final_scene,
        )
        return
    if args.command == "big3dgs-gate":
        if not args.scene_id:
            raise SystemExit("--scene-id is required for big3dgs-gate")
        run_big3dgs_gate(
            project_root=project_root,
            scene_id=args.scene_id,
            gate_name=args.gate_name,
            profile_name=args.gate_profile,
            output_tag=args.output_tag,
            ns_python=cli_path(args.ns_python) if args.ns_python else default_nerfstudio_python(),
            max_num_iterations=args.max_num_iterations,
            skip_train=args.skip_train,
            skip_prepare=args.skip_prepare,
        )
        return
    if args.command == "package-submission":
        package_submission(project_root=project_root, output_tag=args.output_tag, scene_id=args.scene_id, pipeline_name=args.pipeline_name)
        return
    if args.command == "artifact-cleanup":
        report = build_report(project_root=project_root, apply=args.apply)
        report_root = project_root / "outputs" / "cleanup_reports"
        stem = "artifact_cleanup_apply" if args.apply else "artifact_cleanup_dry_run"
        write_json(report_root / f"{stem}.json", report)
        write_text(report_root / f"{stem}.md", render_markdown(report))
        return
    run_phase1(project_root)


def package_submission(project_root: Path, output_tag: str, scene_id: str | None, pipeline_name: str) -> Path:
    pipeline_runs_root = runs_root(project_root)
    scene_roots = [pipeline_runs_root / scene_id] if scene_id else sorted(path for path in pipeline_runs_root.iterdir() if path.is_dir() and path.name != "_env")
    submission_root = vai_nvs_data_root(project_root) / "submissions" / output_tag
    if submission_root.exists():
        shutil.rmtree(submission_root)
    submission_root.mkdir(parents=True, exist_ok=True)

    added = 0
    for scene_root in scene_roots:
        target_root = pipeline_root(project_root, scene_root.name, pipeline_name, output_tag) / "03_render_eval" / "renders" / "target"
        if not target_root.exists():
            continue
        scene_out = submission_root / scene_root.name
        scene_out.mkdir(parents=True, exist_ok=True)
        for image_path in sorted(target_root.iterdir()):
            if image_path.is_file():
                shutil.copy2(image_path, scene_out / image_path.name)
                added += 1
    if added == 0:
        raise RuntimeError(f"No target renders found for output_tag={output_tag}")

    zip_path = submission_root.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(submission_root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(submission_root))
    return zip_path
