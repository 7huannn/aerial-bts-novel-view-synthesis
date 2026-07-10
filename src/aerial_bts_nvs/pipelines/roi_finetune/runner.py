from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from ...common.io import read_json, write_json, write_text
from ...common.layout import pipeline_env_root, pipeline_root, pipeline_step_root, processed_data_root
from ..phase1_real.prepare_env_gsplat import build_nerfstudio_env, get_safe_profile_settings, prepare_phase1_real_env, shell_quote
from ..phase2_real.runner_splatfacto import PHASE2_PROFILES, resolve_phase2_profile
from ..splatfacto_runner import build_ns_train_command, find_single_file, log_pipeline_progress, write_experiment_cards
from .export_stageb_dataset import STAGEB_DATASET_MODES, export_stageb_dataset
from .selection import select_stageb_train_frames


STEP_RE = re.compile(r"step-(\d+)\.ckpt$")


def resolve_base_checkpoint(project_root: Path, scene_id: str, base_output_tag: str) -> tuple[Path, int]:
    models_root = pipeline_root(project_root, scene_id, "phase2_real", base_output_tag) / "02_train_splatfacto"
    candidates = sorted(models_root.rglob("step-*.ckpt"))
    if not candidates:
        raise FileNotFoundError(f"no checkpoints found under {models_root}")
    checkpoint = candidates[-1]
    match = STEP_RE.search(checkpoint.name)
    if match is None:
        raise ValueError(f"could not parse checkpoint step from {checkpoint.name}")
    return checkpoint, int(match.group(1))


def compute_total_iterations(base_step: int, additional_iterations: int) -> int:
    if additional_iterations <= 0:
        raise ValueError("additional_iterations must be > 0")
    return base_step + additional_iterations


def discover_existing_stageb_checkpoints(train_output_root: Path) -> list[Path]:
    return sorted(train_output_root.rglob("step-*.ckpt"))


def resolve_stageb_dataset_mode(profile: dict, requested_dataset_mode: str) -> str:
    feature_flags = profile.get("feature_flags", {})
    if feature_flags.get("use_roi_crop_sampling"):
        return "roi-crop"
    return requested_dataset_mode


def run_phase2_real_roi_stageb(
    project_root: Path,
    scene_id: str,
    ns_python: Path,
    additional_iterations: int,
    output_tag: str,
    skip_train: bool,
    skip_prepare: bool,
    safe_profile: str,
    max_jobs: int | None,
    phase2_profile: str,
    base_output_tag: str,
    roi_manifest_path: Path,
    dataset_mode: str = "roi-crop",
    hard_heldout_count: int = 8,
    per_anchor_top_k: int = 2,
    min_selected_frames: int = 24,
    max_selected_frames: int = 48,
) -> None:
    if phase2_profile not in PHASE2_PROFILES:
        raise ValueError(f"Unknown phase2 profile: {phase2_profile}")
    if dataset_mode not in STAGEB_DATASET_MODES:
        raise ValueError(f"Unknown dataset_mode: {dataset_mode}")
    profile = resolve_phase2_profile(phase2_profile, additional_iterations)
    effective_dataset_mode = resolve_stageb_dataset_mode(profile, dataset_mode)
    if not ns_python.exists():
        raise FileNotFoundError(f"Nerfstudio python not found: {ns_python}")
    ns_train = ns_python.parent / "ns-train"
    if not ns_train.exists():
        raise FileNotFoundError(f"ns-train not found next to {ns_python}")

    safe_settings = get_safe_profile_settings(safe_profile, max_num_iterations=additional_iterations, max_jobs=max_jobs)
    runtime_env = build_nerfstudio_env(ns_python, project_root, safe_settings["max_jobs"])
    runtime_env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    prepare_root = pipeline_env_root(project_root, "phase2_real", output_tag)
    if not skip_prepare:
        prepare_phase1_real_env(
            project_root=project_root,
            ns_python=ns_python,
            output_tag=output_tag,
            safe_profile=safe_profile,
            max_jobs=safe_settings["max_jobs"],
            pipeline_name="phase2_real",
        )

    scene_root = processed_data_root(project_root) / scene_id
    manifest_path = scene_root / "manifest.json"
    manifest = read_json(manifest_path)
    export_step_root = pipeline_step_root(project_root, scene_id, "phase2_real", output_tag, "01_export_stageb_dataset")
    train_step_root = pipeline_step_root(project_root, scene_id, "phase2_real", output_tag, "02_train_splatfacto")
    render_step_root = pipeline_step_root(project_root, scene_id, "phase2_real", output_tag, "03_render_eval")
    reports_root = render_step_root / "reports"
    reports_root.mkdir(parents=True, exist_ok=True)
    existing_stageb_checkpoints = discover_existing_stageb_checkpoints(train_step_root / "nerfstudio")
    if existing_stageb_checkpoints and not skip_train:
        latest_existing = existing_stageb_checkpoints[-1]
        raise RuntimeError(
            "existing Stage B checkpoints found for this output_tag; "
            f"refusing to continue implicitly from {latest_existing}. "
            "Use a fresh --output-tag or remove the old Stage B run directory first."
        )

    log_pipeline_progress("phase2_real", scene_id, "1/3 select-export-stageb")
    selection_report = select_stageb_train_frames(
        manifest,
        hard_heldout_count=hard_heldout_count,
        per_anchor_top_k=per_anchor_top_k,
        min_selected_frames=min_selected_frames,
        max_selected_frames=max_selected_frames,
    )
    write_json(export_step_root / "selection_report.json", selection_report)
    export_root = export_step_root / "dataset"
    export_info = export_stageb_dataset(
        manifest_path=manifest_path,
        export_root=export_root,
        roi_manifest_path=roi_manifest_path,
        selected_frame_ids=selection_report["selected_frame_ids"],
        use_masks=profile["use_masks"],
        dataset_mode=effective_dataset_mode,
    )
    write_json(export_step_root / "export_info.json", export_info)

    base_checkpoint, base_step = resolve_base_checkpoint(project_root, scene_id, base_output_tag)
    expected_end_step = compute_total_iterations(base_step, additional_iterations)
    train_safe_settings = dict(safe_settings)
    train_safe_settings["max_num_iterations"] = additional_iterations
    train_safe_settings["steps_per_eval_image"] = expected_end_step + 1
    train_safe_settings["steps_per_eval_all_images"] = expected_end_step + 1
    training_command = build_ns_train_command(
        ns_train=ns_train,
        export_root=export_root,
        train_output_root=train_step_root / "nerfstudio",
        scene_id=scene_id,
        project_name="phase2-real",
        safe_settings=train_safe_settings,
        extra_train_args=profile["extra_train_args"],
        use_masks=profile["use_masks"],
        use_absgrad=profile.get("use_absgrad", True),
        load_checkpoint=base_checkpoint,
    )
    write_text(
        train_step_root / "train_command.sh",
        "\n".join(
            [
                "#!/usr/bin/env bash",
                f"export CUDA_HOME={shell_quote(runtime_env['CUDA_HOME'])}",
                f"export MAX_JOBS={shell_quote(runtime_env['MAX_JOBS'])}",
                f"export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD={shell_quote(runtime_env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'])}",
                f"export PATH={shell_quote(str(ns_python.parent))}:$PATH",
                " ".join(shell_quote(arg) for arg in training_command),
            ]
        ),
    )
    os.chmod(train_step_root / "train_command.sh", 0o755)
    write_json(
        train_step_root / "stageb_train_metadata.json",
        {
            "base_output_tag": base_output_tag,
            "base_checkpoint": str(base_checkpoint),
            "base_step": base_step,
            "additional_iterations": additional_iterations,
            "expected_end_step": expected_end_step,
            "dataset_mode": effective_dataset_mode,
            "feature_flags": profile.get("feature_flags", {}),
        },
    )
    if not skip_train:
        log_pipeline_progress(
            "phase2_real",
            scene_id,
            f"2/3 train-stageb[{effective_dataset_mode}] (+{additional_iterations} iters from step {base_step}, end at {expected_end_step})",
        )
        subprocess.run(training_command, check=True, cwd=project_root, env=runtime_env)
    elif not any((train_step_root / "nerfstudio").rglob("config.yml")):
        write_text(
            reports_root / "dry_run_validation.md",
            "\n".join(
                [
                    f"# phase2-real Stage B Dry-Run Validation - {scene_id}",
                    "",
                    "- status: ready-for-smoke",
                    f"- train_profile: {profile['train_profile']}-stageb-{effective_dataset_mode}",
                    f"- safe_profile: {safe_profile}",
                    f"- additional_iterations: {additional_iterations}",
                    f"- dataset_mode: {effective_dataset_mode}",
                    f"- base_output_tag: {base_output_tag}",
                    f"- base_checkpoint: {base_checkpoint}",
                    f"- train_command: {' '.join(shell_quote(arg) for arg in training_command)}",
                ]
            ),
        )
        log_pipeline_progress("phase2_real", scene_id, "skip-train dry-run validated")
        return

    config_path = find_single_file(train_step_root / "nerfstudio", "config.yml")
    log_pipeline_progress("phase2_real", scene_id, "3/3 render-eval")
    subprocess.run(
        [
            str(ns_python),
            "-m",
            "aerial_bts_nvs.pipelines.phase1_real.render_eval_splatfacto",
            "--config-path",
            str(config_path),
            "--manifest-path",
            str(manifest_path),
            "--output-root",
            str(render_step_root / "renders"),
            "--validation-root",
            str(render_step_root / "validation"),
            "--ns-export-root",
            str(export_root),
        ],
        check=True,
        cwd=project_root,
        env=runtime_env,
    )
    write_experiment_cards(
        manifest_path=manifest_path,
        exp_root=reports_root,
        render_metrics=read_json(render_step_root / "validation" / "render_metrics.json"),
        config_path=config_path,
        export_info=export_info,
        max_num_iterations=additional_iterations,
        ns_python=ns_python,
        safe_profile=safe_profile,
        safe_settings=train_safe_settings,
        prepare_report_path=prepare_root / "prepare_report.json",
        pipeline_name="phase2_real",
        project_name="phase2-real",
        train_profile=f"{profile['train_profile']}-stageb-{effective_dataset_mode}",
        output_tag=output_tag,
        comparison_ref={
            "pipeline_name": "phase2_real",
            "output_tag": base_output_tag,
            "label": f"Stage B ({effective_dataset_mode}) vs base control",
            "report_name": "stageb_vs_control.md",
        },
        project_root=project_root,
    )
    log_pipeline_progress("phase2_real", scene_id, "done")
