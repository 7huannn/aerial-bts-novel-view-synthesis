from __future__ import annotations

import os
import re
from pathlib import Path

from ...common.layout import pipeline_root
from ...common.io import read_json, write_json
from ..splatfacto_runner import run_splatfacto_pipeline

BREAKOUT_LOCAL_SMOKE_PROFILE = "breakout-local-smoke"
BREAKOUT_LOCAL_SMOKE_OUTPUT_TAG = "breakout-local-smoke-v0"
BREAKOUT_LOCAL_SMOKE_OUTPUT_TAG_PREFIX = "breakout-local-smoke-v"
BREAKOUT_LOCAL_SMOKE_MAX_ITERS = 500
BREAKOUT_SUBJECT_CENTRIC_PROFILE = "breakout-subject-centric-v1"
BREAKOUT_ROI_JOINT_PROFILE = "breakout-roi-joint-v1"
BREAKOUT_ROI_GEOMETRY_PROFILE = "breakout-roi-geometry-v1"
FREGS_PROFILE = "fregs-progressive-frequency"
BREAKOUT_PILOT_MAX_ITERS = 5000
BREAKOUT_ROI_JOINT_MAX_REFINEMENT_ITERS = 2000
BREAKOUT_ROI_JOINT_4K_MAX_REFINEMENT_ITERS = 4000
BREAKOUT_10K_MAX_ITERS = 10000
LOCAL_SAFE_PROFILE = "4060-laptop"
STEP_RE = re.compile(r"step-(\d+)\.ckpt$")

BREAKOUT_SUBJECT_CENTRIC_FLAGS = {
    "use_splatfacto_big": True,
    "use_absgrad": True,
    "use_quality_cull": True,
    "use_roi_crop_sampling": True,
    "use_roi_losses": False,
    "use_roi_edge_loss": False,
    "use_roi_depth_loss": False,
    "use_final_antialias": False,
}

BREAKOUT_ROI_JOINT_FLAGS = {
    "checkpoint_load_mode": "model-only-refinement",
    "use_mixed_roi_training": True,
    "full_frame_sample_fraction": 0.65,
    "roi_crop_sample_fraction": 0.35,
    "roi_context_scale": 1.5,
    "use_roi_l1_loss": True,
    "use_roi_ssim_loss": True,
    "use_roi_edge_loss": True,
    "roi_l1_weight": 1.0,
    "roi_ssim_weight": 0.2,
    "roi_edge_weight": 0.1,
    "roi_total_multiplier": 2.0,
    "freeze_densification_during_roi_refine": True,
    "base_checkpoint_path": None,
}

BREAKOUT_ROI_GEOMETRY_FLAGS = {
    **BREAKOUT_ROI_JOINT_FLAGS,
    "freeze_densification_during_roi_refine": False,
    "use_roi_geometry_updates": True,
    "use_roi_densification": True,
    "roi_geometry_margin": 8.0,
    "roi_densify_start": 200,
    "roi_densify_stop": 1200,
    "roi_densify_interval": 100,
    "roi_max_gaussian_growth": 0.10,
    "preserve_source_gaussians": True,
}


PHASE2_PROFILES = {
    "aa": {
        "train_profile": "antialiased",
        "extra_train_args": [
            "--pipeline.model.rasterize-mode",
            "antialiased",
        ],
        "use_masks": True,
    },
    "aa-bilateral": {
        "train_profile": "antialiased-bilateral",
        "extra_train_args": [
            "--pipeline.model.rasterize-mode",
            "antialiased",
            "--pipeline.model.use-bilateral-grid",
            "True",
            "--pipeline.model.color-corrected-metrics",
            "True",
        ],
        "use_masks": True,
    },
    "aa-no-mask": {
        "train_profile": "antialiased-no-mask",
        "extra_train_args": [
            "--pipeline.model.rasterize-mode",
            "antialiased",
        ],
        "use_masks": False,
    },
    "aa-no-mask-lessdown": {
        "train_profile": "antialiased-no-mask-lessdown",
        "extra_train_args": [
            "--pipeline.model.rasterize-mode",
            "antialiased",
            "--pipeline.model.num-downscales",
            "1",
            "--pipeline.model.resolution-schedule",
            "1500",
        ],
        "use_masks": False,
    },
    FREGS_PROFILE: {
        "train_profile": FREGS_PROFILE,
        "method_name": "fregs-splatfacto",
        "extra_train_args": [
            "--pipeline.model.rasterize-mode",
            "antialiased",
            "--pipeline.model.num-downscales",
            "1",
            "--pipeline.model.resolution-schedule",
            "1500",
            "--pipeline.model.frequency-low-radius",
            "0.125",
            "--pipeline.model.frequency-high-start",
            "500",
            "--pipeline.model.frequency-end",
            "15000",
            "--pipeline.model.frequency-low-weight",
            "0.01",
            "--pipeline.model.frequency-high-weight",
            "0.01",
        ],
        "use_masks": False,
    },
    "aa-no-mask-fps-lessdown": {
        "train_profile": "antialiased-no-mask-fps-lessdown",
        "extra_train_args": [
            "--pipeline.model.rasterize-mode",
            "antialiased",
            "--pipeline.model.num-downscales",
            "1",
            "--pipeline.model.resolution-schedule",
            "1500",
            "--pipeline.datamanager.train-cameras-sampling-strategy",
            "fps",
        ],
        "use_masks": False,
    },
    "aa-no-mask-bilateral-lessdown": {
        "train_profile": "antialiased-no-mask-bilateral-lessdown",
        "extra_train_args": [
            "--pipeline.model.rasterize-mode",
            "antialiased",
            "--pipeline.model.num-downscales",
            "1",
            "--pipeline.model.resolution-schedule",
            "1500",
            "--pipeline.model.use-bilateral-grid",
            "True",
            "--pipeline.model.color-corrected-metrics",
            "True",
        ],
        "use_masks": False,
    },
    BREAKOUT_LOCAL_SMOKE_PROFILE: {
        "train_profile": BREAKOUT_LOCAL_SMOKE_PROFILE,
        "extra_train_args": [
            "--pipeline.model.rasterize-mode",
            "antialiased",
            "--pipeline.model.num-downscales",
            "1",
            "--pipeline.model.resolution-schedule",
            "250",
            "--pipeline.model.stop-screen-size-at",
            str(BREAKOUT_LOCAL_SMOKE_MAX_ITERS),
            "--pipeline.model.stop-split-at",
            str(BREAKOUT_LOCAL_SMOKE_MAX_ITERS),
        ],
        "use_masks": False,
    },
    BREAKOUT_SUBJECT_CENTRIC_PROFILE: {
        "train_profile": BREAKOUT_SUBJECT_CENTRIC_PROFILE,
        "extra_train_args": [],
        "feature_flags": dict(BREAKOUT_SUBJECT_CENTRIC_FLAGS),
        "use_masks": False,
    },
    BREAKOUT_ROI_JOINT_PROFILE: {
        "train_profile": BREAKOUT_ROI_JOINT_PROFILE,
        "extra_train_args": [],
        "feature_flags": dict(BREAKOUT_ROI_JOINT_FLAGS),
        "use_masks": True,
        "method_name": BREAKOUT_ROI_JOINT_PROFILE,
    },
    BREAKOUT_ROI_GEOMETRY_PROFILE: {
        "train_profile": BREAKOUT_ROI_GEOMETRY_PROFILE,
        "extra_train_args": [],
        "feature_flags": dict(BREAKOUT_ROI_GEOMETRY_FLAGS),
        "use_masks": True,
        "method_name": BREAKOUT_ROI_GEOMETRY_PROFILE,
    },
}


def build_breakout_subject_centric_extra_train_args(
    *, max_num_iterations: int, feature_flags: dict[str, bool]
) -> list[str]:
    resolution_schedule = min(500, max(250, max_num_iterations // 6))
    stop_at = max(BREAKOUT_LOCAL_SMOKE_MAX_ITERS, max_num_iterations)
    args = [
        "--pipeline.model.rasterize-mode",
        "antialiased" if feature_flags["use_final_antialias"] else "classic",
    ]
    if feature_flags["use_splatfacto_big"]:
        args.extend(
            [
                "--pipeline.model.num-downscales",
                "1",
                "--pipeline.model.resolution-schedule",
                str(resolution_schedule),
                "--pipeline.model.stop-screen-size-at",
                str(stop_at),
                "--pipeline.model.stop-split-at",
                str(stop_at),
                "--pipeline.model.sh-degree",
                "3",
            ]
        )
    if feature_flags["use_quality_cull"]:
        args.extend(
            [
                "--pipeline.model.cull-alpha-thresh",
                "0.005",
                "--pipeline.model.use-scale-regularization",
                "True",
                "--pipeline.model.max-gauss-ratio",
                "10.0",
            ]
        )
    return args


def resolve_phase2_profile(phase2_profile: str, max_num_iterations: int) -> dict:
    if phase2_profile not in PHASE2_PROFILES:
        raise ValueError(f"Unknown phase2 profile: {phase2_profile}")
    profile = dict(PHASE2_PROFILES[phase2_profile])
    if phase2_profile == BREAKOUT_SUBJECT_CENTRIC_PROFILE:
        flags = dict(profile["feature_flags"])
        profile["feature_flags"] = flags
        profile["use_absgrad"] = flags["use_absgrad"]
        profile["extra_train_args"] = build_breakout_subject_centric_extra_train_args(
            max_num_iterations=max_num_iterations,
            feature_flags=flags,
        )
    if phase2_profile == BREAKOUT_ROI_JOINT_PROFILE:
        flags = dict(profile["feature_flags"])
        profile["feature_flags"] = flags
        profile["extra_train_args"] = build_breakout_roi_joint_extra_train_args(feature_flags=flags)
    if phase2_profile == BREAKOUT_ROI_GEOMETRY_PROFILE:
        flags = dict(profile["feature_flags"])
        profile["feature_flags"] = flags
        profile["extra_train_args"] = build_breakout_roi_geometry_extra_train_args(feature_flags=flags)
    return profile


def build_breakout_roi_joint_extra_train_args(*, feature_flags: dict[str, bool | float | str | None]) -> list[str]:
    args = [
        "--checkpoint-load-mode",
        str(feature_flags["checkpoint_load_mode"]),
        "--pipeline.model.rasterize-mode",
        "antialiased",
        "--pipeline.datamanager.use-mixed-roi-training",
        "True" if feature_flags["use_mixed_roi_training"] else "False",
        "--pipeline.datamanager.full-frame-sample-fraction",
        str(feature_flags["full_frame_sample_fraction"]),
        "--pipeline.datamanager.roi-crop-sample-fraction",
        str(feature_flags["roi_crop_sample_fraction"]),
        "--pipeline.datamanager.roi-context-scale",
        str(feature_flags["roi_context_scale"]),
        "--pipeline.model.use-roi-l1-loss",
        "True" if feature_flags["use_roi_l1_loss"] else "False",
        "--pipeline.model.use-roi-ssim-loss",
        "True" if feature_flags["use_roi_ssim_loss"] else "False",
        "--pipeline.model.use-roi-edge-loss",
        "True" if feature_flags["use_roi_edge_loss"] else "False",
        "--pipeline.model.roi-l1-weight",
        str(feature_flags["roi_l1_weight"]),
        "--pipeline.model.roi-ssim-weight",
        str(feature_flags["roi_ssim_weight"]),
        "--pipeline.model.roi-edge-weight",
        str(feature_flags["roi_edge_weight"]),
        "--pipeline.model.roi-total-multiplier",
        str(feature_flags["roi_total_multiplier"]),
        "--pipeline.model.freeze-densification-during-roi-refine",
        "True" if feature_flags["freeze_densification_during_roi_refine"] else "False",
    ]
    return args


def build_breakout_roi_geometry_extra_train_args(
    *, feature_flags: dict[str, bool | float | int | str | None]
) -> list[str]:
    args = build_breakout_roi_joint_extra_train_args(feature_flags=feature_flags)
    for name in (
        "use_roi_geometry_updates",
        "use_roi_densification",
        "preserve_source_gaussians",
    ):
        args.extend(
            [
                f"--pipeline.model.{name.replace('_', '-')}",
                "True" if feature_flags[name] else "False",
            ]
        )
    for name in (
        "roi_geometry_margin",
        "roi_densify_start",
        "roi_densify_stop",
        "roi_densify_interval",
        "roi_max_gaussian_growth",
    ):
        args.extend([f"--pipeline.model.{name.replace('_', '-')}", str(feature_flags[name])])
    return args


def resolve_phase2_base_checkpoint(project_root: Path, scene_id: str, base_output_tag: str) -> tuple[Path, int]:
    models_root = pipeline_root(project_root, scene_id, "phase2_real", base_output_tag) / "02_train_splatfacto"
    candidates = sorted(models_root.rglob("step-*.ckpt"))
    if not candidates:
        raise FileNotFoundError(f"no checkpoints found under {models_root}")
    checkpoint = candidates[-1]
    match = STEP_RE.search(checkpoint.name)
    if match is None:
        raise ValueError(f"could not parse checkpoint step from {checkpoint.name}")
    return checkpoint, int(match.group(1))


def resolve_phase2_base_rasterize_mode(project_root: Path, scene_id: str, base_output_tag: str) -> str:
    config_root = pipeline_root(project_root, scene_id, "phase2_real", base_output_tag) / "02_train_splatfacto"
    matches = sorted(config_root.rglob("config.yml"))
    if not matches:
        raise FileNotFoundError(f"no config.yml found under {config_root}")
    for line in matches[-1].read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("rasterize_mode:"):
            return stripped.split(":", 1)[1].strip()
    raise ValueError(f"could not resolve rasterize_mode from {matches[-1]}")


def resolve_phase2_requested_iterations(
    *,
    phase2_profile: str,
    max_num_iterations: int,
    refinement_num_iterations: int | None,
) -> int:
    if refinement_num_iterations is None:
        return max_num_iterations
    if phase2_profile not in {BREAKOUT_ROI_JOINT_PROFILE, BREAKOUT_ROI_GEOMETRY_PROFILE}:
        raise RuntimeError(
            "--refinement-num-iterations is only supported for breakout ROI refinement profiles."
        )
    if refinement_num_iterations <= 0:
        raise RuntimeError("--refinement-num-iterations must be > 0.")
    return refinement_num_iterations


def build_roi_joint_runtime_evidence_seed(
    *,
    runtime_evidence_path: Path,
    loaded_checkpoint_path: Path,
    loaded_checkpoint_step: int,
    trainer_start_step: int,
    requested_additional_iterations: int,
    resolved_final_trainer_step: int,
    baseline_rasterize_mode: str,
    resolved_rasterize_mode: str,
    checkpoint_load_mode: str,
) -> None:
    write_json(
        runtime_evidence_path,
        {
            "loaded_checkpoint_path": str(loaded_checkpoint_path),
            "loaded_checkpoint_step": loaded_checkpoint_step,
            "trainer_start_step": trainer_start_step,
            "requested_additional_refinement_iterations": requested_additional_iterations,
            "resolved_final_trainer_step": resolved_final_trainer_step,
            "refinement_model_step_origin": loaded_checkpoint_step + 1,
            "baseline_rasterize_mode": baseline_rasterize_mode,
            "resolved_rasterize_mode": resolved_rasterize_mode,
            "checkpoint_load_mode": checkpoint_load_mode,
            "source_training_state_restored": False,
            "full_frame_batches": 0,
            "roi_crop_batches": 0,
            "observed_full_frame_fraction": None,
            "observed_roi_crop_fraction": None,
            "mean_roi_l1_contribution": 0.0,
            "mean_roi_ssim_contribution": 0.0,
            "mean_roi_edge_contribution": 0.0,
            "mean_roi_total_loss": 0.0,
            "roi_loss_gradient_nonzero": False,
            "roi_loss_gradient_nonzero_batches": 0,
            "roi_loss_grad_norm_max": 0.0,
        },
    )


def validate_phase2_real_request(
    *,
    phase2_profile: str,
    max_num_iterations: int,
    output_tag: str,
    safe_profile: str,
) -> None:
    allow_full_train = os.environ.get("ALLOW_FULL_TRAIN") == "1"
    allow_breakout_pilot = os.environ.get("ALLOW_BREAKOUT_PILOT") == "1"
    allow_breakout_geometry = os.environ.get("ALLOW_BREAKOUT_GEOMETRY") == "1"
    allow_breakout_4k = os.environ.get("ALLOW_BREAKOUT_4K") == "1"
    allow_breakout_10k = os.environ.get("ALLOW_BREAKOUT_10K") == "1"
    allow_server_profile = os.environ.get("ALLOW_SERVER_PROFILE") == "1"
    if phase2_profile == BREAKOUT_ROI_GEOMETRY_PROFILE:
        if safe_profile != LOCAL_SAFE_PROFILE:
            raise RuntimeError("breakout-roi-geometry-v1 requires safe_profile=4060-laptop.")
        if not allow_breakout_pilot:
            raise RuntimeError("breakout-roi-geometry-v1 requires ALLOW_BREAKOUT_PILOT=1.")
        if not allow_breakout_geometry:
            raise RuntimeError("breakout-roi-geometry-v1 requires ALLOW_BREAKOUT_GEOMETRY=1.")
        if max_num_iterations > BREAKOUT_ROI_JOINT_MAX_REFINEMENT_ITERS:
            raise RuntimeError("breakout-roi-geometry-v1 is capped at 2000 refinement iterations.")
    if safe_profile != LOCAL_SAFE_PROFILE and not allow_server_profile:
        raise RuntimeError(
            "phase2_real is blocked for non-local safe profiles. "
            "Use safe_profile=4060-laptop or set ALLOW_SERVER_PROFILE=1 after human approval."
        )
    if phase2_profile == BREAKOUT_SUBJECT_CENTRIC_PROFILE and max_num_iterations > BREAKOUT_LOCAL_SMOKE_MAX_ITERS:
        if safe_profile != LOCAL_SAFE_PROFILE:
            raise RuntimeError("breakout-subject-centric-v1 pilot requires safe_profile=4060-laptop.")
        if not allow_breakout_pilot:
            raise RuntimeError(
                "breakout-subject-centric-v1 pilot requires ALLOW_BREAKOUT_PILOT=1 for iterations above 500."
            )
        allowed_iters = BREAKOUT_10K_MAX_ITERS if allow_breakout_10k else BREAKOUT_PILOT_MAX_ITERS
        if max_num_iterations > allowed_iters:
            if allow_breakout_10k:
                raise RuntimeError(
                    "breakout-subject-centric-v1 10k override is capped at 10000 iterations."
                )
            raise RuntimeError(
                "breakout-subject-centric-v1 pilot runs are capped at 5000 iterations unless ALLOW_BREAKOUT_10K=1."
            )
    elif phase2_profile == BREAKOUT_ROI_JOINT_PROFILE and max_num_iterations > BREAKOUT_LOCAL_SMOKE_MAX_ITERS:
        if safe_profile != LOCAL_SAFE_PROFILE:
            raise RuntimeError("breakout-roi-joint-v1 pilot requires safe_profile=4060-laptop.")
        if not allow_breakout_pilot:
            raise RuntimeError(
                "breakout-roi-joint-v1 pilot requires ALLOW_BREAKOUT_PILOT=1 for iterations above 500."
            )
        allowed_iters = (
            BREAKOUT_ROI_JOINT_4K_MAX_REFINEMENT_ITERS
            if allow_breakout_4k
            else BREAKOUT_ROI_JOINT_MAX_REFINEMENT_ITERS
        )
        if max_num_iterations > allowed_iters:
            if allow_breakout_4k:
                raise RuntimeError("breakout-roi-joint-v1 4k override is capped at 4000 iterations.")
            raise RuntimeError(
                "breakout-roi-joint-v1 additional refinement iterations are capped at 2000 "
                "unless ALLOW_BREAKOUT_4K=1."
            )
    elif phase2_profile == BREAKOUT_ROI_GEOMETRY_PROFILE:
        pass
    elif max_num_iterations > BREAKOUT_LOCAL_SMOKE_MAX_ITERS and not allow_full_train:
        raise RuntimeError(
            "phase2_real local Breakout runs are capped at 500 iterations unless ALLOW_FULL_TRAIN=1."
        )
    if phase2_profile == BREAKOUT_LOCAL_SMOKE_PROFILE:
        if safe_profile != LOCAL_SAFE_PROFILE:
            raise RuntimeError("breakout-local-smoke requires safe_profile=4060-laptop.")
        if not output_tag.startswith(BREAKOUT_LOCAL_SMOKE_OUTPUT_TAG_PREFIX):
            raise RuntimeError(
                f"breakout-local-smoke requires output_tag starting with {BREAKOUT_LOCAL_SMOKE_OUTPUT_TAG_PREFIX}."
            )
        if max_num_iterations > BREAKOUT_LOCAL_SMOKE_MAX_ITERS:
            raise RuntimeError("breakout-local-smoke requires max_num_iterations <= 500.")


def run_phase2_real(
    project_root: Path,
    scene_id: str | None,
    ns_python: Path,
    max_num_iterations: int,
    output_tag: str,
    skip_train: bool,
    skip_prepare: bool,
    safe_profile: str,
    max_jobs: int | None,
    phase2_profile: str,
    baseline_output_tag: str,
    base_output_tag: str | None = None,
    base_checkpoint_path: Path | None = None,
    refinement_num_iterations: int | None = None,
    production_all_images: bool = False,
) -> None:
    if phase2_profile not in PHASE2_PROFILES:
        raise ValueError(f"Unknown phase2 profile: {phase2_profile}")
    if production_all_images and phase2_profile in {BREAKOUT_ROI_JOINT_PROFILE, BREAKOUT_ROI_GEOMETRY_PROFILE}:
        raise ValueError("production_all_images is only supported for from-scratch profiles, not checkpoint refinement.")
    requested_iterations = resolve_phase2_requested_iterations(
        phase2_profile=phase2_profile,
        max_num_iterations=max_num_iterations,
        refinement_num_iterations=refinement_num_iterations,
    )
    validate_phase2_real_request(
        phase2_profile=phase2_profile,
        max_num_iterations=requested_iterations,
        output_tag=output_tag,
        safe_profile=safe_profile,
    )
    if phase2_profile == BREAKOUT_LOCAL_SMOKE_PROFILE:
        if scene_id is None:
            raise RuntimeError("breakout-local-smoke requires an explicit scene_id.")
        run_root = pipeline_root(project_root, scene_id, "phase2_real", output_tag)
        if run_root.exists():
            raise FileExistsError(f"breakout-local-smoke refuses to overwrite existing run root: {run_root}")
    if phase2_profile == BREAKOUT_SUBJECT_CENTRIC_PROFILE and scene_id is not None:
        run_root = pipeline_root(project_root, scene_id, "phase2_real", output_tag)
        if run_root.exists():
            raise FileExistsError(
                f"breakout-subject-centric-v1 refuses to overwrite existing run root: {run_root}"
            )
    if phase2_profile == BREAKOUT_ROI_JOINT_PROFILE and scene_id is not None:
        run_root = pipeline_root(project_root, scene_id, "phase2_real", output_tag)
        if run_root.exists():
            raise FileExistsError(f"breakout-roi-joint-v1 refuses to overwrite existing run root: {run_root}")
    if phase2_profile == BREAKOUT_ROI_GEOMETRY_PROFILE and scene_id is not None:
        run_root = pipeline_root(project_root, scene_id, "phase2_real", output_tag)
        if run_root.exists():
            raise FileExistsError(f"breakout-roi-geometry-v1 refuses to overwrite existing run root: {run_root}")
    profile = resolve_phase2_profile(phase2_profile, requested_iterations)
    load_checkpoint = None
    dry_run_extra_lines: list[str] | None = None
    comparison_ref = {
        "pipeline_name": "phase1_real",
        "output_tag": baseline_output_tag,
        "label": "Phase 2 vs Phase 1 baseline",
        "report_name": "phase2_vs_phase1.md",
    }
    if phase2_profile in {BREAKOUT_ROI_JOINT_PROFILE, BREAKOUT_ROI_GEOMETRY_PROFILE}:
        profile_name = phase2_profile
        if scene_id is None:
            raise RuntimeError(f"{profile_name} requires an explicit scene_id.")
        if base_checkpoint_path is not None:
            load_checkpoint = base_checkpoint_path.resolve()
            if not load_checkpoint.exists():
                raise FileNotFoundError(f"base checkpoint does not exist: {load_checkpoint}")
            loaded_checkpoint_step = int(STEP_RE.search(load_checkpoint.name).group(1)) if STEP_RE.search(load_checkpoint.name) else -1
            baseline_rasterize_mode = "unknown"
        else:
            if not base_output_tag:
                raise RuntimeError(
                    f"{profile_name} requires --base-output-tag or --base-checkpoint-path for checkpoint refinement."
                )
            load_checkpoint, loaded_checkpoint_step = resolve_phase2_base_checkpoint(project_root, scene_id, base_output_tag)
            baseline_rasterize_mode = resolve_phase2_base_rasterize_mode(project_root, scene_id, base_output_tag)
        flags = profile["feature_flags"]
        flags["base_checkpoint_path"] = str(load_checkpoint)
        trainer_start_step = 0
        resolved_final_trainer_step = requested_iterations - 1
        runtime_evidence_path = (
            pipeline_root(project_root, scene_id, "phase2_real", output_tag)
            / "02_train_splatfacto"
            / "refinement_runtime_evidence.json"
        )
        resolved_rasterize_mode = "antialiased"
        build_roi_joint_runtime_evidence_seed(
            runtime_evidence_path=runtime_evidence_path,
            loaded_checkpoint_path=load_checkpoint,
            loaded_checkpoint_step=loaded_checkpoint_step,
            trainer_start_step=trainer_start_step,
            requested_additional_iterations=requested_iterations,
            resolved_final_trainer_step=resolved_final_trainer_step,
            baseline_rasterize_mode=baseline_rasterize_mode,
            resolved_rasterize_mode=resolved_rasterize_mode,
            checkpoint_load_mode=str(flags["checkpoint_load_mode"]),
        )
        if phase2_profile == BREAKOUT_ROI_GEOMETRY_PROFILE:
            evidence = read_json(runtime_evidence_path)
            evidence.update(
                {
                    "source_gaussian_count": 0,
                    "current_gaussian_count": 0,
                    "maximum_allowed_gaussian_count": 0,
                    "roi_eligible_gaussian_counts": [],
                    "geometry_gradient_positive_roi_batches": 0,
                    "geometry_gradient_positive_full_frame_batches": 0,
                    "clone_count": 0,
                    "split_count": 0,
                    "newly_removed_gaussian_count": 0,
                    "growth_cap_hits": 0,
                    "geometry_delta_norm_inside_roi": 0.0,
                    "geometry_delta_norm_outside_roi": 0.0,
                    "optimizer_reference_validations_after_densification": [],
                }
            )
            write_json(runtime_evidence_path, evidence)
        profile["extra_train_args"].extend(
            [
                "--pipeline.datamanager.scene-id",
                scene_id,
                "--pipeline.datamanager.roi-manifest-path",
                str((project_root / "optimize" / "roi_manifest.json").resolve()),
                "--pipeline.datamanager.runtime-evidence-path",
                str(runtime_evidence_path),
                "--pipeline.model.runtime-evidence-path",
                str(runtime_evidence_path),
                "--pipeline.model.loaded-checkpoint-path",
                str(load_checkpoint),
                "--pipeline.model.loaded-checkpoint-step",
                str(loaded_checkpoint_step),
                "--pipeline.model.trainer-start-step",
                str(trainer_start_step),
                "--pipeline.model.requested-additional-iterations",
                str(requested_iterations),
                "--pipeline.model.resolved-final-trainer-step",
                str(resolved_final_trainer_step),
                "--pipeline.model.refinement-model-step-origin",
                str(loaded_checkpoint_step + 1),
                "--pipeline.model.baseline-rasterize-mode",
                baseline_rasterize_mode,
            ]
        )
        dry_run_extra_lines = [
            f"- loaded_checkpoint_path: {load_checkpoint}",
            f"- loaded_checkpoint_step: {loaded_checkpoint_step}",
            f"- trainer_start_step: {trainer_start_step}",
            f"- requested_additional_refinement_iterations: {requested_iterations}",
            f"- resolved_final_trainer_step: {resolved_final_trainer_step}",
            f"- refinement_model_step_origin: {loaded_checkpoint_step + 1}",
            f"- baseline_rasterize_mode: {baseline_rasterize_mode}",
            f"- resolved_rasterize_mode: {resolved_rasterize_mode}",
            f"- checkpoint_load_mode: {flags['checkpoint_load_mode']}",
            "- source_training_state_restored: false",
            f"- runtime_evidence_path: {runtime_evidence_path}",
        ]
        if phase2_profile == BREAKOUT_ROI_GEOMETRY_PROFILE:
            dry_run_extra_lines.extend(
                [
                    f"- use_roi_geometry_updates: {str(flags['use_roi_geometry_updates']).lower()}",
                    f"- use_roi_densification: {str(flags['use_roi_densification']).lower()}",
                    f"- roi_geometry_margin: {flags['roi_geometry_margin']}",
                    f"- roi_densify_start: {flags['roi_densify_start']}",
                    f"- roi_densify_stop: {flags['roi_densify_stop']}",
                    f"- roi_densify_interval: {flags['roi_densify_interval']}",
                    f"- roi_max_gaussian_growth: {flags['roi_max_gaussian_growth']}",
                    f"- preserve_source_gaussians: {str(flags['preserve_source_gaussians']).lower()}",
                ]
            )
        comparison_ref = {
            "pipeline_name": "phase2_real",
            "output_tag": base_output_tag or "base-checkpoint-override",
            "label": "ROI geometry refine vs base control"
            if phase2_profile == BREAKOUT_ROI_GEOMETRY_PROFILE
            else "ROI joint refine vs base control",
            "report_name": "roi_geometry_vs_base_control.md"
            if phase2_profile == BREAKOUT_ROI_GEOMETRY_PROFILE
            else "roi_joint_vs_base_control.md",
        }
    run_splatfacto_pipeline(
        project_root=project_root,
        scene_id=scene_id,
        ns_python=ns_python,
        max_num_iterations=requested_iterations,
        output_tag=output_tag,
        skip_train=skip_train,
        skip_prepare=skip_prepare,
        safe_profile=safe_profile,
        max_jobs=max_jobs,
        pipeline_name="phase2_real",
        project_name="phase2-real",
        train_profile=profile["train_profile"],
        extra_train_args=profile["extra_train_args"],
        use_masks=profile["use_masks"],
        use_absgrad=profile.get("use_absgrad", True),
        method_name=profile.get("method_name", "splatfacto"),
        load_checkpoint=load_checkpoint,
        dry_run_extra_lines=dry_run_extra_lines,
        comparison_ref=comparison_ref,
        production_all_images=production_all_images,
    )
