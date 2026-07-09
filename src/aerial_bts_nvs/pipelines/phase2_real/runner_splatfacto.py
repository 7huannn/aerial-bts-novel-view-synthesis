from __future__ import annotations

from pathlib import Path

from ..splatfacto_runner import run_splatfacto_pipeline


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
}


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
) -> None:
    if phase2_profile not in PHASE2_PROFILES:
        raise ValueError(f"Unknown phase2 profile: {phase2_profile}")
    profile = PHASE2_PROFILES[phase2_profile]
    run_splatfacto_pipeline(
        project_root=project_root,
        scene_id=scene_id,
        ns_python=ns_python,
        max_num_iterations=max_num_iterations,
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
        comparison_ref={
            "pipeline_name": "phase1_real",
            "output_tag": baseline_output_tag,
            "label": "Phase 2 vs Phase 1 baseline",
            "report_name": "phase2_vs_phase1.md",
        },
    )
