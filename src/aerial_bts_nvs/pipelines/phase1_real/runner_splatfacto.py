from __future__ import annotations

from pathlib import Path

from ..splatfacto_runner import run_splatfacto_pipeline


def run_phase1_real(
    project_root: Path,
    scene_id: str | None,
    ns_python: Path,
    max_num_iterations: int,
    output_tag: str,
    skip_train: bool,
    skip_prepare: bool,
    safe_profile: str,
    max_jobs: int | None,
    production_all_images: bool = False,
) -> None:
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
        pipeline_name="phase1_real",
        project_name="phase1-real",
        train_profile="baseline-qfix",
        extra_train_args=None,
        use_masks=True,
        comparison_ref=None,
        production_all_images=production_all_images,
    )
