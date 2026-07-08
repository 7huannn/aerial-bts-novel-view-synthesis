from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from ...common.io import read_json
from ...common.layout import pipeline_root, pipeline_step_root, processed_data_root
from ..splatfacto_runner import run_splatfacto_pipeline
from .profiles import build_gate_profile
from .validation import validate_render_outputs, validate_run_artifacts, write_gate_report

PIPELINE_NAME = "big3dgs_gate"
PROJECT_NAME = "big3dgs-gate"
REAL_GATES = {"local-smoke", "a5000-smoke", "public-proof", "private-focus"}
ALL_GATES = REAL_GATES | {"validate-only"}


def run_big3dgs_gate(
    project_root: Path,
    scene_id: str,
    gate_name: str,
    profile_name: str,
    output_tag: str,
    ns_python: Path,
    max_num_iterations: int,
    skip_train: bool,
    skip_prepare: bool,
) -> Path:
    if gate_name not in ALL_GATES:
        raise ValueError(f"Unknown big3dgs gate: {gate_name}")

    profile = build_gate_profile(profile_name, max_num_iterations=max_num_iterations, output_tag=output_tag)
    if gate_name == "local-smoke" and profile.hardware_profile != "4060-laptop":
        raise ValueError("local-smoke requires the 4060-laptop profile")
    if gate_name in {"a5000-smoke", "public-proof", "private-focus"} and profile.hardware_profile != "a5000-24gb":
        raise ValueError(f"{gate_name} requires the a5000-24gb profile")

    manifest_path = processed_data_root(project_root) / scene_id / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing processed manifest: {manifest_path}")
    manifest = read_json(manifest_path)
    if "stage_d" not in manifest.get("artifacts", {}):
        raise RuntimeError(f"Scene {scene_id} missing Stage D sparse prior")

    profile_payload = {
        "gate_name": gate_name,
        "scene_id": scene_id,
        "pipeline_name": PIPELINE_NAME,
        "project_name": PROJECT_NAME,
        "ns_python": str(ns_python),
        "profile": asdict(profile),
    }
    discovery_root = pipeline_step_root(project_root, scene_id, PIPELINE_NAME, output_tag, "00_profile_discovery")
    write_gate_report(discovery_root / "profile.json", profile_payload)

    if gate_name != "validate-only":
        run_splatfacto_pipeline(
            project_root=project_root,
            scene_id=scene_id,
            ns_python=ns_python,
            max_num_iterations=profile.max_num_iterations,
            output_tag=output_tag,
            skip_train=skip_train,
            skip_prepare=skip_prepare,
            safe_profile=profile.hardware_profile,
            max_jobs=profile.max_jobs,
            pipeline_name=PIPELINE_NAME,
            project_name=PROJECT_NAME,
            train_profile=profile.train_profile,
            extra_train_args=profile.extra_train_args,
            use_masks=profile.use_masks,
            comparison_ref=None,
        )

    run_root = pipeline_root(project_root, scene_id, PIPELINE_NAME, output_tag)
    render_validation = validate_render_outputs(manifest_path, run_root / "03_render_eval/renders")
    artifact_validation = validate_run_artifacts(run_root)
    status = "ready" if render_validation["status"] == artifact_validation["status"] == "ready" else "invalid"
    report = {
        "status": status,
        "gate_name": gate_name,
        "scene_id": scene_id,
        "pipeline_name": PIPELINE_NAME,
        "output_tag": output_tag,
        "profile": asdict(profile),
        "render_validation": render_validation,
        "artifact_validation": artifact_validation,
    }
    report_path = (
        pipeline_step_root(project_root, scene_id, PIPELINE_NAME, output_tag, "04_gate_report") / "gate_report.json"
    )
    write_gate_report(report_path, report)
    return report_path
