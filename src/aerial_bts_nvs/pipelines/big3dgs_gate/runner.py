from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from ...common.io import read_json, write_json, write_text
from ...common.layout import pipeline_root, pipeline_step_root, processed_data_root
from ..splatfacto_runner import run_splatfacto_pipeline
from .profiles import build_gate_profile, passes_metric_gate
from .validation import validate_render_outputs, validate_run_artifacts, write_gate_report

PIPELINE_NAME = "big3dgs_gate"
PROJECT_NAME = "big3dgs-gate"
REAL_GATES = {"local-smoke", "a5000-smoke", "public-proof", "private-focus"}
ALL_GATES = REAL_GATES | {"validate-only"}
PUBLIC_SCENE_ID = "hcm0031_public"
SMOKE_MIN_ITERATIONS = 1000
SMOKE_MAX_ITERATIONS = 2000


def _find_ready_gate_report(project_root: Path, scene_id: str, gate_name: str) -> Path | None:
    reports_root = project_root / "outputs" / "runs" / scene_id / PIPELINE_NAME
    if not reports_root.exists():
        return None
    for report_path in sorted(reports_root.glob("*/04_gate_report/gate_report.json")):
        report = read_json(report_path)
        if report.get("gate_name") == gate_name and report.get("status") == "ready":
            return report_path
    return None


def _enforce_gate_rules(project_root: Path, scene_id: str, gate_name: str, output_tag: str, max_num_iterations: int) -> None:
    if output_tag.startswith("phase2-aa-"):
        raise ValueError("output_tag must not reuse reserved baseline tags")
    if gate_name in {"local-smoke", "a5000-smoke", "public-proof"} and scene_id != PUBLIC_SCENE_ID:
        raise ValueError(f"{gate_name} requires scene_id={PUBLIC_SCENE_ID}")
    if gate_name in {"local-smoke", "a5000-smoke"} and not (
        SMOKE_MIN_ITERATIONS <= max_num_iterations <= SMOKE_MAX_ITERATIONS
    ):
        raise ValueError("smoke gates require 1000-2000 iterations")
    if gate_name == "a5000-smoke" and _find_ready_gate_report(project_root, PUBLIC_SCENE_ID, "local-smoke") is None:
        raise RuntimeError("a5000-smoke requires a ready local-smoke gate report first")
    if gate_name == "public-proof":
        if _find_ready_gate_report(project_root, PUBLIC_SCENE_ID, "local-smoke") is None:
            raise RuntimeError("public-proof requires a ready local-smoke gate report first")
        if _find_ready_gate_report(project_root, PUBLIC_SCENE_ID, "a5000-smoke") is None:
            raise RuntimeError("public-proof requires a ready a5000-smoke gate report first")
    if gate_name == "private-focus" and _find_ready_gate_report(project_root, PUBLIC_SCENE_ID, "public-proof") is None:
        raise RuntimeError("private-focus requires a ready public-proof gate report first")


def _is_validate_only_stub_run(run_root: Path) -> bool:
    if not run_root.exists():
        return False
    allowed = {"00_profile_discovery", "04_gate_report"}
    entries = {path.name for path in run_root.iterdir()}
    return bool(entries) and entries.issubset(allowed)


def _load_metrics(project_root: Path, scene_id: str, pipeline_name: str, output_tag: str) -> dict:
    metrics_path = pipeline_root(project_root, scene_id, pipeline_name, output_tag) / "03_render_eval/validation/render_metrics.json"
    return read_json(metrics_path)["metrics"]


def build_public_compare_report(project_root: Path, scene_id: str, candidate_output_tag: str) -> dict:
    candidate_metrics = _load_metrics(project_root, scene_id, PIPELINE_NAME, candidate_output_tag)
    candidate_target = candidate_metrics.get("target", {})
    baselines = []
    for output_tag in ("phase2-aa-30k", "phase2-aa-50k"):
        metrics = _load_metrics(project_root, scene_id, "phase2_real", output_tag)
        baselines.append({"pipeline_name": "phase2_real", "output_tag": output_tag, "target": metrics.get("target", {})})
    best_baseline = max(baselines, key=lambda item: float(item["target"].get("psnr", 0.0)))
    decision = passes_metric_gate(best_baseline["target"], candidate_target)
    return {
        "scene_id": scene_id,
        "candidate_pipeline_name": PIPELINE_NAME,
        "candidate_output_tag": candidate_output_tag,
        "candidate_target": candidate_target,
        "best_baseline_tag": best_baseline["output_tag"],
        "best_baseline_target": best_baseline["target"],
        "baselines": baselines,
        "decision": {"passed": decision.passed, "reason": decision.reason, "deltas": decision.deltas},
    }


def _load_locked_final_tag(project_root: Path, scene_id: str) -> dict:
    manifest_path = project_root / "final" / "_reports" / "phase3_manifest.json"
    payload = read_json(manifest_path)
    output_tag = payload.get("scene_output_tags", {}).get(scene_id)
    if not output_tag:
        raise FileNotFoundError(f"Missing locked final tag for scene: {scene_id}")
    pipeline_name = payload.get("scene_pipeline_names", {}).get(scene_id, payload.get("pipeline_name", "phase2_real"))
    return {"pipeline_name": pipeline_name, "output_tag": output_tag}


def _resolve_heldout(metrics: dict) -> dict:
    return metrics.get("heldout_full_frame") or metrics.get("heldout") or {}


def build_private_compare_report(project_root: Path, scene_id: str, candidate_output_tag: str) -> dict:
    locked = _load_locked_final_tag(project_root, scene_id)
    candidate_metrics = _load_metrics(project_root, scene_id, PIPELINE_NAME, candidate_output_tag)
    control_metrics = _load_metrics(project_root, scene_id, locked["pipeline_name"], locked["output_tag"])
    candidate_heldout = _resolve_heldout(candidate_metrics)
    control_heldout = _resolve_heldout(control_metrics)
    decision = passes_metric_gate(control_heldout, candidate_heldout)
    return {
        "scene_id": scene_id,
        "candidate_pipeline_name": PIPELINE_NAME,
        "candidate_output_tag": candidate_output_tag,
        "candidate_heldout": candidate_heldout,
        "locked_pipeline_name": locked["pipeline_name"],
        "locked_output_tag": locked["output_tag"],
        "locked_heldout": control_heldout,
        "decision": {"passed": decision.passed, "reason": decision.reason, "deltas": decision.deltas},
        "promotion_policy_entry": {"pipeline_name": PIPELINE_NAME, "output_tag": candidate_output_tag} if decision.passed else None,
    }


def render_compare_markdown(report: dict) -> str:
    if "candidate_target" not in report:
        return "# Big3DGS Gate Compare\n\n- decision: reject\n- reason: missing_public_baseline\n"
    decision = report["decision"]
    candidate = report["candidate_target"]
    baseline = report["best_baseline_target"]
    lines = [
        f"# Big3DGS Gate Compare - {report['scene_id']}",
        "",
        f"- candidate_output_tag: {report['candidate_output_tag']}",
        f"- best_baseline_tag: {report['best_baseline_tag']}",
        f"- decision: {'pass' if decision['passed'] else 'reject'}",
        f"- reason: {decision['reason']}",
        "",
        "| metric | baseline | candidate | delta |",
        "|---|---:|---:|---:|",
    ]
    for key in ("psnr", "ssim", "lpips_proxy"):
        baseline_value = float(baseline.get(key, 0.0))
        candidate_value = float(candidate.get(key, 0.0))
        lines.append(f"| {key} | {baseline_value:.4f} | {candidate_value:.4f} | {candidate_value - baseline_value:+.4f} |")
    return "\n".join(lines)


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
    if gate_name in REAL_GATES and skip_train:
        raise ValueError("skip_train is only allowed for validate-only")

    profile = build_gate_profile(profile_name, max_num_iterations=max_num_iterations, output_tag=output_tag)
    if gate_name == "local-smoke" and profile.hardware_profile != "4060-laptop":
        raise ValueError("local-smoke requires the 4060-laptop profile")
    if gate_name in {"a5000-smoke", "public-proof", "private-focus"} and profile.hardware_profile != "a5000-24gb":
        raise ValueError(f"{gate_name} requires the a5000-24gb profile")
    _enforce_gate_rules(project_root, scene_id, gate_name, output_tag, max_num_iterations)

    run_root = pipeline_root(project_root, scene_id, PIPELINE_NAME, output_tag)
    if gate_name in REAL_GATES and run_root.exists() and not _is_validate_only_stub_run(run_root):
        raise FileExistsError(f"Run root already exists for output_tag={output_tag}: {run_root}")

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
    if scene_id == PUBLIC_SCENE_ID:
        try:
            compare_report = build_public_compare_report(project_root, scene_id, output_tag)
        except FileNotFoundError:
            compare_report = {
                "scene_id": scene_id,
                "candidate_output_tag": output_tag,
                "decision": {"passed": False, "reason": "missing_public_baseline", "deltas": {}},
            }
        report_root = report_path.parent
        write_json(report_root / "compare_report.json", compare_report)
        write_text(report_root / "compare_report.md", render_compare_markdown(compare_report))
    else:
        try:
            private_compare_report = build_private_compare_report(project_root, scene_id, output_tag)
        except FileNotFoundError:
            private_compare_report = {
                "scene_id": scene_id,
                "candidate_output_tag": output_tag,
                "decision": {"passed": False, "reason": "missing_locked_baseline", "deltas": {}},
                "promotion_policy_entry": None,
            }
        write_json(report_path.parent / "private_compare_report.json", private_compare_report)
    return report_path
