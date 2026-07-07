from __future__ import annotations

import argparse
import json
from pathlib import Path

from aerial_bts_nvs.common.artifact_cleanup import apply_cleanup_targets, format_bytes, summarize_cleanup_target
from aerial_bts_nvs.common.io import read_json, write_json, write_text
from aerial_bts_nvs.common.layout import pipeline_root, runs_root


def build_phase2_targets(project_root: Path, compare_path: Path) -> list[dict]:
    payload = read_json(compare_path)
    scene_id = payload["scene_id"]
    pipeline_name = compare_path.parents[1].name
    candidate_tag = payload["output_tag_b"]
    if payload["recommended_tag"] == candidate_tag:
        return []
    render_root = pipeline_root(project_root, scene_id, pipeline_name, candidate_tag) / "03_render_eval" / "renders"
    return [
        summarize_cleanup_target(
            label=f"{scene_id}/{pipeline_name}/{candidate_tag}",
            reason=f"rejected by {compare_path.name}; kept {payload['recommended_tag']}",
            roots=[render_root / "heldout", render_root / "target"],
        )
    ]


def build_hybrid_targets(project_root: Path, decision_path: Path) -> list[dict]:
    payload = read_json(decision_path)
    scene_id = payload["scene_id"]
    compare_root = decision_path.parent
    candidate_tag = compare_root.name
    selected_methods = {
        class_info["selected_method"]
        for class_info in payload["classes"].values()
        if class_info["selected_method"] != "base"
    }
    targets = []
    for method_name in ("nearest", "blend2", "warp"):
        if method_name in selected_methods:
            continue
        targets.append(
            summarize_cleanup_target(
                label=f"{scene_id}/hybrid_selector/{candidate_tag}/{method_name}",
                reason=f"non-promoted method from {decision_path.name}",
                roots=[compare_root / "candidates" / "heldout" / method_name],
            )
        )
    return targets


def render_markdown(report: dict) -> str:
    lines = [
        "# Artifact Cleanup Scan",
        "",
        f"- mode: {report['mode']}",
        f"- runs_root: {report['runs_root']}",
        f"- target_count: {report['target_count']}",
        f"- estimated_file_count: {report['estimated_file_count']}",
        f"- estimated_savings: {report['estimated_bytes_human']}",
    ]
    if report["mode"] == "apply":
        lines.extend(
            [
                f"- deleted_file_count: {report['deleted_file_count']}",
                f"- deleted_bytes: {report['deleted_bytes_human']}",
            ]
        )
    lines.extend(["", "## Targets"])
    if not report["targets"]:
        lines.append("- none")
        return "\n".join(lines)
    for target in report["targets"]:
        lines.append(
            f"- {target['label']}: {target['estimated_file_count']} files, "
            f"{target['estimated_bytes_human']} ({target['reason']})"
        )
    return "\n".join(lines)


def build_report(project_root: Path, *, apply: bool) -> dict:
    root = runs_root(project_root)
    targets = []
    for compare_path in sorted(root.glob("*/phase2_real/quality_lab_compares/compare_*.json")):
        if compare_path.name.endswith("_cleanup.json"):
            continue
        targets.extend(build_phase2_targets(project_root, compare_path))
    for decision_path in sorted(root.glob("*/hybrid_selector/*/decision_table.json")):
        targets.extend(build_hybrid_targets(project_root, decision_path))
    report = {
        "mode": "apply" if apply else "dry-run",
        "runs_root": str(root),
        "target_count": len(targets),
        "targets": targets,
        "estimated_file_count": sum(target["estimated_file_count"] for target in targets),
        "estimated_bytes": sum(target["estimated_bytes"] for target in targets),
    }
    report["estimated_bytes_human"] = format_bytes(report["estimated_bytes"])
    report["deleted_file_count"] = 0
    report["deleted_bytes"] = 0
    report["deleted_bytes_human"] = format_bytes(0)
    if apply and targets:
        report.update(apply_cleanup_targets(targets))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan current outputs for safely removable render artifacts")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--report-root", default="outputs/cleanup_reports")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    report_root = Path(args.report_root)
    if not report_root.is_absolute():
        report_root = project_root / report_root
    report = build_report(project_root, apply=args.apply)
    stem = "artifact_cleanup_apply" if args.apply else "artifact_cleanup_dry_run"
    write_json(report_root / f"{stem}.json", report)
    write_text(report_root / f"{stem}.md", render_markdown(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
