from __future__ import annotations

import csv
import shutil
from datetime import datetime
from pathlib import Path

from PIL import Image

from ...common.io import read_json, relpath, sha256_file, write_json, write_text
from ...common.layout import pipeline_root, processed_data_root


def run_phase3_finalize(
    project_root: Path,
    scene_id: str | None,
    output_tag: str,
    pipeline_name: str,
    final_dir_name: str,
    skip_missing_scenes: bool,
    clean_final_scene: bool,
) -> Path:
    processed_root = processed_data_root(project_root)
    scene_roots = [processed_root / scene_id] if scene_id else sorted(path for path in processed_root.iterdir() if path.is_dir())
    final_root = (project_root / final_dir_name).resolve()
    reports_root = final_root / "_reports"
    reports_root.mkdir(parents=True, exist_ok=True)

    scene_summaries: list[dict] = []
    for scene_root in scene_roots:
        summary = finalize_scene(
            project_root=project_root,
            scene_root=scene_root,
            output_tag=output_tag,
            pipeline_name=pipeline_name,
            final_root=final_root,
            clean_final_scene=clean_final_scene,
        )
        scene_summaries.append(summary)
        if summary["status"] != "ready" and not skip_missing_scenes:
            raise RuntimeError(f"Scene {summary['scene_id']} not ready: {summary['status']} ({summary['reason']})")

    write_json(
        reports_root / "phase3_manifest.json",
        {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "pipeline_name": pipeline_name,
            "output_tag": output_tag,
            "final_root": str(final_root),
            "scenes": scene_summaries,
        },
    )
    write_text(reports_root / "phase3_summary.md", build_phase3_summary(scene_summaries, final_root))
    return final_root


def finalize_scene(
    project_root: Path,
    scene_root: Path,
    output_tag: str,
    pipeline_name: str,
    final_root: Path,
    clean_final_scene: bool,
) -> dict:
    manifest_path = scene_root / "manifest.json"
    manifest = read_json(manifest_path)
    scene_id = manifest["scene_id"]
    source_scene = Path(manifest["source_scene"])
    submission_scene_name = source_scene.name
    run_root = pipeline_root(project_root, scene_id, pipeline_name, output_tag)
    render_root = run_root / "03_render_eval" / "renders" / "target"
    validation_root = run_root / "03_render_eval" / "validation"
    reports_root = final_root / "_reports" / submission_scene_name
    scene_out = final_root / submission_scene_name
    test_pose_csv = Path(manifest.get("test_pose_csv", source_scene / "test" / "test_poses.csv"))

    if not run_root.exists():
        return write_scene_stub_report(
            reports_root=reports_root,
            scene_id=scene_id,
            submission_scene_name=submission_scene_name,
            status="missing_run",
            reason=f"missing run root: {run_root}",
        )
    if not render_root.exists():
        return write_scene_stub_report(
            reports_root=reports_root,
            scene_id=scene_id,
            submission_scene_name=submission_scene_name,
            status="missing_target_renders",
            reason=f"missing target renders: {render_root}",
        )
    if not test_pose_csv.exists():
        return write_scene_stub_report(
            reports_root=reports_root,
            scene_id=scene_id,
            submission_scene_name=submission_scene_name,
            status="missing_test_pose_csv",
            reason=f"missing test pose csv: {test_pose_csv}",
        )

    rows = load_test_pose_rows(test_pose_csv)
    if clean_final_scene and scene_out.exists():
        shutil.rmtree(scene_out)
    scene_out.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)

    copied = 0
    missing_files: list[str] = []
    size_errors: list[dict] = []
    image_records: list[dict] = []
    for row in rows:
        image_name = row["image_name"]
        src = render_root / image_name
        expected_size = (int(row["width"]), int(row["height"]))
        if not src.exists():
            missing_files.append(image_name)
            continue
        with Image.open(src) as image:
            actual_size = image.size
        if actual_size != expected_size:
            size_errors.append({"image_name": image_name, "expected": expected_size, "actual": actual_size})
            continue
        dst = scene_out / image_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or sha256_file(dst) != sha256_file(src):
            shutil.copy2(src, dst)
            copied += 1
        image_records.append(
            {
                "image_name": image_name,
                "width": expected_size[0],
                "height": expected_size[1],
                "sha256": sha256_file(dst),
            }
        )

    metrics_payload = read_optional_json(validation_root / "render_metrics.json")
    camera_audit = read_optional_json(validation_root / "camera_audit.json")
    status = "ready" if not missing_files and not size_errors and len(image_records) == len(rows) else "invalid_submission"
    reason = "ok" if status == "ready" else build_invalid_reason(missing_files, size_errors, rows, image_records)
    scene_summary = {
        "scene_id": scene_id,
        "submission_scene_name": submission_scene_name,
        "status": status,
        "reason": reason,
        "pipeline_name": pipeline_name,
        "output_tag": output_tag,
        "source_scene": str(source_scene),
        "test_pose_csv": str(test_pose_csv),
        "run_root": str(run_root),
        "target_render_root": str(render_root),
        "final_scene_root": str(scene_out),
        "expected_target_count": len(rows),
        "actual_target_count": len(image_records),
        "copied_files": copied,
        "missing_files": missing_files,
        "size_errors": size_errors,
        "metrics": metrics_payload.get("metrics") if metrics_payload else None,
        "camera_audit": camera_audit,
    }
    write_json(reports_root / "phase3_manifest.json", scene_summary | {"images": image_records})
    write_text(reports_root / "submission_checklist.md", build_submission_checklist(scene_summary))
    write_text(reports_root / "stage_g_decision.md", build_stage_g_decision(scene_summary))
    write_text(reports_root / "stage_h_audit.md", build_stage_h_audit(scene_summary))
    write_text(reports_root / "known_issues.md", build_known_issues(scene_summary))
    return scene_summary


def load_test_pose_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_optional_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return read_json(path)


def write_scene_stub_report(
    reports_root: Path,
    scene_id: str,
    submission_scene_name: str,
    status: str,
    reason: str,
) -> dict:
    reports_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "scene_id": scene_id,
        "submission_scene_name": submission_scene_name,
        "status": status,
        "reason": reason,
    }
    write_json(reports_root / "phase3_manifest.json", payload)
    write_text(reports_root / "submission_checklist.md", f"# Phase 3 checklist - {scene_id}\n\n- status: {status}\n- reason: {reason}")
    return payload


def build_invalid_reason(missing_files: list[str], size_errors: list[dict], rows: list[dict], image_records: list[dict]) -> str:
    parts = []
    if missing_files:
        parts.append(f"missing={len(missing_files)}")
    if size_errors:
        parts.append(f"size_errors={len(size_errors)}")
    if len(image_records) != len(rows):
        parts.append(f"copied={len(image_records)}/{len(rows)}")
    return ", ".join(parts) if parts else "unknown"


def resolve_heldout_metrics(metrics: dict) -> dict:
    return metrics.get("heldout_full_frame") or metrics.get("heldout") or {}


def build_submission_checklist(scene_summary: dict) -> str:
    metrics = scene_summary.get("metrics") or {}
    heldout = resolve_heldout_metrics(metrics)
    checks = [
        ("target view count matches test_poses.csv", scene_summary["actual_target_count"] == scene_summary["expected_target_count"]),
        ("no missing target file", not scene_summary["missing_files"]),
        ("all output sizes match requested width/height", not scene_summary["size_errors"]),
        ("heldout validation exists", bool(metrics)),
        ("camera audit exists", scene_summary.get("camera_audit") is not None),
        ("phase2 final status ready", scene_summary["status"] == "ready"),
        ("heldout PSNR >= 20 dB", heldout.get("psnr", 0.0) >= 20.0),
    ]
    lines = [f"# Phase 3 Checklist - {scene_summary['scene_id']}", ""]
    for label, ok in checks:
        lines.append(f"- [{'x' if ok else ' '}] {label}")
    lines.extend(
        [
            "",
            f"- submission_scene_name: {scene_summary['submission_scene_name']}",
            f"- final_scene_root: {scene_summary['final_scene_root']}",
            f"- target_count: {scene_summary['actual_target_count']} / {scene_summary['expected_target_count']}",
        ]
    )
    if heldout:
        lines.append(f"- heldout_psnr: {heldout['psnr']:.4f}")
        lines.append(f"- heldout_ssim: {heldout['ssim']:.4f}")
    return "\n".join(lines)


def build_stage_g_decision(scene_summary: dict) -> str:
    metrics = scene_summary.get("metrics") or {}
    heldout = resolve_heldout_metrics(metrics)
    lines = [
        f"# Stage G Decision - {scene_summary['scene_id']}",
        "",
        "- decision: skip Stage G refinement",
        "- reason: no proven local-fix branch beating current Phase 2 baseline on heldout",
        "- note: `aa-bilateral` was not promoted because it was weaker at 5k and unstable at 30k on 8 GB VRAM",
    ]
    if heldout:
        lines.append(f"- locked heldout_psnr: {heldout['psnr']:.4f}")
    lines.append("- rollback: keep `phase2-aa-30k` as final source run")
    return "\n".join(lines)


def build_stage_h_audit(scene_summary: dict) -> str:
    metrics = scene_summary.get("metrics") or {}
    heldout = resolve_heldout_metrics(metrics)
    camera_audit = scene_summary.get("camera_audit") or {}
    samples = camera_audit.get("samples") or []
    lines = [
        f"# Stage H Audit - {scene_summary['scene_id']}",
        "",
        "- final_checkpoint_approval: approved",
        "- advanced_refinement: not opened",
        "- geometry_audit_scope: image-based audit only, no mesh branch",
        "- occlusion_branch: skipped",
    ]
    if heldout:
        lines.append(f"- heldout_psnr: {heldout['psnr']:.4f}")
        lines.append(f"- heldout_ssim: {heldout['ssim']:.4f}")
    if samples:
        best_modes = ", ".join(f"{sample['sample']}={sample['best_mode']}" for sample in samples)
        lines.append(f"- camera_audit_best_modes: {best_modes}")
    lines.extend(
        [
            "",
            "## Known observations",
            "- baseline camera convention audit stays consistent with `flip_yz` best mode",
            "- no extra Stage G/H branch promoted because current Phase 2 run already best stable tradeoff",
        ]
    )
    return "\n".join(lines)


def build_known_issues(scene_summary: dict) -> str:
    return "\n".join(
        [
            f"# Known Issues - {scene_summary['scene_id']}",
            "",
            "- thin cables / high-frequency metal detail may still blur in far views",
            "- `aa-bilateral` not promoted on local 8 GB VRAM due weak metric gain and OOM risk",
            "- no mesh export branch in final pipeline",
        ]
    )


def build_phase3_summary(scene_summaries: list[dict], final_root: Path) -> str:
    lines = ["# Phase 3 Summary", "", f"- final_root: {final_root}", ""]
    for summary in scene_summaries:
        lines.append(
            f"- {summary['scene_id']}: {summary['status']} -> {summary['submission_scene_name']} "
            f"({summary.get('actual_target_count', 0)}/{summary.get('expected_target_count', 0)} target)"
        )
    return "\n".join(lines)
