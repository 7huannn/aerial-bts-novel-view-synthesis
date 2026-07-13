from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

from PIL import Image

from aerial_bts_nvs.common.io import read_json, sha256_file, write_json, write_text
from aerial_bts_nvs.common.layout import pipeline_root, processed_data_root
from aerial_bts_nvs.pipelines.phase3_final.finalize_submission import build_phase3_summary, finalize_scene

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def load_policy(policy_path: Path) -> dict:
    policy = read_json(policy_path)
    if "final_scene_order" not in policy or "scenes" not in policy:
        raise ValueError("policy must define final_scene_order and scenes")
    return policy


def validate_policy(policy: dict, processed_root: Path, scene_id: str | None = None) -> list[dict]:
    ordered = policy["final_scene_order"]
    scenes = policy["scenes"]
    if set(ordered) != set(scenes):
        raise ValueError("policy final_scene_order and scenes keys must match exactly")
    selected = [scene_id] if scene_id else ordered
    specs = []
    for item in selected:
        if item not in scenes:
            raise ValueError(f"missing scene in policy: {item}")
        spec = scenes[item]
        if "output_tag" not in spec:
            raise ValueError(f"missing output_tag for scene: {item}")
        manifest_path = processed_root / item / "manifest.json"
        if not manifest_path.exists():
            raise ValueError(f"missing processed manifest for scene: {item}")
        specs.append(
            {
                "scene_id": item,
                "pipeline_name": spec.get("pipeline_name", policy.get("pipeline_name", "phase2_real")),
                "output_tag": spec["output_tag"],
                "phase2_profile": spec.get("phase2_profile"),
            }
        )
    return specs


def validate_scene_artifacts(project_root: Path, scene_root: Path, pipeline_name: str, output_tag: str, final_dir: Path) -> dict:
    manifest = read_json(scene_root / "manifest.json")
    source_scene_name = Path(manifest["source_scene"]).name
    test_pose_csv = Path(manifest.get("test_pose_csv", Path(manifest["source_scene"]) / "test" / "test_poses.csv"))
    run_root = pipeline_root(project_root, manifest["scene_id"], pipeline_name, output_tag)
    render_root = run_root / "03_render_eval" / "renders" / "target"
    if final_dir.exists() and not final_dir.is_dir():
        raise ValueError(f"final_dir is not a directory: {final_dir}")
    if not run_root.exists() or not render_root.exists():
        raise ValueError(f"missing run artifacts for scene: {manifest['scene_id']}")
    if not test_pose_csv.exists():
        raise ValueError(f"missing test pose csv for scene: {manifest['scene_id']}")
    with test_pose_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    render_count = len([path for path in render_root.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES])
    if render_count != len(rows):
        raise ValueError(f"target render count mismatch for scene: {manifest['scene_id']}")
    return {
        "scene_id": manifest["scene_id"],
        "output_tag": output_tag,
        "expected_target_count": len(rows),
        "actual_target_count": render_count,
        "final_scene_root": str(final_dir / source_scene_name),
        "run_root": str(run_root),
        "target_render_root": str(render_root),
    }


def run_mixed_finalize(
    project_root: Path,
    final_dir: Path,
    policy_path: Path,
    pipeline_name: str,
    scene_id: str | None,
    dry_run: bool,
) -> dict:
    policy = load_policy(policy_path)
    scene_values = policy.get("scenes", {}).values()
    if policy.get("pipeline_name") != pipeline_name and not any("pipeline_name" in spec for spec in scene_values):
        raise ValueError(f"policy pipeline_name mismatch: {policy.get('pipeline_name')} != {pipeline_name}")
    processed_root = processed_data_root(project_root)
    scene_specs = validate_policy(policy, processed_root, scene_id=scene_id)
    artifact_checks = [
        validate_scene_artifacts(
            project_root=project_root,
            scene_root=processed_root / spec["scene_id"],
            pipeline_name=spec["pipeline_name"],
            output_tag=spec["output_tag"],
            final_dir=final_dir,
        )
        for spec in scene_specs
    ]
    if dry_run:
        return {"status": "validated", "scene_count": len(scene_specs), "scenes": artifact_checks}

    scene_summaries = []
    for spec in scene_specs:
        scene_summary = finalize_scene(
            project_root=project_root,
            scene_root=processed_root / spec["scene_id"],
            output_tag=spec["output_tag"],
            pipeline_name=spec["pipeline_name"],
            final_root=final_dir,
            clean_final_scene=True,
        )
        if scene_summary["status"] != "ready":
            raise RuntimeError(f"{spec['scene_id']} not ready: {scene_summary['reason']}")
        scene_summaries.append(scene_summary)

    reports_root = final_dir / "_reports"
    reports_root.mkdir(parents=True, exist_ok=True)
    write_json(
        reports_root / "phase3_manifest.json",
        {
            "pipeline_name": pipeline_name,
            "final_root": str(final_dir),
            "scene_output_tags": {item["scene_id"]: item["output_tag"] for item in scene_specs},
            "scene_pipeline_names": {item["scene_id"]: item["pipeline_name"] for item in scene_specs},
            "scenes": scene_summaries,
        },
    )
    write_text(reports_root / "phase3_summary.md", build_phase3_summary(scene_summaries, final_dir))
    return {"status": "ready", "scene_count": len(scene_summaries)}


def package_final_submission(
    project_root: Path,
    final_dir: Path,
    policy_path: Path,
    archive_path: Path,
    jpeg_quality: int | None = None,
    max_archive_bytes: int | None = None,
) -> dict:
    if jpeg_quality is not None and not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 1 and 100")
    policy = load_policy(policy_path)
    processed_root = processed_data_root(project_root)
    specs = validate_policy(policy, processed_root)
    expected_members: list[tuple[Path, str]] = []
    expected_scenes: set[str] = set()

    for spec in specs:
        manifest = read_json(processed_root / spec["scene_id"] / "manifest.json")
        scene_name = Path(manifest["source_scene"]).name
        scene_dir = final_dir / scene_name
        test_pose_csv = Path(manifest.get("test_pose_csv", Path(manifest["source_scene"]) / "test" / "test_poses.csv"))
        if not scene_dir.is_dir():
            raise ValueError(f"missing final scene: {scene_name}")
        expected_scenes.add(scene_name)
        with test_pose_csv.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        expected_names = [row["image_name"] for row in rows]
        if any(Path(name).name != name for name in expected_names):
            raise ValueError(f"nested or unsafe image name in {scene_name}")
        actual_names = sorted(path.name for path in scene_dir.iterdir() if path.is_file())
        if set(actual_names) != set(expected_names) or len(actual_names) != len(expected_names):
            raise ValueError(f"final image names do not match test poses for {scene_name}")
        for row in rows:
            image_path = scene_dir / row["image_name"]
            with Image.open(image_path) as image:
                if image.mode != "RGB":
                    raise ValueError(f"non-RGB final image: {image_path}")
                expected_size = (int(row["width"]), int(row["height"]))
                if image.size != expected_size:
                    raise ValueError(f"final image size mismatch: {image_path}")
            expected_members.append((image_path, f"{scene_name}/{row['image_name']}"))

    actual_scenes = {path.name for path in final_dir.iterdir() if path.is_dir() and path.name != "_reports"}
    if actual_scenes != expected_scenes:
        raise ValueError(f"final scenes do not match policy: expected={sorted(expected_scenes)} actual={sorted(actual_scenes)}")

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_suffix(archive_path.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for image_path, member in expected_members:
            if jpeg_quality is not None and image_path.suffix.lower() in {".jpg", ".jpeg"}:
                with Image.open(image_path) as image:
                    encoded = io.BytesIO()
                    image.save(encoded, "JPEG", quality=jpeg_quality, subsampling=0, optimize=True)
                archive.writestr(member, encoded.getvalue())
            else:
                archive.write(image_path, member)
    if max_archive_bytes is not None and temporary.stat().st_size > max_archive_bytes:
        size = temporary.stat().st_size
        temporary.unlink()
        raise ValueError(f"submission archive exceeds limit: {size} > {max_archive_bytes} bytes")
    temporary.replace(archive_path)
    expected_archive_names = sorted(member for _, member in expected_members)
    with zipfile.ZipFile(archive_path) as archive:
        if sorted(archive.namelist()) != expected_archive_names or archive.testzip() is not None:
            raise RuntimeError("submission archive verification failed")
    return {
        "status": "ready",
        "archive_path": str(archive_path),
        "archive_sha256": sha256_file(archive_path),
        "scene_count": len(expected_scenes),
        "image_count": len(expected_members),
        "size_bytes": archive_path.stat().st_size,
        "jpeg_quality": jpeg_quality,
        "max_archive_bytes": max_archive_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--final-dir", default="final")
    parser.add_argument("--policy-path", required=True)
    parser.add_argument("--pipeline-name", default="phase2_real")
    parser.add_argument("--scene-id")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--package-only", action="store_true")
    parser.add_argument("--archive-path")
    parser.add_argument("--jpeg-quality", type=int)
    parser.add_argument("--max-archive-mib", type=float)
    args = parser.parse_args()
    project_root = Path(args.project_root).resolve()
    final_dir = Path(args.final_dir)
    if not final_dir.is_absolute():
        final_dir = project_root / final_dir
    policy_path = Path(args.policy_path)
    if not policy_path.is_absolute():
        policy_path = project_root / policy_path
    if args.package_only:
        if not args.archive_path:
            parser.error("--package-only requires --archive-path")
        archive_path = Path(args.archive_path)
        if not archive_path.is_absolute():
            archive_path = project_root / archive_path
        max_archive_bytes = int(args.max_archive_mib * 1024 * 1024) if args.max_archive_mib is not None else None
        payload = package_final_submission(
            project_root,
            final_dir.resolve(),
            policy_path.resolve(),
            archive_path.resolve(),
            jpeg_quality=args.jpeg_quality,
            max_archive_bytes=max_archive_bytes,
        )
    else:
        payload = run_mixed_finalize(
            project_root=project_root,
            final_dir=final_dir.resolve(),
            policy_path=policy_path.resolve(),
            pipeline_name=args.pipeline_name,
            scene_id=args.scene_id,
            dry_run=args.dry_run,
        )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
