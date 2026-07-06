from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from aerial_bts_nvs.common.io import read_image, read_json, read_mask, sha256_file, write_json, write_text
from aerial_bts_nvs.common.layout import pipeline_root, processed_data_root
from aerial_bts_nvs.common.metrics import compare_images, reduce_metrics

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def load_roi_manifest(path: Path) -> dict:
    return read_json(path)


def resolve_heldout_full_frame_metrics(validation_payload: dict) -> dict:
    metrics = validation_payload["metrics"]
    return metrics.get("heldout_full_frame", metrics["heldout"])


def resolve_roi(roi_manifest: dict, scene_id: str, split_name: str, frame_name: str) -> tuple[int, int, int, int]:
    scene = roi_manifest.get(scene_id)
    if scene is None:
        raise ValueError(f"missing ROI scene: {scene_id}")
    split_overrides = scene.get(split_name, {})
    if frame_name in split_overrides:
        return tuple(split_overrides[frame_name])
    if "default_roi" in scene:
        return tuple(scene["default_roi"])
    raise ValueError(f"missing ROI for {scene_id}:{split_name}:{frame_name}")


def validate_roi_bounds(image: np.ndarray, roi: tuple[int, int, int, int]) -> None:
    x, y, w, h = roi
    height, width = image.shape[:2]
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError(f"invalid ROI rectangle: {roi}")
    if x + w > width or y + h > height:
        raise ValueError(f"ROI out of bounds for image size {(width, height)}: {roi}")


def crop_rgb(image: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    validate_roi_bounds(image, roi)
    return image[y : y + h, x : x + w]


def crop_gray(image: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    validate_roi_bounds(image, roi)
    return image[y : y + h, x : x + w]


def load_mask_or_white(scene_root: Path, frame: dict, image_shape: tuple[int, int]) -> np.ndarray:
    mask_value = frame.get("mask_path")
    if not mask_value:
        return np.full(image_shape, 255, dtype=np.uint8)
    mask_path = (scene_root / mask_value).resolve()
    if not mask_path.exists():
        return np.full(image_shape, 255, dtype=np.uint8)
    try:
        return read_mask(mask_path)
    except Exception:
        return np.full(image_shape, 255, dtype=np.uint8)


def git_state(project_root: Path) -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_root, check=True, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=project_root, check=True, capture_output=True, text=True).stdout.strip())
        return commit, dirty
    except Exception:
        return None, None


def discover_checkpoint_step(run_root: Path) -> int | None:
    config_path = run_root / "02_train" / "config.yml"
    if not config_path.exists():
        return None
    text = config_path.read_text(encoding="utf-8")
    match = re.search(r"step-(\d+)\.ckpt", text)
    return int(match.group(1)) if match else None


def build_provenance_payload(
    project_root: Path,
    scene_id: str,
    pipeline_name: str,
    output_tag: str,
    policy: dict,
    manifest: dict,
    scene_manifest_path: Path,
    run_root: Path,
    render_root: Path,
) -> dict:
    target_images = sorted(
        path for path in render_root.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not target_images:
        raise ValueError(f"no target images found: {render_root}")
    first = target_images[0]
    middle = target_images[len(target_images) // 2]
    last = target_images[-1]
    width, height = Image.open(first).size
    git_commit, git_dirty = git_state(project_root)
    payload = {
        "scene_id": scene_id,
        "submission_scene_name": Path(manifest["source_scene"]).name,
        "pipeline_name": pipeline_name,
        "output_tag": output_tag,
        "phase2_profile": policy.get("scenes", {}).get(scene_id, {}).get("phase2_profile"),
        "run_root": str(run_root),
        "render_root": str(render_root.parent),
        "config_path": str(run_root / "02_train" / "config.yml"),
        "target_render_root": str(render_root),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "checkpoint_step": discover_checkpoint_step(run_root),
        "num_target_images": len(target_images),
        "image_size": [width, height],
        "sample_hashes": {
            "first": {"name": first.name, "sha256": sha256_file(first)},
            "middle": {"name": middle.name, "sha256": sha256_file(middle)},
            "last": {"name": last.name, "sha256": sha256_file(last)},
        },
    }
    if scene_manifest_path.exists():
        payload["scene_manifest_sha256"] = sha256_file(scene_manifest_path)
    return payload


def render_single_run_summary(provenance: dict, roi_metrics: dict) -> str:
    return "\n".join(
        [
            f"# Quality Lab Summary - {provenance['scene_id']}",
            "",
            f"- output_tag: {provenance['output_tag']}",
            f"- phase2_profile: {provenance.get('phase2_profile')}",
            f"- heldout_full_frame_psnr: {roi_metrics['heldout_full_frame']['psnr']:.4f}",
            f"- heldout_roi_psnr: {roi_metrics['heldout_roi']['psnr']:.4f}",
            f"- frame_count_with_roi: {roi_metrics['frame_count_with_roi']}",
        ]
    )


def render_compare_markdown(payload: dict) -> str:
    return "\n".join(
        [
            f"# Quality Lab Compare - {payload['scene_id']}",
            "",
            f"- output_tag_a: {payload['output_tag_a']}",
            f"- output_tag_b: {payload['output_tag_b']}",
            f"- recommended_tag: {payload['recommended_tag']}",
            f"- reason: {payload['reason']}",
            f"- full_frame_delta_psnr: {payload['full_frame_delta']['psnr']:.4f}",
            f"- roi_delta_psnr: {payload['roi_delta']['psnr']:.4f}",
        ]
    )


def evaluate_single_run(
    project_root: Path,
    scene_id: str,
    pipeline_name: str,
    output_tag: str,
    policy_path: Path,
    roi_manifest_path: Path,
) -> dict:
    policy = read_json(policy_path)
    if policy.get("pipeline_name") != pipeline_name:
        raise ValueError(f"policy pipeline_name mismatch: {policy.get('pipeline_name')} != {pipeline_name}")
    roi_manifest = load_roi_manifest(roi_manifest_path)
    scene_root = processed_data_root(project_root) / scene_id
    scene_manifest_path = scene_root / "manifest.json"
    manifest = read_json(scene_manifest_path)
    run_root = pipeline_root(project_root, scene_id, pipeline_name, output_tag)
    validation_metrics_path = run_root / "03_render_eval" / "validation" / "render_metrics.json"
    heldout_render_root = run_root / "03_render_eval" / "renders" / "heldout"
    target_render_root = run_root / "03_render_eval" / "renders" / "target"
    provenance = build_provenance_payload(
        project_root,
        scene_id,
        pipeline_name,
        output_tag,
        policy,
        manifest,
        scene_manifest_path,
        run_root,
        target_render_root,
    )
    validation_payload = read_json(validation_metrics_path)
    roi_items = []
    per_frame = []
    for frame in manifest["frames"]:
        if frame["split"] != "heldout":
            continue
        roi = resolve_roi(roi_manifest, scene_id, "heldout", frame["frame_id"])
        gt = read_image((scene_root / frame["image_path"]).resolve())
        pred = read_image(heldout_render_root / f"{frame['frame_id']}.png")
        mask = load_mask_or_white(scene_root, frame, gt.shape[:2])
        validate_roi_bounds(gt, roi)
        validate_roi_bounds(pred, roi)
        validate_roi_bounds(mask, roi)
        metric = compare_images(crop_rgb(gt, roi), crop_rgb(pred, roi), crop_gray(mask, roi))
        roi_items.append(metric)
        per_frame.append({"frame_id": frame["frame_id"], "roi": list(roi), "metrics": metric})
    if not per_frame:
        raise ValueError(f"no heldout ROI frames were evaluated for scene: {scene_id}")
    roi_metrics = {
        "scene_id": scene_id,
        "output_tag": output_tag,
        "frame_count_with_roi": len(per_frame),
        "heldout_full_frame": resolve_heldout_full_frame_metrics(validation_payload),
        "heldout_roi": reduce_metrics(roi_items),
        "per_frame": per_frame,
    }
    quality_root = run_root / "quality_lab"
    quality_root.mkdir(parents=True, exist_ok=True)
    write_json(quality_root / "provenance.json", provenance)
    write_json(quality_root / "roi_metrics.json", roi_metrics)
    write_text(quality_root / "summary.md", render_single_run_summary(provenance, roi_metrics))
    return provenance | roi_metrics


def recommend_tag(base_metrics: dict, candidate_metrics: dict) -> tuple[str, str]:
    roi_delta = candidate_metrics["heldout_roi"]["psnr"] - base_metrics["heldout_roi"]["psnr"]
    full_delta = candidate_metrics["heldout_full_frame"]["psnr"] - base_metrics["heldout_full_frame"]["psnr"]
    if roi_delta > 0.05 and full_delta > -0.05:
        return (
            candidate_metrics["output_tag"],
            f"ROI PSNR improved by {roi_delta:.4f} with acceptable full-frame delta {full_delta:.4f}",
        )
    return base_metrics["output_tag"], f"Keep baseline; ROI delta {roi_delta:.4f}, full-frame delta {full_delta:.4f}"


def compare_runs(
    project_root: Path,
    scene_id: str,
    pipeline_name: str,
    output_tag_a: str,
    output_tag_b: str,
    policy_path: Path,
    roi_manifest_path: Path,
) -> dict:
    base = evaluate_single_run(project_root, scene_id, pipeline_name, output_tag_a, policy_path, roi_manifest_path)
    candidate = evaluate_single_run(project_root, scene_id, pipeline_name, output_tag_b, policy_path, roi_manifest_path)
    recommended_tag, reason = recommend_tag(base, candidate)
    payload = {
        "scene_id": scene_id,
        "output_tag_a": output_tag_a,
        "output_tag_b": output_tag_b,
        "full_frame_delta": {
            "psnr": candidate["heldout_full_frame"]["psnr"] - base["heldout_full_frame"]["psnr"],
            "ssim": candidate["heldout_full_frame"]["ssim"] - base["heldout_full_frame"]["ssim"],
            "lpips_proxy": candidate["heldout_full_frame"]["lpips_proxy"] - base["heldout_full_frame"]["lpips_proxy"],
        },
        "roi_delta": {
            "psnr": candidate["heldout_roi"]["psnr"] - base["heldout_roi"]["psnr"],
            "ssim": candidate["heldout_roi"]["ssim"] - base["heldout_roi"]["ssim"],
            "lpips_proxy": candidate["heldout_roi"]["lpips_proxy"] - base["heldout_roi"]["lpips_proxy"],
        },
        "recommended_tag": recommended_tag,
        "reason": reason,
    }
    compare_root = pipeline_root(project_root, scene_id, pipeline_name, output_tag_a).parent / "quality_lab_compares"
    compare_root.mkdir(parents=True, exist_ok=True)
    slug = f"compare_{output_tag_a}__vs__{output_tag_b}"
    write_json(compare_root / f"{slug}.json", payload)
    write_text(compare_root / f"{slug}.md", render_compare_markdown(payload))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--pipeline-name", default="phase2_real")
    parser.add_argument("--output-tag", required=True)
    parser.add_argument("--compare-output-tag")
    parser.add_argument("--policy-path", required=True)
    parser.add_argument("--roi-manifest-path", required=True)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    policy_path = Path(args.policy_path)
    if not policy_path.is_absolute():
        policy_path = project_root / policy_path
    roi_manifest_path = Path(args.roi_manifest_path)
    if not roi_manifest_path.is_absolute():
        roi_manifest_path = project_root / roi_manifest_path
    if args.compare_output_tag:
        payload = compare_runs(
            project_root=project_root,
            scene_id=args.scene_id,
            pipeline_name=args.pipeline_name,
            output_tag_a=args.output_tag,
            output_tag_b=args.compare_output_tag,
            policy_path=policy_path.resolve(),
            roi_manifest_path=roi_manifest_path.resolve(),
        )
    else:
        payload = evaluate_single_run(
            project_root=project_root,
            scene_id=args.scene_id,
            pipeline_name=args.pipeline_name,
            output_tag=args.output_tag,
            policy_path=policy_path.resolve(),
            roi_manifest_path=roi_manifest_path.resolve(),
        )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
