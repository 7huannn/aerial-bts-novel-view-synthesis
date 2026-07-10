from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from aerial_bts_nvs.common.io import read_image, read_json, read_mask, sha256_file, write_json, write_text
from aerial_bts_nvs.common.layout import pipeline_root, processed_data_root
from aerial_bts_nvs.common.metrics import (
    compare_images,
    compute_dists_value,
    compute_lpips_value,
    reduce_metrics,
    try_create_dists,
    try_create_lpips,
)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def load_roi_manifest(path: Path) -> dict:
    return read_json(path)


def require_roi_scene(roi_manifest: dict, scene_id: str) -> None:
    if scene_id not in roi_manifest:
        raise ValueError(
            f"missing ROI scene in manifest: {scene_id}. "
            "Update optimize/roi_manifest.json before running Breakout eval."
        )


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


def build_metric_context() -> dict:
    lpips_model = try_create_lpips("cpu")
    dists_model = try_create_dists("cpu")
    return {
        "lpips_model": lpips_model,
        "dists_model": dists_model,
        "metric_sources": {
            "lpips": "lpips" if lpips_model is not None else "proxy_mean_absolute_error_only",
            "dists": "dists" if dists_model is not None else "proxy_mean_absolute_error_only",
        },
    }


def compare_images_with_optional_metrics(
    reference: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    metric_context: dict,
) -> dict:
    metric = compare_images(reference, prediction, mask)
    lpips_model = metric_context["lpips_model"]
    dists_model = metric_context["dists_model"]
    if lpips_model is not None:
        metric["lpips"] = compute_lpips_value(lpips_model, reference, prediction, mask)
    if dists_model is not None:
        metric["dists"] = compute_dists_value(dists_model, reference, prediction, mask)
    return metric


def git_state(project_root: Path) -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_root, check=True, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=project_root, check=True, capture_output=True, text=True).stdout.strip())
        return commit, dirty
    except Exception:
        return None, None


def discover_config_path(run_root: Path) -> Path | None:
    candidates = sorted((run_root / "02_train_splatfacto").rglob("config.yml"))
    legacy = run_root / "02_train" / "config.yml"
    if candidates:
        return candidates[-1]
    return legacy if legacy.exists() else None


def discover_checkpoint_step(run_root: Path) -> int | None:
    candidates = sorted((run_root / "02_train_splatfacto").rglob("step-*.ckpt"))
    if not candidates:
        return None
    match = re.search(r"step-(\d+)\.ckpt", candidates[-1].name)
    return int(match.group(1)) if match else None


def discover_phase2_profile(run_root: Path, policy: dict, scene_id: str, output_tag: str) -> str:
    cards = sorted((run_root / "03_render_eval" / "reports").glob("*experiment_card.md"))
    for card in cards:
        for line in card.read_text(encoding="utf-8").splitlines():
            if line.startswith("- profile:"):
                return line.split(":", 1)[1].strip()
    config_path = discover_config_path(run_root)
    if config_path is not None:
        match = re.search(r"^method_name:\s*(\S+)", config_path.read_text(encoding="utf-8"), re.MULTILINE)
        if match:
            return match.group(1)
    policy_scene = policy.get("scenes", {}).get(scene_id, {})
    if policy_scene.get("output_tag") == output_tag:
        return policy_scene.get("phase2_profile", "unknown")
    return "unknown"


def image_set_sha256(render_root: Path) -> str:
    images = sorted(path for path in render_root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    digest = hashlib.sha256()
    for path in images:
        digest.update(path.name.encode("utf-8"))
        digest.update(sha256_file(path).encode("ascii"))
    return digest.hexdigest()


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
    heldout_render_root: Path,
) -> dict:
    target_images = sorted(
        path for path in render_root.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not target_images:
        raise ValueError(f"no target images found: {render_root}")
    first = target_images[0]
    middle = target_images[len(target_images) // 2]
    last = target_images[-1]
    with Image.open(first) as first_image:
        width, height = first_image.size
    git_commit, git_dirty = git_state(project_root)
    config_path = discover_config_path(run_root)
    payload = {
        "scene_id": scene_id,
        "submission_scene_name": Path(manifest["source_scene"]).name,
        "pipeline_name": pipeline_name,
        "output_tag": output_tag,
        "phase2_profile": discover_phase2_profile(run_root, policy, scene_id, output_tag),
        "run_root": str(run_root),
        "render_root": str(render_root.parent),
        "config_path": str(config_path) if config_path is not None else None,
        "target_render_root": str(render_root),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "checkpoint_step": discover_checkpoint_step(run_root),
        "num_target_images": len(target_images),
        "heldout_render_root": str(heldout_render_root),
        "heldout_render_set_sha256": image_set_sha256(heldout_render_root),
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


def load_existing_quality_lab(
    run_root: Path,
    output_tag: str,
    heldout_render_root: Path,
    roi_manifest_path: Path,
) -> dict | None:
    quality_root = run_root / "quality_lab"
    roi_metrics_path = quality_root / "roi_metrics.json"
    provenance_path = quality_root / "provenance.json"
    if not (roi_metrics_path.exists() and provenance_path.exists()):
        return None
    provenance = read_json(provenance_path)
    roi_metrics = read_json(roi_metrics_path)
    if provenance.get("output_tag") != output_tag:
        return None
    if provenance.get("heldout_render_root") != str(heldout_render_root):
        return None
    if provenance.get("heldout_render_set_sha256") != image_set_sha256(heldout_render_root):
        return None
    if roi_metrics.get("roi_manifest_sha256") != sha256_file(roi_manifest_path):
        return None
    payload = provenance | roi_metrics
    payload.setdefault(
        "metric_sources",
        {
            "lpips": "proxy_mean_absolute_error_only",
            "dists": "proxy_mean_absolute_error_only",
        },
    )
    payload.setdefault(
        "verdict",
        build_single_run_verdict(payload["metric_sources"]),
    )
    payload.setdefault("roi_montage_path", None)
    return payload


def render_single_run_summary(provenance: dict, roi_metrics: dict) -> str:
    return "\n".join(
        [
            f"# Quality Lab Summary - {provenance['scene_id']}",
            "",
            f"- output_tag: {provenance['output_tag']}",
            f"- phase2_profile: {provenance.get('phase2_profile')}",
            f"- config_path: {provenance['config_path']}",
            f"- heldout_full_frame_psnr: {roi_metrics['heldout_full_frame']['psnr']:.4f}",
            f"- heldout_roi_psnr: {roi_metrics['heldout_roi']['psnr']:.4f}",
            f"- metric_source_lpips: {roi_metrics['metric_sources']['lpips']}",
            f"- metric_source_dists: {roi_metrics['metric_sources']['dists']}",
            f"- verdict: {roi_metrics['verdict']['status']}",
            f"- frame_count_with_roi: {roi_metrics['frame_count_with_roi']}",
            f"- roi_montage: {roi_metrics.get('roi_montage_path', 'n/a')}",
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
            f"- verdict: {payload['verdict']['status']}",
            f"- full_frame_delta_psnr: {payload['full_frame_delta']['psnr']:.4f}",
            f"- roi_delta_psnr: {payload['roi_delta']['psnr']:.4f}",
        ]
    )


def write_roi_crop_artifacts(
    quality_root: Path,
    frame_id: str,
    gt_crop: np.ndarray,
    pred_crop: np.ndarray,
) -> dict[str, str]:
    roi_root = quality_root / "roi_crops" / "heldout"
    roi_root.mkdir(parents=True, exist_ok=True)
    gt_path = roi_root / f"{frame_id}_gt.png"
    pred_path = roi_root / f"{frame_id}_pred.png"
    compare_path = roi_root / f"{frame_id}_compare.png"
    Image.fromarray(gt_crop).save(gt_path)
    Image.fromarray(pred_crop).save(pred_path)
    Image.fromarray(np.concatenate([gt_crop, pred_crop], axis=1)).save(compare_path)
    return {
        "gt": str(gt_path),
        "pred": str(pred_path),
        "compare": str(compare_path),
    }


def write_roi_montage(quality_root: Path, strips: list[np.ndarray]) -> str | None:
    if not strips:
        return None
    width = max(strip.shape[1] for strip in strips)
    height = sum(strip.shape[0] for strip in strips)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    cursor = 0
    for strip in strips:
        strip_height, strip_width = strip.shape[:2]
        canvas[cursor : cursor + strip_height, :strip_width] = strip
        cursor += strip_height
    montage_path = quality_root / "roi_crops" / "heldout_montage.png"
    montage_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(montage_path)
    return str(montage_path)


def build_single_run_verdict(metric_sources: dict[str, str]) -> dict:
    return {
        "status": "needs-human-review",
        "reason": "single-run smoke report does not satisfy compare, CLIP, or human review gates yet",
        "missing_requirements": [
            "compare against a baseline output tag",
            f"ROI LPIPS source: {metric_sources['lpips']}",
            f"ROI DISTS source: {metric_sources['dists']}",
            "CLIP-on-BTS or task proxy not computed",
            "human side-by-side review pending",
        ],
    }


def build_compare_verdict(base: dict, candidate: dict, recommended_tag: str) -> dict:
    roi_psnr_delta = candidate["heldout_roi"]["psnr"] - base["heldout_roi"]["psnr"]
    roi_ssim_delta = candidate["heldout_roi"]["ssim"] - base["heldout_roi"]["ssim"]
    full_frame_psnr_delta = candidate["heldout_full_frame"]["psnr"] - base["heldout_full_frame"]["psnr"]
    lpips_available = (
        base["metric_sources"]["lpips"] == "lpips" and candidate["metric_sources"]["lpips"] == "lpips"
    )
    dists_available = (
        base["metric_sources"]["dists"] == "dists" and candidate["metric_sources"]["dists"] == "dists"
    )
    if roi_psnr_delta < 0.0 and roi_ssim_delta < 0.0:
        return {"status": "kill", "reason": "ROI regressed in smoke compare", "missing_requirements": []}
    if full_frame_psnr_delta < -0.05:
        return {"status": "kill", "reason": "unsafe full-frame PSNR regression", "missing_requirements": []}
    if (
        recommended_tag == candidate["output_tag"]
        and lpips_available
        and dists_available
        and candidate["heldout_roi"].get("lpips", float("inf")) < base["heldout_roi"].get("lpips", float("inf"))
        and candidate["heldout_roi"].get("dists", float("inf")) < base["heldout_roi"].get("dists", float("inf"))
    ):
        return {
            "status": "promote",
            "reason": "ROI perceptual metrics improved with safe full-frame delta",
            "missing_requirements": [
                "CLIP-on-BTS or task proxy not computed",
                "human side-by-side review pending",
            ],
        }
    return {
        "status": "needs-human-review",
        "reason": "smoke compare is inconclusive or proxy-only",
        "missing_requirements": [
            f"ROI LPIPS source: {candidate['metric_sources']['lpips']}",
            f"ROI DISTS source: {candidate['metric_sources']['dists']}",
            "CLIP-on-BTS or task proxy not computed",
            "human side-by-side review pending",
        ],
    }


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
    require_roi_scene(roi_manifest, scene_id)
    metric_context = build_metric_context()
    scene_root = processed_data_root(project_root) / scene_id
    scene_manifest_path = scene_root / "manifest.json"
    manifest = read_json(scene_manifest_path)
    run_root = pipeline_root(project_root, scene_id, pipeline_name, output_tag)
    heldout_render_root = run_root / "03_render_eval" / "renders" / "heldout"
    existing_quality_lab = load_existing_quality_lab(
        run_root,
        output_tag,
        heldout_render_root,
        roi_manifest_path,
    )
    if existing_quality_lab is not None:
        return existing_quality_lab
    validation_metrics_path = run_root / "03_render_eval" / "validation" / "render_metrics.json"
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
        heldout_render_root,
    )
    validation_payload = read_json(validation_metrics_path)
    roi_items = []
    full_frame_items = []
    masked_items = []
    per_frame = []
    roi_strips = []
    quality_root = run_root / "quality_lab"
    quality_root.mkdir(parents=True, exist_ok=True)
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
        gt_crop = crop_rgb(gt, roi)
        pred_crop = crop_rgb(pred, roi)
        mask_crop = crop_gray(mask, roi)
        masked_metric = compare_images_with_optional_metrics(gt, pred, mask, metric_context)
        full_frame_metric = compare_images_with_optional_metrics(
            gt,
            pred,
            np.full(gt.shape[:2], 255, dtype=np.uint8),
            metric_context,
        )
        metric = compare_images_with_optional_metrics(gt_crop, pred_crop, mask_crop, metric_context)
        artifacts = write_roi_crop_artifacts(quality_root, frame["frame_id"], gt_crop, pred_crop)
        roi_items.append(metric)
        full_frame_items.append(full_frame_metric)
        masked_items.append(masked_metric)
        roi_strips.append(np.concatenate([gt_crop, pred_crop], axis=1))
        per_frame.append(
            {
                "frame_id": frame["frame_id"],
                "roi": list(roi),
                "metrics": metric,
                "artifacts": artifacts,
            }
        )
    if not per_frame:
        raise ValueError(f"no heldout ROI frames were evaluated for scene: {scene_id}")
    roi_montage_path = write_roi_montage(quality_root, roi_strips)
    roi_metrics = {
        "scene_id": scene_id,
        "output_tag": output_tag,
        "frame_count_with_roi": len(per_frame),
        "heldout_full_frame": resolve_heldout_full_frame_metrics(validation_payload),
        "heldout_full_frame_eval": reduce_metrics(full_frame_items),
        "heldout_masked_eval": reduce_metrics(masked_items),
        "heldout_roi": reduce_metrics(roi_items),
        "per_frame": per_frame,
        "metric_sources": metric_context["metric_sources"],
        "roi_manifest_path": str(roi_manifest_path),
        "roi_manifest_sha256": sha256_file(roi_manifest_path),
        "roi_montage_path": roi_montage_path,
    }
    roi_metrics["verdict"] = build_single_run_verdict(roi_metrics["metric_sources"])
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
        "metric_sources": {
            "a": base["metric_sources"],
            "b": candidate["metric_sources"],
        },
        "recommended_tag": recommended_tag,
        "reason": reason,
    }
    if "lpips" in base["heldout_roi"] and "lpips" in candidate["heldout_roi"]:
        payload["roi_delta"]["lpips"] = candidate["heldout_roi"]["lpips"] - base["heldout_roi"]["lpips"]
    if "dists" in base["heldout_roi"] and "dists" in candidate["heldout_roi"]:
        payload["roi_delta"]["dists"] = candidate["heldout_roi"]["dists"] - base["heldout_roi"]["dists"]
    payload["verdict"] = build_compare_verdict(base, candidate, recommended_tag)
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
