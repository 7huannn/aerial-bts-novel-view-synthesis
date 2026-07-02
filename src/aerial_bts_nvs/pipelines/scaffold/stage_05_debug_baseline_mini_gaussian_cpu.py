from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from ...common.geometry import project_for_frame
from ...common.io import read_image, read_json, read_mask, read_ply, relpath, resolve_from_manifest, write_json, write_text
from ...common.layout import project_root_from_scene_dir, scaffold_step_root
from ...common.metrics import aggregate_empty_metrics, compare_images, reduce_metrics


def stage_05_debug_baseline_mini_gaussian_cpu(manifest_path: Path) -> None:
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    scene_id = manifest["scene_id"]
    step_root = scaffold_step_root(project_root_from_scene_dir(scene_dir), scene_id, "05_debug_baseline_mini_gaussian_cpu")
    render_root = step_root / "renders"
    validation_root = step_root / "validation"
    render_root.mkdir(parents=True, exist_ok=True)
    validation_root.mkdir(parents=True, exist_ok=True)

    points, base_colors = read_ply(resolve_from_manifest(scene_dir, manifest["artifacts"]["stage_d"]["sparse_point_cloud"]))
    colors = fit_point_colors(manifest, scene_dir, points, base_colors)
    scales = estimate_scales(points, manifest)
    opacities = np.full((len(points),), 0.55, dtype=np.float32)

    checkpoints = [
        {"step": 0, **evaluate_model(manifest, scene_dir, points, base_colors, scales, opacities, render_root, prefix="bootstrap", write_images=False)},
    ]
    locked_metrics = evaluate_model(manifest, scene_dir, points, colors, scales, opacities, render_root, prefix="locked", write_images=True)
    checkpoints.append({"step": 1, **locked_metrics})

    np.savez_compressed(step_root / "mini_gaussian_cpu_checkpoint_locked.npz", points=points, colors=colors, scales=scales, opacities=opacities)
    write_json(step_root / "mini_gaussian_cpu_training_log.json", {"backend": "mini_gaussian_cpu", "checkpoints": checkpoints})
    write_text(
        step_root / "mini_gaussian_cpu_experiment_card.md",
        "\n".join(
            [
                f"# Stage E Baseline - {scene_id}",
                "",
                "- backbone: mini_gaussian_cpu",
                "- init: Stage D sparse point cloud",
                "- masks: applied during color fitting and metrics",
                "- note: this is debug baseline, not full CUDA 3DGS",
                "",
                f"- train_psnr: {locked_metrics['train']['psnr']:.3f}",
                f"- heldout_psnr: {locked_metrics['heldout']['psnr']:.3f}",
                f"- heldout_ssim: {locked_metrics['heldout']['ssim']:.4f}",
                f"- heldout_lpips_proxy: {locked_metrics['heldout']['lpips_proxy']:.4f}",
            ]
        ),
    )
    write_text(
        validation_root / "mini_gaussian_cpu_heldout_validation.md",
        "\n".join(
            [
                f"# Held-out Validation - {scene_id}",
                "",
                f"- train_psnr: {locked_metrics['train']['psnr']:.3f}",
                f"- heldout_psnr: {locked_metrics['heldout']['psnr']:.3f}",
                f"- heldout_ssim: {locked_metrics['heldout']['ssim']:.4f}",
                f"- heldout_lpips_proxy: {locked_metrics['heldout']['lpips_proxy']:.4f}",
            ]
        ),
    )
    build_visual_sheet(manifest, scene_dir, render_root / "locked" / "train", render_root / "locked" / "heldout", validation_root / "visual_sheet_v1.png")
    manifest["artifacts"]["stage_e"] = {
        "backend": "mini_gaussian_cpu",
        "checkpoint": relpath(step_root / "mini_gaussian_cpu_checkpoint_locked.npz", scene_dir),
        "train_psnr": locked_metrics["train"]["psnr"],
        "heldout_psnr": locked_metrics["heldout"]["psnr"],
    }
    write_json(manifest_path, manifest)


def evaluate_model(
    manifest: dict,
    scene_dir: Path,
    points: np.ndarray,
    colors: np.ndarray,
    scales: np.ndarray,
    opacities: np.ndarray,
    render_root: Path,
    prefix: str,
    write_images: bool,
) -> dict:
    metrics = {"train": aggregate_empty_metrics(), "heldout": aggregate_empty_metrics()}
    for split_name in ("train", "heldout"):
        split_dir = render_root / prefix / split_name
        if write_images:
            if split_dir.exists():
                shutil.rmtree(split_dir)
            split_dir.mkdir(parents=True, exist_ok=True)
        split_metrics = []
        for frame in [frame for frame in manifest["frames"] if frame["split"] == split_name]:
            image = read_image(resolve_from_manifest(scene_dir, frame["image_path"]))
            render = render_mini_gaussian_cpu(points, colors, scales, opacities, frame["intrinsics"], np.asarray(frame["pose_c2w"], dtype=np.float32), image.shape[:2])
            if write_images:
                Image.fromarray(render).save(split_dir / f"{frame['frame_id']}.png")
            split_metrics.append(compare_images(image, render, read_mask(resolve_from_manifest(scene_dir, frame["mask_path"]))))
        metrics[split_name] = reduce_metrics(split_metrics)
    return metrics


def fit_point_colors(manifest: dict, scene_dir: Path, points: np.ndarray, base_colors: np.ndarray) -> np.ndarray:
    accum = np.zeros_like(base_colors, dtype=np.float64)
    counts = np.zeros((len(points), 1), dtype=np.float64)
    for frame in manifest["frames"]:
        if frame["split"] != "train":
            continue
        image = read_image(resolve_from_manifest(scene_dir, frame["image_path"]))
        mask = read_mask(resolve_from_manifest(scene_dir, frame["mask_path"]))
        pixels, depth = project_for_frame(points, frame)
        valid = (depth > 0.0) & (pixels[:, 0] >= 0) & (pixels[:, 1] >= 0) & (pixels[:, 0] < image.shape[1]) & (pixels[:, 1] < image.shape[0])
        xs = pixels[valid, 0].astype(np.int32)
        ys = pixels[valid, 1].astype(np.int32)
        keep = mask[ys, xs] > 0
        valid_ids = np.where(valid)[0][keep]
        if not len(valid_ids):
            continue
        accum[valid_ids] += image[ys[keep], xs[keep]].astype(np.float64)
        counts[valid_ids] += 1.0
    colors = base_colors.astype(np.float64)
    use = counts[:, 0] > 0
    colors[use] = accum[use] / counts[use]
    return np.clip(colors, 0, 255).astype(np.uint8)


def estimate_scales(points: np.ndarray, manifest: dict) -> np.ndarray:
    center = points.mean(axis=0)
    radius = float(np.median(np.linalg.norm(points - center, axis=1)))
    height = max((frame["intrinsics"]["height"] for frame in manifest["frames"]), default=240)
    return np.full((len(points),), max(radius / max(height, 1), 0.01) * 16.0, dtype=np.float32)


def render_mini_gaussian_cpu(
    points: np.ndarray,
    colors: np.ndarray,
    scales: np.ndarray,
    opacities: np.ndarray,
    intrinsics: dict,
    c2w: np.ndarray,
    image_hw: tuple[int, int],
) -> np.ndarray:
    height, width = image_hw
    image = np.zeros((height, width, 3), dtype=np.float32)
    alpha = np.zeros((height, width), dtype=np.float32)
    background = np.array([0.78, 0.80, 0.86], dtype=np.float32)
    pixels, depth = project_for_frame(points, {"intrinsics": intrinsics, "pose_c2w": c2w.tolist()})
    for idx in np.argsort(depth):
        z = depth[idx]
        if z <= 0.0:
            continue
        x, y = pixels[idx]
        if x < 0 or y < 0 or x >= width or y >= height:
            continue
        sigma = max(1.2, min(6.0, float(scales[idx] * intrinsics["fx"] / max(z, 1e-3))))
        radius = int(math.ceil(2.5 * sigma))
        x0 = max(0, int(x) - radius)
        x1 = min(width, int(x) + radius + 1)
        y0 = max(0, int(y) - radius)
        y1 = min(height, int(y) + radius + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        xs = np.arange(x0, x1, dtype=np.float32)
        ys = np.arange(y0, y1, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys)
        weight = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / max(2.0 * sigma * sigma, 1e-6)) * float(opacities[idx])
        contrib = weight * (1.0 - alpha[y0:y1, x0:x1])
        image[y0:y1, x0:x1] += contrib[..., None] * (colors[idx].astype(np.float32) / 255.0)
        alpha[y0:y1, x0:x1] += contrib
    image += (1.0 - alpha)[..., None] * background
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def build_visual_sheet(manifest: dict, scene_dir: Path, train_dir: Path, heldout_dir: Path, out_path: Path) -> None:
    picks = []
    for split, render_dir in (("train", train_dir), ("heldout", heldout_dir)):
        for frame in [frame for frame in manifest["frames"] if frame["split"] == split][:2]:
            picks.append(np.concatenate([read_image(resolve_from_manifest(scene_dir, frame["image_path"])), read_image(render_dir / f"{frame['frame_id']}.png")], axis=1))
    if picks:
        Image.fromarray(np.concatenate(picks, axis=0)).save(out_path)
