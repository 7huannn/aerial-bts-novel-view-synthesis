from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from aerial_bts_nvs.common.metrics_v2 import image_metrics, mean_metrics


FRAME_RE = re.compile(r"DJI_(\d{14})_(\d+)")


def frame_key(frame: dict) -> tuple[int, int]:
    match = FRAME_RE.search(frame["frame_id"])
    return (int(match.group(1)), int(match.group(2))) if match else (0, 0)


def unproject_depth(depth: np.ndarray, frame: dict) -> np.ndarray:
    intr = frame["intrinsics"]
    y, x = np.indices(depth.shape, dtype=np.float32)
    camera = np.stack(
        ((x - intr["cx"]) * depth / intr["fx"], (y - intr["cy"]) * depth / intr["fy"], depth),
        axis=-1,
    )
    pose = np.asarray(frame["pose_c2w"], dtype=np.float32)
    return camera @ pose[:3, :3].T + pose[:3, 3]


def warp_source(
    points_world: np.ndarray,
    source: dict,
    image: np.ndarray,
    source_depth: np.ndarray | None = None,
    source_accumulation: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    pose = np.asarray(source["pose_c2w"], dtype=np.float32)
    camera = (points_world - pose[:3, 3]) @ pose[:3, :3]
    intr = source["intrinsics"]
    z = camera[..., 2]
    safe_z = np.where(z > 1e-6, z, 1.0)
    map_x = (intr["fx"] * camera[..., 0] / safe_z + intr["cx"]).astype(np.float32)
    map_y = (intr["fy"] * camera[..., 1] / safe_z + intr["cy"]).astype(np.float32)
    valid = (z > 1e-6) & (map_x >= 0) & (map_y >= 0) & (map_x < image.shape[1] - 1) & (map_y < image.shape[0] - 1)
    if source_depth is not None:
        visible_depth = cv2.remap(source_depth, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid &= np.abs(z - visible_depth) <= np.maximum(0.05, 0.04 * visible_depth)
    if source_accumulation is not None:
        visible_alpha = cv2.remap(source_accumulation, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid &= visible_alpha > 0.5
    warped = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return warped.astype(np.float32) / 255.0, valid


def align_sample(base: np.ndarray, sample: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = base.shape[:2]
    small_size = (max(1, width // 2), max(1, height // 2))
    filled = np.where(valid[..., None], sample, base)
    base_gray = cv2.cvtColor((base * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    sample_gray = cv2.cvtColor((filled * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    base_small = cv2.resize(base_gray, small_size)
    sample_small = cv2.resize(sample_gray, small_size)
    flow = cv2.calcOpticalFlowFarneback(base_small, sample_small, None, 0.5, 3, 19, 3, 5, 1.2, 0)
    reverse = cv2.calcOpticalFlowFarneback(sample_small, base_small, None, 0.5, 3, 19, 3, 5, 1.2, 0)
    sy, sx = np.indices(base_small.shape, dtype=np.float32)
    reverse_at_match = cv2.remap(reverse, sx + flow[..., 0], sy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    consistent = np.linalg.norm(flow + reverse_at_match, axis=2) < 1.5
    flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR) * 2.0
    y, x = np.indices((height, width), dtype=np.float32)
    map_x, map_y = x + flow[..., 0], y + flow[..., 1]
    aligned = cv2.remap(sample, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    aligned_valid = cv2.remap(valid.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
    aligned_valid &= cv2.resize(consistent.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    return aligned, aligned_valid


def select_sources(frames: list[dict], target: dict, count: int) -> list[dict]:
    key = frame_key(target)
    if key != (0, 0) and all(frame_key(frame) != (0, 0) for frame in frames):
        return sorted(frames, key=lambda frame: abs(frame_key(frame)[1] - key[1]))[:count]
    center = np.asarray(target["pose_c2w"], dtype=np.float32)[:3, 3]
    return sorted(frames, key=lambda frame: np.linalg.norm(np.asarray(frame["pose_c2w"])[:3, 3] - center))[:count]


def fuse_detail(base: np.ndarray, samples: list[np.ndarray], valid_masks: list[np.ndarray], accumulation: np.ndarray, strength: float) -> np.ndarray:
    stack = np.stack(samples)
    valid = np.stack(valid_masks)
    count = valid.sum(axis=0)
    source = np.sum(stack * valid[..., None], axis=0) / np.maximum(count[..., None], 1)
    agreement = np.sum(np.mean(np.abs(stack - source), axis=3) * valid, axis=0) / np.maximum(count, 1)
    support = count >= 2
    source = np.where(support[..., None], source, base)
    # ponytail: transfer only bounded high frequencies; learn a residual only if this public proof passes.
    detail = source - cv2.GaussianBlur(source, (0, 0), 1.0)
    confidence = support * (accumulation[..., 0] > 0.5) * np.exp(-agreement / 0.04)
    fused = base + strength * confidence[..., None] * np.clip(detail, -0.12, 0.12)
    return np.clip(fused * 255.0, 0, 255).astype(np.uint8)


def self_check() -> None:
    frame = {
        "frame_id": "synthetic",
        "intrinsics": {"fx": 4.0, "fy": 4.0, "cx": 2.0, "cy": 1.5},
        "pose_c2w": np.eye(4).tolist(),
    }
    depth = np.full((4, 5), 2.0, dtype=np.float32)
    image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    warped, valid = warp_source(unproject_depth(depth, frame), frame, image)
    assert valid[:3, :4].all()
    assert np.max(np.abs(warped[:3, :4] * 255.0 - image[:3, :4])) < 1e-4
    print("pose-depth geometry self-check: ok")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pose/depth-aware source detail fusion proof")
    parser.add_argument("--config")
    parser.add_argument("--manifest")
    parser.add_argument("--output")
    parser.add_argument("--source-count", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--strengths", default="0,0.15,0.3,0.5")
    parser.add_argument("--source-depth-check", action="store_true")
    parser.add_argument("--flow-align", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if not all((args.config, args.manifest, args.output)):
        parser.error("--config, --manifest and --output are required")

    # Match the environment used by the generated training launcher so gsplat can load its CUDA extension.
    os.environ.setdefault("CUDA_HOME", sys.prefix)
    os.environ.setdefault("MAX_JOBS", "1")
    os.environ["PATH"] = f"{sys.prefix}/bin:{os.environ.get('PATH', '')}"
    import torch
    from nerfstudio.utils.eval_utils import eval_setup
    from aerial_bts_nvs.pipelines.phase1_real.render_eval_splatfacto import make_camera, patch_torch_load_for_local_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to PyTorch; run with the same Python environment used by train_command.sh.")

    config = Path(args.config).resolve()
    manifest_path = Path(args.manifest).resolve()
    scene_dir = manifest_path.parent
    output = Path(args.output).resolve()
    manifest = json.loads(manifest_path.read_text())
    frames = manifest["frames"]
    targets = sorted(manifest.get("target_views", []), key=frame_key)[: args.max_frames or None]
    strengths = [float(value) for value in args.strengths.split(",")]
    if 0.0 not in strengths:
        strengths.insert(0, 0.0)
    for strength in strengths:
        (output / f"strength_{strength:g}").mkdir(parents=True, exist_ok=True)

    patch_torch_load_for_local_checkpoint()
    _, pipeline, _, _ = eval_setup(config, test_mode="inference")
    pipeline.eval()
    source_geometry: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    rows: dict[float, list[dict[str, float]]] = {strength: [] for strength in strengths}
    for index, target in enumerate(targets, start=1):
        with torch.no_grad():
            rendered = pipeline.model.get_outputs_for_camera(make_camera(target, pipeline.device))
        base = rendered["rgb"].detach().cpu().numpy()
        depth = rendered["depth"].detach().cpu().numpy()[..., 0]
        accumulation = rendered["accumulation"].detach().cpu().numpy()
        points = unproject_depth(depth, target)
        samples, masks = [], []
        selected = select_sources(frames, target, args.source_count)
        for source in selected:
            image = np.asarray(Image.open((scene_dir / source["image_path"]).resolve()).convert("RGB"))
            source_depth = source_alpha = None
            if args.source_depth_check:
                if source["frame_id"] not in source_geometry:
                    with torch.no_grad():
                        source_render = pipeline.model.get_outputs_for_camera(make_camera(source, pipeline.device))
                    source_geometry[source["frame_id"]] = (
                        source_render["depth"].detach().cpu().numpy()[..., 0],
                        source_render["accumulation"].detach().cpu().numpy()[..., 0],
                    )
                source_depth, source_alpha = source_geometry[source["frame_id"]]
            sample, valid = warp_source(points, source, image, source_depth, source_alpha)
            if args.flow_align:
                sample, valid = align_sample(base, sample, valid)
            samples.append(sample)
            masks.append(valid)
        gt = None
        if target.get("gt_image"):
            gt = np.asarray(Image.open((scene_dir / target["gt_image"]).resolve()).convert("RGB"))
        image_name = target.get("image_name", f"{target['frame_id']}.png")
        for strength in strengths:
            fused = fuse_detail(base, samples, masks, accumulation, strength)
            Image.fromarray(fused).save(output / f"strength_{strength:g}" / image_name)
            if gt is not None:
                rows[strength].append(image_metrics(gt, fused))
        print(f"[{index}/{len(targets)}] {image_name}", flush=True)

    metrics = {str(strength): mean_metrics(rows[strength]) for strength in strengths}
    baseline_psnr = metrics[str(0.0)].get("psnr", 0.0)
    best_strength = max(strengths, key=lambda strength: metrics[str(strength)].get("psnr", -1.0))
    report = {
        "scene_id": manifest["scene_id"],
        "render_count": len(targets),
        "source_count": args.source_count,
        "source_depth_check": args.source_depth_check,
        "flow_align": args.flow_align,
        "metrics": metrics,
        "best_strength": best_strength,
        "best_psnr_delta": metrics[str(best_strength)].get("psnr", 0.0) - baseline_psnr,
        "gate": "pass" if best_strength > 0 and metrics[str(best_strength)].get("psnr", 0.0) >= baseline_psnr + 0.1 else "stop",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "pose_depth_fusion_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
