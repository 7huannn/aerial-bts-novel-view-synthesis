from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.utils.eval_utils import eval_setup

from ...common.io import resolve_from_manifest, write_rgb
from ...common.metrics import compare_images, compare_images_full_frame, compute_lpips_value, reduce_metrics, try_create_lpips, white_mask_like


def main() -> None:
    parser = argparse.ArgumentParser(description="Render/eval helper for Phase 1-real")
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--validation-root", required=True)
    parser.add_argument("--ns-export-root", required=True)
    parser.add_argument("--production-all-images", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config_path).resolve()
    manifest_path = Path(args.manifest_path).resolve()
    output_root = Path(args.output_root).resolve()
    validation_root = Path(args.validation_root).resolve()
    validation_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    patch_torch_load_for_local_checkpoint()
    config, pipeline, _, _ = eval_setup(config_path, test_mode="inference")
    del config
    pipeline.eval()
    device = pipeline.device
    lpips_model = try_create_lpips(device)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scene_dir = manifest_path.parent
    raw_scene_dir = resolve_from_manifest(scene_dir, manifest["scene_dir"])
    metrics = {}
    compare_entries: dict[str, list[dict]] = {"train": [], "heldout": [], "target": []}
    for split_name in ("train", "heldout"):
        split_dir = output_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        split_metrics_masked = []
        split_metrics_full_frame = []
        split_frames = [frame for frame in manifest["frames"] if frame["split"] == split_name]
        for index, frame in enumerate(split_frames, start=1):
            print_progress(f"render {split_name}", index, len(split_frames))
            with torch.no_grad():
                outputs = pipeline.model.get_outputs_for_camera(make_camera(frame, device))
            image = np.clip(outputs["rgb"].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            Image.fromarray(image).save(split_dir / f"{frame['frame_id']}.png")
            gt = np.asarray(Image.open((scene_dir / frame["image_path"]).resolve()).convert("RGB"))
            mask = np.asarray(Image.open((scene_dir / frame["mask_path"]).resolve()).convert("L"))
            metric_masked = compare_images(gt, image, mask)
            metric_full_frame = compare_images_full_frame(gt, image)
            if lpips_model is not None:
                metric_masked["lpips"] = compute_lpips_value(lpips_model, gt, image, mask)
                metric_full_frame["lpips"] = compute_lpips_value(lpips_model, gt, image, white_mask_like(gt))
            split_metrics_masked.append(metric_masked)
            split_metrics_full_frame.append(metric_full_frame)
            if len(compare_entries[split_name]) < 4:
                compare_entries[split_name].append(
                    {
                        "name": frame["frame_id"],
                        "gt": gt,
                        "render": image,
                    }
                )
        finish_progress(f"render {split_name}", len(split_frames))
        if split_name == "heldout":
            metrics["heldout_masked"] = reduce_metrics(split_metrics_masked)
            metrics["heldout_full_frame"] = reduce_metrics(split_metrics_full_frame)
            metrics["heldout"] = metrics["heldout_full_frame"]
        else:
            metrics[split_name] = reduce_metrics(split_metrics_full_frame)

    target_dir = output_root / "target"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_metrics = []
    target_views = manifest.get("target_views", [])
    for index, target_view in enumerate(target_views, start=1):
        print_progress("render target", index, len(target_views))
        with torch.no_grad():
            outputs = pipeline.model.get_outputs_for_camera(make_camera(target_view, device))
        image = np.clip(outputs["rgb"].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        image_name = target_view.get("image_name", f"{target_view['frame_id']}.png")
        write_rgb(target_dir / image_name, image)
        gt_image = target_view.get("gt_image")
        if gt_image:
            gt_path = resolve_from_manifest(scene_dir, gt_image)
            if not gt_path.exists():
                gt_path = (raw_scene_dir / gt_image).resolve()
            gt = np.asarray(Image.open(gt_path).convert("RGB"))
            metric = compare_images(gt, image, np.full(gt.shape[:2], 255, dtype=np.uint8))
            if lpips_model is not None:
                metric["lpips"] = compute_lpips_value(lpips_model, gt, image)
            target_metrics.append(metric)
            if len(compare_entries["target"]) < 4:
                compare_entries["target"].append(
                    {
                        "name": image_name,
                        "gt": gt,
                        "render": image,
                    }
                )
    finish_progress("render target", len(target_views))
    metrics["target"] = reduce_metrics(target_metrics) if target_metrics else {"render_count": len(target_views), "has_ground_truth": False}
    for split_name, entries in compare_entries.items():
        if entries:
            write_compare_sheet(entries, validation_root / f"visual_compare_{split_name}.png")

    print_progress("camera audit", 0, 3)
    camera_audit = run_camera_audit(pipeline, device, manifest, scene_dir, raw_scene_dir)
    finish_progress("camera audit", len(camera_audit.get("samples", [])))
    (validation_root / "camera_audit.json").write_text(json.dumps(camera_audit, indent=2), encoding="utf-8")
    (validation_root / "camera_audit.md").write_text(format_camera_audit_md(camera_audit), encoding="utf-8")

    validation_kind = "in_sample_diagnostic" if args.production_all_images else "heldout_validation"
    (validation_root / "render_metrics.json").write_text(json.dumps({"metrics": metrics, "validation_kind": validation_kind, "config_path": str(config_path), "output_root": str(output_root)}, indent=2), encoding="utf-8")
    (validation_root / "render_metrics.md").write_text(
        "\n".join(
            [
                "# Phase 1-real Validation",
                "",
                f"- validation_kind: {validation_kind}",
                *( ["- warning: heldout images were included in production training; these metrics are not model-selection evidence."] if args.production_all_images else [] ),
                f"- train_psnr: {metrics['train']['psnr']:.3f}",
                f"- heldout_full_frame_psnr: {metrics['heldout_full_frame']['psnr']:.3f}",
                f"- heldout_full_frame_ssim: {metrics['heldout_full_frame']['ssim']:.4f}",
                f"- heldout_full_frame_lpips: {metrics['heldout_full_frame']['lpips']:.4f}" if 'lpips' in metrics['heldout_full_frame'] else "- heldout_full_frame_lpips: n/a (install lpips package)",
                f"- heldout_full_frame_lpips_proxy: {metrics['heldout_full_frame']['lpips_proxy']:.4f}",
                f"- heldout_masked_psnr: {metrics['heldout_masked']['psnr']:.3f}",
                f"- heldout_masked_ssim: {metrics['heldout_masked']['ssim']:.4f}",
                f"- heldout_masked_lpips: {metrics['heldout_masked']['lpips']:.4f}" if 'lpips' in metrics['heldout_masked'] else "- heldout_masked_lpips: n/a (install lpips package)",
                f"- heldout_masked_lpips_proxy: {metrics['heldout_masked']['lpips_proxy']:.4f}",
                f"- target_views_rendered: {len(target_views)}",
                f"- target_psnr: {metrics['target']['psnr']:.3f}" if 'psnr' in metrics['target'] else "- target_psnr: n/a (no target ground truth)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def patch_torch_load_for_local_checkpoint() -> None:
    original_torch_load = torch.load

    def patched_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = patched_torch_load


def print_progress(label: str, index: int, total: int) -> None:
    total = max(total, 1)
    percent = int(index * 100 / total)
    print(f"\r[{label}] {index}/{total} ({percent}%)", end="", file=sys.stderr, flush=True)


def finish_progress(label: str, total: int) -> None:
    if total <= 0:
        print(f"[{label}] 0/0 (100%)", file=sys.stderr, flush=True)
        return
    print(f"\r[{label}] {total}/{total} (100%)", file=sys.stderr, flush=True)


def make_camera(frame: dict, device: torch.device, mode: str = "flip_yz") -> Cameras:
    intr = frame["intrinsics"]
    c2w = np.asarray(frame["pose_c2w"], dtype=np.float32)
    c2w_gl = c2w.copy()
    if mode == "flip_yz":
        c2w_gl[:3, 1:3] *= -1.0
    elif mode == "flip_y":
        c2w_gl[:3, 1] *= -1.0
    elif mode == "flip_z":
        c2w_gl[:3, 2] *= -1.0
    elif mode != "identity":
        raise ValueError(f"Unknown camera mode: {mode}")
    return Cameras(
        camera_to_worlds=torch.from_numpy(c2w_gl[:3, :4]).unsqueeze(0).to(device),
        fx=torch.tensor([[intr["fx"]]], dtype=torch.float32, device=device),
        fy=torch.tensor([[intr["fy"]]], dtype=torch.float32, device=device),
        cx=torch.tensor([[intr["cx"]]], dtype=torch.float32, device=device),
        cy=torch.tensor([[intr["cy"]]], dtype=torch.float32, device=device),
        width=torch.tensor([[intr["width"]]], dtype=torch.int32, device=device),
        height=torch.tensor([[intr["height"]]], dtype=torch.int32, device=device),
        distortion_params=torch.zeros((1, 6), dtype=torch.float32, device=device),
        camera_type=CameraType.PERSPECTIVE,
    )


def write_compare_sheet(entries: list[dict], out_path: Path, thumb_width: int = 320) -> None:
    rows = []
    for entry in entries:
        gt = resize_for_sheet(entry["gt"], thumb_width)
        render = resize_for_sheet(entry["render"], thumb_width)
        diff = np.abs(gt.astype(np.int16) - render.astype(np.int16)).astype(np.uint8)
        rows.append(np.concatenate([gt, render, diff], axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(out_path)


def resize_for_sheet(image: np.ndarray, width: int) -> np.ndarray:
    height = max(1, int(round(image.shape[0] * width / image.shape[1])))
    return np.asarray(Image.fromarray(image).resize((width, height), Image.Resampling.BILINEAR))


def run_camera_audit(pipeline, device: torch.device, manifest: dict, scene_dir: Path, raw_scene_dir: Path) -> dict:
    modes = ("flip_yz", "identity", "flip_y", "flip_z")
    samples = []
    train_frame = next((frame for frame in manifest["frames"] if frame["split"] == "train"), None)
    heldout_frame = next((frame for frame in manifest["frames"] if frame["split"] == "heldout"), None)
    target_frame = next((frame for frame in manifest.get("target_views", []) if frame.get("gt_image")), None)
    audit_samples = (
        ("train", train_frame, "mask"),
        ("heldout", heldout_frame, "mask"),
        ("target", target_frame, "full"),
    )
    for sample_index, (sample_name, frame, mask_mode) in enumerate(audit_samples, start=1):
        if frame is None:
            continue
        print_progress("camera audit", sample_index, len(audit_samples))
        if sample_name == "target":
            gt_path = resolve_from_manifest(scene_dir, frame["gt_image"])
            if not gt_path.exists():
                gt_path = (raw_scene_dir / frame["gt_image"]).resolve()
            gt = np.asarray(Image.open(gt_path).convert("RGB"))
            mask = np.full(gt.shape[:2], 255, dtype=np.uint8)
            frame_name = frame.get("image_name", frame["frame_id"])
        else:
            gt = np.asarray(Image.open((scene_dir / frame["image_path"]).resolve()).convert("RGB"))
            mask = np.asarray(Image.open((scene_dir / frame["mask_path"]).resolve()).convert("L"))
            frame_name = frame["frame_id"]
        mode_metrics = {}
        for mode in modes:
            with torch.no_grad():
                outputs = pipeline.model.get_outputs_for_camera(make_camera(frame, device, mode=mode))
            render = np.clip(outputs["rgb"].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            mode_metrics[mode] = compare_images(gt, render, mask)
        best_mode = max(mode_metrics.items(), key=lambda item: item[1]["psnr"])[0]
        samples.append({"sample": sample_name, "frame": frame_name, "best_mode": best_mode, "modes": mode_metrics})
    return {"samples": samples}


def format_camera_audit_md(camera_audit: dict) -> str:
    lines = ["# Camera Audit", ""]
    for sample in camera_audit.get("samples", []):
        lines.append(f"## {sample['sample']} - {sample['frame']}")
        lines.append("")
        lines.append("| mode | psnr | ssim | lpips_proxy |")
        lines.append("|---|---:|---:|---:|")
        for mode, metric in sample["modes"].items():
            lines.append(f"| {mode} | {metric['psnr']:.3f} | {metric['ssim']:.4f} | {metric['lpips_proxy']:.4f} |")
        lines.append(f"- best_mode: {sample['best_mode']}")
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
