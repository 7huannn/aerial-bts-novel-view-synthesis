from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.utils.eval_utils import eval_setup


def main() -> None:
    parser = argparse.ArgumentParser(description="Render/eval helper for Phase 1-real")
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--validation-root", required=True)
    parser.add_argument("--ns-export-root", required=True)
    args = parser.parse_args()

    config_path = Path(args.config_path).resolve()
    manifest_path = Path(args.manifest_path).resolve()
    output_root = Path(args.output_root).resolve()
    validation_root = Path(args.validation_root).resolve()
    validation_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    config, pipeline, _, _ = eval_setup(config_path, test_mode="inference")
    del config
    pipeline.eval()
    device = pipeline.device

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scene_dir = manifest_path.parent
    metrics = {}
    for split_name in ("train", "heldout", "target"):
        split_dir = output_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        split_metrics = []
        for frame in [frame for frame in manifest["frames"] if frame["split"] == split_name]:
            camera = make_camera(frame, device)
            with torch.no_grad():
                outputs = pipeline.model.get_outputs_for_camera(camera)
            rgb = outputs["rgb"].detach().cpu().numpy()
            image = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
            Image.fromarray(image).save(split_dir / f"{frame['frame_id']}.png")
            gt = np.asarray(Image.open((scene_dir / frame["image_path"]).resolve()).convert("RGB"))
            mask = np.asarray(Image.open((scene_dir / frame["mask_path"]).resolve()).convert("L"))
            split_metrics.append(compare_images(gt, image, mask))
        metrics[split_name] = reduce_metrics(split_metrics)

    (validation_root / "render_metrics.json").write_text(
        json.dumps({"metrics": metrics, "config_path": str(config_path), "output_root": str(output_root)}, indent=2),
        encoding="utf-8",
    )
    (validation_root / "render_metrics.md").write_text(
        "\n".join(
            [
                "# Phase 1-real Validation",
                "",
                f"- train_psnr: {metrics['train']['psnr']:.3f}",
                f"- heldout_psnr: {metrics['heldout']['psnr']:.3f}",
                f"- heldout_ssim: {metrics['heldout']['ssim']:.4f}",
                f"- heldout_lpips_proxy: {metrics['heldout']['lpips_proxy']:.4f}",
                f"- target_psnr: {metrics['target']['psnr']:.3f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def make_camera(frame: dict, device: torch.device) -> Cameras:
    intr = frame["intrinsics"]
    c2w = np.asarray(frame["pose_c2w"], dtype=np.float32)
    c2w_gl = c2w.copy()
    c2w_gl[:3, 1:3] *= -1.0
    camera_to_worlds = torch.from_numpy(c2w_gl[:3, :4]).unsqueeze(0).to(device)
    distortion = torch.zeros((1, 6), dtype=torch.float32, device=device)
    return Cameras(
        camera_to_worlds=camera_to_worlds,
        fx=torch.tensor([[intr["fx"]]], dtype=torch.float32, device=device),
        fy=torch.tensor([[intr["fy"]]], dtype=torch.float32, device=device),
        cx=torch.tensor([[intr["cx"]]], dtype=torch.float32, device=device),
        cy=torch.tensor([[intr["cy"]]], dtype=torch.float32, device=device),
        width=torch.tensor([[intr["width"]]], dtype=torch.int32, device=device),
        height=torch.tensor([[intr["height"]]], dtype=torch.int32, device=device),
        distortion_params=distortion,
        camera_type=CameraType.PERSPECTIVE,
    )


def compare_images(reference: np.ndarray, prediction: np.ndarray, mask: np.ndarray) -> dict:
    valid = mask > 0
    ref = reference.astype(np.float32) / 255.0
    pred = prediction.astype(np.float32) / 255.0
    if not np.any(valid):
        valid = np.ones(mask.shape, dtype=bool)
    diff = ref[valid] - pred[valid]
    mse = float(np.mean(diff * diff))
    psnr = float(99.0 if mse == 0.0 else -10.0 * np.log10(max(mse, 1e-12)))
    ssim = simple_ssim(ref, pred, valid)
    lpips_proxy = float(np.mean(np.abs(diff)))
    return {"psnr": psnr, "ssim": ssim, "lpips_proxy": lpips_proxy}


def simple_ssim(ref: np.ndarray, pred: np.ndarray, valid: np.ndarray) -> float:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ref_gray = ref.mean(axis=2)
    pred_gray = pred.mean(axis=2)
    ref_vals = ref_gray[valid]
    pred_vals = pred_gray[valid]
    mu_x = float(ref_vals.mean())
    mu_y = float(pred_vals.mean())
    sigma_x = float(ref_vals.var())
    sigma_y = float(pred_vals.var())
    sigma_xy = float(((ref_vals - mu_x) * (pred_vals - mu_y)).mean())
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float(num / den) if den else 0.0


def reduce_metrics(items: list[dict]) -> dict:
    if not items:
        return {"psnr": 0.0, "ssim": 0.0, "lpips_proxy": 1.0}
    return {key: float(np.mean([item[key] for item in items])) for key in items[0]}


if __name__ == "__main__":
    main()
