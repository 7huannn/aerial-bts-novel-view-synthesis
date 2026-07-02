from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.utils.eval_utils import eval_setup

from ...common.metrics import compare_images, reduce_metrics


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

    patch_torch_load_for_local_checkpoint()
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
            with torch.no_grad():
                outputs = pipeline.model.get_outputs_for_camera(make_camera(frame, device))
            image = np.clip(outputs["rgb"].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            Image.fromarray(image).save(split_dir / f"{frame['frame_id']}.png")
            gt = np.asarray(Image.open((scene_dir / frame["image_path"]).resolve()).convert("RGB"))
            mask = np.asarray(Image.open((scene_dir / frame["mask_path"]).resolve()).convert("L"))
            split_metrics.append(compare_images(gt, image, mask))
        metrics[split_name] = reduce_metrics(split_metrics)

    (validation_root / "render_metrics.json").write_text(json.dumps({"metrics": metrics, "config_path": str(config_path), "output_root": str(output_root)}, indent=2), encoding="utf-8")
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


def patch_torch_load_for_local_checkpoint() -> None:
    original_torch_load = torch.load

    def patched_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = patched_torch_load


def make_camera(frame: dict, device: torch.device) -> Cameras:
    intr = frame["intrinsics"]
    c2w = np.asarray(frame["pose_c2w"], dtype=np.float32)
    c2w_gl = c2w.copy()
    c2w_gl[:3, 1:3] *= -1.0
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


if __name__ == "__main__":
    main()
