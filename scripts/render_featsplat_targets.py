from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def colmap_extrinsics(pose_c2w: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    c2w = np.asarray(pose_c2w, dtype=np.float64)
    if c2w.shape != (4, 4) or not np.allclose(c2w[3], [0, 0, 0, 1]):
        raise ValueError("pose_c2w must be a homogeneous 4x4 matrix")
    w2c = np.linalg.inv(c2w)
    # FeatSplat Camera transposes R when rebuilding COLMAP's world-to-camera matrix.
    return w2c[:3, :3].T, w2c[:3, 3]


def main() -> None:
    parser = argparse.ArgumentParser(description="Render manifest target cameras with a FeatSplat checkpoint")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--featsplat-root", type=Path, default=Path("external/FeatSplat"))
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--max-views", type=int)
    args = parser.parse_args()

    root = args.featsplat_root.resolve() / "featsplat"
    sys.path.insert(0, str(root))
    import torch
    import torchvision
    from arguments import ModelParams
    from feat_gaussian_renderer import render
    from scene.cameras import Camera
    from scene.feat_gaussian_model import FeatGaussianModel

    cfg_path = args.model / "cfg_args"
    cfg = eval(cfg_path.read_text(), {"Namespace": argparse.Namespace})  # upstream stores argparse repr
    model_args = ModelParams(argparse.ArgumentParser()).extract(cfg)
    gaussians = FeatGaussianModel(model_args)
    checkpoint = args.model / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    gaussians.load_ply(str(checkpoint))
    gaussians.mlp.eval()

    targets = json.loads(args.manifest.read_text())["target_views"]
    if args.max_views is not None:
        targets = targets[: args.max_views]
    args.output.mkdir(parents=True, exist_ok=True)
    background = torch.zeros(gaussians.n_latents, dtype=torch.float32, device="cuda")

    with torch.inference_mode():
        for index, target in enumerate(targets):
            intr = target["intrinsics"]
            R, T = colmap_extrinsics(target["pose_c2w"])
            camera = Camera(
                colmap_id=index,
                R=R,
                T=T,
                FoVx=2 * math.atan(intr["width"] / (2 * intr["fx"])),
                FoVy=2 * math.atan(intr["height"] / (2 * intr["fy"])),
                image=torch.zeros(3, intr["height"], intr["width"]),
                gt_alpha_mask=None,
                image_name=target["frame_id"],
                uid=index,
                data_device="cpu",
            )
            image = render(camera, gaussians, features_splatting=True)["render"]
            torchvision.utils.save_image(image, args.output / f"{target['frame_id']}.png")

    print(f"Rendered {len(targets)} target views to {args.output}")


if __name__ == "__main__":
    main()
