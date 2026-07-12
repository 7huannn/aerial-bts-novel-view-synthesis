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
    return w2c[:3, :3].T, w2c[:3, 3]


def main() -> None:
    parser = argparse.ArgumentParser(description="Render manifest target cameras with a SAD-GS checkpoint")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sadgs-root", required=True, type=Path)
    parser.add_argument("--iteration", required=True, type=int)
    parser.add_argument("--mult", default=0.25, type=float)
    parser.add_argument("--max-views", type=int)
    args = parser.parse_args()

    sys.path.insert(0, str(args.sadgs_root.resolve()))
    import torch
    import torchvision
    from gaussian_renderer import render_structgs
    from scene.cameras import Camera
    from scene.gaussian_model import GaussianModel

    checkpoint = args.model / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    gaussians = GaussianModel(3, optimizer_type="default")
    gaussians.load_ply(str(checkpoint))
    pipeline = argparse.Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    background = torch.zeros(3, dtype=torch.float32, device="cuda")

    targets = json.loads(args.manifest.read_text())["target_views"]
    if args.max_views is not None:
        targets = targets[: args.max_views]
    args.output.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for index, target in enumerate(targets):
            intr = target["intrinsics"]
            rotation, translation = colmap_extrinsics(target["pose_c2w"])
            camera = Camera(
                colmap_id=index,
                R=rotation,
                T=translation,
                FoVx=2 * math.atan(intr["width"] / (2 * intr["fx"])),
                FoVy=2 * math.atan(intr["height"] / (2 * intr["fy"])),
                image=torch.zeros(3, intr["height"], intr["width"]),
                gt_alpha_mask=None,
                image_name=target["frame_id"],
                uid=index,
                data_device="cpu",
            )
            image = render_structgs(camera, gaussians, pipeline, background, args.mult)["render"]
            torchvision.utils.save_image(image.clamp(0, 1), args.output / f"{target['frame_id']}.png")

    print(f"Rendered {len(targets)} target views to {args.output}")


if __name__ == "__main__":
    main()
