from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def colmap_extrinsics(pose_c2w: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    c2w = np.asarray(pose_c2w, dtype=np.float64)
    if c2w.shape != (4, 4) or not np.allclose(c2w[3], [0, 0, 0, 1]):
        raise ValueError("pose_c2w must be a homogeneous 4x4 matrix")
    w2c = np.linalg.inv(c2w)
    return w2c[:3, :3].T, w2c[:3, 3]


def main() -> None:
    parser = argparse.ArgumentParser(description="Render frozen target cameras with HiDeGS")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hidegs-root", required=True, type=Path)
    parser.add_argument("--iteration", required=True, type=int)
    args = parser.parse_args()

    sys.path.insert(0, str(args.hidegs_root.resolve()))
    import torch
    from gaussian_renderer import render
    from scene.cameras import Camera
    from scene.gaussian_model import GaussianModel
    from torchvision.utils import save_image

    checkpoint = args.model / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    gaussians = GaussianModel(3)
    gaussians.load_ply(str(checkpoint))
    pipeline = argparse.Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    targets = json.loads(args.manifest.read_text(encoding="utf-8"))["target_views"]
    args.output.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for index, target in enumerate(targets):
            intr = target["intrinsics"]
            width, height = int(intr["width"]), int(intr["height"])
            rotation, translation = colmap_extrinsics(target["pose_c2w"])
            camera = Camera(
                resolution=(width, height),
                colmap_id=index,
                R=rotation,
                T=translation,
                FoVx=2 * math.atan(width / (2 * intr["fx"])),
                FoVy=2 * math.atan(height / (2 * intr["fy"])),
                depth_params=None,
                primx=intr["cx"] / width,
                primy=intr["cy"] / height,
                image=Image.new("RGB", (width, height)),
                alpha_mask=None,
                invdepthmap=None,
                image_name=target["frame_id"],
                uid=index,
                data_device="cuda",
                is_test_dataset=True,
                is_test_view=True,
            )
            rendered = render(
                camera,
                gaussians,
                pipeline,
                background,
                return_plane=False,
                return_depth_normal=False,
            )["render"]
            save_image(rendered.clamp(0, 1), args.output / f"{target['frame_id']}.png")

    print(f"Rendered {len(targets)} target views to {args.output}")


if __name__ == "__main__":
    main()
