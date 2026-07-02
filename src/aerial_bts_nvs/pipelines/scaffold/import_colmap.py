from __future__ import annotations

from pathlib import Path

from PIL import Image

from ...common.colmap import camera_to_intrinsics, pick_evenly_spaced, read_colmap_cameras, read_colmap_images
from ...common.geometry import w2c_to_c2w
from ...common.io import write_json
from ...common.layout import raw_data_root


def import_colmap_scene(
    project_root: Path,
    source_scene: Path,
    scene_id: str,
    max_frames: int,
    resize_factor: float,
) -> Path:
    model_dir = source_scene / "sparse" / "0"
    images_dir = source_scene / "images"
    cameras = read_colmap_cameras(model_dir / "cameras.bin")
    images = read_colmap_images(model_dir / "images.bin")
    selected = pick_evenly_spaced(images, max_frames=max_frames)

    scene_root = raw_data_root(project_root) / scene_id
    image_root = scene_root / "images"
    image_root.mkdir(parents=True, exist_ok=True)

    frames = []
    for image_data in selected:
        camera = cameras[image_data["camera_id"]]
        image = Image.open(images_dir / image_data["name"]).convert("RGB")
        width, height = image.size
        if resize_factor != 1.0:
            image = image.resize(
                (max(1, int(round(width * resize_factor))), max(1, int(round(height * resize_factor)))),
                Image.Resampling.LANCZOS,
            )
            width, height = image.size
        dst_name = image_data["name"]
        image.save(image_root / dst_name)
        frames.append(
            {
                "frame_id": Path(dst_name).stem,
                "image": f"images/{dst_name}",
                "intrinsics": camera_to_intrinsics(camera, width, height),
                "pose": w2c_to_c2w(image_data["qvec"], image_data["tvec"]).tolist(),
                "source_image_name": image_data["name"],
                "source_image_id": image_data["image_id"],
            }
        )

    write_json(
        scene_root / "cameras.json",
        {
            "scene_id": scene_id,
            "pose_format": "c2w",
            "coord_system": "opencv",
            "unit_scale": "colmap",
            "source_scene": str(source_scene),
            "frames": frames,
        },
    )
    return scene_root
