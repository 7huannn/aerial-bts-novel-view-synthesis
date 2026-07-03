from __future__ import annotations

from pathlib import Path
import csv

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
    selected = pick_evenly_spaced(images, max_frames=max_frames) if max_frames and max_frames > 0 else images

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


def import_vai_phase1_scene(
    project_root: Path,
    source_scene: Path,
    scene_id: str,
    max_frames: int,
    resize_factor: float,
) -> Path:
    train_root = source_scene / "train"
    test_root = source_scene / "test"
    model_dir = train_root / "sparse" / "0"
    images_dir = train_root / "images"
    cameras = read_colmap_cameras(model_dir / "cameras.bin")
    images = [image for image in read_colmap_images(model_dir / "images.bin") if (images_dir / image["name"]).exists()]
    selected = pick_evenly_spaced(images, max_frames=max_frames) if max_frames and max_frames > 0 else images

    scene_root = raw_data_root(project_root) / scene_id
    image_root = scene_root / "images"
    target_gt_root = scene_root / "target_images"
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

    target_views = []
    test_pose_path = test_root / "test_poses.csv"
    test_images_dir = test_root / "images"
    with test_pose_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            qvec = [float(row[key]) for key in ("qw", "qx", "qy", "qz")]
            tvec = [float(row[key]) for key in ("tx", "ty", "tz")]
            image_name = row["image_name"]
            target_view = {
                "frame_id": Path(image_name).stem,
                "image_name": image_name,
                "pose_c2w": w2c_to_c2w(qvec, tvec).tolist(),
                "intrinsics": {
                    "fx": float(row["fx"]),
                    "fy": float(row["fy"]),
                    "cx": float(row["cx"]),
                    "cy": float(row["cy"]),
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
                },
            }
            gt_src = test_images_dir / image_name
            if gt_src.exists():
                target_gt_root.mkdir(parents=True, exist_ok=True)
                Image.open(gt_src).convert("RGB").save(target_gt_root / image_name)
                target_view["gt_image"] = f"target_images/{image_name}"
            target_views.append(target_view)

    write_json(
        scene_root / "cameras.json",
        {
            "scene_id": scene_id,
            "pose_format": "c2w",
            "coord_system": "opencv",
            "unit_scale": "colmap",
            "source_scene": str(source_scene),
            "source_scene_type": "vai_phase1",
            "test_pose_csv": str(test_pose_path),
            "frames": frames,
            "target_views": target_views,
        },
    )
    return scene_root
