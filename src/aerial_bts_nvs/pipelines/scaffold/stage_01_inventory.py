from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ...common.io import read_json, relpath, sha256_file, write_json, write_text
from ...common.layout import project_root_from_scene_dir, scaffold_step_root


def stage_01_inventory(scene_dir: Path, processed_root: Path) -> Path:
    scene_data = read_json(scene_dir / "cameras.json")
    scene_id = scene_data["scene_id"]
    scene_out = processed_root / scene_id
    scene_out.mkdir(parents=True, exist_ok=True)
    step_root = scaffold_step_root(project_root_from_scene_dir(scene_out), scene_id, "01_inventory")

    frames = []
    for raw_frame in scene_data["frames"]:
        image_path = scene_dir / raw_frame["image"]
        with Image.open(image_path) as image:
            width, height = image.size
        c2w = np.asarray(raw_frame["pose"], dtype=np.float64)
        frames.append(
            {
                "frame_id": raw_frame["frame_id"],
                "raw_image_path": relpath(image_path, scene_out),
                "image_path": relpath(image_path, scene_out),
                "intrinsics": raw_frame["intrinsics"],
                "pose_c2w": c2w.tolist(),
                "camera_center": c2w[:3, 3].tolist(),
                "checksum": sha256_file(image_path),
                "status": "ready",
                "notes": [],
                "split": None,
                "width": width,
                "height": height,
                "source_image_name": raw_frame.get("source_image_name"),
                "source_image_id": raw_frame.get("source_image_id"),
            }
        )

    assign_spatial_splits(frames)
    target_views = []
    for raw_target_view in scene_data.get("target_views", []):
        target_view = dict(raw_target_view)
        gt_image = raw_target_view.get("gt_image")
        if gt_image:
            target_view["gt_image"] = relpath(scene_dir / gt_image, scene_out)
        target_views.append(target_view)

    manifest = {
        "scene_id": scene_id,
        "scene_dir": relpath(scene_dir, scene_out),
        "processed_dir": relpath(scene_out, scene_out),
        "pose_format": scene_data.get("pose_format", "c2w"),
        "coord_system": scene_data.get("coord_system", "opencv"),
        "unit_scale": scene_data.get("unit_scale", "meter"),
        "source_scene": scene_data.get("source_scene"),
        "source_scene_type": scene_data.get("source_scene_type"),
        "splits": split_counts(frames),
        "image_size": [frames[0]["width"], frames[0]["height"]],
        "frames": frames,
        "target_views": target_views,
        "artifacts": {},
    }
    manifest["splits"]["target"] = len(manifest["target_views"])
    manifest_path = scene_out / "manifest.json"
    write_json(manifest_path, manifest)
    write_json(scene_out / "splits.json", {frame["frame_id"]: frame["split"] for frame in frames})
    write_json(scene_out / "checksums.json", {frame["frame_id"]: frame["checksum"] for frame in frames})
    write_text(
        step_root / "inventory_report.md",
        "\n".join(
            [
                f"# Stage A Inventory - {scene_id}",
                "",
                f"- frames: {len(frames)}",
                f"- image_size: {frames[0]['width']}x{frames[0]['height']}",
                f"- pose_format: {manifest['pose_format']}",
                f"- coord_system: {manifest['coord_system']}",
                f"- splits: {json.dumps(manifest['splits'])}",
                "",
                "## Acceptance",
                "- manifest written",
                "- checksums written",
                "- spatial split written",
            ]
        ),
    )
    return manifest_path


def assign_spatial_splits(frames: list[dict]) -> None:
    centers = np.asarray([frame["camera_center"] for frame in frames], dtype=np.float64)
    centroid = centers.mean(axis=0)
    deltas = centers[:, :2] - centroid[:2]
    order = np.argsort(np.arctan2(deltas[:, 1], deltas[:, 0]))
    total = len(frames)
    heldout_count = max(1, round(total * 0.1)) if total >= 10 else 1
    target_count = max(1, round(total * 0.1)) if total >= 10 else 1
    for rank, idx in enumerate(order):
        frames[idx]["split"] = "target" if rank < target_count else "heldout" if rank < target_count + heldout_count else "train"


def split_counts(frames: list[dict]) -> dict:
    counts = {"train": 0, "heldout": 0, "target": 0}
    for frame in frames:
        counts[frame["split"]] += 1
    return counts
