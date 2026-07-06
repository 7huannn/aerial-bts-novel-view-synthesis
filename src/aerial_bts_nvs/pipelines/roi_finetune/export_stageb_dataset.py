from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ...common.colmap import load_colmap_context
from ...common.geometry import project_point_for_frame
from ...common.io import read_json, resolve_from_manifest, write_text
from ..phase1_real.export_colmap_train import write_colmap_cameras_txt, write_colmap_images_txt, write_colmap_points3d_txt

STAGEB_DATASET_MODES = {"roi-crop", "full-frame-selected"}


def adjust_intrinsics_for_roi(intrinsics: dict[str, Any], roi: tuple[int, int, int, int]) -> dict[str, Any]:
    x, y, w, h = roi
    return {
        **intrinsics,
        "cx": float(intrinsics["cx"] - x),
        "cy": float(intrinsics["cy"] - y),
        "width": int(w),
        "height": int(h),
    }


def crop_rgb(image: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    return image[y : y + h, x : x + w]


def resolve_scene_roi(roi_manifest: dict[str, Any], scene_id: str, frame_id: str) -> tuple[int, int, int, int]:
    scene = roi_manifest.get(scene_id)
    if scene is None:
        raise ValueError(f"missing ROI scene: {scene_id}")
    if frame_id in scene.get("train", {}):
        return tuple(scene["train"][frame_id])
    if "default_roi" in scene:
        return tuple(scene["default_roi"])
    raise ValueError(f"missing default ROI for scene: {scene_id}")


def copy_or_link_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export_stageb_dataset(
    manifest_path: Path,
    export_root: Path,
    roi_manifest_path: Path,
    selected_frame_ids: list[str],
    *,
    use_masks: bool,
    dataset_mode: str = "roi-crop",
) -> dict[str, Any]:
    if dataset_mode not in STAGEB_DATASET_MODES:
        raise ValueError(f"unknown dataset_mode: {dataset_mode}")
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    context = load_colmap_context(manifest)
    if context is None:
        raise RuntimeError(f"Scene {manifest['scene_id']} has no COLMAP source context.")
    if export_root.exists():
        shutil.rmtree(export_root)
    images_root = export_root / "images"
    masks_root = export_root / "masks"
    sparse_root = export_root / "colmap" / "sparse" / "0"
    images_root.mkdir(parents=True, exist_ok=True)
    if use_masks:
        masks_root.mkdir(parents=True, exist_ok=True)
    sparse_root.mkdir(parents=True, exist_ok=True)

    roi_manifest = read_json(roi_manifest_path)
    selected_set = set(selected_frame_ids)
    source_frames = [frame for frame in manifest["frames"] if frame.get("split") == "train" and frame["frame_id"] in selected_set]
    if len(source_frames) < 2:
        raise RuntimeError(f"Scene {manifest['scene_id']} needs at least 2 selected train frames for Stage B.")

    exported_frames = []
    roi_by_frame: dict[str, tuple[int, int, int, int]] = {}
    for frame in source_frames:
        image_src = resolve_from_manifest(scene_dir, frame["image_path"])
        image_name = f"{frame['frame_id']}{image_src.suffix}"
        exported_frame = dict(frame)
        if dataset_mode == "roi-crop":
            roi = resolve_scene_roi(roi_manifest, manifest["scene_id"], frame["frame_id"])
            roi_by_frame[frame["frame_id"]] = roi
            image = np.asarray(Image.open(image_src).convert("RGB"))
            Image.fromarray(crop_rgb(image, roi)).save(images_root / image_name)
            exported_frame["intrinsics"] = adjust_intrinsics_for_roi(frame["intrinsics"], roi)
            exported_frame["width"] = exported_frame["intrinsics"]["width"]
            exported_frame["height"] = exported_frame["intrinsics"]["height"]
        else:
            copy_or_link_file(image_src, images_root / image_name)
        if use_masks:
            mask_src = resolve_from_manifest(scene_dir, frame["mask_path"])
            if dataset_mode == "roi-crop":
                mask = np.asarray(Image.open(mask_src).convert("L"))
                Image.fromarray(crop_rgb(mask, roi_by_frame[frame["frame_id"]])).save(masks_root / f"{frame['frame_id']}.png")
            else:
                copy_or_link_file(mask_src, masks_root / f"{frame['frame_id']}.png")
        exported_frames.append(exported_frame)

    frame_by_source_id = {int(frame["source_image_id"]): frame for frame in exported_frames}
    export_image_ids = {frame["frame_id"]: idx + 1 for idx, frame in enumerate(exported_frames)}
    tracks_per_frame: dict[str, list[tuple[float, float, int]]] = {frame["frame_id"]: [] for frame in exported_frames}
    points_records = []

    for point_id, point in context["points3d"].items():
        visible = []
        for source_image_id, _ in point["track"]:
            frame = frame_by_source_id.get(int(source_image_id))
            if frame is None:
                continue
            xy = project_point_for_frame(point["xyz"], frame)
            if xy is None:
                continue
            visible.append((frame, xy))
        if len(visible) < 2:
            continue
        points_records.append(
            {
                "point_id": int(point_id),
                "xyz": point["xyz"],
                "rgb": point["rgb"],
                "error": point["error"],
                "visible": visible,
            }
        )
        for frame, xy in visible:
            tracks_per_frame[frame["frame_id"]].append((xy[0], xy[1], int(point_id)))

    point2d_index = {(frame_id, point_id): idx for frame_id, entries in tracks_per_frame.items() for idx, (_, _, point_id) in enumerate(entries)}
    write_colmap_cameras_txt(exported_frames, sparse_root / "cameras.txt", export_image_ids)
    write_colmap_images_txt(exported_frames, tracks_per_frame, sparse_root / "images.txt", export_image_ids)
    write_colmap_points3d_txt(points_records, point2d_index, sparse_root / "points3D.txt", export_image_ids)
    if dataset_mode == "roi-crop":
        write_text(
            export_root / "crop_manifest.txt",
            "\n".join(f"{frame_id} {roi[0]} {roi[1]} {roi[2]} {roi[3]}" for frame_id, roi in sorted(roi_by_frame.items())),
        )
    return {
        "backend": "nerfstudio-splatfacto-stageb",
        "scene_id": manifest["scene_id"],
        "dataset_mode": dataset_mode,
        "selected_train_frame_count": len(exported_frames),
        "full_train_frame_count": sum(1 for frame in manifest["frames"] if frame.get("split") == "train"),
        "point_count": len(points_records),
        "export_root": str(export_root),
        "colmap_sparse_root": str(sparse_root),
        "selected_frame_ids": [frame["frame_id"] for frame in exported_frames],
    }
