from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

from ...common.colmap import load_colmap_context
from ...common.geometry import project_point_for_frame, qvec_to_rotmat, rotmat_to_qvec
from ...common.io import read_json, resolve_from_manifest, write_text


def export_scene_for_splatfacto(manifest_path: Path, export_root: Path, include_heldout: bool = False) -> dict:
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    context = load_colmap_context(manifest)
    if context is None:
        raise RuntimeError(f"Scene {manifest['scene_id']} has no COLMAP source context. phase1-real currently expects import-colmap scenes.")

    if export_root.exists():
        shutil.rmtree(export_root)
    images_root = export_root / "images"
    masks_root = export_root / "masks"
    sparse_root = export_root / "colmap" / "sparse" / "0"
    images_root.mkdir(parents=True, exist_ok=True)
    masks_root.mkdir(parents=True, exist_ok=True)
    sparse_root.mkdir(parents=True, exist_ok=True)

    allowed_splits = {"train", "heldout"} if include_heldout else {"train"}
    train_frames = [frame for frame in manifest["frames"] if frame["split"] in allowed_splits]
    if len(train_frames) < 2:
        raise RuntimeError(f"Scene {manifest['scene_id']} needs at least 2 train frames for phase1-real.")

    frame_by_source_id = {int(frame["source_image_id"]): frame for frame in train_frames}
    export_image_ids = {frame["frame_id"]: idx + 1 for idx, frame in enumerate(train_frames)}
    tracks_per_frame: dict[str, list[tuple[float, float, int]]] = {frame["frame_id"]: [] for frame in train_frames}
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
        points_records.append({"point_id": int(point_id), "xyz": point["xyz"], "rgb": point["rgb"], "error": point["error"], "visible": visible})
        for frame, xy in visible:
            tracks_per_frame[frame["frame_id"]].append((xy[0], xy[1], int(point_id)))

    point2d_index = {(frame_id, point_id): idx for frame_id, entries in tracks_per_frame.items() for idx, (_, _, point_id) in enumerate(entries)}
    for frame in train_frames:
        image_src = resolve_from_manifest(scene_dir, frame["image_path"])
        copy_file(image_src, images_root / f"{frame['frame_id']}{image_src.suffix}")
        copy_file(resolve_from_manifest(scene_dir, frame["mask_path"]), masks_root / f"{frame['frame_id']}.png")

    write_colmap_cameras_txt(train_frames, sparse_root / "cameras.txt", export_image_ids)
    write_colmap_images_txt(train_frames, tracks_per_frame, sparse_root / "images.txt", export_image_ids)
    write_colmap_points3d_txt(points_records, point2d_index, sparse_root / "points3D.txt", export_image_ids)
    export_audit = build_export_audit(train_frames, context)

    return {
        "backend": "nerfstudio-splatfacto",
        "dataset_mode": "production_all_images" if include_heldout else "validation_train_only",
        "scene_id": manifest["scene_id"],
        "train_frame_count": len(train_frames),
        "heldout_frame_count": sum(1 for frame in manifest["frames"] if frame["split"] == "heldout"),
        "target_frame_count": sum(1 for frame in manifest["frames"] if frame["split"] == "target"),
        "point_count": len(points_records),
        "export_root": str(export_root),
        "colmap_sparse_root": str(sparse_root),
        "export_audit": export_audit,
    }


def build_export_audit(train_frames: list[dict], context: dict) -> dict:
    image_map = {int(item["image_id"]): item for item in context["images"]}
    camera_map = context["cameras"]
    reprojection_errors = []
    pose_errors = []
    checked_frames = 0

    for frame in train_frames:
        source_image_id = frame.get("source_image_id")
        if source_image_id is None:
            continue
        image = image_map.get(int(source_image_id))
        if image is None:
            continue
        camera = camera_map[image["camera_id"]]
        scale_x = frame["intrinsics"]["width"] / camera["width"]
        scale_y = frame["intrinsics"]["height"] / camera["height"]
        for xy, point_id in zip(image["xys"], image["point3d_ids"], strict=False):
            if point_id < 0 or int(point_id) not in context["points3d"]:
                continue
            projected = project_point_for_frame(context["points3d"][int(point_id)]["xyz"], frame)
            if projected is None:
                continue
            source_xy = np.array([xy[0] * scale_x, xy[1] * scale_y], dtype=np.float64)
            reprojection_errors.append(float(np.linalg.norm(np.asarray(projected, dtype=np.float64) - source_xy)))

        w2c = np.linalg.inv(np.asarray(frame["pose_c2w"], dtype=np.float64))
        qvec = rotmat_to_qvec(w2c[:3, :3])
        reconstructed = np.eye(4, dtype=np.float64)
        reconstructed[:3, :3] = qvec_to_rotmat(qvec)
        reconstructed[:3, 3] = w2c[:3, 3]
        pose_errors.append(float(np.max(np.abs(reconstructed - w2c))))
        checked_frames += 1

    if not reprojection_errors:
        return {"status": "no_points"}

    errors = np.asarray(reprojection_errors, dtype=np.float64)
    pose = np.asarray(pose_errors, dtype=np.float64) if pose_errors else np.zeros((1,), dtype=np.float64)
    return {
        "status": "ok",
        "checked_frames": checked_frames,
        "reprojection_median_px": float(np.median(errors)),
        "reprojection_p90_px": float(np.percentile(errors, 90)),
        "pose_roundtrip_max_abs": float(np.max(pose)),
    }


def write_colmap_cameras_txt(frames: list[dict], path: Path, export_image_ids: dict[str, int]) -> None:
    lines = ["# Camera list with one line of data per camera:", "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]", f"# Number of cameras: {len(frames)}"]
    for frame in frames:
        intr = frame["intrinsics"]
        camera_id = export_image_ids[frame["frame_id"]]
        lines.append(f"{camera_id} PINHOLE {intr['width']} {intr['height']} {intr['fx']} {intr['fy']} {intr['cx']} {intr['cy']}")
    write_text(path, "\n".join(lines))


def write_colmap_images_txt(
    frames: list[dict],
    tracks_per_frame: dict[str, list[tuple[float, float, int]]],
    path: Path,
    export_image_ids: dict[str, int],
) -> None:
    lines = [
        "# Image list with two lines of data per image:",
        "# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, IMAGE_NAME",
        "# POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {len(frames)}",
    ]
    for frame in frames:
        image_id = export_image_ids[frame["frame_id"]]
        w2c = np.linalg.inv(np.asarray(frame["pose_c2w"], dtype=np.float64))
        qvec = rotmat_to_qvec(w2c[:3, :3])
        tvec = w2c[:3, 3]
        lines.append(f"{image_id} {qvec[0]} {qvec[1]} {qvec[2]} {qvec[3]} {tvec[0]} {tvec[1]} {tvec[2]} {image_id} {frame['frame_id']}{Path(frame['image_path']).suffix}")
        lines.append(" ".join(f"{x} {y} {point_id}" for x, y, point_id in tracks_per_frame[frame["frame_id"]]))
    write_text(path, "\n".join(lines))


def write_colmap_points3d_txt(
    points_records: list[dict],
    point2d_index: dict[tuple[str, int], int],
    path: Path,
    export_image_ids: dict[str, int],
) -> None:
    lines = [
        "# 3D point list with one line of data per point:",
        "# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
        f"# Number of points: {len(points_records)}",
    ]
    for record in points_records:
        track_entries = [f"{export_image_ids[frame['frame_id']]} {point2d_index[(frame['frame_id'], record['point_id'])]}" for frame, _ in record["visible"]]
        xyz = record["xyz"]
        rgb = record["rgb"]
        lines.append(f"{record['point_id']} {xyz[0]} {xyz[1]} {xyz[2]} {int(rgb[0])} {int(rgb[1])} {int(rgb[2])} {record['error']} {' '.join(track_entries)}")
    write_text(path, "\n".join(lines))


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
