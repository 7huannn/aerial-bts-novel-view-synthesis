from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np

from .geometry import intrinsic_matrix, reproject


def read_colmap_cameras(path: Path) -> dict[int, dict]:
    model_param_counts = {
        0: 3,
        1: 4,
        2: 4,
        3: 5,
        4: 8,
    }
    model_names = {
        0: "SIMPLE_PINHOLE",
        1: "PINHOLE",
        2: "SIMPLE_RADIAL",
        3: "RADIAL",
        4: "OPENCV",
    }
    cameras = {}
    with path.open("rb") as handle:
        num_cameras = read_bytes(handle, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_id, model_id, width, height = read_bytes(handle, 24, "iiQQ")
            params = read_bytes(handle, 8 * model_param_counts[model_id], "d" * model_param_counts[model_id])
            cameras[camera_id] = {
                "camera_id": camera_id,
                "model_id": model_id,
                "model_name": model_names[model_id],
                "width": width,
                "height": height,
                "params": params,
            }
    return cameras


def read_colmap_images(path: Path) -> list[dict]:
    return read_colmap_images_detailed(path, with_points=False)


def read_colmap_images_detailed(path: Path, with_points: bool) -> list[dict]:
    images = []
    with path.open("rb") as handle:
        num_images = read_bytes(handle, 8, "Q")[0]
        for _ in range(num_images):
            image_id = read_bytes(handle, 4, "i")[0]
            qvec = np.array(read_bytes(handle, 32, "dddd"), dtype=np.float64)
            tvec = np.array(read_bytes(handle, 24, "ddd"), dtype=np.float64)
            camera_id = read_bytes(handle, 4, "i")[0]
            name = read_c_string(handle)
            num_points2d = read_bytes(handle, 8, "Q")[0]
            if with_points:
                xys = []
                point3d_ids = []
                for _ in range(num_points2d):
                    x, y, point3d_id = read_bytes(handle, 24, "ddq")
                    xys.append((x, y))
                    point3d_ids.append(point3d_id)
            else:
                handle.seek(num_points2d * 24, os.SEEK_CUR)
                xys = None
                point3d_ids = None
            image_record = {
                "image_id": image_id,
                "qvec": qvec,
                "tvec": tvec,
                "camera_id": camera_id,
                "name": name,
            }
            if with_points:
                image_record["xys"] = np.asarray(xys, dtype=np.float64)
                image_record["point3d_ids"] = np.asarray(point3d_ids, dtype=np.int64)
            images.append(image_record)
    images.sort(key=lambda item: item["name"])
    return images


def read_colmap_points3d(path: Path) -> dict[int, dict]:
    points = {}
    with path.open("rb") as handle:
        num_points = read_bytes(handle, 8, "Q")[0]
        for _ in range(num_points):
            point_id = read_bytes(handle, 8, "Q")[0]
            xyz = np.array(read_bytes(handle, 24, "ddd"), dtype=np.float64)
            rgb = np.array(read_bytes(handle, 3, "BBB"), dtype=np.uint8)
            error = read_bytes(handle, 8, "d")[0]
            track_length = read_bytes(handle, 8, "Q")[0]
            track = [read_bytes(handle, 8, "ii") for _ in range(track_length)]
            points[point_id] = {
                "xyz": xyz,
                "rgb": rgb,
                "error": float(error),
                "track": track,
            }
    return points


def read_bytes(handle, num_bytes: int, fmt: str) -> tuple:
    return struct.unpack("<" + fmt, handle.read(num_bytes))


def read_c_string(handle) -> str:
    chars = []
    while True:
        char = handle.read(1)
        if char == b"\x00":
            return b"".join(chars).decode("utf-8")
        chars.append(char)


def pick_evenly_spaced(items: list[dict], max_frames: int) -> list[dict]:
    if len(items) <= max_frames:
        return items
    indices = np.linspace(0, len(items) - 1, num=max_frames, dtype=int)
    return [items[idx] for idx in indices]


def camera_to_intrinsics(camera: dict, width: int, height: int) -> dict:
    params = camera["params"]
    model = camera["model_name"]
    distortion = [0.0, 0.0, 0.0, 0.0, 0.0]
    if model == "SIMPLE_PINHOLE":
        f, cx, cy = params
        fx = fy = f
    elif model == "PINHOLE":
        fx, fy, cx, cy = params
    elif model == "SIMPLE_RADIAL":
        f, cx, cy, k1 = params
        fx = fy = f
        distortion[0] = k1
    elif model == "RADIAL":
        f, cx, cy, k1, k2 = params
        fx = fy = f
        distortion[0] = k1
        distortion[1] = k2
    elif model == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = params
        distortion = [k1, k2, p1, p2, 0.0]
    else:
        raise ValueError(f"Unsupported COLMAP camera model: {model}")
    scale_x = width / camera["width"]
    scale_y = height / camera["height"]
    return {
        "fx": float(fx * scale_x),
        "fy": float(fy * scale_y),
        "cx": float(cx * scale_x),
        "cy": float(cy * scale_y),
        "width": width,
        "height": height,
        "distortion": [float(value) for value in distortion],
    }


def load_colmap_context(manifest: dict) -> dict | None:
    source_scene = manifest.get("source_scene")
    frames = manifest.get("frames", [])
    if not source_scene or not frames or "source_image_name" not in frames[0]:
        return None
    source_scene_root = Path(source_scene)
    if manifest.get("source_scene_type") == "vai_phase1":
        model_dir = source_scene_root / "train" / "sparse" / "0"
    else:
        model_dir = source_scene_root / "sparse" / "0"
    if not model_dir.exists():
        return None
    return {
        "model_dir": model_dir,
        "cameras": read_colmap_cameras(model_dir / "cameras.bin"),
        "images": read_colmap_images_detailed(model_dir / "images.bin", with_points=True),
        "points3d": read_colmap_points3d(model_dir / "points3D.bin"),
    }


def collect_colmap_reprojection_stats(manifest: dict, context: dict) -> tuple[list[float], np.ndarray, np.ndarray]:
    image_map = {item["name"]: item for item in context["images"]}
    selected_ids = {frame["source_image_id"] for frame in manifest["frames"] if "source_image_id" in frame}
    errors = []
    points = []
    colors = []
    for frame in manifest["frames"]:
        image = image_map.get(frame["source_image_name"])
        if image is None:
            continue
        camera = context["cameras"][image["camera_id"]]
        scale_x = frame["intrinsics"]["width"] / camera["width"]
        scale_y = frame["intrinsics"]["height"] / camera["height"]
        intr = frame["intrinsics"]
        k = intrinsic_matrix(intr["fx"], intr["fy"], intr["cx"], intr["cy"])
        w2c = np.linalg.inv(np.asarray(frame["pose_c2w"], dtype=np.float64))
        for xy, point_id in zip(image["xys"], image["point3d_ids"], strict=False):
            if point_id < 0 or point_id not in context["points3d"]:
                continue
            point = context["points3d"][int(point_id)]
            repro = reproject(point["xyz"][None, :], k, w2c)[0]
            if repro[2] <= 0:
                continue
            scaled_xy = np.array([xy[0] * scale_x, xy[1] * scale_y], dtype=np.float64)
            errors.append(float(np.linalg.norm(repro[:2] - scaled_xy)))
        for point_id, point in context["points3d"].items():
            seen = sum(1 for image_id, _ in point["track"] if image_id in selected_ids)
            if seen >= 2:
                points.append(point["xyz"])
                colors.append(point["rgb"])
    return errors, np.asarray(points, dtype=np.float32), np.asarray(colors, dtype=np.uint8)


def colmap_sparse_prior(manifest: dict, context: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected_ids = {frame["source_image_id"] for frame in manifest["frames"] if frame["split"] == "train"}
    points = []
    colors = []
    errors = []
    for point in context["points3d"].values():
        seen = sum(1 for image_id, _ in point["track"] if image_id in selected_ids)
        if seen < 2:
            continue
        points.append(point["xyz"])
        colors.append(point["rgb"])
        errors.append(point["error"])
    if not points:
        raise RuntimeError(f"COLMAP sparse prior empty for {manifest['scene_id']}")
    return (
        np.asarray(points, dtype=np.float32),
        np.asarray(colors, dtype=np.uint8),
        np.asarray(errors, dtype=np.float64),
    )
