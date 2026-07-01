from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
import struct
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 BTS NVS baseline")
    parser.add_argument("command", choices=["bootstrap-sample", "phase1", "import-colmap", "phase1-real"])
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--source-scene")
    parser.add_argument("--scene-id")
    parser.add_argument("--max-frames", type=int, default=24)
    parser.add_argument("--resize-factor", type=float, default=1.0)
    parser.add_argument("--ns-python")
    parser.add_argument("--max-num-iterations", type=int, default=2000)
    parser.add_argument("--output-tag", default="phase1-real-nerfstudio")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    if args.command == "bootstrap-sample":
        bootstrap_sample_dataset(project_root)
        return
    if args.command == "import-colmap":
        if not args.source_scene or not args.scene_id:
            raise SystemExit("--source-scene and --scene-id are required for import-colmap")
        import_colmap_scene(
            project_root=project_root,
            source_scene=Path(args.source_scene).resolve(),
            scene_id=args.scene_id,
            max_frames=args.max_frames,
            resize_factor=args.resize_factor,
        )
        return
    if args.command == "phase1-real":
        from .phase1_real import run_phase1_real

        run_phase1_real(
            project_root=project_root,
            scene_id=args.scene_id,
            ns_python=Path(args.ns_python).resolve() if args.ns_python else default_nerfstudio_python(),
            max_num_iterations=args.max_num_iterations,
            output_tag=args.output_tag,
            skip_train=args.skip_train,
        )
        return
    run_phase1(project_root)


def run_phase1(project_root: Path) -> None:
    ensure_sample_if_empty(project_root)
    raw_root = project_root / "data" / "raw"
    processed_root = project_root / "data" / "processed"
    experiments_root = project_root / "experiments"
    outputs_root = project_root / "outputs"

    for scene_dir in sorted(path for path in raw_root.iterdir() if path.is_dir()):
        manifest_path = stage_a_inventory(scene_dir, processed_root, outputs_root)
        stage_b_pose_qa(manifest_path)
        stage_c_masks(manifest_path)
        stage_d_geometry_prior(manifest_path)
        stage_e_baseline(manifest_path, experiments_root, outputs_root)


def ensure_sample_if_empty(project_root: Path) -> None:
    raw_root = project_root / "data" / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    if any(path.is_dir() for path in raw_root.iterdir()):
        return
    bootstrap_sample_dataset(project_root)


def bootstrap_sample_dataset(project_root: Path) -> Path:
    scene_id = "sample_bts_tower"
    scene_root = project_root / "data" / "raw" / scene_id
    image_root = scene_root / "images"
    image_root.mkdir(parents=True, exist_ok=True)

    width = 320
    height = 240
    fx = fy = 320.0
    cx = width / 2.0
    cy = height / 2.0
    distortion = [0.02, -0.01, 0.0, 0.0, 0.0]

    points, edges = synthetic_tower_geometry()
    frames = []
    radius = 16.0
    height_cam = 7.5
    for idx in range(24):
        theta = idx * (2.0 * math.pi / 24.0)
        eye = np.array([radius * math.cos(theta), radius * math.sin(theta), height_cam + 2.0 * math.sin(theta * 0.5)])
        target = np.array([0.0, 0.0, 8.0])
        c2w = look_at_c2w(eye, target)
        image = render_synthetic_scene(width, height, fx, fy, cx, cy, c2w, points, edges)
        frame_id = f"frame_{idx:03d}"
        image_name = f"{frame_id}.png"
        Image.fromarray(image).save(image_root / image_name)
        frames.append(
            {
                "frame_id": frame_id,
                "image": f"images/{image_name}",
                "intrinsics": {
                    "fx": fx,
                    "fy": fy,
                    "cx": cx,
                    "cy": cy,
                    "width": width,
                    "height": height,
                    "distortion": distortion,
                },
                "pose": c2w.tolist(),
            }
        )

    cameras = {
        "scene_id": scene_id,
        "pose_format": "c2w",
        "coord_system": "opencv",
        "unit_scale": "meter",
        "frames": frames,
    }
    write_json(scene_root / "cameras.json", cameras)
    return scene_root


def default_nerfstudio_python() -> Path:
    env_python = os.environ.get("BTS_NERFSTUDIO_PYTHON")
    if env_python:
        return Path(env_python).resolve()
    preferred = Path("/home/thuan/miniconda3/envs/py311/bin/python")
    if preferred.exists():
        return preferred
    return Path(sys.executable).resolve()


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

    scene_root = project_root / "data" / "raw" / scene_id
    image_root = scene_root / "images"
    image_root.mkdir(parents=True, exist_ok=True)

    frames = []
    for image_data in selected:
        camera = cameras[image_data["camera_id"]]
        src = images_dir / image_data["name"]
        image = Image.open(src).convert("RGB")
        width, height = image.size
        if resize_factor != 1.0:
            new_size = (
                max(1, int(round(width * resize_factor))),
                max(1, int(round(height * resize_factor))),
            )
            image = image.resize(new_size, Image.Resampling.LANCZOS)
            width, height = image.size
        dst_name = image_data["name"]
        image.save(image_root / dst_name)
        intrinsics = camera_to_intrinsics(camera, width, height)
        frames.append(
            {
                "frame_id": Path(dst_name).stem,
                "image": f"images/{dst_name}",
                "intrinsics": intrinsics,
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


def synthetic_tower_geometry() -> tuple[np.ndarray, list[tuple[int, int, tuple[int, int, int]]]]:
    mast = []
    for z in np.linspace(0.0, 20.0, 11):
        mast.extend(
            [
                (-0.5, -0.5, z),
                (0.5, -0.5, z),
                (0.5, 0.5, z),
                (-0.5, 0.5, z),
            ]
        )
    mast = np.array(mast, dtype=np.float32)
    antennas = np.array(
        [
            (1.2, 0.0, 17.0),
            (2.4, 0.0, 17.0),
            (-1.2, 0.0, 17.0),
            (-2.4, 0.0, 17.0),
            (0.0, 1.2, 15.0),
            (0.0, 2.4, 15.0),
            (0.0, -1.2, 15.0),
            (0.0, -2.4, 15.0),
        ],
        dtype=np.float32,
    )
    cabin = np.array(
        [
            (-1.5, -1.0, 1.0),
            (1.5, -1.0, 1.0),
            (1.5, 1.0, 1.0),
            (-1.5, 1.0, 1.0),
            (-1.5, -1.0, 3.0),
            (1.5, -1.0, 3.0),
            (1.5, 1.0, 3.0),
            (-1.5, 1.0, 3.0),
        ],
        dtype=np.float32,
    )
    points = np.concatenate([mast, antennas, cabin], axis=0)

    edges: list[tuple[int, int, tuple[int, int, int]]] = []
    for row in range(11):
        base = row * 4
        for j in range(4):
            edges.append((base + j, base + (j + 1) % 4, (210, 210, 210)))
        if row < 10:
            next_base = base + 4
            for j in range(4):
                edges.append((base + j, next_base + j, (240, 240, 240)))
            edges.append((base, next_base + 2, (170, 170, 170)))
            edges.append((base + 1, next_base + 3, (170, 170, 170)))
    offset = len(mast)
    for pair in [(0, 1), (2, 3), (4, 5), (6, 7)]:
        edges.append((offset + pair[0], offset + pair[1], (240, 230, 120)))
    box = offset + len(antennas)
    box_edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for a, b in box_edges:
        edges.append((box + a, box + b, (160, 120, 60)))
    return points, edges


def read_colmap_cameras(path: Path) -> dict[int, dict]:
    model_param_counts = {
        0: 3,   # SIMPLE_PINHOLE
        1: 4,   # PINHOLE
        2: 4,   # SIMPLE_RADIAL
        3: 5,   # RADIAL
        4: 8,   # OPENCV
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
    data = handle.read(num_bytes)
    return struct.unpack("<" + fmt, data)


def read_c_string(handle) -> str:
    chars = []
    while True:
        char = handle.read(1)
        if char == b"\x00":
            return b"".join(chars).decode("utf-8")
        chars.append(char)


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def w2c_to_c2w(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rotation = qvec_to_rotmat(qvec)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = rotation
    w2c[:3, 3] = tvec
    return np.linalg.inv(w2c)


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


def render_synthetic_scene(
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    c2w: np.ndarray,
    points: np.ndarray,
    edges: list[tuple[int, int, tuple[int, int, int]]],
) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        t = y / max(height - 1, 1)
        sky = np.array([220 - int(50 * t), 205 - int(30 * t), 130 + int(90 * (1.0 - t))], dtype=np.uint8)
        image[y, :] = sky
    image[int(height * 0.72):, :] = np.array([45, 90, 50], dtype=np.uint8)

    w2c = np.linalg.inv(c2w)
    proj = project_points(points, intrinsic_matrix(fx, fy, cx, cy), w2c)
    for a, b, color in edges:
        pa = proj[a]
        pb = proj[b]
        if pa[2] <= 0 or pb[2] <= 0:
            continue
        cv2.line(image, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), color, 2, cv2.LINE_AA)

    for point in proj:
        if point[2] <= 0:
            continue
        x, y = int(point[0]), int(point[1])
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(image, (x, y), 3, (250, 250, 250), -1, cv2.LINE_AA)

    cv2.circle(image, (int(width * 0.18), int(height * 0.17)), 16, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.rectangle(image, (0, int(height * 0.82)), (width, height), (40, 85, 45), -1)
    noise = np.random.default_rng(7).normal(0.0, 4.0, image.shape).astype(np.int16)
    return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def look_at_c2w(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = normalize(target - eye)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = normalize(np.cross(forward, world_up))
    down = normalize(np.cross(forward, right))
    rotation = np.column_stack([right, down, forward])
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = rotation
    c2w[:3, 3] = eye
    return c2w


def stage_a_inventory(scene_dir: Path, processed_root: Path, outputs_root: Path) -> Path:
    scene_data = read_json(scene_dir / "cameras.json")
    scene_id = scene_data["scene_id"]
    scene_out = processed_root / scene_id
    scene_out.mkdir(parents=True, exist_ok=True)
    (outputs_root / scene_id / "renders").mkdir(parents=True, exist_ok=True)
    (outputs_root / scene_id / "validation").mkdir(parents=True, exist_ok=True)

    frames = []
    for raw_frame in scene_data["frames"]:
        image_path = scene_dir / raw_frame["image"]
        with Image.open(image_path) as image:
            width, height = image.size
        intr = raw_frame["intrinsics"]
        checksum = sha256_file(image_path)
        c2w = np.asarray(raw_frame["pose"], dtype=np.float64)
        center = c2w[:3, 3]
        frames.append(
            {
                "frame_id": raw_frame["frame_id"],
                "raw_image_path": relpath(image_path, scene_out),
                "image_path": relpath(image_path, scene_out),
                "intrinsics": intr,
                "pose_c2w": c2w.tolist(),
                "camera_center": center.tolist(),
                "checksum": checksum,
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
    manifest = {
        "scene_id": scene_id,
        "scene_dir": relpath(scene_dir, scene_out),
        "processed_dir": relpath(scene_out, scene_out),
        "pose_format": scene_data.get("pose_format", "c2w"),
        "coord_system": scene_data.get("coord_system", "opencv"),
        "unit_scale": scene_data.get("unit_scale", "meter"),
        "source_scene": scene_data.get("source_scene"),
        "splits": split_counts(frames),
        "image_size": [frames[0]["width"], frames[0]["height"]],
        "frames": frames,
        "artifacts": {},
    }
    manifest_path = scene_out / "manifest.json"
    split_path = scene_out / "splits.json"
    checksum_path = scene_out / "checksums.json"
    report_path = scene_out / "stage_a_inventory.md"
    write_json(manifest_path, manifest)
    write_json(split_path, {frame["frame_id"]: frame["split"] for frame in frames})
    write_json(checksum_path, {frame["frame_id"]: frame["checksum"] for frame in frames})
    write_text(
        report_path,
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


def stage_b_pose_qa(manifest_path: Path) -> None:
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    frames = manifest["frames"]
    pairs = []
    preview_points = None
    preview_colors = None
    colmap_context = load_colmap_context(manifest)
    if colmap_context is not None:
        all_errors, preview_points, preview_colors = collect_colmap_reprojection_stats(manifest, colmap_context)
    else:
        train_frames = [frame for frame in frames if frame["split"] == "train"]
        pairs = list(sample_neighbor_pairs(train_frames, max_pairs=8))
        all_errors = []
        sparse_points = []
        for left, right in pairs:
            image_a = read_image(resolve_from_manifest(scene_dir, left["image_path"]))
            image_b = read_image(resolve_from_manifest(scene_dir, right["image_path"]))
            tri = triangulate_frame_pair(left, right, image_a, image_b)
            if tri["errors"].size:
                all_errors.extend(tri["errors"].tolist())
                sparse_points.append(tri["points"])
        if sparse_points:
            preview_points = np.concatenate([points for points in sparse_points if len(points)], axis=0)[:5000]

    errors = np.asarray(all_errors, dtype=np.float64)
    median_error = float(np.median(errors)) if errors.size else 999.0
    p90_error = float(np.percentile(errors, 90)) if errors.size else 999.0
    centers = np.asarray([frame["camera_center"] for frame in frames], dtype=np.float64)
    deltas = np.linalg.norm(np.diff(centers, axis=0), axis=1) if len(centers) > 1 else np.array([0.0])
    delta_med = float(np.median(deltas)) if deltas.size else 0.0
    flagged = []
    for idx in range(1, len(frames)):
        delta = float(np.linalg.norm(centers[idx] - centers[idx - 1]))
        if delta_med > 0.0 and delta > 2.0 * delta_med:
            flagged.append(frames[idx]["frame_id"])

    status = "GREEN"
    if median_error > 5.0 or p90_error > 10.0:
        status = "RED"
    elif median_error > 2.0 or p90_error > 5.0 or flagged:
        status = "YELLOW"

    accepted = [frame["frame_id"] for frame in frames]
    rejected: list[str] = []
    preview_path = scene_dir / "stage_b_sparse_preview.ply"
    if preview_points is not None and len(preview_points):
        write_ply(preview_path, preview_points[:5000], None if preview_colors is None else preview_colors[:5000])
    frustum_path = scene_dir / "stage_b_frustums.png"
    plot_frustums(frames, frustum_path, manifest["scene_id"])
    overlay_path = scene_dir / "stage_b_reprojection_overlay.png"
    if colmap_context is not None:
        draw_colmap_overlay(manifest, scene_dir, colmap_context, overlay_path)
    elif pairs:
        draw_reprojection_overlay(pairs[0][0], pairs[0][1], scene_dir, overlay_path)

    write_json(scene_dir / "accepted_frames.json", accepted)
    write_json(scene_dir / "rejected_frames.json", rejected)
    write_text(
        scene_dir / "stage_b_convention_audit.md",
        "\n".join(
            [
                f"# Convention Audit - {manifest['scene_id']}",
                "",
                f"- pose_format: {manifest['pose_format']}",
                f"- coord_system: {manifest['coord_system']}",
                f"- status: {status}",
                "- check: current baseline assumes c2w + OpenCV",
            ]
        ),
    )
    write_text(
        scene_dir / "stage_b_pose_qa.md",
        "\n".join(
            [
                f"# Stage B Pose QA - {manifest['scene_id']}",
                "",
                f"- median_reprojection_px: {median_error:.3f}",
                f"- p90_reprojection_px: {p90_error:.3f}",
                f"- outlier_jump_frames: {', '.join(flagged) if flagged else 'none'}",
                f"- scene_status: {status}",
                f"- sampled_pairs: {len(pairs) if pairs else 0}",
                f"- qa_source: {'colmap_sparse_model' if colmap_context is not None else 'orb_triangulation'}",
            ]
        ),
    )
    manifest["artifacts"]["stage_b"] = {
        "status": status,
        "median_reprojection_px": median_error,
        "p90_reprojection_px": p90_error,
        "frustum_plot": relpath(frustum_path, scene_dir),
        "sparse_preview": relpath(preview_path, scene_dir) if preview_path.exists() else None,
    }
    write_json(manifest_path, manifest)


def stage_c_masks(manifest_path: Path) -> None:
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    mask_dir = scene_dir / "masks"
    mask_dir.mkdir(exist_ok=True)
    stats = []
    manual = []
    luminance = []
    blur_scores = []

    for frame in manifest["frames"]:
        image = read_image(resolve_from_manifest(scene_dir, frame["image_path"]))
        mask = build_mask(image)
        mask_path = mask_dir / f"{frame['frame_id']}_mask.png"
        Image.fromarray(mask).save(mask_path)
        coverage = float(mask.mean() / 255.0)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        lum = float(gray.mean())
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        luminance.append(lum)
        blur_scores.append(blur)
        if coverage < 0.35 or coverage > 0.98:
            manual.append(frame["frame_id"])
        frame["mask_path"] = relpath(mask_path, scene_dir)
        stats.append((frame["frame_id"], coverage, lum, blur))

    lum_arr = np.asarray(luminance, dtype=np.float64)
    blur_arr = np.asarray(blur_scores, dtype=np.float64)
    exposure_drift = float((lum_arr.max() - lum_arr.min()) / max(lum_arr.mean(), 1.0))
    blur_bad = int(np.count_nonzero(blur_arr < np.percentile(blur_arr, 20)))
    risk = "LOW"
    if exposure_drift > 0.2 or blur_bad > max(2, len(blur_arr) // 4):
        risk = "HIGH"
    elif exposure_drift > 0.1:
        risk = "MEDIUM"

    write_json(scene_dir / "stage_c_manual_correction.json", manual)
    write_text(
        scene_dir / "stage_c_mask_policy.md",
        "\n".join(
            [
                f"# Stage C Mask Policy - {manifest['scene_id']}",
                "",
                "- valid pixels use 255, ignored pixels use 0",
                "- mask removes top-connected sky-like region",
                "- mask removes extreme highlights",
                "- transient object segmentation skipped in baseline; add model-backed masks when real BTS data arrives",
            ]
        ),
    )
    write_text(
        scene_dir / "stage_c_mask_qa.md",
        "\n".join(
            [
                f"# Stage C Mask QA - {manifest['scene_id']}",
                "",
                "| frame_id | valid_ratio | luminance | blur |",
                "|---|---:|---:|---:|",
            ]
            + [f"| {frame_id} | {coverage:.3f} | {lum:.2f} | {blur:.2f} |" for frame_id, coverage, lum, blur in stats[:: max(1, len(stats) // 10)]]
        ),
    )
    write_text(
        scene_dir / "stage_c_photometric_risk.md",
        "\n".join(
            [
                f"# Stage C Photometric Risk - {manifest['scene_id']}",
                "",
                f"- exposure_drift_ratio: {exposure_drift:.3f}",
                f"- low_blur_frames: {blur_bad}",
                f"- risk: {risk}",
            ]
        ),
    )
    manifest["artifacts"]["stage_c"] = {"risk": risk, "manual_frames": manual}
    write_json(manifest_path, manifest)


def stage_d_geometry_prior(manifest_path: Path) -> None:
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    undist_dir = scene_dir / "undistorted"
    undist_dir.mkdir(exist_ok=True)

    for frame in manifest["frames"]:
        image_path = resolve_from_manifest(scene_dir, frame["image_path"])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(image_path)
        intr = frame["intrinsics"]
        camera = intrinsic_matrix(intr["fx"], intr["fy"], intr["cx"], intr["cy"])
        dist = np.asarray(intr.get("distortion", [0, 0, 0, 0, 0]), dtype=np.float64)
        new_camera, _ = cv2.getOptimalNewCameraMatrix(camera, dist, (intr["width"], intr["height"]), 0)
        undist = cv2.undistort(image, camera, dist, None, new_camera)
        out_path = undist_dir / f"{frame['frame_id']}.png"
        cv2.imwrite(str(out_path), undist)
        frame["image_path"] = relpath(out_path, scene_dir)
        frame["intrinsics"] = {
            **intr,
            "fx": float(new_camera[0, 0]),
            "fy": float(new_camera[1, 1]),
            "cx": float(new_camera[0, 2]),
            "cy": float(new_camera[1, 2]),
            "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
        }

    colmap_context = load_colmap_context(manifest)
    if colmap_context is not None:
        points, colors, errors = colmap_sparse_prior(manifest, colmap_context)
    else:
        train_frames = [frame for frame in manifest["frames"] if frame["split"] == "train"]
        all_points = []
        all_colors = []
        all_errors = []
        for left, right in sample_neighbor_pairs(train_frames, max_pairs=10):
            image_a = read_image(resolve_from_manifest(scene_dir, left["image_path"]))
            image_b = read_image(resolve_from_manifest(scene_dir, right["image_path"]))
            mask_a = read_mask(resolve_from_manifest(scene_dir, left["mask_path"]))
            mask_b = read_mask(resolve_from_manifest(scene_dir, right["mask_path"]))
            tri = triangulate_frame_pair(left, right, image_a, image_b, mask_a=mask_a, mask_b=mask_b)
            if not len(tri["points"]):
                continue
            sampled_colors = sample_colors(image_a, tri["pixels_a"])
            all_points.append(tri["points"])
            all_colors.append(sampled_colors)
            all_errors.extend(tri["errors"].tolist())
        if not all_points:
            raise RuntimeError(f"Stage D found no triangulated points for {manifest['scene_id']}")
        points = np.concatenate(all_points, axis=0)
        colors = np.concatenate(all_colors, axis=0)
        errors = np.asarray(all_errors, dtype=np.float64)
        points, colors = filter_point_cloud(points, colors)
    ply_path = scene_dir / "stage_d_sparse_points.ply"
    write_ply(ply_path, points, colors)
    manifest["artifacts"]["stage_d"] = {
        "sparse_point_cloud": relpath(ply_path, scene_dir),
        "point_count": int(len(points)),
        "median_reprojection_px": float(np.median(errors)) if errors.size else None,
    }
    write_text(
        scene_dir / "stage_d_geometry_report.md",
        "\n".join(
            [
                f"# Stage D Geometry Prior - {manifest['scene_id']}",
                "",
                f"- sparse_point_count: {len(points)}",
                f"- median_reprojection_px: {float(np.median(errors)) if errors.size else float('nan'):.3f}",
                "- dense_reconstruction: skipped in baseline",
                "- learned_depth_prior: skipped in baseline",
            ]
        ),
    )
    write_json(manifest_path, manifest)


def load_colmap_context(manifest: dict) -> dict | None:
    source_scene = manifest.get("source_scene")
    frames = manifest.get("frames", [])
    if not source_scene or not frames or "source_image_name" not in frames[0]:
        return None
    model_dir = Path(source_scene) / "sparse" / "0"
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


def stage_e_baseline(manifest_path: Path, experiments_root: Path, outputs_root: Path) -> None:
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    scene_id = manifest["scene_id"]
    exp_dir = experiments_root / scene_id / "baseline-mini-gs"
    exp_dir.mkdir(parents=True, exist_ok=True)
    render_root = outputs_root / scene_id / "renders"
    validation_root = outputs_root / scene_id / "validation"
    render_root.mkdir(parents=True, exist_ok=True)
    validation_root.mkdir(parents=True, exist_ok=True)

    points, base_colors = read_ply(resolve_from_manifest(scene_dir, manifest["artifacts"]["stage_d"]["sparse_point_cloud"]))
    colors = fit_point_colors(manifest, scene_dir, points, base_colors)
    scales = estimate_scales(points, manifest)
    opacities = np.full((len(points),), 0.55, dtype=np.float32)

    checkpoints = []
    bootstrap_metrics = evaluate_model(manifest, scene_dir, points, base_colors, scales, opacities, render_root, prefix="bootstrap", write_images=False)
    checkpoints.append({"step": 0, **bootstrap_metrics})
    locked_metrics = evaluate_model(manifest, scene_dir, points, colors, scales, opacities, render_root, prefix="locked", write_images=True)
    checkpoints.append({"step": 1, **locked_metrics})

    np.savez_compressed(exp_dir / "checkpoint_locked.npz", points=points, colors=colors, scales=scales, opacities=opacities)
    write_json(exp_dir / "training_log.json", {"backend": "mini_gaussian_cpu", "checkpoints": checkpoints})
    write_text(
        exp_dir / "experiment_card.md",
        "\n".join(
            [
                f"# Stage E Baseline - {scene_id}",
                "",
                "- backbone: mini_gaussian_cpu",
                "- init: Stage D sparse point cloud",
                "- masks: applied during color fitting and metrics",
                "- note: this is debug baseline, not full CUDA 3DGS",
                "",
                f"- train_psnr: {locked_metrics['train']['psnr']:.3f}",
                f"- heldout_psnr: {locked_metrics['heldout']['psnr']:.3f}",
                f"- heldout_ssim: {locked_metrics['heldout']['ssim']:.4f}",
                f"- heldout_lpips_proxy: {locked_metrics['heldout']['lpips_proxy']:.4f}",
            ]
        ),
    )
    write_text(
        validation_root / "heldout_validation_v1.md",
        "\n".join(
            [
                f"# Held-out Validation - {scene_id}",
                "",
                f"- train_psnr: {locked_metrics['train']['psnr']:.3f}",
                f"- heldout_psnr: {locked_metrics['heldout']['psnr']:.3f}",
                f"- heldout_ssim: {locked_metrics['heldout']['ssim']:.4f}",
                f"- heldout_lpips_proxy: {locked_metrics['heldout']['lpips_proxy']:.4f}",
            ]
        ),
    )
    build_visual_sheet(manifest, scene_dir, render_root / "locked_train", render_root / "locked_heldout", validation_root / "visual_sheet_v1.png")
    manifest["artifacts"]["stage_e"] = {
        "backend": "mini_gaussian_cpu",
        "checkpoint": relpath(exp_dir / "checkpoint_locked.npz", scene_dir),
        "train_psnr": locked_metrics["train"]["psnr"],
        "heldout_psnr": locked_metrics["heldout"]["psnr"],
    }
    write_json(manifest_path, manifest)


def evaluate_model(
    manifest: dict,
    scene_dir: Path,
    points: np.ndarray,
    colors: np.ndarray,
    scales: np.ndarray,
    opacities: np.ndarray,
    render_root: Path,
    prefix: str,
    write_images: bool,
) -> dict:
    metrics = {"train": aggregate_empty_metrics(), "heldout": aggregate_empty_metrics()}
    for split_name in ("train", "heldout"):
        frames = [frame for frame in manifest["frames"] if frame["split"] == split_name]
        split_dir = render_root / f"{prefix}_{split_name}"
        if write_images:
            if split_dir.exists():
                shutil.rmtree(split_dir)
            split_dir.mkdir(parents=True, exist_ok=True)
        split_metrics = []
        for frame in frames:
            image = read_image(resolve_from_manifest(scene_dir, frame["image_path"]))
            mask = read_mask(resolve_from_manifest(scene_dir, frame["mask_path"]))
            render = render_gaussians(points, colors, scales, opacities, frame["intrinsics"], np.asarray(frame["pose_c2w"], dtype=np.float32), image.shape[:2])
            if write_images:
                Image.fromarray(render).save(split_dir / f"{frame['frame_id']}.png")
            split_metrics.append(compare_images(image, render, mask))
        metrics[split_name] = reduce_metrics(split_metrics)
    return metrics


def compare_images(reference: np.ndarray, prediction: np.ndarray, mask: np.ndarray) -> dict:
    valid = mask > 0
    ref = reference.astype(np.float32) / 255.0
    pred = prediction.astype(np.float32) / 255.0
    if not np.any(valid):
        valid = np.ones(mask.shape, dtype=bool)
    diff = ref[valid] - pred[valid]
    mse = float(np.mean(diff * diff))
    psnr = float(99.0 if mse == 0.0 else -10.0 * math.log10(max(mse, 1e-12)))
    ssim = simple_ssim(ref, pred, valid)
    lpips_proxy = float(np.mean(np.abs(diff)))
    return {"psnr": psnr, "ssim": ssim, "lpips_proxy": lpips_proxy}


def simple_ssim(ref: np.ndarray, pred: np.ndarray, valid: np.ndarray) -> float:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ref_gray = ref.mean(axis=2)
    pred_gray = pred.mean(axis=2)
    ref_vals = ref_gray[valid]
    pred_vals = pred_gray[valid]
    mu_x = float(ref_vals.mean())
    mu_y = float(pred_vals.mean())
    sigma_x = float(ref_vals.var())
    sigma_y = float(pred_vals.var())
    sigma_xy = float(((ref_vals - mu_x) * (pred_vals - mu_y)).mean())
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float(num / den) if den else 0.0


def reduce_metrics(items: list[dict]) -> dict:
    if not items:
        return aggregate_empty_metrics()
    return {key: float(np.mean([item[key] for item in items])) for key in items[0]}


def aggregate_empty_metrics() -> dict:
    return {"psnr": 0.0, "ssim": 0.0, "lpips_proxy": 1.0}


def fit_point_colors(manifest: dict, scene_dir: Path, points: np.ndarray, base_colors: np.ndarray) -> np.ndarray:
    accum = np.zeros_like(base_colors, dtype=np.float64)
    counts = np.zeros((len(points), 1), dtype=np.float64)
    for frame in manifest["frames"]:
        if frame["split"] != "train":
            continue
        image = read_image(resolve_from_manifest(scene_dir, frame["image_path"]))
        mask = read_mask(resolve_from_manifest(scene_dir, frame["mask_path"]))
        pixels, depth = project_for_frame(points, frame)
        valid = (
            (depth > 0.0)
            & (pixels[:, 0] >= 0)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 0] < image.shape[1])
            & (pixels[:, 1] < image.shape[0])
        )
        xs = pixels[valid, 0].astype(np.int32)
        ys = pixels[valid, 1].astype(np.int32)
        keep = mask[ys, xs] > 0
        valid_ids = np.where(valid)[0][keep]
        if not len(valid_ids):
            continue
        sample = image[ys[keep], xs[keep]].astype(np.float64)
        accum[valid_ids] += sample
        counts[valid_ids] += 1.0
    colors = base_colors.astype(np.float64)
    use = counts[:, 0] > 0
    colors[use] = accum[use] / counts[use]
    return np.clip(colors, 0, 255).astype(np.uint8)


def estimate_scales(points: np.ndarray, manifest: dict) -> np.ndarray:
    center = points.mean(axis=0)
    radius = float(np.median(np.linalg.norm(points - center, axis=1)))
    height = max((frame["intrinsics"]["height"] for frame in manifest["frames"]), default=240)
    base = max(radius / max(height, 1), 0.01)
    return np.full((len(points),), base * 16.0, dtype=np.float32)


def render_gaussians(
    points: np.ndarray,
    colors: np.ndarray,
    scales: np.ndarray,
    opacities: np.ndarray,
    intrinsics: dict,
    c2w: np.ndarray,
    image_hw: tuple[int, int],
) -> np.ndarray:
    height, width = image_hw
    image = np.zeros((height, width, 3), dtype=np.float32)
    alpha = np.zeros((height, width), dtype=np.float32)
    background = np.array([0.78, 0.80, 0.86], dtype=np.float32)
    pixels, depth = project_for_frame(points, {"intrinsics": intrinsics, "pose_c2w": c2w.tolist()})
    order = np.argsort(depth)
    for idx in order:
        z = depth[idx]
        if z <= 0.0:
            continue
        x, y = pixels[idx]
        if x < 0 or y < 0 or x >= width or y >= height:
            continue
        sigma = max(1.2, min(6.0, float(scales[idx] * intrinsics["fx"] / max(z, 1e-3))))
        radius = int(math.ceil(2.5 * sigma))
        x0 = max(0, int(x) - radius)
        x1 = min(width, int(x) + radius + 1)
        y0 = max(0, int(y) - radius)
        y1 = min(height, int(y) + radius + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        xs = np.arange(x0, x1, dtype=np.float32)
        ys = np.arange(y0, y1, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys)
        dist2 = (xx - x) ** 2 + (yy - y) ** 2
        weight = np.exp(-dist2 / max(2.0 * sigma * sigma, 1e-6)) * float(opacities[idx])
        remain = 1.0 - alpha[y0:y1, x0:x1]
        contrib = weight * remain
        image[y0:y1, x0:x1] += contrib[..., None] * (colors[idx].astype(np.float32) / 255.0)
        alpha[y0:y1, x0:x1] += contrib
    image += (1.0 - alpha)[..., None] * background
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def project_for_frame(points: np.ndarray, frame: dict) -> tuple[np.ndarray, np.ndarray]:
    intr = frame["intrinsics"]
    k = intrinsic_matrix(intr["fx"], intr["fy"], intr["cx"], intr["cy"])
    w2c = np.linalg.inv(np.asarray(frame["pose_c2w"], dtype=np.float32))
    proj = project_points(points, k, w2c)
    return proj[:, :2], proj[:, 2]


def triangulate_frame_pair(
    frame_a: dict,
    frame_b: dict,
    image_a: np.ndarray,
    image_b: np.ndarray,
    mask_a: np.ndarray | None = None,
    mask_b: np.ndarray | None = None,
) -> dict:
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(2500)
    key_a, desc_a = orb.detectAndCompute(gray_a, mask_a)
    key_b, desc_b = orb.detectAndCompute(gray_b, mask_b)
    if desc_a is None or desc_b is None or len(key_a) < 8 or len(key_b) < 8:
        return {"points": np.empty((0, 3), dtype=np.float32), "errors": np.empty((0,), dtype=np.float32), "pixels_a": np.empty((0, 2), dtype=np.float32)}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(desc_a, desc_b), key=lambda item: item.distance)
    matches = matches[:300]
    if len(matches) < 8:
        return {"points": np.empty((0, 3), dtype=np.float32), "errors": np.empty((0,), dtype=np.float32), "pixels_a": np.empty((0, 2), dtype=np.float32)}

    pts_a = np.float32([key_a[m.queryIdx].pt for m in matches])
    pts_b = np.float32([key_b[m.trainIdx].pt for m in matches])
    k_a = intrinsic_matrix(frame_a["intrinsics"]["fx"], frame_a["intrinsics"]["fy"], frame_a["intrinsics"]["cx"], frame_a["intrinsics"]["cy"])
    k_b = intrinsic_matrix(frame_b["intrinsics"]["fx"], frame_b["intrinsics"]["fy"], frame_b["intrinsics"]["cx"], frame_b["intrinsics"]["cy"])
    p_a = projection_matrix(k_a, np.linalg.inv(np.asarray(frame_a["pose_c2w"], dtype=np.float64)))
    p_b = projection_matrix(k_b, np.linalg.inv(np.asarray(frame_b["pose_c2w"], dtype=np.float64)))
    homog = cv2.triangulatePoints(p_a, p_b, pts_a.T, pts_b.T).T
    points = homog[:, :3] / np.clip(homog[:, 3:], 1e-8, None)
    repro_a = reproject(points, k_a, np.linalg.inv(np.asarray(frame_a["pose_c2w"], dtype=np.float64)))
    repro_b = reproject(points, k_b, np.linalg.inv(np.asarray(frame_b["pose_c2w"], dtype=np.float64)))
    err_a = np.linalg.norm(repro_a[:, :2] - pts_a, axis=1)
    err_b = np.linalg.norm(repro_b[:, :2] - pts_b, axis=1)
    depth_ok = (repro_a[:, 2] > 0.0) & (repro_b[:, 2] > 0.0)
    error = 0.5 * (err_a + err_b)
    keep = depth_ok & np.isfinite(error) & (error < np.percentile(error, 85) if len(error) > 10 else True)
    if not np.any(keep):
        keep = depth_ok
    return {"points": points[keep].astype(np.float32), "errors": error[keep].astype(np.float32), "pixels_a": pts_a[keep].astype(np.float32)}


def filter_point_cloud(points: np.ndarray, colors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(points, axis=0)
    dist = np.linalg.norm(points - center, axis=1)
    cutoff = np.percentile(dist, 92)
    keep = dist <= cutoff
    return points[keep], colors[keep]


def sample_colors(image: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    xs = np.clip(np.round(pixels[:, 0]).astype(np.int32), 0, image.shape[1] - 1)
    ys = np.clip(np.round(pixels[:, 1]).astype(np.int32), 0, image.shape[0] - 1)
    return image[ys, xs]


def project_points(points: np.ndarray, camera: np.ndarray, w2c: np.ndarray) -> np.ndarray:
    homo = np.concatenate([points.astype(np.float64), np.ones((len(points), 1), dtype=np.float64)], axis=1)
    cam = (w2c @ homo.T).T[:, :3]
    proj = (camera @ cam.T).T
    proj[:, 0] /= np.clip(proj[:, 2], 1e-8, None)
    proj[:, 1] /= np.clip(proj[:, 2], 1e-8, None)
    return proj


def reproject(points: np.ndarray, camera: np.ndarray, w2c: np.ndarray) -> np.ndarray:
    return project_points(points, camera, w2c)


def projection_matrix(camera: np.ndarray, w2c: np.ndarray) -> np.ndarray:
    return (camera @ w2c[:3, :]).astype(np.float64)


def intrinsic_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def build_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    blue = image[:, :, 2].astype(np.int16) - image[:, :, 1].astype(np.int16) > 10
    bright = hsv[:, :, 2] > 150
    low_sat = hsv[:, :, 1] < 120
    top = np.zeros(image.shape[:2], dtype=np.uint8)
    top[: int(image.shape[0] * 0.55), :] = 1
    sky_seed = ((blue & bright) | (bright & low_sat)) & (top > 0)
    sky = connected_to_top(sky_seed)
    highlights = hsv[:, :, 2] > 250
    ignore = sky | highlights
    mask = np.where(ignore, 0, 255).astype(np.uint8)
    mask = cv2.medianBlur(mask, 5)
    return mask


def connected_to_top(binary: np.ndarray) -> np.ndarray:
    mask = binary.astype(np.uint8)
    visited = np.zeros_like(mask, dtype=np.uint8)
    h, w = mask.shape
    stack = [(0, x) for x in range(w) if mask[0, x]]
    while stack:
        y, x = stack.pop()
        if visited[y, x]:
            continue
        visited[y, x] = 1
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                stack.append((ny, nx))
    return visited.astype(bool)


def draw_reprojection_overlay(frame_a: dict, frame_b: dict, scene_dir: Path, out_path: Path) -> None:
    image_a = read_image(resolve_from_manifest(scene_dir, frame_a["image_path"]))
    image_b = read_image(resolve_from_manifest(scene_dir, frame_b["image_path"]))
    tri = triangulate_frame_pair(frame_a, frame_b, image_a, image_b)
    if not len(tri["points"]):
        Image.fromarray(image_a).save(out_path)
        return
    k = intrinsic_matrix(frame_a["intrinsics"]["fx"], frame_a["intrinsics"]["fy"], frame_a["intrinsics"]["cx"], frame_a["intrinsics"]["cy"])
    w2c = np.linalg.inv(np.asarray(frame_a["pose_c2w"], dtype=np.float64))
    repro = reproject(tri["points"], k, w2c)
    overlay = image_a.copy()
    for px, py in repro[:, :2][:80]:
        cv2.circle(overlay, (int(px), int(py)), 2, (255, 0, 0), -1, cv2.LINE_AA)
    Image.fromarray(overlay).save(out_path)


def draw_colmap_overlay(manifest: dict, scene_dir: Path, context: dict, out_path: Path) -> None:
    image_map = {item["name"]: item for item in context["images"]}
    frame = manifest["frames"][0]
    image = read_image(resolve_from_manifest(scene_dir, frame["image_path"]))
    overlay = image.copy()
    source = image_map.get(frame["source_image_name"])
    if source is None:
        Image.fromarray(overlay).save(out_path)
        return
    intr = frame["intrinsics"]
    k = intrinsic_matrix(intr["fx"], intr["fy"], intr["cx"], intr["cy"])
    w2c = np.linalg.inv(np.asarray(frame["pose_c2w"], dtype=np.float64))
    camera = context["cameras"][source["camera_id"]]
    scale_x = frame["intrinsics"]["width"] / camera["width"]
    scale_y = frame["intrinsics"]["height"] / camera["height"]
    for idx, (xy, point_id) in enumerate(zip(source["xys"], source["point3d_ids"], strict=False)):
        if point_id < 0 or point_id not in context["points3d"]:
            continue
        point = context["points3d"][int(point_id)]
        repro = reproject(point["xyz"][None, :], k, w2c)[0]
        cv2.circle(overlay, (int(round(repro[0])), int(round(repro[1]))), 1, (255, 0, 0), -1, cv2.LINE_AA)
        if idx < 120:
            cv2.circle(overlay, (int(round(xy[0] * scale_x)), int(round(xy[1] * scale_y))), 1, (0, 255, 0), -1, cv2.LINE_AA)
    Image.fromarray(overlay).save(out_path)


def plot_frustums(frames: list[dict], out_path: Path, scene_id: str) -> None:
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    centers = np.asarray([frame["camera_center"] for frame in frames], dtype=np.float64)
    ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], s=18, c=np.linspace(0.1, 0.9, len(centers)), cmap="viridis")
    for frame in frames[:: max(1, len(frames) // 12)]:
        c2w = np.asarray(frame["pose_c2w"], dtype=np.float64)
        origin = c2w[:3, 3]
        forward = c2w[:3, 2]
        ax.quiver(origin[0], origin[1], origin[2], forward[0], forward[1], forward[2], length=2.0, color="red")
    ax.set_title(scene_id)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def build_visual_sheet(manifest: dict, scene_dir: Path, train_dir: Path, heldout_dir: Path, out_path: Path) -> None:
    picks = []
    for split, render_dir in (("train", train_dir), ("heldout", heldout_dir)):
        frames = [frame for frame in manifest["frames"] if frame["split"] == split][:2]
        for frame in frames:
            gt = read_image(resolve_from_manifest(scene_dir, frame["image_path"]))
            pred = read_image(render_dir / f"{frame['frame_id']}.png")
            picks.append(np.concatenate([gt, pred], axis=1))
    if not picks:
        return
    sheet = np.concatenate(picks, axis=0)
    Image.fromarray(sheet).save(out_path)


def sample_neighbor_pairs(frames: list[dict], max_pairs: int) -> Iterable[tuple[dict, dict]]:
    if len(frames) < 2:
        return []
    step = max(1, len(frames) // max_pairs)
    pairs = []
    for idx in range(0, len(frames) - 1, step):
        pairs.append((frames[idx], frames[min(idx + 1, len(frames) - 1)]))
    return pairs[:max_pairs]


def assign_spatial_splits(frames: list[dict]) -> None:
    centers = np.asarray([frame["camera_center"] for frame in frames], dtype=np.float64)
    centroid = centers.mean(axis=0)
    deltas = centers[:, :2] - centroid[:2]
    angles = np.arctan2(deltas[:, 1], deltas[:, 0])
    order = np.argsort(angles)
    total = len(frames)
    heldout_count = max(1, round(total * 0.1)) if total >= 10 else 1
    target_count = max(1, round(total * 0.1)) if total >= 10 else 1
    for rank, idx in enumerate(order):
        if rank < target_count:
            frames[idx]["split"] = "target"
        elif rank < target_count + heldout_count:
            frames[idx]["split"] = "heldout"
        else:
            frames[idx]["split"] = "train"


def split_counts(frames: list[dict]) -> dict:
    counts = {"train": 0, "heldout": 0, "target": 0}
    for frame in frames:
        counts[frame["split"]] += 1
    return counts


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        return vector
    return vector / norm


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def read_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def relpath(path: Path, start: Path) -> str:
    return os.path.relpath(path, start)


def resolve_from_manifest(scene_dir: Path, value: str) -> Path:
    return (scene_dir / value).resolve()


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        if colors is None:
            header = [
                "ply",
                "format ascii 1.0",
                f"element vertex {len(points)}",
                "property float x",
                "property float y",
                "property float z",
                "end_header",
            ]
            handle.write("\n".join(header) + "\n")
            for point in points:
                handle.write(f"{point[0]} {point[1]} {point[2]}\n")
            return
        header = [
            "ply",
            "format ascii 1.0",
            f"element vertex {len(points)}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header",
        ]
        handle.write("\n".join(header) + "\n")
        for point, color in zip(points, colors, strict=False):
            handle.write(f"{point[0]} {point[1]} {point[2]} {int(color[0])} {int(color[1])} {int(color[2])}\n")


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    end_header = lines.index("end_header")
    rows = [line.split() for line in lines[end_header + 1 :] if line.strip()]
    points = np.asarray([[float(row[0]), float(row[1]), float(row[2])] for row in rows], dtype=np.float32)
    if len(rows[0]) >= 6:
        colors = np.asarray([[int(row[3]), int(row[4]), int(row[5])] for row in rows], dtype=np.uint8)
    else:
        colors = np.full((len(points), 3), 200, dtype=np.uint8)
    return points, colors
