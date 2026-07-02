from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ...common.geometry import intrinsic_matrix, look_at_c2w, project_points
from ...common.io import write_json
from ...common.layout import raw_data_root


def bootstrap_sample_dataset(project_root: Path) -> Path:
    scene_id = "sample_bts_tower"
    scene_root = raw_data_root(project_root) / scene_id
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

    write_json(
        scene_root / "cameras.json",
        {
            "scene_id": scene_id,
            "pose_format": "c2w",
            "coord_system": "opencv",
            "unit_scale": "meter",
            "frames": frames,
        },
    )
    return scene_root


def synthetic_tower_geometry() -> tuple[np.ndarray, list[tuple[int, int, tuple[int, int, int]]]]:
    mast = []
    for z in np.linspace(0.0, 20.0, 11):
        mast.extend([(-0.5, -0.5, z), (0.5, -0.5, z), (0.5, 0.5, z), (-0.5, 0.5, z)])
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
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
        edges.append((box + a, box + b, (160, 120, 60)))
    return points, edges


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
        image[y, :] = np.array([220 - int(50 * t), 205 - int(30 * t), 130 + int(90 * (1.0 - t))], dtype=np.uint8)
    image[int(height * 0.72) :, :] = np.array([45, 90, 50], dtype=np.uint8)

    proj = project_points(points, intrinsic_matrix(fx, fy, cx, cy), np.linalg.inv(c2w))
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
