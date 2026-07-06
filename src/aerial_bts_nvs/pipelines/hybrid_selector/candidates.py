from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ...common.io import read_image, resolve_from_manifest
from ...common.layout import pipeline_root
from .pose_features import similarity_score


def target_size(target_view: dict[str, Any]) -> tuple[int, int]:
    intr = target_view["intrinsics"]
    return int(intr["width"]), int(intr["height"])


def resize_image(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    return np.asarray(Image.fromarray(image).resize((width, height), Image.Resampling.BILINEAR))


def find_nearest_train_frames(manifest: dict[str, Any], target_view: dict[str, Any], count: int = 2) -> list[dict[str, Any]]:
    train_frames = [frame for frame in manifest["frames"] if frame.get("split") == "train"]
    ranked = sorted(train_frames, key=lambda frame: similarity_score(frame, target_view))
    return ranked[: max(1, count)]


def hybrid_candidate_root(project_root: Path, scene_id: str, output_tag: str) -> Path:
    return pipeline_root(project_root, scene_id, "hybrid_selector", output_tag) / "candidates"


def candidate_output_path(project_root: Path, scene_id: str, output_tag: str, split_name: str, method: str, image_name: str) -> Path:
    root = hybrid_candidate_root(project_root, scene_id, output_tag) / split_name / method
    root.mkdir(parents=True, exist_ok=True)
    return root / image_name


def write_candidate_image(image: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)
    return path


def load_frame_image(scene_root: Path, frame: dict[str, Any], size: tuple[int, int] | None = None) -> np.ndarray:
    image = read_image(resolve_from_manifest(scene_root, frame["image_path"]))
    return resize_image(image, size) if size is not None else image


def render_base_candidate(project_root: Path, scene_id: str, base_output_tag: str, image_name: str, pipeline_name: str = "phase2_real") -> Path:
    target_root = pipeline_root(project_root, scene_id, pipeline_name, base_output_tag) / "03_render_eval" / "renders" / "target"
    path = target_root / image_name
    if not path.exists():
        raise FileNotFoundError(f"missing base target render: {path}")
    return path


def render_nearest_candidate(
    project_root: Path,
    scene_root: Path,
    manifest: dict[str, Any],
    target_view: dict[str, Any],
    output_tag: str,
    *,
    split_name: str = "target",
) -> Path:
    nearest = find_nearest_train_frames(manifest, target_view, count=1)[0]
    image = load_frame_image(scene_root, nearest, size=target_size(target_view))
    return write_candidate_image(
        image,
        candidate_output_path(project_root, manifest["scene_id"], output_tag, split_name, "nearest", target_view["image_name"]),
    )


def render_blend2_candidate(
    project_root: Path,
    scene_root: Path,
    manifest: dict[str, Any],
    target_view: dict[str, Any],
    output_tag: str,
    *,
    split_name: str = "target",
) -> Path:
    nearest = find_nearest_train_frames(manifest, target_view, count=2)
    size = target_size(target_view)
    if len(nearest) == 1:
        image = load_frame_image(scene_root, nearest[0], size=size)
    else:
        score_a = similarity_score(nearest[0], target_view)
        score_b = similarity_score(nearest[1], target_view)
        weight_a = 1.0 / max(score_a, 1e-6)
        weight_b = 1.0 / max(score_b, 1e-6)
        total = weight_a + weight_b
        image_a = load_frame_image(scene_root, nearest[0], size=size).astype(np.float32)
        image_b = load_frame_image(scene_root, nearest[1], size=size).astype(np.float32)
        image = np.clip((weight_a * image_a + weight_b * image_b) / total, 0, 255).astype(np.uint8)
    return write_candidate_image(
        image,
        candidate_output_path(project_root, manifest["scene_id"], output_tag, split_name, "blend2", target_view["image_name"]),
    )


def render_warp_candidate(
    project_root: Path,
    scene_root: Path,
    manifest: dict[str, Any],
    target_view: dict[str, Any],
    output_tag: str,
    *,
    max_angle_deg: float = 10.0,
    split_name: str = "target",
) -> Path | None:
    nearest = find_nearest_train_frames(manifest, target_view, count=1)[0]
    score = similarity_score(nearest, target_view)
    translation = float(np.linalg.norm(np.asarray(nearest["camera_center"], dtype=np.float64) - np.asarray(target_view["pose_c2w"], dtype=np.float64)[:3, 3]))
    angle_deg = (score - translation) / 0.02 if score > translation else 0.0
    if angle_deg > max_angle_deg:
        return None
    size = target_size(target_view)
    image = load_frame_image(scene_root, nearest, size=size)
    width, height = size
    train_center = np.asarray(nearest["camera_center"], dtype=np.float64)
    target_center = np.asarray(target_view["pose_c2w"], dtype=np.float64)[:3, 3]
    delta = target_center - train_center
    dx = float(np.clip(delta[0] * 0.05 * width, -0.10 * width, 0.10 * width))
    dy = float(np.clip(-delta[1] * 0.05 * height, -0.10 * height, 0.10 * height))
    matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    warped = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return write_candidate_image(
        warped,
        candidate_output_path(project_root, manifest["scene_id"], output_tag, split_name, "warp", target_view["image_name"]),
    )
