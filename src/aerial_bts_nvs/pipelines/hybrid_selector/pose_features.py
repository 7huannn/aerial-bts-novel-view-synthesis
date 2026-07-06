from __future__ import annotations

import math
from typing import Any

import numpy as np


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        return vector
    return vector / norm


def forward_vector(view: dict[str, Any]) -> np.ndarray:
    pose = np.asarray(view["pose_c2w"], dtype=np.float64)
    return normalize(pose[:3, 2])


def camera_center(view: dict[str, Any]) -> np.ndarray:
    if "camera_center" in view:
        return np.asarray(view["camera_center"], dtype=np.float64)
    pose = np.asarray(view["pose_c2w"], dtype=np.float64)
    return pose[:3, 3]


def rotation_angle_degrees(left: np.ndarray, right: np.ndarray) -> float:
    cosine = float(np.clip(np.dot(left, right), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def similarity_score(source_view: dict[str, Any], target_view: dict[str, Any]) -> float:
    translation = float(np.linalg.norm(camera_center(source_view) - camera_center(target_view)))
    angle_deg = rotation_angle_degrees(forward_vector(source_view), forward_vector(target_view))
    return translation + 0.02 * angle_deg


def score_heldout_hardness(frame: dict[str, Any], target_views: list[dict[str, Any]]) -> float:
    if not target_views:
        return float("inf")
    return min(similarity_score(frame, target_view) for target_view in target_views)


def compute_view_pose_features(train_frames: list[dict[str, Any]], target_view: dict[str, Any]) -> dict[str, Any]:
    ranked = []
    target_center = camera_center(target_view)
    target_forward = forward_vector(target_view)
    for frame in train_frames:
        train_center = camera_center(frame)
        translation = float(np.linalg.norm(train_center - target_center))
        angle_deg = rotation_angle_degrees(forward_vector(frame), target_forward)
        score = translation + 0.02 * angle_deg
        ranked.append(
            {
                "frame_id": frame["frame_id"],
                "translation": translation,
                "angle_deg": angle_deg,
                "score": score,
            }
        )
    ranked.sort(key=lambda item: item["score"])
    best = ranked[0]
    second = ranked[1] if len(ranked) > 1 else ranked[0]
    features = {
        "target_frame_id": target_view["frame_id"],
        "image_name": target_view.get("image_name", f"{target_view['frame_id']}.png"),
        "nearest_train_frame_id": best["frame_id"],
        "second_train_frame_id": second["frame_id"],
        "nearest_translation": best["translation"],
        "nearest_angle_deg": best["angle_deg"],
        "nearest_similarity_score": best["score"],
        "nearest_rank_gap": max(0.0, second["score"] - best["score"]),
    }
    features["target_class"] = classify_target(features)
    return features


def classify_target(features: dict[str, Any]) -> str:
    nearest_translation = float(features["nearest_translation"])
    nearest_angle_deg = float(features["nearest_angle_deg"])
    nearest_rank_gap = float(features["nearest_rank_gap"])
    if nearest_translation > 2.5 or nearest_angle_deg > 35.0:
        return "far_or_sparse"
    if nearest_translation <= 1.0 and nearest_angle_deg <= 10.0 and nearest_rank_gap <= 0.20:
        return "near_low_parallax"
    if nearest_translation <= 1.5 and nearest_angle_deg <= 20.0 and nearest_rank_gap <= 0.50:
        return "near_medium_risk"
    return "near_high_risk"


def compute_target_pose_features(manifest: dict[str, Any]) -> dict[str, Any]:
    frames = manifest.get("frames", [])
    train_frames = [frame for frame in frames if frame.get("split") == "train"]
    target_views = manifest.get("target_views", [])
    if not train_frames:
        raise ValueError("manifest has no train frames")
    if not target_views:
        raise ValueError("manifest has no target views")

    targets = []
    for target_view in target_views:
        targets.append(compute_view_pose_features(train_frames, target_view))

    class_counts: dict[str, int] = {}
    for item in targets:
        class_counts[item["target_class"]] = class_counts.get(item["target_class"], 0) + 1
    targets.sort(key=lambda item: (item["target_class"], item["nearest_similarity_score"], item["target_frame_id"]))
    hardest = sorted(targets, key=lambda item: item["nearest_similarity_score"], reverse=True)[:10]
    return {
        "scene_id": manifest.get("scene_id"),
        "train_frame_count": len(train_frames),
        "target_view_count": len(target_views),
        "class_counts": class_counts,
        "targets": targets,
        "hardest_targets": hardest,
    }
