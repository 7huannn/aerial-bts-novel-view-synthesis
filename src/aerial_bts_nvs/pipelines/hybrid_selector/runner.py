from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ...common.io import read_image, read_json, write_json, write_text
from ...common.layout import pipeline_root, processed_data_root
from ...common.metrics import compare_images, reduce_metrics, white_mask_like
from .candidates import hybrid_candidate_root, render_blend2_candidate, render_nearest_candidate, render_warp_candidate
from .decision_table import build_decision_table
from .pose_features import compute_view_pose_features, score_heldout_hardness


def heldout_as_target_view(frame: dict[str, Any]) -> dict[str, Any]:
    return {
        "frame_id": frame["frame_id"],
        "image_name": f"{frame['frame_id']}.png",
        "intrinsics": frame["intrinsics"],
        "pose_c2w": frame["pose_c2w"],
    }


def select_heldout_hard_frames(manifest: dict[str, Any], limit: int | None = None) -> list[dict[str, Any]]:
    heldout_frames = [frame for frame in manifest["frames"] if frame.get("split") == "heldout"]
    heldout_frames.sort(key=lambda frame: score_heldout_hardness(frame, manifest.get("target_views", [])))
    return heldout_frames[:limit] if limit else heldout_frames


def render_candidate_set(
    project_root: Path,
    scene_root: Path,
    manifest: dict[str, Any],
    candidate_output_tag: str,
    heldout_frames: list[dict[str, Any]],
) -> dict[str, Path]:
    for frame in heldout_frames:
        target_view = heldout_as_target_view(frame)
        render_nearest_candidate(project_root, scene_root, manifest, target_view, candidate_output_tag, split_name="heldout")
        render_blend2_candidate(project_root, scene_root, manifest, target_view, candidate_output_tag, split_name="heldout")
        render_warp_candidate(project_root, scene_root, manifest, target_view, candidate_output_tag, split_name="heldout")
    root = hybrid_candidate_root(project_root, manifest["scene_id"], candidate_output_tag) / "heldout"
    return {
        "nearest": root / "nearest",
        "blend2": root / "blend2",
        "warp": root / "warp",
    }


def evaluate_method_on_frames(scene_root: Path, heldout_frames: list[dict[str, Any]], render_root: Path, roi_manifest: dict, scene_id: str) -> dict[str, Any]:
    items_full_frame = []
    items_roi = []
    per_frame = []
    train_frames = [frame for frame in read_json(scene_root / "manifest.json")["frames"] if frame.get("split") == "train"]
    for frame in heldout_frames:
        image_name = f"{frame['frame_id']}.png"
        pred_path = render_root / image_name
        if not pred_path.exists():
            continue
        gt = read_image((scene_root / frame["image_path"]).resolve())
        pred = read_image(pred_path)
        full_frame = compare_images(gt, pred, white_mask_like(gt))
        roi = resolve_roi(roi_manifest, scene_id, "heldout", frame["frame_id"])
        roi_metric = compare_images(
            crop_rgb(gt, roi),
            crop_rgb(pred, roi),
            white_mask_like(crop_rgb(gt, roi)),
        )
        target_features = compute_view_pose_features(train_frames, heldout_as_target_view(frame))
        items_full_frame.append(full_frame)
        items_roi.append(roi_metric)
        per_frame.append(
            {
                "frame_id": frame["frame_id"],
                "target_class": target_features["target_class"],
                "full_frame": full_frame,
                "roi": roi_metric,
                "features": target_features,
            }
        )
    return {
        "frame_count": len(per_frame),
        "full_frame": reduce_metrics(items_full_frame),
        "roi": reduce_metrics(items_roi),
        "per_frame": per_frame,
    }


def aggregate_class_metrics(method_summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in method_summary["per_frame"]:
        grouped.setdefault(item["target_class"], []).append(item)
    result = {}
    for class_name, items in grouped.items():
        result[class_name] = {
            "frame_count": len(items),
            "full_frame": reduce_metrics([item["full_frame"] for item in items]),
            "roi": reduce_metrics([item["roi"] for item in items]),
        }
    return result


def merge_class_metrics(method_summaries: dict[str, dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    per_method_class = {method: aggregate_class_metrics(summary) for method, summary in method_summaries.items()}
    class_names = sorted({class_name for summary in per_method_class.values() for class_name in summary})
    merged: dict[str, dict[str, dict[str, Any]]] = {}
    for class_name in class_names:
        if "base" not in per_method_class or class_name not in per_method_class["base"]:
            continue
        merged[class_name] = {}
        for method_name, class_summary in per_method_class.items():
            if class_name in class_summary:
                merged[class_name][method_name] = class_summary[class_name]
    return merged


def render_compare_markdown(payload: dict[str, Any]) -> str:
    lines = [
        f"# Hybrid Compare - {payload['scene_id']}",
        "",
        f"- base_output_tag: {payload['base_output_tag']}",
        f"- candidate_output_tag: {payload['candidate_output_tag']}",
        f"- heldout_frame_count: {payload['heldout_frame_count']}",
        "",
        "## Decision Table",
    ]
    for class_name, class_info in payload["decision_table"]["classes"].items():
        lines.append(f"- {class_name}: {class_info['selected_method']} ({class_info['reason']})")
    return "\n".join(lines)


def run_hybrid_compare(
    project_root: Path,
    scene_id: str,
    base_output_tag: str,
    candidate_output_tag: str,
    roi_manifest_path: Path,
    heldout_limit: int | None = None,
) -> dict[str, Any]:
    scene_root = processed_data_root(project_root) / scene_id
    manifest = read_json(scene_root / "manifest.json")
    roi_manifest = read_json(roi_manifest_path)
    heldout_frames = select_heldout_hard_frames(manifest, limit=heldout_limit)
    if not heldout_frames:
        raise ValueError(f"no heldout frames for scene: {scene_id}")

    candidate_roots = render_candidate_set(project_root, scene_root, manifest, candidate_output_tag, heldout_frames)
    base_root = pipeline_root(project_root, scene_id, "phase2_real", base_output_tag) / "03_render_eval" / "renders" / "heldout"
    method_summaries = {
        "base": evaluate_method_on_frames(scene_root, heldout_frames, base_root, roi_manifest, scene_id),
        "nearest": evaluate_method_on_frames(scene_root, heldout_frames, candidate_roots["nearest"], roi_manifest, scene_id),
        "blend2": evaluate_method_on_frames(scene_root, heldout_frames, candidate_roots["blend2"], roi_manifest, scene_id),
        "warp": evaluate_method_on_frames(scene_root, heldout_frames, candidate_roots["warp"], roi_manifest, scene_id),
    }
    decision_table = build_decision_table(scene_id, merge_class_metrics(method_summaries))
    compare_root = hybrid_candidate_root(project_root, scene_id, candidate_output_tag).parent
    payload = {
        "scene_id": scene_id,
        "base_output_tag": base_output_tag,
        "candidate_output_tag": candidate_output_tag,
        "heldout_frame_count": len(heldout_frames),
        "heldout_frame_ids": [frame["frame_id"] for frame in heldout_frames],
        "method_summaries": method_summaries,
        "decision_table": decision_table,
    }
    write_json(compare_root / "compare_metrics.json", payload)
    write_json(compare_root / "decision_table.json", decision_table)
    write_text(compare_root / "compare_summary.md", render_compare_markdown(payload))
    return payload


def resolve_roi(roi_manifest: dict, scene_id: str, split_name: str, frame_name: str) -> tuple[int, int, int, int]:
    scene = roi_manifest.get(scene_id)
    if scene is None:
        raise ValueError(f"missing ROI scene: {scene_id}")
    split_overrides = scene.get(split_name, {})
    if frame_name in split_overrides:
        return tuple(split_overrides[frame_name])
    if "default_roi" in scene:
        return tuple(scene["default_roi"])
    raise ValueError(f"missing ROI for {scene_id}:{split_name}:{frame_name}")


def crop_rgb(image: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    return image[y : y + h, x : x + w]
