from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from ...common.colmap import collect_colmap_reprojection_stats, load_colmap_context
from ...common.geometry import intrinsic_matrix, reproject, triangulate_frame_pair
from ...common.io import read_image, read_json, relpath, resolve_from_manifest, write_json, write_ply, write_text
from ...common.layout import project_root_from_scene_dir, scaffold_step_root


def stage_02_pose_qa(manifest_path: Path) -> None:
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    step_root = scaffold_step_root(project_root_from_scene_dir(scene_dir), manifest["scene_id"], "02_pose_qa")
    frames = manifest["frames"]
    pairs = []
    preview_points = None
    preview_colors = None
    colmap_context = load_colmap_context(manifest)
    if colmap_context is not None:
        all_errors, preview_points, preview_colors = collect_colmap_reprojection_stats(manifest, colmap_context)
    else:
        all_errors = []
        sparse_points = []
        pairs = list(sample_neighbor_pairs([frame for frame in frames if frame["split"] == "train"], max_pairs=8))
        for left, right in pairs:
            tri = triangulate_frame_pair(
                left,
                right,
                read_image(resolve_from_manifest(scene_dir, left["image_path"])),
                read_image(resolve_from_manifest(scene_dir, right["image_path"])),
            )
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
    flagged = [frames[idx]["frame_id"] for idx in range(1, len(frames)) if delta_med > 0.0 and float(np.linalg.norm(centers[idx] - centers[idx - 1])) > 2.0 * delta_med]
    status = "RED" if median_error > 5.0 or p90_error > 10.0 else "YELLOW" if median_error > 2.0 or p90_error > 5.0 or flagged else "GREEN"

    preview_path = step_root / "sparse_preview.ply"
    if preview_points is not None and len(preview_points):
        write_ply(preview_path, preview_points[:5000], None if preview_colors is None else preview_colors[:5000])
    frustum_path = step_root / "frustums.png"
    overlay_path = step_root / "reprojection_overlay.png"
    plot_frustums(frames, frustum_path, manifest["scene_id"])
    if colmap_context is not None:
        draw_colmap_overlay(manifest, scene_dir, colmap_context, overlay_path)
    elif pairs:
        draw_reprojection_overlay(pairs[0][0], pairs[0][1], scene_dir, overlay_path)

    write_json(step_root / "accepted_frames.json", [frame["frame_id"] for frame in frames])
    write_json(step_root / "rejected_frames.json", [])
    write_text(
        step_root / "convention_audit.md",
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
        step_root / "pose_qa.md",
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


def sample_neighbor_pairs(frames: list[dict], max_pairs: int) -> Iterable[tuple[dict, dict]]:
    if len(frames) < 2:
        return []
    step = max(1, len(frames) // max_pairs)
    pairs = []
    for idx in range(0, len(frames) - 1, step):
        pairs.append((frames[idx], frames[min(idx + 1, len(frames) - 1)]))
    return pairs[:max_pairs]


def draw_reprojection_overlay(frame_a: dict, frame_b: dict, scene_dir: Path, out_path: Path) -> None:
    image_a = read_image(resolve_from_manifest(scene_dir, frame_a["image_path"]))
    tri = triangulate_frame_pair(frame_a, frame_b, image_a, read_image(resolve_from_manifest(scene_dir, frame_b["image_path"])))
    if not len(tri["points"]):
        Image.fromarray(image_a).save(out_path)
        return
    k = intrinsic_matrix(frame_a["intrinsics"]["fx"], frame_a["intrinsics"]["fy"], frame_a["intrinsics"]["cx"], frame_a["intrinsics"]["cy"])
    repro = reproject(tri["points"], k, np.linalg.inv(np.asarray(frame_a["pose_c2w"], dtype=np.float64)))
    overlay = image_a.copy()
    for px, py in repro[:, :2][:80]:
        cv2.circle(overlay, (int(px), int(py)), 2, (255, 0, 0), -1, cv2.LINE_AA)
    Image.fromarray(overlay).save(out_path)


def draw_colmap_overlay(manifest: dict, scene_dir: Path, context: dict, out_path: Path) -> None:
    image_map = {item["name"]: item for item in context["images"]}
    frame = manifest["frames"][0]
    overlay = read_image(resolve_from_manifest(scene_dir, frame["image_path"])).copy()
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
