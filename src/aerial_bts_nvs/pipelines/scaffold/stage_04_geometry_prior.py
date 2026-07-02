from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ...common.colmap import colmap_sparse_prior, load_colmap_context
from ...common.geometry import filter_point_cloud, intrinsic_matrix, sample_colors, triangulate_frame_pair
from ...common.io import read_image, read_json, read_mask, relpath, resolve_from_manifest, write_json, write_ply, write_text
from ...common.layout import project_root_from_scene_dir, scaffold_step_root
from .stage_02_pose_qa import sample_neighbor_pairs


def stage_04_geometry_prior(manifest_path: Path) -> None:
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    step_root = scaffold_step_root(project_root_from_scene_dir(scene_dir), manifest["scene_id"], "04_geometry_prior")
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
        out_path = undist_dir / f"{frame['frame_id']}.png"
        cv2.imwrite(str(out_path), cv2.undistort(image, camera, dist, None, new_camera))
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
        all_points = []
        all_colors = []
        all_errors = []
        for left, right in sample_neighbor_pairs([frame for frame in manifest["frames"] if frame["split"] == "train"], max_pairs=10):
            image_a = read_image(resolve_from_manifest(scene_dir, left["image_path"]))
            tri = triangulate_frame_pair(
                left,
                right,
                image_a,
                read_image(resolve_from_manifest(scene_dir, right["image_path"])),
                mask_a=read_mask(resolve_from_manifest(scene_dir, left["mask_path"])),
                mask_b=read_mask(resolve_from_manifest(scene_dir, right["mask_path"])),
            )
            if not len(tri["points"]):
                continue
            all_points.append(tri["points"])
            all_colors.append(sample_colors(image_a, tri["pixels_a"]))
            all_errors.extend(tri["errors"].tolist())
        if not all_points:
            raise RuntimeError(f"Stage D found no triangulated points for {manifest['scene_id']}")
        points = np.concatenate(all_points, axis=0)
        colors = np.concatenate(all_colors, axis=0)
        errors = np.asarray(all_errors, dtype=np.float64)
        points, colors = filter_point_cloud(points, colors)

    ply_path = step_root / "sparse_points.ply"
    write_ply(ply_path, points, colors)
    manifest["artifacts"]["stage_d"] = {
        "sparse_point_cloud": relpath(ply_path, scene_dir),
        "point_count": int(len(points)),
        "median_reprojection_px": float(np.median(errors)) if errors.size else None,
    }
    write_text(
        step_root / "geometry_report.md",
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
