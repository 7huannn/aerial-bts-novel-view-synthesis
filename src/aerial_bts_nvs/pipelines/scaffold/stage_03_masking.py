from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ...common.io import read_image, read_json, relpath, resolve_from_manifest, write_json, write_text
from ...common.layout import project_root_from_scene_dir, scaffold_step_root


def stage_03_masking(manifest_path: Path) -> None:
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    step_root = scaffold_step_root(project_root_from_scene_dir(scene_dir), manifest["scene_id"], "03_masking")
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
    risk = "HIGH" if exposure_drift > 0.2 or blur_bad > max(2, len(blur_arr) // 4) else "MEDIUM" if exposure_drift > 0.1 else "LOW"

    write_json(step_root / "manual_correction.json", manual)
    write_text(
        step_root / "mask_policy.md",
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
        step_root / "mask_qa.md",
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
        step_root / "photometric_risk.md",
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


def build_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    blue = image[:, :, 2].astype(np.int16) - image[:, :, 1].astype(np.int16) > 10
    bright = hsv[:, :, 2] > 150
    low_sat = hsv[:, :, 1] < 120
    top = np.zeros(image.shape[:2], dtype=np.uint8)
    top[: int(image.shape[0] * 0.55), :] = 1
    sky = connected_to_top(((blue & bright) | (bright & low_sat)) & (top > 0))
    mask = np.where(sky | (hsv[:, :, 2] > 250), 0, 255).astype(np.uint8)
    return cv2.medianBlur(mask, 5)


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
