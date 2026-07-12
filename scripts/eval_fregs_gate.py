from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from aerial_bts_nvs.common.metrics_v2 import image_metrics, mean_metrics


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def render_path(root: Path, target: dict) -> Path:
    direct = root / target["image_name"]
    if direct.exists():
        return direct
    matches = list(root.glob(f"{target['frame_id']}.*"))
    if len(matches) != 1:
        raise FileNotFoundError(f"render for {target['frame_id']} under {root}")
    return matches[0]


def sha256_paths(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def robust_focus_point(frames: list[dict]) -> np.ndarray:
    def solve(items: list[dict]) -> np.ndarray:
        matrix, vector = np.zeros((3, 3)), np.zeros(3)
        for frame in items:
            pose = np.asarray(frame["pose_c2w"], dtype=np.float64)
            center, direction = pose[:3, 3], pose[:3, 2]
            direction /= np.linalg.norm(direction)
            projector = np.eye(3) - np.outer(direction, direction)
            matrix += projector
            vector += projector @ center
        return np.linalg.solve(matrix, vector)

    selected = frames
    point = solve(selected)
    for _ in range(3):
        distances = []
        for frame in selected:
            pose = np.asarray(frame["pose_c2w"], dtype=np.float64)
            distances.append(np.linalg.norm(np.cross(point - pose[:3, 3], pose[:3, 2])))
        cutoff = float(np.quantile(distances, 0.75))
        selected = [frame for frame, distance in zip(selected, distances, strict=True) if distance <= cutoff]
        point = solve(selected)
    return point


def projected_roi(target: dict, point: np.ndarray, size: int = 320) -> list[int] | None:
    pose = np.asarray(target["pose_c2w"], dtype=np.float64)
    camera_point = pose[:3, :3].T @ (point - pose[:3, 3])
    if camera_point[2] <= 0:
        return None
    intrinsics = target["intrinsics"]
    x = intrinsics["fx"] * camera_point[0] / camera_point[2] + intrinsics["cx"]
    y = intrinsics["fy"] * camera_point[1] / camera_point[2] + intrinsics["cy"]
    width, height = int(intrinsics["width"]), int(intrinsics["height"])
    if not (0 <= x < width and 0 <= y < height):
        return None
    half = size // 2
    x0, y0 = max(0, round(x) - half), max(0, round(y) - half)
    x1, y1 = min(width, x0 + size), min(height, y0 + size)
    x0, y0 = max(0, x1 - size), max(0, y1 - size)
    return [x0, y0, x1 - x0, y1 - y0]


def sharpness(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def crop(image: np.ndarray, roi: list[int]) -> np.ndarray:
    x, y, width, height = roi
    return image[y : y + height, x : x + width]


def evaluate(manifest_path: Path, renders: Path, frozen_rois: dict[str, list[int]] | None) -> dict:
    manifest = json.loads(manifest_path.read_text())
    focus_point = robust_focus_point(manifest["frames"])
    full_rows, roi_rows, frame_rows, gt_paths, render_paths = [], [], [], [], []
    rois = dict(frozen_rois or {})
    for target in manifest["target_views"]:
        frame_id = target["frame_id"]
        gt_path = (manifest_path.parent / target["gt_image"]).resolve()
        prediction_path = render_path(renders, target)
        reference, prediction = read_rgb(gt_path), read_rgb(prediction_path)
        metric = image_metrics(reference, prediction)
        ratio = sharpness(prediction) / max(sharpness(reference), 1e-12)
        roi = rois.get(frame_id) if frozen_rois is not None else projected_roi(target, focus_point)
        row = {"frame_id": frame_id, "full": metric, "sharpness_ratio": ratio, "roi": roi}
        if roi is not None:
            roi_metric = image_metrics(crop(reference, roi), crop(prediction, roi))
            roi_ratio = sharpness(crop(prediction, roi)) / max(sharpness(crop(reference, roi)), 1e-12)
            row["bts_proxy"] = roi_metric | {"sharpness_ratio": roi_ratio}
            roi_rows.append(row["bts_proxy"])
            rois[frame_id] = roi
        full_rows.append(metric)
        frame_rows.append(row)
        gt_paths.append(gt_path)
        render_paths.append(prediction_path)
    if len(frame_rows) != 50:
        raise RuntimeError(f"expected 50 targets, found {len(frame_rows)}")
    return {
        "scene_id": manifest["scene_id"],
        "target_count": len(frame_rows),
        "render_root": str(renders),
        "full": mean_metrics(full_rows),
        "focus": {"mean_laplacian_variance_ratio": float(np.mean([row["sharpness_ratio"] for row in frame_rows]))},
        "bts_proxy": mean_metrics(roi_rows),
        "bts_proxy_count": len(roi_rows),
        "bts_proxy_rois": rois,
        "focus_point": focus_point.tolist(),
        "frames": frame_rows,
        "hashes": {
            "ground_truth_set_sha256": sha256_paths(gt_paths),
            "render_set_sha256": sha256_paths(render_paths),
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        },
    }


def gate(candidate: dict, baseline: dict) -> dict:
    delta = {
        "full_psnr": candidate["full"]["psnr"] - baseline["full"]["psnr"],
        "full_ssim": candidate["full"]["ssim"] - baseline["full"]["ssim"],
        "full_mae": candidate["full"]["mae"] - baseline["full"]["mae"],
        "focus_ratio_multiplier": candidate["focus"]["mean_laplacian_variance_ratio"]
        / baseline["focus"]["mean_laplacian_variance_ratio"],
        "bts_proxy_psnr": candidate["bts_proxy"]["psnr"] - baseline["bts_proxy"]["psnr"],
    }
    checks = {
        "full_psnr": delta["full_psnr"] >= 0.20,
        "full_ssim": candidate["full"]["ssim"] >= 0.653964,
        "full_mae": candidate["full"]["mae"] <= 0.053453,
        "focus": delta["focus_ratio_multiplier"] >= 1.10,
        "bts_proxy": delta["bts_proxy_psnr"] >= 0.30,
    }
    return {"status": "metrics_pass" if all(checks.values()) else "failed", "checks": checks, "delta": delta}


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze or evaluate the EXP-021 full/focus/BTS proxy gate")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--renders", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    result = evaluate(
        args.manifest.resolve(),
        args.renders.resolve(),
        baseline["bts_proxy_rois"] if baseline else None,
    )
    if baseline:
        result["experiment_id"] = "EXP-021"
        result["baseline"] = {key: baseline[key] for key in ("full", "focus", "bts_proxy", "hashes")}
        result["gate"] = gate(result, baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("full", "focus", "bts_proxy")}, indent=2))
    if "gate" in result:
        print(json.dumps(result["gate"], indent=2))


if __name__ == "__main__":
    main()
