from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from aerial_bts_nvs.common.metrics_v2 import image_metrics, mean_metrics


TIME_RE = re.compile(r"DJI_(\d{14})_(\d+)")


def frame_key(name: str) -> tuple[int, int]:
    match = TIME_RE.search(name)
    if not match:
        raise ValueError(f"Cannot extract DJI time/index from {name}")
    return int(match.group(1)), int(match.group(2))


def read_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def interpolate(left: np.ndarray, right: np.ndarray, alpha: float) -> np.ndarray:
    if left.shape != right.shape:
        raise ValueError(f"source shape mismatch: {left.shape} vs {right.shape}")
    small_size = (left.shape[1] // 2, left.shape[0] // 2)
    lsmall = cv2.resize(left, small_size)
    rsmall = cv2.resize(right, small_size)
    flow_lr = cv2.calcOpticalFlowFarneback(cv2.cvtColor(lsmall, cv2.COLOR_RGB2GRAY), cv2.cvtColor(rsmall, cv2.COLOR_RGB2GRAY), None, .5, 4, 25, 4, 7, 1.5, 0)
    flow_rl = cv2.calcOpticalFlowFarneback(cv2.cvtColor(rsmall, cv2.COLOR_RGB2GRAY), cv2.cvtColor(lsmall, cv2.COLOR_RGB2GRAY), None, .5, 4, 25, 4, 7, 1.5, 0)
    h, w = lsmall.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    wl = cv2.remap(lsmall, grid_x - alpha * flow_lr[..., 0], grid_y - alpha * flow_lr[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    wr = cv2.remap(rsmall, grid_x - (1.0 - alpha) * flow_rl[..., 0], grid_y - (1.0 - alpha) * flow_rl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    result = (1.0 - alpha) * wl.astype(np.float32) + alpha * wr.astype(np.float32)
    return cv2.resize(np.clip(result, 0, 255).astype(np.uint8), (left.shape[1], left.shape[0]), interpolation=cv2.INTER_CUBIC)


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU bidirectional-flow proof on public target frames")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    manifest_path = Path(args.manifest).resolve()
    scene_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    sources = sorted(manifest["frames"], key=lambda frame: frame_key(frame["frame_id"]))
    targets = sorted(manifest.get("target_views", []), key=lambda frame: frame_key(frame["frame_id"]))
    if args.max_frames:
        targets = targets[: args.max_frames]
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    source_keys = [frame_key(frame["frame_id"]) for frame in sources]
    for target in targets:
        key = frame_key(target["frame_id"])
        before = [i for i, value in enumerate(source_keys) if value < key]
        after = [i for i, value in enumerate(source_keys) if value > key]
        if not before or not after:
            continue
        li, ri = before[-1], after[0]
        lk, rk = source_keys[li][1], source_keys[ri][1]
        alpha = float(np.clip((key[1] - lk) / max(rk - lk, 1), 0.0, 1.0))
        left = read_rgb((scene_dir / sources[li]["image_path"]).resolve())
        right = read_rgb((scene_dir / sources[ri]["image_path"]).resolve())
        prediction = interpolate(left, right, alpha)
        image_name = target.get("image_name", f"{target['frame_id']}.png")
        Image.fromarray(prediction).save(output / image_name)
        row = {"image": image_name, "left": sources[li]["frame_id"], "right": sources[ri]["frame_id"], "alpha": alpha}
        if target.get("gt_image"):
            gt = read_rgb((scene_dir / target["gt_image"]).resolve())
            row.update(image_metrics(gt, prediction))
            nearest = left if alpha <= 0.5 else right
            row.update({f"nearest_{k}": v for k, v in image_metrics(gt, nearest).items()})
        rows.append(row)
        print(f"[{len(rows)}/{len(targets)}] {image_name}", flush=True)
    metric_rows = [{k: row[k] for k in ("psnr", "ssim", "mae")} for row in rows if "psnr" in row]
    nearest_rows = [
        {k: row[f"nearest_{k}"] for k in ("psnr", "ssim", "mae")} for row in rows if "nearest_psnr" in row
    ]
    report = {
        "scene_id": manifest["scene_id"],
        "render_count": len(rows),
        "metrics": mean_metrics(metric_rows),
        "nearest_source_metrics": mean_metrics(nearest_rows),
        "frames": rows,
    }
    (output / "temporal_proof.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["metrics"], indent=2))
    print("nearest source:", json.dumps(report["nearest_source_metrics"], indent=2))


if __name__ == "__main__":
    main()
