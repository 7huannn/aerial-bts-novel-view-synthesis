from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from aerial_bts_nvs.common.metrics_v2 import image_metrics, mean_metrics


def common_intrinsics(camera_xml: Path) -> tuple[np.ndarray, tuple[int, int]]:
    calibration = ET.parse(camera_xml).getroot().find("chunk/sensors/sensor/calibration")
    resolution = calibration.find("resolution")
    width, height = int(resolution.get("width")), int(resolution.get("height"))
    values = {name: float(calibration.find(name).text) for name in ("fx", "fy", "cx", "cy")}
    return np.array([[values["fx"], 0, values["cx"]], [0, values["fy"], values["cy"]], [0, 0, 1]], dtype=np.float64), (width, height)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare RPBG validation montages with the Splatfacto public baseline")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--rpbg-data", required=True)
    parser.add_argument("--rpbg-eval", required=True)
    parser.add_argument("--splat-renders", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    data = Path(args.rpbg_data).resolve()
    rpbg_eval = Path(args.rpbg_eval).resolve()
    splat = Path(args.splat_renders).resolve()
    common_k, full_size = common_intrinsics(data / "camera.xml")
    rpbg_rows, splat_rows = [], []
    frames = []
    for target in manifest.get("target_views", []):
        montage_path = rpbg_eval / f"{target['frame_id']}.jpg"
        if not montage_path.exists():
            continue
        montage = cv2.cvtColor(cv2.imread(str(montage_path)), cv2.COLOR_BGR2RGB)
        height = montage.shape[0] // 3
        prediction = montage[:height]
        width = prediction.shape[1]
        gt = montage[height : 2 * height]
        baseline_path = splat / target.get("image_name", f"{target['frame_id']}.png")
        baseline = cv2.cvtColor(cv2.imread(str(baseline_path)), cv2.COLOR_BGR2RGB)
        intr = target["intrinsics"]
        source_k = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], dtype=np.float64)
        val_k = common_k.copy()
        val_k[0, 2] *= width / full_size[0]
        val_k[1, 2] *= height / full_size[1]
        baseline = cv2.warpPerspective(baseline, val_k @ np.linalg.inv(source_k), (width, height), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        rpbg_metric, splat_metric = image_metrics(gt, prediction), image_metrics(gt, baseline)
        rpbg_rows.append(rpbg_metric)
        splat_rows.append(splat_metric)
        frames.append({"frame_id": target["frame_id"], "rpbg": rpbg_metric, "splatfacto": splat_metric})
    rpbg_metrics, splat_metrics = mean_metrics(rpbg_rows), mean_metrics(splat_rows)
    delta = rpbg_metrics.get("psnr", 0.0) - splat_metrics.get("psnr", 0.0)
    report = {
        "frame_count": len(frames),
        "rpbg": rpbg_metrics,
        "splatfacto": splat_metrics,
        "psnr_delta": delta,
        "gate": "pass" if len(frames) == 50 and delta >= 0.2 else "stop",
        "frames": frames,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("frame_count", "rpbg", "splatfacto", "psnr_delta", "gate")}, indent=2))


if __name__ == "__main__":
    main()
