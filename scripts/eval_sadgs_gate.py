from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import eval_fregs_gate as common
from aerial_bts_nvs.common.metrics import compute_lpips_value, try_create_lpips


HARD_FRAMES = {
    "DJI_20241227155431_0059_V",
    "DJI_20241227155432_0060_V",
    "DJI_20241227155433_0061_V",
}


def hard_roi_psnr(result: dict) -> float:
    values = [
        row["bts_proxy"]["psnr"]
        for row in result["frames"]
        if row["frame_id"] in HARD_FRAMES
    ]
    if len(values) != len(HARD_FRAMES):
        raise RuntimeError("hard-frame BTS metrics are incomplete")
    return float(np.mean(values))


def lpips_metrics(manifest_path: Path, baseline_renders: Path, candidate_renders: Path) -> dict:
    import torch

    model = try_create_lpips(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    if model is None:
        raise RuntimeError("LPIPS is required for EXP-022")
    manifest = json.loads(manifest_path.read_text())
    baseline_values, candidate_values = [], []
    for target in manifest["target_views"]:
        gt = common.read_rgb((manifest_path.parent / target["gt_image"]).resolve())
        baseline = common.read_rgb(common.render_path(baseline_renders, target))
        candidate = common.read_rgb(common.render_path(candidate_renders, target))
        baseline_values.append(compute_lpips_value(model, gt, baseline))
        candidate_values.append(compute_lpips_value(model, gt, candidate))
    return {
        "metric": "LPIPS AlexNet v0.1",
        "baseline": float(np.mean(baseline_values)),
        "candidate": float(np.mean(candidate_values)),
        "candidate_minus_baseline": float(np.mean(candidate_values) - np.mean(baseline_values)),
        "candidate_frame_wins": sum(c < b for b, c in zip(baseline_values, candidate_values)),
    }


def gate(candidate: dict, baseline: dict, lpips: dict) -> dict:
    hard_delta = hard_roi_psnr(candidate) - hard_roi_psnr(baseline)
    delta = {
        "full_psnr": candidate["full"]["psnr"] - baseline["full"]["psnr"],
        "full_ssim": candidate["full"]["ssim"] - baseline["full"]["ssim"],
        "full_mae": candidate["full"]["mae"] - baseline["full"]["mae"],
        "focus_ratio_multiplier": candidate["focus"]["mean_laplacian_variance_ratio"]
        / baseline["focus"]["mean_laplacian_variance_ratio"],
        "bts_proxy_psnr": candidate["bts_proxy"]["psnr"] - baseline["bts_proxy"]["psnr"],
        "hard_cluster_roi_psnr": hard_delta,
        "lpips": lpips["candidate_minus_baseline"],
    }
    checks = {
        "full_psnr": delta["full_psnr"] >= 0.20,
        "full_ssim": candidate["full"]["ssim"] >= 0.653964,
        "full_mae": candidate["full"]["mae"] <= 0.053453,
        "focus": delta["focus_ratio_multiplier"] >= 1.10,
        "bts_proxy": delta["bts_proxy_psnr"] >= 0.30,
        "hard_cluster": hard_delta >= 0.50,
        "lpips": lpips["candidate"] <= 0.1701200568675995,
    }
    return {"status": "metrics_pass" if all(checks.values()) else "failed", "checks": checks, "delta": delta}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the frozen EXP-022 SAD-GS gate")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--renders", required=True, type=Path)
    parser.add_argument("--baseline-renders", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text())
    candidate = common.evaluate(args.manifest.resolve(), args.renders.resolve(), baseline["bts_proxy_rois"])
    lpips = lpips_metrics(args.manifest.resolve(), args.baseline_renders.resolve(), args.renders.resolve())
    candidate.update(
        experiment_id="EXP-022",
        baseline={key: baseline[key] for key in ("full", "focus", "bts_proxy", "hashes", "frames")},
        lpips=lpips,
    )
    candidate["gate"] = gate(candidate, baseline, lpips)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(candidate, indent=2) + "\n")
    print(json.dumps({key: candidate[key] for key in ("full", "focus", "bts_proxy", "lpips", "gate")}, indent=2))


if __name__ == "__main__":
    main()
