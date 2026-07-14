"""Evaluate the frozen public EXP-029 gate, including true LPIPS and score."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import eval_fregs_gate as common
from aerial_bts_nvs.common.metrics import compute_lpips_value, try_create_lpips


BASELINE_LPIPS = 0.173229
HARD_FRAMES = {"DJI_20241227155431_0059_V", "DJI_20241227155432_0060_V", "DJI_20241227155433_0061_V"}


def score(full, lpips):
    return 100.0 * (0.4 * (1.0 - lpips) + 0.3 * full["ssim"] + 0.3 * full["psnr"] / 50.0)


def lpips_metrics(manifest_path, baseline_renders, candidate_renders):
    import torch

    model = try_create_lpips(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    if model is None:
        raise RuntimeError("LPIPS is required for EXP-029")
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
        "candidate_frame_wins": int(sum(c < b for b, c in zip(baseline_values, candidate_values))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--renders", required=True, type=Path)
    parser.add_argument("--baseline-renders", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text())
    candidate = common.evaluate(args.manifest.resolve(), args.renders.resolve(), baseline["bts_proxy_rois"])
    lpips = lpips_metrics(args.manifest.resolve(), args.baseline_renders.resolve(), args.renders.resolve())
    baseline_score = score(baseline["full"], BASELINE_LPIPS)
    candidate_score = score(candidate["full"], lpips["candidate"])
    delta = {
        "score": candidate_score - baseline_score,
        "full_psnr": candidate["full"]["psnr"] - baseline["full"]["psnr"],
        "full_ssim": candidate["full"]["ssim"] - baseline["full"]["ssim"],
        "lpips": lpips["candidate"] - BASELINE_LPIPS,
        "bts_proxy_psnr": candidate["bts_proxy"]["psnr"] - baseline["bts_proxy"]["psnr"],
        "focus_ratio_multiplier": candidate["focus"]["mean_laplacian_variance_ratio"] / baseline["focus"]["mean_laplacian_variance_ratio"],
    }
    checks = {
        "score": candidate_score >= 78.0,
        "psnr": candidate["full"]["psnr"] >= 27.0,
        "ssim": candidate["full"]["ssim"] >= 0.8,
        "lpips": lpips["candidate"] <= 0.12,
        "all_components_improve": delta["full_psnr"] > 0 and delta["full_ssim"] > 0 and delta["lpips"] < 0,
        "frame_wins": lpips["candidate_frame_wins"] >= 35,
        "bts_proxy": delta["bts_proxy_psnr"] >= 0.30,
        "focus": delta["focus_ratio_multiplier"] >= 1.10,
    }
    result = {
        "experiment_id": "EXP-029",
        "baseline_score": baseline_score,
        "candidate_score": candidate_score,
        "baseline": {key: baseline[key] for key in ("full", "focus", "bts_proxy", "hashes")},
        "candidate": candidate,
        "lpips": lpips,
        "delta": delta,
        "hard_frame_ids": sorted(HARD_FRAMES),
        "gate": {"status": "metrics_pass" if all(checks.values()) else "failed", "checks": checks},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"score": candidate_score, "full": candidate["full"], "lpips": lpips, "delta": delta, "gate": result["gate"]}, indent=2))


if __name__ == "__main__":
    main()

