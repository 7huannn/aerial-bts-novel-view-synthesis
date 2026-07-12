from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import eval_fregs_gate as common
from eval_sadgs_gate import HARD_FRAMES, hard_roi_psnr, lpips_metrics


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
    parser = argparse.ArgumentParser(description="Evaluate the frozen EXP-024 HiDeGS gate")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--renders", required=True, type=Path)
    parser.add_argument("--baseline-renders", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = common.evaluate(args.manifest.resolve(), args.renders.resolve(), baseline["bts_proxy_rois"])
    lpips = lpips_metrics(args.manifest.resolve(), args.baseline_renders.resolve(), args.renders.resolve())
    candidate.update(
        experiment_id="EXP-024",
        baseline={key: baseline[key] for key in ("full", "focus", "bts_proxy", "hashes", "frames")},
        lpips=lpips,
        hard_frames=sorted(HARD_FRAMES),
    )
    candidate["gate"] = gate(candidate, baseline, lpips)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: candidate[key] for key in ("full", "focus", "bts_proxy", "lpips", "gate")}, indent=2))


if __name__ == "__main__":
    main()
