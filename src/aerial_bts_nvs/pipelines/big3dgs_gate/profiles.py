from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REQUIRED_METRICS = ("psnr", "ssim", "lpips_proxy")


@dataclass(frozen=True)
class GateProfile:
    profile_name: str
    train_profile: str
    hardware_profile: str
    output_tag: str
    max_num_iterations: int
    max_jobs: int | None
    extra_train_args: list[str]
    use_masks: bool


@dataclass(frozen=True)
class GateDecision:
    passed: bool
    reason: str
    deltas: dict[str, float]


def profile_discovery_command(ns_train: Path) -> list[str]:
    return [str(ns_train), "splatfacto", "--help"]


def build_gate_profile(profile_name: str, max_num_iterations: int, output_tag: str) -> GateProfile:
    if max_num_iterations < 1:
        raise ValueError("--max-num-iterations must be positive")
    if profile_name == "local-4060-big-smoke":
        return GateProfile(
            profile_name=profile_name,
            train_profile="local-4060-big-smoke",
            hardware_profile="4060-laptop",
            output_tag=output_tag,
            max_num_iterations=max_num_iterations,
            max_jobs=1,
            extra_train_args=[
                "--pipeline.model.rasterize-mode",
                "antialiased",
                "--pipeline.model.num-downscales",
                "1",
                "--pipeline.model.resolution-schedule",
                "500",
                "--pipeline.model.stop-screen-size-at",
                str(max_num_iterations),
                "--pipeline.model.stop-split-at",
                str(max_num_iterations),
                "--pipeline.model.sh-degree",
                "3",
            ],
            use_masks=True,
        )
    if profile_name == "a5000-big":
        return GateProfile(
            profile_name=profile_name,
            train_profile="a5000-big",
            hardware_profile="a5000-24gb",
            output_tag=output_tag,
            max_num_iterations=max_num_iterations,
            max_jobs=4,
            extra_train_args=[
                "--pipeline.model.rasterize-mode",
                "antialiased",
                "--pipeline.model.num-downscales",
                "0",
                "--pipeline.model.resolution-schedule",
                "250",
                "--pipeline.model.stop-screen-size-at",
                str(max_num_iterations),
                "--pipeline.model.stop-split-at",
                str(max_num_iterations),
                "--pipeline.model.sh-degree",
                "3",
            ],
            use_masks=True,
        )
    raise ValueError(f"Unknown big3dgs gate profile: {profile_name}")


def passes_metric_gate(
    control: dict,
    candidate: dict,
    *,
    psnr_win: float = 0.20,
    ssim_win: float = 0.0030,
    lpips_worse_limit: float = 0.0010,
) -> GateDecision:
    deltas = {
        "psnr": float(candidate.get("psnr", 0.0)) - float(control.get("psnr", 0.0)),
        "ssim": float(candidate.get("ssim", 0.0)) - float(control.get("ssim", 0.0)),
        "lpips_proxy": float(candidate.get("lpips_proxy", 1.0)) - float(control.get("lpips_proxy", 1.0)),
    }
    if any(metric not in control or metric not in candidate for metric in REQUIRED_METRICS):
        return GateDecision(False, "missing_metric", deltas)
    if deltas["lpips_proxy"] > lpips_worse_limit:
        return GateDecision(False, "lpips_proxy_regression", deltas)
    if deltas["psnr"] >= psnr_win or deltas["ssim"] >= ssim_win:
        return GateDecision(True, "metric_win", deltas)
    return GateDecision(False, "no_clear_win", deltas)
