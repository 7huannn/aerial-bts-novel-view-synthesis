from __future__ import annotations

from typing import Any


FULL_FRAME_PSNR_WIN = 0.10
FULL_FRAME_SSIM_WIN = 0.0020
LPIPS_WORSE_LIMIT = 0.0010
ROI_PSNR_WIN = 0.20
ROI_SSIM_WIN = 0.0030
SAFE_FULL_FRAME_PSNR_DROP = -0.10
SAFE_FULL_FRAME_SSIM_DROP = -0.0020
MIN_COVERAGE_RATIO = 0.50


def metric_deltas(base_summary: dict[str, Any], candidate_summary: dict[str, Any]) -> dict[str, float]:
    return {
        "full_frame_psnr": candidate_summary["full_frame"]["psnr"] - base_summary["full_frame"]["psnr"],
        "full_frame_ssim": candidate_summary["full_frame"]["ssim"] - base_summary["full_frame"]["ssim"],
        "full_frame_lpips_proxy": candidate_summary["full_frame"]["lpips_proxy"] - base_summary["full_frame"]["lpips_proxy"],
        "roi_psnr": candidate_summary["roi"]["psnr"] - base_summary["roi"]["psnr"],
        "roi_ssim": candidate_summary["roi"]["ssim"] - base_summary["roi"]["ssim"],
        "roi_lpips_proxy": candidate_summary["roi"]["lpips_proxy"] - base_summary["roi"]["lpips_proxy"],
    }


def evaluate_candidate_decision(base_summary: dict[str, Any], candidate_summary: dict[str, Any], class_frame_count: int) -> dict[str, Any]:
    coverage_ratio = candidate_summary["frame_count"] / max(class_frame_count, 1)
    deltas = metric_deltas(base_summary, candidate_summary)
    if coverage_ratio < MIN_COVERAGE_RATIO:
        return {"status": "reject", "reason": f"coverage too low: {coverage_ratio:.2f}", "deltas": deltas}

    full_frame_clear_win = (
        deltas["full_frame_psnr"] >= FULL_FRAME_PSNR_WIN
        or deltas["full_frame_ssim"] >= FULL_FRAME_SSIM_WIN
    ) and deltas["full_frame_lpips_proxy"] <= LPIPS_WORSE_LIMIT
    if full_frame_clear_win:
        return {"status": "promote", "reason": "full-frame clear win", "deltas": deltas}

    roi_clear_win = (
        deltas["roi_psnr"] >= ROI_PSNR_WIN or deltas["roi_ssim"] >= ROI_SSIM_WIN
    )
    safe_full_frame = (
        deltas["full_frame_psnr"] >= SAFE_FULL_FRAME_PSNR_DROP
        and deltas["full_frame_ssim"] >= SAFE_FULL_FRAME_SSIM_DROP
        and deltas["full_frame_lpips_proxy"] <= LPIPS_WORSE_LIMIT
    )
    if roi_clear_win and safe_full_frame:
        return {"status": "promote", "reason": "ROI win with safe full-frame loss", "deltas": deltas}

    if roi_clear_win and not safe_full_frame:
        return {"status": "reject", "reason": "ROI win but unsafe full-frame regression", "deltas": deltas}

    return {"status": "reject", "reason": "no clear win", "deltas": deltas}


def choose_class_method(class_name: str, class_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    base_summary = class_metrics["base"]
    class_frame_count = base_summary["frame_count"]
    selected_method = "base"
    selected_reason = "keep base"
    methods: dict[str, dict[str, Any]] = {
        "base": {"status": "baseline", "reason": "reference", "frame_count": base_summary["frame_count"]}
    }
    best_key = (-1.0, -1.0)
    for method_name, candidate_summary in class_metrics.items():
        if method_name == "base":
            continue
        decision = evaluate_candidate_decision(base_summary, candidate_summary, class_frame_count)
        methods[method_name] = decision | {"frame_count": candidate_summary["frame_count"]}
        if decision["status"] != "promote":
            continue
        deltas = decision["deltas"]
        rank_key = (deltas["full_frame_psnr"], deltas["roi_psnr"])
        if rank_key > best_key:
            best_key = rank_key
            selected_method = method_name
            selected_reason = decision["reason"]
    return {
        "target_class": class_name,
        "selected_method": selected_method,
        "reason": selected_reason,
        "frame_count": class_frame_count,
        "methods": methods,
    }


def build_decision_table(scene_id: str, per_class_metrics: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    classes = {class_name: choose_class_method(class_name, class_metrics) for class_name, class_metrics in sorted(per_class_metrics.items())}
    return {
        "scene_id": scene_id,
        "classes": classes,
    }
