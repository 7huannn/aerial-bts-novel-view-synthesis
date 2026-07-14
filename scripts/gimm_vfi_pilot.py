#!/usr/bin/env python3
from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path


FRAME_RE = re.compile(r"DJI_(\d{14})_(\d{4})_V")


def frame_key(frame_id: str) -> tuple[datetime, int]:
    match = FRAME_RE.search(frame_id)
    if not match:
        raise ValueError(f"cannot parse DJI timestamp/index: {frame_id}")
    return datetime.strptime(match.group(1), "%Y%m%d%H%M%S"), int(match.group(2))


def build_plan(manifest: dict) -> dict:
    sources = sorted(manifest["frames"], key=lambda frame: frame_key(frame["frame_id"]))
    source_keys = [frame_key(frame["frame_id"]) for frame in sources]
    rows = []
    for target in manifest["target_views"]:
        target_time, target_index = frame_key(target["frame_id"])
        target_key = (target_time, target_index)
        position = bisect.bisect_left(source_keys, target_key)
        before = sources[position - 1] if position else None
        after = sources[position] if position < len(sources) else None
        row = {"frame_id": target["frame_id"], "image_name": target["image_name"], "bracketed": False}
        if before is not None and after is not None:
            before_time, before_index = frame_key(before["frame_id"])
            after_time, after_index = frame_key(after["frame_id"])
            span = (after_time - before_time).total_seconds()
            if (before_time, before_index) < target_key < (after_time, after_index) and span > 0:
                alpha = (target_time - before_time).total_seconds() / span
                monotonic = before_index < target_index < after_index
                row.update(
                    bracketed=True,
                    before={"frame_id": before["frame_id"], "image_path": before["image_path"]},
                    after={"frame_id": after["frame_id"], "image_path": after["image_path"]},
                    alpha=alpha,
                    span_seconds=span,
                    monotonic=monotonic,
                    close=monotonic and span <= 6.0,
                )
        rows.append(row)
    return {
        "scene_id": manifest["scene_id"],
        "target_count": len(rows),
        "bracketed_count": sum(row["bracketed"] for row in rows),
        "close_count": sum(row.get("close", False) for row in rows),
        "targets": rows,
    }


class InputPadder:
    def __init__(self, dims, divisor: int = 32):
        height, width = dims[-2:]
        pad_height = (((height // divisor) + 1) * divisor - height) % divisor
        pad_width = (((width // divisor) + 1) * divisor - width) % divisor
        self.padding = [
            pad_width // 2,
            pad_width - pad_width // 2,
            pad_height // 2,
            pad_height - pad_height // 2,
        ]

    def pad(self, torch, *inputs):
        return [torch.nn.functional.pad(item, self.padding, mode="replicate") for item in inputs]

    def unpad(self, tensor):
        height, width = tensor.shape[-2:]
        left, right, top, bottom = self.padding
        return tensor[..., top : height - bottom, left : width - right]


def load_image(torch, image_module, path: Path):
    import numpy as np

    image = np.asarray(image_module.open(path).convert("RGB")).copy()
    return torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)


def render(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("GIMM-VFI requires a CUDA GPU")
    gimm_root = args.gimm_root.resolve()
    sys.path.insert(0, str(gimm_root / "src"))
    previous_cwd = Path.cwd()
    os.chdir(gimm_root)
    try:
        from models import create_model
        from utils.config import augment_defaults, load_config

        config = augment_defaults(load_config(gimm_root / "configs/gimmvfi/gimmvfi_f_arb.yaml"))
        model, _ = create_model(config.arch)
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model = model.cuda().eval()

        manifest = json.loads(args.manifest.read_text())
        plan = json.loads(args.plan.read_text())
        rows = {row["frame_id"]: row for row in plan["targets"]}
        frames = {frame["frame_id"]: frame for frame in manifest["frames"]}
        args.output.mkdir(parents=True, exist_ok=False)
        torch.cuda.reset_peak_memory_stats()
        rendered = 0
        for index, target in enumerate(manifest["target_views"], start=1):
            row = rows[target["frame_id"]]
            if not row["bracketed"]:
                continue
            before = frames[row["before"]["frame_id"]]
            after = frames[row["after"]["frame_id"]]
            image0 = load_image(torch, Image, (args.manifest.parent / before["image_path"]).resolve())
            image1 = load_image(torch, Image, (args.manifest.parent / after["image_path"]).resolve())
            padder = InputPadder(image0.shape)
            image0, image1 = padder.pad(torch, image0, image1)
            inputs = torch.cat((image0.unsqueeze(2), image1.unsqueeze(2)), dim=2).cuda(non_blocking=True)
            alpha = float(row["alpha"])
            with torch.no_grad():
                coordinates = model.sample_coord_input(
                    inputs.shape[0],
                    inputs.shape[-2:],
                    [alpha],
                    device=inputs.device,
                    upsample_ratio=args.ds_factor,
                )
                timestep = alpha * torch.ones(inputs.shape[0], device=inputs.device)
                output = model(inputs, [(coordinates, None)], t=[timestep], ds_factor=args.ds_factor)
                prediction = padder.unpad(output["imgt_pred"][0])
            array = prediction[0].clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
            Image.fromarray(np.asarray(array)).save(args.output / f"{target['frame_id']}.png")
            rendered += 1
            print(f"Rendered {index}/{len(manifest['target_views'])}: {target['frame_id']}", flush=True)
        metadata = {
            "checkpoint": str(args.checkpoint.resolve()),
            "ds_factor": args.ds_factor,
            "rendered": rendered,
            "peak_vram_mib": torch.cuda.max_memory_allocated() / 1024**2,
        }
        (args.output / "render_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    finally:
        os.chdir(previous_cwd)


def score(metrics: dict[str, float]) -> float:
    return 100.0 * (
        0.4 * (1.0 - metrics["lpips"])
        + 0.3 * metrics["ssim"]
        + 0.3 * min(max(metrics["psnr"] / 50.0, 0.0), 1.0)
    )


def evaluate_images(manifest_path: Path, render_root: Path, lpips_model) -> dict:
    import cv2
    import numpy as np

    from aerial_bts_nvs.common.metrics import compute_lpips_value
    from aerial_bts_nvs.common.metrics_v2 import image_metrics

    manifest = json.loads(manifest_path.read_text())
    rows = {}
    for target in manifest["target_views"]:
        reference_path = (manifest_path.parent / target["gt_image"]).resolve()
        candidate_path = render_root / f"{target['frame_id']}.png"
        if not candidate_path.exists():
            direct = render_root / target["image_name"]
            candidate_path = direct if direct.exists() else candidate_path
        reference = cv2.cvtColor(cv2.imread(str(reference_path)), cv2.COLOR_BGR2RGB)
        candidate_bgr = cv2.imread(str(candidate_path))
        if candidate_bgr is None:
            raise FileNotFoundError(candidate_path)
        candidate = cv2.cvtColor(candidate_bgr, cv2.COLOR_BGR2RGB)
        values = image_metrics(reference, candidate)
        values["lpips"] = compute_lpips_value(lpips_model, reference, candidate)
        values["score"] = score(values)
        rows[target["frame_id"]] = {"metrics": values, "path": str(candidate_path)}
    aggregate = {
        key: float(np.mean([row["metrics"][key] for row in rows.values()]))
        for key in ("psnr", "ssim", "mae", "lpips")
    }
    aggregate["score"] = score(aggregate)
    return {"aggregate": aggregate, "frames": rows}


def evaluate(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    from aerial_bts_nvs.common.metrics import try_create_lpips

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = try_create_lpips(device)
    if lpips_model is None:
        raise RuntimeError("LPIPS AlexNet v0.1 is required")
    manifest = json.loads(args.manifest.read_text())
    plan = json.loads(args.plan.read_text())
    plan_rows = {row["frame_id"]: row for row in plan["targets"]}
    baseline = evaluate_images(args.manifest, args.baseline_renders, lpips_model)
    candidates = {
        "distortion": evaluate_images(args.manifest, args.distortion_renders, lpips_model),
        "lpips": evaluate_images(args.manifest, args.lpips_renders, lpips_model),
    }
    policies = []
    for checkpoint_name, candidate in candidates.items():
        for policy_name in ("all_bracketed", "close_only"):
            selected = {}
            for target in manifest["target_views"]:
                frame_id = target["frame_id"]
                eligible = plan_rows[frame_id]["bracketed"]
                if policy_name == "close_only":
                    eligible = plan_rows[frame_id].get("close", False)
                selected[frame_id] = candidate["frames"][frame_id] if eligible else baseline["frames"][frame_id]
            aggregate = {
                key: float(np.mean([row["metrics"][key] for row in selected.values()]))
                for key in ("psnr", "ssim", "mae", "lpips")
            }
            aggregate["score"] = score(aggregate)
            wins = sum(
                row["metrics"]["score"] > baseline["frames"][frame_id]["metrics"]["score"]
                for frame_id, row in selected.items()
            )
            checks = {
                "score_at_least_78": aggregate["score"] >= 78.0,
                "psnr_at_least_27": aggregate["psnr"] >= 27.0,
                "ssim_at_least_080": aggregate["ssim"] >= 0.80,
                "lpips_at_most_012": aggregate["lpips"] <= 0.12,
                "all_components_improve": (
                    aggregate["psnr"] > baseline["aggregate"]["psnr"]
                    and aggregate["ssim"] > baseline["aggregate"]["ssim"]
                    and aggregate["lpips"] < baseline["aggregate"]["lpips"]
                ),
                "at_least_35_frame_wins": wins >= 35,
            }
            policies.append(
                {
                    "name": f"{checkpoint_name}-{policy_name}",
                    "checkpoint": checkpoint_name,
                    "policy": policy_name,
                    "candidate_frame_count": sum(
                        plan_rows[frame_id]["bracketed"]
                        if policy_name == "all_bracketed"
                        else plan_rows[frame_id].get("close", False)
                        for frame_id in selected
                    ),
                    "metrics": aggregate,
                    "frame_wins": wins,
                    "checks": checks,
                    "status": "metrics_pass_pending_native_review" if all(checks.values()) else "failed",
                    "private_80_readiness": aggregate["score"] >= 82.0 and all(checks.values()),
                    "selected_paths": {frame_id: row["path"] for frame_id, row in selected.items()},
                }
            )
    passing = [item for item in policies if item["status"] == "metrics_pass_pending_native_review"]
    best = max(passing or policies, key=lambda item: item["metrics"]["score"])
    args.selected_output.mkdir(parents=True, exist_ok=False)
    for frame_id, source in best["selected_paths"].items():
        source_path = Path(source)
        shutil.copy2(source_path, args.selected_output / source_path.name)
    for policy in policies:
        policy.pop("selected_paths")
    result = {
        "experiment_id": "EXP-028",
        "metric": "LPIPS AlexNet v0.1; project windowed SSIM; PSNR_max=50",
        "target_count": plan["target_count"],
        "bracketed_count": plan["bracketed_count"],
        "close_count": plan["close_count"],
        "baseline": baseline["aggregate"],
        "policies": policies,
        "best_policy": best["name"],
        "best_status": best["status"],
        "selected_output": str(args.selected_output),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-028 GIMM-VFI exact-target pilot")
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser("plan")
    plan_parser.add_argument("--manifest", required=True, type=Path)
    plan_parser.add_argument("--output", required=True, type=Path)

    render_parser = subparsers.add_parser("render")
    render_parser.add_argument("--manifest", required=True, type=Path)
    render_parser.add_argument("--plan", required=True, type=Path)
    render_parser.add_argument("--gimm-root", required=True, type=Path)
    render_parser.add_argument("--checkpoint", required=True, type=Path)
    render_parser.add_argument("--output", required=True, type=Path)
    render_parser.add_argument("--ds-factor", type=float, default=0.5)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--manifest", required=True, type=Path)
    evaluate_parser.add_argument("--plan", required=True, type=Path)
    evaluate_parser.add_argument("--baseline-renders", required=True, type=Path)
    evaluate_parser.add_argument("--distortion-renders", required=True, type=Path)
    evaluate_parser.add_argument("--lpips-renders", required=True, type=Path)
    evaluate_parser.add_argument("--selected-output", required=True, type=Path)
    evaluate_parser.add_argument("--output", required=True, type=Path)

    args = parser.parse_args()
    if args.command == "plan":
        result = build_plan(json.loads(args.manifest.read_text()))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({key: result[key] for key in ("target_count", "bracketed_count", "close_count")}, indent=2))
    elif args.command == "render":
        render(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
