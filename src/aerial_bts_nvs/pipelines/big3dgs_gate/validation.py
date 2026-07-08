from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ...common.io import read_json, write_json

_COMPARABLE_METRIC_KEYS = {"psnr", "ssim", "lpips_proxy"}


def _image_size(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as image:
            return image.size
    except (OSError, UnidentifiedImageError):
        return None


def _frame_size(item: dict) -> tuple[int, int]:
    intrinsics = item.get("intrinsics", {})
    return int(item.get("width", intrinsics.get("width"))), int(item.get("height", intrinsics.get("height")))


def _is_numeric(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _has_comparable_metric(value: object) -> bool:
    if isinstance(value, dict):
        for key, nested_value in value.items():
            if key in _COMPARABLE_METRIC_KEYS and _is_numeric(nested_value):
                return True
            if _has_comparable_metric(nested_value):
                return True
    if isinstance(value, list):
        return any(_has_comparable_metric(item) for item in value)
    return False


def validate_render_outputs(manifest_path: Path, render_root: Path) -> dict:
    if not manifest_path.exists():
        return {
            "status": "invalid",
            "manifest_path": str(manifest_path),
            "render_root": str(render_root),
            "splits": {},
            "missing_files": [str(manifest_path)],
            "unexpected_files": [],
            "size_errors": [],
        }

    manifest = read_json(manifest_path)
    expected_by_split: dict[str, list[tuple[str, int, int]]] = {"train": [], "heldout": [], "target": []}
    for frame in manifest.get("frames", []):
        split = frame.get("split")
        if split in ("train", "heldout"):
            width, height = _frame_size(frame)
            expected_by_split[split].append((f"{frame['frame_id']}.png", width, height))
    for target in manifest.get("target_views", []):
        width, height = _frame_size(target)
        expected_by_split["target"].append((target.get("image_name", f"{target['frame_id']}.png"), width, height))

    missing_files: list[str] = []
    unexpected_files: list[str] = []
    size_errors: list[dict] = []
    splits: dict[str, dict] = {}

    for split, expected in expected_by_split.items():
        split_root = render_root / split
        actual_names = sorted(path.name for path in split_root.iterdir() if path.is_file()) if split_root.exists() else []
        expected_names = sorted(name for name, _, _ in expected)
        splits[split] = {
            "expected_count": len(expected_names),
            "actual_count": len(actual_names),
            "expected_names": expected_names,
            "actual_names": actual_names,
        }
        expected_name_set = set(expected_names)
        for name in actual_names:
            if name not in expected_name_set:
                unexpected_files.append(f"{split}/{name}")
        for name, width, height in expected:
            rel = f"{split}/{name}"
            path = split_root / name
            if not path.exists():
                missing_files.append(rel)
                continue
            actual_size = _image_size(path)
            if actual_size != (width, height):
                size_errors.append(
                    {
                        "path": rel,
                        "expected": [width, height],
                        "actual": list(actual_size) if actual_size is not None else None,
                    }
                )

    status = "ready" if not missing_files and not unexpected_files and not size_errors else "invalid"
    return {
        "status": status,
        "manifest_path": str(manifest_path),
        "render_root": str(render_root),
        "splits": splits,
        "missing_files": missing_files,
        "unexpected_files": unexpected_files,
        "size_errors": size_errors,
    }


def validate_run_artifacts(run_root: Path) -> dict:
    train_root = run_root / "02_train_splatfacto"
    train_command_path = train_root / "train_command.sh"
    metrics_path = run_root / "03_render_eval/validation/render_metrics.json"
    config_matches = sorted(train_root.rglob("config.yml"))
    checkpoint_matches = sorted(train_root.rglob("nerfstudio_models/*.ckpt"))
    config_path = config_matches[-1] if config_matches else None
    checkpoint_path = checkpoint_matches[-1] if checkpoint_matches else None

    checks = {
        "has_train_command": train_command_path.exists(),
        "has_config": bool(config_matches),
        "has_checkpoint": bool(checkpoint_matches),
        "has_metrics": metrics_path.exists(),
    }
    missing = []
    invalid_reasons = []
    if not checks["has_train_command"]:
        missing.append("02_train_splatfacto/train_command.sh")
    else:
        train_command = train_command_path.read_text(encoding="utf-8").strip()
        if not train_command:
            invalid_reasons.append("train command is empty")
        elif "ns-train" not in train_command and "splatfacto" not in train_command:
            invalid_reasons.append("train command must contain ns-train or splatfacto")
    if not checks["has_config"]:
        missing.append("02_train_splatfacto/**/config.yml")
    elif config_path is not None and config_path.stat().st_size == 0:
        invalid_reasons.append(f"config is empty: {config_path}")
    if not checks["has_checkpoint"]:
        missing.append("02_train_splatfacto/**/nerfstudio_models/*.ckpt")
    elif checkpoint_path is not None and checkpoint_path.stat().st_size == 0:
        invalid_reasons.append(f"checkpoint is empty: {checkpoint_path}")
    if not checks["has_metrics"]:
        missing.append("03_render_eval/validation/render_metrics.json")
    elif metrics_path.stat().st_size == 0:
        invalid_reasons.append("metrics JSON is empty")
    else:
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            invalid_reasons.append(f"metrics JSON is invalid: {error.msg}")
        else:
            if not isinstance(metrics, dict):
                invalid_reasons.append("metrics JSON must be an object")
            elif not metrics:
                invalid_reasons.append("metrics JSON is empty")
            elif not _has_comparable_metric(metrics):
                invalid_reasons.append("metrics JSON has no comparable psnr, ssim, or lpips_proxy values")

    return {
        "status": "ready" if not missing and not invalid_reasons else "invalid",
        "run_root": str(run_root),
        **checks,
        "train_command_path": str(train_command_path) if checks["has_train_command"] else None,
        "config_path": str(config_path) if config_path is not None else None,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "metrics_path": str(metrics_path) if checks["has_metrics"] else None,
        "missing": missing,
        "invalid_reasons": invalid_reasons,
    }


def write_gate_report(report_path: Path, payload: dict) -> None:
    write_json(report_path, payload)
