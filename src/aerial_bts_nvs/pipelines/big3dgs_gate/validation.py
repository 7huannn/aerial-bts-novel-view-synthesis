from __future__ import annotations

from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ...common.io import read_json, write_json


def _image_size(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as image:
            return image.size
    except (OSError, UnidentifiedImageError):
        return None


def _frame_size(item: dict) -> tuple[int, int]:
    intrinsics = item.get("intrinsics", {})
    return int(item.get("width", intrinsics.get("width"))), int(item.get("height", intrinsics.get("height")))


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
            expected_by_split[split].append((frame.get("image_name", f"{frame['frame_id']}.png"), width, height))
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

    checks = {
        "has_train_command": train_command_path.exists(),
        "has_config": bool(config_matches),
        "has_checkpoint": bool(checkpoint_matches),
        "has_metrics": metrics_path.exists(),
    }
    missing = []
    if not checks["has_train_command"]:
        missing.append("02_train_splatfacto/train_command.sh")
    if not checks["has_config"]:
        missing.append("02_train_splatfacto/**/config.yml")
    if not checks["has_checkpoint"]:
        missing.append("02_train_splatfacto/**/nerfstudio_models/*.ckpt")
    if not checks["has_metrics"]:
        missing.append("03_render_eval/validation/render_metrics.json")

    return {
        "status": "ready" if not missing else "invalid",
        "run_root": str(run_root),
        **checks,
        "train_command_path": str(train_command_path) if checks["has_train_command"] else None,
        "config_path": str(config_matches[-1]) if config_matches else None,
        "checkpoint_path": str(checkpoint_matches[-1]) if checkpoint_matches else None,
        "metrics_path": str(metrics_path) if checks["has_metrics"] else None,
        "missing": missing,
    }


def write_gate_report(report_path: Path, payload: dict) -> None:
    write_json(report_path, payload)
