from __future__ import annotations

from pathlib import Path


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}


def format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    units = ["B", "KB", "MB", "GB", "TB"]
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def collect_image_files(roots: list[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        files.extend(
            path
            for path in sorted(root.rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    return files


def summarize_cleanup_target(label: str, reason: str, roots: list[Path]) -> dict:
    files = collect_image_files(roots)
    total_bytes = sum(path.stat().st_size for path in files)
    return {
        "label": label,
        "reason": reason,
        "roots": [str(path) for path in roots],
        "estimated_file_count": len(files),
        "estimated_bytes": total_bytes,
        "estimated_bytes_human": format_bytes(total_bytes),
        "sample_files": [str(path) for path in files[:10]],
    }


def apply_cleanup_targets(targets: list[dict]) -> dict:
    deleted_files = 0
    deleted_bytes = 0
    for target in targets:
        roots = [Path(path) for path in target["roots"]]
        files = collect_image_files(roots)
        for path in files:
            deleted_bytes += path.stat().st_size
            path.unlink()
            deleted_files += 1
        for root in roots:
            prune_empty_directories(root)
    return {
        "deleted_file_count": deleted_files,
        "deleted_bytes": deleted_bytes,
        "deleted_bytes_human": format_bytes(deleted_bytes),
    }


def prune_empty_directories(root: Path) -> None:
    if not root.exists() or not root.is_dir():
        return
    for path in sorted((item for item in root.rglob("*") if item.is_dir()), reverse=True):
        try:
            path.rmdir()
        except OSError:
            continue
    try:
        root.rmdir()
    except OSError:
        pass
