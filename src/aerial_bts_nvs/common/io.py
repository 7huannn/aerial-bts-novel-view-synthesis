from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def read_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def write_rgb(path: Path, image: np.ndarray) -> None:
    output = Image.fromarray(image)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        output.save(path, quality=100, subsampling=0)
    else:
        output.save(path)


def relpath(path: Path, start: Path) -> str:
    return os.path.relpath(path, start)


def resolve_from_manifest(scene_dir: Path, value: str) -> Path:
    return (scene_dir / value).resolve()


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        if colors is None:
            header = [
                "ply",
                "format ascii 1.0",
                f"element vertex {len(points)}",
                "property float x",
                "property float y",
                "property float z",
                "end_header",
            ]
            handle.write("\n".join(header) + "\n")
            for point in points:
                handle.write(f"{point[0]} {point[1]} {point[2]}\n")
            return
        header = [
            "ply",
            "format ascii 1.0",
            f"element vertex {len(points)}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header",
        ]
        handle.write("\n".join(header) + "\n")
        for point, color in zip(points, colors, strict=False):
            handle.write(f"{point[0]} {point[1]} {point[2]} {int(color[0])} {int(color[1])} {int(color[2])}\n")


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    end_header = lines.index("end_header")
    rows = [line.split() for line in lines[end_header + 1 :] if line.strip()]
    points = np.asarray([[float(row[0]), float(row[1]), float(row[2])] for row in rows], dtype=np.float32)
    if len(rows[0]) >= 6:
        colors = np.asarray([[int(row[3]), int(row[4]), int(row[5])] for row in rows], dtype=np.uint8)
    else:
        colors = np.full((len(points), 3), 200, dtype=np.uint8)
    return points, colors
