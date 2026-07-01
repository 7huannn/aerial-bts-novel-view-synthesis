from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .pipeline import (
    compare_images,
    load_colmap_context,
    projection_matrix,
    read_image,
    read_json,
    read_mask,
    relpath,
    resolve_from_manifest,
    write_json,
    write_text,
)


def run_phase1_real(
    project_root: Path,
    scene_id: str | None,
    ns_python: Path,
    max_num_iterations: int,
    output_tag: str,
    skip_train: bool,
) -> None:
    processed_root = project_root / "data" / "processed"
    scenes = [processed_root / scene_id] if scene_id else sorted(path for path in processed_root.iterdir() if path.is_dir())
    if not scenes:
        raise RuntimeError("No processed scenes found. Run phase1 scaffold first.")
    if not ns_python.exists():
        raise FileNotFoundError(f"Nerfstudio python not found: {ns_python}")
    ns_train = ns_python.parent / "ns-train"
    if not ns_train.exists():
        raise FileNotFoundError(f"ns-train not found next to {ns_python}")
    runtime_env = build_nerfstudio_env(ns_python, project_root)

    for scene_dir in scenes:
        manifest_path = scene_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")
        manifest = read_json(manifest_path)
        if "stage_d" not in manifest.get("artifacts", {}):
            raise RuntimeError(f"Scene {manifest['scene_id']} missing Stage D sparse prior. Run phase1 first.")

        exp_root = project_root / "experiments" / manifest["scene_id"] / output_tag
        exp_root.mkdir(parents=True, exist_ok=True)
        export_root = exp_root / "export" / "colmap_train"
        train_output_root = exp_root / "train_outputs"
        render_root = exp_root / "renders"
        validation_root = exp_root / "validation"
        export_info = export_scene_for_splatfacto(manifest_path, export_root)
        write_json(exp_root / "export_info.json", export_info)
        training_command = build_ns_train_command(
            ns_train=ns_train,
            export_root=export_root,
            train_output_root=train_output_root,
            scene_id=manifest["scene_id"],
            max_num_iterations=max_num_iterations,
        )
        train_script = "\n".join(
            [
                "#!/usr/bin/env bash",
                f"export CUDA_HOME={shell_quote(runtime_env['CUDA_HOME'])}",
                f"export MAX_JOBS={shell_quote(runtime_env['MAX_JOBS'])}",
                f"export PATH={shell_quote(str(ns_python.parent))}:$PATH",
                " ".join(shell_quote(arg) for arg in training_command),
            ]
        )
        train_command_path = exp_root / "train_command.sh"
        write_text(train_command_path, train_script)
        os.chmod(train_command_path, 0o755)
        if not skip_train:
            subprocess.run(training_command, check=True, cwd=project_root, env=runtime_env)

        config_path = find_single_file(train_output_root, "config.yml")
        render_command = [
            str(ns_python),
            "-m",
            "aerial_bts_nvs.phase1_real_runner",
            "--config-path",
            str(config_path),
            "--manifest-path",
            str(manifest_path),
            "--output-root",
            str(render_root),
            "--validation-root",
            str(validation_root),
            "--ns-export-root",
            str(export_root),
        ]
        subprocess.run(render_command, check=True, cwd=project_root, env=runtime_env)

        render_metrics = read_json(validation_root / "render_metrics.json")
        write_experiment_cards(manifest_path, exp_root, render_metrics, config_path, export_info, max_num_iterations, ns_python)


def export_scene_for_splatfacto(manifest_path: Path, export_root: Path) -> dict:
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    context = load_colmap_context(manifest)
    if context is None:
        raise RuntimeError(f"Scene {manifest['scene_id']} has no COLMAP source context. phase1-real currently expects import-colmap scenes.")

    if export_root.exists():
        shutil.rmtree(export_root)
    images_root = export_root / "images"
    masks_root = export_root / "masks"
    sparse_root = export_root / "colmap" / "sparse" / "0"
    images_root.mkdir(parents=True, exist_ok=True)
    masks_root.mkdir(parents=True, exist_ok=True)
    sparse_root.mkdir(parents=True, exist_ok=True)

    train_frames = [frame for frame in manifest["frames"] if frame["split"] == "train"]
    if len(train_frames) < 2:
        raise RuntimeError(f"Scene {manifest['scene_id']} needs at least 2 train frames for phase1-real.")

    frame_by_source_id = {int(frame["source_image_id"]): frame for frame in train_frames}
    export_image_ids = {frame["frame_id"]: idx + 1 for idx, frame in enumerate(train_frames)}
    tracks_per_frame: dict[str, list[tuple[float, float, int]]] = {frame["frame_id"]: [] for frame in train_frames}
    points_records = []

    for point_id, point in context["points3d"].items():
        visible = []
        for source_image_id, _ in point["track"]:
            frame = frame_by_source_id.get(int(source_image_id))
            if frame is None:
                continue
            xy = project_point_for_frame(point["xyz"], frame)
            if xy is None:
                continue
            visible.append((frame, xy))
        if len(visible) < 2:
            continue
        points_records.append({"point_id": int(point_id), "xyz": point["xyz"], "rgb": point["rgb"], "error": point["error"], "visible": visible})
        for frame, xy in visible:
            tracks_per_frame[frame["frame_id"]].append((xy[0], xy[1], int(point_id)))

    point2d_index = {
        (frame_id, point_id): idx
        for frame_id, entries in tracks_per_frame.items()
        for idx, (_, _, point_id) in enumerate(entries)
    }

    for frame in train_frames:
        image_src = resolve_from_manifest(scene_dir, frame["image_path"])
        image_dst = images_root / f"{frame['frame_id']}{image_src.suffix}"
        copy_file(image_src, image_dst)
        mask_src = resolve_from_manifest(scene_dir, frame["mask_path"])
        mask_dst = masks_root / f"{frame['frame_id']}.png"
        copy_file(mask_src, mask_dst)

    write_colmap_cameras_txt(train_frames, sparse_root / "cameras.txt", export_image_ids)
    write_colmap_images_txt(train_frames, tracks_per_frame, sparse_root / "images.txt", export_image_ids)
    write_colmap_points3d_txt(points_records, point2d_index, sparse_root / "points3D.txt", export_image_ids)

    return {
        "backend": "nerfstudio-splatfacto",
        "scene_id": manifest["scene_id"],
        "train_frame_count": len(train_frames),
        "heldout_frame_count": sum(1 for frame in manifest["frames"] if frame["split"] == "heldout"),
        "target_frame_count": sum(1 for frame in manifest["frames"] if frame["split"] == "target"),
        "point_count": len(points_records),
        "export_root": str(export_root),
        "colmap_sparse_root": str(sparse_root),
    }


def build_nerfstudio_env(ns_python: Path, project_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    bin_dir = ns_python.parent
    env_root = bin_dir.parent
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = str(project_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("MAX_JOBS", "1")
    env["CUDA_HOME"] = str(env_root)
    env["BTS_NERFSTUDIO_PYTHON"] = str(ns_python)
    return env


def build_ns_train_command(
    ns_train: Path,
    export_root: Path,
    train_output_root: Path,
    scene_id: str,
    max_num_iterations: int,
) -> list[str]:
    return [
        str(ns_train),
        "splatfacto",
        "--output-dir",
        str(train_output_root),
        "--experiment-name",
        scene_id,
        "--project-name",
        "phase1-real",
        "--timestamp",
        "run",
        "--vis",
        "tensorboard",
        "--viewer.quit-on-train-completion",
        "True",
        "--machine.device-type",
        "cuda",
        "--max-num-iterations",
        str(max_num_iterations),
        "--steps-per-save",
        "250",
        "--steps-per-eval-image",
        "100",
        "--steps-per-eval-all-images",
        "500",
        "--pipeline.model.use-absgrad",
        "True",
        "--pipeline.model.random-init",
        "False",
        "--pipeline.model.background-color",
        "black",
        "colmap",
        "--data",
        str(export_root),
        "--images-path",
        "images",
        "--masks-path",
        "masks",
        "--colmap-path",
        "colmap/sparse/0",
        "--orientation-method",
        "none",
        "--center-method",
        "none",
        "--auto-scale-poses",
        "False",
        "--assume-colmap-world-coordinate-convention",
        "False",
        "--eval-mode",
        "all",
        "--load-3D-points",
        "True",
    ]


def write_experiment_cards(
    manifest_path: Path,
    exp_root: Path,
    render_metrics: dict,
    config_path: Path,
    export_info: dict,
    max_num_iterations: int,
    ns_python: Path,
) -> None:
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    real_metrics = render_metrics["metrics"]
    mini_metrics = manifest.get("artifacts", {}).get("stage_e", {})
    manifest.setdefault("artifacts", {})["stage_e_real"] = {
        "backend": "nerfstudio-splatfacto",
        "config_path": relpath(config_path, scene_dir),
        "export_root": relpath(Path(export_info["export_root"]), scene_dir),
        "train_psnr": real_metrics["train"]["psnr"],
        "heldout_psnr": real_metrics["heldout"]["psnr"],
        "target_psnr": real_metrics["target"]["psnr"],
    }
    write_json(manifest_path, manifest)
    write_text(
        exp_root / "experiment_card.md",
        "\n".join(
            [
                f"# Phase 1-real Experiment - {manifest['scene_id']}",
                "",
                "- backbone: nerfstudio splatfacto + gsplat",
                "- init: exported COLMAP 3D points from Stage D geometry prior",
                f"- trainer_python: {ns_python}",
                f"- max_num_iterations: {max_num_iterations}",
                f"- config_path: {config_path}",
                "",
                "## Metrics",
                f"- train_psnr: {real_metrics['train']['psnr']:.3f}",
                f"- heldout_psnr: {real_metrics['heldout']['psnr']:.3f}",
                f"- heldout_ssim: {real_metrics['heldout']['ssim']:.4f}",
                f"- heldout_lpips_proxy: {real_metrics['heldout']['lpips_proxy']:.4f}",
                f"- target_psnr: {real_metrics['target']['psnr']:.3f}",
            ]
        ),
    )
    write_text(
        exp_root / "comparison_vs_mini.md",
        "\n".join(
            [
                f"# Mini vs Real 3DGS - {manifest['scene_id']}",
                "",
                "| backend | train_psnr | heldout_psnr | notes |",
                "|---|---:|---:|---|",
                f"| mini_gaussian_cpu | {mini_metrics.get('train_psnr', float('nan')):.3f} | {mini_metrics.get('heldout_psnr', float('nan')):.3f} | scaffold/debug fallback |",
                f"| nerfstudio-splatfacto | {real_metrics['train']['psnr']:.3f} | {real_metrics['heldout']['psnr']:.3f} | real 3DGS baseline |",
            ]
        ),
    )


def write_colmap_cameras_txt(frames: list[dict], path: Path, export_image_ids: dict[str, int]) -> None:
    lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        f"# Number of cameras: {len(frames)}",
    ]
    for frame in frames:
        intr = frame["intrinsics"]
        camera_id = export_image_ids[frame["frame_id"]]
        lines.append(
            f"{camera_id} PINHOLE {intr['width']} {intr['height']} {intr['fx']} {intr['fy']} {intr['cx']} {intr['cy']}"
        )
    write_text(path, "\n".join(lines))


def write_colmap_images_txt(
    frames: list[dict],
    tracks_per_frame: dict[str, list[tuple[float, float, int]]],
    path: Path,
    export_image_ids: dict[str, int],
) -> None:
    lines = [
        "# Image list with two lines of data per image:",
        "# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, IMAGE_NAME",
        "# POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {len(frames)}",
    ]
    for frame in frames:
        image_id = export_image_ids[frame["frame_id"]]
        w2c = np.linalg.inv(np.asarray(frame["pose_c2w"], dtype=np.float64))
        qvec = rotmat_to_qvec(w2c[:3, :3])
        tvec = w2c[:3, 3]
        image_name = f"{frame['frame_id']}{Path(frame['image_path']).suffix}"
        lines.append(
            f"{image_id} {qvec[0]} {qvec[1]} {qvec[2]} {qvec[3]} {tvec[0]} {tvec[1]} {tvec[2]} {image_id} {image_name}"
        )
        point_entries = tracks_per_frame[frame["frame_id"]]
        lines.append(" ".join(f"{x} {y} {point_id}" for x, y, point_id in point_entries))
    write_text(path, "\n".join(lines))


def write_colmap_points3d_txt(
    points_records: list[dict],
    point2d_index: dict[tuple[str, int], int],
    path: Path,
    export_image_ids: dict[str, int],
) -> None:
    lines = [
        "# 3D point list with one line of data per point:",
        "# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
        f"# Number of points: {len(points_records)}",
    ]
    for record in points_records:
        track_entries = []
        for frame, _ in record["visible"]:
            track_entries.append(f"{export_image_ids[frame['frame_id']]} {point2d_index[(frame['frame_id'], record['point_id'])]}")
        xyz = record["xyz"]
        rgb = record["rgb"]
        lines.append(
            f"{record['point_id']} {xyz[0]} {xyz[1]} {xyz[2]} {int(rgb[0])} {int(rgb[1])} {int(rgb[2])} {record['error']} {' '.join(track_entries)}"
        )
    write_text(path, "\n".join(lines))


def project_point_for_frame(point_xyz: np.ndarray, frame: dict) -> tuple[float, float] | None:
    intr = frame["intrinsics"]
    camera = np.array(
        [
            [intr["fx"], 0.0, intr["cx"]],
            [0.0, intr["fy"], intr["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    w2c = np.linalg.inv(np.asarray(frame["pose_c2w"], dtype=np.float64))
    proj = (projection_matrix(camera, w2c) @ np.array([point_xyz[0], point_xyz[1], point_xyz[2], 1.0], dtype=np.float64)).reshape(3)
    if proj[2] <= 0:
        return None
    x = float(proj[0] / proj[2])
    y = float(proj[1] / proj[2])
    if x < 0 or y < 0 or x >= intr["width"] or y >= intr["height"]:
        return None
    return x, y


def rotmat_to_qvec(rotation: np.ndarray) -> np.ndarray:
    k = np.array(
        [
            [rotation[0, 0] - rotation[1, 1] - rotation[2, 2], 0.0, 0.0, 0.0],
            [rotation[1, 0] + rotation[0, 1], rotation[1, 1] - rotation[0, 0] - rotation[2, 2], 0.0, 0.0],
            [rotation[2, 0] + rotation[0, 2], rotation[2, 1] + rotation[1, 2], rotation[2, 2] - rotation[0, 0] - rotation[1, 1], 0.0],
            [rotation[1, 2] - rotation[2, 1], rotation[2, 0] - rotation[0, 2], rotation[0, 1] - rotation[1, 0], rotation[0, 0] + rotation[1, 1] + rotation[2, 2]],
        ],
        dtype=np.float64,
    ) / 3.0
    eigvals, eigvecs = np.linalg.eigh(k)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1.0
    return qvec


def find_single_file(root: Path, name: str) -> Path:
    matches = list(root.rglob(name))
    if not matches:
        raise FileNotFoundError(f"Could not find {name} under {root}")
    matches.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return matches[0]


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def shell_quote(value: str) -> str:
    if not value or any(char in value for char in " \t\n'\""):
        return "'" + value.replace("'", "'\"'\"'") + "'"
    return value
