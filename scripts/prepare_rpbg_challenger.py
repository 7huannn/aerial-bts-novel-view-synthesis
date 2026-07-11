from __future__ import annotations

import argparse
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import cv2


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def write_camera_xml(path: Path, records: list[dict], intrinsics: dict) -> None:
    document = ET.Element("document")
    chunk = ET.SubElement(document, "chunk")
    cameras = ET.SubElement(chunk, "cameras")
    sensors = ET.SubElement(chunk, "sensors")
    calibration = ET.SubElement(ET.SubElement(sensors, "sensor"), "calibration")
    ET.SubElement(calibration, "resolution", width=str(intrinsics["width"]), height=str(intrinsics["height"]))
    for name in ("fx", "fy", "cx", "cy"):
        ET.SubElement(calibration, name).text = str(intrinsics[name])
    for record in records:
        camera = ET.SubElement(cameras, "camera", label=record["frame_id"])
        ET.SubElement(camera, "transform").text = " ".join(str(value) for value in np.asarray(record["pose_c2w"]).reshape(-1))
    ET.indent(document, space="  ")
    ET.ElementTree(document).write(path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a processed BTS scene for the official RPBG implementation")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--point-cloud", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest_path = Path(args.manifest).resolve()
    scene_dir = manifest_path.parent
    output = Path(args.output).resolve()
    data = output / "data"
    images = data / "images"
    images.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text())
    train_records = [frame for frame in manifest["frames"] if frame["split"] in {"train", "heldout"}]
    eval_records = [frame for frame in manifest.get("target_views", []) if frame.get("gt_image")]
    if not eval_records:
        raise RuntimeError("RPBG public gate requires target ground truth")
    records = train_records + eval_records
    intrinsics = {
        key: float(np.median([record["intrinsics"][key] for record in records]))
        for key in ("fx", "fy", "cx", "cy")
    }
    intrinsics.update({key: int(records[0]["intrinsics"][key]) for key in ("width", "height")})
    max_focal_delta = max(
        abs(record["intrinsics"]["fx"] - intrinsics["fx"]) / intrinsics["fx"] for record in records
    )
    if max_focal_delta > 0.02:
        raise RuntimeError(f"RPBG single-camera calibration mismatch is too large: {max_focal_delta:.2%}")
    for frame in train_records:
        link_or_copy((scene_dir / frame["image_path"]).resolve(), images / f"{frame['frame_id']}.png")
    for frame in eval_records:
        source = cv2.imread(str((scene_dir / frame["gt_image"]).resolve()))
        source_k = np.array(
            [[frame["intrinsics"]["fx"], 0, frame["intrinsics"]["cx"]], [0, frame["intrinsics"]["fy"], frame["intrinsics"]["cy"]], [0, 0, 1]],
            dtype=np.float64,
        )
        common_k = np.array(
            [[intrinsics["fx"], 0, intrinsics["cx"]], [0, intrinsics["fy"], intrinsics["cy"]], [0, 0, 1]],
            dtype=np.float64,
        )
        normalized = cv2.warpPerspective(
            source,
            common_k @ np.linalg.inv(source_k),
            (intrinsics["width"], intrinsics["height"]),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REFLECT,
        )
        cv2.imwrite(str(images / f"{frame['frame_id']}.png"), normalized)
    write_camera_xml(data / "camera.xml", records, intrinsics)
    link_or_copy(Path(args.point_cloud).resolve(), data / "sparse_points.ply")
    (data / "scene.yaml").write_text(
        f"viewport_size: [{intrinsics['width']}, {intrinsics['height']}]\n"
        "intrinsic_matrix: camera.xml\nview_matrix: camera.xml\npointcloud: sparse_points.ply\n"
    )
    (data / "train.txt").write_text("".join(f"{frame['frame_id']}.png\n" for frame in train_records))
    (data / "eval.txt").write_text("".join(f"{frame['frame_id']}.png\n" for frame in eval_records))
    (data / "smoke_train.txt").write_text("".join(f"{frame['frame_id']}.png\n" for frame in train_records[:4]))
    (data / "smoke_eval.txt").write_text("".join(f"{frame['frame_id']}.png\n" for frame in eval_records[:2]))
    dataset_name = manifest["scene_id"]
    paths_yaml = output / "paths.yaml"
    paths_yaml.write_text(
        "datasets:\n"
        f"  {dataset_name}:\n"
        f"    scene_path: {data / 'scene.yaml'}\n"
        f"    target_path: {images}\n"
        "    target_name_func: \"lambda i: f'{i}.png'\"\n"
    )
    config = output / "rpbg.yaml"
    config.write_text(
        f"paths_file: {paths_yaml}\ndataset_names: [{dataset_name}]\n"
        "batch_size: 2\nbatch_size_val: 1\neval_in_train: true\nepochs: 100\nsave_freq: 5\n"
        f"save_dir: {output / 'logs'}\nsimple_name: true\n"
        "splitter_module: RPBG.datasets.splitter.split_by_list\nsplitter_args:\n"
        f"  train_list: {data / 'train.txt'}\n  eval_list: {data / 'eval.txt'}\n"
        "train_dataset_args:\n  keep_fov: false\n  random_zoom: [0.2, 2]\n  random_shift: [-1.0, 1.0]\n  num_samples: 4\n  inner_batch: 4\n"
        "val_dataset_args:\n  keep_fov: false\n  val_size: [656, 480]\n"
    )
    (output / "rpbg_smoke.yaml").write_text(
        config.read_text()
        .replace("epochs: 100", "epochs: 1\ncrop_size: 128x128")
        .replace(str(data / "train.txt"), str(data / "smoke_train.txt"))
        .replace(str(data / "eval.txt"), str(data / "smoke_eval.txt"))
        .replace("num_samples: 4", "num_samples: 1")
        .replace("inner_batch: 4", "inner_batch: 1")
        .replace("val_size: [656, 480]", "val_size: [320, 240]")
    )
    (output / "rpbg_4060_pilot.yaml").write_text(
        config.read_text()
        .replace("batch_size: 2", "batch_size: 1")
        .replace("epochs: 100", "epochs: 10\ncrop_size: 192x192\ndataloader_workers: 2")
        .replace("num_samples: 4", "num_samples: 2")
        .replace("inner_batch: 4", "inner_batch: 1")
        .replace("val_size: [656, 480]", "val_size: [480, 352]")
    )
    report = {
        "scene_id": dataset_name,
        "train_count": len(train_records),
        "eval_count": len(eval_records),
        "point_cloud": str(data / "sparse_points.ply"),
        "max_focal_delta": max_focal_delta,
        "config": str(config),
        "pilot_config": str(output / "rpbg_4060_pilot.yaml"),
    }
    (output / "prepare_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
