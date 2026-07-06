from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from aerial_bts_nvs.pipelines.roi_finetune.export_stageb_dataset import adjust_intrinsics_for_roi, export_stageb_dataset


def make_pose(x: float) -> list[list[float]]:
    pose = np.eye(4, dtype=np.float64)
    pose[0, 3] = x
    return pose.tolist()


class RoiStageBExportTest(unittest.TestCase):
    def test_adjust_intrinsics_for_roi_updates_principal_point_and_size(self) -> None:
        intr = {"fx": 10.0, "fy": 11.0, "cx": 6.0, "cy": 7.0, "width": 20, "height": 18}
        updated = adjust_intrinsics_for_roi(intr, (2, 3, 8, 9))
        self.assertEqual(updated["cx"], 4.0)
        self.assertEqual(updated["cy"], 4.0)
        self.assertEqual(updated["width"], 8)
        self.assertEqual(updated["height"], 9)

    def test_export_stageb_dataset_crops_images_and_writes_sparse_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_root = root / "scene_a"
            (scene_root / "images").mkdir(parents=True, exist_ok=True)
            (scene_root / "masks").mkdir(parents=True, exist_ok=True)
            image = np.zeros((12, 12, 3), dtype=np.uint8)
            image[3:9, 2:10] = 255
            mask = np.full((12, 12), 255, dtype=np.uint8)
            Image.fromarray(image).save(scene_root / "images" / "a.png")
            Image.fromarray(image).save(scene_root / "images" / "b.png")
            Image.fromarray(mask).save(scene_root / "masks" / "a.png")
            Image.fromarray(mask).save(scene_root / "masks" / "b.png")
            manifest = {
                "scene_id": "scene_a",
                "source_scene": str(root / "fake_colmap_scene"),
                "frames": [
                    {
                        "frame_id": "train_a",
                        "image_path": "images/a.png",
                        "mask_path": "masks/a.png",
                        "pose_c2w": make_pose(0.0),
                        "intrinsics": {"fx": 5.0, "fy": 5.0, "cx": 6.0, "cy": 6.0, "width": 12, "height": 12},
                        "split": "train",
                        "source_image_id": 1,
                    },
                    {
                        "frame_id": "train_b",
                        "image_path": "images/b.png",
                        "mask_path": "masks/b.png",
                        "pose_c2w": make_pose(0.1),
                        "intrinsics": {"fx": 5.0, "fy": 5.0, "cx": 6.0, "cy": 6.0, "width": 12, "height": 12},
                        "split": "train",
                        "source_image_id": 2,
                    },
                ],
            }
            manifest_path = scene_root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            roi_manifest_path = root / "roi_manifest.json"
            roi_manifest_path.write_text(json.dumps({"scene_a": {"default_roi": [2, 3, 8, 6]}}), encoding="utf-8")
            fake_context = {
                "points3d": {
                    1: {
                        "xyz": np.array([0.0, 0.0, 1.0], dtype=np.float64),
                        "rgb": np.array([255, 255, 255], dtype=np.uint8),
                        "error": 0.1,
                        "track": [(1, 0), (2, 0)],
                    }
                }
            }
            export_root = root / "export"
            with patch("aerial_bts_nvs.pipelines.roi_finetune.export_stageb_dataset.load_colmap_context", return_value=fake_context):
                payload = export_stageb_dataset(
                    manifest_path=manifest_path,
                    export_root=export_root,
                    roi_manifest_path=roi_manifest_path,
                    selected_frame_ids=["train_a", "train_b"],
                    use_masks=True,
                    dataset_mode="roi-crop",
                )

            self.assertEqual(payload["selected_train_frame_count"], 2)
            self.assertTrue((export_root / "images" / "train_a.png").exists())
            self.assertEqual(Image.open(export_root / "images" / "train_a.png").size, (8, 6))
            self.assertTrue((export_root / "masks" / "train_a.png").exists())
            self.assertTrue((export_root / "colmap" / "sparse" / "0" / "cameras.txt").exists())
            self.assertTrue((export_root / "colmap" / "sparse" / "0" / "images.txt").exists())
            self.assertTrue((export_root / "colmap" / "sparse" / "0" / "points3D.txt").exists())
            self.assertEqual(payload["dataset_mode"], "roi-crop")

    def test_export_stageb_dataset_full_frame_selected_keeps_original_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_root = root / "scene_a"
            (scene_root / "images").mkdir(parents=True, exist_ok=True)
            (scene_root / "masks").mkdir(parents=True, exist_ok=True)
            image = np.zeros((12, 12, 3), dtype=np.uint8)
            mask = np.full((12, 12), 255, dtype=np.uint8)
            Image.fromarray(image).save(scene_root / "images" / "a.png")
            Image.fromarray(image).save(scene_root / "images" / "b.png")
            Image.fromarray(mask).save(scene_root / "masks" / "a.png")
            Image.fromarray(mask).save(scene_root / "masks" / "b.png")
            manifest = {
                "scene_id": "scene_a",
                "source_scene": str(root / "fake_colmap_scene"),
                "frames": [
                    {
                        "frame_id": "train_a",
                        "image_path": "images/a.png",
                        "mask_path": "masks/a.png",
                        "pose_c2w": make_pose(0.0),
                        "intrinsics": {"fx": 5.0, "fy": 5.0, "cx": 6.0, "cy": 6.0, "width": 12, "height": 12},
                        "split": "train",
                        "source_image_id": 1,
                    },
                    {
                        "frame_id": "train_b",
                        "image_path": "images/b.png",
                        "mask_path": "masks/b.png",
                        "pose_c2w": make_pose(0.1),
                        "intrinsics": {"fx": 5.0, "fy": 5.0, "cx": 6.0, "cy": 6.0, "width": 12, "height": 12},
                        "split": "train",
                        "source_image_id": 2,
                    },
                ],
            }
            manifest_path = scene_root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            roi_manifest_path = root / "roi_manifest.json"
            roi_manifest_path.write_text(json.dumps({"scene_a": {"default_roi": [2, 3, 8, 6]}}), encoding="utf-8")
            fake_context = {
                "points3d": {
                    1: {
                        "xyz": np.array([0.0, 0.0, 1.0], dtype=np.float64),
                        "rgb": np.array([255, 255, 255], dtype=np.uint8),
                        "error": 0.1,
                        "track": [(1, 0), (2, 0)],
                    }
                }
            }
            export_root = root / "export"
            with patch("aerial_bts_nvs.pipelines.roi_finetune.export_stageb_dataset.load_colmap_context", return_value=fake_context):
                payload = export_stageb_dataset(
                    manifest_path=manifest_path,
                    export_root=export_root,
                    roi_manifest_path=roi_manifest_path,
                    selected_frame_ids=["train_a", "train_b"],
                    use_masks=True,
                    dataset_mode="full-frame-selected",
                )

            self.assertEqual(payload["dataset_mode"], "full-frame-selected")
            self.assertEqual(Image.open(export_root / "images" / "train_a.png").size, (12, 12))
            self.assertFalse((export_root / "crop_manifest.txt").exists())


if __name__ == "__main__":
    unittest.main()
