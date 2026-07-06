from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from aerial_bts_nvs.pipelines.hybrid_selector.candidates import (
    find_nearest_train_frames,
    render_base_candidate,
    render_blend2_candidate,
    render_nearest_candidate,
    render_warp_candidate,
)


def make_pose(x: float, y: float, yaw_deg: float = 0.0) -> list[list[float]]:
    yaw = np.deg2rad(yaw_deg)
    rotation = np.array(
        [
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation
    pose[:3, 3] = [x, y, 0.0]
    return pose.tolist()


def make_frame(frame_id: str, x: float, y: float, image_path: str, yaw_deg: float = 0.0) -> dict:
    return {
        "frame_id": frame_id,
        "camera_center": [x, y, 0.0],
        "pose_c2w": make_pose(x, y, yaw_deg),
        "image_path": image_path,
        "split": "train",
    }


def make_target(frame_id: str, x: float, y: float, width: int = 8, height: int = 6, yaw_deg: float = 0.0) -> dict:
    return {
        "frame_id": frame_id,
        "image_name": f"{frame_id}.png",
        "pose_c2w": make_pose(x, y, yaw_deg),
        "intrinsics": {
            "fx": 1.0,
            "fy": 1.0,
            "cx": width / 2.0,
            "cy": height / 2.0,
            "width": width,
            "height": height,
        },
    }


def apply_pitch(view: dict, pitch_deg: float) -> dict:
    pitch = np.deg2rad(pitch_deg)
    rotation = np.array(
        [
            [np.cos(pitch), 0.0, np.sin(pitch)],
            [0.0, 1.0, 0.0],
            [-np.sin(pitch), 0.0, np.cos(pitch)],
        ],
        dtype=np.float64,
    )
    pose = np.asarray(view["pose_c2w"], dtype=np.float64)
    pose[:3, :3] = rotation
    updated = dict(view)
    updated["pose_c2w"] = pose.tolist()
    return updated


class HybridCandidatesTest(unittest.TestCase):
    def test_find_nearest_train_frames_orders_by_similarity(self) -> None:
        manifest = {
            "frames": [
                make_frame("train_a", 0.0, 0.0, "images/a.png"),
                make_frame("train_b", 2.0, 0.0, "images/b.png"),
                make_frame("train_c", 5.0, 0.0, "images/c.png"),
            ]
        }
        target = make_target("target", 0.5, 0.0)

        ranked = find_nearest_train_frames(manifest, target, count=2)

        self.assertEqual([item["frame_id"] for item in ranked], ["train_a", "train_b"])

    def test_render_base_candidate_returns_existing_target_render(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_path = root / "outputs/runs/scene_a/phase2_real/tag-a/03_render_eval/renders/target"
            base_path.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), color=(10, 20, 30)).save(base_path / "target.png")

            result = render_base_candidate(root, "scene_a", "tag-a", "target.png")

            self.assertEqual(result, base_path / "target.png")

    def test_render_nearest_and_blend2_write_correct_size_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_root = root / "outputs/processed/scene_a"
            (scene_root / "images").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 3), color=(255, 0, 0)).save(scene_root / "images/a.png")
            Image.new("RGB", (4, 3), color=(0, 0, 255)).save(scene_root / "images/b.png")
            manifest = {
                "scene_id": "scene_a",
                "frames": [
                    make_frame("train_a", 0.0, 0.0, "images/a.png"),
                    make_frame("train_b", 1.0, 0.0, "images/b.png"),
                ],
            }
            target = make_target("target", 0.2, 0.0, width=8, height=6)

            nearest_path = render_nearest_candidate(root, scene_root, manifest, target, "exp-a")
            blend_path = render_blend2_candidate(root, scene_root, manifest, target, "exp-a")

            self.assertTrue(nearest_path.exists())
            self.assertTrue(blend_path.exists())
            self.assertEqual(Image.open(nearest_path).size, (8, 6))
            self.assertEqual(Image.open(blend_path).size, (8, 6))
            blend_pixel = np.asarray(Image.open(blend_path).convert("RGB"))[0, 0]
            self.assertTrue(0 < blend_pixel[0] < 255)
            self.assertEqual(int(blend_pixel[1]), 0)
            self.assertTrue(0 < blend_pixel[2] < 255)

    def test_render_warp_candidate_skips_when_angle_gate_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_root = root / "outputs/processed/scene_a"
            (scene_root / "images").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 3), color=(255, 0, 0)).save(scene_root / "images/a.png")
            manifest = {
                "scene_id": "scene_a",
                "frames": [
                    make_frame("train_a", 0.0, 0.0, "images/a.png", yaw_deg=0.0),
                ],
            }
            target = apply_pitch(make_target("target", 0.1, 0.0), 30.0)

            result = render_warp_candidate(root, scene_root, manifest, target, "exp-a", max_angle_deg=10.0)

            self.assertIsNone(result)

    def test_render_warp_candidate_writes_image_when_gate_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_root = root / "outputs/processed/scene_a"
            (scene_root / "images").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 3), color=(255, 0, 0)).save(scene_root / "images/a.png")
            manifest = {
                "scene_id": "scene_a",
                "frames": [
                    make_frame("train_a", 0.0, 0.0, "images/a.png", yaw_deg=0.0),
                ],
            }
            target = make_target("target", 0.2, 0.1, width=8, height=6, yaw_deg=5.0)

            result = render_warp_candidate(root, scene_root, manifest, target, "exp-a", max_angle_deg=10.0)

            self.assertIsNotNone(result)
            self.assertTrue(result.exists())
            self.assertEqual(Image.open(result).size, (8, 6))


if __name__ == "__main__":
    unittest.main()
