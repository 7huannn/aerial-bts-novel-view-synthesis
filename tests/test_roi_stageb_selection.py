from __future__ import annotations

import unittest

import numpy as np

from aerial_bts_nvs.pipelines.roi_finetune.selection import select_stageb_train_frames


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


def make_frame(frame_id: str, x: float, y: float, split: str = "train") -> dict:
    return {
        "frame_id": frame_id,
        "camera_center": [x, y, 0.0],
        "pose_c2w": make_pose(x, y),
        "split": split,
    }


class RoiStageBSelectionTest(unittest.TestCase):
    def test_selection_returns_bounded_target_focused_subset(self) -> None:
        manifest = {
            "scene_id": "scene_a",
            "frames": [make_frame(f"train_{idx}", idx * 0.2, 0.0) for idx in range(20)]
            + [make_frame("heldout_a", 0.1, 0.0, split="heldout"), make_frame("heldout_b", 3.0, 0.0, split="heldout")],
            "target_views": [
                {"frame_id": "target_a", "image_name": "target_a.png", "pose_c2w": make_pose(0.15, 0.0)},
                {"frame_id": "target_b", "image_name": "target_b.png", "pose_c2w": make_pose(0.35, 0.0)},
            ],
        }

        report = select_stageb_train_frames(manifest, hard_heldout_count=1, per_anchor_top_k=2, min_selected_frames=6, max_selected_frames=8)

        self.assertEqual(report["scene_id"], "scene_a")
        self.assertEqual(report["selected_count"], len(report["selected_frame_ids"]))
        self.assertGreaterEqual(report["selected_count"], 6)
        self.assertLessEqual(report["selected_count"], 8)
        self.assertIn("train_0", report["selected_frame_ids"])
        self.assertIn("train_1", report["selected_frame_ids"])
        self.assertEqual(report["hard_heldout_ids"], ["heldout_a"])


if __name__ == "__main__":
    unittest.main()
