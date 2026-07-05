from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from aerial_bts_nvs.pipelines.scaffold.stage_01_inventory import assign_spatial_splits, rewrite_scene_splits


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


def make_frame(index: int, x: float, y: float, yaw_deg: float = 0.0) -> dict:
    return {
        "frame_id": f"frame_{index:03d}",
        "camera_center": [x, y, 0.0],
        "pose_c2w": make_pose(x, y, yaw_deg),
        "split": None,
    }


class Stage01InventorySplitTest(unittest.TestCase):
    def test_target_views_disable_pseudo_target_split(self) -> None:
        frames = [make_frame(index, float(index), 0.0) for index in range(20)]
        target_views = [
            {"pose_c2w": make_pose(0.2, 0.0)},
            {"pose_c2w": make_pose(19.2, 0.0)},
        ]

        assign_spatial_splits(frames, target_views)

        counts = {name: sum(1 for frame in frames if frame["split"] == name) for name in ("train", "heldout", "target")}
        self.assertEqual(counts["target"], 0)
        self.assertEqual(counts["heldout"], 2)
        self.assertEqual(counts["train"], 18)
        heldout_ids = {frame["frame_id"] for frame in frames if frame["split"] == "heldout"}
        self.assertEqual(heldout_ids, {"frame_000", "frame_019"})

    def test_rewrite_scene_splits_updates_manifest_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scene_dir = Path(tmp)
            manifest_path = scene_dir / "manifest.json"
            frames = [make_frame(index, float(index), 0.0) for index in range(10)]
            payload = {
                "scene_id": "demo",
                "frames": frames,
                "target_views": [{"pose_c2w": make_pose(0.1, 0.0)}],
                "splits": {"train": 0, "heldout": 0, "target": 0},
            }
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")

            rewrite_scene_splits(manifest_path)

            updated = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(updated["split_policy"], "target_like_heldout_from_test_poses")
            self.assertEqual(updated["splits"]["target"], 1)
            self.assertEqual(sum(1 for frame in updated["frames"] if frame["split"] == "heldout"), 1)
            self.assertEqual(sum(1 for frame in updated["frames"] if frame["split"] == "target"), 0)


if __name__ == "__main__":
    unittest.main()
