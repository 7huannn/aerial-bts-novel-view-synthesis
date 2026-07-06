from __future__ import annotations

import unittest

import numpy as np

from aerial_bts_nvs.pipelines.hybrid_selector.pose_features import classify_target, compute_target_pose_features, score_heldout_hardness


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


def make_frame(frame_id: str, x: float, y: float, split: str = "train", yaw_deg: float = 0.0) -> dict:
    return {
        "frame_id": frame_id,
        "camera_center": [x, y, 0.0],
        "pose_c2w": make_pose(x, y, yaw_deg),
        "split": split,
    }


def make_target(frame_id: str, x: float, y: float, yaw_deg: float = 0.0) -> dict:
    return {
        "frame_id": frame_id,
        "image_name": f"{frame_id}.JPG",
        "pose_c2w": make_pose(x, y, yaw_deg),
    }


class HybridPoseFeaturesTest(unittest.TestCase):
    def test_score_heldout_hardness_prefers_target_like_frame(self) -> None:
        target_views = [make_target("target_a", 0.2, 0.0)]
        near_frame = make_frame("near", 0.0, 0.0)
        far_frame = make_frame("far", 3.0, 0.0, yaw_deg=30.0)

        near_score = score_heldout_hardness(near_frame, target_views)
        far_score = score_heldout_hardness(far_frame, target_views)

        self.assertLess(near_score, far_score)

    def test_classify_target_uses_thresholds(self) -> None:
        self.assertEqual(
            classify_target({"nearest_translation": 0.8, "nearest_angle_deg": 8.0, "nearest_rank_gap": 0.1}),
            "near_low_parallax",
        )
        self.assertEqual(
            classify_target({"nearest_translation": 1.2, "nearest_angle_deg": 15.0, "nearest_rank_gap": 0.3}),
            "near_medium_risk",
        )
        self.assertEqual(
            classify_target({"nearest_translation": 1.2, "nearest_angle_deg": 15.0, "nearest_rank_gap": 0.8}),
            "near_high_risk",
        )
        self.assertEqual(
            classify_target({"nearest_translation": 3.5, "nearest_angle_deg": 10.0, "nearest_rank_gap": 0.1}),
            "far_or_sparse",
        )

    def test_compute_target_pose_features_reports_classes_and_matches(self) -> None:
        manifest = {
            "scene_id": "scene_a",
            "frames": [
                make_frame("train_1", 0.0, 0.0),
                make_frame("train_2", 0.4, 0.0),
                make_frame("train_3", 4.0, 0.0, yaw_deg=45.0),
                make_frame("heldout_1", 0.2, 0.1, split="heldout"),
            ],
            "target_views": [
                make_target("target_near", 0.1, 0.0),
                make_target("target_far", 7.5, 0.0, yaw_deg=50.0),
            ],
        }

        report = compute_target_pose_features(manifest)

        self.assertEqual(report["scene_id"], "scene_a")
        self.assertEqual(report["train_frame_count"], 3)
        self.assertEqual(report["target_view_count"], 2)
        self.assertEqual(len(report["targets"]), 2)
        by_id = {item["target_frame_id"]: item for item in report["targets"]}
        self.assertEqual(by_id["target_near"]["nearest_train_frame_id"], "train_1")
        self.assertIn(by_id["target_near"]["target_class"], {"near_low_parallax", "near_medium_risk"})
        self.assertEqual(by_id["target_far"]["target_class"], "far_or_sparse")
        self.assertGreaterEqual(by_id["target_far"]["nearest_similarity_score"], by_id["target_near"]["nearest_similarity_score"])
        self.assertTrue(report["hardest_targets"])

    def test_compute_target_pose_features_requires_train_and_target_views(self) -> None:
        with self.assertRaisesRegex(ValueError, "no train frames"):
            compute_target_pose_features({"scene_id": "scene_a", "frames": [], "target_views": [make_target("t", 0.0, 0.0)]})
        with self.assertRaisesRegex(ValueError, "no target views"):
            compute_target_pose_features({"scene_id": "scene_a", "frames": [make_frame("train_1", 0.0, 0.0)], "target_views": []})


if __name__ == "__main__":
    unittest.main()
