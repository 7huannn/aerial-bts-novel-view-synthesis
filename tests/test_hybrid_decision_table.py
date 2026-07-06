from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from aerial_bts_nvs.pipelines.hybrid_selector.decision_table import build_decision_table, evaluate_candidate_decision
from aerial_bts_nvs.pipelines.hybrid_selector.runner import run_hybrid_compare


class HybridDecisionTableTest(unittest.TestCase):
    def test_evaluate_candidate_decision_promotes_full_frame_clear_win(self) -> None:
        base = {
            "frame_count": 4,
            "full_frame": {"psnr": 25.0, "ssim": 0.95, "lpips_proxy": 0.040},
            "roi": {"psnr": 20.0, "ssim": 0.90, "lpips_proxy": 0.050},
        }
        candidate = {
            "frame_count": 4,
            "full_frame": {"psnr": 25.2, "ssim": 0.951, "lpips_proxy": 0.0405},
            "roi": {"psnr": 20.1, "ssim": 0.901, "lpips_proxy": 0.050},
        }

        decision = evaluate_candidate_decision(base, candidate, class_frame_count=4)

        self.assertEqual(decision["status"], "promote")
        self.assertIn("full-frame", decision["reason"])

    def test_evaluate_candidate_decision_promotes_roi_win_with_safe_full_frame_loss(self) -> None:
        base = {
            "frame_count": 4,
            "full_frame": {"psnr": 25.0, "ssim": 0.95, "lpips_proxy": 0.040},
            "roi": {"psnr": 20.0, "ssim": 0.90, "lpips_proxy": 0.050},
        }
        candidate = {
            "frame_count": 4,
            "full_frame": {"psnr": 24.92, "ssim": 0.949, "lpips_proxy": 0.0405},
            "roi": {"psnr": 20.3, "ssim": 0.904, "lpips_proxy": 0.049},
        }

        decision = evaluate_candidate_decision(base, candidate, class_frame_count=4)

        self.assertEqual(decision["status"], "promote")
        self.assertIn("ROI", decision["reason"])

    def test_evaluate_candidate_decision_rejects_unsafe_regression(self) -> None:
        base = {
            "frame_count": 4,
            "full_frame": {"psnr": 25.0, "ssim": 0.95, "lpips_proxy": 0.040},
            "roi": {"psnr": 20.0, "ssim": 0.90, "lpips_proxy": 0.050},
        }
        candidate = {
            "frame_count": 4,
            "full_frame": {"psnr": 24.7, "ssim": 0.946, "lpips_proxy": 0.042},
            "roi": {"psnr": 20.4, "ssim": 0.905, "lpips_proxy": 0.048},
        }

        decision = evaluate_candidate_decision(base, candidate, class_frame_count=4)

        self.assertEqual(decision["status"], "reject")
        self.assertIn("unsafe", decision["reason"])

    def test_build_decision_table_keeps_best_promoted_method(self) -> None:
        payload = build_decision_table(
            "scene_a",
            {
                "near_low_parallax": {
                    "base": {
                        "frame_count": 3,
                        "full_frame": {"psnr": 25.0, "ssim": 0.95, "lpips_proxy": 0.040},
                        "roi": {"psnr": 20.0, "ssim": 0.90, "lpips_proxy": 0.050},
                    },
                    "nearest": {
                        "frame_count": 3,
                        "full_frame": {"psnr": 25.3, "ssim": 0.952, "lpips_proxy": 0.040},
                        "roi": {"psnr": 20.1, "ssim": 0.901, "lpips_proxy": 0.050},
                    },
                    "blend2": {
                        "frame_count": 3,
                        "full_frame": {"psnr": 25.1, "ssim": 0.951, "lpips_proxy": 0.040},
                        "roi": {"psnr": 20.4, "ssim": 0.905, "lpips_proxy": 0.049},
                    },
                }
            },
        )

        self.assertEqual(payload["classes"]["near_low_parallax"]["selected_method"], "nearest")

    def test_run_hybrid_compare_writes_decision_table_and_prefers_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_root = root / "outputs/processed/scene_a"
            (scene_root / "images").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), color=(100, 120, 140)).save(scene_root / "images/train_001.png")
            Image.new("RGB", (8, 6), color=(100, 120, 140)).save(scene_root / "images/heldout_001.png")
            manifest = {
                "scene_id": "scene_a",
                "source_scene": str(root / "VAI_NVS_DATA/scene_a"),
                "frames": [
                    {
                        "frame_id": "train_001",
                        "split": "train",
                        "image_path": "images/train_001.png",
                        "mask_path": "masks/train_001.png",
                        "intrinsics": {"fx": 1.0, "fy": 1.0, "cx": 4.0, "cy": 3.0, "width": 8, "height": 6},
                        "pose_c2w": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                        "camera_center": [0.0, 0.0, 0.0],
                    },
                    {
                        "frame_id": "heldout_001",
                        "split": "heldout",
                        "image_path": "images/heldout_001.png",
                        "mask_path": "masks/heldout_001.png",
                        "intrinsics": {"fx": 1.0, "fy": 1.0, "cx": 4.0, "cy": 3.0, "width": 8, "height": 6},
                        "pose_c2w": [[1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                        "camera_center": [0.1, 0.0, 0.0],
                    },
                ],
                "target_views": [
                    {
                        "frame_id": "target_001",
                        "image_name": "target_001.png",
                        "intrinsics": {"fx": 1.0, "fy": 1.0, "cx": 4.0, "cy": 3.0, "width": 8, "height": 6},
                        "pose_c2w": [[1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                    }
                ],
            }
            (scene_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (scene_root / "masks").mkdir(parents=True, exist_ok=True)
            Image.new("L", (8, 6), color=255).save(scene_root / "masks/train_001.png")
            Image.new("L", (8, 6), color=255).save(scene_root / "masks/heldout_001.png")

            base_root = root / "outputs/runs/scene_a/phase2_real/tag-a/03_render_eval/renders/heldout"
            base_root.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), color=(20, 20, 20)).save(base_root / "heldout_001.png")

            roi_manifest_path = root / "roi_manifest.json"
            roi_manifest_path.write_text(
                json.dumps({"scene_a": {"default_roi": [1, 1, 4, 3], "heldout": {}, "target": {}}}),
                encoding="utf-8",
            )

            payload = run_hybrid_compare(
                project_root=root,
                scene_id="scene_a",
                base_output_tag="tag-a",
                candidate_output_tag="hybrid-a",
                roi_manifest_path=roi_manifest_path,
            )

            compare_root = root / "outputs/runs/scene_a/hybrid_selector/hybrid-a"
            self.assertEqual(payload["scene_id"], "scene_a")
            self.assertTrue((compare_root / "compare_metrics.json").exists())
            self.assertTrue((compare_root / "decision_table.json").exists())
            self.assertTrue((compare_root / "compare_summary.md").exists())
            decision = payload["decision_table"]["classes"]["near_low_parallax"]
            self.assertIn(decision["selected_method"], {"nearest", "blend2", "warp"})


if __name__ == "__main__":
    unittest.main()
