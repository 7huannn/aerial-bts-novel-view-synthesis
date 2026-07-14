from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts/gimm_vfi_pilot.py"
SPEC = importlib.util.spec_from_file_location("gimm_vfi_pilot", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class GimmVfiPlanTests(unittest.TestCase):
    def test_contest_score_uses_proven_normalization(self):
        metrics = {"psnr": 31.0, "ssim": 0.85, "lpips": 0.10}
        self.assertAlmostEqual(MODULE.score(metrics), 80.1)

    def test_exact_brackets_and_close_policy(self):
        manifest = {
            "scene_id": "tiny",
            "frames": [
                {"frame_id": "DJI_20240101120000_0001_V", "image_path": "one.png"},
                {"frame_id": "DJI_20240101120004_0003_V", "image_path": "three.png"},
                {"frame_id": "DJI_20240101120020_0009_V", "image_path": "nine.png"},
            ],
            "target_views": [
                {"frame_id": "DJI_20240101115959_0000_V", "image_name": "zero.JPG"},
                {"frame_id": "DJI_20240101120002_0002_V", "image_name": "two.JPG"},
                {"frame_id": "DJI_20240101120010_0008_V", "image_name": "eight.JPG"},
            ],
        }

        plan = MODULE.build_plan(manifest)

        self.assertEqual(plan["bracketed_count"], 2)
        self.assertEqual(plan["close_count"], 1)
        self.assertFalse(plan["targets"][0]["bracketed"])
        self.assertEqual(plan["targets"][1]["alpha"], 0.5)
        self.assertTrue(plan["targets"][1]["close"])
        self.assertFalse(plan["targets"][2]["close"])


if __name__ == "__main__":
    unittest.main()
