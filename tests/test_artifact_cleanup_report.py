from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.report_artifact_cleanup import build_report


class ArtifactCleanupReportTest(unittest.TestCase):
    def test_build_report_dry_run_scans_phase2_and_hybrid_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            compare_root = root / "outputs/runs/scene_a/phase2_real/quality_lab_compares"
            compare_root.mkdir(parents=True, exist_ok=True)
            (root / "outputs/runs/scene_a/phase2_real/tag-b/03_render_eval/renders/heldout").mkdir(parents=True, exist_ok=True)
            (root / "outputs/runs/scene_a/phase2_real/tag-b/03_render_eval/renders/target").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 3), color=(1, 2, 3)).save(root / "outputs/runs/scene_a/phase2_real/tag-b/03_render_eval/renders/heldout/frame_001.png")
            Image.new("RGB", (4, 3), color=(1, 2, 3)).save(root / "outputs/runs/scene_a/phase2_real/tag-b/03_render_eval/renders/target/0001.png")
            (compare_root / "compare_tag-a__vs__tag-b.json").write_text(
                json.dumps(
                    {
                        "scene_id": "scene_a",
                        "output_tag_a": "tag-a",
                        "output_tag_b": "tag-b",
                        "recommended_tag": "tag-a",
                    }
                ),
                encoding="utf-8",
            )

            hybrid_root = root / "outputs/runs/scene_b/hybrid_selector/cmp-1/candidates/heldout"
            for method in ("nearest", "blend2", "warp"):
                (hybrid_root / method).mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (4, 3), color=(4, 5, 6)).save(hybrid_root / method / "heldout_001.png")
            decision_root = root / "outputs/runs/scene_b/hybrid_selector/cmp-1"
            (decision_root / "decision_table.json").write_text(
                json.dumps(
                    {
                        "scene_id": "scene_b",
                        "classes": {
                            "near_low_parallax": {
                                "selected_method": "nearest",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            report = build_report(root, apply=False)

            self.assertEqual(report["mode"], "dry-run")
            self.assertEqual(report["target_count"], 3)
            self.assertGreater(report["estimated_bytes"], 0)
            labels = {target["label"] for target in report["targets"]}
            self.assertIn("scene_a/phase2_real/tag-b", labels)
            self.assertIn("scene_b/hybrid_selector/cmp-1/blend2", labels)
            self.assertIn("scene_b/hybrid_selector/cmp-1/warp", labels)
            self.assertTrue((hybrid_root / "blend2/heldout_001.png").exists())

    def test_build_report_apply_deletes_only_targeted_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            compare_root = root / "outputs/runs/scene_a/phase2_real/quality_lab_compares"
            compare_root.mkdir(parents=True, exist_ok=True)
            render_root = root / "outputs/runs/scene_a/phase2_real/tag-b/03_render_eval/renders"
            (render_root / "heldout").mkdir(parents=True, exist_ok=True)
            (render_root / "target").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 3), color=(1, 2, 3)).save(render_root / "heldout/frame_001.png")
            Image.new("RGB", (4, 3), color=(1, 2, 3)).save(render_root / "target/0001.png")
            validation_path = root / "outputs/runs/scene_a/phase2_real/tag-b/03_render_eval/validation/render_metrics.json"
            validation_path.parent.mkdir(parents=True, exist_ok=True)
            validation_path.write_text("{}", encoding="utf-8")
            (compare_root / "compare_tag-a__vs__tag-b.json").write_text(
                json.dumps(
                    {
                        "scene_id": "scene_a",
                        "output_tag_a": "tag-a",
                        "output_tag_b": "tag-b",
                        "recommended_tag": "tag-a",
                    }
                ),
                encoding="utf-8",
            )

            report = build_report(root, apply=True)

            self.assertEqual(report["mode"], "apply")
            self.assertGreater(report["deleted_bytes"], 0)
            self.assertFalse((render_root / "heldout/frame_001.png").exists())
            self.assertFalse((render_root / "target/0001.png").exists())
            self.assertTrue(validation_path.exists())


if __name__ == "__main__":
    unittest.main()
