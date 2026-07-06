from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from aerial_bts_nvs.pipelines.phase3_final.finalize_submission import run_phase3_finalize


class Phase3FinalizeTest(unittest.TestCase):
    def test_finalize_copies_and_validates_target_renders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_scene = root / "VAI_NVS_DATA/phase1/private_set1/HCM0249"
            (source_scene / "test").mkdir(parents=True, exist_ok=True)
            with (source_scene / "test/test_poses.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["image_name", "qw", "qx", "qy", "qz", "tx", "ty", "tz", "fx", "fy", "cx", "cy", "width", "height"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "image_name": "0001.png",
                        "qw": "1",
                        "qx": "0",
                        "qy": "0",
                        "qz": "0",
                        "tx": "0",
                        "ty": "0",
                        "tz": "0",
                        "fx": "1",
                        "fy": "1",
                        "cx": "0.5",
                        "cy": "0.5",
                        "width": "4",
                        "height": "3",
                    }
                )
            processed_scene = root / "outputs/processed/hcm0249_private"
            processed_scene.mkdir(parents=True, exist_ok=True)
            (processed_scene / "manifest.json").write_text(
                json.dumps(
                    {
                        "scene_id": "hcm0249_private",
                        "source_scene": str(source_scene),
                        "test_pose_csv": str(source_scene / "test/test_poses.csv"),
                    }
                ),
                encoding="utf-8",
            )
            run_root = root / "outputs/runs/hcm0249_private/phase2_real/phase2-aa-30k/03_render_eval"
            (run_root / "renders/target").mkdir(parents=True, exist_ok=True)
            (run_root / "validation").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 3), color=(10, 20, 30)).save(run_root / "renders/target/0001.png")
            (run_root / "validation/render_metrics.json").write_text(
                json.dumps(
                    {
                        "metrics": {
                            "heldout": {"psnr": 21.0, "ssim": 0.91},
                            "heldout_full_frame": {"psnr": 21.0, "ssim": 0.91},
                            "heldout_masked": {"psnr": 21.5, "ssim": 0.92},
                            "train": {},
                            "target": {},
                        }
                    }
                ),
                encoding="utf-8",
            )
            (run_root / "validation/camera_audit.json").write_text(json.dumps({"samples": []}), encoding="utf-8")

            final_root = run_phase3_finalize(
                project_root=root,
                scene_id="hcm0249_private",
                output_tag="phase2-aa-30k",
                pipeline_name="phase2_real",
                final_dir_name="final",
                skip_missing_scenes=False,
                clean_final_scene=False,
            )

            self.assertTrue((final_root / "HCM0249/0001.png").exists())
            phase3_manifest = json.loads((final_root / "_reports/HCM0249/phase3_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(phase3_manifest["status"], "ready")
            self.assertEqual(phase3_manifest["actual_target_count"], 1)


if __name__ == "__main__":
    unittest.main()
