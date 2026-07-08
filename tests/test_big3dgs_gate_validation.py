from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from aerial_bts_nvs.pipelines.big3dgs_gate.validation import (
    validate_render_outputs,
    validate_run_artifacts,
    write_gate_report,
)


class Big3DGSGateValidationTest(unittest.TestCase):
    def _write_run_artifacts(
        self,
        run_root: Path,
        *,
        command: str = "ns-train splatfacto --data demo\n",
        metrics: dict | None = None,
    ) -> None:
        train_root = run_root / "02_train_splatfacto"
        train_root.mkdir(parents=True)
        (train_root / "train_command.sh").write_text(command, encoding="utf-8")
        run_dir = train_root / "nerfstudio/demo/splatfacto/run"
        run_dir.mkdir(parents=True)
        (run_dir / "config.yml").write_text("demo: true\n", encoding="utf-8")
        model_dir = run_dir / "nerfstudio_models"
        model_dir.mkdir(parents=True)
        (model_dir / "step-000000999.ckpt").write_text("x", encoding="utf-8")
        metrics_dir = run_root / "03_render_eval/validation"
        metrics_dir.mkdir(parents=True)
        metrics_payload = metrics if metrics is not None else {"validation": [{"psnr": 20.5, "ssim": 0.9}]}
        (metrics_dir / "render_metrics.json").write_text(json.dumps(metrics_payload), encoding="utf-8")

    def test_validate_render_outputs_accepts_expected_files_and_sizes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "frames": [
                            {"frame_id": "train_001", "split": "train", "width": 4, "height": 3},
                            {"frame_id": "heldout_001", "split": "heldout", "width": 4, "height": 3},
                        ],
                        "target_views": [
                            {
                                "frame_id": "target_001",
                                "image_name": "target_001.png",
                                "intrinsics": {"width": 4, "height": 3},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            render_root = root / "renders"
            (render_root / "train").mkdir(parents=True)
            (render_root / "heldout").mkdir(parents=True)
            (render_root / "target").mkdir(parents=True)
            Image.new("RGB", (4, 3)).save(render_root / "train/train_001.png")
            Image.new("RGB", (4, 3)).save(render_root / "heldout/heldout_001.png")
            Image.new("RGB", (4, 3)).save(render_root / "target/target_001.png")

            report = validate_render_outputs(manifest_path, render_root)

            self.assertEqual(report["status"], "ready")
            self.assertEqual(report["splits"]["train"]["expected_count"], 1)
            self.assertEqual(report["splits"]["target"]["actual_count"], 1)
            self.assertEqual(report["size_errors"], [])
            self.assertEqual(report["missing_files"], [])

    def test_validate_render_outputs_uses_frame_id_for_train_even_with_image_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "frames": [
                            {
                                "frame_id": "train_001",
                                "image_name": "camera_name.png",
                                "split": "train",
                                "width": 4,
                                "height": 3,
                            },
                        ],
                        "target_views": [],
                    }
                ),
                encoding="utf-8",
            )
            render_root = root / "renders"
            (render_root / "train").mkdir(parents=True)
            Image.new("RGB", (4, 3)).save(render_root / "train/train_001.png")

            report = validate_render_outputs(manifest_path, render_root)

            self.assertEqual(report["status"], "ready")
            self.assertEqual(report["splits"]["train"]["expected_names"], ["train_001.png"])
            self.assertEqual(report["missing_files"], [])

    def test_validate_render_outputs_reports_missing_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "frames": [],
                        "target_views": [
                            {
                                "frame_id": "target_001",
                                "image_name": "target_001.png",
                                "intrinsics": {"width": 4, "height": 3},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            render_root = root / "renders"
            (render_root / "target").mkdir(parents=True)

            report = validate_render_outputs(manifest_path, render_root)

            self.assertEqual(report["status"], "invalid")
            self.assertIn("target/target_001.png", report["missing_files"])

    def test_validate_render_outputs_reports_wrong_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "frames": [
                            {"frame_id": "train_001", "split": "train", "width": 4, "height": 3},
                        ],
                        "target_views": [],
                    }
                ),
                encoding="utf-8",
            )
            render_root = root / "renders"
            (render_root / "train").mkdir(parents=True)
            Image.new("RGB", (5, 3)).save(render_root / "train/train_001.png")

            report = validate_render_outputs(manifest_path, render_root)

            self.assertEqual(report["status"], "invalid")
            self.assertEqual(
                report["size_errors"],
                [{"path": "train/train_001.png", "expected": [4, 3], "actual": [5, 3]}],
            )

    def test_validate_render_outputs_reports_unexpected_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "frames": [
                            {"frame_id": "train_001", "split": "train", "width": 4, "height": 3},
                        ],
                        "target_views": [],
                    }
                ),
                encoding="utf-8",
            )
            render_root = root / "renders"
            (render_root / "train").mkdir(parents=True)
            Image.new("RGB", (4, 3)).save(render_root / "train/train_001.png")
            Image.new("RGB", (4, 3)).save(render_root / "train/extra.png")

            report = validate_render_outputs(manifest_path, render_root)

            self.assertEqual(report["status"], "invalid")
            self.assertEqual(report["unexpected_files"], ["train/extra.png"])

    def test_validate_run_artifacts_accepts_valid_run_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_root = Path(tmp)
            self._write_run_artifacts(run_root)

            report = validate_run_artifacts(run_root)

            self.assertEqual(report["status"], "ready")
            self.assertTrue(report["has_train_command"])
            self.assertTrue(report["has_config"])
            self.assertTrue(report["has_checkpoint"])
            self.assertTrue(report["has_metrics"])
            self.assertEqual(report["invalid_reasons"], [])

    def test_validate_run_artifacts_rejects_command_only_shebang(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_root = Path(tmp)
            self._write_run_artifacts(run_root, command="#!/usr/bin/env bash\n")

            report = validate_run_artifacts(run_root)

            self.assertEqual(report["status"], "invalid")
            self.assertIn("train command must contain ns-train or splatfacto", report["invalid_reasons"])

    def test_validate_run_artifacts_rejects_empty_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_root = Path(tmp)
            self._write_run_artifacts(run_root, metrics={})

            report = validate_run_artifacts(run_root)

            self.assertEqual(report["status"], "invalid")
            self.assertIn("metrics JSON is empty", report["invalid_reasons"])

    def test_validate_run_artifacts_reports_missing_required_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = validate_run_artifacts(Path(tmp))

            self.assertEqual(report["status"], "invalid")
            self.assertIn("02_train_splatfacto/train_command.sh", report["missing"])
            self.assertIn("02_train_splatfacto/**/config.yml", report["missing"])
            self.assertIn("02_train_splatfacto/**/nerfstudio_models/*.ckpt", report["missing"])
            self.assertIn("03_render_eval/validation/render_metrics.json", report["missing"])

    def test_write_gate_report_writes_json_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "nested/report.json"

            write_gate_report(report_path, {"status": "ready"})

            self.assertEqual(json.loads(report_path.read_text(encoding="utf-8")), {"status": "ready"})


if __name__ == "__main__":
    unittest.main()
