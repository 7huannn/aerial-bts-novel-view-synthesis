from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from aerial_bts_nvs.pipelines.big3dgs_gate.runner import run_big3dgs_gate


class Big3DGSGateRunnerTest(unittest.TestCase):
    def _write_manifest(self, root: Path, scene_id: str = "hcm0031_public", *, stage_d: bool = True) -> None:
        scene_root = root / f"outputs/processed/{scene_id}"
        scene_root.mkdir(parents=True)
        payload = {
            "scene_id": scene_id,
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
            "artifacts": {"stage_d": {}} if stage_d else {},
        }
        (scene_root / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")

    def _write_run_artifacts(self, run_root: Path) -> None:
        train_root = run_root / "02_train_splatfacto"
        model_root = train_root / "nerfstudio/demo/splatfacto/run/nerfstudio_models"
        model_root.mkdir(parents=True)
        (train_root / "train_command.sh").write_text("ns-train splatfacto --data demo\n", encoding="utf-8")
        (model_root.parent / "config.yml").write_text("demo: true\n", encoding="utf-8")
        (model_root / "step-000000999.ckpt").write_text("x", encoding="utf-8")
        for split, name in {
            "train": "train_001.png",
            "heldout": "heldout_001.png",
            "target": "target_001.png",
        }.items():
            render_root = run_root / "03_render_eval/renders" / split
            render_root.mkdir(parents=True)
            Image.new("RGB", (4, 3)).save(render_root / name)
        metrics_root = run_root / "03_render_eval/validation"
        metrics_root.mkdir(parents=True)
        (metrics_root / "render_metrics.json").write_text(
            json.dumps({"metrics": {"target": {"psnr": 21.0, "ssim": 0.92, "lpips_proxy": 0.03}}}),
            encoding="utf-8",
        )

    def _write_ready_gate_report(self, root: Path, scene_id: str, output_tag: str, gate_name: str) -> None:
        report_root = root / f"outputs/runs/{scene_id}/big3dgs_gate/{output_tag}/04_gate_report"
        report_root.mkdir(parents=True)
        (report_root / "gate_report.json").write_text(
            json.dumps({"status": "ready", "gate_name": gate_name, "scene_id": scene_id}),
            encoding="utf-8",
        )

    def test_local_smoke_runner_writes_profile_artifact_and_gate_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_tag = "phase2-local-big-smoke-1k"
            run_root = root / f"outputs/runs/hcm0031_public/big3dgs_gate/{output_tag}"
            self._write_manifest(root)

            def fake_pipeline(**kwargs):
                self.assertEqual(kwargs["pipeline_name"], "big3dgs_gate")
                self.assertEqual(kwargs["project_name"], "big3dgs-gate")
                self.assertEqual(kwargs["safe_profile"], "4060-laptop")
                self.assertEqual(kwargs["max_jobs"], 1)
                self.assertEqual(kwargs["train_profile"], "local-4060-big-smoke")
                self.assertIsNone(kwargs["comparison_ref"])
                self._write_run_artifacts(run_root)

            with patch(
                "aerial_bts_nvs.pipelines.big3dgs_gate.runner.run_splatfacto_pipeline",
                side_effect=fake_pipeline,
            ) as pipeline:
                report_path = run_big3dgs_gate(
                    project_root=root,
                    scene_id="hcm0031_public",
                    gate_name="local-smoke",
                    profile_name="local-4060-big-smoke",
                    output_tag=output_tag,
                    ns_python=Path("/tmp/python"),
                    max_num_iterations=1000,
                    skip_train=False,
                    skip_prepare=True,
                )

            self.assertEqual(pipeline.call_count, 1)
            profile_artifact = json.loads(
                (run_root / "00_profile_discovery/profile.json").read_text(encoding="utf-8")
            )
            self.assertEqual(profile_artifact["gate_name"], "local-smoke")
            self.assertEqual(profile_artifact["profile"]["hardware_profile"], "4060-laptop")

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "ready")
            self.assertEqual(report["gate_name"], "local-smoke")
            self.assertEqual(report["profile"]["hardware_profile"], "4060-laptop")
            self.assertEqual(report["render_validation"]["status"], "ready")
            self.assertEqual(report["artifact_validation"]["status"], "ready")

    def test_validate_only_skips_pipeline_and_validates_existing_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_tag = "phase2-local-big-smoke-1k"
            run_root = root / f"outputs/runs/hcm0031_public/big3dgs_gate/{output_tag}"
            self._write_manifest(root)
            self._write_run_artifacts(run_root)

            with patch("aerial_bts_nvs.pipelines.big3dgs_gate.runner.run_splatfacto_pipeline") as pipeline:
                report_path = run_big3dgs_gate(
                    project_root=root,
                    scene_id="hcm0031_public",
                    gate_name="validate-only",
                    profile_name="local-4060-big-smoke",
                    output_tag=output_tag,
                    ns_python=Path("/tmp/python"),
                    max_num_iterations=1000,
                    skip_train=False,
                    skip_prepare=False,
                )

            pipeline.assert_not_called()
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "ready")

    def test_validate_only_writes_compare_report_against_public_baselines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_tag = "phase2-local-big-smoke-1k"
            candidate_root = root / f"outputs/runs/hcm0031_public/big3dgs_gate/{output_tag}"
            self._write_manifest(root)
            self._write_run_artifacts(candidate_root)
            (candidate_root / "03_render_eval/validation/render_metrics.json").write_text(
                json.dumps({"metrics": {"target": {"psnr": 21.3, "ssim": 0.923, "lpips_proxy": 0.03}}}),
                encoding="utf-8",
            )
            for baseline_tag, baseline_psnr in (("phase2-aa-30k", 20.9), ("phase2-aa-50k", 21.0)):
                baseline_root = root / f"outputs/runs/hcm0031_public/phase2_real/{baseline_tag}/03_render_eval/validation"
                baseline_root.mkdir(parents=True)
                (baseline_root / "render_metrics.json").write_text(
                    json.dumps({"metrics": {"target": {"psnr": baseline_psnr, "ssim": 0.92, "lpips_proxy": 0.03}}}),
                    encoding="utf-8",
                )

            report_path = run_big3dgs_gate(
                project_root=root,
                scene_id="hcm0031_public",
                gate_name="validate-only",
                profile_name="local-4060-big-smoke",
                output_tag=output_tag,
                ns_python=Path("/tmp/python"),
                max_num_iterations=1000,
                skip_train=True,
                skip_prepare=True,
            )

            compare_report = json.loads((report_path.parent / "compare_report.json").read_text(encoding="utf-8"))
            self.assertTrue(compare_report["decision"]["passed"])
            self.assertEqual(compare_report["best_baseline_tag"], "phase2-aa-50k")

    def test_validate_only_writes_private_compare_against_locked_final_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_id = "hcm0249_private"
            output_tag = "phase2-a5000-big-30k"
            self._write_manifest(root, scene_id)
            final_reports = root / "final/_reports"
            final_reports.mkdir(parents=True)
            (final_reports / "phase3_manifest.json").write_text(
                json.dumps(
                    {
                        "pipeline_name": "phase2_real",
                        "scene_output_tags": {scene_id: "phase2-aa-splitfix-30k"},
                        "scenes": [],
                    }
                ),
                encoding="utf-8",
            )
            candidate_root = root / f"outputs/runs/{scene_id}/big3dgs_gate/{output_tag}"
            self._write_run_artifacts(candidate_root)
            (candidate_root / "03_render_eval/validation/render_metrics.json").write_text(
                json.dumps({"metrics": {"heldout": {"psnr": 24.0, "ssim": 0.965, "lpips_proxy": 0.03}}}),
                encoding="utf-8",
            )
            baseline_root = root / f"outputs/runs/{scene_id}/phase2_real/phase2-aa-splitfix-30k/03_render_eval/validation"
            baseline_root.mkdir(parents=True)
            (baseline_root / "render_metrics.json").write_text(
                json.dumps({"metrics": {"heldout": {"psnr": 23.7, "ssim": 0.961, "lpips_proxy": 0.03}}}),
                encoding="utf-8",
            )

            report_path = run_big3dgs_gate(
                project_root=root,
                scene_id=scene_id,
                gate_name="validate-only",
                profile_name="a5000-big",
                output_tag=output_tag,
                ns_python=Path("/tmp/python"),
                max_num_iterations=30000,
                skip_train=True,
                skip_prepare=True,
            )

            compare_report = json.loads((report_path.parent / "private_compare_report.json").read_text(encoding="utf-8"))
            self.assertTrue(compare_report["decision"]["passed"])
            self.assertEqual(compare_report["locked_pipeline_name"], "phase2_real")
            self.assertEqual(compare_report["locked_output_tag"], "phase2-aa-splitfix-30k")

    def test_runner_rejects_profile_for_wrong_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_manifest(root)

            with self.assertRaises(ValueError):
                run_big3dgs_gate(
                    project_root=root,
                    scene_id="hcm0031_public",
                    gate_name="local-smoke",
                    profile_name="a5000-big",
                    output_tag="phase2-a5000-big-1k",
                    ns_python=Path("/tmp/python"),
                    max_num_iterations=1000,
                    skip_train=False,
                    skip_prepare=True,
                )
            with self.assertRaises(ValueError):
                run_big3dgs_gate(
                    project_root=root,
                    scene_id="hcm0031_public",
                    gate_name="a5000-smoke",
                    profile_name="local-4060-big-smoke",
                    output_tag="phase2-local-big-smoke-1k",
                    ns_python=Path("/tmp/python"),
                    max_num_iterations=1000,
                    skip_train=False,
                    skip_prepare=True,
                )

    def test_runner_requires_manifest_and_stage_d_before_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            with patch("aerial_bts_nvs.pipelines.big3dgs_gate.runner.run_splatfacto_pipeline") as pipeline:
                with self.assertRaises(FileNotFoundError):
                    run_big3dgs_gate(
                        project_root=root,
                        scene_id="hcm0031_public",
                        gate_name="local-smoke",
                        profile_name="local-4060-big-smoke",
                        output_tag="phase2-local-big-smoke-1k",
                        ns_python=Path("/tmp/python"),
                        max_num_iterations=1000,
                        skip_train=False,
                        skip_prepare=True,
                    )

            pipeline.assert_not_called()
            self._write_manifest(root, stage_d=False)
            with patch("aerial_bts_nvs.pipelines.big3dgs_gate.runner.run_splatfacto_pipeline") as pipeline:
                with self.assertRaises(RuntimeError):
                    run_big3dgs_gate(
                        project_root=root,
                        scene_id="hcm0031_public",
                        gate_name="local-smoke",
                        profile_name="local-4060-big-smoke",
                        output_tag="phase2-local-big-smoke-1k",
                        ns_python=Path("/tmp/python"),
                        max_num_iterations=1000,
                        skip_train=False,
                        skip_prepare=True,
                    )
            pipeline.assert_not_called()

    def test_runner_enforces_gate_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_manifest(root)

            with self.assertRaises(RuntimeError):
                run_big3dgs_gate(
                    project_root=root,
                    scene_id="hcm0031_public",
                    gate_name="a5000-smoke",
                    profile_name="a5000-big",
                    output_tag="phase2-a5000-big-1k",
                    ns_python=Path("/tmp/python"),
                    max_num_iterations=1000,
                    skip_train=False,
                    skip_prepare=True,
                )

            self._write_ready_gate_report(root, "hcm0031_public", "phase2-local-big-smoke-1k", "local-smoke")
            with self.assertRaises(RuntimeError):
                run_big3dgs_gate(
                    project_root=root,
                    scene_id="hcm0031_public",
                    gate_name="public-proof",
                    profile_name="a5000-big",
                    output_tag="phase2-a5000-big-30k",
                    ns_python=Path("/tmp/python"),
                    max_num_iterations=30000,
                    skip_train=False,
                    skip_prepare=True,
                )

            self._write_manifest(root, "private_scene")
            with self.assertRaises(RuntimeError):
                run_big3dgs_gate(
                    project_root=root,
                    scene_id="private_scene",
                    gate_name="private-focus",
                    profile_name="a5000-big",
                    output_tag="phase2-a5000-private-30k",
                    ns_python=Path("/tmp/python"),
                    max_num_iterations=30000,
                    skip_train=False,
                    skip_prepare=True,
                )

    def test_runner_enforces_scene_budget_and_skip_train_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_manifest(root)

            with self.assertRaises(ValueError):
                run_big3dgs_gate(
                    project_root=root,
                    scene_id="wrong_scene",
                    gate_name="local-smoke",
                    profile_name="local-4060-big-smoke",
                    output_tag="phase2-local-big-smoke-1k",
                    ns_python=Path("/tmp/python"),
                    max_num_iterations=1000,
                    skip_train=False,
                    skip_prepare=True,
                )

            with self.assertRaises(ValueError):
                run_big3dgs_gate(
                    project_root=root,
                    scene_id="hcm0031_public",
                    gate_name="local-smoke",
                    profile_name="local-4060-big-smoke",
                    output_tag="phase2-local-big-smoke-500",
                    ns_python=Path("/tmp/python"),
                    max_num_iterations=500,
                    skip_train=False,
                    skip_prepare=True,
                )

            with self.assertRaises(ValueError):
                run_big3dgs_gate(
                    project_root=root,
                    scene_id="hcm0031_public",
                    gate_name="local-smoke",
                    profile_name="local-4060-big-smoke",
                    output_tag="phase2-local-big-smoke-1k",
                    ns_python=Path("/tmp/python"),
                    max_num_iterations=1000,
                    skip_train=True,
                    skip_prepare=True,
                )

    def test_runner_rejects_reserved_or_reused_output_tags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_manifest(root)

            with self.assertRaises(ValueError):
                run_big3dgs_gate(
                    project_root=root,
                    scene_id="hcm0031_public",
                    gate_name="local-smoke",
                    profile_name="local-4060-big-smoke",
                    output_tag="phase2-aa-30k",
                    ns_python=Path("/tmp/python"),
                    max_num_iterations=1000,
                    skip_train=False,
                    skip_prepare=True,
                )

    def test_runner_allows_real_gate_after_validate_only_stub(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_tag = "phase2-local-big-smoke-1k"
            run_root = root / f"outputs/runs/hcm0031_public/big3dgs_gate/{output_tag}"
            self._write_manifest(root)

            validate_report = run_big3dgs_gate(
                project_root=root,
                scene_id="hcm0031_public",
                gate_name="validate-only",
                profile_name="local-4060-big-smoke",
                output_tag=output_tag,
                ns_python=Path("/tmp/python"),
                max_num_iterations=1000,
                skip_train=True,
                skip_prepare=True,
            )
            self.assertEqual(json.loads(validate_report.read_text(encoding="utf-8"))["status"], "invalid")

            def fake_pipeline(**kwargs):
                self._write_run_artifacts(run_root)

            with patch(
                "aerial_bts_nvs.pipelines.big3dgs_gate.runner.run_splatfacto_pipeline",
                side_effect=fake_pipeline,
            ) as pipeline:
                report_path = run_big3dgs_gate(
                    project_root=root,
                    scene_id="hcm0031_public",
                    gate_name="local-smoke",
                    profile_name="local-4060-big-smoke",
                    output_tag=output_tag,
                    ns_python=Path("/tmp/python"),
                    max_num_iterations=1000,
                    skip_train=False,
                    skip_prepare=True,
                )

            self.assertEqual(pipeline.call_count, 1)
            self.assertEqual(json.loads(report_path.read_text(encoding="utf-8"))["gate_name"], "local-smoke")

    def test_runner_rejects_reused_output_tag_after_real_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_manifest(root)
            run_root = root / "outputs/runs/hcm0031_public/big3dgs_gate/phase2-local-big-smoke-1k"
            run_root.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                run_big3dgs_gate(
                    project_root=root,
                    scene_id="hcm0031_public",
                    gate_name="local-smoke",
                    profile_name="local-4060-big-smoke",
                    output_tag="phase2-local-big-smoke-1k",
                    ns_python=Path("/tmp/python"),
                    max_num_iterations=1000,
                    skip_train=False,
                    skip_prepare=True,
                )

if __name__ == "__main__":
    unittest.main()
