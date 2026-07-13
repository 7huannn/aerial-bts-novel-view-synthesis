from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from scripts.finalize_mixed_submission import load_policy, package_final_submission, run_mixed_finalize, validate_policy


class FinalizeMixedSubmissionTest(unittest.TestCase):
    def test_package_final_submission_contains_only_exact_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "VAI_NVS_DATA/phase1/private_set1/HCM0249"
            (source / "test").mkdir(parents=True)
            test_poses = source / "test/test_poses.csv"
            with test_poses.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["image_name", "width", "height"])
                writer.writeheader()
                writer.writerow({"image_name": "0001.png", "width": "4", "height": "3"})
            processed = root / "outputs/processed/hcm0249_private"
            processed.mkdir(parents=True)
            (processed / "manifest.json").write_text(
                json.dumps({"scene_id": "hcm0249_private", "source_scene": str(source), "test_pose_csv": str(test_poses)}),
                encoding="utf-8",
            )
            final_scene = root / "final/HCM0249"
            final_scene.mkdir(parents=True)
            Image.new("RGB", (4, 3)).save(final_scene / "0001.png")
            reports = root / "final/_reports"
            reports.mkdir()
            (reports / "internal.json").write_text("{}", encoding="utf-8")
            policy_path = root / "policy.json"
            policy_path.write_text(
                json.dumps({
                    "pipeline_name": "phase2_real",
                    "final_scene_order": ["hcm0249_private"],
                    "scenes": {"hcm0249_private": {"output_tag": "selected"}},
                }),
                encoding="utf-8",
            )
            archive_path = root / "submission.zip"

            payload = package_final_submission(root, root / "final", policy_path, archive_path)

            self.assertEqual(payload["image_count"], 1)
            with zipfile.ZipFile(archive_path) as archive:
                self.assertEqual(archive.namelist(), ["HCM0249/0001.png"])

    def test_package_final_submission_reencodes_jpeg_with_size_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source/HCM0249"
            (source / "test").mkdir(parents=True)
            test_poses = source / "test/test_poses.csv"
            with test_poses.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["image_name", "width", "height"])
                writer.writeheader()
                writer.writerow({"image_name": "0001.JPG", "width": "64", "height": "48"})
            processed = root / "outputs/processed/hcm0249_private"
            processed.mkdir(parents=True)
            (processed / "manifest.json").write_text(
                json.dumps({"scene_id": "hcm0249_private", "source_scene": str(source), "test_pose_csv": str(test_poses)}),
                encoding="utf-8",
            )
            final_scene = root / "final/HCM0249"
            final_scene.mkdir(parents=True)
            Image.effect_noise((64, 48), 80).convert("RGB").save(final_scene / "0001.JPG", quality=100, subsampling=0)
            policy_path = root / "policy.json"
            policy_path.write_text(
                json.dumps({
                    "pipeline_name": "phase2_real",
                    "final_scene_order": ["hcm0249_private"],
                    "scenes": {"hcm0249_private": {"output_tag": "selected"}},
                }),
                encoding="utf-8",
            )
            archive_path = root / "submission.zip"

            payload = package_final_submission(
                root,
                root / "final",
                policy_path,
                archive_path,
                jpeg_quality=97,
                max_archive_bytes=100_000,
            )

            self.assertEqual(payload["jpeg_quality"], 97)
            self.assertLessEqual(payload["size_bytes"], 100_000)
            with zipfile.ZipFile(archive_path) as archive:
                with archive.open("HCM0249/0001.JPG") as handle, Image.open(handle) as image:
                    self.assertEqual(image.mode, "RGB")
                    self.assertEqual(image.size, (64, 48))

    def test_validate_policy_requires_explicit_scene_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed_root = root / "outputs/processed"
            (processed_root / "scene_a").mkdir(parents=True)
            (processed_root / "scene_b").mkdir(parents=True)
            policy_path = root / "policy.json"
            policy_path.write_text(
                json.dumps(
                    {
                        "pipeline_name": "phase2_real",
                        "final_scene_order": ["scene_a", "scene_b"],
                        "scenes": {
                            "scene_a": {"phase2_profile": "aa", "output_tag": "tag-a"},
                        },
                    }
                ),
                encoding="utf-8",
            )

            policy = load_policy(policy_path)

            with self.assertRaises(ValueError):
                validate_policy(policy, processed_root)

    def test_validate_policy_returns_scene_specs_for_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed_root = root / "outputs/processed"
            for scene in ("scene_a", "scene_b"):
                (processed_root / scene).mkdir(parents=True)
                (processed_root / scene / "manifest.json").write_text(
                    json.dumps({"scene_id": scene, "source_scene": scene}),
                    encoding="utf-8",
                )
            policy_path = root / "policy.json"
            policy_path.write_text(
                json.dumps(
                    {
                        "pipeline_name": "phase2_real",
                        "final_scene_order": ["scene_a", "scene_b"],
                        "scenes": {
                            "scene_a": {"phase2_profile": "aa", "output_tag": "tag-a"},
                            "scene_b": {"phase2_profile": "aa-no-mask", "output_tag": "tag-b"},
                        },
                    }
                ),
                encoding="utf-8",
            )

            policy = load_policy(policy_path)
            specs = validate_policy(policy, processed_root)

            self.assertEqual([item["scene_id"] for item in specs], ["scene_a", "scene_b"])

    def test_validate_policy_allows_scene_level_pipeline_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed_root = root / "outputs/processed"
            for scene in ("scene_a", "scene_b"):
                (processed_root / scene).mkdir(parents=True)
                (processed_root / scene / "manifest.json").write_text(
                    json.dumps({"scene_id": scene, "source_scene": scene}),
                    encoding="utf-8",
                )

            specs = validate_policy(
                {
                    "pipeline_name": "phase2_real",
                    "final_scene_order": ["scene_a", "scene_b"],
                    "scenes": {
                        "scene_a": {"output_tag": "phase2-aa-30k"},
                        "scene_b": {"pipeline_name": "big3dgs_gate", "output_tag": "phase2-a5000-big-30k"},
                    },
                },
                processed_root,
            )

            self.assertEqual(specs[0]["pipeline_name"], "phase2_real")
            self.assertEqual(specs[1]["pipeline_name"], "big3dgs_gate")

    def test_run_mixed_finalize_dry_run_validates_artifacts(self) -> None:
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
            Image.new("RGB", (4, 3), color=(10, 20, 30)).save(run_root / "renders/target/0001.png")

            policy_path = root / "policy.json"
            policy_path.write_text(
                json.dumps(
                    {
                        "pipeline_name": "phase2_real",
                        "final_scene_order": ["hcm0249_private"],
                        "scenes": {
                            "hcm0249_private": {"phase2_profile": "aa", "output_tag": "phase2-aa-30k"},
                        },
                    }
                ),
                encoding="utf-8",
            )

            payload = run_mixed_finalize(
                project_root=root,
                final_dir=root / "final",
                policy_path=policy_path,
                pipeline_name="phase2_real",
                scene_id=None,
                dry_run=True,
            )

            self.assertEqual(payload["status"], "validated")
            self.assertEqual(payload["scene_count"], 1)
            self.assertEqual(payload["scenes"][0]["actual_target_count"], 1)

    def test_run_mixed_finalize_requires_matching_pipeline_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed_scene = root / "outputs/processed/scene_a"
            processed_scene.mkdir(parents=True, exist_ok=True)
            (processed_scene / "manifest.json").write_text(
                json.dumps({"scene_id": "scene_a", "source_scene": "scene_a"}),
                encoding="utf-8",
            )
            policy_path = root / "policy.json"
            policy_path.write_text(
                json.dumps(
                    {
                        "pipeline_name": "phase2_real",
                        "final_scene_order": ["scene_a"],
                        "scenes": {"scene_a": {"output_tag": "tag-a"}},
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                run_mixed_finalize(
                    project_root=root,
                    final_dir=root / "final",
                    policy_path=policy_path,
                    pipeline_name="phase1_real",
                    scene_id=None,
                    dry_run=True,
                )

    def test_cli_prints_json_for_dry_run(self) -> None:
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
            Image.new("RGB", (4, 3), color=(10, 20, 30)).save(run_root / "renders/target/0001.png")
            policy_path = root / "policy.json"
            policy_path.write_text(
                json.dumps(
                    {
                        "pipeline_name": "phase2_real",
                        "final_scene_order": ["hcm0249_private"],
                        "scenes": {
                            "hcm0249_private": {"phase2_profile": "aa", "output_tag": "phase2-aa-30k"},
                        },
                    }
                ),
                encoding="utf-8",
            )

            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/finalize_mixed_submission.py",
                    "--project-root",
                    str(root),
                    "--final-dir",
                    "final",
                    "--policy-path",
                    str(policy_path),
                    "--dry-run",
                ],
                cwd=Path(__file__).resolve().parents[1],
                check=True,
                capture_output=True,
                text=True,
                env={"PYTHONPATH": "src"},
            )

            payload = json.loads(result.stdout)
            self.assertEqual(payload["status"], "validated")


if __name__ == "__main__":
    unittest.main()
