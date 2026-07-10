from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.eval_roi_and_provenance import compare_runs, evaluate_single_run, recommend_tag, resolve_roi


class EvalRoiAndProvenanceTest(unittest.TestCase):
    def test_resolve_roi_prefers_frame_override(self) -> None:
        roi_manifest = {
            "scene_a": {
                "default_roi": [10, 20, 30, 40],
                "heldout": {"frame_001": [50, 60, 70, 80]},
            }
        }

        self.assertEqual(resolve_roi(roi_manifest, "scene_a", "heldout", "frame_001"), (50, 60, 70, 80))
        self.assertEqual(resolve_roi(roi_manifest, "scene_a", "heldout", "frame_999"), (10, 20, 30, 40))

    def test_resolve_roi_fails_when_scene_has_no_roi(self) -> None:
        with self.assertRaises(ValueError):
            resolve_roi({}, "scene_a", "heldout", "frame_001")

    def test_evaluate_single_run_writes_reports_and_falls_back_to_white_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_root = root / "outputs/processed/scene_a"
            (scene_root / "undistorted").mkdir(parents=True, exist_ok=True)
            gt_path = scene_root / "undistorted/frame_001.png"
            Image.new("RGB", (8, 6), color=(50, 100, 150)).save(gt_path)
            (scene_root / "manifest.json").write_text(
                json.dumps(
                    {
                        "scene_id": "scene_a",
                        "source_scene": str(root / "VAI_NVS_DATA/scene_a"),
                        "frames": [
                            {
                                "frame_id": "frame_001",
                                "split": "heldout",
                                "image_path": "undistorted/frame_001.png",
                                "mask_path": "masks/missing_mask.png",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            run_root = root / "outputs/runs/scene_a/phase2_real/tag-a/03_render_eval"
            (run_root / "renders/heldout").mkdir(parents=True, exist_ok=True)
            (run_root / "renders/target").mkdir(parents=True, exist_ok=True)
            (run_root / "validation").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), color=(50, 100, 150)).save(run_root / "renders/heldout/frame_001.png")
            for name in ("0001.png", "0002.png", "0003.png"):
                Image.new("RGB", (8, 6), color=(10, 20, 30)).save(run_root / "renders/target" / name)
            (run_root / "validation/render_metrics.json").write_text(
                json.dumps(
                    {
                        "metrics": {
                            "heldout": {"psnr": 21.0, "ssim": 0.91, "lpips_proxy": 0.05},
                            "heldout_full_frame": {"psnr": 20.8, "ssim": 0.905, "lpips_proxy": 0.051},
                            "heldout_masked": {"psnr": 21.0, "ssim": 0.91, "lpips_proxy": 0.05},
                        }
                    }
                ),
                encoding="utf-8",
            )

            policy_path = root / "policy.json"
            policy_path.write_text(
                json.dumps(
                    {
                        "pipeline_name": "phase2_real",
                        "final_scene_order": ["scene_a"],
                        "scenes": {"scene_a": {"phase2_profile": "aa", "output_tag": "tag-a"}},
                    }
                ),
                encoding="utf-8",
            )
            roi_manifest_path = root / "roi_manifest.json"
            roi_manifest_path.write_text(
                json.dumps({"scene_a": {"default_roi": [1, 1, 4, 3], "heldout": {}, "target": {}}}),
                encoding="utf-8",
            )

            payload = evaluate_single_run(
                project_root=root,
                scene_id="scene_a",
                pipeline_name="phase2_real",
                output_tag="tag-a",
                policy_path=policy_path,
                roi_manifest_path=roi_manifest_path,
            )

            self.assertEqual(payload["frame_count_with_roi"], 1)
            self.assertEqual(payload["num_target_images"], 3)
            self.assertIn("sample_hashes", payload)
            self.assertIn("heldout_render_set_sha256", payload)
            self.assertIn("heldout_full_frame_eval", payload)
            self.assertIn("heldout_masked_eval", payload)
            self.assertEqual(payload["metric_sources"]["lpips"], "proxy_mean_absolute_error_only")
            self.assertEqual(payload["metric_sources"]["dists"], "proxy_mean_absolute_error_only")
            self.assertEqual(payload["verdict"]["status"], "needs-human-review")
            self.assertTrue(payload["roi_montage_path"])
            self.assertTrue(Path(payload["roi_montage_path"]).exists())
            self.assertTrue(Path(payload["per_frame"][0]["artifacts"]["compare"]).exists())
            self.assertTrue((run_root.parent / "quality_lab/provenance.json").exists())
            self.assertTrue((run_root.parent / "quality_lab/roi_metrics.json").exists())
            self.assertTrue((run_root.parent / "quality_lab/summary.md").exists())

            original_hash = payload["heldout_render_set_sha256"]
            Image.new("RGB", (8, 6), color=(80, 100, 150)).save(run_root / "renders/heldout/frame_001.png")
            refreshed = evaluate_single_run(
                project_root=root,
                scene_id="scene_a",
                pipeline_name="phase2_real",
                output_tag="tag-a",
                policy_path=policy_path,
                roi_manifest_path=roi_manifest_path,
            )
            self.assertNotEqual(refreshed["heldout_render_set_sha256"], original_hash)
            self.assertLess(refreshed["heldout_roi"]["psnr"], payload["heldout_roi"]["psnr"])

    def test_evaluate_single_run_fails_when_no_heldout_roi_frames_are_evaluated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_root = root / "outputs/processed/scene_a"
            (scene_root / "undistorted").mkdir(parents=True, exist_ok=True)
            gt_path = scene_root / "undistorted/frame_001.png"
            Image.new("RGB", (8, 6), color=(50, 100, 150)).save(gt_path)
            mask_path = scene_root / "masks/frame_001_mask.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (8, 6), color=255).save(mask_path)
            (scene_root / "manifest.json").write_text(
                json.dumps(
                    {
                        "scene_id": "scene_a",
                        "source_scene": str(root / "VAI_NVS_DATA/scene_a"),
                        "frames": [
                            {
                                "frame_id": "frame_001",
                                "split": "train",
                                "image_path": "undistorted/frame_001.png",
                                "mask_path": "masks/frame_001_mask.png",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            run_root = root / "outputs/runs/scene_a/phase2_real/tag-a/03_render_eval"
            (run_root / "renders/heldout").mkdir(parents=True, exist_ok=True)
            (run_root / "renders/target").mkdir(parents=True, exist_ok=True)
            (run_root / "validation").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), color=(10, 20, 30)).save(run_root / "renders/target/0001.png")
            (run_root / "validation/render_metrics.json").write_text(
                json.dumps(
                    {
                        "metrics": {
                            "heldout": {"psnr": 21.0, "ssim": 0.91, "lpips_proxy": 0.05},
                            "heldout_full_frame": {"psnr": 20.8, "ssim": 0.905, "lpips_proxy": 0.051},
                            "heldout_masked": {"psnr": 21.0, "ssim": 0.91, "lpips_proxy": 0.05},
                        }
                    }
                ),
                encoding="utf-8",
            )

            policy_path = root / "policy.json"
            policy_path.write_text(
                json.dumps(
                    {
                        "pipeline_name": "phase2_real",
                        "final_scene_order": ["scene_a"],
                        "scenes": {"scene_a": {"phase2_profile": "aa", "output_tag": "tag-a"}},
                    }
                ),
                encoding="utf-8",
            )
            roi_manifest_path = root / "roi_manifest.json"
            roi_manifest_path.write_text(
                json.dumps({"scene_a": {"default_roi": [1, 1, 4, 3], "heldout": {}, "target": {}}}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "no heldout ROI frames"):
                evaluate_single_run(
                    project_root=root,
                    scene_id="scene_a",
                    pipeline_name="phase2_real",
                    output_tag="tag-a",
                    policy_path=policy_path,
                    roi_manifest_path=roi_manifest_path,
                )

    def test_evaluate_single_run_fails_cleanly_when_roi_scene_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_root = root / "outputs/processed/scene_a"
            (scene_root / "undistorted").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), color=(50, 100, 150)).save(scene_root / "undistorted/frame_001.png")
            (scene_root / "manifest.json").write_text(
                json.dumps(
                    {
                        "scene_id": "scene_a",
                        "source_scene": str(root / "VAI_NVS_DATA/scene_a"),
                        "frames": [
                            {
                                "frame_id": "frame_001",
                                "split": "heldout",
                                "image_path": "undistorted/frame_001.png",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            run_root = root / "outputs/runs/scene_a/phase2_real/tag-a/03_render_eval"
            (run_root / "renders/heldout").mkdir(parents=True, exist_ok=True)
            (run_root / "renders/target").mkdir(parents=True, exist_ok=True)
            (run_root / "validation").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), color=(50, 100, 150)).save(run_root / "renders/heldout/frame_001.png")
            Image.new("RGB", (8, 6), color=(10, 20, 30)).save(run_root / "renders/target/0001.png")
            (run_root / "validation/render_metrics.json").write_text(
                json.dumps(
                    {
                        "metrics": {
                            "heldout": {"psnr": 21.0, "ssim": 0.91, "lpips_proxy": 0.05},
                            "heldout_full_frame": {"psnr": 20.8, "ssim": 0.905, "lpips_proxy": 0.051},
                        }
                    }
                ),
                encoding="utf-8",
            )
            policy_path = root / "policy.json"
            policy_path.write_text(
                json.dumps(
                    {
                        "pipeline_name": "phase2_real",
                        "final_scene_order": ["scene_a"],
                        "scenes": {"scene_a": {"phase2_profile": "aa", "output_tag": "tag-a"}},
                    }
                ),
                encoding="utf-8",
            )
            roi_manifest_path = root / "roi_manifest.json"
            roi_manifest_path.write_text(json.dumps({}), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Update optimize/roi_manifest.json"):
                evaluate_single_run(
                    project_root=root,
                    scene_id="scene_a",
                    pipeline_name="phase2_real",
                    output_tag="tag-a",
                    policy_path=policy_path,
                    roi_manifest_path=roi_manifest_path,
                )

    def test_compare_mode_prefers_roi_improvement_when_full_frame_close(self) -> None:
        base = {
            "heldout_full_frame": {"psnr": 25.0, "ssim": 0.95, "lpips_proxy": 0.04},
            "heldout_roi": {"psnr": 20.0, "ssim": 0.90, "lpips_proxy": 0.05},
            "output_tag": "tag-a",
        }
        candidate = {
            "heldout_full_frame": {"psnr": 24.98, "ssim": 0.949, "lpips_proxy": 0.0401},
            "heldout_roi": {"psnr": 20.5, "ssim": 0.91, "lpips_proxy": 0.045},
            "output_tag": "tag-b",
        }

        recommended, reason = recommend_tag(base, candidate)

        self.assertEqual(recommended, "tag-b")
        self.assertIn("ROI", reason)

    def test_compare_runs_writes_json_and_markdown_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_root = root / "outputs/processed/scene_a"
            (scene_root / "undistorted").mkdir(parents=True, exist_ok=True)
            (scene_root / "masks").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), color=(50, 100, 150)).save(scene_root / "undistorted/frame_001.png")
            Image.new("L", (8, 6), color=255).save(scene_root / "masks/frame_001_mask.png")
            (scene_root / "manifest.json").write_text(
                json.dumps(
                    {
                        "scene_id": "scene_a",
                        "source_scene": str(root / "VAI_NVS_DATA/scene_a"),
                        "frames": [
                            {
                                "frame_id": "frame_001",
                                "split": "heldout",
                                "image_path": "undistorted/frame_001.png",
                                "mask_path": "masks/frame_001_mask.png",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            for tag, heldout_color, heldout_psnr in (("tag-a", (50, 100, 150), 25.0), ("tag-b", (55, 105, 155), 24.98)):
                run_root = root / f"outputs/runs/scene_a/phase2_real/{tag}/03_render_eval"
                (run_root / "renders/heldout").mkdir(parents=True, exist_ok=True)
                (run_root / "renders/target").mkdir(parents=True, exist_ok=True)
                (run_root / "validation").mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 6), color=heldout_color).save(run_root / "renders/heldout/frame_001.png")
                for name in ("0001.png", "0002.png", "0003.png"):
                    Image.new("RGB", (8, 6), color=(10, 20, 30)).save(run_root / "renders/target" / name)
                (run_root / "validation/render_metrics.json").write_text(
                    json.dumps(
                        {
                            "metrics": {
                                "heldout": {"psnr": heldout_psnr, "ssim": 0.91, "lpips_proxy": 0.05},
                                "heldout_full_frame": {"psnr": heldout_psnr, "ssim": 0.91, "lpips_proxy": 0.05},
                                "heldout_masked": {"psnr": heldout_psnr + 0.2, "ssim": 0.915, "lpips_proxy": 0.048},
                            }
                        }
                    ),
                    encoding="utf-8",
                )

            policy_path = root / "policy.json"
            policy_path.write_text(
                json.dumps(
                    {
                        "pipeline_name": "phase2_real",
                        "final_scene_order": ["scene_a"],
                        "scenes": {"scene_a": {"phase2_profile": "aa", "output_tag": "tag-a"}},
                    }
                ),
                encoding="utf-8",
            )
            roi_manifest_path = root / "roi_manifest.json"
            roi_manifest_path.write_text(
                json.dumps({"scene_a": {"default_roi": [1, 1, 4, 3], "heldout": {}, "target": {}}}),
                encoding="utf-8",
            )

            payload = compare_runs(
                project_root=root,
                scene_id="scene_a",
                pipeline_name="phase2_real",
                output_tag_a="tag-a",
                output_tag_b="tag-b",
                policy_path=policy_path,
                roi_manifest_path=roi_manifest_path,
            )

            compare_root = root / "outputs/runs/scene_a/phase2_real/quality_lab_compares"
            self.assertEqual(payload["output_tag_a"], "tag-a")
            self.assertEqual(payload["output_tag_b"], "tag-b")
            self.assertIn(payload["verdict"]["status"], {"kill", "needs-human-review", "promote"})
            self.assertTrue((compare_root / "compare_tag-a__vs__tag-b.json").exists())
            self.assertTrue((compare_root / "compare_tag-a__vs__tag-b.md").exists())


if __name__ == "__main__":
    unittest.main()
