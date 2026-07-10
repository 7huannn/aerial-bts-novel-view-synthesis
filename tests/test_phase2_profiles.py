from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aerial_bts_nvs.pipelines.phase2_real.runner_splatfacto import (
    BREAKOUT_LOCAL_SMOKE_OUTPUT_TAG,
    BREAKOUT_LOCAL_SMOKE_PROFILE,
    BREAKOUT_10K_MAX_ITERS,
    BREAKOUT_PILOT_MAX_ITERS,
    BREAKOUT_ROI_GEOMETRY_PROFILE,
    BREAKOUT_ROI_JOINT_MAX_REFINEMENT_ITERS,
    BREAKOUT_ROI_JOINT_4K_MAX_REFINEMENT_ITERS,
    BREAKOUT_ROI_JOINT_PROFILE,
    BREAKOUT_SUBJECT_CENTRIC_PROFILE,
    PHASE2_PROFILES,
    resolve_phase2_profile,
    resolve_phase2_requested_iterations,
    run_phase2_real,
    validate_phase2_real_request,
)


class Phase2ProfilesTest(unittest.TestCase):
    def test_new_nomask_profiles_keep_masks_disabled(self) -> None:
        for name in (
            "aa-no-mask-lessdown",
            "aa-no-mask-fps-lessdown",
            "aa-no-mask-bilateral-lessdown",
        ):
            with self.subTest(profile=name):
                self.assertIn(name, PHASE2_PROFILES)
                self.assertFalse(PHASE2_PROFILES[name]["use_masks"])

    def test_lessdown_profile_matches_known_good_resolution_knobs(self) -> None:
        args = PHASE2_PROFILES["aa-no-mask-lessdown"]["extra_train_args"]
        self.assertIn("--pipeline.model.num-downscales", args)
        self.assertIn("1", args)
        self.assertIn("--pipeline.model.resolution-schedule", args)
        self.assertIn("1500", args)

    def test_breakout_local_smoke_profile_keeps_masks_disabled(self) -> None:
        self.assertIn(BREAKOUT_LOCAL_SMOKE_PROFILE, PHASE2_PROFILES)
        self.assertFalse(PHASE2_PROFILES[BREAKOUT_LOCAL_SMOKE_PROFILE]["use_masks"])

    def test_breakout_subject_centric_profile_exposes_feature_flags(self) -> None:
        profile = resolve_phase2_profile(BREAKOUT_SUBJECT_CENTRIC_PROFILE, 500)
        self.assertFalse(profile["use_masks"])
        self.assertTrue(profile["use_absgrad"])
        self.assertEqual(profile["feature_flags"]["use_splatfacto_big"], True)
        self.assertEqual(profile["feature_flags"]["use_quality_cull"], True)
        self.assertEqual(profile["feature_flags"]["use_roi_crop_sampling"], True)
        self.assertEqual(profile["feature_flags"]["use_roi_losses"], False)
        args = profile["extra_train_args"]
        self.assertEqual(args[:2], ["--pipeline.model.rasterize-mode", "classic"])
        self.assertIn("--pipeline.model.cull-alpha-thresh", args)
        self.assertIn("0.005", args)
        self.assertIn("--pipeline.model.use-scale-regularization", args)
        self.assertIn("--pipeline.model.stop-screen-size-at", args)
        self.assertIn("500", args)

    def test_breakout_subject_centric_profile_uses_requested_iteration_cap(self) -> None:
        args = resolve_phase2_profile(BREAKOUT_SUBJECT_CENTRIC_PROFILE, 400)["extra_train_args"]
        stop_idx = args.index("--pipeline.model.stop-screen-size-at")
        split_idx = args.index("--pipeline.model.stop-split-at")
        self.assertEqual(args[stop_idx + 1], "500")
        self.assertEqual(args[split_idx + 1], "500")

    def test_breakout_subject_centric_profile_scales_schedule_for_pilot(self) -> None:
        args = resolve_phase2_profile(BREAKOUT_SUBJECT_CENTRIC_PROFILE, 3000)["extra_train_args"]
        res_idx = args.index("--pipeline.model.resolution-schedule")
        stop_idx = args.index("--pipeline.model.stop-screen-size-at")
        split_idx = args.index("--pipeline.model.stop-split-at")
        self.assertEqual(args[res_idx + 1], "500")
        self.assertEqual(args[stop_idx + 1], "3000")
        self.assertEqual(args[split_idx + 1], "3000")

    def test_breakout_roi_joint_profile_exposes_mixed_sampling_and_roi_losses(self) -> None:
        profile = resolve_phase2_profile(BREAKOUT_ROI_JOINT_PROFILE, 2000)
        self.assertTrue(profile["use_masks"])
        self.assertEqual(profile["method_name"], BREAKOUT_ROI_JOINT_PROFILE)
        args = profile["extra_train_args"]
        mode_idx = args.index("--checkpoint-load-mode")
        self.assertEqual(args[mode_idx + 1], "model-only-refinement")
        self.assertIn("--pipeline.datamanager.use-mixed-roi-training", args)
        self.assertIn("--pipeline.model.use-roi-l1-loss", args)
        self.assertIn("--pipeline.model.use-roi-ssim-loss", args)
        self.assertIn("--pipeline.model.use-roi-edge-loss", args)

    def test_breakout_roi_geometry_profile_is_separate_and_preserves_joint_settings(self) -> None:
        joint = resolve_phase2_profile(BREAKOUT_ROI_JOINT_PROFILE, 2000)
        geometry = resolve_phase2_profile(BREAKOUT_ROI_GEOMETRY_PROFILE, 2000)
        self.assertEqual(geometry["method_name"], BREAKOUT_ROI_GEOMETRY_PROFILE)
        self.assertEqual(geometry["feature_flags"]["full_frame_sample_fraction"], 0.65)
        self.assertEqual(geometry["feature_flags"]["roi_crop_sample_fraction"], 0.35)
        self.assertTrue(geometry["feature_flags"]["use_roi_geometry_updates"])
        self.assertTrue(geometry["feature_flags"]["use_roi_densification"])
        self.assertTrue(geometry["feature_flags"]["preserve_source_gaussians"])
        self.assertTrue(joint["feature_flags"]["freeze_densification_during_roi_refine"])
        self.assertNotIn("use_roi_geometry_updates", joint["feature_flags"])

    def test_existing_aa_profile_remains_unchanged_by_roi_joint_addition(self) -> None:
        args = resolve_phase2_profile("aa", 2000)["extra_train_args"]
        self.assertEqual(args, ["--pipeline.model.rasterize-mode", "antialiased"])

    def test_breakout_local_smoke_guard_blocks_large_iteration_counts(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "capped at 500 iterations"):
                validate_phase2_real_request(
                    phase2_profile=BREAKOUT_LOCAL_SMOKE_PROFILE,
                    max_num_iterations=501,
                    output_tag=BREAKOUT_LOCAL_SMOKE_OUTPUT_TAG,
                    safe_profile="4060-laptop",
                )

    def test_breakout_local_smoke_guard_allows_local_safe_smoke(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            validate_phase2_real_request(
                phase2_profile=BREAKOUT_LOCAL_SMOKE_PROFILE,
                max_num_iterations=500,
                output_tag=BREAKOUT_LOCAL_SMOKE_OUTPUT_TAG,
                safe_profile="4060-laptop",
            )

    def test_phase2_real_guard_blocks_server_profile_without_override(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "non-local safe profiles"):
                validate_phase2_real_request(
                    phase2_profile="aa-no-mask",
                    max_num_iterations=500,
                    output_tag="breakout-local-smoke-v0",
                    safe_profile="a5000-24gb",
                )

    def test_breakout_subject_centric_pilot_guard_blocks_without_override(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "ALLOW_BREAKOUT_PILOT=1"):
                validate_phase2_real_request(
                    phase2_profile=BREAKOUT_SUBJECT_CENTRIC_PROFILE,
                    max_num_iterations=3000,
                    output_tag="breakout-subject-centric-v1-hcm0249-3k-a",
                    safe_profile="4060-laptop",
                )

    def test_breakout_subject_centric_pilot_guard_allows_local_safe_pilot(self) -> None:
        with patch.dict("os.environ", {"ALLOW_BREAKOUT_PILOT": "1"}, clear=True):
            validate_phase2_real_request(
                phase2_profile=BREAKOUT_SUBJECT_CENTRIC_PROFILE,
                max_num_iterations=BREAKOUT_PILOT_MAX_ITERS,
                output_tag="breakout-subject-centric-v1-hcm0249-3k-a",
                safe_profile="4060-laptop",
            )

    def test_breakout_subject_centric_pilot_guard_rejects_10k_without_override(self) -> None:
        with patch.dict("os.environ", {"ALLOW_BREAKOUT_PILOT": "1", "ALLOW_FULL_TRAIN": "1"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "ALLOW_BREAKOUT_10K=1"):
                validate_phase2_real_request(
                    phase2_profile=BREAKOUT_SUBJECT_CENTRIC_PROFILE,
                    max_num_iterations=BREAKOUT_10K_MAX_ITERS,
                    output_tag="breakout-subject-centric-v1-hcm0249-3k-a",
                    safe_profile="4060-laptop",
                )

    def test_breakout_subject_centric_pilot_guard_allows_10k_with_override(self) -> None:
        with patch.dict(
            "os.environ",
            {"ALLOW_BREAKOUT_PILOT": "1", "ALLOW_BREAKOUT_10K": "1"},
            clear=True,
        ):
            validate_phase2_real_request(
                phase2_profile=BREAKOUT_SUBJECT_CENTRIC_PROFILE,
                max_num_iterations=BREAKOUT_10K_MAX_ITERS,
                output_tag="breakout-subject-centric-v1-hcm0249-10k-a",
                safe_profile="4060-laptop",
            )

    def test_breakout_subject_centric_pilot_guard_blocks_above_10k(self) -> None:
        with patch.dict(
            "os.environ",
            {"ALLOW_BREAKOUT_PILOT": "1", "ALLOW_BREAKOUT_10K": "1"},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, str(BREAKOUT_10K_MAX_ITERS)):
                validate_phase2_real_request(
                    phase2_profile=BREAKOUT_SUBJECT_CENTRIC_PROFILE,
                    max_num_iterations=BREAKOUT_10K_MAX_ITERS + 1,
                    output_tag="breakout-subject-centric-v1-hcm0249-10k-a",
                    safe_profile="4060-laptop",
                )

    def test_breakout_subject_centric_pilot_guard_blocks_non_local_safe_profile(self) -> None:
        with patch.dict(
            "os.environ",
            {"ALLOW_BREAKOUT_PILOT": "1", "ALLOW_BREAKOUT_10K": "1"},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "non-local safe profiles"):
                validate_phase2_real_request(
                    phase2_profile=BREAKOUT_SUBJECT_CENTRIC_PROFILE,
                    max_num_iterations=BREAKOUT_10K_MAX_ITERS,
                    output_tag="breakout-subject-centric-v1-hcm0249-10k-a",
                    safe_profile="a5000-24gb",
                )

    def test_breakout_roi_joint_guard_requires_pilot_override_above_500(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "ALLOW_BREAKOUT_PILOT=1"):
                validate_phase2_real_request(
                    phase2_profile=BREAKOUT_ROI_JOINT_PROFILE,
                    max_num_iterations=2000,
                    output_tag="breakout-roi-joint-v1-hcm0249-2k-a",
                    safe_profile="4060-laptop",
                )

    def test_breakout_roi_joint_guard_allows_local_safe_pilot(self) -> None:
        with patch.dict("os.environ", {"ALLOW_BREAKOUT_PILOT": "1"}, clear=True):
            validate_phase2_real_request(
                phase2_profile=BREAKOUT_ROI_JOINT_PROFILE,
                max_num_iterations=2000,
                output_tag="breakout-roi-joint-v1-hcm0249-2k-a",
                safe_profile="4060-laptop",
            )

    def test_breakout_roi_joint_guard_blocks_above_2k(self) -> None:
        with patch.dict("os.environ", {"ALLOW_BREAKOUT_PILOT": "1"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "capped at 2000"):
                validate_phase2_real_request(
                    phase2_profile=BREAKOUT_ROI_JOINT_PROFILE,
                    max_num_iterations=BREAKOUT_ROI_JOINT_MAX_REFINEMENT_ITERS + 1,
                    output_tag="breakout-roi-joint-v1-hcm0249-2k-a",
                    safe_profile="4060-laptop",
                )

    def test_breakout_roi_joint_guard_allows_4k_with_dedicated_override(self) -> None:
        with patch.dict(
            "os.environ",
            {"ALLOW_BREAKOUT_PILOT": "1", "ALLOW_BREAKOUT_4K": "1"},
            clear=True,
        ):
            validate_phase2_real_request(
                phase2_profile=BREAKOUT_ROI_JOINT_PROFILE,
                max_num_iterations=BREAKOUT_ROI_JOINT_4K_MAX_REFINEMENT_ITERS,
                output_tag="breakout-roi-joint-v1-hcm0249-4k-a",
                safe_profile="4060-laptop",
            )

    def test_breakout_roi_joint_guard_blocks_4k_without_dedicated_override(self) -> None:
        with patch.dict("os.environ", {"ALLOW_BREAKOUT_PILOT": "1"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "ALLOW_BREAKOUT_4K=1"):
                validate_phase2_real_request(
                    phase2_profile=BREAKOUT_ROI_JOINT_PROFILE,
                    max_num_iterations=BREAKOUT_ROI_JOINT_4K_MAX_REFINEMENT_ITERS,
                    output_tag="breakout-roi-joint-v1-hcm0249-4k-a",
                    safe_profile="4060-laptop",
                )

    def test_breakout_roi_joint_guard_blocks_above_4k(self) -> None:
        with patch.dict(
            "os.environ",
            {"ALLOW_BREAKOUT_PILOT": "1", "ALLOW_BREAKOUT_4K": "1"},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "capped at 4000"):
                validate_phase2_real_request(
                    phase2_profile=BREAKOUT_ROI_JOINT_PROFILE,
                    max_num_iterations=BREAKOUT_ROI_JOINT_4K_MAX_REFINEMENT_ITERS + 1,
                    output_tag="breakout-roi-joint-v1-hcm0249-4k-a",
                    safe_profile="4060-laptop",
                )

    def test_breakout_roi_joint_guard_blocks_non_local_safe_profile(self) -> None:
        with patch.dict("os.environ", {"ALLOW_BREAKOUT_PILOT": "1"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "non-local safe profiles"):
                validate_phase2_real_request(
                    phase2_profile=BREAKOUT_ROI_JOINT_PROFILE,
                    max_num_iterations=2000,
                    output_tag="breakout-roi-joint-v1-hcm0249-2k-a",
                    safe_profile="a5000-24gb",
                )

    def test_breakout_roi_geometry_guard_requires_both_overrides(self) -> None:
        for environment, expected in [({}, "ALLOW_BREAKOUT_PILOT=1"), ({"ALLOW_BREAKOUT_PILOT": "1"}, "ALLOW_BREAKOUT_GEOMETRY=1")]:
            with self.subTest(environment=environment):
                with patch.dict("os.environ", environment, clear=True):
                    with self.assertRaisesRegex(RuntimeError, expected):
                        validate_phase2_real_request(
                            phase2_profile=BREAKOUT_ROI_GEOMETRY_PROFILE,
                            max_num_iterations=2000,
                            output_tag="breakout-roi-geometry-v1-hcm0249-2k-a",
                            safe_profile="4060-laptop",
                        )

    def test_breakout_roi_geometry_guard_allows_2k_local_pilot(self) -> None:
        with patch.dict(
            "os.environ",
            {"ALLOW_BREAKOUT_PILOT": "1", "ALLOW_BREAKOUT_GEOMETRY": "1"},
            clear=True,
        ):
            validate_phase2_real_request(
                phase2_profile=BREAKOUT_ROI_GEOMETRY_PROFILE,
                max_num_iterations=2000,
                output_tag="breakout-roi-geometry-v1-hcm0249-2k-a",
                safe_profile="4060-laptop",
            )

    def test_breakout_roi_geometry_guard_blocks_above_2k(self) -> None:
        with patch.dict(
            "os.environ",
            {"ALLOW_BREAKOUT_PILOT": "1", "ALLOW_BREAKOUT_GEOMETRY": "1"},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "capped at 2000"):
                validate_phase2_real_request(
                    phase2_profile=BREAKOUT_ROI_GEOMETRY_PROFILE,
                    max_num_iterations=2001,
                    output_tag="breakout-roi-geometry-v1-hcm0249-2k-a",
                    safe_profile="4060-laptop",
                )

    def test_breakout_roi_geometry_guard_blocks_server_even_with_server_override(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "ALLOW_BREAKOUT_PILOT": "1",
                "ALLOW_BREAKOUT_GEOMETRY": "1",
                "ALLOW_SERVER_PROFILE": "1",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "4060-laptop"):
                validate_phase2_real_request(
                    phase2_profile=BREAKOUT_ROI_GEOMETRY_PROFILE,
                    max_num_iterations=2000,
                    output_tag="breakout-roi-geometry-v1-hcm0249-2k-a",
                    safe_profile="a5000-24gb",
                )

    def test_breakout_roi_joint_refuses_to_overwrite_existing_run_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root = Path(tmp)
            run_root = project_root / "outputs/runs/scene_a/phase2_real/breakout-roi-joint-v1-hcm0249-2k-a"
            run_root.mkdir(parents=True, exist_ok=True)
            with patch.dict("os.environ", {"ALLOW_BREAKOUT_PILOT": "1"}, clear=True):
                with patch("aerial_bts_nvs.pipelines.phase2_real.runner_splatfacto.run_splatfacto_pipeline"):
                    with self.assertRaisesRegex(FileExistsError, "refuses to overwrite"):
                        run_phase2_real(
                            project_root=project_root,
                            scene_id="scene_a",
                            ns_python=Path("/tmp/python"),
                            max_num_iterations=2000,
                            output_tag="breakout-roi-joint-v1-hcm0249-2k-a",
                            skip_train=True,
                            skip_prepare=True,
                            safe_profile="4060-laptop",
                            max_jobs=1,
                            phase2_profile=BREAKOUT_ROI_JOINT_PROFILE,
                            baseline_output_tag="phase1-real-qfix-10k",
                            base_output_tag="phase2-aa-control-splitfix-30k",
                        )

    def test_breakout_roi_geometry_refuses_to_overwrite_existing_run_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root = Path(tmp)
            run_root = project_root / "outputs/runs/scene_a/phase2_real/breakout-roi-geometry-v1-hcm0249-2k-a"
            run_root.mkdir(parents=True)
            with patch.dict(
                "os.environ",
                {"ALLOW_BREAKOUT_PILOT": "1", "ALLOW_BREAKOUT_GEOMETRY": "1"},
                clear=True,
            ):
                with self.assertRaisesRegex(FileExistsError, "refuses to overwrite"):
                    run_phase2_real(
                        project_root=project_root,
                        scene_id="scene_a",
                        ns_python=Path("/tmp/python"),
                        max_num_iterations=2000,
                        output_tag="breakout-roi-geometry-v1-hcm0249-2k-a",
                        skip_train=True,
                        skip_prepare=True,
                        safe_profile="4060-laptop",
                        max_jobs=1,
                        phase2_profile=BREAKOUT_ROI_GEOMETRY_PROFILE,
                        baseline_output_tag="phase1-real-qfix-10k",
                        base_output_tag="phase2-aa-control-splitfix-30k",
                    )

    def test_refinement_num_iterations_overrides_generic_iteration_arg_for_roi_joint(self) -> None:
        resolved = resolve_phase2_requested_iterations(
            phase2_profile=BREAKOUT_ROI_JOINT_PROFILE,
            max_num_iterations=999,
            refinement_num_iterations=12,
        )
        self.assertEqual(resolved, 12)

    def test_refinement_num_iterations_supports_roi_geometry(self) -> None:
        self.assertEqual(
            resolve_phase2_requested_iterations(
                phase2_profile=BREAKOUT_ROI_GEOMETRY_PROFILE,
                max_num_iterations=999,
                refinement_num_iterations=20,
            ),
            20,
        )

    def test_refinement_num_iterations_is_rejected_for_other_profiles(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "only supported"):
            resolve_phase2_requested_iterations(
                phase2_profile="aa",
                max_num_iterations=999,
                refinement_num_iterations=12,
            )


if __name__ == "__main__":
    unittest.main()
