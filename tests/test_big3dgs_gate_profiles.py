from __future__ import annotations

import unittest
from pathlib import Path

from aerial_bts_nvs.pipelines.phase1_real.prepare_env_gsplat import get_safe_profile_settings
from aerial_bts_nvs.pipelines.big3dgs_gate.profiles import (
    build_gate_profile,
    passes_metric_gate,
    profile_discovery_command,
)


class Big3DGSGateProfilesTest(unittest.TestCase):
    def test_a5000_safe_profile_uses_more_jobs_and_eval_off(self) -> None:
        settings = get_safe_profile_settings("a5000-24gb", max_num_iterations=2000, max_jobs=None)

        self.assertEqual(settings["name"], "a5000-24gb")
        self.assertEqual(settings["max_jobs"], 4)
        self.assertEqual(settings["max_num_iterations"], 2000)
        self.assertEqual(settings["steps_per_eval_image"], 2001)
        self.assertEqual(settings["steps_per_eval_all_images"], 2001)

    def test_local_big_smoke_profile_is_reduced_and_new(self) -> None:
        profile = build_gate_profile(
            profile_name="local-4060-big-smoke",
            max_num_iterations=2000,
            output_tag="phase2-local-big-smoke-2k",
        )

        self.assertEqual(profile.hardware_profile, "4060-laptop")
        self.assertEqual(profile.max_num_iterations, 2000)
        self.assertEqual(profile.output_tag, "phase2-local-big-smoke-2k")
        self.assertIn("--pipeline.model.num-downscales", profile.extra_train_args)
        self.assertIn("--pipeline.model.stop-screen-size-at", profile.extra_train_args)
        self.assertIn("--pipeline.model.stop-split-at", profile.extra_train_args)
        self.assertIn("--pipeline.model.sh-degree", profile.extra_train_args)

    def test_a5000_big_profile_uses_a5000_safe_profile(self) -> None:
        profile = build_gate_profile(
            profile_name="a5000-big",
            max_num_iterations=30000,
            output_tag="phase2-a5000-big-30k",
        )

        self.assertEqual(profile.hardware_profile, "a5000-24gb")
        self.assertEqual(profile.max_jobs, 4)
        self.assertEqual(profile.output_tag, "phase2-a5000-big-30k")
        self.assertIn("--pipeline.model.num-downscales", profile.extra_train_args)
        self.assertIn("0", profile.extra_train_args)

    def test_profile_discovery_command_uses_splatfacto_help(self) -> None:
        command = profile_discovery_command(Path("/opt/conda/bin/ns-train"))

        self.assertEqual(command, ["/opt/conda/bin/ns-train", "splatfacto", "--help"])

    def test_metric_gate_requires_lpips_proxy_not_worse(self) -> None:
        control = {"psnr": 20.0, "ssim": 0.9000, "lpips_proxy": 0.0300}
        candidate = {"psnr": 20.5, "ssim": 0.9050, "lpips_proxy": 0.0320}

        decision = passes_metric_gate(control, candidate)

        self.assertFalse(decision.passed)
        self.assertEqual(decision.reason, "lpips_proxy_regression")

    def test_metric_gate_passes_on_psnr_with_lpips_proxy_safe(self) -> None:
        control = {"psnr": 20.0, "ssim": 0.9000, "lpips_proxy": 0.0300}
        candidate = {"psnr": 20.25, "ssim": 0.9005, "lpips_proxy": 0.0305}

        decision = passes_metric_gate(control, candidate)

        self.assertTrue(decision.passed)
        self.assertEqual(decision.reason, "metric_win")

    def test_metric_gate_rejects_no_clear_win(self) -> None:
        control = {"psnr": 20.0, "ssim": 0.9000, "lpips_proxy": 0.0300}
        candidate = {"psnr": 20.05, "ssim": 0.9010, "lpips_proxy": 0.0300}

        decision = passes_metric_gate(control, candidate)

        self.assertFalse(decision.passed)
        self.assertEqual(decision.reason, "no_clear_win")

    def test_metric_gate_rejects_missing_candidate_lpips_proxy(self) -> None:
        control = {"psnr": 20.0, "ssim": 0.9000, "lpips_proxy": 0.0300}
        candidate = {"psnr": 20.5, "ssim": 0.9050}

        decision = passes_metric_gate(control, candidate)

        self.assertFalse(decision.passed)
        self.assertEqual(decision.reason, "missing_metric")

    def test_metric_gate_rejects_missing_control_metric(self) -> None:
        control = {"ssim": 0.9000, "lpips_proxy": 0.0300}
        candidate = {"psnr": 20.5, "ssim": 0.9050, "lpips_proxy": 0.0300}

        decision = passes_metric_gate(control, candidate)

        self.assertFalse(decision.passed)
        self.assertEqual(decision.reason, "missing_metric")


if __name__ == "__main__":
    unittest.main()
