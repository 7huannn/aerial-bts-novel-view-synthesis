from __future__ import annotations

import random
import unittest

import torch

from aerial_bts_nvs.nerfstudio.breakout_roi_joint import (
    BreakoutRoiJointModel,
    MODEL_ONLY_REFINEMENT,
    REFINEMENT_LRS,
    adjust_intrinsics_for_crop,
    breakout_roi_joint_v1_method,
    choose_sample_mode,
    compute_roi_loss_terms,
    expand_roi_with_context,
    resolve_scene_train_rois,
    validate_sampling_fractions,
)


class _FakeSsim:
    def __call__(self, gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        return 1.0 - torch.abs(gt - pred).mean()


class BreakoutRoiJointHelpersTest(unittest.TestCase):
    def test_method_uses_model_only_loading_and_conservative_refinement_lrs(self) -> None:
        config = breakout_roi_joint_v1_method().config
        self.assertEqual(config.checkpoint_load_mode, MODEL_ONLY_REFINEMENT)
        for name, expected_lr in REFINEMENT_LRS.items():
            self.assertEqual(config.optimizers[name]["optimizer"].lr, expected_lr)

    def test_mixed_sampler_ratio_tracks_config(self) -> None:
        rng = random.Random(7)
        modes = [choose_sample_mode(0.65, 0.35, rng) for _ in range(1000)]
        roi_fraction = sum(mode == "roi" for mode in modes) / len(modes)
        self.assertGreater(roi_fraction, 0.30)
        self.assertLess(roi_fraction, 0.40)

    def test_validate_sampling_fractions_rejects_low_full_frame_fraction(self) -> None:
        with self.assertRaisesRegex(ValueError, ">= 0.50"):
            validate_sampling_fractions(0.49, 0.51)

    def test_resolve_scene_train_rois_uses_default_roi(self) -> None:
        roi_manifest = {
            "scene_a": {
                "default_roi": [10, 20, 30, 40],
                "train": {"frame_001": [1, 2, 3, 4]},
            }
        }
        resolved = resolve_scene_train_rois(roi_manifest, "scene_a", ["frame_001", "frame_002"])
        self.assertEqual(resolved["frame_001"], (1, 2, 3, 4))
        self.assertEqual(resolved["frame_002"], (10, 20, 30, 40))

    def test_resolve_scene_train_rois_fails_when_train_roi_is_missing(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing ROI"):
            resolve_scene_train_rois({"scene_a": {}}, "scene_a", ["frame_001"])

    def test_expand_roi_with_context_clamps_to_image_bounds(self) -> None:
        crop_rect, local_roi = expand_roi_with_context(100, 80, (70, 10, 20, 30), 1.5)
        self.assertEqual(crop_rect, (65, 2, 30, 45))
        self.assertEqual(local_roi, (5, 8, 20, 30))

    def test_adjust_intrinsics_for_crop_updates_principal_point(self) -> None:
        intrinsics = adjust_intrinsics_for_crop(
            width=100,
            height=80,
            fx=50.0,
            fy=40.0,
            cx=60.0,
            cy=30.0,
            crop_rect=(10, 5, 40, 30),
        )
        self.assertEqual(intrinsics["width"], 40)
        self.assertEqual(intrinsics["height"], 30)
        self.assertEqual(intrinsics["cx"], 50.0)
        self.assertEqual(intrinsics["cy"], 25.0)

    def test_roi_loss_is_zero_when_disabled(self) -> None:
        gt = torch.zeros((16, 16, 3), dtype=torch.float32)
        pred = torch.ones((16, 16, 3), dtype=torch.float32, requires_grad=True)
        losses = compute_roi_loss_terms(
            gt_img=gt,
            pred_img=pred,
            roi_bounds=(4, 4, 8, 8),
            ssim_module=_FakeSsim(),
            use_roi_l1_loss=False,
            use_roi_ssim_loss=False,
            use_roi_edge_loss=False,
            roi_l1_weight=1.0,
            roi_ssim_weight=0.2,
            roi_edge_weight=0.1,
            roi_total_multiplier=2.0,
        )
        self.assertEqual(float(losses["roi_loss_total"]), 0.0)

    def test_roi_loss_contributes_gradients_when_enabled(self) -> None:
        gt = torch.zeros((16, 16, 3), dtype=torch.float32)
        pred = torch.ones((16, 16, 3), dtype=torch.float32, requires_grad=True)
        losses = compute_roi_loss_terms(
            gt_img=gt,
            pred_img=pred,
            roi_bounds=(4, 4, 8, 8),
            ssim_module=_FakeSsim(),
            use_roi_l1_loss=True,
            use_roi_ssim_loss=True,
            use_roi_edge_loss=True,
            roi_l1_weight=1.0,
            roi_ssim_weight=0.2,
            roi_edge_weight=0.1,
            roi_total_multiplier=2.0,
        )
        losses["roi_loss_total"].backward()
        self.assertGreater(float(losses["roi_loss_total"].detach()), 0.0)
        self.assertIsNotNone(pred.grad)
        self.assertGreater(float(pred.grad.abs().sum()), 0.0)

    def test_refinement_model_step_preserves_mature_sh_schedule(self) -> None:
        model = type("Model", (), {"config": type("Config", (), {"refinement_model_step_origin": 30000})()})()
        BreakoutRoiJointModel.step_cb(model, type("Optimizers", (), {"optimizers": {}})(), 0)
        self.assertEqual(model.step, 30000)


if __name__ == "__main__":
    unittest.main()
