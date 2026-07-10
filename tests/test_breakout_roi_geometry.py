from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from aerial_bts_nvs.nerfstudio.breakout_roi_geometry import (
    BreakoutRoiGeometryModelConfig,
    BreakoutRoiGeometryTrainer,
    controlled_roi_densify,
    mask_geometry_gradient,
    roi_eligibility_from_projection,
    should_densify_roi,
    breakout_roi_geometry_v1_method,
)
from aerial_bts_nvs.nerfstudio.breakout_roi_joint import (
    BreakoutRoiJointModelConfig,
    BreakoutRoiJointTrainer,
    breakout_roi_joint_v1_method,
)


def make_gaussians(count: int) -> tuple[torch.nn.ParameterDict, dict[str, torch.optim.Adam]]:
    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.arange(count * 3, dtype=torch.float32).reshape(count, 3)),
            "scales": torch.nn.Parameter(torch.full((count, 3), -5.0)),
            "quats": torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(count, 1)),
            "features_dc": torch.nn.Parameter(torch.zeros(count, 3)),
            "features_rest": torch.nn.Parameter(torch.zeros(count, 15, 3)),
            "opacities": torch.nn.Parameter(torch.zeros(count, 1)),
        }
    )
    optimizers = {name: torch.optim.Adam([parameter], lr=1e-3) for name, parameter in params.items()}
    sum(parameter.sum() for parameter in params.values()).backward()
    for optimizer in optimizers.values():
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return params, optimizers


def strategy_state(count: int, high_indices: tuple[int, ...]) -> dict:
    grad2d = torch.zeros(count)
    grad2d[list(high_indices)] = 1.0
    return {
        "grad2d": grad2d,
        "count": torch.ones(count),
        "radii": torch.zeros(count),
        "scene_scale": 1.0,
    }


class BreakoutRoiGeometryTest(unittest.TestCase):
    def test_crop_projection_eligibility_honors_margin_and_depth(self) -> None:
        means2d = torch.tensor([[[9.0, 10.0], [15.0, 15.0], [31.0, 20.0], [15.0, 15.0]]])
        depths = torch.tensor([[1.0, 1.0, 1.0, -1.0]])
        eligible = roi_eligibility_from_projection(means2d, depths, (10.0, 10.0, 20.0, 20.0), 1.0)
        self.assertEqual(eligible.tolist(), [True, True, True, False])

    def test_geometry_gradient_is_zero_outside_roi(self) -> None:
        parameter = torch.nn.Parameter(torch.zeros(4, 3))
        optimizer = torch.optim.Adam([parameter], lr=0.1)
        parameter.grad = torch.ones_like(parameter)
        mask_geometry_gradient(parameter, optimizer, torch.tensor([True, False, True, False]), "roi")
        before = parameter.detach().clone()
        optimizer.step()
        changed = torch.any(parameter.detach() != before, dim=-1)
        self.assertEqual(changed.tolist(), [True, False, True, False])

    def test_full_frame_geometry_gradients_and_updates_are_disabled(self) -> None:
        parameter = torch.nn.Parameter(torch.zeros(3, 3))
        optimizer = torch.optim.Adam([parameter], lr=0.1)
        parameter.grad = torch.ones_like(parameter)
        stats = mask_geometry_gradient(parameter, optimizer, torch.ones(3, dtype=torch.bool), "full-frame")
        before = parameter.detach().clone()
        optimizer.step()
        self.assertIsNone(parameter.grad)
        self.assertEqual(stats["post_mask_grad_norm"], 0.0)
        self.assertTrue(torch.equal(parameter.detach(), before))

    def test_densification_never_runs_for_full_frame_batches(self) -> None:
        self.assertFalse(
            should_densify_roi(
                sample_mode="full-frame", local_step=200, enabled=True, start=200, stop=1200, interval=100
            )
        )
        self.assertTrue(
            should_densify_roi(
                sample_mode="roi", local_step=200, enabled=True, start=200, stop=1200, interval=100
            )
        )

    def test_source_parent_is_cloned_and_never_deleted(self) -> None:
        params, optimizers = make_gaussians(4)
        source_means = params["means"].detach().clone()
        flags, eligibility, clones, splits, _ = controlled_roi_densify(
            params=params,
            optimizers=optimizers,
            strategy_state=strategy_state(4, (1,)),
            eligibility=torch.tensor([False, True, False, False]),
            source_flags=torch.ones(4, dtype=torch.bool),
            maximum_count=5,
            grow_grad_threshold=0.5,
            grow_scale_threshold=0.01,
            scene_scale=1.0,
            revised_opacity=False,
        )
        self.assertEqual((clones, splits), (1, 0))
        self.assertEqual(len(params["means"]), 5)
        self.assertTrue(torch.equal(params["means"][:4], source_means))
        self.assertEqual(int(flags.sum()), 4)
        self.assertTrue(eligibility[-1])
        self.assertTrue(torch.equal(params["means"][-1], source_means[1]))

    def test_new_large_gaussian_can_split_only_from_eligible_parent(self) -> None:
        params, optimizers = make_gaussians(4)
        params["scales"].data[2] = 0.0
        flags, _, clones, splits, _ = controlled_roi_densify(
            params=params,
            optimizers=optimizers,
            strategy_state=strategy_state(4, (2, 3)),
            eligibility=torch.tensor([False, False, True, False]),
            source_flags=torch.tensor([True, True, False, False]),
            maximum_count=6,
            grow_grad_threshold=0.5,
            grow_scale_threshold=0.01,
            scene_scale=1.0,
            revised_opacity=False,
        )
        self.assertEqual((clones, splits), (0, 1))
        self.assertEqual(len(params["means"]), 5)
        self.assertEqual(int(flags.sum()), 2)

    def test_ten_percent_growth_cap_is_enforced(self) -> None:
        params, optimizers = make_gaussians(10)
        _, _, clones, splits, cap_hit = controlled_roi_densify(
            params=params,
            optimizers=optimizers,
            strategy_state=strategy_state(10, tuple(range(10))),
            eligibility=torch.ones(10, dtype=torch.bool),
            source_flags=torch.ones(10, dtype=torch.bool),
            maximum_count=11,
            grow_grad_threshold=0.5,
            grow_scale_threshold=0.01,
            scene_scale=1.0,
            revised_opacity=False,
        )
        self.assertEqual(clones + splits, 1)
        self.assertEqual(len(params["means"]), 11)
        self.assertTrue(cap_hit)

    def test_optimizer_references_and_checkpoint_round_trip_survive_growth(self) -> None:
        params, optimizers = make_gaussians(4)
        controlled_roi_densify(
            params=params,
            optimizers=optimizers,
            strategy_state=strategy_state(4, (0,)),
            eligibility=torch.tensor([True, False, False, False]),
            source_flags=torch.ones(4, dtype=torch.bool),
            maximum_count=5,
            grow_grad_threshold=0.5,
            grow_scale_threshold=0.01,
            scene_scale=1.0,
            revised_opacity=False,
        )
        for name, optimizer in optimizers.items():
            self.assertIs(optimizer.param_groups[0]["params"][0], params[name])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grown.ckpt"
            torch.save({"pipeline": params.state_dict()}, path)
            loaded = torch.load(path, map_location="cpu", weights_only=False)["pipeline"]
            self.assertEqual(loaded["means"].shape[0], 5)
            self.assertEqual(loaded["features_rest"].shape, (5, 15, 3))

    def test_roi_joint_method_remains_unchanged(self) -> None:
        joint = breakout_roi_joint_v1_method().config
        geometry = breakout_roi_geometry_v1_method().config
        self.assertIs(joint._target, BreakoutRoiJointTrainer)
        self.assertEqual(joint.method_name, "breakout-roi-joint-v1")
        self.assertIsInstance(joint.pipeline.model, BreakoutRoiJointModelConfig)
        self.assertIs(geometry._target, BreakoutRoiGeometryTrainer)
        self.assertIsInstance(geometry.pipeline.model, BreakoutRoiGeometryModelConfig)
        self.assertEqual(joint.optimizers, geometry.optimizers)


if __name__ == "__main__":
    unittest.main()
