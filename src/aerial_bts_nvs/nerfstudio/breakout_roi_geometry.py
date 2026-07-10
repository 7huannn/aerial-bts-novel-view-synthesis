from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Type

import torch
from gsplat.strategy.ops import duplicate, split
from nerfstudio.plugins.types import MethodSpecification

from .breakout_roi_joint import (
    BreakoutRoiJointModel,
    BreakoutRoiJointModelConfig,
    BreakoutRoiJointTrainer,
    breakout_roi_joint_v1_method,
)


GEOMETRY_GROUPS = ("means", "scales", "quats", "opacities")


def roi_eligibility_from_projection(
    means2d: torch.Tensor,
    depths: torch.Tensor,
    roi_bounds: tuple[float, float, float, float],
    margin: float,
) -> torch.Tensor:
    """Select projected Gaussian centers inside an ROI rectangle."""
    if means2d.ndim == 3:
        means2d = means2d[0]
    if depths.ndim == 2:
        depths = depths[0]
    if means2d.ndim != 2 or means2d.shape[-1] != 2 or depths.shape != means2d.shape[:1]:
        raise ValueError("invalid gsplat projection shapes")
    x, y, width, height = roi_bounds
    px, py = means2d.unbind(dim=-1)
    return (
        (depths > 0)
        & (px >= x - margin)
        & (px <= x + width + margin)
        & (py >= y - margin)
        & (py <= y + height + margin)
    )


def mask_geometry_gradient(
    parameter: torch.nn.Parameter,
    optimizer: torch.optim.Optimizer,
    eligibility: torch.Tensor,
    sample_mode: str,
) -> dict[str, float | int]:
    """Mask geometry gradients and stale Adam momentum outside current ROI support."""
    if eligibility.shape != parameter.shape[:1]:
        raise ValueError("geometry eligibility length does not match parameter")
    grad = parameter.grad
    if grad is None:
        return {"inside_grad_norm": 0.0, "outside_grad_norm": 0.0, "post_mask_grad_norm": 0.0}

    flat_grad = grad.detach().reshape(len(eligibility), -1)
    inside_norm = float(flat_grad[eligibility].float().norm()) if eligibility.any() else 0.0
    outside_norm = float(flat_grad[~eligibility].float().norm()) if (~eligibility).any() else 0.0
    if sample_mode != "roi":
        parameter.grad = None
        return {
            "inside_grad_norm": 0.0,
            "outside_grad_norm": outside_norm,
            "post_mask_grad_norm": 0.0,
        }

    broadcast = eligibility.reshape((-1,) + (1,) * (grad.ndim - 1))
    grad.mul_(broadcast)
    state = optimizer.state.get(parameter, {})
    for value in state.values():
        if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == len(eligibility):
            value[~eligibility] = 0
    return {
        "inside_grad_norm": inside_norm,
        "outside_grad_norm": outside_norm,
        "post_mask_grad_norm": float(grad.detach().float().norm()),
    }


def should_densify_roi(
    *,
    sample_mode: str,
    local_step: int,
    enabled: bool,
    start: int,
    stop: int,
    interval: int,
) -> bool:
    return (
        enabled
        and sample_mode == "roi"
        and start <= local_step <= stop
        and interval > 0
        and local_step % interval == 0
    )


@torch.no_grad()
def controlled_roi_densify(
    *,
    params: torch.nn.ParameterDict,
    optimizers: dict[str, torch.optim.Optimizer],
    strategy_state: dict[str, Any],
    eligibility: torch.Tensor,
    source_flags: torch.Tensor,
    maximum_count: int,
    grow_grad_threshold: float,
    grow_scale_threshold: float,
    scene_scale: float,
    revised_opacity: bool,
) -> tuple[torch.Tensor, torch.Tensor, int, int, bool]:
    """Apply gsplat clone/split operations without deleting mature source Gaussians."""
    current_count = len(params["means"])
    source_count = int(source_flags.sum().item())
    available = max(0, maximum_count - current_count)
    if available == 0:
        return source_flags, eligibility, 0, 0, True

    count = strategy_state["count"]
    grad2d = strategy_state["grad2d"]
    if count is None or grad2d is None:
        return source_flags, eligibility, 0, 0, False
    grads = grad2d / count.clamp_min(1)
    is_high = (grads > grow_grad_threshold) & eligibility
    is_small = (
        torch.exp(params["scales"]).amax(dim=-1) <= grow_scale_threshold * scene_scale
    )

    # Source parents are cloned even when large; splitting would delete the mature parent.
    clone_candidates = is_high & (is_small | source_flags)
    split_candidates = is_high & ~is_small & ~source_flags
    candidates = clone_candidates | split_candidates
    candidate_indices = torch.where(candidates)[0]
    if len(candidate_indices) > available:
        ranked = torch.topk(grads[candidate_indices], k=available).indices
        selected = torch.zeros_like(candidates)
        selected[candidate_indices[ranked]] = True
    else:
        selected = candidates

    clone_mask = clone_candidates & selected
    split_mask = split_candidates & selected
    clone_count = int(clone_mask.sum().item())
    split_count = int(split_mask.sum().item())
    if clone_count:
        duplicate(params=params, optimizers=optimizers, state=strategy_state, mask=clone_mask)
        source_flags = torch.cat(
            [source_flags, torch.zeros(clone_count, dtype=torch.bool, device=source_flags.device)]
        )
        eligibility = torch.cat(
            [eligibility, torch.ones(clone_count, dtype=torch.bool, device=eligibility.device)]
        )

    if split_count:
        split_mask = torch.cat(
            [split_mask, torch.zeros(clone_count, dtype=torch.bool, device=split_mask.device)]
        )
        rest = ~split_mask
        split(
            params=params,
            optimizers=optimizers,
            state=strategy_state,
            mask=split_mask,
            revised_opacity=revised_opacity,
        )
        source_flags = torch.cat(
            [
                source_flags[rest],
                torch.zeros(2 * split_count, dtype=torch.bool, device=source_flags.device),
            ]
        )
        eligibility = torch.cat(
            [
                eligibility[rest],
                torch.ones(2 * split_count, dtype=torch.bool, device=eligibility.device),
            ]
        )

    if int(source_flags.sum().item()) != source_count:
        raise RuntimeError("source Gaussian preservation invariant failed")
    cap_hit = len(params["means"]) >= maximum_count
    return source_flags, eligibility, clone_count, split_count, cap_hit


@dataclass
class BreakoutRoiGeometryModelConfig(BreakoutRoiJointModelConfig):
    _target: Type = field(default_factory=lambda: BreakoutRoiGeometryModel)
    use_roi_geometry_updates: bool = True
    use_roi_densification: bool = True
    roi_geometry_margin: float = 8.0
    roi_densify_start: int = 200
    roi_densify_stop: int = 1200
    roi_densify_interval: int = 100
    roi_max_gaussian_growth: float = 0.10
    preserve_source_gaussians: bool = True


class BreakoutRoiGeometryModel(BreakoutRoiJointModel):
    config: BreakoutRoiGeometryModelConfig

    def __init__(self, *args, **kwargs):
        self._current_sample_mode = "full-frame"
        self._active_roi_eligibility: torch.Tensor | None = None
        self._source_gaussian_flags: torch.Tensor | None = None
        self._geometry_stats: dict[str, Any] = {
            "source_gaussian_count": 0,
            "maximum_allowed_gaussian_count": 0,
            "roi_eligible_gaussian_counts": [],
            "geometry_gradient_positive_roi_batches": 0,
            "geometry_gradient_positive_full_frame_batches": 0,
            "clone_count": 0,
            "split_count": 0,
            "newly_removed_gaussian_count": 0,
            "growth_cap_hits": 0,
            "geometry_delta_inside_squared": 0.0,
            "geometry_delta_outside_squared": 0.0,
            "optimizer_reference_validations_after_densification": [],
        }
        super().__init__(*args, **kwargs)

    def initialize_geometry_refinement(self) -> None:
        if not 0.0 <= self.config.roi_max_gaussian_growth <= 1.0:
            raise ValueError("roi_max_gaussian_growth must be between 0 and 1")
        if self.config.roi_densify_start < 0 or self.config.roi_densify_stop < self.config.roi_densify_start:
            raise ValueError("invalid ROI densification window")
        if self.config.roi_densify_interval <= 0:
            raise ValueError("roi_densify_interval must be positive")
        source_count = len(self.gauss_params["means"])
        self._source_gaussian_flags = torch.ones(source_count, dtype=torch.bool, device=self.device)
        self._geometry_stats["source_gaussian_count"] = source_count
        self._geometry_stats["maximum_allowed_gaussian_count"] = source_count + math.floor(
            source_count * self.config.roi_max_gaussian_growth
        )

    def get_outputs(self, camera):
        outputs = super().get_outputs(camera)
        if not self.training:
            return outputs
        metadata = camera.metadata or {}
        self._current_sample_mode = str(metadata.get("sample_mode", "full-frame"))
        self._active_roi_eligibility = torch.zeros(
            len(self.gauss_params["means"]), dtype=torch.bool, device=self.device
        )
        if self._current_sample_mode != "roi" or not self.config.use_roi_geometry_updates:
            return outputs

        raw_bounds = metadata.get("roi_loss_bounds")
        if raw_bounds is None:
            raise RuntimeError("ROI geometry batch is missing roi_loss_bounds")
        if torch.is_tensor(raw_bounds):
            raw_bounds = raw_bounds.detach().flatten().tolist()
        x, y, width, height = (float(value) for value in raw_bounds)
        render_height, render_width = self.last_size
        camera_width = float(camera.width.item())
        camera_height = float(camera.height.item())
        scale_x = render_width / camera_width
        scale_y = render_height / camera_height
        bounds = (x * scale_x, y * scale_y, width * scale_x, height * scale_y)
        margin = self.config.roi_geometry_margin * max(scale_x, scale_y)
        self._active_roi_eligibility = roi_eligibility_from_projection(
            self.info["means2d"].detach(),
            self.info["depths"].detach(),
            bounds,
            margin,
        )
        self._geometry_stats["roi_eligible_gaussian_counts"].append(
            int(self._active_roi_eligibility.sum().item())
        )
        return outputs

    def geometry_update_mask(self) -> tuple[str, torch.Tensor]:
        if self._active_roi_eligibility is None:
            return self._current_sample_mode, torch.zeros(
                len(self.gauss_params["means"]), dtype=torch.bool, device=self.device
            )
        return self._current_sample_mode, self._active_roi_eligibility

    def record_geometry_gradient(self, group_name: str, stats: dict[str, float | int]) -> None:
        if group_name != "means":
            return
        if self._current_sample_mode == "roi" and stats["post_mask_grad_norm"] > 0:
            self._geometry_stats["geometry_gradient_positive_roi_batches"] += 1
        if self._current_sample_mode != "roi" and stats["post_mask_grad_norm"] > 0:
            self._geometry_stats["geometry_gradient_positive_full_frame_batches"] += 1

    def record_geometry_delta(self, inside_squared: float, outside_squared: float) -> None:
        self._geometry_stats["geometry_delta_inside_squared"] += inside_squared
        self._geometry_stats["geometry_delta_outside_squared"] += outside_squared

    def _optimizer_references_are_valid(self) -> bool:
        return all(
            len(self.optimizers[name].param_groups) == 1
            and len(self.optimizers[name].param_groups[0]["params"]) == 1
            and self.optimizers[name].param_groups[0]["params"][0] is self.gauss_params[name]
            for name in self.gauss_params.keys()
        )

    def step_post_backward(self, step):
        if self._current_sample_mode != "roi" or not self.config.use_roi_densification:
            return
        assert self._active_roi_eligibility is not None
        if step > self.config.roi_densify_stop:
            return
        self.strategy._update_state(self.gauss_params, self.strategy_state, self.info, packed=False)
        if not should_densify_roi(
            sample_mode=self._current_sample_mode,
            local_step=step,
            enabled=self.config.use_roi_densification,
            start=self.config.roi_densify_start,
            stop=self.config.roi_densify_stop,
            interval=self.config.roi_densify_interval,
        ):
            return
        if self._source_gaussian_flags is None:
            raise RuntimeError("geometry refinement was not initialized after checkpoint load")
        source_count = self._geometry_stats["source_gaussian_count"]
        before_count = len(self.gauss_params["means"])
        self._source_gaussian_flags, self._active_roi_eligibility, clones, splits, cap_hit = (
            controlled_roi_densify(
                params=self.gauss_params,
                optimizers=self.optimizers,
                strategy_state=self.strategy_state,
                eligibility=self._active_roi_eligibility,
                source_flags=self._source_gaussian_flags,
                maximum_count=self._geometry_stats["maximum_allowed_gaussian_count"],
                grow_grad_threshold=self.strategy.grow_grad2d,
                grow_scale_threshold=self.strategy.grow_scale3d,
                scene_scale=self.strategy_state["scene_scale"],
                revised_opacity=self.strategy.revised_opacity,
            )
        )
        if self.config.preserve_source_gaussians and int(self._source_gaussian_flags.sum().item()) != source_count:
            raise RuntimeError("mature source Gaussians were deleted")
        self._geometry_stats["clone_count"] += clones
        self._geometry_stats["split_count"] += splits
        self._geometry_stats["growth_cap_hits"] += int(cap_hit)
        refs_valid = self._optimizer_references_are_valid()
        self._geometry_stats["optimizer_reference_validations_after_densification"].append(refs_valid)
        if not refs_valid:
            raise RuntimeError("optimizer references became stale after ROI densification")
        if len(self.gauss_params["means"]) > self._geometry_stats["maximum_allowed_gaussian_count"]:
            raise RuntimeError("ROI Gaussian growth cap exceeded")
        if len(self.gauss_params["means"]) < before_count:
            raise RuntimeError("ROI densification deleted Gaussians")
        for key in ("grad2d", "count", "radii"):
            value = self.strategy_state.get(key)
            if torch.is_tensor(value):
                value.zero_()

    def get_runtime_evidence(self) -> dict[str, Any]:
        evidence = super().get_runtime_evidence()
        evidence.update(
            {
                **self._geometry_stats,
                "current_gaussian_count": len(self.gauss_params["means"]),
                "geometry_delta_norm_inside_roi": math.sqrt(
                    self._geometry_stats["geometry_delta_inside_squared"]
                ),
                "geometry_delta_norm_outside_roi": math.sqrt(
                    self._geometry_stats["geometry_delta_outside_squared"]
                ),
            }
        )
        return evidence


class BreakoutRoiGeometryTrainer(BreakoutRoiJointTrainer):
    def __init__(self, *args, **kwargs):
        self._geometry_snapshots: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        super().__init__(*args, **kwargs)

    def _load_checkpoint(self) -> None:
        super()._load_checkpoint()
        model = self.pipeline.model
        if not isinstance(model, BreakoutRoiGeometryModel):
            raise RuntimeError("breakout-roi-geometry-v1 requires BreakoutRoiGeometryModel")
        model.initialize_geometry_refinement()

    def _before_optimizer_step(self, name: str, optimizer: torch.optim.Optimizer) -> None:
        model = self.pipeline.model
        if isinstance(model, BreakoutRoiGeometryModel) and name in GEOMETRY_GROUPS:
            sample_mode, eligibility = model.geometry_update_mask()
            parameter = optimizer.param_groups[0]["params"][0]
            stats = mask_geometry_gradient(parameter, optimizer, eligibility, sample_mode)
            model.record_geometry_gradient(name, stats)
            self._geometry_snapshots[name] = (parameter.detach().clone(), eligibility.detach().clone())
        super()._before_optimizer_step(name, optimizer)

    def _after_optimizer_step(self, name: str, optimizer: torch.optim.Optimizer) -> None:
        model = self.pipeline.model
        snapshot = self._geometry_snapshots.pop(name, None)
        if isinstance(model, BreakoutRoiGeometryModel) and snapshot is not None:
            before, eligibility = snapshot
            after = optimizer.param_groups[0]["params"][0].detach()
            delta = (after - before).reshape(len(eligibility), -1).float()
            inside_squared = float(delta[eligibility].square().sum()) if eligibility.any() else 0.0
            outside_squared = float(delta[~eligibility].square().sum()) if (~eligibility).any() else 0.0
            model.record_geometry_delta(inside_squared, outside_squared)
        super()._after_optimizer_step(name, optimizer)


def breakout_roi_geometry_v1_method() -> MethodSpecification:
    spec = breakout_roi_joint_v1_method()
    config = spec.config
    config._target = BreakoutRoiGeometryTrainer
    config.method_name = "breakout-roi-geometry-v1"
    config.pipeline.model = BreakoutRoiGeometryModelConfig(rasterize_mode="antialiased")
    return MethodSpecification(
        config=config,
        description="ROI-local geometry refinement with bounded source-preserving densification.",
    )
