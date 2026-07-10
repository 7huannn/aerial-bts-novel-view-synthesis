from __future__ import annotations

import json
import hashlib
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Type

import torch
import torch.nn.functional as F
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.configs.base_config import ViewerConfig
from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanager, FullImageDatamanagerConfig
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParserConfig
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
from nerfstudio.engine.trainer import Trainer, TrainerConfig
from nerfstudio.models.splatfacto import SplatfactoModel, SplatfactoModelConfig
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig
from nerfstudio.plugins.types import MethodSpecification


MODEL_ONLY_REFINEMENT = "model-only-refinement"
REFINEMENT_LRS = {
    "means": 1.6e-5,
    "features_dc": 2.5e-4,
    "features_rest": 1.25e-5,
    "opacities": 5e-3,
    "scales": 5e-4,
    "quats": 1e-4,
    "camera_opt": 1e-5,
    "bilateral_grid": 2e-4,
}
TRACKED_GAUSSIAN_GROUPS = {"means", "scales", "opacities", "features_dc", "features_rest"}


def tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def pipeline_state_sha256(state: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        if not torch.is_tensor(value):
            continue
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def summarize_checkpoint_training_state(checkpoint: dict[str, Any]) -> dict[str, Any]:
    optimizers = {}
    for name, state in checkpoint.get("optimizers", {}).items():
        steps = []
        for item in state.get("state", {}).values():
            step = item.get("step")
            if step is not None:
                steps.append(float(step.item()) if torch.is_tensor(step) else float(step))
        optimizers[name] = {
            "learning_rates": [float(group["lr"]) for group in state.get("param_groups", [])],
            "parameter_tensor_count": sum(len(group.get("params", [])) for group in state.get("param_groups", [])),
            "optimizer_state_items": len(state.get("state", {})),
            "optimizer_step_min": min(steps) if steps else None,
            "optimizer_step_max": max(steps) if steps else None,
        }
    schedulers = {
        name: {
            "last_epoch": state.get("last_epoch"),
            "step_count": state.get("_step_count"),
            "last_lr": [float(value) for value in state.get("_last_lr", [])],
        }
        for name, state in checkpoint.get("schedulers", {}).items()
    }
    return {
        "optimizers": optimizers,
        "schedulers": schedulers,
        "grad_scaler": checkpoint.get("scalers", {}),
    }


@dataclass
class BreakoutRoiJointTrainerConfig(TrainerConfig):
    _target: Type = field(default_factory=lambda: BreakoutRoiJointTrainer)
    checkpoint_load_mode: str = MODEL_ONLY_REFINEMENT


class BreakoutRoiJointTrainer(Trainer):
    """Load mature model weights, then bind fresh refinement optimizers to the loaded parameters."""

    config: BreakoutRoiJointTrainerConfig

    def __init__(self, *args, **kwargs):
        self._refinement_update_evidence: dict[str, Any] = {}
        self._optimizer_snapshots: dict[tuple[int, str], list[torch.Tensor]] = {}
        super().__init__(*args, **kwargs)

    def _load_checkpoint(self) -> None:
        if self.config.checkpoint_load_mode != MODEL_ONLY_REFINEMENT:
            raise RuntimeError(
                f"breakout-roi-joint-v1 requires checkpoint_load_mode={MODEL_ONLY_REFINEMENT}"
            )
        checkpoint_path = self.config.load_checkpoint
        if checkpoint_path is None:
            raise RuntimeError("model-only refinement requires --load-checkpoint")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        source_pipeline_hash = pipeline_state_sha256(checkpoint["pipeline"])
        self.pipeline.load_pipeline(checkpoint["pipeline"], checkpoint["step"])

        # Splatfacto replaces Gaussian Parameter objects while loading. Rebuild here so
        # optimizers reference the loaded model rather than discarded initialization tensors.
        self.optimizers = self.setup_optimizers()
        self._start_step = 0
        loaded_pipeline_hash = pipeline_state_sha256(self.pipeline.state_dict())
        self._refinement_update_evidence = {
            "checkpoint_load_mode": self.config.checkpoint_load_mode,
            "source_checkpoint_step": int(checkpoint["step"]),
            "source_pipeline_state_sha256": source_pipeline_hash,
            "loaded_pipeline_state_sha256": loaded_pipeline_hash,
            "model_weights_loaded_exactly": source_pipeline_hash == loaded_pipeline_hash,
            "source_training_state_restored": False,
            "source_checkpoint_training_state": summarize_checkpoint_training_state(checkpoint),
            "optimizer_stages": {
                "immediately_after_checkpoint_load": self._summarize_all_groups(),
                "before_first_optimizer_step": {},
                "after_first_optimizer_step": {},
                "after_10_steps": {},
            },
            "initial_parameter_hashes": self._tracked_parameter_hashes(),
        }
        self._register_optimizer_evidence_hooks()

    def _group_parameters(self, optimizer: torch.optim.Optimizer) -> list[torch.Tensor]:
        return [param for group in optimizer.param_groups for param in group["params"]]

    def _summarize_group(self, name: str) -> dict[str, Any]:
        optimizer = self.optimizers.optimizers[name]
        params = self._group_parameters(optimizer)
        grads = [param.grad for param in params if param.grad is not None]
        active_ids = {id(param) for param in self.pipeline.get_param_groups().get(name, [])}
        optimizer_ids = {id(param) for param in params}
        scheduler = self.optimizers.schedulers.get(name)
        return {
            "learning_rates": [float(group["lr"]) for group in optimizer.param_groups],
            "scheduler_last_epoch": getattr(scheduler, "last_epoch", None),
            "scheduler_step_count": getattr(scheduler, "_step_count", None),
            "parameter_tensor_count": len(params),
            "parameter_element_count": sum(param.numel() for param in params),
            "trainable_tensor_count": sum(param.requires_grad for param in params),
            "trainable_element_count": sum(param.numel() for param in params if param.requires_grad),
            "nonzero_gradient_tensor_count": sum(bool(torch.count_nonzero(grad).item()) for grad in grads),
            "nonzero_gradient_element_count": sum(int(torch.count_nonzero(grad).item()) for grad in grads),
            "gradient_norm": float(
                sum(float(torch.sum(grad.detach().float().square()).cpu()) for grad in grads) ** 0.5
            ),
            "grad_scaler_scale": float(self.grad_scaler.get_scale()),
            "optimizer_references_active_parameters": optimizer_ids == active_ids,
            "optimizer_step_executed": False,
        }

    def _summarize_all_groups(self) -> dict[str, Any]:
        return {name: self._summarize_group(name) for name in self.optimizers.optimizers}

    def _tracked_parameter_hashes(self) -> dict[str, list[str]]:
        return {
            name: [tensor_sha256(param) for param in self._group_parameters(optimizer)]
            for name, optimizer in self.optimizers.optimizers.items()
            if name in TRACKED_GAUSSIAN_GROUPS
        }

    def _register_optimizer_evidence_hooks(self) -> None:
        for name, optimizer in self.optimizers.optimizers.items():
            optimizer.register_step_pre_hook(
                lambda current, args, kwargs, group_name=name: self._before_optimizer_step(group_name, current)
            )
            optimizer.register_step_post_hook(
                lambda current, args, kwargs, group_name=name: self._after_optimizer_step(group_name, current)
            )

    def _before_optimizer_step(self, name: str, optimizer: torch.optim.Optimizer) -> None:
        if self.step not in {0, 9}:
            return
        summary = self._summarize_group(name)
        summary["optimizer_step_executed"] = True
        if self.step == 0:
            self._refinement_update_evidence["optimizer_stages"]["before_first_optimizer_step"][name] = summary
        if name in TRACKED_GAUSSIAN_GROUPS:
            self._optimizer_snapshots[(self.step, name)] = [
                param.detach().cpu().clone() for param in self._group_parameters(optimizer)
            ]

    def _after_optimizer_step(self, name: str, optimizer: torch.optim.Optimizer) -> None:
        if self.step not in {0, 9}:
            return
        stage_name = "after_first_optimizer_step" if self.step == 0 else "after_10_steps"
        summary = self._summarize_group(name)
        summary["optimizer_step_executed"] = True
        snapshots = self._optimizer_snapshots.pop((self.step, name), None)
        if snapshots is not None:
            deltas = []
            for before, after_param in zip(snapshots, self._group_parameters(optimizer), strict=True):
                after = after_param.detach().cpu()
                delta = torch.abs(after - before)
                deltas.append(
                    {
                        "before_sha256": tensor_sha256(before),
                        "after_sha256": tensor_sha256(after),
                        "max_absolute_delta": float(delta.max()),
                        "mean_absolute_delta": float(delta.mean()),
                        "changed_element_count": int(torch.count_nonzero(delta)),
                    }
                )
            summary["parameter_deltas"] = deltas
        self._refinement_update_evidence["optimizer_stages"][stage_name][name] = summary

    def train_iteration(self, step: int):
        lr_before = {
            name: [float(group["lr"]) for group in optimizer.param_groups]
            for name, optimizer in self.optimizers.optimizers.items()
        }
        result = super().train_iteration(step)
        if step in {0, 9}:
            stage_name = "after_first_optimizer_step" if step == 0 else "after_10_steps"
            stages = self._refinement_update_evidence["optimizer_stages"]
            for name, optimizer in self.optimizers.optimizers.items():
                stages["before_first_optimizer_step" if step == 0 else stage_name].setdefault(
                    name, self._summarize_group(name)
                )
                entry = stages[stage_name].setdefault(name, self._summarize_group(name))
                lr_after = [float(group["lr"]) for group in optimizer.param_groups]
                entry["learning_rates_after_scheduler"] = lr_after
                entry["scheduler_step_changed_lr"] = lr_before[name] != lr_after
                entry["grad_scaler_scale_after_step"] = float(self.grad_scaler.get_scale())
            self._refinement_update_evidence[f"parameter_hashes_after_{step + 1}_steps"] = (
                self._tracked_parameter_hashes()
            )
        return result

    def get_refinement_update_evidence(self) -> dict[str, Any]:
        return self._refinement_update_evidence


def load_roi_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_scene_train_rois(
    roi_manifest: dict[str, Any],
    scene_id: str,
    frame_ids: list[str],
) -> dict[str, tuple[int, int, int, int]]:
    scene = roi_manifest.get(scene_id)
    if scene is None:
        raise ValueError(f"missing ROI scene: {scene_id}")
    default_roi = scene.get("default_roi")
    train_overrides = scene.get("train", {})
    resolved: dict[str, tuple[int, int, int, int]] = {}
    for frame_id in frame_ids:
        raw_roi = train_overrides.get(frame_id, default_roi)
        if raw_roi is None:
            raise ValueError(f"missing ROI for train frame {frame_id} in scene {scene_id}")
        resolved[frame_id] = tuple(int(value) for value in raw_roi)
    return resolved


def validate_sampling_fractions(full_frame_fraction: float, roi_crop_fraction: float) -> None:
    if full_frame_fraction < 0.0 or roi_crop_fraction < 0.0:
        raise ValueError("sample fractions must be non-negative")
    if not math.isclose(full_frame_fraction + roi_crop_fraction, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("full_frame_sample_fraction + roi_crop_sample_fraction must equal 1.0")
    if full_frame_fraction < 0.50:
        raise ValueError("full_frame_sample_fraction must stay >= 0.50 for the first ROI-joint pilot")


def validate_roi_bounds(width: int, height: int, roi: tuple[int, int, int, int]) -> None:
    x, y, w, h = roi
    if w <= 0 or h <= 0:
        raise ValueError(f"invalid ROI size: {roi}")
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError(f"ROI out of bounds for image size {(width, height)}: {roi}")


def expand_roi_with_context(
    width: int,
    height: int,
    roi: tuple[int, int, int, int],
    context_scale: float,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    validate_roi_bounds(width, height, roi)
    if context_scale < 1.0:
        raise ValueError("roi_context_scale must be >= 1.0")
    x, y, w, h = roi
    cx = x + w / 2.0
    cy = y + h / 2.0
    crop_w = min(width, max(w, int(round(w * context_scale))))
    crop_h = min(height, max(h, int(round(h * context_scale))))
    crop_x = max(0, min(width - crop_w, int(round(cx - crop_w / 2.0))))
    crop_y = max(0, min(height - crop_h, int(round(cy - crop_h / 2.0))))
    crop_rect = (crop_x, crop_y, crop_w, crop_h)
    local_roi = (x - crop_x, y - crop_y, w, h)
    validate_roi_bounds(crop_w, crop_h, local_roi)
    return crop_rect, local_roi


def crop_tensor_image(image: torch.Tensor, crop_rect: tuple[int, int, int, int]) -> torch.Tensor:
    x, y, w, h = crop_rect
    return image[y : y + h, x : x + w, ...]


def choose_sample_mode(
    full_frame_fraction: float,
    roi_crop_fraction: float,
    rng: random.Random,
) -> str:
    validate_sampling_fractions(full_frame_fraction, roi_crop_fraction)
    return "roi" if rng.random() < roi_crop_fraction else "full-frame"


def adjust_intrinsics_for_crop(
    *,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    crop_rect: tuple[int, int, int, int],
) -> dict[str, float | int]:
    validate_roi_bounds(width, height, crop_rect)
    x, y, w, h = crop_rect
    return {
        "width": w,
        "height": h,
        "fx": fx,
        "fy": fy,
        "cx": cx - x,
        "cy": cy - y,
    }


def crop_camera(camera: Cameras, crop_rect: tuple[int, int, int, int]) -> Cameras:
    intrinsics = adjust_intrinsics_for_crop(
        width=int(camera.width.item()),
        height=int(camera.height.item()),
        fx=float(camera.fx.item()),
        fy=float(camera.fy.item()),
        cx=float(camera.cx.item()),
        cy=float(camera.cy.item()),
        crop_rect=crop_rect,
    )
    camera.fx = torch.full_like(camera.fx, float(intrinsics["fx"]))
    camera.fy = torch.full_like(camera.fy, float(intrinsics["fy"]))
    camera.cx = torch.full_like(camera.cx, float(intrinsics["cx"]))
    camera.cy = torch.full_like(camera.cy, float(intrinsics["cy"]))
    camera.width = torch.full_like(camera.width, int(intrinsics["width"]))
    camera.height = torch.full_like(camera.height, int(intrinsics["height"]))
    return camera


def extract_roi_patch(image: torch.Tensor, roi_bounds: tuple[int, int, int, int]) -> torch.Tensor:
    return crop_tensor_image(image, roi_bounds)


def sobel_edge_loss(gt_patch: torch.Tensor, pred_patch: torch.Tensor) -> torch.Tensor:
    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=gt_patch.dtype,
        device=gt_patch.device,
    ).view(1, 1, 3, 3)
    kernel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=gt_patch.dtype,
        device=gt_patch.device,
    ).view(1, 1, 3, 3)

    def gradient_map(image: torch.Tensor) -> torch.Tensor:
        gray = image.mean(dim=-1, keepdim=True).permute(2, 0, 1).unsqueeze(0)
        grad_x = F.conv2d(gray, kernel_x, padding=1)
        grad_y = F.conv2d(gray, kernel_y, padding=1)
        return torch.sqrt(grad_x.square() + grad_y.square() + 1e-12)

    return torch.abs(gradient_map(gt_patch) - gradient_map(pred_patch)).mean()


def compute_roi_loss_terms(
    *,
    gt_img: torch.Tensor,
    pred_img: torch.Tensor,
    roi_bounds: tuple[int, int, int, int] | None,
    ssim_module: Any,
    use_roi_l1_loss: bool,
    use_roi_ssim_loss: bool,
    use_roi_edge_loss: bool,
    roi_l1_weight: float,
    roi_ssim_weight: float,
    roi_edge_weight: float,
    roi_total_multiplier: float,
) -> dict[str, torch.Tensor]:
    zero = gt_img.new_tensor(0.0)
    if roi_bounds is None:
        return {
            "roi_l1_loss": zero,
            "roi_ssim_loss": zero,
            "roi_edge_loss": zero,
            "roi_loss_total": zero,
        }

    gt_patch = extract_roi_patch(gt_img, roi_bounds)
    pred_patch = extract_roi_patch(pred_img, roi_bounds)
    roi_l1 = torch.abs(gt_patch - pred_patch).mean() if use_roi_l1_loss else zero
    if use_roi_ssim_loss:
        roi_ssim = 1 - ssim_module(gt_patch.permute(2, 0, 1)[None, ...], pred_patch.permute(2, 0, 1)[None, ...])
    else:
        roi_ssim = zero
    roi_edge = sobel_edge_loss(gt_patch, pred_patch) if use_roi_edge_loss else zero
    roi_total = roi_total_multiplier * (
        roi_l1_weight * roi_l1 + roi_ssim_weight * roi_ssim + roi_edge_weight * roi_edge
    )
    return {
        "roi_l1_loss": roi_l1,
        "roi_ssim_loss": roi_ssim,
        "roi_edge_loss": roi_edge,
        "roi_loss_total": roi_total,
    }


@dataclass
class BreakoutRoiJointDatamanagerConfig(FullImageDatamanagerConfig):
    _target: Type = field(default_factory=lambda: BreakoutRoiJointDatamanager)
    scene_id: str = ""
    roi_manifest_path: Path | None = None
    use_mixed_roi_training: bool = False
    full_frame_sample_fraction: float = 1.0
    roi_crop_sample_fraction: float = 0.0
    roi_context_scale: float = 1.0
    runtime_evidence_path: Path | None = None


class BreakoutRoiJointDatamanager(FullImageDatamanager):
    config: BreakoutRoiJointDatamanagerConfig

    def __init__(self, *args, **kwargs):
        self._roi_rng = random.Random(0)
        self._sample_mode_rng = random.Random(0)
        self._frame_ids: list[str] = []
        self._roi_by_frame_id: dict[str, tuple[int, int, int, int]] = {}
        self._roi_indices: list[int] = []
        self._roi_unseen_cameras: list[int] = []
        self._sample_counts = {"full-frame": 0, "roi": 0}
        super().__init__(*args, **kwargs)
        self._sample_mode_rng = random.Random(self.config.train_cameras_sampling_seed)
        self._roi_rng = random.Random(self.config.train_cameras_sampling_seed + 17)
        self._frame_ids = [path.stem for path in self.train_dataset.image_filenames]
        if self.config.use_mixed_roi_training:
            validate_sampling_fractions(
                self.config.full_frame_sample_fraction,
                self.config.roi_crop_sample_fraction,
            )
            if not self.config.scene_id:
                raise ValueError("scene_id is required when use_mixed_roi_training is enabled")
            if self.config.roi_manifest_path is None:
                raise ValueError("roi_manifest_path is required when use_mixed_roi_training is enabled")
            roi_manifest = load_roi_manifest(self.config.roi_manifest_path)
            self._roi_by_frame_id = resolve_scene_train_rois(roi_manifest, self.config.scene_id, self._frame_ids)
            for image_idx, frame_id in enumerate(self._frame_ids):
                width = int(self.train_dataset.cameras.width[image_idx].item())
                height = int(self.train_dataset.cameras.height[image_idx].item())
                validate_roi_bounds(width, height, self._roi_by_frame_id[frame_id])
                self._roi_indices.append(image_idx)
            if not self._roi_indices:
                raise ValueError(f"scene {self.config.scene_id} has no ROI-capable train frames")
            self._roi_unseen_cameras = self._sample_roi_cameras()

    def _sample_roi_cameras(self) -> list[int]:
        indices = list(self._roi_indices)
        self._roi_rng.shuffle(indices)
        return indices

    def _pop_full_frame_idx(self) -> int:
        image_idx = self.train_unseen_cameras.pop(0)
        if len(self.train_unseen_cameras) == 0:
            self.train_unseen_cameras = self.sample_train_cameras()
        return image_idx

    def _pop_roi_idx(self) -> int:
        image_idx = self._roi_unseen_cameras.pop(0)
        if len(self._roi_unseen_cameras) == 0:
            self._roi_unseen_cameras = self._sample_roi_cameras()
        return image_idx

    def _build_train_sample(self, image_idx: int, sample_mode: str) -> tuple[Cameras, dict[str, Any]]:
        data = self.cached_train[image_idx].copy()
        data["image"] = data["image"].to(self.device)
        if "mask" in data:
            data["mask"] = data["mask"].to(self.device)

        camera = self.train_cameras[image_idx : image_idx + 1].to(self.device)
        if camera.metadata is None:
            camera.metadata = {}

        frame_id = self._frame_ids[image_idx]
        data["frame_id"] = frame_id
        data["roi_training_sample"] = False
        data["roi_loss_bounds"] = None
        camera.metadata["cam_idx"] = image_idx
        camera.metadata["frame_id"] = frame_id
        camera.metadata["sample_mode"] = sample_mode

        if sample_mode != "roi":
            return camera, data

        roi = self._roi_by_frame_id[frame_id]
        image_height, image_width = int(data["image"].shape[0]), int(data["image"].shape[1])
        crop_rect, local_roi = expand_roi_with_context(
            image_width,
            image_height,
            roi,
            self.config.roi_context_scale,
        )
        data["image"] = crop_tensor_image(data["image"], crop_rect)
        if "mask" in data:
            data["mask"] = crop_tensor_image(data["mask"], crop_rect)
        data["roi_training_sample"] = True
        data["roi_loss_bounds"] = torch.tensor(local_roi, dtype=torch.int64, device=self.device)
        camera.metadata["roi_crop_rect"] = torch.tensor(crop_rect, dtype=torch.int64, device=self.device)
        camera.metadata["roi_loss_bounds"] = data["roi_loss_bounds"]
        return crop_camera(camera, crop_rect), data

    def next_train(self, step: int):
        if not self.config.use_mixed_roi_training:
            return super().next_train(step)
        sample_mode = choose_sample_mode(
            self.config.full_frame_sample_fraction,
            self.config.roi_crop_sample_fraction,
            self._sample_mode_rng,
        )
        self._sample_counts[sample_mode] += 1
        image_idx = self._pop_roi_idx() if sample_mode == "roi" else self._pop_full_frame_idx()
        return self._build_train_sample(image_idx, sample_mode)

    def get_runtime_evidence(self) -> dict[str, Any]:
        full_frame_batches = self._sample_counts["full-frame"]
        roi_crop_batches = self._sample_counts["roi"]
        total = full_frame_batches + roi_crop_batches
        return {
            "full_frame_batches": full_frame_batches,
            "roi_crop_batches": roi_crop_batches,
            "observed_full_frame_fraction": (full_frame_batches / total) if total else None,
            "observed_roi_crop_fraction": (roi_crop_batches / total) if total else None,
        }


@dataclass
class BreakoutRoiJointModelConfig(SplatfactoModelConfig):
    _target: Type = field(default_factory=lambda: BreakoutRoiJointModel)
    use_roi_l1_loss: bool = False
    use_roi_ssim_loss: bool = False
    use_roi_edge_loss: bool = False
    roi_l1_weight: float = 1.0
    roi_ssim_weight: float = 0.2
    roi_edge_weight: float = 0.1
    roi_total_multiplier: float = 2.0
    freeze_densification_during_roi_refine: bool = False
    runtime_evidence_path: Path | None = None
    loaded_checkpoint_path: str = ""
    loaded_checkpoint_step: int = -1
    trainer_start_step: int = -1
    requested_additional_iterations: int = 0
    resolved_final_trainer_step: int = -1
    refinement_model_step_origin: int = 0
    baseline_rasterize_mode: str = ""


class BreakoutRoiJointModel(SplatfactoModel):
    config: BreakoutRoiJointModelConfig

    def __init__(self, *args, **kwargs):
        self._roi_loss_stats = {
            "roi_batches": 0,
            "roi_l1_sum": 0.0,
            "roi_ssim_sum": 0.0,
            "roi_edge_sum": 0.0,
            "roi_total_sum": 0.0,
            "roi_loss_gradient_nonzero_batches": 0,
            "roi_loss_gradient_nonzero": False,
            "roi_loss_grad_norm_max": 0.0,
        }
        super().__init__(*args, **kwargs)

    def populate_modules(self):
        if self.config.freeze_densification_during_roi_refine:
            self.config.stop_screen_size_at = 0
            self.config.stop_split_at = 0
        super().populate_modules()

    def step_cb(self, optimizers, step):
        self.step = self.config.refinement_model_step_origin + step
        self.optimizers = optimizers.optimizers

    def step_post_backward(self, step):
        assert self.step == self.config.refinement_model_step_origin + step
        if self.config.freeze_densification_during_roi_refine:
            return
        self.strategy.step_post_backward(
            params=self.gauss_params,
            optimizers=self.optimizers,
            state=self.strategy_state,
            step=self.step,
            info=self.info,
            packed=False,
        )

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        gt_img = self.composite_with_background(self.get_gt_img(batch["image"]), outputs["background"])
        pred_img = outputs["rgb"]

        if "mask" in batch:
            mask = self._downscale_if_required(batch["mask"])
            mask = mask.to(self.device)
            assert mask.shape[:2] == gt_img.shape[:2] == pred_img.shape[:2]
            gt_img = gt_img * mask
            pred_img = pred_img * mask

        ll1 = torch.abs(gt_img - pred_img).mean()
        simloss = 1 - self.ssim(gt_img.permute(2, 0, 1)[None, ...], pred_img.permute(2, 0, 1)[None, ...])
        if self.config.use_scale_regularization and self.step % 10 == 0:
            scale_exp = torch.exp(self.scales)
            scale_reg = (
                torch.maximum(
                    scale_exp.amax(dim=-1) / scale_exp.amin(dim=-1),
                    torch.tensor(self.config.max_gauss_ratio),
                )
                - self.config.max_gauss_ratio
            )
            scale_reg = 0.1 * scale_reg.mean()
        else:
            scale_reg = torch.tensor(0.0).to(self.device)

        roi_bounds = batch.get("roi_loss_bounds")
        if isinstance(roi_bounds, torch.Tensor):
            roi_bounds_tuple = tuple(int(value) for value in roi_bounds.detach().cpu().tolist())
        else:
            roi_bounds_tuple = None
        roi_terms = compute_roi_loss_terms(
            gt_img=gt_img,
            pred_img=pred_img,
            roi_bounds=roi_bounds_tuple,
            ssim_module=self.ssim,
            use_roi_l1_loss=self.config.use_roi_l1_loss,
            use_roi_ssim_loss=self.config.use_roi_ssim_loss,
            use_roi_edge_loss=self.config.use_roi_edge_loss,
            roi_l1_weight=self.config.roi_l1_weight,
            roi_ssim_weight=self.config.roi_ssim_weight,
            roi_edge_weight=self.config.roi_edge_weight,
            roi_total_multiplier=self.config.roi_total_multiplier,
        )
        if roi_bounds_tuple is not None:
            self._roi_loss_stats["roi_batches"] += 1
            self._roi_loss_stats["roi_l1_sum"] += float(roi_terms["roi_l1_loss"].detach().cpu())
            self._roi_loss_stats["roi_ssim_sum"] += float(roi_terms["roi_ssim_loss"].detach().cpu())
            self._roi_loss_stats["roi_edge_sum"] += float(roi_terms["roi_edge_loss"].detach().cpu())
            self._roi_loss_stats["roi_total_sum"] += float(roi_terms["roi_loss_total"].detach().cpu())
            if roi_terms["roi_loss_total"].requires_grad and float(roi_terms["roi_loss_total"].detach().cpu()) > 0.0:
                roi_grad = torch.autograd.grad(
                    roi_terms["roi_loss_total"],
                    pred_img,
                    retain_graph=True,
                    allow_unused=True,
                )[0]
                grad_norm = float(roi_grad.abs().sum().detach().cpu()) if roi_grad is not None else 0.0
                self._roi_loss_stats["roi_loss_grad_norm_max"] = max(
                    self._roi_loss_stats["roi_loss_grad_norm_max"],
                    grad_norm,
                )
                if grad_norm > 0.0:
                    self._roi_loss_stats["roi_loss_gradient_nonzero_batches"] += 1
                    self._roi_loss_stats["roi_loss_gradient_nonzero"] = True

        loss_dict = {
            "main_loss": (1 - self.config.ssim_lambda) * ll1 + self.config.ssim_lambda * simloss,
            "scale_reg": scale_reg,
            **roi_terms,
        }

        if self.training:
            self.camera_optimizer.get_loss_dict(loss_dict)
            if self.config.use_bilateral_grid:
                from nerfstudio.model_components.lib_bilagrid import total_variation_loss

                loss_dict["tv_loss"] = 10 * total_variation_loss(self.bil_grids.grids)

        return loss_dict

    def get_runtime_evidence(self) -> dict[str, Any]:
        roi_batches = self._roi_loss_stats["roi_batches"]
        return {
            "mean_roi_l1_contribution": (self._roi_loss_stats["roi_l1_sum"] / roi_batches) if roi_batches else 0.0,
            "mean_roi_ssim_contribution": (self._roi_loss_stats["roi_ssim_sum"] / roi_batches) if roi_batches else 0.0,
            "mean_roi_edge_contribution": (self._roi_loss_stats["roi_edge_sum"] / roi_batches) if roi_batches else 0.0,
            "mean_roi_total_loss": (self._roi_loss_stats["roi_total_sum"] / roi_batches) if roi_batches else 0.0,
            "roi_loss_gradient_nonzero": self._roi_loss_stats["roi_loss_gradient_nonzero"],
            "roi_loss_gradient_nonzero_batches": self._roi_loss_stats["roi_loss_gradient_nonzero_batches"],
            "roi_loss_grad_norm_max": self._roi_loss_stats["roi_loss_grad_norm_max"],
        }

    def get_training_callbacks(
        self, training_callback_attributes: TrainingCallbackAttributes
    ) -> list[TrainingCallback]:
        callbacks = super().get_training_callbacks(training_callback_attributes)
        callbacks.append(
            TrainingCallback(
                [TrainingCallbackLocation.AFTER_TRAIN],
                self.write_runtime_evidence,
                args=[training_callback_attributes.pipeline.datamanager, training_callback_attributes.trainer],
            )
        )
        return callbacks

    def write_runtime_evidence(self, datamanager, trainer, step: int) -> None:
        if self.config.runtime_evidence_path is None:
            return
        payload: dict[str, Any] = {}
        evidence_path = self.config.runtime_evidence_path
        if evidence_path.exists():
            payload = json.loads(evidence_path.read_text(encoding="utf-8"))
        payload.update(
            {
                "loaded_checkpoint_path": self.config.loaded_checkpoint_path,
                "loaded_checkpoint_step": self.config.loaded_checkpoint_step,
                "trainer_start_step": self.config.trainer_start_step,
                "requested_additional_refinement_iterations": self.config.requested_additional_iterations,
                "resolved_final_trainer_step": self.config.resolved_final_trainer_step,
                "refinement_model_step_origin": self.config.refinement_model_step_origin,
                "actual_final_trainer_step": step,
                "baseline_rasterize_mode": self.config.baseline_rasterize_mode,
                "resolved_rasterize_mode": self.config.rasterize_mode,
            }
        )
        if hasattr(datamanager, "get_runtime_evidence"):
            payload.update(datamanager.get_runtime_evidence())
        payload.update(self.get_runtime_evidence())
        if hasattr(trainer, "get_refinement_update_evidence"):
            payload.update(trainer.get_refinement_update_evidence())
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def breakout_roi_joint_v1_method() -> MethodSpecification:
    return MethodSpecification(
        config=BreakoutRoiJointTrainerConfig(
            method_name="breakout-roi-joint-v1",
            steps_per_eval_image=100,
            steps_per_eval_batch=0,
            steps_per_save=2000,
            steps_per_eval_all_images=1000,
            max_num_iterations=30000,
            mixed_precision=False,
            pipeline=VanillaPipelineConfig(
                datamanager=BreakoutRoiJointDatamanagerConfig(
                    dataparser=ColmapDataParserConfig(load_3D_points=True),
                    cache_images_type="uint8",
                ),
                model=BreakoutRoiJointModelConfig(
                    rasterize_mode="antialiased",
                ),
            ),
            optimizers={
                "means": {
                    "optimizer": AdamOptimizerConfig(lr=REFINEMENT_LRS["means"], eps=1e-15),
                    "scheduler": ExponentialDecaySchedulerConfig(
                        lr_final=1.6e-6,
                        max_steps=2000,
                    ),
                },
                "features_dc": {
                    "optimizer": AdamOptimizerConfig(lr=REFINEMENT_LRS["features_dc"], eps=1e-15),
                    "scheduler": None,
                },
                "features_rest": {
                    "optimizer": AdamOptimizerConfig(lr=REFINEMENT_LRS["features_rest"], eps=1e-15),
                    "scheduler": None,
                },
                "opacities": {
                    "optimizer": AdamOptimizerConfig(lr=REFINEMENT_LRS["opacities"], eps=1e-15),
                    "scheduler": None,
                },
                "scales": {
                    "optimizer": AdamOptimizerConfig(lr=REFINEMENT_LRS["scales"], eps=1e-15),
                    "scheduler": None,
                },
                "quats": {
                    "optimizer": AdamOptimizerConfig(lr=REFINEMENT_LRS["quats"], eps=1e-15),
                    "scheduler": None,
                },
                "camera_opt": {
                    "optimizer": AdamOptimizerConfig(lr=REFINEMENT_LRS["camera_opt"], eps=1e-15),
                    "scheduler": ExponentialDecaySchedulerConfig(
                        lr_final=5e-7, max_steps=2000
                    ),
                },
                "bilateral_grid": {
                    "optimizer": AdamOptimizerConfig(lr=REFINEMENT_LRS["bilateral_grid"], eps=1e-15),
                    "scheduler": ExponentialDecaySchedulerConfig(
                        lr_final=1e-4, max_steps=2000
                    ),
                },
            },
            viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
            vis="viewer",
        ),
        description="Mixed full-frame plus ROI-crop refinement for BTS subject quality.",
    )
