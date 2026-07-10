from __future__ import annotations

import json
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
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.models.splatfacto import SplatfactoModel, SplatfactoModelConfig
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig
from nerfstudio.plugins.types import MethodSpecification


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
                "actual_final_trainer_step": step,
                "baseline_rasterize_mode": self.config.baseline_rasterize_mode,
                "resolved_rasterize_mode": self.config.rasterize_mode,
            }
        )
        if hasattr(datamanager, "get_runtime_evidence"):
            payload.update(datamanager.get_runtime_evidence())
        payload.update(self.get_runtime_evidence())
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def breakout_roi_joint_v1_method() -> MethodSpecification:
    return MethodSpecification(
        config=TrainerConfig(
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
                    "optimizer": AdamOptimizerConfig(lr=1.6e-4, eps=1e-15),
                    "scheduler": ExponentialDecaySchedulerConfig(
                        lr_final=1.6e-6,
                        max_steps=30000,
                    ),
                },
                "features_dc": {
                    "optimizer": AdamOptimizerConfig(lr=0.0025, eps=1e-15),
                    "scheduler": None,
                },
                "features_rest": {
                    "optimizer": AdamOptimizerConfig(lr=0.0025 / 20, eps=1e-15),
                    "scheduler": None,
                },
                "opacities": {
                    "optimizer": AdamOptimizerConfig(lr=0.05, eps=1e-15),
                    "scheduler": None,
                },
                "scales": {
                    "optimizer": AdamOptimizerConfig(lr=0.005, eps=1e-15),
                    "scheduler": None,
                },
                "quats": {"optimizer": AdamOptimizerConfig(lr=0.001, eps=1e-15), "scheduler": None},
                "camera_opt": {
                    "optimizer": AdamOptimizerConfig(lr=1e-4, eps=1e-15),
                    "scheduler": ExponentialDecaySchedulerConfig(
                        lr_final=5e-7, max_steps=30000, warmup_steps=1000, lr_pre_warmup=0
                    ),
                },
                "bilateral_grid": {
                    "optimizer": AdamOptimizerConfig(lr=2e-3, eps=1e-15),
                    "scheduler": ExponentialDecaySchedulerConfig(
                        lr_final=1e-4, max_steps=30000, warmup_steps=1000, lr_pre_warmup=0
                    ),
                },
            },
            viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
            vis="viewer",
        ),
        description="Mixed full-frame plus ROI-crop refinement for BTS subject quality.",
    )
