from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Type

import torch
from nerfstudio.configs.method_configs import all_methods
from nerfstudio.models.splatfacto import SplatfactoModel, SplatfactoModelConfig
from nerfstudio.plugins.types import MethodSpecification


def radial_frequency_masks(
    height: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    low_radius: float,
    high_progress: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a fixed low-frequency disk and an expanding higher-frequency band."""
    if not 0.0 < low_radius < 1.0:
        raise ValueError("low_radius must be between 0 and 1")
    progress = min(1.0, max(0.0, high_progress))
    fy = torch.fft.fftfreq(height, device=device, dtype=dtype) / 0.5
    fx = torch.fft.rfftfreq(width, device=device, dtype=dtype) / 0.5
    radius = torch.sqrt(fy[:, None].square() + fx[None, :].square()) / 2**0.5
    low = radius <= low_radius
    high_limit = low_radius + progress * (1.0 - low_radius)
    high = (radius > low_radius) & (radius <= high_limit)
    return low, high


def frequency_discrepancy(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """FreGS-style orthonormal amplitude and circular-phase discrepancy."""
    if prediction.shape != reference.shape or prediction.ndim != 3:
        raise ValueError("prediction and reference must be matching HWC tensors")
    if not torch.any(mask):
        return prediction.new_zeros(())
    pred_fft = torch.fft.rfft2(prediction.float(), dim=(0, 1), norm="ortho")
    ref_fft = torch.fft.rfft2(reference.float(), dim=(0, 1), norm="ortho")
    selected = mask[..., None].expand_as(pred_fft)
    amplitude = torch.abs(torch.abs(pred_fft[selected]) - torch.abs(ref_fft[selected])).mean()
    phase_delta = torch.angle(pred_fft[selected]) - torch.angle(ref_fft[selected])
    phase = (1.0 - torch.cos(phase_delta)).mean()
    return amplitude + phase


@dataclass
class FrequencySplatfactoModelConfig(SplatfactoModelConfig):
    _target: Type = field(default_factory=lambda: FrequencySplatfactoModel)
    frequency_low_radius: float = 0.125
    frequency_high_start: int = 500
    frequency_end: int = 15000
    frequency_low_weight: float = 0.01
    frequency_high_weight: float = 0.01


class FrequencySplatfactoModel(SplatfactoModel):
    config: FrequencySplatfactoModelConfig

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        loss_dict = super().get_loss_dict(outputs, batch, metrics_dict)
        if not self.training or self.step >= self.config.frequency_end:
            return loss_dict

        reference = self.composite_with_background(self.get_gt_img(batch["image"]), outputs["background"])
        prediction = outputs["rgb"]
        if "mask" in batch:
            image_mask = self._downscale_if_required(batch["mask"]).to(self.device)
            reference = reference * image_mask
            prediction = prediction * image_mask

        progress = (self.step - self.config.frequency_high_start) / max(
            1, self.config.frequency_end - self.config.frequency_high_start
        )
        low_mask, high_mask = radial_frequency_masks(
            prediction.shape[0],
            prediction.shape[1],
            device=prediction.device,
            dtype=prediction.dtype,
            low_radius=self.config.frequency_low_radius,
            high_progress=progress,
        )
        loss_dict["frequency_low_loss"] = self.config.frequency_low_weight * frequency_discrepancy(
            prediction, reference, low_mask
        )
        if self.step > self.config.frequency_high_start:
            loss_dict["frequency_high_loss"] = self.config.frequency_high_weight * frequency_discrepancy(
                prediction, reference, high_mask
            )
        return loss_dict


def frequency_splatfacto_method() -> MethodSpecification:
    config = copy.deepcopy(all_methods["splatfacto"])
    config.method_name = "fregs-splatfacto"
    config.pipeline.model = FrequencySplatfactoModelConfig()
    return MethodSpecification(
        config=config,
        description="Splatfacto with isolated progressive Fourier supervision during densification.",
    )
