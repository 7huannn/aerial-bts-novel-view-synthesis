from __future__ import annotations

import math

import numpy as np


def white_mask_like(reference: np.ndarray) -> np.ndarray:
    return np.full(reference.shape[:2], 255, dtype=np.uint8)


def compare_images(reference: np.ndarray, prediction: np.ndarray, mask: np.ndarray) -> dict:
    valid = mask > 0
    ref = reference.astype(np.float32) / 255.0
    pred = prediction.astype(np.float32) / 255.0
    if not np.any(valid):
        valid = np.ones(mask.shape, dtype=bool)
    diff = ref[valid] - pred[valid]
    mse = float(np.mean(diff * diff))
    psnr = float(99.0 if mse == 0.0 else -10.0 * math.log10(max(mse, 1e-12)))
    ssim = simple_ssim(ref, pred, valid)
    lpips_proxy = float(np.mean(np.abs(diff)))
    return {"psnr": psnr, "ssim": ssim, "lpips_proxy": lpips_proxy}


def compare_images_full_frame(reference: np.ndarray, prediction: np.ndarray) -> dict:
    return compare_images(reference, prediction, white_mask_like(reference))


def simple_ssim(ref: np.ndarray, pred: np.ndarray, valid: np.ndarray) -> float:
    c1 = 0.01**2
    c2 = 0.03**2
    ref_gray = ref.mean(axis=2)
    pred_gray = pred.mean(axis=2)
    ref_vals = ref_gray[valid]
    pred_vals = pred_gray[valid]
    mu_x = float(ref_vals.mean())
    mu_y = float(pred_vals.mean())
    sigma_x = float(ref_vals.var())
    sigma_y = float(pred_vals.var())
    sigma_xy = float(((ref_vals - mu_x) * (pred_vals - mu_y)).mean())
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float(num / den) if den else 0.0


def reduce_metrics(items: list[dict]) -> dict:
    if not items:
        return aggregate_empty_metrics()
    return {key: float(np.mean([item[key] for item in items])) for key in items[0]}


def aggregate_empty_metrics() -> dict:
    return {"psnr": 0.0, "ssim": 0.0, "lpips_proxy": 1.0}


def try_create_lpips(device) -> object | None:
    try:
        import lpips
    except ImportError:
        return None
    model = lpips.LPIPS(net="alex")
    return model.to(device).eval()


def try_create_dists(device) -> object | None:
    try:
        from DISTS_pytorch import DISTS
    except ImportError:
        try:
            from piq import DISTS
        except ImportError:
            return None
    model = DISTS()
    return model.to(device).eval()


def compute_lpips_value(model, reference: np.ndarray, prediction: np.ndarray, mask: np.ndarray | None = None) -> float:
    import torch

    ref = reference.astype(np.float32) / 255.0
    pred = prediction.astype(np.float32) / 255.0
    if mask is not None:
        valid = (mask > 0).astype(np.float32)[..., None]
        ref = ref * valid
        pred = pred * valid
    ref_tensor = torch.from_numpy(ref).permute(2, 0, 1).unsqueeze(0).to(next(model.parameters()).device)
    pred_tensor = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).to(next(model.parameters()).device)
    ref_tensor = ref_tensor * 2.0 - 1.0
    pred_tensor = pred_tensor * 2.0 - 1.0
    with torch.no_grad():
        value = model(ref_tensor, pred_tensor)
    return float(value.item())


def compute_dists_value(model, reference: np.ndarray, prediction: np.ndarray, mask: np.ndarray | None = None) -> float:
    import torch

    ref = reference.astype(np.float32) / 255.0
    pred = prediction.astype(np.float32) / 255.0
    if mask is not None:
        valid = (mask > 0).astype(np.float32)[..., None]
        ref = ref * valid
        pred = pred * valid
    ref_tensor = torch.from_numpy(ref).permute(2, 0, 1).unsqueeze(0).to(next(model.parameters()).device)
    pred_tensor = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).to(next(model.parameters()).device)
    with torch.no_grad():
        value = model(ref_tensor, pred_tensor)
    return float(value.item())
