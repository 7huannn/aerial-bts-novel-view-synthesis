from __future__ import annotations

import math

import cv2
import numpy as np


def image_metrics(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    if reference.shape != prediction.shape:
        raise ValueError(f"shape mismatch: reference={reference.shape}, prediction={prediction.shape}")
    ref = reference.astype(np.float32) / 255.0
    pred = prediction.astype(np.float32) / 255.0
    mse = float(np.mean((ref - pred) ** 2))
    psnr = 99.0 if mse == 0.0 else -10.0 * math.log10(max(mse, 1e-12))
    return {
        "psnr": float(psnr),
        "ssim": windowed_ssim(ref, pred),
        "mae": float(np.mean(np.abs(ref - pred))),
    }


def windowed_ssim(ref: np.ndarray, pred: np.ndarray) -> float:
    c1, c2 = 0.01**2, 0.03**2
    values = []
    for channel in range(3):
        x, y = ref[..., channel], pred[..., channel]
        mux = cv2.GaussianBlur(x, (11, 11), 1.5)
        muy = cv2.GaussianBlur(y, (11, 11), 1.5)
        sigx = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mux * mux
        sigy = cv2.GaussianBlur(y * y, (11, 11), 1.5) - muy * muy
        sigxy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mux * muy
        score = ((2 * mux * muy + c1) * (2 * sigxy + c2)) / (
            (mux * mux + muy * muy + c1) * (sigx + sigy + c2)
        )
        values.append(float(np.mean(score)))
    return float(np.mean(values))


def mean_metrics(items: list[dict[str, float]]) -> dict[str, float]:
    if not items:
        return {}
    return {key: float(np.mean([item[key] for item in items])) for key in items[0]}
