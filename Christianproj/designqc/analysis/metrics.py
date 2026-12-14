"""Conventional computer vision technical quality measurements."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CVTechnicalMetrics:
    """Deterministic image quality measurements complementary to CNN patch scoring."""

    laplacian_sharpness: float
    noise_sigma_est: float
    jpeg_blockiness: float
    contrast_rms: float
    dynamic_range_p5_p95: float
    mean_luminance: float
    shadow_clip_ratio: float
    highlight_clip_ratio: float
    saturation_mean: float
    color_cast_spread: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _estimate_noise_immerkaer(gray_f: np.ndarray) -> float:
    """Fast 3x3 high-pass MAD noise estimator (Immerkaer 1996)."""
    if gray_f.shape[0] < 3 or gray_f.shape[1] < 3:
        return 0.0
    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32)
    resp = cv2.filter2D(gray_f, cv2.CV_32F, kernel)
    h, w = resp.shape
    sigma = float(np.sum(np.abs(resp)) * np.sqrt(0.5 * np.pi) / (6.0 * max(1, (w - 2) * (h - 2))))
    return sigma


def _estimate_jpeg_blockiness(gray_f: np.ndarray) -> float:
    """Ratio of 8x8 block-boundary gradient energy to interior gradient energy."""
    h, w = gray_f.shape
    if h < 16 or w < 16:
        return 1.0
    dh = np.abs(np.diff(gray_f, axis=0))
    dw = np.abs(np.diff(gray_f, axis=1))
    b_rows = dh[7::8, :]
    b_cols = dw[:, 7::8]
    mask_r = np.ones(dh.shape[0], dtype=bool)
    mask_r[7::8] = False
    mask_c = np.ones(dw.shape[1], dtype=bool)
    mask_c[7::8] = False
    boundary = 0.5 * (float(np.mean(b_rows)) + float(np.mean(b_cols)))
    interior = 0.5 * (float(np.mean(dh[mask_r, :])) + float(np.mean(dw[:, mask_c])))
    return float(boundary / max(1e-3, interior))


def compute_cv_metrics(rgb_uint8: np.ndarray) -> CVTechnicalMetrics:
    """Compute conventional CV technical quality metrics on an HxWx3 uint8 RGB array."""
    if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb_uint8.shape}")
    rgb = rgb_uint8[:, :, :3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

    lap = cv2.Laplacian(gray, cv2.CV_32F)
    lap_var = float(np.var(lap))
    noise_est = _estimate_noise_immerkaer(gray)
    blockiness = _estimate_jpeg_blockiness(gray)

    contrast_rms = float(np.std(gray))
    p5, p95 = np.percentile(gray, [5.0, 95.0])
    dyn_range = float(p95 - p5)
    mean_lum = float(np.mean(gray))
    shadow_clip = float(np.mean(gray <= 3.0))
    highlight_clip = float(np.mean(gray >= 252.0))
    sat_mean = float(np.mean(hsv[:, :, 1]) / 255.0)

    chan_means = np.mean(rgb.astype(np.float32), axis=(0, 1))
    cast_spread = float(np.max(chan_means) - np.min(chan_means))

    return CVTechnicalMetrics(
        laplacian_sharpness=round(lap_var, 3),
        noise_sigma_est=round(noise_est, 3),
        jpeg_blockiness=round(blockiness, 4),
        contrast_rms=round(contrast_rms, 3),
        dynamic_range_p5_p95=round(dyn_range, 3),
        mean_luminance=round(mean_lum, 3),
        shadow_clip_ratio=round(shadow_clip, 5),
        highlight_clip_ratio=round(highlight_clip, 5),
        saturation_mean=round(sat_mean, 4),
        color_cast_spread=round(cast_spread, 3),
    )
