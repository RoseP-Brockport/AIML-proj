"""Deterministic reference-artwork style signature extraction and alignment scoring."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class ReferenceGuidance:
    """Compact statistical tonal & palette signature extracted from a reference artwork."""

    mean_luminance: float
    contrast_rms: float
    saturation_mean: float
    palette_temperature: str  # "cool" | "warm" | "neutral"
    mean_rgb: tuple[float, float, float]
    hue_hist: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_reference_guidance(image_or_path: str | Path | np.ndarray) -> ReferenceGuidance:
    """Extract tonal, contrast, saturation, and palette signature from a local reference image."""
    if isinstance(image_or_path, np.ndarray):
        rgb = image_or_path[:, :, :3].astype(np.uint8)
    else:
        with Image.open(Path(image_or_path)) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)

    if max(rgb.shape[:2]) > 384:
        scale = 384.0 / max(rgb.shape[:2])
        rgb = cv2.resize(
            rgb,
            (max(16, int(round(rgb.shape[1] * scale))), max(16, int(round(rgb.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0], None, [18], [0, 180]).flatten()
    hist_norm = hist / max(1.0, float(np.sum(hist)))

    r_m = float(np.mean(rgb[:, :, 0]))
    g_m = float(np.mean(rgb[:, :, 1]))
    b_m = float(np.mean(rgb[:, :, 2]))
    temp = "cool" if (b_m - r_m) > 12.0 else ("warm" if (r_m - b_m) > 12.0 else "neutral")

    return ReferenceGuidance(
        mean_luminance=round(float(np.mean(gray)), 2),
        contrast_rms=round(float(np.std(gray)), 2),
        saturation_mean=round(float(np.mean(hsv[:, :, 1]) / 255.0), 4),
        palette_temperature=temp,
        mean_rgb=(round(r_m, 2), round(g_m, 2), round(b_m, 2)),
        hue_hist=tuple(round(float(v), 5) for v in hist_norm),
    )


def score_reference_alignment(cand_rgb: np.ndarray, ref: ReferenceGuidance) -> float:
    """Return [0, 1] similarity between candidate artwork and a reference artwork signature."""
    c_sig = extract_reference_guidance(cand_rgb)
    lum_sim = float(np.clip(1.0 - abs(c_sig.mean_luminance - ref.mean_luminance) / 110.0, 0.0, 1.0))
    con_sim = float(np.clip(1.0 - abs(c_sig.contrast_rms - ref.contrast_rms) / 48.0, 0.0, 1.0))
    sat_sim = float(np.clip(1.0 - abs(c_sig.saturation_mean - ref.saturation_mean) / 0.45, 0.0, 1.0))

    h1 = np.array(c_sig.hue_hist, dtype=np.float32)
    h2 = np.array(ref.hue_hist, dtype=np.float32)
    denom = float(np.linalg.norm(h1) * np.linalg.norm(h2))
    hue_cos = float(np.clip(np.dot(h1, h2) / denom, 0.0, 1.0)) if denom > 1e-6 else 0.5

    return float(np.clip(0.35 * hue_cos + 0.25 * sat_sim + 0.20 * con_sim + 0.20 * lum_sim, 0.0, 1.0))
