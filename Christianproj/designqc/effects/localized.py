"""Deterministic local region segmentation masks for context-aware artwork effects."""

from __future__ import annotations

import cv2
import numpy as np


def compute_region_masks(
    rgb_uint8: np.ndarray,
    *,
    protected_regions: tuple[tuple[int, int, int, int], ...] = (),
) -> dict[str, np.ndarray]:
    """Compute soft float32 [0, 1] spatial masks for background, foreground, text, and safety.

    Returns dict with keys:
      - ``foreground``: salient central/detail subject regions
      - ``background``: inverse of foreground (surrounding canvas/backdrop)
      - ``text_protect``: high-contrast fine edge/stroke mask to shield small typography
      - ``editable``: 1.0 everywhere except ``protected_regions`` (feathered 0.0 inside boxes)
    """
    rgb = rgb_uint8[:, :, :3]
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 1. Foreground saliency via multi-scale Lab color contrast + center prior
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Sample border mean Lab color as backdrop estimate
    my, mx = max(2, h // 10), max(2, w // 10)
    border = np.concatenate(
        [
            lab[:my, :, :].reshape(-1, 3),
            lab[-my:, :, :].reshape(-1, 3),
            lab[:, :mx, :].reshape(-1, 3),
            lab[:, -mx:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_lab = np.median(border, axis=0)
    color_dist = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)

    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    blur_lap = cv2.GaussianBlur(lap, (0, 0), sigmaX=max(3.0, min(h, w) * 0.03))
    sal_raw = color_dist * 0.65 + blur_lap * 1.4

    # Gentle radial center bias so framing focal areas weight toward foreground
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - (w - 1) * 0.5) / max(1.0, w * 0.5)
    ny = (yy - (h - 1) * 0.5) / max(1.0, h * 0.5)
    center_prior = np.exp(-1.15 * (nx * nx + ny * ny))

    p90 = max(1.0, float(np.percentile(sal_raw, 92)))
    sal_norm = np.clip(sal_raw / p90, 0.0, 1.0)
    fg = np.clip(0.75 * sal_norm + 0.25 * sal_norm * center_prior, 0.0, 1.0)
    fg = cv2.GaussianBlur(fg, (0, 0), sigmaX=max(4.0, min(h, w) * 0.025))
    fg = np.clip(fg * 1.25, 0.0, 1.0).astype(np.float32)
    bg = np.clip(1.0 - fg, 0.0, 1.0).astype(np.float32)

    # 2. High-contrast crisp stroke mask (typography / thin graphic linework)
    fine_lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    thresh = max(18.0, float(np.percentile(fine_lap, 88)))
    strokes = (fine_lap > thresh).astype(np.float32)
    k = max(3, int(round(min(h, w) * 0.008)) | 1)
    strokes = cv2.dilate(strokes, np.ones((k, k), dtype=np.uint8))
    strokes = cv2.GaussianBlur(strokes, (0, 0), sigmaX=1.2)
    text_protect = np.clip(strokes, 0.0, 1.0).astype(np.float32)

    # 3. Protected region exclusion matte (feathered 0 inside user-selected boxes)
    editable = np.ones((h, w), dtype=np.float32)
    if protected_regions:
        for rx, ry, rw, rh in protected_regions:
            x0 = max(0, int(rx))
            y0 = max(0, int(ry))
            x1 = min(w, int(rx + rw))
            y1 = min(h, int(ry + rh))
            if x1 > x0 and y1 > y0:
                editable[y0:y1, x0:x1] = 0.0
        editable = cv2.GaussianBlur(editable, (0, 0), sigmaX=3.0)

    return {
        "foreground": fg,
        "background": bg,
        "text_protect": text_protect,
        "editable": editable,
    }
