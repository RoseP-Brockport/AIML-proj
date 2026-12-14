"""Creative non-generative reuse of existing focal artwork into secondary echoes & reflections."""

from __future__ import annotations

import cv2
import numpy as np

from designqc.analysis.regions import RegionMap


def _extract_focal_cutout(rgb: np.ndarray, region_map: RegionMap) -> np.ndarray | None:
    """Extract an antialiased RGBA cutout of the primary focal graphic if bounding box exists."""
    h, w = rgb.shape[:2]
    box = region_map.primary_box
    if box is None:
        return None
    bx, by, bw, bh = box
    x0 = max(0, int(bx - bw * 0.08))
    y0 = max(0, int(by - bh * 0.08))
    x1 = min(w, int(bx + bw * 1.08))
    y1 = min(h, int(by + bh * 1.08))
    if (x1 - x0) < 20 or (y1 - y0) < 20:
        return None

    crop_rgb = rgb[y0:y1, x0:x1]
    crop_mask = region_map.primary_focal[y0:y1, x0:x1]
    if crop_mask.shape != crop_rgb.shape[:2]:
        crop_mask = cv2.resize(crop_mask, (crop_rgb.shape[1], crop_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Sharpen soft mask around core boundary while preserving feathering
    thresh = max(0.32, float(np.percentile(crop_mask, 55)))
    alpha = np.clip((crop_mask - thresh * 0.65) / max(0.15, 1.0 - thresh * 0.65), 0.0, 1.0)
    alpha_u8 = (alpha * 255.0).astype(np.uint8)
    if np.mean(alpha_u8 > 32) < 0.08:
        return None
    return np.dstack([crop_rgb, alpha_u8])


def generate_element_reuse_layer(
    rgb_uint8: np.ndarray,
    region_map: RegionMap,
    actions: list[str] | tuple[str, ...],
    *,
    seed: int = 42,
    intensity: float = 0.85,
) -> np.ndarray:
    """Create an editable transparent RGBA layer reusing extracted focal shapes cleanly."""
    rgb = rgb_uint8[:, :, :3]
    h, w = rgb.shape[:2]
    out = np.zeros((h, w, 4), dtype=np.float32)
    if not actions or region_map.reliability < 0.32:
        return out.astype(np.uint8)

    cutout = _extract_focal_cutout(rgb, region_map)
    if cutout is None:
        return out.astype(np.uint8)

    ch, cw = cutout.shape[:2]
    s = float(np.clip(intensity, 0.25, 1.35))
    bx, by, bw, bh = region_map.primary_box or [int(w * 0.3), int(h * 0.3), cw, ch]

    def _paste_rgba(src_rgba: np.ndarray, cx: int, cy: int, opacity: float = 1.0) -> None:
        sh, sw = src_rgba.shape[:2]
        x0 = cx - sw // 2
        y0 = cy - sh // 2
        x1, y1 = x0 + sw, y0 + sh
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(w, x1), min(h, y1)
        if dx1 <= dx0 or dy1 <= dy0:
            return
        sx0, sy0 = dx0 - x0, dy0 - y0
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
        patch = src_rgba[sy0:sy1, sx0:sx1].astype(np.float32)
        pa = (patch[:, :, 3:4] / 255.0) * float(np.clip(opacity, 0.0, 1.0))
        oa = out[dy0:dy1, dx0:dx1, 3:4] / 255.0
        new_a = np.clip(pa + oa * (1.0 - pa), 0.0, 1.0)
        out[dy0:dy1, dx0:dx1, :3] = patch[:, :, :3] * pa + out[dy0:dy1, dx0:dx1, :3] * (1.0 - pa)
        out[dy0:dy1, dx0:dx1, 3:4] = new_a * 255.0

    # 1. Soft Reflection beneath focal graphic
    if "soft_reflection" in actions:
        refl_h = max(16, int(round(ch * 0.55)))
        flipped = cv2.flip(cutout, 0)
        flipped = cv2.resize(flipped, (cw, refl_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        fade = np.linspace(0.55, 0.0, refl_h, dtype=np.float32)[:, None]
        flipped[:, :, 3] *= fade * float(np.clip(0.55 * s, 0.15, 0.75))
        flipped_u8 = np.clip(flipped, 0, 255).astype(np.uint8)
        cx = int(round(bx + bw * 0.5))
        cy = int(round(min(h - refl_h // 2 - 4, by + bh + refl_h * 0.42)))
        _paste_rgba(flipped_u8, cx, cy)

    # 2. Motion Trail behind primary focal graphic opposite light direction
    if "motion_trail" in actions:
        lx, ly = region_map.light_direction
        cx, cy = int(round(bx + bw * 0.5)), int(round(by + bh * 0.5))
        for step in (1, 2):
            trail = cv2.GaussianBlur(cutout, (0, 0), sigmaX=3.0 * step)
            _paste_rgba(
                trail,
                int(round(cx - lx * 14 * step)),
                int(round(cy - ly * 14 * step)),
                opacity=float(np.clip(0.24 * s / step, 0.08, 0.35)),
            )

    # 3. Scaled Secondary Orbital Echoes placed cleanly outside primary object & text zones
    if "scaled_echoes" in actions:
        candidates_pos: list[tuple[int, int, float]] = []
        fcx_px, fcy_px = bx + bw * 0.5, by + bh * 0.5
        if region_map.negative_space_spots:
            for idx, spot in enumerate(region_map.negative_space_spots[:3]):
                sx, sy, sw_s, sh_s = spot
                ex, ey = int(sx + sw_s * 0.5), int(sy + sh_s * 0.5)
                if abs(ex - fcx_px) < bw * 0.55 and abs(ey - fcy_px) < bh * 0.55:
                    continue
                sc = 0.22 if len(candidates_pos) == 0 else 0.28
                candidates_pos.append((ex, ey, sc))
                if len(candidates_pos) >= 2:
                    break
        if len(candidates_pos) < 2:
            # Framing diagonal spots outside central focal circle & top/bottom margin
            candidates_pos = [
                (max(int(w * 0.12), int(fcx_px - bw * 0.82)), max(int(h * 0.24), int(fcy_px - bh * 0.42)), 0.22),
                (min(int(w * 0.88), int(fcx_px + bw * 0.78)), min(int(h * 0.78), int(fcy_px + bh * 0.42)), 0.28),
            ]

        for ex, ey, escale in candidates_pos:
            ew = max(16, int(round(cw * escale)))
            eh = max(16, int(round(ch * escale)))
            echo = cv2.resize(cutout, (ew, eh), interpolation=cv2.INTER_AREA).astype(np.float32)
            # Soft radial alpha vignette on cutout so corners never show rectangular edges
            yy_e, xx_e = np.mgrid[0:eh, 0:ew].astype(np.float32)
            rad = ((xx_e - ew * 0.5) / max(1.0, ew * 0.48)) ** 2 + ((yy_e - eh * 0.5) / max(1.0, eh * 0.48)) ** 2
            echo[:, :, 3] *= np.clip(1.0 - rad ** 2, 0.0, 1.0)
            if abs(ex - fcx_px) < bw * 0.48 and abs(ey - fcy_px) < bh * 0.48:
                continue
            _paste_rgba(np.clip(echo, 0, 255).astype(np.uint8), ex, ey, opacity=float(np.clip(0.92 * s, 0.40, 0.96)))

    # Clear out any accidental overlap with primary text zones so titles always sit crisp on top
    txt = region_map.text_zones
    if txt.shape != (h, w):
        txt = cv2.resize(txt, (w, h), interpolation=cv2.INTER_LINEAR)
    out[:, :, 3] *= np.clip(1.0 - 0.92 * txt, 0.05, 1.0)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)
