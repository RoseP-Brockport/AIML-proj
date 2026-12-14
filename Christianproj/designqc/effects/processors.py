"""OpenCV/Pillow procedural effect processors preserving transparency and resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .localized import compute_region_masks


def apply_opencv_effect_array(
    img_arr: np.ndarray, effect_id: str, params: dict[str, Any] | None = None
) -> np.ndarray:
    """Apply an OpenCV-backed procedural effect to an RGB or RGBA uint8 array."""
    p = dict(params or {})
    has_alpha = img_arr.ndim == 3 and img_arr.shape[2] == 4
    rgb = img_arr[:, :, :3].astype(np.float32)
    h, w, _ = rgb.shape

    if effect_id == "vignette":
        strength = float(np.clip(p.get("strength", 0.28), 0.05, 0.70))
        feather = float(np.clip(p.get("feather", 0.65), 0.25, 1.0))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - (w - 1) * 0.5) / max(1.0, w * 0.5)
        ny = (yy - (h - 1) * 0.5) / max(1.0, h * 0.5)
        dist = np.sqrt(nx * nx + ny * ny)
        falloff = np.clip((dist - (1.0 - feather)) / max(0.1, feather), 0.0, 1.4)
        mask = np.clip(1.0 - strength * (falloff * falloff), 0.25, 1.0)[:, :, None]
        fx_rgb = np.clip(rgb * mask, 0.0, 255.0)

    elif effect_id == "bloomGlow":
        intensity = float(np.clip(p.get("intensity", 0.35), 0.05, 0.85))
        radius = float(np.clip(p.get("radius", 10.0), 1.0, 40.0))
        thresh = float(np.clip(p.get("threshold", 175), 80, 245))
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        bright_mask = np.clip((lum - thresh) / max(1.0, 255.0 - thresh), 0.0, 1.0)[:, :, None]
        bright_only = rgb * bright_mask
        ksize = max(3, int(round(radius)) * 2 + 1)
        glow = cv2.GaussianBlur(bright_only, (ksize, ksize), sigmaX=radius * 0.6)
        rgb_norm = rgb / 255.0
        glow_norm = np.clip(glow * intensity / 255.0, 0.0, 1.0)
        screened = 1.0 - (1.0 - rgb_norm) * (1.0 - glow_norm)
        fx_rgb = np.clip(screened * 255.0, 0.0, 255.0)

    elif effect_id == "rimGlow":
        intensity = float(np.clip(p.get("intensity", 0.30), 0.05, 0.75))
        radius = float(np.clip(p.get("radius", 8.0), 1.0, 32.0))
        tint = np.array(p.get("tint_rgb", [170, 225, 255]), dtype=np.float32).reshape(1, 1, 3)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        mag_norm = np.clip(mag / max(15.0, float(np.percentile(mag, 95))), 0.0, 1.0)
        soft_edge = cv2.GaussianBlur(mag_norm, (0, 0), sigmaX=max(1.5, radius * 0.55))[:, :, None]
        fx_rgb = np.clip(rgb + intensity * soft_edge * tint * 0.65, 0.0, 255.0)

    elif effect_id == "chromaticAberration":
        shift = int(np.clip(p.get("shift_px", 2), 1, 8))
        blend = float(np.clip(p.get("blend", 0.55), 0.1, 1.0))
        r_shift = np.roll(rgb[:, :, 0], shift=shift, axis=1)
        b_shift = np.roll(rgb[:, :, 2], shift=-shift, axis=1)
        shifted = rgb.copy()
        shifted[:, :, 0] = r_shift
        shifted[:, :, 2] = b_shift
        fx_rgb = np.clip((1.0 - blend) * rgb + blend * shifted, 0.0, 255.0)

    elif effect_id == "halftone":
        cell = int(np.clip(p.get("cell_size", 6), 3, 16))
        blend = float(np.clip(p.get("blend", 0.22), 0.05, 0.5))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        pat = 0.5 + 0.5 * np.sin(2.0 * np.pi * xx / cell) * np.sin(2.0 * np.pi * yy / cell)
        gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
        dots = (gray > pat * 0.75).astype(np.float32) * 255.0
        dots_rgb = np.stack([dots, dots, dots], axis=-1)
        fx_rgb = np.clip((1.0 - blend) * rgb + blend * dots_rgb, 0.0, 255.0)

    elif effect_id == "gradientMap":
        sh = np.array(p.get("shadow_rgb", [18, 28, 52]), dtype=np.float32).reshape(1, 1, 3)
        mid = np.array(p.get("mid_rgb", [95, 130, 175]), dtype=np.float32).reshape(1, 1, 3)
        hi = np.array(p.get("highlight_rgb", [242, 240, 232]), dtype=np.float32).reshape(1, 1, 3)
        blend = float(np.clip(p.get("blend", 0.30), 0.05, 0.85))
        t = np.clip((0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0, 0.0, 1.0)[:, :, None]
        low_part = np.clip(t * 2.0, 0.0, 1.0)
        hi_part = np.clip((t - 0.5) * 2.0, 0.0, 1.0)
        mapped = np.where(t < 0.5, sh * (1.0 - low_part) + mid * low_part, mid * (1.0 - hi_part) + hi * hi_part)
        fx_rgb = np.clip((1.0 - blend) * rgb + blend * mapped, 0.0, 255.0)

    elif effect_id == "splitToning":
        sh = np.array(p.get("shadow_rgb", [20, 48, 92]), dtype=np.float32).reshape(1, 1, 3)
        hi = np.array(p.get("highlight_rgb", [255, 224, 185]), dtype=np.float32).reshape(1, 1, 3)
        balance = float(np.clip(p.get("balance", 0.5), 0.2, 0.8))
        blend = float(np.clip(p.get("blend", 0.25), 0.05, 0.65))
        t = np.clip((0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0, 0.0, 1.0)[:, :, None]
        sh_w = np.clip((balance - t) / max(0.1, balance), 0.0, 1.0)
        hi_w = np.clip((t - balance) / max(0.1, 1.0 - balance), 0.0, 1.0)
        toned = rgb * (1.0 - blend * (sh_w + hi_w) * 0.5) + blend * (sh_w * sh + hi_w * hi) * 0.65
        fx_rgb = np.clip(toned, 0.0, 255.0)

    elif effect_id == "filmGrain":
        intensity = float(np.clip(p.get("intensity", 0.14), 0.02, 0.45))
        size = float(np.clip(p.get("size", 1.2), 1.0, 3.0))
        seed = int(p.get("seed", 42))
        rng = np.random.default_rng(seed)
        gh, gw = max(4, int(round(h / size))), max(4, int(round(w / size)))
        noise_small = rng.normal(0.0, 26.0 * intensity / 0.15, size=(gh, gw)).astype(np.float32)
        if not bool(p.get("monochrome", True)):
            n3 = rng.normal(0.0, 24.0 * intensity / 0.15, size=(gh, gw, 3)).astype(np.float32)
            noise = cv2.resize(n3, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            noise = cv2.resize(noise_small, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
        lum = np.clip((0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0, 0.0, 1.0)[:, :, None]
        mid_weight = np.clip(1.0 - 2.2 * (lum - 0.5) ** 2, 0.25, 1.0)
        fx_rgb = np.clip(rgb + noise * mid_weight, 0.0, 255.0)

    elif effect_id == "scanlineDither":
        intensity = float(np.clip(p.get("intensity", 0.18), 0.04, 0.55))
        pitch = int(np.clip(p.get("pitch", 3), 2, 8))
        mode = str(p.get("mode", "scanline"))
        if mode == "bayer":
            bayer4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) / 16.0 - 0.5) * 48.0 * intensity
            tile = np.tile(bayer4, (h // 4 + 1, w // 4 + 1))[:h, :w, None]
            fx_rgb = np.clip(rgb + tile, 0.0, 255.0)
        else:
            rows = (np.arange(h) % pitch == 0).astype(np.float32)[:, None, None]
            fx_rgb = np.clip(rgb * (1.0 - intensity * 0.45 * rows), 0.0, 255.0)

    elif effect_id == "chromeSheen":
        intensity = float(np.clip(p.get("intensity", 0.55), 0.10, 1.0))
        scale = float(np.clip(p.get("scale", 2.0), 1.0, 6.0))
        tint = np.array(p.get("tint_rgb", [180, 220, 255]), dtype=np.float32).reshape(1, 1, 3)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        smooth = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(0.8, scale * 0.6))
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
        bevel = np.clip((gx * 0.7 - gy * 0.7) / 140.0, -1.0, 1.0)
        # Liquid metallic double-peak reflection curve
        metallic = 0.5 + 0.5 * np.sin(np.pi * 2.2 * (smooth / 255.0))
        chrome_tone = np.clip(metallic * 215.0 + bevel * 95.0, 0.0, 255.0)[:, :, None]
        chrome_rgb = np.clip(0.55 * chrome_tone + 0.45 * (chrome_tone / 255.0) * tint, 0.0, 255.0)
        fx_rgb = np.clip((1.0 - intensity) * rgb + intensity * chrome_rgb, 0.0, 255.0)

    elif effect_id == "neonHalation":
        intensity = float(np.clip(p.get("intensity", 0.60), 0.10, 1.0))
        streak = int(np.clip(p.get("streak_len", 31), 7, 65))
        req_thresh = float(np.clip(p.get("threshold", 150), 80, 235))
        tint = np.array(p.get("tint_rgb", [255, 110, 90]), dtype=np.float32).reshape(1, 1, 3) / 255.0
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        eff_thresh = min(req_thresh, float(np.percentile(lum, 72)))
        mask_hi = np.clip((lum - eff_thresh) / max(24.0, 255.0 - eff_thresh), 0.0, 1.0)[:, :, None]
        hi_src = rgb * mask_hi
        kx = max(9, streak | 1)
        anamorphic = cv2.GaussianBlur(hi_src, (kx, 9), sigmaX=streak * 0.55, sigmaY=2.8)
        halo = cv2.GaussianBlur(hi_src, (0, 0), sigmaX=max(6.0, streak * 0.45))
        glow_add = np.clip((anamorphic * 1.15 + halo * 1.0) * tint * intensity * 3.0, 0.0, 255.0)
        screened = 1.0 - (1.0 - rgb / 255.0) * (1.0 - glow_add / 255.0)
        fx_rgb = np.clip(screened * 255.0, 0.0, 255.0)

    elif effect_id == "risographOverprint":
        blend = float(np.clip(p.get("blend", 0.50), 0.10, 0.90))
        levels = int(np.clip(p.get("levels", 4), 2, 6))
        shift = int(np.clip(p.get("misalign_px", 3), 1, 8))
        ink_a = np.array(p.get("ink_a", [20, 95, 210]), dtype=np.float32).reshape(1, 1, 3)
        ink_b = np.array(p.get("ink_b", [245, 82, 105]), dtype=np.float32).reshape(1, 1, 3)
        paper = np.array(p.get("paper_rgb", [244, 240, 232]), dtype=np.float32).reshape(1, 1, 3)
        gray = np.clip((0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0, 0.0, 1.0)
        q_gray = np.round(gray * (levels - 1)) / max(1, levels - 1)
        plate_a = np.clip(1.0 - q_gray, 0.0, 1.0)[:, :, None]
        plate_b = np.roll(np.clip(0.85 - q_gray * 1.2, 0.0, 1.0), shift=shift, axis=1)
        plate_b = np.roll(plate_b, shift=max(1, shift // 2), axis=0)[:, :, None]
        # Multiplicative ink overprint onto bright warm paper stock
        riso = paper * (1.0 - 0.78 * plate_a * (1.0 - ink_a / 255.0)) * (1.0 - 0.72 * plate_b * (1.0 - ink_b / 255.0))
        fx_rgb = np.clip((1.0 - blend) * rgb + blend * riso, 0.0, 255.0)

    elif effect_id == "glitchDisplace":
        blend = float(np.clip(p.get("blend", 0.65), 0.10, 0.95))
        shift_px = int(np.clip(p.get("shift_px", 14), 2, 36))
        slices = int(np.clip(p.get("slices", 10), 3, 24))
        barrel = float(np.clip(p.get("barrel", 0.08), 0.0, 0.22))
        seed = int(p.get("seed", 42))
        rng = np.random.default_rng(seed)
        glitched = rgb.copy()
        if barrel > 0.005:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = (xx - w * 0.5) / max(1.0, w * 0.5)
            ny = (yy - h * 0.5) / max(1.0, h * 0.5)
            r2 = nx * nx + ny * ny
            map_x = (w * 0.5 + nx * (w * 0.5) * (1.0 + barrel * r2)).astype(np.float32)
            map_y = (h * 0.5 + ny * (h * 0.5) * (1.0 + barrel * r2)).astype(np.float32)
            glitched = cv2.remap(glitched, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        # Deterministic slice offsets + opposing RGB chroma splits & subtle glitch accent bands
        for i in range(slices):
            y0 = int(rng.integers(0, max(1, h - 14)))
            sh = int(rng.integers(max(4, h // 42), max(8, h // 14)))
            y1 = min(h, y0 + sh)
            dx = int(rng.integers(-shift_px, shift_px + 1))
            if dx == 0:
                dx = shift_px // 2
            glitched[y0:y1, :, :] = np.roll(glitched[y0:y1, :, :], shift=dx, axis=1)
            glitched[y0:y1, :, 0] = np.roll(glitched[y0:y1, :, 0], shift=max(2, abs(dx) // 2), axis=1)
            glitched[y0:y1, :, 2] = np.roll(glitched[y0:y1, :, 2], shift=-max(2, abs(dx) // 2), axis=1)
            if i % 3 == 0:
                # Subtle cyan/magenta horizontal digital tear band
                glitched[y0 : min(y1, y0 + 3), :, (i % 3)] = np.clip(glitched[y0 : min(y1, y0 + 3), :, (i % 3)] + 55.0, 0.0, 255.0)
        glitched[:, :, 0] = np.roll(glitched[:, :, 0], shift=max(2, shift_px // 3), axis=1)
        glitched[:, :, 2] = np.roll(glitched[:, :, 2], shift=-max(2, shift_px // 3), axis=1)
        fx_rgb = np.clip((1.0 - blend) * rgb + blend * glitched, 0.0, 255.0)

    elif effect_id == "lightLeakFrost":
        intensity = float(np.clip(p.get("intensity", 0.55), 0.10, 1.0))
        radial_blur = float(np.clip(p.get("radial_blur", 0.25), 0.0, 0.65))
        frost_radius = float(np.clip(p.get("frost_radius", 2.0), 0.5, 6.0))
        leak_c = np.array(p.get("leak_color", [255, 145, 75]), dtype=np.float32).reshape(1, 1, 3)
        # Soft radial trail blend + subtle frosted glass micro-refraction
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * 0.5, h * 0.5
        scale_in = 0.94 if radial_blur > 0.05 else 1.0
        zx = (cx + (xx - cx) * scale_in).astype(np.float32)
        zy = (cy + (yy - cy) * scale_in).astype(np.float32)
        trailed = 0.65 * rgb + 0.35 * cv2.remap(rgb, zx, zy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        if frost_radius >= 1.0:
            frosted = cv2.GaussianBlur(trailed, (0, 0), sigmaX=frost_radius)
            trailed = (1.0 - 0.35 * intensity) * trailed + (0.35 * intensity) * frosted
        # Diagonal corner light leak wash
        leak_diag = np.clip(1.0 - (xx / max(1.0, w) * 0.8 + yy / max(1.0, h) * 0.75), 0.0, 1.0) ** 1.7
        leak_rgb = leak_diag[:, :, None] * leak_c * intensity * 0.85
        screened = 1.0 - (1.0 - trailed / 255.0) * (1.0 - np.clip(leak_rgb / 255.0, 0.0, 1.0))
        fx_rgb = np.clip(screened * 255.0, 0.0, 255.0)

    elif effect_id == "scratchPaper":
        intensity = float(np.clip(p.get("intensity", 0.45), 0.08, 0.95))
        n_scratches = int(np.clip(p.get("scratches", 28), 6, 80))
        warmth = float(np.clip(p.get("paper_warmth", 0.35), 0.0, 0.8))
        seed = int(p.get("seed", 77))
        rng = np.random.default_rng(seed)
        # Paper fiber texture (directional fine noise)
        fib = rng.normal(0.0, 18.0 * intensity, size=(max(8, h // 2), max(8, w // 2))).astype(np.float32)
        fib = cv2.GaussianBlur(cv2.resize(fib, (w, h), interpolation=cv2.INTER_LINEAR), (5, 3), sigmaX=1.2)
        paper_tint = rgb * np.array([1.0 + 0.06 * warmth, 1.0 + 0.02 * warmth, 1.0 - 0.08 * warmth], dtype=np.float32).reshape(1, 1, 3)
        canvas = np.clip(paper_tint + fib[:, :, None], 0.0, 255.0).copy()
        scratch_layer = np.zeros((h, w), dtype=np.uint8)
        for _ in range(n_scratches):
            x0 = int(rng.integers(0, w))
            y0 = int(rng.integers(0, h))
            x1 = x0 + int(rng.integers(-14, 15))
            y1 = y0 + int(rng.integers(-h // 3, h // 3))
            cv2.line(scratch_layer, (x0, y0), (x1, y1), 255, 1)
        s_mask = (scratch_layer.astype(np.float32) / 255.0)[:, :, None] * intensity * 0.65
        fx_rgb = np.clip(canvas * (1.0 - s_mask) + 242.0 * s_mask, 0.0, 255.0)

    elif effect_id == "synthwaveGrid":
        intensity = float(np.clip(p.get("intensity", 0.72), 0.15, 0.95))
        gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
        # Neon synthwave ramp: deep violet shadow -> hot magenta mid -> cyan/peach highlights
        sh = np.array([22.0, 10.0, 48.0], dtype=np.float32).reshape(1, 1, 3)
        mid = np.array([225.0, 42.0, 165.0], dtype=np.float32).reshape(1, 1, 3)
        hi = np.array([85.0, 240.0, 255.0], dtype=np.float32).reshape(1, 1, 3)
        t = np.clip(gray, 0.0, 1.0)[:, :, None]
        mapped = np.where(t < 0.52, sh * (1.0 - t / 0.52) + mid * (t / 0.52), mid * (1.0 - (t - 0.52) / 0.48) + hi * ((t - 0.52) / 0.48))
        # Subtle lower-half neon horizon perspective lines + CRT scanlines
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ny = yy / max(1.0, h - 1.0)
        horizon = np.zeros((h, w), dtype=np.float32)
        lower = ny > 0.58
        horizon[lower] = ((np.sin(ny[lower] * 70.0) > 0.92) | (np.abs(((xx[lower] - w * 0.5) / np.maximum(0.08, ny[lower] - 0.50)) % 36.0) < 2.0)).astype(np.float32)
        mapped = np.clip(mapped + horizon[:, :, None] * np.array([255.0, 90.0, 210.0], dtype=np.float32).reshape(1, 1, 3) * 0.45, 0.0, 255.0)
        mapped[::3, :, :] *= 0.86
        fx_rgb = np.clip((1.0 - intensity) * rgb + intensity * mapped, 0.0, 255.0)

    elif effect_id == "blueprintSchematic":
        intensity = float(np.clip(p.get("intensity", 0.78), 0.15, 0.98))
        step = int(np.clip(p.get("grid_step", 28), 14, 72))
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edges = np.clip(np.hypot(gx, gy) / max(24.0, float(np.percentile(np.hypot(gx, gy), 95))), 0.0, 1.0)
        t = (gray / 255.0)[:, :, None]
        prussian = np.array([14.0, 48.0, 112.0], dtype=np.float32).reshape(1, 1, 3)
        mid_blue = np.array([34.0, 92.0, 178.0], dtype=np.float32).reshape(1, 1, 3)
        bp = prussian * (1.0 - t) + mid_blue * t
        yy, xx = np.mgrid[0:h, 0:w]
        grid = ((yy % step == 0) | (xx % step == 0)).astype(np.float32)[:, :, None] * 0.18
        white_ink = np.array([236.0, 246.0, 255.0], dtype=np.float32).reshape(1, 1, 3)
        bp = bp * (1.0 - np.clip(edges[:, :, None] * 0.95 + grid, 0.0, 1.0)) + white_ink * np.clip(edges[:, :, None] * 0.95 + grid, 0.0, 1.0)
        fx_rgb = np.clip((1.0 - intensity) * rgb + intensity * bp, 0.0, 255.0)

    elif effect_id == "brutalistStamp":
        intensity = float(np.clip(p.get("intensity", 0.75), 0.15, 0.95))
        accent = np.array(p.get("accent_rgb", [235, 72, 46]), dtype=np.float32).reshape(1, 1, 3)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        thresh = float(np.median(gray))
        soft_b = np.clip((gray - thresh + 24.0) / 48.0, 0.0, 1.0)[:, :, None]
        paper = np.array([242.0, 238.0, 228.0], dtype=np.float32).reshape(1, 1, 3)
        ink = np.array([22.0, 22.0, 26.0], dtype=np.float32).reshape(1, 1, 3)
        stamped = ink * (1.0 - soft_b) + paper * soft_b
        # Spot-tint mid-highlight silhouettes boldly
        mid_band = np.clip(1.0 - np.abs(gray - (thresh + 26.0)) / 38.0, 0.0, 1.0)[:, :, None]
        stamped = stamped * (1.0 - 0.65 * mid_band) + accent * (0.65 * mid_band)
        fx_rgb = np.clip((1.0 - intensity) * rgb + intensity * stamped, 0.0, 255.0)

    elif effect_id == "acidIridescent":
        intensity = float(np.clip(p.get("intensity", 0.70), 0.15, 0.95))
        phase = float(p.get("phase", 1.2))
        gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
        ang = gray * np.pi * 2.6 + phase
        irid = np.stack(
            [
                0.5 + 0.5 * np.sin(ang),
                0.5 + 0.5 * np.sin(ang + 2.094),
                0.5 + 0.5 * np.sin(ang + 4.188),
            ],
            axis=-1,
        ) * 245.0
        # Modulate by local luminance so lights/shadows remain structured
        lum_mod = np.clip(0.28 + 0.85 * gray, 0.0, 1.15)[:, :, None]
        irid_rgb = np.clip(irid * lum_mod, 0.0, 255.0)
        fx_rgb = np.clip((1.0 - intensity) * rgb + intensity * irid_rgb, 0.0, 255.0)

    elif effect_id == "dreamcorePainterly":
        intensity = float(np.clip(p.get("intensity", 0.72), 0.15, 0.95))
        base_u8 = np.clip(rgb, 0, 255).astype(np.uint8)
        # Painterly oil-brush smoothing + soft golden/lavender dreamcore tonal curve
        smooth = cv2.bilateralFilter(base_u8, d=9, sigmaColor=68.0, sigmaSpace=18.0)
        smooth = cv2.bilateralFilter(smooth, d=7, sigmaColor=54.0, sigmaSpace=12.0).astype(np.float32)
        bloom = cv2.GaussianBlur(smooth, (0, 0), sigmaX=max(7.0, min(h, w) * 0.035))
        t = np.clip((0.299 * smooth[:, :, 0] + 0.587 * smooth[:, :, 1] + 0.114 * smooth[:, :, 2]) / 255.0, 0.0, 1.0)[:, :, None]
        sh_tint = np.array([68.0, 48.0, 108.0], dtype=np.float32).reshape(1, 1, 3)
        hi_tint = np.array([255.0, 218.0, 185.0], dtype=np.float32).reshape(1, 1, 3)
        tinted = sh_tint * (1.0 - t) + hi_tint * t
        ethereal = np.clip(0.45 * smooth + 0.30 * bloom + 0.42 * tinted, 0.0, 255.0)
        fx_rgb = np.clip((1.0 - intensity) * rgb + intensity * ethereal, 0.0, 255.0)

    elif effect_id == "thermalInfrared":
        intensity = float(np.clip(p.get("intensity", 0.72), 0.15, 0.95))
        gray_u8 = np.clip(0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2], 0, 255).astype(np.uint8)
        bgr_heat = cv2.applyColorMap(gray_u8, cv2.COLORMAP_INFERNO)
        rgb_heat = cv2.cvtColor(bgr_heat, cv2.COLOR_BGR2RGB).astype(np.float32)
        fx_rgb = np.clip((1.0 - intensity) * rgb + intensity * rgb_heat, 0.0, 255.0)

    else:
        raise ValueError(f"Unsupported OpenCV effect: {effect_id}")

    # Optional spatial localization & typography/protected-region shielding
    region = str(p.get("region", "all"))
    protect_text = bool(p.get("protect_text", False))
    prot_boxes = tuple(tuple(int(v) for v in b) for b in p.get("protected_regions", []) if len(b) == 4)
    if region in {"foreground", "background"} or protect_text or prot_boxes:
        masks = compute_region_masks(img_arr[:, :, :3], protected_regions=prot_boxes)
        alpha_m = masks["editable"].copy()
        if region == "foreground":
            alpha_m *= masks["foreground"]
        elif region == "background":
            alpha_m *= masks["background"]
        if protect_text:
            alpha_m *= (1.0 - 0.85 * masks["text_protect"])
        alpha_3 = alpha_m[:, :, None]
        out_rgb = np.clip(rgb * (1.0 - alpha_3) + fx_rgb * alpha_3, 0.0, 255.0).astype(np.uint8)
    else:
        out_rgb = np.clip(fx_rgb, 0.0, 255.0).astype(np.uint8)

    if has_alpha:
        return np.dstack([out_rgb, img_arr[:, :, 3]])
    return out_rgb


def apply_opencv_effect_file(
    in_path: str | Path,
    out_path: str | Path,
    effect_id: str,
    params: dict[str, Any] | None = None,
) -> Path:
    """Apply an OpenCV effect to an image file while preserving RGBA transparency."""
    src = Path(in_path)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        mode = "RGBA" if ("A" in im.getbands() or im.mode == "P" and "transparency" in im.info) else "RGB"
        arr = np.asarray(im.convert(mode), dtype=np.uint8)
    out_arr = apply_opencv_effect_array(arr, effect_id, params)
    Image.fromarray(out_arr, mode=mode).save(dst)
    return dst
