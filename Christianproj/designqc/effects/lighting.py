"""Region-aware lighting, surface shading, and depth compositing engine."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from designqc.analysis.regions import RegionMap


_MOOD_PALETTES: dict[str, dict[str, tuple[float, float, float]]] = {
    "deep_cobalt": {
        "bg_dark": (14.0, 28.0, 78.0),
        "bg_mid": (28.0, 56.0, 128.0),
        "key_tint": (185.0, 224.0, 255.0),
        "rim_tint": (150.0, 215.0, 255.0),
    },
    "warm_editorial": {
        "bg_dark": (24.0, 22.0, 28.0),
        "bg_mid": (54.0, 44.0, 46.0),
        "key_tint": (255.0, 232.0, 204.0),
        "rim_tint": (255.0, 215.0, 175.0),
    },
    "cool_silver": {
        "bg_dark": (20.0, 32.0, 54.0),
        "bg_mid": (58.0, 88.0, 126.0),
        "key_tint": (215.0, 238.0, 255.0),
        "rim_tint": (175.0, 225.0, 255.0),
    },
    "aqua_glass": {
        "bg_dark": (10.0, 46.0, 82.0),
        "bg_mid": (24.0, 108.0, 152.0),
        "key_tint": (205.0, 250.0, 255.0),
        "rim_tint": (140.0, 240.0, 255.0),
    },
    "riso_print": {
        "bg_dark": (22.0, 26.0, 58.0),
        "bg_mid": (62.0, 40.0, 88.0),
        "key_tint": (255.0, 225.0, 185.0),
        "rim_tint": (255.0, 115.0, 125.0),
    },
}


def apply_depth_and_lighting(
    img_arr: np.ndarray,
    region_map: RegionMap,
    *,
    recipe: str = "directional_key",
    color_mood: str = "deep_cobalt",
    intensity: float = 0.85,
) -> np.ndarray:
    """Apply region-aware background depth, directional lighting, rim glow, shadows, and text lift."""
    has_alpha = img_arr.ndim == 3 and img_arr.shape[2] == 4
    rgb = img_arr[:, :, :3].astype(np.float32)
    h, w, _ = rgb.shape
    s = float(np.clip(intensity, 0.15, 1.4))

    fg = region_map.foreground
    focal = region_map.primary_focal
    bg = region_map.background
    txt = region_map.text_zones

    if fg.shape != (h, w):
        fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
        focal = cv2.resize(focal, (w, h), interpolation=cv2.INTER_LINEAR)
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
        txt = cv2.resize(txt, (w, h), interpolation=cv2.INTER_LINEAR)

    pal = _MOOD_PALETTES.get(color_mood, _MOOD_PALETTES["deep_cobalt"])
    bg_dark = np.array(pal["bg_dark"], dtype=np.float32).reshape(1, 1, 3)
    bg_mid = np.array(pal["bg_mid"], dtype=np.float32).reshape(1, 1, 3)
    key_tint = np.array(pal["key_tint"], dtype=np.float32).reshape(1, 1, 3)
    rim_tint = np.array(pal["rim_tint"], dtype=np.float32).reshape(1, 1, 3)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / max(1.0, float(w - 1))
    ny = yy / max(1.0, float(h - 1))
    fcx, fcy = region_map.focal_center
    lx, ly = region_map.light_direction

    # Radial distance centered around focal subject + corner falloff
    dist_focal = np.sqrt(((nx - fcx) * 1.1) ** 2 + ((ny - fcy) * 1.0) ** 2)
    dir_grad = np.clip(0.5 + 0.5 * ((nx - 0.5) * lx + (ny - 0.5) * ly), 0.0, 1.0)

    out = rgb.copy()
    orig_lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    bg_med_val = float(np.median(orig_lum))
    # Identify actual typography ink pixels tightly (never blur background around letters!)
    stroke_only = np.clip((np.abs(orig_lum - bg_med_val) - 22.0) / 38.0, 0.0, 1.0) * np.clip(txt * 1.4, 0.0, 1.0)

    # 1. Background Depth Rework (rich gradient + crisp micro-lines extending cleanly right up to letter strokes!)
    bg_only = np.clip((1.0 - np.clip(focal * 1.15, 0.0, 1.0)) * (1.0 - 0.92 * stroke_only), 0.0, 1.0)[:, :, None]
    if color_mood != "preserve" and recipe != "clean_editorial":
        # Richer deep radial + directional gradient base blended smoothly with subtle underlying grid lines
        target_bg = bg_mid * (1.0 - np.clip(dist_focal * 0.80, 0.0, 0.88))[:, :, None] + bg_dark * np.clip(dist_focal * 0.80, 0.0, 0.88)[:, :, None]
        # Preserve faint fine grid highlights without dark edge trenches around grid strokes
        micro_detail = np.clip((rgb - bg_med_val) * 0.24, -4.0, 24.0)
        recolored_bg = np.clip(target_bg * 0.86 + rgb * 0.14 + micro_detail * 0.45, 0.0, 255.0)
        bg_blend = float(np.clip(0.72 * s, 0.22, 0.92))
        out = out * (1.0 - bg_blend * bg_only) + recolored_bg * (bg_blend * bg_only)
    else:
        falloff = np.clip(1.0 - 0.24 * s * np.clip(dist_focal - 0.25, 0.0, 1.0), 0.72, 1.0)[:, :, None]
        out = out * (1.0 - bg_only) + (out * falloff) * bg_only

    # 2. Directional Key Light & Backlight Glow anchored strictly behind primary focal center (minimal upper-left spill)
    beam_coord = np.clip(0.60 - ((nx - fcx) * (-lx) + (ny - fcy) * (-ly)) * 0.45, 0.0, 1.0)
    backlight = np.exp(-3.8 * (dist_focal ** 2)) * (1.0 - 0.88 * focal) * (1.0 - 0.85 * stroke_only)
    glow_layer = (0.14 * beam_coord * (1.0 - 0.75 * stroke_only) + 0.86 * backlight)[:, :, None] * key_tint * float(np.clip(0.28 * s, 0.06, 0.46))
    out = np.clip(1.0 - (1.0 - out / 255.0) * (1.0 - np.clip(glow_layer / 255.0, 0.0, 0.52)), 0.0, 1.0) * 255.0

    # 3. Soft Cast / Ambient Contact Shadow anchored strictly to primary focal shape
    focal_core = np.clip((focal - 0.28) / 0.72, 0.0, 1.0)
    off_x = int(round(-lx * max(10.0, w * 0.032)))
    off_y = int(round(-ly * max(10.0, h * 0.036)))
    shifted_focal = np.roll(focal_core, shift=(off_y, off_x), axis=(0, 1))
    cast_shadow = np.clip(shifted_focal * (1.0 - focal * 0.90) * (1.0 - stroke_only), 0.0, 1.0)
    cast_shadow = cv2.GaussianBlur(cast_shadow, (0, 0), sigmaX=max(6.0, min(h, w) * 0.028))[:, :, None]
    out = np.clip(out * (1.0 - float(np.clip(0.42 * s, 0.10, 0.58)) * cast_shadow), 0.0, 255.0)

    # 4. Focal Surface Transformation (silky 3D spherical specular shading + horizon gloss + crisp detail)
    focal_only = np.clip(focal * (1.0 - 0.92 * stroke_only), 0.0, 1.0)[:, :, None]
    local_proj = ((nx - fcx) * lx + (ny - fcy) * ly)[:, :, None]
    local_key = np.clip(0.55 + 1.45 * local_proj, 0.0, 1.0)

    if recipe == "material_chrome":
        # Smooth analytical spherical metallic gradient + horizon specular sheen preserving crisp orbits/lines inside focal area
        horiz_band = np.exp(-16.0 * (local_proj - 0.08) ** 2)
        key_spec = np.clip(0.5 + 1.35 * local_proj, 0.0, 1.0) ** 1.6
        # Preserve original crisp thin bright accents (e.g., orbital rings over sphere)
        orig_gray_3 = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2])[:, :, None]
        fine_edges = np.clip(orig_gray_3 - cv2.GaussianBlur(rgb.mean(axis=2), (0, 0), sigmaX=1.8)[:, :, None], -6.0, 36.0)
        chrome_base = (
            bg_dark * (1.0 - key_spec) * 0.65
            + key_tint * (0.42 * key_spec + 0.52 * horiz_band)
            + np.array([255.0, 255.0, 255.0], dtype=np.float32).reshape(1, 1, 3) * (0.26 * (key_spec ** 2.4))
        )
        shaded_focal = np.clip(chrome_base * 0.74 + out * 0.26 + fine_edges * 1.15, 0.0, 255.0)
        f_blend = float(np.clip(0.72 * s, 0.25, 0.88))
        out = out * (1.0 - f_blend * focal_only) + shaded_focal * (f_blend * focal_only)
    else:
        # Directional studio lighting & focal pop contrast
        lifted = np.clip(out * (0.76 + 0.52 * local_key) + local_key * key_tint * 0.16 * s, 0.0, 255.0)
        f_blend = float(np.clip(0.68 * s, 0.20, 0.88))
        out = out * (1.0 - f_blend * focal_only) + lifted * (f_blend * focal_only)

    # 5. Edge Rim Lighting cleanly tracing focal core silhouette (not dilated noise or text!)
    rim_src = focal_core * (1.0 - stroke_only)
    edge_band = np.abs(cv2.Sobel(rim_src, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(rim_src, cv2.CV_32F, 0, 1, ksize=3))
    edge_band = np.clip((edge_band - 0.04) / max(0.08, float(np.percentile(edge_band, 97))), 0.0, 1.0)
    rim_dir = np.clip(0.55 + 0.65 * local_proj[:, :, 0], 0.15, 1.2)
    rim_mask = cv2.GaussianBlur(edge_band * rim_dir, (0, 0), sigmaX=max(1.8, min(h, w) * 0.008))[:, :, None]
    out = np.clip(out + rim_mask * rim_tint * float(np.clip(0.45 * s, 0.10, 0.68)), 0.0, 255.0)

    # 6. Typography Readability & Crisp Edge Lift (strictly inside detected crisp text strokes!)
    if np.any(txt > 0.35):
        orig_gray_c = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        bg_med_val = float(np.median(orig_gray_c))
        # Apply typography lift primarily to actual letter pixels vs nearby dimmed halo background
        stroke_mask = np.clip((np.abs(orig_gray_c - bg_med_val) - 18.0) / 40.0, 0.0, 1.0) * txt
        stroke_3 = stroke_mask[:, :, None]
        is_light_text = orig_gray_c[:, :, None] > bg_med_val
        t_lift = np.where(is_light_text, np.clip(rgb * 1.10 + 18.0, 0.0, 255.0), np.clip(rgb * 0.85, 0.0, 255.0))
        out = out * (1.0 - stroke_3 * 0.90) + t_lift * (stroke_3 * 0.90)

    out_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)
    if has_alpha:
        return np.dstack([out_u8, img_arr[:, :, 3]])
    return out_u8
