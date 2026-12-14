"""Deterministic 2x-supersampled procedural graphic elements rendered on transparent RGBA layers."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from designqc.analysis.regions import RegionMap


PROCEDURAL_GENERATORS: tuple[str, ...] = (
    "volumetric_beams",
    "radial_aura",
    "atmospheric_particles",
    "diagonal_grid",
    "hairline_frame",
    "corner_ticks",
    "orbital_rings",
    "light_streaks",
    "curved_arcs",
    "scan_texture",
)

_MOOD_ACCENTS: dict[str, tuple[int, int, int]] = {
    "deep_cobalt": (165, 215, 255),
    "warm_editorial": (245, 224, 195),
    "cool_silver": (205, 232, 255),
    "aqua_glass": (150, 245, 255),
    "riso_print": (255, 130, 145),
    "preserve": (228, 234, 244),
}


def generate_procedural_overlay(
    width: int,
    height: int,
    region_map: RegionMap,
    additions: list[str] | tuple[str, ...],
    *,
    color_mood: str = "deep_cobalt",
    seed: int = 42,
    intensity: float = 0.85,
) -> np.ndarray:
    """Render requested procedural graphics on a clean transparent RGBA layer sized (H, W, 4)."""
    if not additions:
        return np.zeros((height, width, 4), dtype=np.uint8)

    # Render crisp geometric vector strokes at 2x scale and LANCZOS downsample
    ss = 2
    sw, sh = max(32, width * ss), max(32, height * ss)
    layer = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    rng = np.random.default_rng(seed)

    ac = _MOOD_ACCENTS.get(color_mood, _MOOD_ACCENTS["deep_cobalt"])
    scale_alpha = float(np.clip(intensity, 0.25, 1.35))
    fcx = int(round(region_map.focal_center[0] * sw))
    fcy = int(round(region_map.focal_center[1] * sh))
    if region_map.primary_box is not None:
        pbw = max(80, region_map.primary_box[2] * ss)
        pbh = max(80, region_map.primary_box[3] * ss)
    else:
        pbw = int(sw * 0.36)
        pbh = int(sh * 0.36)
    rad_base = int(round(max(pbw, pbh) * 0.56))

    # Build NumPy soft glow buffer for volumetric/aura layers before vector pass
    soft_buf = np.zeros((sh, sw, 4), dtype=np.float32)

    for gen in additions:
        if gen == "radial_aura":
            yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
            nx = (xx - fcx) / max(40.0, float(rad_base * 1.45))
            ny = (yy - fcy) / max(40.0, float(rad_base * 1.45))
            glow = np.exp(-1.15 * (nx * nx + ny * ny))
            a_val = np.clip(glow * 105.0 * scale_alpha, 0.0, 180.0)
            soft_buf[:, :, 0] += ac[0] * (a_val / 255.0)
            soft_buf[:, :, 1] += ac[1] * (a_val / 255.0)
            soft_buf[:, :, 2] += ac[2] * (a_val / 255.0)
            soft_buf[:, :, 3] = np.maximum(soft_buf[:, :, 3], a_val)

        elif gen == "volumetric_beams":
            lx, ly = region_map.light_direction
            yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
            # Sweeping diagonal shaft beams anchored from light-source corner toward center
            ox = 0.1 * sw if lx < 0 else 0.9 * sw
            oy = 0.05 * sh if ly < 0 else 0.95 * sh
            dx, dy = (fcx - ox), (fcy - oy)
            d_len = max(1.0, float(np.hypot(dx, dy)))
            ux, uy = dx / d_len, dy / d_len
            px, py = -uy, ux
            perp = np.abs((xx - ox) * px + (yy - oy) * py) / max(40.0, min(sw, sh) * 0.24)
            along = np.clip(((xx - ox) * ux + (yy - oy) * uy) / max(40.0, max(sw, sh) * 1.05), 0.0, 1.0)
            beam1 = np.exp(-2.2 * (perp ** 2)) * np.sin(np.pi * np.clip(along, 0.0, 1.0))
            beam2 = np.exp(-4.5 * ((perp - 0.55) ** 2)) * (1.0 - along * 0.4) * 0.65
            tot = np.clip(beam1 + beam2, 0.0, 1.0)
            a_val = np.clip(tot * 88.0 * scale_alpha, 0.0, 165.0)
            soft_buf[:, :, 0] += ac[0] * (a_val / 255.0)
            soft_buf[:, :, 1] += ac[1] * (a_val / 255.0)
            soft_buf[:, :, 2] += ac[2] * (a_val / 255.0)
            soft_buf[:, :, 3] = np.maximum(soft_buf[:, :, 3], a_val)

        elif gen == "diagonal_grid":
            g_col = (ac[0], ac[1], ac[2], int(min(95, 52 * scale_alpha)))
            step = max(72, min(sw, sh) // 7)
            for offset in range(-sh, sw + sh, step):
                draw.line([(offset, 0), (offset - sh // 2, sh)], fill=g_col, width=2)
                draw.line([(offset, 0), (offset + sh // 2, sh)], fill=(ac[0], ac[1], ac[2], int(min(70, 36 * scale_alpha))), width=1)

        elif gen == "hairline_frame":
            m_x = int(sw * 0.075)
            m_y = int(sh * 0.14)
            f_col = (ac[0], ac[1], ac[2], int(min(185, 130 * scale_alpha)))
            draw.rectangle([m_x, m_y, sw - m_x, sh - m_y], outline=f_col, width=2)
            # Subtle inner top/bottom rule divider lines
            draw.line([(m_x + 24, m_y - 18), (sw - m_x - 24, m_y - 18)], fill=(ac[0], ac[1], ac[2], int(min(140, 95 * scale_alpha))), width=2)

        elif gen == "corner_ticks":
            m = int(min(sw, sh) * 0.055)
            t_len = int(min(sw, sh) * 0.055)
            t_col = (ac[0], ac[1], ac[2], int(min(210, 165 * scale_alpha)))
            for (cx, cy, sx, sy) in [(m, m, 1, 1), (sw - m, m, -1, 1), (m, sh - m, 1, -1), (sw - m, sh - m, -1, -1)]:
                draw.line([(cx, cy), (cx + sx * t_len, cy)], fill=t_col, width=3)
                draw.line([(cx, cy), (cx, cy + sy * t_len)], fill=t_col, width=3)

        elif gen == "orbital_rings":
            # Crisp multi-angle elliptical orbital rings wrapping focal graphic
            ring_alpha = int(min(220, 168 * scale_alpha))
            r_specs = [
                (int(rad_base * 1.48), int(rad_base * 0.62), -24),
                (int(rad_base * 1.42), int(rad_base * 0.58), 26),
                (int(rad_base * 0.85), int(rad_base * 1.46), 12),
            ]
            for rx, ry, ang in r_specs:
                ring_img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
                rdraw = ImageDraw.Draw(ring_img)
                rdraw.ellipse([fcx - rx, fcy - ry, fcx + rx, fcy + ry], outline=(232, 244, 255, ring_alpha), width=3)
                rotated = ring_img.rotate(ang, resample=Image.Resampling.BICUBIC, center=(fcx, fcy))
                layer.alpha_composite(rotated)

        elif gen == "light_streaks":
            s_col = (240, 248, 255, int(min(175, 130 * scale_alpha)))
            draw.line([(0, fcy - sh // 8), (sw, fcy + sh // 12)], fill=s_col, width=3)
            draw.line([(fcx - rad_base, fcy), (fcx + rad_base, fcy)], fill=(ac[0], ac[1], ac[2], int(min(150, 110 * scale_alpha))), width=2)

        elif gen == "curved_arcs":
            arc_c = (ac[0], ac[1], ac[2], int(min(165, 115 * scale_alpha)))
            r_big = int(min(sw, sh) * 0.72)
            draw.arc([fcx - r_big, fcy - r_big, fcx + r_big, fcy + r_big], start=205, end=295, fill=arc_c, width=3)
            draw.arc([fcx - r_big, fcy - r_big, fcx + r_big, fcy + r_big], start=25, end=110, fill=arc_c, width=2)

        elif gen == "atmospheric_particles":
            n_dots = 48
            for _ in range(n_dots):
                px = int(rng.integers(12, max(14, sw - 12)))
                py = int(rng.integers(12, max(14, sh - 12)))
                rad = int(rng.integers(1, 4))
                da = int(rng.integers(75, 195))
                draw.ellipse([px - rad, py - rad, px + rad, py + rad], fill=(240, 248, 255, da))

        elif gen == "scan_texture":
            s_alpha = int(min(80, 42 * scale_alpha))
            for y in range(0, sh, 6):
                draw.line([(0, y), (sw, y)], fill=(12, 16, 26, s_alpha), width=2)

    # Composite soft glow underneath crisp vector artwork
    soft_u8 = np.clip(soft_buf, 0.0, 255.0).astype(np.uint8)
    # Fix soft_buf premultiplied RGB safely
    nz = soft_u8[:, :, 3] > 0
    soft_rgb = np.zeros_like(soft_u8)
    soft_rgb[nz, 0] = ac[0]
    soft_rgb[nz, 1] = ac[1]
    soft_rgb[nz, 2] = ac[2]
    soft_rgb[:, :, 3] = soft_u8[:, :, 3]

    combined = Image.alpha_composite(Image.fromarray(soft_rgb, mode="RGBA"), layer)
    down = combined.resize((width, height), resample=Image.Resampling.LANCZOS)
    out = np.asarray(down, dtype=np.uint8).copy()

    # Shield detected typography zones from procedural ink/lines/beams
    txt = region_map.text_zones
    if txt.shape != (height, width):
        txt = cv2.resize(txt, (width, height), interpolation=cv2.INTER_LINEAR)
    shield = np.clip(1.0 - 0.85 * txt, 0.12, 1.0)
    out[:, :, 3] = np.clip(out[:, :, 3].astype(np.float32) * shield, 0.0, 255.0).astype(np.uint8)
    return out
