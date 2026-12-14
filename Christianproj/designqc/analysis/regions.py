"""Region-aware artwork spatial analysis for layered and flattened documents."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from designqc.effects.localized import compute_region_masks
from designqc.importers.models import LayerRecord


@dataclass
class RegionMap:
    """Spatial representation of focal, secondary, background, text, and negative-space zones."""

    width: int
    height: int
    primary_focal: np.ndarray = field(repr=False)
    secondary_focal: np.ndarray = field(repr=False)
    foreground: np.ndarray = field(repr=False)
    background: np.ndarray = field(repr=False)
    text_zones: np.ndarray = field(repr=False)
    negative_space: np.ndarray = field(repr=False)
    primary_box: list[int] | None = None
    secondary_boxes: list[list[int]] = field(default_factory=list)
    text_boxes: list[list[int]] = field(default_factory=list)
    negative_space_spots: list[list[int]] = field(default_factory=list)
    focal_center: tuple[float, float] = (0.5, 0.5)
    light_direction: tuple[float, float] = (-0.6, -0.8)  # Unit vector toward dominant highlight
    bg_depth_score: float = 0.0
    clutter_score: float = 0.0
    reliability: float = 0.5

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "primary_box": self.primary_box,
            "secondary_boxes": self.secondary_boxes,
            "text_boxes": self.text_boxes,
            "negative_space_spots": self.negative_space_spots,
            "focal_center": [round(self.focal_center[0], 3), round(self.focal_center[1], 3)],
            "light_direction": [round(self.light_direction[0], 3), round(self.light_direction[1], 3)],
            "bg_depth_score": round(self.bg_depth_score, 3),
            "clutter_score": round(self.clutter_score, 3),
            "reliability": round(self.reliability, 3),
        }


def _box_mask(h: int, w: int, box: list[int], sigma: float = 6.0) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.float32)
    x0 = max(0, int(box[0]))
    y0 = max(0, int(box[1]))
    x1 = min(w, int(box[0] + box[2]))
    y1 = min(h, int(box[1] + box[3]))
    if x1 > x0 and y1 > y0:
        m[y0:y1, x0:x1] = 1.0
    if sigma > 0.5:
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=sigma)
    return np.clip(m, 0.0, 1.0)


def build_region_map(
    rgb_uint8: np.ndarray,
    *,
    layers: list[LayerRecord] | None = None,
    layer_roles: dict[int, str] | None = None,
    protected_regions: tuple[tuple[int, int, int, int], ...] = (),
) -> RegionMap:
    """Build deterministic region & saliency map with reliability score for any artwork."""
    rgb = rgb_uint8[:, :, :3]
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    masks = compute_region_masks(rgb, protected_regions=protected_regions)

    fg = masks["foreground"].copy()
    bg = masks["background"].copy()
    text_m = masks["text_protect"].copy()

    primary_box: list[int] | None = None
    secondary_boxes: list[list[int]] = []
    text_boxes: list[list[int]] = []
    reliability = 0.5

    # 1. Layered PSD/PCRAFT: incorporate exact geometric bounds for primary/secondary/text layers
    if layers and layer_roles:
        subj_boxes = [l.bounds for l in layers if l.visible and l.bounds and layer_roles.get(l.id) == "subject"]
        dec_boxes = [l.bounds for l in layers if l.visible and l.bounds and layer_roles.get(l.id) == "decorative"]
        txt_boxes = [l.bounds for l in layers if l.visible and l.bounds and layer_roles.get(l.id) == "text"]
        if subj_boxes:
            primary_box = list(subj_boxes[0])
            primary_m = _box_mask(h, w, primary_box, sigma=max(4.0, min(h, w) * 0.02))
            fg = np.maximum(fg * 0.4, primary_m)
            reliability = 0.92
        else:
            primary_m = fg.copy()
        secondary_boxes = [list(b) for b in dec_boxes[:4]]
        sec_m = np.zeros((h, w), dtype=np.float32)
        for b in secondary_boxes:
            sec_m = np.maximum(sec_m, _box_mask(h, w, b, sigma=4.0))
        text_boxes = [list(b) for b in txt_boxes[:6]]
        for b in text_boxes:
            text_m = np.maximum(text_m, _box_mask(h, w, b, sigma=2.0) * 0.9)
        bg = np.clip(1.0 - np.maximum(fg, sec_m * 0.7), 0.0, 1.0)
    else:
        # 2. Flattened PNG/JPG: derive primary/secondary connected components & text strips cleanly
        txt_u8_raw = (text_m >= 0.40).astype(np.uint8) * 255
        txt_shield = cv2.dilate(txt_u8_raw, np.ones((5, max(9, w // 40)), np.uint8)) > 0
        sal_thresh = max(0.35, float(np.percentile(fg, 72)))
        bin_fg = (fg >= sal_thresh).astype(np.uint8) * 255
        # Keep text headlines separated from central hero graphics before connected-component grouping
        bin_fg[txt_shield] = 0
        bin_fg = cv2.morphologyEx(bin_fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        bin_fg = cv2.morphologyEx(bin_fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(bin_fg)
        min_a = max(48, int(h * w * 0.015))
        comps = sorted(
            [l for l in range(1, n_cc) if stats[l, cv2.CC_STAT_AREA] >= min_a],
            key=lambda l: stats[l, cv2.CC_STAT_AREA],
            reverse=True,
        )
        if comps:
            l0 = comps[0]
            primary_box = [
                int(stats[l0, cv2.CC_STAT_LEFT]),
                int(stats[l0, cv2.CC_STAT_TOP]),
                int(stats[l0, cv2.CC_STAT_WIDTH]),
                int(stats[l0, cv2.CC_STAT_HEIGHT]),
            ]
            # Radial elliptical soft mask tightly anchored to primary bounding box (never leaks to text/corners)
            bx, by, bw, bh = primary_box
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cx, cy = bx + bw * 0.5, by + bh * 0.5
            rx, ry = max(12.0, bw * 0.50), max(12.0, bh * 0.50)
            r_sq = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
            ell = np.exp(-1.15 * r_sq)
            ell_env = np.clip(1.0 - (r_sq / 1.45), 0.0, 1.0)
            # Exclude obvious text bands from primary_focal so headline never gets haloed or shaded
            primary_m = np.clip((0.45 * fg + 0.55 * ell) * ell_env * (1.0 - 0.90 * text_m), 0.0, 1.0).astype(np.float32)
            # Measure foreground-vs-background contrast for separation reliability
            fg_vals = gray[labels == l0]
            bg_vals = gray[bin_fg == 0]
            sep = abs(float(np.mean(fg_vals)) - float(np.mean(bg_vals))) if (len(fg_vals) and len(bg_vals)) else 0.0
            reliability = float(np.clip(0.35 + sep / 75.0, 0.30, 0.90))
            sec_m = np.zeros((h, w), dtype=np.float32)
            for lc in comps[1:4]:
                sb = [
                    int(stats[lc, cv2.CC_STAT_LEFT]),
                    int(stats[lc, cv2.CC_STAT_TOP]),
                    int(stats[lc, cv2.CC_STAT_WIDTH]),
                    int(stats[lc, cv2.CC_STAT_HEIGHT]),
                ]
                secondary_boxes.append(sb)
                sec_m = np.maximum(sec_m, _box_mask(h, w, sb, sigma=4.0))
            bg = np.clip(1.0 - np.maximum(primary_m, np.maximum(sec_m * 0.65, text_m * 0.85)), 0.0, 1.0)
        else:
            # Safe spatial center ellipse fallback
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = (xx - w * 0.5) / max(1.0, w * 0.32)
            ny = (yy - h * 0.48) / max(1.0, h * 0.32)
            primary_m = np.exp(-0.85 * (nx * nx + ny * ny)).astype(np.float32)
            sec_m = np.zeros((h, w), dtype=np.float32)
            reliability = 0.28

        # Text line cluster extraction from thin high-contrast strokes
        txt_u8 = (text_m >= 0.45).astype(np.uint8) * 255
        txt_dil = cv2.dilate(txt_u8, np.ones((3, max(7, w // 48)), np.uint8))
        tn, _, tstats, _ = cv2.connectedComponentsWithStats(txt_dil)
        for tl in range(1, tn):
            tw, th = int(tstats[tl, cv2.CC_STAT_WIDTH]), int(tstats[tl, cv2.CC_STAT_HEIGHT])
            if 12 <= tw <= int(w * 0.85) and 6 <= th <= int(h * 0.22):
                text_boxes.append([
                    int(tstats[tl, cv2.CC_STAT_LEFT]),
                    int(tstats[tl, cv2.CC_STAT_TOP]),
                    tw,
                    th,
                ])
        text_boxes = text_boxes[:6]

    # 3. Focal center & dominant lighting direction (weighted brighter quadrant gradient)
    if primary_box is not None:
        fcx = float(np.clip((primary_box[0] + primary_box[2] * 0.5) / max(1.0, w), 0.15, 0.85))
        fcy = float(np.clip((primary_box[1] + primary_box[3] * 0.5) / max(1.0, h), 0.15, 0.85))
    else:
        fcx, fcy = 0.5, 0.48

    tl_m = float(np.mean(gray[: h // 2, : w // 2]))
    tr_m = float(np.mean(gray[: h // 2, w // 2 :]))
    bl_m = float(np.mean(gray[h // 2 :, : w // 2]))
    br_m = float(np.mean(gray[h // 2 :, w // 2 :]))
    lx_raw = (tr_m + br_m) - (tl_m + bl_m)
    ly_raw = (bl_m + br_m) - (tl_m + tr_m)
    if abs(lx_raw) + abs(ly_raw) < 10.0:
        # Flat uniform lighting: select pleasing classic upper-left key lighting (-0.6, -0.8)
        light_dir = (-0.6, -0.8)
    else:
        norm = max(1e-4, float(np.hypot(lx_raw, ly_raw)))
        light_dir = (float(lx_raw / norm), float(ly_raw / norm))

    # 4. Background depth, clutter score & quiet negative-space spots
    bg_vals_all = gray[bg >= 0.5]
    bg_std = float(np.std(bg_vals_all)) if len(bg_vals_all) > 10 else float(np.std(gray))
    bg_depth = float(np.clip(bg_std / 45.0, 0.0, 1.0))

    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    clutter = float(np.clip(np.mean(lap) / 24.0, 0.0, 1.0))

    neg_space = np.clip(1.0 - np.maximum(primary_m, np.maximum(sec_m, text_m)), 0.0, 1.0).astype(np.float32)

    # Search 4x4 grid cells for quiet negative space corners/spots suitable for secondary accents
    spots: list[tuple[float, list[int]]] = []
    gh, gw = max(16, h // 4), max(16, w // 4)
    for gy in range(4):
        for gx in range(4):
            y0, x0 = gy * gh, gx * gw
            q_score = float(np.mean(neg_space[y0 : min(h, y0 + gh), x0 : min(w, x0 + gw)]))
            if q_score >= 0.72:
                spots.append((q_score, [x0, y0, min(w - x0, gw), min(h - y0, gh)]))
    spots.sort(key=lambda t: t[0], reverse=True)
    neg_spots = [s[1] for s in spots[:4]]

    return RegionMap(
        width=w,
        height=h,
        primary_focal=primary_m,
        secondary_focal=sec_m,
        foreground=fg,
        background=bg,
        text_zones=text_m,
        negative_space=neg_space,
        primary_box=primary_box,
        secondary_boxes=secondary_boxes,
        text_boxes=text_boxes,
        negative_space_spots=neg_spots,
        focal_center=(fcx, fcy),
        light_direction=light_dir,
        bg_depth_score=bg_depth,
        clutter_score=clutter,
        reliability=reliability,
    )
