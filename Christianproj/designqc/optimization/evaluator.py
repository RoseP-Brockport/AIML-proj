"""Hybrid evaluation combining custom CNN quality scores, CV metrics, and layered composition."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from designqc.analysis.composition import CompositionMetrics
from designqc.classifier.analyzer import TechnicalQualityReport, analyze_artwork_quality
from designqc.classifier.model import DefectClassifierModel

if TYPE_CHECKING:
    from designqc.analysis.regions import RegionMap
    from designqc.planning import CreativeDirectionPlan, CreativeRefinementPlan, QualityInterpretation, ReferenceGuidance
    from designqc.profiles import StyleProfile


@dataclass(frozen=True)
class HybridWeights:
    """Objective weights for S = wQ*Q + wV*V + wC*C + wL*L + wP*P + wA*A - wD*D."""

    wQ: float = 0.32
    wC: float = 0.22
    wL: float = 0.13
    wP: float = 0.23
    wD: float = 0.22
    wA: float = 0.20
    wV: float = 0.22


@dataclass
class CandidateEvaluation:
    """Normalized evaluation breakdown for a single refinement candidate."""

    candidate_id: str
    label: str
    tier: str
    is_original: bool
    Q: float
    C: float
    L: float
    P: float
    D: float
    total_score: float
    rejected: bool
    rejection_reason: str | None
    qa_report: TechnicalQualityReport
    l1_drift: float = 0.0
    composition_metrics: CompositionMetrics | None = None
    A: float = 0.0
    readability_score: float = 0.0
    color_harmony_score: float = 0.0
    reasons: list[str] = field(default_factory=list)
    V: float = 0.0
    P_content: float = 1.0
    operating_mode: str = "professional_polish"

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "label": self.label,
            "tier": self.tier,
            "operating_mode": self.operating_mode,
            "is_original": self.is_original,
            "Q": round(self.Q, 4),
            "V": round(self.V, 4),
            "C": round(self.C, 4),
            "L": round(self.L, 4),
            "P": round(self.P, 4),
            "P_content": round(self.P_content, 4),
            "A": round(self.A, 4),
            "D": round(self.D, 4),
            "readability_score": round(self.readability_score, 4),
            "color_harmony_score": round(self.color_harmony_score, 4),
            "total_score": round(self.total_score, 4),
            "rejected": self.rejected,
            "rejection_reason": self.rejection_reason,
            "l1_drift": round(self.l1_drift, 4),
            "reasons": list(self.reasons),
            "metric_notes": (
                "Q blends custom CNN + CV technical metrics; V (visual impact), P_content, C, L, P, A, "
                "readability_score, and color_harmony_score are deterministic heuristic estimates."
            ),
            "cnn_clean_score": self.qa_report.clean_score,
            "cv_metrics": self.qa_report.cv_metrics.to_dict(),
            "composition_metrics": self.composition_metrics.to_dict() if self.composition_metrics else None,
        }


def _score_technical_quality(
    qa: TechnicalQualityReport,
    tolerated_defects: set[str],
    *,
    use_cnn: bool = True,
    abstained_defects: set[str] | None = None,
    orig_lap: float | None = None,
) -> tuple[float, float, float]:
    """Compute (technical quality score, oversharpening halo penalty, cv_q)."""
    cv = qa.cv_metrics
    tol = set(tolerated_defects) | (abstained_defects or set())
    sharp_score = float(np.clip(np.log1p(max(0.0, cv.laplacian_sharpness)) / np.log1p(300.0), 0.0, 1.0))
    if "blur" in tol:
        sharp_score = max(sharp_score, 0.72)

    halo_pen = 0.0
    if orig_lap is not None and cv.laplacian_sharpness > max(1450.0, orig_lap * 2.05) and (cv.laplacian_sharpness - orig_lap) > 450.0:
        halo_pen = float(np.clip((cv.laplacian_sharpness - max(1450.0, orig_lap * 2.05)) / 1200.0, 0.0, 0.45))

    noise_penalty = 0.0 if "noise" in tol else float(np.clip((cv.noise_sigma_est - 4.0) / 25.0, 0.0, 1.0))
    block_penalty = 0.0 if "jpeg_artifacts" in tol else float(np.clip((cv.jpeg_blockiness - 1.15) / 0.8, 0.0, 1.0))
    cv_q = float(np.clip(0.68 * sharp_score + 0.32 * (1.0 - max(noise_penalty, block_penalty)) - halo_pen, 0.0, 1.0))
    if not use_cnn:
        return cv_q, halo_pen, cv_q

    # Sum tolerated/abstained defect probability mass into effective clean score
    eff_clean = qa.clean_score
    if tol and qa.patch_reports:
        tol_bonus = float(
            np.mean(
                [
                    sum(p.class_probs.get(d, 0.0) for d in tol)
                    for p in qa.patch_reports
                ]
            )
        )
        eff_clean = float(np.clip(eff_clean + 0.85 * tol_bonus, 0.0, 1.0))

    q_val = float(np.clip(0.62 * eff_clean + 0.38 * cv_q - 0.5 * halo_pen, 0.0, 1.0))
    return q_val, halo_pen, cv_q


def _compute_local_readability_and_harmony(
    rgb_uint8: np.ndarray,
    qa: TechnicalQualityReport,
    *,
    preserve_faded: bool = False,
    luminance_key: str = "balanced",
) -> tuple[float, float, float]:
    """Compute (C_total, readability_score, color_harmony_score) heuristics."""
    cv = qa.cv_metrics
    rgb = rgb_uint8[:, :, :3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape

    # 1. Local readability: spatial high-pass micro/meso contrast for text & subject separation
    bh, bw = max(8, w // 14), max(8, h // 14)
    local_bg = cv2.resize(cv2.resize(gray, (bw, bh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    local_diff = np.abs(gray - local_bg)
    local_p75 = float(np.percentile(local_diff, 75))
    read_local = float(np.clip(local_p75 / 32.0, 0.20, 1.0))
    dr_score = float(np.clip(cv.dynamic_range_p5_p95 / (165.0 if preserve_faded else 185.0), 0.0, 1.0))
    target_rms = 44.0 if preserve_faded else 56.0
    rms_score = float(np.clip(1.0 - abs(cv.contrast_rms - target_rms) / 62.0, 0.20, 1.0))
    readability = float(np.clip(0.45 * read_local + 0.30 * dr_score + 0.25 * rms_score, 0.0, 1.0))

    # 2. Palette cohesion / color harmony heuristic (hue concentration + smooth saturation without clipping)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat_mask = hsv[:, :, 1] > 28
    if np.any(sat_mask):
        hues = hsv[:, :, 0][sat_mask]
        hist = np.bincount(hues // 10, minlength=18).astype(np.float32)
        probs = hist / max(1.0, float(np.sum(hist)))
        nz = probs[probs > 0]
        entropy = float(-np.sum(nz * np.log2(nz))) / np.log2(18.0)  # 0=monochrome, 1=rainbow scatter
        # Moderate low entropy (1-3 dominant hue families) scores best for graphic design cohesion
        cohesion = float(np.clip(1.12 - entropy * 0.75, 0.25, 1.0))
    else:
        cohesion = 0.88  # Achromatic monochrome is inherently cohesive

    if preserve_faded:
        sat_score = 1.0 if 0.08 <= cv.saturation_mean <= 0.45 else float(
            np.clip(1.0 - max(0.0, cv.saturation_mean - 0.45) * 2.2, 0.25, 1.0)
        )
    else:
        sat_score = 1.0 if 0.16 <= cv.saturation_mean <= 0.68 else float(
            np.clip(1.0 - min(abs(cv.saturation_mean - 0.16), abs(cv.saturation_mean - 0.68)) * 2.3, 0.2, 1.0)
        )

    # Luminance expectation respects intentional dark/bright compositions rather than forcing gray=128
    target_lum = 95.0 if luminance_key == "dark" else (175.0 if luminance_key == "bright" else 128.0)
    lum_score = float(np.clip(1.0 - abs(cv.mean_luminance - target_lum) / 115.0, 0.15, 1.0))
    clip_pen = min(1.0, 2.6 * (cv.shadow_clip_ratio + cv.highlight_clip_ratio))

    color_harmony = float(np.clip(0.50 * cohesion + 0.35 * sat_score + 0.15 * lum_score - 0.22 * clip_pen, 0.0, 1.0))
    c_total = float(np.clip(0.52 * readability + 0.48 * color_harmony, 0.0, 1.0))
    return c_total, readability, color_harmony


def _score_image_balance(rgb_uint8: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb_uint8[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape
    mh, mw = h // 2, w // 2
    q_means = [
        float(np.mean(gray[:mh, :mw])),
        float(np.mean(gray[:mh, mw:])),
        float(np.mean(gray[mh:, :mw])),
        float(np.mean(gray[mh:, mw:])),
    ]
    lr_diff = abs((q_means[0] + q_means[2]) - (q_means[1] + q_means[3])) * 0.5
    tb_diff = abs((q_means[0] + q_means[1]) - (q_means[2] + q_means[3])) * 0.5
    balance = 1.0 - min(1.0, 1.2 * (0.6 * lr_diff + 0.4 * tb_diff))

    edges = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    center = edges[h // 6 : 5 * h // 6, w // 6 : 5 * w // 6]
    center_focus = float(np.mean(center) / max(1e-4, np.mean(edges) + 0.05))
    focus_score = float(np.clip(center_focus / 1.4, 0.3, 1.0))
    return float(np.clip(0.65 * balance + 0.35 * focus_score, 0.0, 1.0))


def _score_preservation(orig_rgb: np.ndarray, cand_rgb: np.ndarray, *, has_transform: bool = False) -> tuple[float, float]:
    if orig_rgb.shape != cand_rgb.shape:
        cand_rgb = cv2.resize(cand_rgb, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_AREA)

    o_f = orig_rgb[:, :, :3].astype(np.float32) / 255.0
    c_f = cand_rgb[:, :, :3].astype(np.float32) / 255.0
    l1_drift = float(np.mean(np.abs(o_f - c_f)))

    o_gray = cv2.cvtColor(orig_rgb[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    c_gray = cv2.cvtColor(cand_rgb[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    o_std = float(np.std(o_gray))
    c_std = float(np.std(c_gray))
    if o_std < 1e-4 or c_std < 1e-4:
        struct_corr = 1.0 - min(1.0, l1_drift * 3.0)
    else:
        cov = float(np.mean((o_gray - np.mean(o_gray)) * (c_gray - np.mean(c_gray))))
        struct_corr = float(np.clip((cov / (o_std * c_std) + 1.0) * 0.5, 0.0, 1.0))

    o_hsv = cv2.cvtColor(orig_rgb[:, :, :3], cv2.COLOR_RGB2HSV)
    c_hsv = cv2.cvtColor(cand_rgb[:, :, :3], cv2.COLOR_RGB2HSV)
    hist_o = cv2.calcHist([o_hsv], [0], None, [18], [0, 180]).flatten()
    hist_c = cv2.calcHist([c_hsv], [0], None, [18], [0, 180]).flatten()
    hue_corr = float(np.clip(cv2.compareHist(hist_o, hist_c, cv2.HISTCMP_CORREL), 0.0, 1.0))

    if has_transform:
        # Spatial layout moves shift pixel coordinates intentionally; evaluate shift-invariant tone & hue preservation
        v_o = cv2.calcHist([o_hsv], [2], None, [32], [0, 256]).flatten()
        v_c = cv2.calcHist([c_hsv], [2], None, [32], [0, 256]).flatten()
        luma_corr = float(np.clip(cv2.compareHist(v_o, v_c, cv2.HISTCMP_CORREL), 0.0, 1.0))
        pres = float(np.clip(0.45 * luma_corr + 0.35 * hue_corr + 0.20 * struct_corr, 0.0, 1.0))
    else:
        pres = float(np.clip(0.65 * struct_corr + 0.25 * hue_corr + 0.10 * max(0.0, 1.0 - 2.0 * l1_drift), 0.0, 1.0))
    return pres, l1_drift


def _score_style_alignment(
    cand_rgb: np.ndarray,
    orig_rgb: np.ndarray,
    qa: TechnicalQualityReport,
    orig_qa: TechnicalQualityReport,
    *,
    tier: str,
    is_original: bool,
    l1_drift: float,
    style_profile: StyleProfile | None,
    plan: CreativeRefinementPlan | None,
    operation_names: list[str] | None,
) -> tuple[float, float, list[str]]:
    """Compute (alignment_score, extra_penalty, reasons) for artistic fit & intent compliance."""
    if is_original:
        return 0.60, 0.0, ["Unmodified original baseline"]

    reasons: list[str] = []
    align = 0.65
    extra_pen = 0.0
    ops = operation_names or []
    style_id = style_profile.id if style_profile else "default"

    # 1. Check plan blocked-operations compliance
    if plan is not None and ops:
        for op_n in ops:
            if op_n in plan.blocked_operations:
                extra_pen += 0.25
                align -= 0.25
                reasons.append(f"Penalized: used blocked op '{op_n}'")

    # 2. Protect border typography/detail against dark corner collapse
    if plan is not None and plan.border_has_detail:
        oh, ow = orig_rgb.shape[:2]
        my, mx = max(4, oh // 8), max(4, ow // 8)
        o_g = cv2.cvtColor(orig_rgb[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
        c_g = cv2.cvtColor(cand_rgb[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
        border_mask = np.zeros((oh, ow), dtype=bool)
        border_mask[:my, :] = True
        border_mask[-my:, :] = True
        border_mask[:, :mx] = True
        border_mask[:, -mx:] = True
        orig_border_mean = float(np.mean(o_g[border_mask]))
        cand_border_mean = float(np.mean(c_g[border_mask]))
        if orig_border_mean - cand_border_mean > 14.0:
            drop_pen = float(np.clip((orig_border_mean - cand_border_mean - 14.0) / 55.0, 0.0, 0.40))
            extra_pen += drop_pen
            align -= drop_pen * 0.7
            reasons.append("Penalized: darkened outer margin artwork/typography")

    # 3. Tier-appropriate visual change magnitude (rewards meaningful edits; Expressive allows bold shifts)
    if style_id == "preserve_original":
        target_min, target_max = 0.005, 0.045
    elif tier == "conservative":
        target_min, target_max = 0.006, 0.055
    elif tier == "balanced":
        target_min, target_max = 0.015, 0.110
    else:  # expressive: bold unmistakable creative presence rewarded
        target_min, target_max = 0.045, 0.340

    if target_min <= l1_drift <= target_max:
        align += 0.22 if tier == "expressive" else 0.16
    elif l1_drift < target_min:
        align -= 0.14 if tier == "expressive" else 0.10
    elif l1_drift > target_max * 1.45:
        align -= 0.16

    # 4. Style palette alignment (color temperature / saturation direction)
    if style_profile is not None:
        preset = style_profile.color_constraints.get("color_balance_preset")
        c_rgb = cand_rgb[:, :, :3].astype(np.float32)
        o_rgb = orig_rgb[:, :, :3].astype(np.float32)
        delta_b = float(np.mean(c_rgb[:, :, 2] - o_rgb[:, :, 2]))
        delta_r = float(np.mean(c_rgb[:, :, 0] - o_rgb[:, :, 0]))
        if isinstance(preset, dict):
            mid = preset.get("midtones") or preset.get("midtone") or [0, 0, 0]
            mid_r = float(mid[0]) if isinstance(mid, (list, tuple)) and len(mid) >= 3 else float(preset.get("midtoneRed", 0) or 0)
            mid_b = float(mid[2]) if isinstance(mid, (list, tuple)) and len(mid) >= 3 else float(preset.get("midtoneBlue", 0) or 0)
            if mid_b > 3 and delta_b > 0.8:
                align += 0.14
                reasons.append(f"Cool color atmosphere matches '{style_profile.display_name}'")
            elif mid_r > 3 and delta_r > 0.8:
                align += 0.14
                reasons.append(f"Warm color toning matches '{style_profile.display_name}'")

        if style_id in {"y2k_depthcore", "grunge_experimental", "genx_softclub", "frutiger_aero", "retro_digital", "editorial"} and any(
            n in ops for n in (
                "bloomGlow", "colorGrading", "colorBalance", "chromaticAberration", "outerGlow",
                "dropShadow", "halftone", "addNoise", "gradientMap", "splitToning", "filmGrain",
                "rimGlow", "scanlineDither", "chromeSheen", "neonHalation", "risographOverprint",
                "glitchDisplace", "lightLeakFrost", "scratchPaper",
            )
        ):
            align += 0.14
            reasons.append(f"Applied bold '{style_profile.display_name}' signature treatment")
        elif style_id in {"clean_professional", "minimalist"} and any(
            n in ops for n in ("unsharpMask", "despeckle", "brightnessContrast", "vibrance", "splitToning", "filmGrain", "chromeSheen", "risographOverprint")
        ):
            align += 0.10
            reasons.append("Clean tonal, hierarchy, and clarity polish")

    if qa.cv_metrics.contrast_rms > orig_qa.cv_metrics.contrast_rms + 3.0 and qa.cv_metrics.highlight_clip_ratio <= orig_qa.cv_metrics.highlight_clip_ratio + 0.02:
        reasons.append("Improved tonal separation without highlight clipping")

    return float(np.clip(align, 0.0, 1.0)), float(extra_pen), reasons


def _resized_mask(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    if mask.shape[:2] == (h, w):
        return mask.astype(np.float32, copy=False)
    return cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def _score_content_preservation(
    orig_rgb: np.ndarray,
    cand_rgb: np.ndarray,
    region_map: RegionMap | None = None,
    *,
    has_transform: bool = False,
) -> float:
    """Estimate preservation of subject structure & typography edges independent of global relighting."""
    if orig_rgb.shape != cand_rgb.shape:
        cand_rgb = cv2.resize(cand_rgb, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_AREA)

    og = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    cg = cv2.cvtColor(cand_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h, w = og.shape

    ogx = cv2.Sobel(og, cv2.CV_32F, 1, 0, ksize=3)
    ogy = cv2.Sobel(og, cv2.CV_32F, 0, 1, ksize=3)
    cgx = cv2.Sobel(cg, cv2.CV_32F, 1, 0, ksize=3)
    cgy = cv2.Sobel(cg, cv2.CV_32F, 0, 1, ksize=3)

    if region_map is not None:
        fg = _resized_mask(region_map.primary_focal, h, w)
        txt = _resized_mask(region_map.text_zones, h, w)
        weight_mask = np.clip(0.20 + 0.85 * fg + 0.95 * txt, 0.0, 1.5)
    else:
        weight_mask = np.ones((h, w), dtype=np.float32)

    # Zero-mean cosine correlation of edge gradients weighted toward focal/text zones
    num = float(np.sum(weight_mask * (ogx * cgx + ogy * cgy)))
    den_o = float(np.sqrt(np.sum(weight_mask * (ogx * ogx + ogy * ogy)) + 1e-6))
    den_c = float(np.sqrt(np.sum(weight_mask * (cgx * cgx + cgy * cgy)) + 1e-6))
    grad_corr = float(np.clip(num / max(1e-5, den_o * den_c), 0.0, 1.0))

    if has_transform:
        hist_o = cv2.calcHist([orig_rgb], [0, 1, 2], None, [6, 6, 6], [0, 256, 0, 256, 0, 256]).flatten()
        hist_c = cv2.calcHist([cand_rgb], [0, 1, 2], None, [6, 6, 6], [0, 256, 0, 256, 0, 256]).flatten()
        hist_o /= max(1.0, float(hist_o.sum()))
        hist_c /= max(1.0, float(hist_c.sum()))
        bc = float(np.sum(np.sqrt(np.maximum(0.0, hist_o * hist_c))))
        return float(np.clip(0.55 * grad_corr + 0.45 * bc, 0.0, 1.0))

    # Text luminance polarity/readability check when text zones exist
    text_keep = 1.0
    if region_map is not None and float(np.mean(region_map.text_zones)) > 0.01:
        tm = _resized_mask(region_map.text_zones, h, w) > 0.45
        if int(np.sum(tm)) > 16:
            orig_t_std = float(np.std(og[tm]))
            cand_t_std = float(np.std(cg[tm]))
            if orig_t_std > 0.05:
                text_keep = float(np.clip(cand_t_std / (orig_t_std + 1e-4), 0.35, 1.15))
                text_keep = min(1.0, text_keep)

    return float(np.clip(0.75 * grad_corr + 0.25 * text_keep, 0.0, 1.0))


def _score_visual_impact(
    cand_rgb: np.ndarray,
    orig_rgb: np.ndarray,
    region_map: RegionMap | None = None,
) -> float:
    """Estimate foreground-background depth, focal separation, and dynamic range (heuristic)."""
    if orig_rgb.shape != cand_rgb.shape:
        cand_rgb = cv2.resize(cand_rgb, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_AREA)

    c_gray = cv2.cvtColor(cand_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    o_gray = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = c_gray.shape

    # Dynamic range without clipping
    p5, p95 = np.percentile(c_gray, [5, 95])
    dyn_score = float(np.clip((p95 - p5) / 185.0, 0.0, 1.0))

    # Figure-ground separation (luminance + chrominance difference between focal & background)
    c_lab = cv2.cvtColor(cand_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    o_lab = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    if region_map is not None and float(np.mean(region_map.primary_focal)) > 0.02:
        fg = _resized_mask(region_map.primary_focal, h, w)
        bg = _resized_mask(region_map.background, h, w)
        fg_w = fg / max(1e-4, float(fg.sum()))
        bg_w = bg / max(1e-4, float(bg.sum()))

        c_fg_mean = np.tensordot(fg_w, c_lab, axes=([0, 1], [0, 1]))
        c_bg_mean = np.tensordot(bg_w, c_lab, axes=([0, 1], [0, 1]))
        o_fg_mean = np.tensordot(fg_w, o_lab, axes=([0, 1], [0, 1]))
        o_bg_mean = np.tensordot(bg_w, o_lab, axes=([0, 1], [0, 1]))

        c_sep = float(np.linalg.norm((c_fg_mean - c_bg_mean) * np.array([1.2, 0.9, 0.9])))
        o_sep = float(np.linalg.norm((o_fg_mean - o_bg_mean) * np.array([1.2, 0.9, 0.9])))
        sep_score = float(np.clip(c_sep / 75.0, 0.0, 1.0))
        sep_gain = float(np.clip(0.5 + (c_sep - o_sep) / 36.0, 0.0, 1.0))

        # Specular/rim crispness inside focal region
        c_lap = np.abs(cv2.Laplacian(c_gray / 255.0, cv2.CV_32F))
        o_lap = np.abs(cv2.Laplacian(o_gray / 255.0, cv2.CV_32F))
        fg_detail = float(np.sum(fg_w * c_lap))
        orig_fg_detail = float(np.sum(fg_w * o_lap))
        detail_gain = float(np.clip(0.5 + (fg_detail - orig_fg_detail) * 14.0, 0.0, 1.0))
    else:
        sep_score = float(np.clip(np.std(c_gray) / 64.0, 0.0, 1.0))
        sep_gain = float(np.clip(0.5 + (np.std(c_gray) - np.std(o_gray)) / 32.0, 0.0, 1.0))
        detail_gain = 0.5

    # Text readability vs local surroundings if text exists
    text_clarity = 0.65
    if region_map is not None and float(np.mean(region_map.text_zones)) > 0.008:
        tm = _resized_mask(region_map.text_zones, h, w) > 0.45
        if int(np.sum(tm)) > 16:
            text_clarity = float(np.clip(np.std(c_gray[tm]) / 55.0, 0.0, 1.0))

    return float(
        np.clip(
            0.26 * dyn_score + 0.30 * sep_score + 0.20 * sep_gain + 0.14 * detail_gain + 0.10 * text_clarity,
            0.0,
            1.0,
        )
    )


def evaluate_candidate(
    candidate_id: str,
    label: str,
    is_original: bool,
    cand_rgb: np.ndarray,
    orig_rgb: np.ndarray,
    orig_qa: TechnicalQualityReport,
    classifier: DefectClassifierModel,
    *,
    tier: str = "balanced",
    num_operations: int = 0,
    weights: HybridWeights | None = None,
    style_profile: StyleProfile | None = None,
    composition_metrics: CompositionMetrics | None = None,
    orig_composition_metrics: CompositionMetrics | None = None,
    use_cnn: bool = True,
    interpretation: QualityInterpretation | None = None,
    plan: CreativeRefinementPlan | None = None,
    operation_names: list[str] | None = None,
    reference_guidance: ReferenceGuidance | None = None,
    operating_mode: str = "professional_polish",
    region_map: RegionMap | None = None,
    direction_plan: CreativeDirectionPlan | None = None,
    operation_kinds: list[str] | None = None,
    force_composition: bool = False,
) -> CandidateEvaluation:
    """Evaluate a rendered candidate with custom CNN, CV heuristics, creative plan & style alignment."""
    w = weights or (style_profile.weights if style_profile is not None else HybridWeights())
    tolerated = (
        set(interpretation.effective_tolerated_defects)
        if interpretation is not None
        else (set(style_profile.tolerated_defects) if style_profile is not None else set())
    )
    abstained = {a["defect_type"] for a in interpretation.abstained_defects} if interpretation is not None else set()
    base_pres = style_profile.min_preservation if style_profile is not None else 0.65
    preserve_orig_style = style_profile is not None and style_profile.id == "preserve_original"
    eff_mode = "technical_repair" if preserve_orig_style else operating_mode
    is_expressive = (tier == "expressive" or eff_mode in {"creative_redesign", "experimental_art_direction"}) and not preserve_orig_style

    if eff_mode == "technical_repair":
        min_pres = base_pres
        min_l1_required = 0.004
    elif eff_mode == "professional_polish":
        min_pres = max(0.50, base_pres - 0.14) if tier == "expressive" else max(0.56, base_pres - 0.08)
        min_l1_required = 0.007
    elif eff_mode == "creative_redesign":
        min_pres = 0.42
        min_l1_required = 0.035 if is_expressive else 0.012
    else:  # experimental_art_direction
        min_pres = 0.36
        min_l1_required = 0.048 if is_expressive else 0.015

    preserve_faded = False
    if plan is not None and "vibrance_boost" in plan.blocked_operations:
        preserve_faded = True
    lum_key = plan.luminance_key if plan is not None else "balanced"

    qa = orig_qa if is_original else analyze_artwork_quality(cand_rgb, classifier, max_patches=24)

    q_score, halo_pen, cand_cv_q = _score_technical_quality(
        qa,
        tolerated,
        use_cnn=use_cnn,
        abstained_defects=abstained,
        orig_lap=orig_qa.cv_metrics.laplacian_sharpness if not is_original else None,
    )
    orig_q, _, orig_cv_q = _score_technical_quality(
        orig_qa,
        tolerated,
        use_cnn=use_cnn,
        abstained_defects=abstained,
        orig_lap=None,
    )
    c_score, readability, color_harmony = _compute_local_readability_and_harmony(
        cand_rgb,
        qa,
        preserve_faded=preserve_faded,
        luminance_key=lum_key,
    )
    orig_c, _, _ = _compute_local_readability_and_harmony(
        orig_rgb,
        orig_qa,
        preserve_faded=preserve_faded,
        luminance_key=lum_key,
    )
    v_score = _score_visual_impact(cand_rgb, orig_rgb, region_map=region_map)
    orig_v = v_score if is_original else _score_visual_impact(orig_rgb, orig_rgb, region_map=region_map)
    img_balance = _score_image_balance(cand_rgb)
    l_score = (
        float(0.70 * composition_metrics.composition_score + 0.30 * img_balance)
        if composition_metrics is not None
        else img_balance
    )

    if is_original:
        p_score = 1.0
        p_content = 1.0
        d_score = 0.0
        l1_drift = 0.0
        rejected = False
        reason = None
        a_score, _, reasons = _score_style_alignment(
            cand_rgb,
            orig_rgb,
            qa,
            orig_qa,
            tier=tier,
            is_original=True,
            l1_drift=0.0,
            style_profile=style_profile,
            plan=plan,
            operation_names=operation_names,
        )
    else:
        has_transform = bool(operation_names and any(n in {"translate", "scale", "transform"} for n in operation_names))
        p_l1, l1_drift = _score_preservation(orig_rgb, cand_rgb, has_transform=has_transform)
        p_content = _score_content_preservation(orig_rgb, cand_rgb, region_map=region_map, has_transform=has_transform)
        if eff_mode == "technical_repair":
            p_score = p_l1
        elif eff_mode == "professional_polish":
            p_score = float(0.55 * p_l1 + 0.45 * p_content)
        elif eff_mode == "creative_redesign":
            p_score = float(0.20 * p_l1 + 0.80 * p_content)
        else:
            p_score = float(0.12 * p_l1 + 0.88 * p_content)

        a_score, extra_pen, reasons = _score_style_alignment(
            cand_rgb,
            orig_rgb,
            qa,
            orig_qa,
            tier=tier,
            is_original=False,
            l1_drift=l1_drift,
            style_profile=style_profile,
            plan=plan,
            operation_names=operation_names,
        )
        op_kinds_set = set(operation_kinds or [])
        if eff_mode in {"professional_polish", "creative_redesign", "experimental_art_direction"}:
            if "lighting" in op_kinds_set:
                a_score = float(np.clip(a_score + 0.12, 0.0, 1.0))
                reasons.append("Applied directional focal lighting & background depth separation")
            if "procedural" in op_kinds_set:
                a_score = float(np.clip(a_score + 0.10, 0.0, 1.0))
                reasons.append("Added aligned procedural graphic layers & atmospheric detail")
            if "reuse" in op_kinds_set:
                a_score = float(np.clip(a_score + 0.09, 0.0, 1.0))
                reasons.append("Synthesized scaled echoes / reflections from existing artwork elements")

        if reference_guidance is not None:
            from designqc.planning.reference import score_reference_alignment

            ref_sim = score_reference_alignment(cand_rgb, reference_guidance)
            orig_ref_sim = score_reference_alignment(orig_rgb, reference_guidance)
            a_score = float(np.clip(0.75 * a_score + 0.25 * ref_sim, 0.0, 1.0))
            if ref_sim > orig_ref_sim + 0.02:
                reasons.append(f"Moved palette & tone closer to reference artwork ({orig_ref_sim:.2f} -> {ref_sim:.2f})")

        clip_delta = max(
            0.0,
            (qa.cv_metrics.shadow_clip_ratio + qa.cv_metrics.highlight_clip_ratio)
            - (orig_qa.cv_metrics.shadow_clip_ratio + orig_qa.cv_metrics.highlight_clip_ratio),
        )
        clip_tol = 0.12 if eff_mode in {"creative_redesign", "experimental_art_direction"} else (0.06 if is_expressive else 0.025)
        clip_pen = float(max(0.0, clip_delta - clip_tol)) * (0.55 if is_expressive else 1.25)
        oversat_pen = max(0.0, qa.cv_metrics.saturation_mean - (0.88 if is_expressive else 0.80)) * 1.2
        op_cost = 0.008 * num_operations if eff_mode in {"creative_redesign", "experimental_art_direction"} else 0.012 * num_operations
        drift_weight = 0.05 if eff_mode in {"creative_redesign", "experimental_art_direction"} else (0.16 if is_expressive else 0.42)
        d_score = float(np.clip(op_cost + drift_weight * l1_drift + clip_pen + oversat_pen + halo_pen + extra_pen, 0.0, 1.0))

        rejected = False
        reason = None
        if l1_drift < min_l1_required:
            rejected = True
            reason = (
                f"Negligible visual change — below meaningful-change threshold for '{eff_mode}' "
                f"(L1 drift {l1_drift*100:.2f}% < {min_l1_required*100:.1f}%)"
            )
        elif p_score < min_pres:
            rejected = True
            reason = f"Violated content preservation constraint (P={p_score:.2f} < {min_pres:.2f})"
        elif halo_pen >= 0.30 and not is_expressive:
            rejected = True
            reason = "Excessive oversharpening halo artifacts detected"
        elif (
            not is_expressive
            and (
                (qa.clean_score < orig_qa.clean_score - 0.05 and not (tolerated or abstained))
                or (
                    q_score < orig_q - 0.12
                    and not (tolerated or abstained)
                    and (
                        cand_cv_q < orig_cv_q - 0.06
                        or qa.cv_metrics.noise_sigma_est > orig_qa.cv_metrics.noise_sigma_est + 3.0
                        or qa.cv_metrics.jpeg_blockiness > orig_qa.cv_metrics.jpeg_blockiness + 0.15
                        or qa.cv_metrics.laplacian_sharpness < orig_qa.cv_metrics.laplacian_sharpness * 0.72
                    )
                )
            )
        ):
            rejected = True
            reason = f"Introduced technical defects (Q {orig_q:.2f} -> {q_score:.2f})"
        elif is_expressive and q_score < orig_q - 0.24 and cand_cv_q < orig_cv_q - 0.16:
            rejected = True
            reason = f"Severe quality degradation during creative transform (Q {orig_q:.2f} -> {q_score:.2f})"
        elif clip_delta > (0.28 if eff_mode in {"creative_redesign", "experimental_art_direction"} else (0.20 if is_expressive else 0.10)):
            rejected = True
            reason = f"Excessive tonal clipping (+{clip_delta*100:.1f}%)"
        elif (
            orig_composition_metrics is not None
            and composition_metrics is not None
            and (
                composition_metrics.overlap_score < orig_composition_metrics.overlap_score - (0.10 if force_composition else 0.06)
                or composition_metrics.margin_balance < orig_composition_metrics.margin_balance - (0.24 if force_composition else 0.12)
                or composition_metrics.composition_score < orig_composition_metrics.composition_score - (0.14 if force_composition else 0.06)
            )
        ):
            rejected = True
            reason = "Composition regression: introduced layer overlap or margin imbalance"

        if not rejected:
            if q_score > orig_q + 0.025:
                reasons.insert(0, f"Improved CNN+CV technical quality (Q {orig_q:.2f} -> {q_score:.2f})")
            if v_score > orig_v + 0.04:
                reasons.insert(0, f"Boosted foreground depth & focal impact (V {orig_v:.2f} -> {v_score:.2f}, heuristic)")
            if c_score > orig_c + 0.025:
                reasons.append(f"Improved tonal readability & cohesion (C {orig_c:.2f} -> {c_score:.2f})")
            if (
                orig_composition_metrics is not None
                and composition_metrics is not None
                and composition_metrics.composition_score > orig_composition_metrics.composition_score + 0.015
            ):
                reasons.append(
                    f"Improved multi-layer composition & spacing (L {orig_composition_metrics.composition_score:.2f} -> {composition_metrics.composition_score:.2f})"
                )
            if not reasons:
                reasons.append(f"Balanced refinement preserving artwork structure (P={p_score:.2f})")

    # Mode-calibrated weights combining CNN quality Q, impact V, composition L, color C, style A, preservation P, penalty D
    base_wV = getattr(w, "wV", 0.22)
    if eff_mode == "technical_repair":
        wV_eff, wP_eff = 0.06, max(w.wP, 0.30)
    elif eff_mode == "professional_polish":
        wV_eff, wP_eff = 0.18, w.wP
    elif eff_mode == "creative_redesign":
        wV_eff, wP_eff = max(base_wV, 0.30), min(w.wP, 0.18)
    else:
        wV_eff, wP_eff = max(base_wV, 0.34), min(w.wP, 0.14)

    total = (
        w.wQ * q_score
        + wV_eff * v_score
        + w.wC * c_score
        + w.wL * l_score
        + wP_eff * p_score
        + getattr(w, "wA", 0.20) * a_score
        - w.wD * d_score
    )
    return CandidateEvaluation(
        candidate_id=candidate_id,
        label=label,
        tier=tier,
        is_original=is_original,
        Q=q_score,
        C=c_score,
        L=l_score,
        P=p_score,
        D=d_score,
        total_score=float(total),
        rejected=rejected,
        rejection_reason=reason,
        qa_report=qa,
        l1_drift=l1_drift,
        composition_metrics=composition_metrics,
        A=a_score,
        readability_score=readability,
        color_harmony_score=color_harmony,
        reasons=reasons,
        V=v_score,
        P_content=p_content,
        operating_mode=eff_mode,
    )
