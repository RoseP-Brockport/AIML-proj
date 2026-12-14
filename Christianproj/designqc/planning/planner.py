"""Deterministic artwork-specific creative refinement planner (no runtime LLM)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from designqc.analysis.composition import CompositionMetrics
from designqc.classifier.analyzer import TechnicalQualityReport
from designqc.importers.models import ArtworkDocument, ProcessingMode

from .intent import IntentPreferences, QualityInterpretation

if TYPE_CHECKING:
    from designqc.profiles import StyleProfile


@dataclass
class CreativeRefinementPlan:
    """Structured strategy guiding staged candidate generation and evaluation."""

    artwork_summary: list[str]
    strengths: list[str]
    needs: list[str]
    blocked_operations: dict[str, str]
    recommended_stages: list[str]
    border_has_detail: bool
    low_local_contrast: bool
    palette_temperature: str  # "cool" | "warm" | "neutral"
    luminance_key: str        # "dark" | "bright" | "balanced"
    allow_composition_changes: bool
    explanations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _measure_border_detail_and_local_contrast(rgb_uint8: np.ndarray) -> tuple[bool, bool, str, str]:
    rgb = rgb_uint8[:, :, :3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape

    # Check outer 14% margins for text/frame detail that dark vignettes would obscure
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    my = max(4, int(round(h * 0.14)))
    mx = max(4, int(round(w * 0.14)))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:my, :] = True
    border_mask[-my:, :] = True
    border_mask[:, :mx] = True
    border_mask[:, -mx:] = True
    border_edge = float(np.mean(lap[border_mask]))
    center_edge = float(np.mean(lap[~border_mask])) if np.any(~border_mask) else border_edge
    border_has_detail = border_edge > 4.5 and border_edge >= 0.45 * max(1.0, center_edge)

    # Local contrast check: median 16x16 block luminance spread
    bh, bw = max(1, h // 16), max(1, w // 16)
    small = cv2.resize(gray, (max(8, bw), max(8, bh)), interpolation=cv2.INTER_AREA)
    local_std = float(np.std(gray - cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)))
    low_local_contrast = local_std < 14.0

    # Palette temperature
    r_m = float(np.mean(rgb[:, :, 0]))
    b_m = float(np.mean(rgb[:, :, 2]))
    if b_m - r_m > 14.0:
        temp = "cool"
    elif r_m - b_m > 14.0:
        temp = "warm"
    else:
        temp = "neutral"

    mean_l = float(np.mean(gray))
    if mean_l < 75.0:
        l_key = "dark"
    elif mean_l > 185.0:
        l_key = "bright"
    else:
        l_key = "balanced"

    return border_has_detail, low_local_contrast, temp, l_key


def build_refinement_plan(
    rgb_uint8: np.ndarray,
    qa: TechnicalQualityReport,
    interpretation: QualityInterpretation,
    doc: ArtworkDocument,
    *,
    style_profile: StyleProfile | None = None,
    intent: IntentPreferences | None = None,
    composition_metrics: CompositionMetrics | None = None,
) -> CreativeRefinementPlan:
    """Analyze artwork strengths, weaknesses, and constraints into a structured refinement plan."""
    prefs = intent or IntentPreferences()
    cv = qa.cv_metrics
    border_has_detail, low_local, temp, l_key = _measure_border_detail_and_local_contrast(rgb_uint8)

    summary: list[str] = [
        f"{temp.title()} palette ({l_key} tonal key)",
        f"Mode: {'Layered' if doc.processing_mode == ProcessingMode.LAYERED else 'Flat'} ({doc.width}x{doc.height})",
    ]
    strengths: list[str] = []
    needs: list[str] = []
    blocked: dict[str, str] = {}
    stages: list[str] = []
    explanations: list[str] = []

    action_types = {d.defect_type for d in interpretation.actionable_defects}
    tolerated = interpretation.effective_tolerated_defects

    # Strengths
    if not action_types and qa.clean_score >= 0.45:
        strengths.append("Technically clean signal")
    if 42.0 <= cv.contrast_rms <= 78.0 and cv.dynamic_range_p5_p95 >= 150.0:
        strengths.append("Balanced tonal dynamic range")
    if 0.22 <= cv.saturation_mean <= 0.65:
        strengths.append("Cohesive color saturation")
    if composition_metrics is not None and composition_metrics.composition_score >= 0.78:
        strengths.append("Well-balanced layer composition")

    for p in interpretation.preserved_characteristics:
        summary.append(f"Intentional {p['characteristic']} detected")
        explanations.append(f"Preserved {p['characteristic']}: {p['reason']}.")

    for ab in interpretation.abstained_defects:
        explanations.append(ab["reason"])

    # Needs & Blocked Operations
    if "blur" in action_types:
        needs.append("clarity_restoration")
        stages.append("technical_correction")
    if "noise" in action_types or "jpeg_artifacts" in action_types:
        needs.append("artifact_cleanup")
        if "technical_correction" not in stages:
            stages.append("technical_correction")

    if "noise" in tolerated:
        blocked["despeckle"] = "Blocked despeckle to preserve intentional grain/texture"
    if "blur" in tolerated:
        blocked["unsharpMask"] = "Blocked sharpening to preserve intentional soft atmosphere"
        summary.append("Soft/ambient aesthetic preserved")
    if "pixelated" in tolerated:
        blocked["gaussianBlur"] = "Blocked smoothing to preserve crisp pixel art edges"
        blocked["despeckle"] = "Blocked despeckle to preserve pixel-art grid"

    # Never sharpen heavily over uncleaned severe noise or JPEG artifacts
    if ("noise" in action_types or ("jpeg_artifacts" in action_types and cv.jpeg_blockiness > 1.3)) and "unsharpMask" not in blocked:
        blocked["unsharpMask_standalone"] = "Prevented standalone sharpening on noisy/JPEG-artifacted artwork"

    # Tonal & Readability needs
    if prefs.preserve_faded_colors:
        blocked["high_contrast_boost"] = "User requested preserving faded/muted tonal palette"
        blocked["vibrance_boost"] = "User requested preserving faded color palette"
        summary.append("Faded tonal look preserved")
    elif cv.contrast_rms < 42.0 or cv.dynamic_range_p5_p95 < 145.0 or low_local or l_key != "balanced":
        needs.append("tonal_depth_and_readability")
        stages.append("tonal_foundation")

    # Color & Atmospheric treatment guided by style profile
    style_id = style_profile.id if style_profile else "default"
    if style_id != "preserve_original":
        if not prefs.preserve_faded_colors and (cv.saturation_mean < 0.28 or style_id in {"y2k_depthcore", "grunge_experimental", "genx_softclub", "frutiger_aero", "retro_digital", "editorial"}):
            needs.append("style_color_treatment")
            stages.append("color_treatment")
        if style_id in {"y2k_depthcore", "grunge_experimental", "clean_professional", "genx_softclub", "frutiger_aero", "editorial"}:
            needs.append("lighting_and_depth")
            stages.append("lighting_and_depth")

    # Protect border typography, light-key canvases, and minimalist negative space from dark vignettes
    if border_has_detail:
        blocked["vignette"] = "Blocked dark vignette because outer margins contain typography or key visual detail"
        explanations.append("Blocked vignette to protect edge/border typography and framing elements.")
    elif style_id == "minimalist":
        blocked["vignette"] = "Blocked dark vignette to preserve minimalist negative space"
        explanations.append("Blocked vignette to preserve clean minimalist negative space.")
    elif l_key == "bright" or cv.mean_luminance > 175.0:
        blocked["vignette"] = "Blocked dark vignette on bright/light-key background to preserve clean canvas"
        explanations.append("Blocked dark vignette to keep light background clean and uniform.")

    # Composition check for Mode A
    allow_comp = False
    if doc.processing_mode == ProcessingMode.LAYERED:
        comp_ok = composition_metrics is not None and composition_metrics.composition_score >= 0.85 and composition_metrics.overlap_score >= 0.95
        profile_allows = style_profile.allow_composition_move if style_profile else True
        if profile_allows and not comp_ok:
            allow_comp = True
            needs.append("composition_refinement")
            stages.append("composition_balance")
        elif comp_ok:
            explanations.append("Retained existing layer arrangement: composition already balanced.")

    if not stages:
        stages.append("final_finishing")

    return CreativeRefinementPlan(
        artwork_summary=summary,
        strengths=strengths,
        needs=needs,
        blocked_operations=blocked,
        recommended_stages=stages,
        border_has_detail=border_has_detail,
        low_local_contrast=low_local,
        palette_temperature=temp,
        luminance_key=l_key,
        allow_composition_changes=allow_comp,
        explanations=explanations,
    )
