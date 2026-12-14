"""Separate low-level defect detection from artistic intent interpretation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from designqc.classifier.analyzer import DefectPrediction, TechnicalQualityReport
from designqc.importers.models import ArtworkDocument

if TYPE_CHECKING:
    from designqc.profiles import StyleProfile


@dataclass(frozen=True)
class IntentPreferences:
    """Explicit user preservation controls and protected regions."""

    preserve_grain: bool = False
    preserve_pixelation: bool = False
    preserve_blur: bool = False
    preserve_distortion: bool = False
    preserve_faded_colors: bool = False
    preserve_textures: bool = False
    protected_regions: tuple[tuple[int, int, int, int], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "preserve_grain": self.preserve_grain,
            "preserve_pixelation": self.preserve_pixelation,
            "preserve_blur": self.preserve_blur,
            "preserve_distortion": self.preserve_distortion,
            "preserve_faded_colors": self.preserve_faded_colors,
            "preserve_textures": self.preserve_textures,
            "protected_regions": [list(r) for r in self.protected_regions],
        }


@dataclass
class QualityInterpretation:
    """Context-aware interpretation distinguishing defects from artistic intent."""

    actionable_defects: list[DefectPrediction] = field(default_factory=list)
    preserved_characteristics: list[dict[str, str]] = field(default_factory=list)
    abstained_defects: list[dict[str, str]] = field(default_factory=list)
    effective_tolerated_defects: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "actionable_defects": [asdict(d) for d in self.actionable_defects],
            "preserved_characteristics": self.preserved_characteristics,
            "abstained_defects": self.abstained_defects,
            "effective_tolerated_defects": sorted(self.effective_tolerated_defects),
        }


def _rect_iou_overlap(a: list[int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    return ix1 > ix0 and iy1 > iy0


def interpret_quality_findings(
    qa: TechnicalQualityReport,
    doc: ArtworkDocument,
    *,
    style_profile: StyleProfile | None = None,
    intent: IntentPreferences | None = None,
) -> QualityInterpretation:
    """Interpret raw CNN + CV findings using document format, style tolerances, and user intent."""
    prefs = intent or IntentPreferences()
    tolerated: set[str] = set(style_profile.tolerated_defects) if style_profile else set()

    if prefs.preserve_grain or prefs.preserve_textures:
        tolerated.add("noise")
    if prefs.preserve_pixelation:
        tolerated.add("pixelated")
    if prefs.preserve_blur:
        tolerated.add("blur")

    cv = qa.cv_metrics
    is_lossless_src = doc.format_family in {"png", "psd", "pcraft"}

    actionable: list[DefectPrediction] = []
    preserved: list[dict[str, str]] = []
    abstained: list[dict[str, str]] = []

    for d in qa.defects:
        dtype = d.defect_type

        # 1. User / Style-profile intentional preservation
        if dtype in tolerated:
            reason = (
                "User intent enabled"
                if (
                    (dtype == "noise" and (prefs.preserve_grain or prefs.preserve_textures))
                    or (dtype == "pixelated" and prefs.preserve_pixelation)
                    or (dtype == "blur" and prefs.preserve_blur)
                )
                else f"Compatible with style profile '{style_profile.display_name if style_profile else 'selected'}'"
            )
            preserved.append({"characteristic": dtype, "reason": reason})
            continue

        # 2. Protected region guard: abstain if affected regions fall strictly inside protected boxes
        if prefs.protected_regions and d.affected_regions:
            all_protected = all(
                any(_rect_iou_overlap(reg, prot) for prot in prefs.protected_regions)
                for reg in d.affected_regions
            )
            if all_protected:
                preserved.append(
                    {
                        "characteristic": dtype,
                        "reason": "Detected region lies inside user-protected area",
                    }
                )
                continue

        # 3. Context-aware false-positive abstention on lossless typography/vector art
        if dtype == "jpeg_artifacts" and is_lossless_src and cv.jpeg_blockiness <= 1.25:
            abstained.append(
                {
                    "defect_type": dtype,
                    "reason": (
                        f"Abstained: lossless {doc.format_family.upper()} source with low 8x8 "
                        f"blockiness ({cv.jpeg_blockiness:.2f}); likely crisp typography or thin edges."
                    ),
                }
            )
            continue

        if dtype == "pixelated" and is_lossless_src and d.affected_ratio < 0.45 and cv.laplacian_sharpness > 40.0:
            abstained.append(
                {
                    "defect_type": dtype,
                    "reason": (
                        f"Abstained: localized anti-aliased edges ({d.affected_ratio*100:.0f}% patches) "
                        "on sharp lossless artwork; insufficient evidence of true upscaling pixelation."
                    ),
                }
            )
            continue

        # 4. Uncertainty abstention when calibrated confidence is borderline
        if d.mean_calibrated_prob < 0.52 and d.affected_ratio < 0.30:
            abstained.append(
                {
                    "defect_type": dtype,
                    "reason": (
                        f"Uncertain detection (cal_prob={d.mean_calibrated_prob:.2f}, "
                        f"coverage={d.affected_ratio:.2f}); abstaining from automatic correction."
                    ),
                }
            )
            continue

        actionable.append(d)

    return QualityInterpretation(
        actionable_defects=actionable,
        preserved_characteristics=preserved,
        abstained_defects=abstained,
        effective_tolerated_defects=tolerated,
    )
