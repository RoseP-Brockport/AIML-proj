"""Technical quality assurance engine combining custom CNN patch scoring and CV metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from designqc.analysis.metrics import CVTechnicalMetrics, compute_cv_metrics

from .model import DefectClassifierModel


@dataclass
class PatchReport:
    """Localized CNN defect analysis for a single original-resolution patch."""

    region: list[int]  # [x, y, width, height]
    predicted_class: str
    model_score: float       # Uncalibrated raw softmax score
    calibrated_prob: float   # Temperature-scaled probability
    class_probs: dict[str, float]


@dataclass
class DefectPrediction:
    """Aggregated artwork-level defect finding with recommended corrective operation."""

    defect_type: str
    patch_count: int
    affected_ratio: float
    max_model_score: float
    mean_calibrated_prob: float
    severity: str
    affected_regions: list[list[int]]
    recommended_operation: str


@dataclass
class TechnicalQualityReport:
    """Complete technical QA output for an artwork image."""

    image_size: list[int]
    patch_size: int
    patches_analyzed: int
    clean_score: float
    # Alias for clean_score retained for downstream compatibility.
    cnn_quality_score: float
    cv_metrics: CVTechnicalMetrics
    defects: list[DefectPrediction] = field(default_factory=list)
    patch_reports: list[PatchReport] = field(default_factory=list)
    recommended_operations: list[dict[str, Any]] = field(default_factory=list)
    calibration_note: str = (
        "model_score is raw uncalibrated softmax output; "
        "calibrated_prob applies validation temperature scaling."
    )
    multi_scale_clean_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "patches_analyzed": self.patches_analyzed,
            "clean_score": self.clean_score,
            "cnn_quality_score": self.cnn_quality_score,
            "multi_scale_clean_score": self.multi_scale_clean_score,
            "cv_metrics": self.cv_metrics.to_dict(),
            "defects": [asdict(d) for d in self.defects],
            "recommended_operations": self.recommended_operations,
            "calibration_note": self.calibration_note,
        }


# Preserve camelCase operation names and despeckle for downstream compatibility.
_DEFECT_TO_CORRECTION: dict[str, tuple[str, dict[str, Any]]] = {
    "blur": ("unsharpMask", {"amount": 45, "radius": 1.1, "threshold": 2}),
    "noise": ("despeckle", {}),
    "jpeg_artifacts": ("despeckle", {}),
    "pixelated": ("conservativeResampleCheck", {"note": "Avoid aggressive sharpening on pixelated edges"}),
}


def _load_rgb_array(image_or_path: str | Path | np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(image_or_path, np.ndarray):
        arr = image_or_path
        if arr.ndim == 2:
            return np.stack([arr, arr, arr], axis=-1).astype(np.uint8)
        return arr[:, :, :3].astype(np.uint8)
    if isinstance(image_or_path, Image.Image):
        im = ImageOps.exif_transpose(image_or_path).convert("RGB")
        return np.asarray(im, dtype=np.uint8)
    with Image.open(Path(image_or_path)) as im:
        im_rgb = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im_rgb, dtype=np.uint8)


def _select_patch_coords(
    rgb: np.ndarray, patch_size: int = 32, max_patches: int = 36
) -> list[tuple[int, int]]:
    """Select informative non-empty patches across the image for CNN inspection."""
    h, w, _ = rgb.shape
    if h < patch_size or w < patch_size:
        return [(0, 0)]

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    step_y = max(patch_size, (h - patch_size) // 6)
    step_x = max(patch_size, (w - patch_size) // 6)

    scored: list[tuple[float, int, int]] = []
    for y in range(0, h - patch_size + 1, step_y):
        for x in range(0, w - patch_size + 1, step_x):
            patch_std = float(np.std(gray[y : y + patch_size, x : x + patch_size]))
            edge_energy = float(np.mean(lap[y : y + patch_size, x : x + patch_size]))
            scored.append((edge_energy + 0.5 * patch_std, y, x))

    # Filter out nearly solid-color regions when textured patches exist
    informative = [t for t in scored if t[0] > 4.0]
    pool = informative if len(informative) >= 4 else scored
    pool.sort(key=lambda t: t[0], reverse=True)
    return [(y, x) for _, y, x in pool[:max_patches]]


def _extract_patches_nchw(rgb: np.ndarray, coords: list[tuple[int, int]], patch_size: int) -> np.ndarray:
    """Extract normalized float32 patches in NCHW order from (y, x) coordinates."""
    return np.stack(
        [
            np.transpose(
                rgb[y : y + patch_size, x : x + patch_size, :].astype(np.float32) / 255.0,
                (2, 0, 1),
            )
            for y, x in coords
        ],
        axis=0,
    )


def _build_cv_recommendations(cv_metrics: CVTechnicalMetrics) -> list[dict[str, Any]]:
    recommendations: list[dict[str, Any]] = []
    if cv_metrics.contrast_rms < 32.0 or cv_metrics.dynamic_range_p5_p95 < 110.0:
        recommendations.append(
            {
                "trigger": "cv:low_contrast",
                "operation": "brightnessContrast",
                "suggested_params": {"brightness": 4, "contrast": 14},
                "severity": "moderate",
            }
        )
    if cv_metrics.mean_luminance < 70.0:
        recommendations.append(
            {
                "trigger": "cv:underexposed",
                "operation": "brightnessContrast",
                "suggested_params": {"brightness": 16, "contrast": 6},
                "severity": "moderate",
            }
        )
    elif cv_metrics.mean_luminance > 205.0 and cv_metrics.highlight_clip_ratio > 0.15:
        recommendations.append(
            {
                "trigger": "cv:overexposed",
                "operation": "brightnessContrast",
                "suggested_params": {"brightness": -14, "contrast": 6},
                "severity": "moderate",
            }
        )
    return recommendations


def analyze_artwork_quality(
    image_or_path: str | Path | np.ndarray | Image.Image,
    classifier: DefectClassifierModel,
    *,
    patch_size: int = 32,
    max_patches: int = 36,
    multi_scale: bool = True,
    defect_confidence_threshold: float = 0.55,
    clean_margin: float = 0.10,
) -> TechnicalQualityReport:
    """Analyze artwork quality, reporting defects that meet calibrated confidence and margin cutoffs."""
    if not 0.0 <= defect_confidence_threshold <= 1.0:
        raise ValueError("defect_confidence_threshold must be between 0.0 and 1.0")
    if not clean_margin >= 0.0:
        raise ValueError("clean_margin must be non-negative")

    rgb = _load_rgb_array(image_or_path)
    h, w, _ = rgb.shape
    cv_metrics = compute_cv_metrics(rgb)

    if h < patch_size or w < patch_size:
        resized = cv2.resize(rgb, (max(w, patch_size), max(h, patch_size)), interpolation=cv2.INTER_AREA)
        coords = [(0, 0)]
        src_for_patches = resized
    else:
        coords = _select_patch_coords(rgb, patch_size=patch_size, max_patches=max_patches)
        src_for_patches = rgb

    patches = _extract_patches_nchw(src_for_patches, coords, patch_size)

    preds, raw_scores, cal_probs = classifier.predict_batch(patches)
    classes = classifier.classes
    has_clean = "clean" in classes
    clean_idx = classes.index("clean") if has_clean else 0
    native_clean_prob = float(np.mean(cal_probs[:, clean_idx]))

    ms_clean: float | None = None
    mean_clean_prob = native_clean_prob
    if multi_scale and min(h, w) >= 160:
        half_rgb = cv2.resize(rgb, (max(patch_size, w // 2), max(patch_size, h // 2)), interpolation=cv2.INTER_AREA)
        c_coords = _select_patch_coords(half_rgb, patch_size=patch_size, max_patches=6)
        c_patches = _extract_patches_nchw(half_rgb, c_coords, patch_size)
        _, _, c_cal = classifier.predict_batch(c_patches)
        ms_clean = float(np.mean(c_cal[:, clean_idx]))
        mean_clean_prob = float(0.84 * native_clean_prob + 0.16 * ms_clean)

    patch_reports: list[PatchReport] = []
    by_defect: dict[str, list[PatchReport]] = {}
    for i, (y, x) in enumerate(coords):
        cls_idx = int(preds[i])
        if has_clean and cls_idx != clean_idx:
            defect_prob = float(cal_probs[i, cls_idx])
            clean_prob = float(cal_probs[i, clean_idx])
            if not (
                defect_prob >= defect_confidence_threshold
                and defect_prob - clean_prob >= clean_margin
            ):
                cls_idx = clean_idx

        cls_name = classes[cls_idx]
        pr = PatchReport(
            region=[int(x), int(y), patch_size, patch_size],
            predicted_class=cls_name,
            model_score=round(float(raw_scores[i, cls_idx]), 4),
            calibrated_prob=round(float(cal_probs[i, cls_idx]), 4),
            class_probs={c: round(float(cal_probs[i, j]), 4) for j, c in enumerate(classes)},
        )
        patch_reports.append(pr)
        if cls_name != "clean":
            by_defect.setdefault(cls_name, []).append(pr)

    mean_clean_prob = float(mean_clean_prob)
    n_total = len(patch_reports)
    defects: list[DefectPrediction] = []
    rec_ops: list[dict[str, Any]] = []

    for defect_name, items in sorted(by_defect.items(), key=lambda kv: len(kv[1]), reverse=True):
        ratio = len(items) / max(1, n_total)
        mean_p = float(np.mean([p.calibrated_prob for p in items]))
        max_s = float(np.max([p.model_score for p in items]))
        if ratio >= 0.5 or mean_p >= 0.80:
            sev = "high"
        elif ratio >= 0.25 or mean_p >= 0.60:
            sev = "moderate"
        else:
            sev = "low"
        op_name, op_params = _DEFECT_TO_CORRECTION.get(defect_name, ("none", {}))
        defects.append(
            DefectPrediction(
                defect_type=defect_name,
                patch_count=len(items),
                affected_ratio=round(ratio, 3),
                max_model_score=round(max_s, 4),
                mean_calibrated_prob=round(mean_p, 4),
                severity=sev,
                affected_regions=[p.region for p in items[:6]],
                recommended_operation=op_name,
            )
        )
        if ratio >= 0.15 and op_name != "none":
            rec_ops.append(
                {
                    "trigger": f"cnn:{defect_name}",
                    "operation": op_name,
                    "suggested_params": op_params,
                    "severity": sev,
                }
            )

    rec_ops.extend(_build_cv_recommendations(cv_metrics))

    return TechnicalQualityReport(
        image_size=[w, h],
        patch_size=patch_size,
        patches_analyzed=n_total,
        clean_score=round(mean_clean_prob, 4),
        cnn_quality_score=round(mean_clean_prob, 4),
        cv_metrics=cv_metrics,
        defects=defects,
        patch_reports=patch_reports,
        recommended_operations=rec_ops,
        multi_scale_clean_score=round(ms_clean, 4) if ms_clean is not None else None,
    )


_DEFECT_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "blur": (255, 145, 0),
    "noise": (235, 55, 55),
    "jpeg_artifacts": (215, 60, 215),
    "pixelated": (245, 215, 40),
}


def render_defect_heatmap(
    base_png_bytes: bytes,
    report: TechnicalQualityReport,
    *,
    alpha: float = 0.42,
) -> bytes:
    """Render a localized CNN defect heatmap overlay onto a preview PNG."""
    with Image.open(io.BytesIO(base_png_bytes)) as im:
        base_rgb = np.asarray(im.convert("RGB"), dtype=np.float32)

    ph, pw, _ = base_rgb.shape
    src_w = max(1, report.image_size[0])
    src_h = max(1, report.image_size[1])
    sx = pw / float(src_w)
    sy = ph / float(src_h)

    mask_acc = np.zeros((ph, pw), dtype=np.float32)
    col_acc = np.zeros((ph, pw, 3), dtype=np.float32)
    borders: list[tuple[int, int, int, int, tuple[int, int, int]]] = []

    for pr in report.patch_reports:
        if pr.predicted_class == "clean":
            continue
        col = _DEFECT_COLORS_RGB.get(pr.predicted_class, (255, 90, 90))
        rx, ry, rw, rh = pr.region
        x0 = max(0, int(round(rx * sx)))
        y0 = max(0, int(round(ry * sy)))
        x1 = min(pw, max(x0 + 4, int(round((rx + rw) * sx))))
        y1 = min(ph, max(y0 + 4, int(round((ry + rh) * sy))))
        weight = float(np.clip(pr.calibrated_prob * alpha, 0.15, 0.65))
        mask_acc[y0:y1, x0:x1] = np.maximum(mask_acc[y0:y1, x0:x1], weight)
        col_acc[y0:y1, x0:x1] = col
        # Pillow includes the right and bottom endpoints when drawing rectangles.
        borders.append((x0, y0, min(pw - 1, x1), min(ph - 1, y1), col))

    blended = base_rgb * (1.0 - mask_acc[:, :, None]) + col_acc * mask_acc[:, :, None]
    out_img = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")

    # Draw crisp borders around defect patches
    from PIL import ImageDraw
    draw = ImageDraw.Draw(out_img)
    for x0, y0, x1, y1, col in borders:
        draw.rectangle([x0, y0, x1, y1], outline=col, width=2)

    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return buf.getvalue()
