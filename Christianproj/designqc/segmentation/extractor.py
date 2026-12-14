"""Conventional computer-vision layer extraction (no generative AI or external segmentation models)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.importers import ArtworkDocument, LayerRecord, ProcessingMode, import_artwork


@dataclass
class SegmentationSafetyReport:
    """Safety and quality assessment for extracted masks and background recovery."""

    method: str  # "alpha_cc" | "flat_bg_contour"
    border_std: float
    mask_coverage: float
    boundary_contrast: float
    reposition_safe: bool
    background_recoverable: bool
    rejection_reason: str | None = None
    experimental_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractedLayer:
    """Single isolated foreground graphic element with preserved RGBA pixels."""

    object_id: int
    name: str
    bounds: list[int]  # [x, y, width, height] in source canvas pixels
    area_px: int
    boundary_score: float
    role: str = "decorative"  # "subject" | "decorative" | "text" | "locked"
    approved: bool = True
    layer_png_path: Path | None = None
    mask: np.ndarray | None = field(default=None, repr=False)
    rgba_crop: np.ndarray | None = field(default=None, repr=False)


@dataclass
class ExtractionResult:
    """Complete result of experimental layer extraction."""

    source_path: Path
    width: int
    height: int
    has_source_transparency: bool
    safety: SegmentationSafetyReport
    objects: list[ExtractedLayer] = field(default_factory=list)
    background_png_path: Path | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path),
            "size": [self.width, self.height],
            "has_source_transparency": self.has_source_transparency,
            "safety": self.safety.to_dict(),
            "objects": [
                {
                    "object_id": o.object_id,
                    "name": o.name,
                    "bounds": o.bounds,
                    "area_px": o.area_px,
                    "boundary_score": round(o.boundary_score, 3),
                    "role": o.role,
                    "approved": o.approved,
                    "layer_png_path": str(o.layer_png_path) if o.layer_png_path else None,
                }
                for o in self.objects
            ],
            "background_png_path": str(self.background_png_path) if self.background_png_path else None,
        }


def _compute_boundary_contrast(gray: np.ndarray, mask_u8: np.ndarray) -> float:
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(grad_x * grad_x + grad_y * grad_y)
    kernel = np.ones((3, 3), np.uint8)
    edge_band = cv2.dilate(mask_u8, kernel, iterations=1) - cv2.erode(mask_u8, kernel, iterations=1)
    pts = mag[edge_band > 0]
    return float(np.mean(pts)) if len(pts) > 0 else 0.0


def _reconstruct_background_adaptive(
    rgb: np.ndarray, combined_mask_u8: np.ndarray, border_std: float, *, allow_complex: bool = False
) -> tuple[np.ndarray, bool]:
    """Reconstruct exposed background cleanly on flat/gradient scenes or via NS inpainting on complex scenes."""
    dilated = cv2.dilate(combined_mask_u8, np.ones((5, 5), np.uint8), iterations=1)
    if border_std <= 6.0:
        border_px = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
        med = np.median(border_px, axis=0).astype(np.uint8)
        bg = rgb.copy()
        bg[dilated > 0] = med
        return bg, True

    if border_std <= 26.0:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, dilated, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB), True

    if allow_complex:
        # Complex/textured background: wider Navier-Stokes fluid inpainting + feathered local median stabilization
        wider = cv2.dilate(dilated, np.ones((5, 5), np.uint8), iterations=1)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, wider, inpaintRadius=9, flags=cv2.INPAINT_NS)
        return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB), False

    return rgb.copy(), False


def _reconstruct_simple_background(
    rgb: np.ndarray, combined_mask_u8: np.ndarray, border_std: float
) -> tuple[np.ndarray, bool]:
    return _reconstruct_background_adaptive(rgb, combined_mask_u8, border_std, allow_complex=False)


def extract_layers(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    min_area_ratio: float = 0.004,
    max_objects: int = 8,
    allow_complex_background: bool = True,
) -> ExtractionResult:
    """Extract separated graphic layers from transparent PNG, flat, or textured/complex artwork."""
    src = Path(source_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(src) as im_raw:
        im_t = ImageOps.exif_transpose(im_raw)
        has_alpha_band = "A" in im_t.getbands() or (im_t.mode == "P" and "transparency" in im_t.info)
        rgba = np.asarray(im_t.convert("RGBA"), dtype=np.uint8)

    h, w, _ = rgba.shape
    total_px = max(1, h * w)
    min_area = max(36, int(round(total_px * min_area_ratio)))
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    meaningful_alpha = has_alpha_band and int(np.min(alpha)) < 245 and int(np.max(alpha)) > 20

    objects: list[ExtractedLayer] = []

    if meaningful_alpha:
        # Mode C1: Transparency-aware connected-component extraction (preserves original alpha)
        fg_bin = (alpha >= 16).astype(np.uint8) * 255
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
        comps = []
        for lbl in range(1, n_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area >= min_area:
                comps.append((area, lbl))
        comps.sort(reverse=True)
        comps = comps[:max_objects]

        for idx, (area, lbl) in enumerate(comps, start=1):
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            comp_mask = (labels[y : y + bh, x : x + bw] == lbl).astype(np.uint8) * 255
            crop = rgba[y : y + bh, x : x + bw].copy()
            crop[:, :, 3] = np.where(comp_mask > 0, crop[:, :, 3], 0)

            b_contrast = _compute_boundary_contrast(gray[y : y + bh, x : x + bw], comp_mask)
            role = "subject" if idx == 1 else "decorative"
            layer_path = out_dir / f"extracted_{idx}_{role}.png"
            Image.fromarray(crop, mode="RGBA").save(layer_path)
            objects.append(
                ExtractedLayer(
                    object_id=idx,
                    name=f"Extracted {role.title()} {idx}",
                    bounds=[x, y, bw, bh],
                    area_px=area,
                    boundary_score=b_contrast,
                    role=role,
                    approved=True,
                    layer_png_path=layer_path,
                    mask=(labels == lbl).astype(np.uint8) * 255,
                    rgba_crop=crop,
                )
            )

        coverage = sum(o.area_px for o in objects) / total_px
        reposition_safe = len(objects) >= 1 and coverage <= 0.85
        safety = SegmentationSafetyReport(
            method="alpha_cc",
            border_std=0.0,
            mask_coverage=round(coverage, 4),
            boundary_contrast=round(float(np.mean([o.boundary_score for o in objects])) if objects else 0.0, 2),
            reposition_safe=reposition_safe,
            background_recoverable=True,
            rejection_reason=None if reposition_safe else "No separated foreground alpha objects found.",
        )
        return ExtractionResult(
            source_path=src,
            width=w,
            height=h,
            has_source_transparency=True,
            safety=safety,
            objects=objects,
            background_png_path=None,
        )

    # Mode C2: Simple flat/low-variance background contour & color-distance segmentation
    border_px = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
    border_std = float(np.mean(np.std(border_px, axis=0)))
    border_med = np.median(border_px, axis=0)

    if border_std > 28.0:
        if not allow_complex_background:
            safety = SegmentationSafetyReport(
                method="flat_bg_contour",
                border_std=round(border_std, 2),
                mask_coverage=0.0,
                boundary_contrast=0.0,
                reposition_safe=False,
                background_recoverable=False,
                rejection_reason=(
                    f"Complex/textured background (border_std={border_std:.1f} > 28.0); "
                    "complex background extraction disabled."
                ),
            )
            return ExtractionResult(
                source_path=src, width=w, height=h, has_source_transparency=False, safety=safety, objects=[], background_png_path=None
            )

        # Reject pure unstructured white noise (e.g., random pixel static) while allowing textured artwork/photos
        from designqc.analysis.metrics import _estimate_noise_immerkaer
        from designqc.effects.localized import compute_region_masks

        noise_sigma = _estimate_noise_immerkaer(gray.astype(np.float32))
        if noise_sigma > 36.0:
            safety = SegmentationSafetyReport(
                method="saliency_grabcut_complex",
                border_std=round(border_std, 2),
                mask_coverage=0.0,
                boundary_contrast=0.0,
                reposition_safe=False,
                background_recoverable=False,
                rejection_reason=f"Unstructured high-frequency noise image (sigma={noise_sigma:.1f}); no coherent subject found.",
            )
            return ExtractionResult(
                source_path=src, width=w, height=h, has_source_transparency=False, safety=safety, objects=[], background_png_path=None
            )

        # Multi-stage saliency + GrabCut extraction for complex/textured backgrounds
        fg_sal = compute_region_masks(rgb)["foreground"]
        gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[fg_sal >= 0.44] = cv2.GC_PR_FGD
        gc_mask[fg_sal >= 0.72] = cv2.GC_FGD
        m_y, m_x = max(2, h // 16), max(2, w // 16)
        gc_mask[:m_y, :] = np.where(fg_sal[:m_y, :] < 0.35, cv2.GC_BGD, gc_mask[:m_y, :])
        gc_mask[-m_y:, :] = np.where(fg_sal[-m_y:, :] < 0.35, cv2.GC_BGD, gc_mask[-m_y:, :])
        gc_mask[:, :m_x] = np.where(fg_sal[:, :m_x] < 0.35, cv2.GC_BGD, gc_mask[:, :m_x])
        gc_mask[:, -m_x:] = np.where(fg_sal[:, -m_x:] < 0.35, cv2.GC_BGD, gc_mask[:, -m_x:])

        if np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) and np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)):
            bg_m = np.zeros((1, 65), dtype=np.float64)
            fg_m = np.zeros((1, 65), dtype=np.float64)
            cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gc_mask, None, bg_m, fg_m, 4, cv2.GC_INIT_WITH_MASK)
            fg_clean = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        else:
            fg_clean = (fg_sal >= 0.55).astype(np.uint8) * 255

        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_clean)
        comp_indices = sorted(
            [l for l in range(1, num_labels) if stats[l, cv2.CC_STAT_AREA] >= max(min_area, int(0.012 * total_px))],
            key=lambda l: stats[l, cv2.CC_STAT_AREA],
            reverse=True,
        )[:max_objects]

        objects: list[ExtractedLayer] = []
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        for idx, lbl in enumerate(comp_indices, start=1):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            comp_mask = (labels[y : y + bh, x : x + bw] == lbl).astype(np.uint8) * 255
            combined_mask[labels == lbl] = 255
            crop_rgba = np.dstack([rgb[y : y + bh, x : x + bw], comp_mask])
            b_contrast = _compute_boundary_contrast(gray[y : y + bh, x : x + bw], comp_mask)
            role = "subject" if idx == 1 else "decorative"
            layer_path = out_dir / f"extracted_{idx}_{role}.png"
            Image.fromarray(crop_rgba, mode="RGBA").save(layer_path)
            objects.append(
                ExtractedLayer(
                    object_id=idx,
                    name=f"Extracted {role.title()} {idx}",
                    bounds=[x, y, bw, bh],
                    area_px=area,
                    boundary_score=b_contrast,
                    role=role,
                    approved=True,
                    layer_png_path=layer_path,
                    mask=(labels == lbl).astype(np.uint8) * 255,
                    rgba_crop=crop_rgba,
                )
            )

        coverage = float(np.mean(combined_mask > 0))
        mean_b_c = float(np.mean([o.boundary_score for o in objects])) if objects else 0.0
        bg_rgb, _bg_ok = _reconstruct_background_adaptive(rgb, combined_mask, border_std, allow_complex=True)
        bg_path = out_dir / "reconstructed_bg.png"
        Image.fromarray(bg_rgb, mode="RGB").save(bg_path)

        reposition_safe = len(objects) >= 1 and 0.01 <= coverage <= 0.85
        warn = (
            f"Complex background (border_std={border_std:.1f}) reconstructed with local CV Navier-Stokes inpainting; "
            "minor fill artifacts may appear if objects move far."
            if reposition_safe
            else "No coherent foreground layer detected on complex background."
        )
        safety = SegmentationSafetyReport(
            method="saliency_grabcut_complex",
            border_std=round(border_std, 2),
            mask_coverage=round(coverage, 4),
            boundary_contrast=round(mean_b_c, 2),
            reposition_safe=reposition_safe,
            background_recoverable=False,
            rejection_reason=None if reposition_safe else warn,
            experimental_warning=warn if reposition_safe else None,
        )
        return ExtractionResult(
            source_path=src,
            width=w,
            height=h,
            has_source_transparency=False,
            safety=safety,
            objects=objects,
            background_png_path=bg_path,
        )

    # Color distance from estimated background + conservative morphological cleanup
    dist = np.linalg.norm(rgb.astype(np.float32) - border_med[None, None, :], axis=2)
    thresh_val = max(18.0, min(55.0, 2.5 * border_std + 16.0))
    fg_raw = (dist >= thresh_val).astype(np.uint8) * 255
    fg_clean = cv2.morphologyEx(fg_raw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_clean, connectivity=8)
    comps = []
    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_area:
            comps.append((area, lbl))
    comps.sort(reverse=True)
    comps = comps[:max_objects]

    combined_mask = np.zeros((h, w), dtype=np.uint8)
    for idx, (area, lbl) in enumerate(comps, start=1):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        comp_full = (labels == lbl).astype(np.uint8) * 255
        combined_mask = np.maximum(combined_mask, comp_full)

        comp_crop = comp_full[y : y + bh, x : x + bw]
        crop_rgba = np.zeros((bh, bw, 4), dtype=np.uint8)
        crop_rgba[:, :, :3] = rgb[y : y + bh, x : x + bw]
        crop_rgba[:, :, 3] = comp_crop

        b_contrast = _compute_boundary_contrast(gray[y : y + bh, x : x + bw], comp_crop)
        role = "subject" if idx == 1 else "decorative"
        layer_path = out_dir / f"extracted_{idx}_{role}.png"
        Image.fromarray(crop_rgba, mode="RGBA").save(layer_path)
        objects.append(
            ExtractedLayer(
                object_id=idx,
                name=f"Extracted {role.title()} {idx}",
                bounds=[x, y, bw, bh],
                area_px=area,
                boundary_score=b_contrast,
                role=role,
                approved=True,
                layer_png_path=layer_path,
                mask=comp_full,
                rgba_crop=crop_rgba,
            )
        )

    coverage = float(np.mean(combined_mask > 0))
    mean_b_contrast = float(np.mean([o.boundary_score for o in objects])) if objects else 0.0

    bg_rgb, bg_ok = _reconstruct_simple_background(rgb, combined_mask, border_std)
    bg_path = out_dir / "reconstructed_bg.png"
    Image.fromarray(bg_rgb, mode="RGB").save(bg_path)

    reposition_safe = (
        bg_ok
        and len(objects) >= 1
        and 0.01 <= coverage <= 0.75
        and mean_b_contrast >= 12.0
    )
    reason = None
    if not objects:
        reason = "No well-separated foreground objects detected."
    elif coverage > 0.75:
        reason = f"Foreground coverage too high ({coverage:.2f} > 0.75) for safe background recovery."
    elif mean_b_contrast < 12.0:
        reason = f"Weak object boundary contrast ({mean_b_contrast:.1f} < 12.0); mask unreliable for repositioning."

    safety = SegmentationSafetyReport(
        method="flat_bg_contour",
        border_std=round(border_std, 2),
        mask_coverage=round(coverage, 4),
        boundary_contrast=round(mean_b_contrast, 2),
        reposition_safe=reposition_safe,
        background_recoverable=bg_ok,
        rejection_reason=reason,
    )
    return ExtractionResult(
        source_path=src,
        width=w,
        height=h,
        has_source_transparency=False,
        safety=safety,
        objects=objects,
        background_png_path=bg_path,
    )


def build_extracted_photocraft_doc(
    client: PhotoCraftClient,
    extraction: ExtractionResult,
    out_doc_path: str | Path,
) -> tuple[ArtworkDocument, dict[int, str]]:
    """Assemble approved extracted RGBA layers into an editable PhotoCraft (.pcraft or .psd) document."""
    approved = [o for o in extraction.objects if o.approved and o.layer_png_path is not None]
    if not approved:
        raise ValueError("No approved extracted objects to assemble.")

    if extraction.background_png_path is not None and not extraction.has_source_transparency:
        client.open_document(extraction.background_png_path)
        init_empty_id = None
    else:
        client.new_document(
            extraction.width,
            extraction.height,
            name=f"{extraction.source_path.stem}_extracted",
            background="transparent",
        )
        init_layers = client.list_layers()
        init_empty_id = int(init_layers[0]["id"]) if init_layers else None

    role_map: dict[int, str] = {}
    # Place secondary/decorative layers underneath subject or in bottom-to-top order
    for obj in reversed(approved):
        x, y, bw, bh = obj.bounds
        cx = x + bw * 0.5
        cy = y + bh * 0.5
        placed = client.import_transparent_layer(
            obj.layer_png_path,
            scale=100.0,
            fit=False,
            center=[cx, cy],
        )
        lid = int(placed["layer"])
        client.set_layer_properties(lid, name=obj.name)
        role_map[lid] = obj.role

    if init_empty_id is not None:
        client.execute("layer.delete", {"layer": init_empty_id})

    target = Path(out_doc_path).resolve()
    client.save_document(target)
    client.close_document()

    doc = import_artwork(client, target)
    # Re-map role_map onto reopened document layer IDs by name
    reopened_roles: dict[int, str] = {}
    name_to_role = {o.name: o.role for o in approved}
    for layer in doc.iter_layers():
        if layer.name in name_to_role:
            reopened_roles[layer.id] = name_to_role[layer.name]
        elif layer.is_background or layer.name == "reconstructed_bg":
            reopened_roles[layer.id] = "background"
    return doc, reopened_roles


def extract_with_foreground_box(
    source_path: str | Path,
    out_dir: str | Path,
    fg_box: tuple[int, int, int, int],
    *,
    iters: int = 4,
) -> ExtractionResult:
    """User-assisted Mode C GrabCut extraction using an explicit foreground bounding box."""
    src = Path(source_path).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]

    bx, by, bw, bh = fg_box
    x0 = max(1, min(w - 4, int(bx)))
    y0 = max(1, min(h - 4, int(by)))
    rw = max(4, min(w - x0 - 1, int(bw)))
    rh = max(4, min(h - y0 - 1, int(bh)))

    gc_mask = np.zeros((h, w), dtype=np.uint8)
    bg_model = np.zeros((1, 65), dtype=np.float64)
    fg_model = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gc_mask, (x0, y0, rw, rh), bg_model, fg_model, iters, cv2.GC_INIT_WITH_RECT)
    fg_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b_contrast = _compute_boundary_contrast(gray, fg_bin)
    border_vals = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    border_std = float(np.std(border_vals))
    coverage = float(np.mean(fg_bin > 0))

    ys, xs = np.where(fg_bin > 0)
    objects: list[ExtractedLayer] = []
    if len(xs) > 0:
        cx0, cx1 = int(xs.min()), int(xs.max()) + 1
        cy0, cy1 = int(ys.min()), int(ys.max()) + 1
        crop_rgba = np.dstack([rgb[cy0:cy1, cx0:cx1], fg_bin[cy0:cy1, cx0:cx1]])
        layer_path = out / "assisted_subject.png"
        Image.fromarray(crop_rgba, mode="RGBA").save(layer_path)
        objects.append(
            ExtractedLayer(
                object_id=1,
                name="assisted_subject",
                bounds=[cx0, cy0, cx1 - cx0, cy1 - cy0],
                area_px=int(np.sum(fg_bin > 0)),
                boundary_score=round(b_contrast, 3),
                role="subject",
                approved=True,
                layer_png_path=layer_path,
                mask=fg_bin,
                rgba_crop=crop_rgba,
            )
        )

    bg_rgb, bg_ok = _reconstruct_background_adaptive(rgb, fg_bin, border_std, allow_complex=True)
    bg_path = out / "reconstructed_bg.png"
    Image.fromarray(bg_rgb, mode="RGB").save(bg_path)

    reposition_safe = len(objects) == 1 and 0.01 <= coverage <= 0.85
    reason = None if reposition_safe else "Assisted mask empty or covers too much of the canvas."
    warn = (
        f"Complex background (border_std={border_std:.1f}) filled via CV Navier-Stokes inpainting."
        if (reposition_safe and not bg_ok)
        else None
    )
    safety = SegmentationSafetyReport(
        method="assisted_grabcut",
        border_std=round(border_std, 2),
        mask_coverage=round(coverage, 4),
        boundary_contrast=round(b_contrast, 2),
        reposition_safe=reposition_safe,
        background_recoverable=bg_ok,
        rejection_reason=reason,
        experimental_warning=warn,
    )
    return ExtractionResult(
        source_path=src,
        width=w,
        height=h,
        has_source_transparency=False,
        safety=safety,
        objects=objects,
        background_png_path=bg_path,
    )
