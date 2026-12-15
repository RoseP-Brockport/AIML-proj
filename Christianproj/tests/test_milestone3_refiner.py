"""Milestone 3 end-to-end regression tests for CNN-guided artwork refinement."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from designqc.adapters.photocraft import PhotoCraftClient, file_sha256
from designqc.classifier import DefectClassifierModel
from designqc.classifier.dataset import _generate_source_artwork
from designqc.importers import ProcessingMode, import_artwork
from designqc.optimization import evaluate_candidate, refine_artwork

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = REPO_ROOT / "models" / "defect_cnn_v1.npz"


def test_blurry_dull_png_refinement_improves_quality(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    clean = _generate_source_artwork(510, size=640)
    degraded = clean.filter(ImageFilter.GaussianBlur(radius=1.8))
    degraded = ImageEnhance.Contrast(degraded).enhance(0.65)
    src_png = src_dir / "blurry_poster.png"
    degraded.save(src_png)
    orig_hash = file_sha256(src_png)

    out_png = out_dir / "refined_poster.png"
    out_pcraft = out_dir / "refined_poster.pcraft"
    manifest_json = out_dir / "manifest.json"

    with PhotoCraftClient([src_dir], out_dir) as pc:
        res = refine_artwork(
            pc,
            src_png,
            out_png,
            editable_out_path=out_pcraft,
            manifest_out_path=manifest_json,
            budget="balanced",
            strength=0.75,
        )

    assert res.source_intact
    assert file_sha256(src_png) == orig_hash
    assert res.processing_mode == "flat"
    assert res.output_path.is_file()
    assert res.editable_path is not None and res.editable_path.is_file()
    assert res.manifest_path is not None and res.manifest_path.is_file()
    assert not res.kept_original
    assert res.selected_evaluation.total_score > res.all_evaluations[0].total_score
    assert res.final_qa.cv_metrics.laplacian_sharpness > res.initial_qa.cv_metrics.laplacian_sharpness
    assert res.final_qa.cv_metrics.contrast_rms > res.initial_qa.cv_metrics.contrast_rms


def test_clean_artwork_respects_preservation(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    clean = _generate_source_artwork(520, size=384)
    src_png = src_dir / "clean_poster.png"
    clean.save(src_png)

    with PhotoCraftClient([src_dir], out_dir) as pc:
        res = refine_artwork(pc, src_png, out_dir / "out.png", budget="fast", strength=0.5)

    assert res.source_intact
    assert res.selected_evaluation.P >= 0.70
    # v4_realworld raises the untouched clean baseline (~0.85 vs ~0.67 in v2);
    # ensure the polished output remains clearly clean (>= 0.70) without large drops.
    assert res.final_qa.clean_score >= max(0.70, res.initial_qa.clean_score - 0.10)


def test_jpeg_workflow_refinement(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    clean = _generate_source_artwork(530, size=512)
    dull = ImageEnhance.Brightness(ImageEnhance.Contrast(clean).enhance(0.7)).enhance(0.75)
    src_jpg = src_dir / "photo.jpg"
    dull.save(src_jpg, quality=85)

    with PhotoCraftClient([src_dir], out_dir) as pc:
        res = refine_artwork(pc, src_jpg, out_dir / "photo_refined.jpg", budget="fast")

    assert res.source_intact
    assert res.output_path.is_file()
    assert res.final_qa.cv_metrics.contrast_rms >= res.initial_qa.cv_metrics.contrast_rms


def test_layered_psd_refinement_preserves_layers(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    bg_img = _generate_source_artwork(540, size=512).filter(ImageFilter.GaussianBlur(radius=1.6))
    bg_png = src_dir / "bg.png"
    bg_img.save(bg_png)

    badge = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    ImageDraw.Draw(badge).ellipse([20, 20, 180, 180], fill=(230, 160, 40, 240))
    badge_png = src_dir / "badge.png"
    badge.save(badge_png)

    src_psd = src_dir / "layered_design.psd"
    with PhotoCraftClient([src_dir], src_dir) as pc:
        pc.open_document(bg_png)
        pc.import_transparent_layer(badge_png)
        pc.save_document(src_psd)
        pc.close_document()

    out_psd = out_dir / "layered_refined.psd"
    with PhotoCraftClient([src_dir], out_dir) as pc:
        res = refine_artwork(pc, src_psd, out_psd, budget="fast")

    assert res.source_intact
    assert res.processing_mode == "layered"
    assert out_psd.is_file()

    with PhotoCraftClient([out_dir], out_dir / "check") as pc2:
        reopened = import_artwork(pc2, out_psd, work_dir=out_dir / "check" / "staged")
        assert reopened.processing_mode == ProcessingMode.LAYERED
        assert len(reopened.layers) >= 2


def test_evaluator_rejects_excessive_degradation() -> None:
    clf = DefectClassifierModel.load(CKPT_PATH, backend="im2col")
    clean = np.asarray(_generate_source_artwork(550, size=256), dtype=np.uint8)
    from designqc.classifier import analyze_artwork_quality

    orig_qa = analyze_artwork_quality(clean, clf, max_patches=24)
    inverted = (255 - clean).astype(np.uint8)
    ev = evaluate_candidate(
        "bad",
        "Extreme Inversion",
        False,
        inverted,
        clean,
        orig_qa,
        clf,
        num_operations=2,
    )
    assert ev.rejected
    assert ev.rejection_reason is not None
