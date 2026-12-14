"""Milestone 6 tests: experimental layer extraction, PhotoCraft assembly, and safety rejection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.importers import ProcessingMode
from designqc.optimization import refine_artwork
from designqc.segmentation import build_extracted_photocraft_doc, extract_layers


def test_transparent_png_layer_extraction_and_reposition(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    ext_dir = tmp_path / "extracted"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    # Off-center separated objects in a transparent RGBA PNG
    rgba = Image.new("RGBA", (400, 300), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    draw.rounded_rectangle([25, 30, 185, 190], radius=16, fill=(50, 120, 230, 255))
    draw.ellipse([230, 140, 310, 220], fill=(240, 160, 40, 210))
    src_png = src_dir / "two_elements.png"
    rgba.save(src_png)

    res = extract_layers(src_png, ext_dir)
    assert res.has_source_transparency is True
    assert res.safety.method == "alpha_cc"
    assert res.safety.reposition_safe is True
    assert len(res.objects) == 2

    # Check preserved alpha on extracted crop
    crop_im = Image.open(res.objects[1].layer_png_path)
    assert crop_im.mode == "RGBA"
    assert crop_im.getpixel((0, 0))[3] == 0

    layered_pcraft = out_dir / "assembled.pcraft"
    final_png = out_dir / "refined_extracted.png"
    with PhotoCraftClient([src_dir, ext_dir, out_dir], out_dir) as pc:
        doc, roles = build_extracted_photocraft_doc(pc, res, layered_pcraft)
        assert doc.processing_mode == ProcessingMode.LAYERED
        assert len(doc.layers) == 2
        pc.close_document()

        ref = refine_artwork(
            pc,
            layered_pcraft,
            final_png,
            style_profile="clean_professional",
            budget="fast",
            layer_roles=roles,
        )
    assert ref.initial_composition is not None and ref.final_composition is not None
    assert final_png.is_file()


def test_flat_bg_extraction_and_background_reconstruction(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    ext_dir = tmp_path / "extracted"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    poster = Image.new("RGB", (360, 280), (240, 240, 244))
    draw = ImageDraw.Draw(poster)
    draw.rectangle([30, 40, 160, 170], fill=(30, 90, 200))
    draw.ellipse([210, 110, 310, 210], fill=(210, 80, 60))
    src_png = src_dir / "flat_poster.png"
    poster.save(src_png)

    res = extract_layers(src_png, ext_dir)
    assert res.safety.method == "flat_bg_contour"
    assert res.safety.reposition_safe is True
    assert res.safety.background_recoverable is True
    assert len(res.objects) == 2
    assert res.background_png_path is not None and res.background_png_path.is_file()

    layered_psd = out_dir / "flat_to_layered.psd"
    with PhotoCraftClient([src_dir, ext_dir, out_dir], out_dir) as pc:
        doc, _roles = build_extracted_photocraft_doc(pc, res, layered_psd)
        assert doc.processing_mode == ProcessingMode.LAYERED
        assert len(doc.layers) == 3  # bg + 2 extracted layers
        pc.close_document()


def test_complex_background_safely_rejected(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    ext_dir = tmp_path / "extracted"
    src_dir.mkdir()

    rng = np.random.default_rng(123)
    complex_img = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    src_png = src_dir / "complex.png"
    Image.fromarray(complex_img).save(src_png)

    res = extract_layers(src_png, ext_dir)
    assert res.safety.reposition_safe is False
    assert res.safety.background_recoverable is False
    assert res.safety.rejection_reason is not None
