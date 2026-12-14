"""Milestone 1 regression tests: PhotoCraft adapter & universal import/export."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from designqc.adapters.photocraft import (
    PhotoCraftClient,
    PhotoCraftPathError,
    file_sha256,
)
from designqc.importers import (
    ProcessingMode,
    export_artwork,
    import_artwork,
)


def _make_flat_png(path: Path) -> Path:
    img = Image.new("RGB", (320, 240), (30, 40, 60))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 180, 180], fill=(220, 100, 60))
    draw.ellipse([130, 70, 280, 210], fill=(70, 180, 210))
    img.save(path)
    return path


def _make_transparent_png(path: Path) -> Path:
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([48, 48, 208, 208], fill=(240, 180, 40, 230))
    img.save(path)
    return path


def _make_exif_jpg(path: Path) -> Path:
    img = Image.new("RGB", (120, 60), (40, 120, 200))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 50, 50], fill=(240, 200, 50))
    exif = img.getexif()
    exif[274] = 6  # Rotate 90 CW -> displayed as 60x120
    img.save(path, exif=exif, quality=92)
    return path


def test_path_root_enforcement(tmp_path: Path) -> None:
    read_dir = tmp_path / "inputs"
    write_dir = tmp_path / "outputs"
    outside = tmp_path / "outside.png"
    _make_flat_png(outside)

    with PhotoCraftClient([read_dir], write_dir) as pc:
        with pytest.raises(PhotoCraftPathError):
            pc.open_document(outside)
        with pytest.raises(PhotoCraftPathError):
            pc.save_document(outside)


def test_flat_png_import_correct_preview_and_export(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    src_png = _make_flat_png(src_dir / "poster.png")
    orig_hash = file_sha256(src_png)

    with PhotoCraftClient([src_dir], work_dir) as pc:
        doc = import_artwork(pc, src_png, work_dir=work_dir / "staged")
        assert doc.processing_mode == ProcessingMode.FLAT
        assert (doc.width, doc.height) == (320, 240)
        assert not doc.has_transparency

        before_bytes = pc.render_preview(max_side=256)
        assert isinstance(before_bytes, bytes) and len(before_bytes) > 100

        pc.apply_adjustment(
            "brightnessContrast", {"brightness": 15, "contrast": 10}, as_layer=True
        )
        pc.apply_effect(
            "unsharpMask",
            {"amount": 40, "radius": 1.0, "threshold": 2},
            layer_id=doc.layers[0].id,
        )

        after_bytes = pc.render_preview(max_side=256)
        assert isinstance(after_bytes, bytes) and after_bytes != before_bytes
        with Image.open(io.BytesIO(after_bytes)) as preview_img:
            assert max(preview_img.size) == 256

        # Export PNG and editable .pcraft inside write_root
        out_png = work_dir / "poster_enhanced.png"
        out_pcraft = work_dir / "poster_enhanced.pcraft"
        res_png = export_artwork(pc, doc, out_png)
        res_pcraft = export_artwork(pc, doc, out_pcraft)

        assert res_png.output_path.is_file()
        assert res_pcraft.output_path.is_file()
        with pytest.raises(PhotoCraftPathError):
            export_artwork(pc, doc, src_png)

        manifest_path = pc.manifest.save(work_dir / "manifest.json")
        assert manifest_path.is_file()
        assert pc.manifest.verify_source_intact()

    assert file_sha256(src_png) == orig_hash
    # Verify non-destructive adjustment layer was saved in .pcraft
    with PhotoCraftClient([work_dir], out_dir) as pc2:
        reopened = import_artwork(pc2, out_pcraft, work_dir=out_dir / "reopen")
        assert reopened.processing_mode == ProcessingMode.LAYERED
        assert len(reopened.layers) >= 2


def test_transparent_png_preservation_and_jpeg_warning(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    work_dir = tmp_path / "work"
    src_dir.mkdir()
    src_png = _make_transparent_png(src_dir / "logo.png")

    with PhotoCraftClient([src_dir], work_dir) as pc:
        doc = import_artwork(pc, src_png, work_dir=work_dir / "staged")
        assert doc.has_transparency is True
        assert doc.processing_mode == ProcessingMode.FLAT

        pc.apply_adjustment("vibrance", {"vibrance": 20, "saturation": 5}, as_layer=False)

        out_png = work_dir / "logo_enhanced.png"
        export_artwork(pc, doc, out_png)
        with Image.open(out_png) as out_im:
            assert out_im.mode == "RGBA"
            assert out_im.getpixel((0, 0))[3] == 0

        out_jpg = work_dir / "logo_flat.jpg"
        with pytest.raises(ValueError, match="transparency"):
            export_artwork(pc, doc, out_jpg, allow_transparency_loss=False)

        jpg_res = export_artwork(pc, doc, out_jpg, allow_transparency_loss=True, quality=90)
        assert jpg_res.transparency_warning is not None
        assert jpg_res.output_path.is_file()


def test_exif_jpeg_orientation_and_quality_export(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    work_dir = tmp_path / "work"
    src_dir.mkdir()
    src_jpg = _make_exif_jpg(src_dir / "rotated.jpg")

    with PhotoCraftClient([src_dir], work_dir) as pc:
        doc = import_artwork(pc, src_jpg, work_dir=work_dir / "staged")
        assert doc.exif_orientation == 6
        assert (doc.width, doc.height) == (60, 120)
        assert doc.processing_mode == ProcessingMode.FLAT

        pc.apply_adjustment(
            "brightnessContrast", {"brightness": 10, "contrast": 5}, as_layer=False
        )
        out_jpg = work_dir / "rotated_out.jpg"
        export_artwork(pc, doc, out_jpg, quality=95)
        with Image.open(out_jpg) as im:
            assert im.size == (60, 120)


def test_layered_and_flattened_psd_mode_detection(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    work_dir = tmp_path / "work"
    src_dir.mkdir()
    asset_png = _make_transparent_png(src_dir / "badge.png")
    layered_psd = src_dir / "layered.psd"
    flat_psd = src_dir / "flattened.psd"

    # Build a real layered PSD and a real 1-layer flattened PSD
    with PhotoCraftClient([src_dir], src_dir) as pc:
        pc.new_document(400, 300, name="layered", background="white")
        placed = pc.import_transparent_layer(asset_png)
        placed_id = placed["layer"]
        pc.translate_layer(20, -10, layer_id=placed_id)
        pc.transform_layer(layer_id=placed_id, scale_x=80, scale_y=80, rotate=10)
        pc.apply_adjustment("brightnessContrast", {"brightness": 8, "contrast": 6}, as_layer=True)
        pc.save_document(layered_psd)
        pc.close_document()

        pc.new_document(400, 300, name="flattened", background="white")
        pc.save_document(flat_psd)
        pc.close_document()

    with PhotoCraftClient([src_dir], work_dir) as pc:
        doc_layered = import_artwork(pc, layered_psd, work_dir=work_dir / "s1")
        assert doc_layered.processing_mode == ProcessingMode.LAYERED
        assert len(doc_layered.layers) == 3

        doc_flat = import_artwork(pc, flat_psd, work_dir=work_dir / "s2")
        assert doc_flat.processing_mode == ProcessingMode.FLAT
        assert len(doc_flat.layers) == 1


def test_undo_redo_batch_and_cancel(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    work_dir = tmp_path / "work"
    src_dir.mkdir()
    src_png = _make_flat_png(src_dir / "undo_test.png")

    with PhotoCraftClient([src_dir], work_dir) as pc:
        doc = import_artwork(pc, src_png, work_dir=work_dir / "staged")
        before = pc.render_preview(max_side=128)
        pc.batch(
            [
                {
                    "command": "image.adjustments.brightnessContrast",
                    "params": {"brightness": 40, "contrast": 20},
                }
            ]
        )
        after = pc.render_preview(max_side=128)
        assert after != before
        pc.undo()
        assert pc.render_preview(max_side=128) == before
        pc.redo()
        assert pc.render_preview(max_side=128) == after

        pc.cancel()
        assert not pc.is_running


def test_high_entropy_psd_exceeding_5mib_render_limit(tmp_path: Path) -> None:
    """Verify render_preview and import/UI analysis handle PSDs whose PNG exceeds 5 MiB."""
    import numpy as np

    src_dir = tmp_path / "src"
    work_dir = tmp_path / "work"
    src_dir.mkdir()

    # 2048x2048 random-noise RGB image encodes to ~12 MB PNG (> 5,242,880 byte doc.render cap)
    rng = np.random.default_rng(2026)
    noise_arr = rng.integers(0, 255, size=(2048, 2048, 3), dtype=np.uint8)
    raw_png = src_dir / "dense_noise.png"
    Image.fromarray(noise_arr, mode="RGB").save(raw_png)

    psd_path = src_dir / "dense_noise.psd"
    with PhotoCraftClient([src_dir], src_dir) as pc:
        pc.open_document(raw_png)
        pc.save_document(psd_path)
        pc.close_document()

    with PhotoCraftClient([src_dir], work_dir) as pc:
        doc = import_artwork(pc, psd_path, work_dir=work_dir / "staged")
        assert (doc.width, doc.height) == (2048, 2048)
        # Asking max_side=2048 hits doc.render's 5 MiB cap and falls back cleanly
        preview_2k = pc.render_preview(max_side=2048, index=doc.doc_index)
        assert isinstance(preview_2k, bytes) and len(preview_2k) > 5_242_880
        preview_512 = pc.render_preview(max_side=512, index=doc.doc_index)
        assert isinstance(preview_512, bytes) and len(preview_512) > 1000

