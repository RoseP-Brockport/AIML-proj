"""V2.1 tests: 6 unique bold effects, expressive tier strength, and complex-bg Mode C extraction."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.effects import EFFECTS_REGISTRY, apply_opencv_effect_array
from designqc.optimization import refine_artwork
from designqc.segmentation import build_extracted_photocraft_doc, extract_layers, extract_with_foreground_box
from designqc.ui.app import DesignQCWindow


def test_six_unique_effects_visible_and_rgba_safe() -> None:
    arr = np.zeros((192, 192, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:192, 0:192]
    arr[:, :, 0] = np.clip(30 + xx * 0.5, 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(50 + yy * 0.6, 0, 255).astype(np.uint8)
    arr[:, :, 2] = 140
    arr[:, :, 3] = 255
    disc = ((xx - 96) ** 2 + (yy - 96) ** 2) <= 44**2
    arr[disc, :3] = [235, 210, 120]
    arr[:24, :24, 3] = 0

    for eid in ("chromeSheen", "neonHalation", "risographOverprint", "glitchDisplace", "lightLeakFrost", "scratchPaper"):
        assert eid in EFFECTS_REGISTRY
        out = apply_opencv_effect_array(arr, eid, {})
        assert out.shape == arr.shape
        assert np.array_equal(out[:, :, 3], arr[:, :, 3])
        mad = float(np.mean(np.abs(out[:, :, :3].astype(np.float32) - arr[:, :, :3].astype(np.float32))) / 255.0)
        peak = float(np.max(np.abs(out[:, :, :3].astype(np.float32) - arr[:, :, :3].astype(np.float32))))
        assert mad >= 0.012 and peak >= 35.0, f"{eid} produced weak visual difference (mad={mad:.4f}, peak={peak:.1f})"


def test_expressive_tier_produces_bold_noticeable_change(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    img = Image.new("RGB", (384, 384), (16, 28, 56))
    d = ImageDraw.Draw(img)
    d.ellipse([96, 96, 288, 288], fill=(90, 175, 235))
    d.ellipse([142, 142, 242, 242], fill=(235, 245, 255))
    src_p = src_dir / "y2k.png"
    img.save(src_p)
    orig_arr = np.asarray(img, dtype=np.float32)

    out_p = out_dir / "expr.png"
    with PhotoCraftClient([src_dir], out_dir) as pc:
        res = refine_artwork(
            pc,
            src_p,
            out_p,
            style_profile="y2k_depthcore",
            preferred_tier="expressive",
            budget="balanced",
            strength=1.1,
        )
    assert res.source_intact
    assert res.selected_candidate.tier == "expressive"
    out_arr = np.asarray(Image.open(out_p).convert("RGB"), dtype=np.float32)
    mad = float(np.mean(np.abs(out_arr - orig_arr)) / 255.0)
    assert mad >= 0.04, f"Expressive output too subtle (MAD={mad:.4f})"


def test_complex_background_extraction_auto_and_boxed(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    ext_dir = tmp_path / "ext"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    # Busy multi-color diagonal striped textured background (border_std >> 28.0) + bright center subject
    yy, xx = np.mgrid[0:280, 0:280].astype(np.float32)
    bg = np.zeros((280, 280, 3), dtype=np.float32)
    bg[:, :, 0] = 55 + 48 * np.sin(xx / 11.0 + yy / 13.0)
    bg[:, :, 1] = 75 + 45 * np.cos(xx / 9.0 - yy / 15.0)
    bg[:, :, 2] = 95 + 40 * np.sin(yy / 8.0)
    mask_hero = ((xx - 140) ** 2 + (yy - 140) ** 2) <= 52**2
    bg[mask_hero] = np.array([240, 175, 45], dtype=np.float32)
    src_png = src_dir / "busy_poster.png"
    Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).save(src_png)

    # 1. Auto saliency + GrabCut complex extraction
    res_auto = extract_layers(src_png, ext_dir / "auto", allow_complex_background=True)
    assert res_auto.safety.method == "saliency_grabcut_complex"
    assert res_auto.safety.border_std > 28.0
    assert res_auto.safety.reposition_safe is True
    assert res_auto.safety.experimental_warning is not None
    assert len(res_auto.objects) >= 1
    assert res_auto.background_png_path is not None and res_auto.background_png_path.is_file()

    # 2. UI-assisted foreground box on complex background
    res_box = extract_with_foreground_box(src_png, ext_dir / "boxed", fg_box=(76, 76, 128, 128))
    assert res_box.safety.reposition_safe is True
    assert len(res_box.objects) == 1

    with PhotoCraftClient([src_dir, ext_dir, out_dir], out_dir) as pc:
        doc, _roles = build_extracted_photocraft_doc(pc, res_auto, out_dir / "complex_layered.pcraft")
        assert len(doc.layers) >= 2
        pc.close_document()


def test_ui_tier_default_expressive_and_subject_box_wiring(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    _app = QApplication.instance() or QApplication(["designqc-v21"])
    win = DesignQCWindow(work_root=tmp_path / "work")
    assert win.combo_tier.currentData() == "expressive"
    assert win.slider_strength.maximum() == 150
    win.viewport._on_subject_box_drawn((0.2, 0.25, 0.5, 0.4))
    box = win.viewport.get_pixel_subject_box(400, 400)
    assert box == (80, 100, 200, 160)
    win.close()
