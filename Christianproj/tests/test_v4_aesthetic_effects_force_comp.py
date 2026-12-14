"""Tests for Aesthetic Auto-Detection, Dramatic Effects, Force Composition, Split Wipe, and Visual Scorecard."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from designqc.adapters.photocraft import PhotoCraftClient, file_sha256
from designqc.classifier import detect_artwork_aesthetic
from designqc.classifier.aesthetic import generate_aesthetic_sample
from designqc.effects import EFFECTS_REGISTRY, apply_opencv_effect_array
from designqc.importers import ProcessingMode, import_artwork
from designqc.optimization import refine_artwork
from designqc.ui.app import DesignQCWindow
from tests.test_v3_art_direction import _make_aether_flat_png


def test_aesthetic_cnn_autodetect_and_dramatic_effects() -> None:
    y2k_img = generate_aesthetic_sample("y2k_depthcore", seed=91001, size=192)
    min_img = generate_aesthetic_sample("minimalist", seed=95001, size=192)
    pred_y2k = detect_artwork_aesthetic(y2k_img)
    pred_min = detect_artwork_aesthetic(min_img)
    assert pred_y2k.predicted_style == "y2k_depthcore" and pred_y2k.confidence > 0.35
    assert pred_min.predicted_style == "minimalist" and pred_min.confidence > 0.35

    rgba = np.dstack([y2k_img, np.full((192, 192), 200, dtype=np.uint8)])
    for eff in (
        "synthwaveGrid",
        "blueprintSchematic",
        "brutalistStamp",
        "acidIridescent",
        "dreamcorePainterly",
        "thermalInfrared",
    ):
        assert eff in EFFECTS_REGISTRY
        out = apply_opencv_effect_array(rgba, eff, {"intensity": 0.78, "protect_text": True})
        assert out.shape == rgba.shape
        assert np.array_equal(out[:, :, 3], rgba[:, :, 3])
        assert float(np.mean(np.abs(out[:, :, :3].astype(float) - y2k_img.astype(float)))) > 12.0


def test_force_composition_layered_and_flat_and_auto_style(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    # Flat PNG with distinct focal subject for forced extraction + relocation
    flat_png = src_dir / "hero_flat.png"
    _make_aether_flat_png(flat_png, size=384)
    orig_hash = file_sha256(flat_png)

    with PhotoCraftClient([src_dir], out_dir) as pc:
        res_forced = refine_artwork(
            pc,
            flat_png,
            out_dir / "forced_flat.png",
            editable_out_path=out_dir / "forced_flat.pcraft",
            style_profile="auto",
            operating_mode="creative_redesign",
            budget="fast",
            strength=0.92,
            force_composition=True,
        )
        res_synth = refine_artwork(
            pc,
            flat_png,
            out_dir / "synth_shift.png",
            style_profile="auto",
            operating_mode="experimental_art_direction",
            strategy="synthwave_transform",
            budget="fast",
            strength=0.90,
        )

    assert file_sha256(flat_png) == orig_hash
    assert res_forced.detected_aesthetic is not None
    assert res_forced.forced_composition_used is True
    assert res_forced.kept_original is False
    assert any(op.kind == "transform" for op in res_forced.selected_candidate.operations)
    assert res_synth.selected_candidate.strategy == "synthwave_transform"
    assert res_synth.selected_evaluation.l1_drift >= 0.05


def test_split_wipe_alignment_and_scorecard_ui(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src_png = src_dir / "aether_ui_v4.png"
    _make_aether_flat_png(src_png, size=384)

    win = DesignQCWindow(work_root=tmp_path / "work")
    assert win.combo_style.currentData() == "auto"
    assert win.viewport.scroll_orig.alignment() & Qt.AlignmentFlag.AlignCenter
    assert win.viewport.scroll_split.alignment() & Qt.AlignmentFlag.AlignCenter

    win.load_artwork(src_png)
    while win._worker_thread is not None:
        app.processEvents()
    assert win.current_aesthetic is not None
    assert win.current_qa is not None
    qa_status, separator, style = win.quality_summary.lbl_badge.text().partition(" · ")
    assert qa_status in {"Clean", "Mixed", f"{len(win.current_qa.defects)} Finding(s)"}
    assert separator == " · "
    assert style == win.current_aesthetic.display_name.split("/")[0].strip()

    win.chk_force_composition.setChecked(True)
    win.run_make_it_pop()
    while win._worker_thread is not None:
        app.processEvents()

    z_before = win.viewport._zoom
    win.viewport.chk_split.setChecked(True)
    app.processEvents()
    assert abs(win.viewport._zoom - z_before) < 1e-6
    assert "Score " in win.score_card.lbl_total_badge.text()
    assert win.plan_card.lbl_strategy_pill.text() != "Auto" or win.current_result is not None
    win.close()


def test_force_composition_flat_ui_exports_jpeg_and_psd(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src_png = src_dir / "forced_export.png"
    _make_aether_flat_png(src_png, size=384)
    original_hash = file_sha256(src_png)

    win = DesignQCWindow(work_root=tmp_path / "work")
    errors = []
    monkeypatch.setattr(win, "_on_worker_error", errors.append)
    try:
        win.load_artwork(src_png)
        while win._worker_thread is not None:
            app.processEvents()
        assert not errors, errors
        assert win.current_doc is not None
        assert win.current_doc.processing_mode == ProcessingMode.FLAT

        win.chk_force_composition.setChecked(True)
        win.run_make_it_pop()
        while win._worker_thread is not None:
            app.processEvents()
        assert not errors, errors

        result = win.current_result
        assert result is not None
        assert result.forced_composition_used
        assert result.editable_path is not None and result.editable_path.is_file()
        assert any(op.kind == "transform" for op in result.selected_candidate.operations)
        chosen_tier, chosen_alt = win.list_alternatives.currentItem().data(Qt.ItemDataRole.UserRole)
        assert chosen_tier != "original"
        assert chosen_alt.candidate.candidate_id == result.selected_candidate.candidate_id

        jpg_target = tmp_path / "exports" / "enhanced.jpg"
        saved_jpg = win.export_enhanced_to_path(jpg_target, allow_transparency_loss=True)
        assert saved_jpg == jpg_target.resolve()
        assert saved_jpg.is_file() and saved_jpg.stat().st_size > 0
        with Image.open(saved_jpg) as exported:
            assert exported.format == "JPEG"
            assert exported.size == (384, 384)
            exported.load()

        psd_target = tmp_path / "exports" / "enhanced.psd"
        saved_psd = win.export_enhanced_to_path(psd_target, allow_transparency_loss=True)
        assert saved_psd == psd_target.resolve()
        assert saved_psd.is_file() and saved_psd.stat().st_size > 0
        assert saved_psd.read_bytes()[:4] == b"8BPS"
        with PhotoCraftClient([saved_psd.parent], tmp_path / "psd_check") as pc:
            reopened = import_artwork(pc, saved_psd, work_dir=tmp_path / "psd_check" / "staged")
            assert reopened.processing_mode == ProcessingMode.LAYERED
            assert reopened.width == 384 and reopened.height == 384
            assert len(reopened.layers) >= 2

        assert file_sha256(src_png) == original_hash
    finally:
        win.close()
