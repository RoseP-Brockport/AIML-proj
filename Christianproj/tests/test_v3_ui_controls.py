"""Offscreen Qt UI tests for V3 studio redesign, Creative Enhancement, Defect Chart, and Export."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtWidgets import QApplication

from designqc.ui.app import DesignQCWindow
from tests.test_v3_art_direction import _make_aether_flat_png


def test_v3_ui_studio_controls_chart_and_external_export(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src_png = src_dir / "aether_ui.png"
    _make_aether_flat_png(src_png, size=384)

    win = DesignQCWindow(work_root=tmp_path / "work")
    assert win.combo_op_mode.currentData() == "creative_redesign"
    assert win.combo_op_mode.count() == 4
    assert win.combo_strategy.count() >= 14
    assert win.chk_procedural.isChecked()
    assert win.chk_reuse.isChecked()
    assert win.btn_make_pop.text() == "Creative Enhancement"
    assert not win.btn_make_pop.isEnabled()

    win.load_artwork(src_png)
    while win._worker_thread is not None:
        app.processEvents()
    assert win.btn_make_pop.isEnabled()
    assert win.defect_chart._before is not None
    assert "Clarity Index:" in win.quality_summary.lbl_clean_pct.text()

    win.run_make_it_pop()
    while win._worker_thread is not None:
        app.processEvents()

    res = win.current_result
    assert res is not None
    assert res.operating_mode == "creative_redesign"
    assert res.kept_original is False
    assert res.selected_evaluation.l1_drift >= 0.035
    assert "Art Direction Plan" in win.txt_mod_report.toPlainText()
    assert win.defect_chart._after is not None
    assert win.btn_export_editable.isEnabled()

    # Regression: export MUST save cleanly to an arbitrary directory outside work_root!
    external_dir = tmp_path / "user_desktop_export"
    out_png = win.export_enhanced_to_path(external_dir / "saved_art.png")
    out_jpg = win.export_enhanced_to_path(external_dir / "saved_art.jpg", allow_transparency_loss=True)
    out_pcraft = win.export_enhanced_to_path(external_dir / "saved_art.pcraft")
    assert out_png.is_file() and out_png.stat().st_size > 1000
    assert out_jpg.is_file() and out_jpg.stat().st_size > 1000
    assert out_pcraft.is_file() and out_pcraft.stat().st_size > 100

    win.close()
