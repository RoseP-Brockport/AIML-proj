"""V2 Milestone 5 offscreen UI tests: viewport split/zoom, intent controls, and ops inspector."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QSpinBox

from designqc.classifier.dataset import generate_diverse_source_artwork
from designqc.ui.app import DesignQCWindow


def test_v2_ui_controls_split_zoom_intent_and_ops_inspector(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication(["designqc-v2-test"])

    src_dir = tmp_path / "src"
    work_dir = tmp_path / "work"
    src_dir.mkdir()
    img_path = src_dir / "poster_v2_ui.png"
    generate_diverse_source_artwork(812, size=384).save(img_path)

    win = DesignQCWindow(work_root=work_dir)
    win.load_artwork(img_path)

    for _ in range(150):
        app.processEvents()
        if win.current_doc is not None and win._worker_thread is None:
            break
        time.sleep(0.05)

    assert win.current_doc is not None

    # 1. Intent checkboxes + protected region brush coordinate mapping
    win.chk_preserve_grain.setChecked(True)
    win.chk_preserve_faded.setChecked(True)
    win.viewport._on_region_added((0.1, 0.1, 0.3, 0.2))
    intent = win._build_intent_preferences()
    assert intent.preserve_grain is True
    assert intent.preserve_faded_colors is True
    assert len(intent.protected_regions) == 1
    assert intent.protected_regions[0][2] > 50  # Scaled to 384px document dimensions

    # 2. Split slider & zoom viewport controls
    win.viewport.set_zoom(1.5)
    assert "150%" in win.viewport.lbl_zoom.text()
    win.viewport.chk_split.setChecked(True)
    win.viewport.slider_split.setValue(35)
    assert win.viewport.scroll_split.isVisibleTo(win.viewport)

    # 3. Auto Enhance populates alternatives, V2 explanations, and ops inspector
    win.combo_style.setCurrentIndex(win.combo_style.findData("genx_softclub"))
    win.run_refinement()
    for _ in range(300):
        app.processEvents()
        if win.current_result is not None and win._worker_thread is None:
            break
        time.sleep(0.05)

    assert win.current_result is not None
    assert "Plan Summary:" in win.txt_mod_report.toPlainText()
    if win.list_alternatives.count() > 1:
        win.list_alternatives.setCurrentRow(1)
        app.processEvents()
        assert "Plan Summary:" in win.txt_mod_report.toPlainText()
    if win.table_ops.rowCount() > 0:
        # Scale first active op to 60% and apply via PhotoCraft worker
        spin = win.table_ops.cellWidget(0, 2)
        assert isinstance(spin, QSpinBox)
        spin.setValue(60)
        win._on_apply_custom_ops()
        for _ in range(150):
            app.processEvents()
            if win.custom_ops_override is not None and win._worker_thread is None:
                break
            time.sleep(0.05)
        assert win.custom_ops_override is not None

    win.close()
