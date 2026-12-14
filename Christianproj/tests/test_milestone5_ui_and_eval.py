"""Milestone 5 tests: PySide6 companion UI (offscreen) and research ablation sanity."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from designqc.classifier.dataset import _generate_source_artwork
from designqc.ui.app import DesignQCWindow


def test_companion_ui_analyze_and_auto_enhance_offscreen(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication(["designqc-test"])

    src_dir = tmp_path / "src"
    work_dir = tmp_path / "work"
    src_dir.mkdir()
    img_path = src_dir / "ui_sample.png"
    _generate_source_artwork(801, size=384).save(img_path)

    win = DesignQCWindow(work_root=work_dir)
    win.load_artwork(img_path)

    # Pump Qt event loop until background analyze thread completes
    for _ in range(150):
        app.processEvents()
        if win.current_doc is not None and win._worker_thread is None:
            break
        import time
        time.sleep(0.05)

    assert win.current_doc is not None
    assert "Mode: B — Flat" in win.lbl_mode.text()
    assert "CNN Clean Score" in win.txt_defect_report.toPlainText()

    # Trigger Auto Enhance
    win.combo_style.setCurrentIndex(win.combo_style.findData("y2k_depthcore"))
    win.run_refinement()
    for _ in range(300):
        app.processEvents()
        if win.current_result is not None and win._worker_thread is None:
            break
        import time
        time.sleep(0.05)

    assert win.current_result is not None
    assert win.list_alternatives.count() >= 2
    assert win.btn_export.isEnabled()
    win.close()
