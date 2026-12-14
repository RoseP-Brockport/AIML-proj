"""Tests for optional P2 extensions: defect heatmap, minimal GA optimizer, and UI role editor."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from PySide6.QtWidgets import QApplication

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.classifier import DefectClassifierModel, analyze_artwork_quality, render_defect_heatmap
from designqc.classifier.dataset import _generate_source_artwork
from designqc.optimization import refine_artwork
from designqc.ui.app import DesignQCWindow

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_defect_heatmap_highlights_defective_regions() -> None:
    clf = DefectClassifierModel.load(REPO_ROOT / "models" / "defect_cnn_v1.npz", backend="im2col")
    blurred = _generate_source_artwork(960, size=256).filter(ImageFilter.GaussianBlur(radius=1.8))
    buf = io.BytesIO()
    blurred.save(buf, format="PNG")
    base_bytes = buf.getvalue()

    qa = analyze_artwork_quality(blurred, clf, max_patches=16)
    assert len(qa.defects) >= 1
    hm_bytes = render_defect_heatmap(base_bytes, qa)
    assert hm_bytes != base_bytes
    with Image.open(io.BytesIO(hm_bytes)) as hm_im:
        assert hm_im.size == (256, 256)


def test_genetic_algorithm_optimizer_refines_artwork(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    clean = _generate_source_artwork(970, size=384)
    degraded = ImageEnhance.Contrast(clean.filter(ImageFilter.GaussianBlur(radius=1.6))).enhance(0.68)
    src_png = src_dir / "ga_input.png"
    degraded.save(src_png)

    with PhotoCraftClient([src_dir], out_dir) as pc:
        res = refine_artwork(
            pc,
            src_png,
            out_dir / "ga_out.png",
            budget="fast",
            strength=0.75,
            optimizer_mode="ga",
            ga_seed=42,
        )

    assert res.source_intact
    assert not res.kept_original
    assert res.output_path.is_file()
    assert res.final_qa.cv_metrics.laplacian_sharpness > res.initial_qa.cv_metrics.laplacian_sharpness


def test_ui_heatmap_and_layer_roles_offscreen(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication(["designqc-p2-test"])
    src_dir = tmp_path / "src"
    work_dir = tmp_path / "work"
    src_dir.mkdir()

    img = _generate_source_artwork(980, size=320).filter(ImageFilter.GaussianBlur(radius=1.6))
    p_png = src_dir / "blur_ui.png"
    img.save(p_png)

    win = DesignQCWindow(work_root=work_dir)
    win.load_artwork(p_png)
    for _ in range(150):
        app.processEvents()
        if win.current_doc is not None and win._worker_thread is None:
            break
        time.sleep(0.05)

    assert win.chk_heatmap.isEnabled()
    win.chk_heatmap.setChecked(True)
    app.processEvents()
    assert win.table_roles.rowCount() == 1
    assert win._collect_layer_roles() is not None
    win.close()
