"""Interactive preview viewport widgets: zoom, pan, split comparison slider, and region selector."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class _CanvasLabel(QLabel):
    """Pixmap label supporting interactive zoom, pan, split wipe line, and protected-box drawing."""

    region_added = Signal(tuple)  # (x, y, w, h) in normalized 0..1 coordinates

    def __init__(self, placeholder: str = "") -> None:
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._orig_pix: QPixmap | None = None
        self._enh_pix: QPixmap | None = None
        self._split_mode: bool = False
        self._split_ratio: float = 0.5
        self._zoom: float = 1.0
        self._draw_region_mode: str | None = None  # None | "protect" | "subject"
        self._drag_start: QPoint | None = None
        self._drag_cur: QPoint | None = None
        self._norm_regions: list[tuple[float, float, float, float]] = []
        self._norm_subject_box: tuple[float, float, float, float] | None = None
        self.setMouseTracking(True)

    def set_images(self, orig_bytes: bytes | None, enh_bytes: bytes | None = None) -> None:
        if orig_bytes:
            p = QPixmap()
            p.loadFromData(orig_bytes, "PNG")
            self._orig_pix = p if not p.isNull() else None
        else:
            self._orig_pix = None

        if enh_bytes:
            p2 = QPixmap()
            p2.loadFromData(enh_bytes, "PNG")
            self._enh_pix = p2 if not p2.isNull() else None
        else:
            self._enh_pix = None
        self._render()

    def set_split_mode(self, enabled: bool, ratio: float = 0.5) -> None:
        self._split_mode = enabled
        self._split_ratio = max(0.0, min(1.0, ratio))
        self._render()

    def set_split_ratio(self, ratio: float) -> None:
        self._split_ratio = max(0.0, min(1.0, ratio))
        if self._split_mode:
            self._render()

    def set_zoom(self, zoom: float) -> None:
        self._zoom = max(0.25, min(3.5, zoom))
        self._render()

    subject_box_drawn = Signal(tuple)  # (x, y, w, h) normalized

    def set_draw_mode(self, mode: str | None) -> None:
        self._draw_region_mode = mode
        self.setCursor(Qt.CursorShape.CrossCursor if mode else Qt.CursorShape.ArrowCursor)

    def set_draw_region_mode(self, enabled: bool) -> None:
        self.set_draw_mode("protect" if enabled else None)

    def clear_regions(self) -> None:
        self._norm_regions.clear()
        self._norm_subject_box = None
        self._render()

    def set_norm_regions(self, regs: list[tuple[float, float, float, float]]) -> None:
        self._norm_regions = list(regs)
        self._render()

    def set_norm_subject_box(self, box: tuple[float, float, float, float] | None) -> None:
        self._norm_subject_box = box
        self._render()

    def _base_size(self) -> tuple[int, int]:
        src = self._orig_pix or self._enh_pix
        if src is None or src.isNull():
            return 380, 340
        w = max(120, int(round(src.width() * self._zoom)))
        h = max(120, int(round(src.height() * self._zoom)))
        return w, h

    def _render(self) -> None:
        base = self._orig_pix if self._orig_pix is not None else self._enh_pix
        if base is None or base.isNull():
            super().setPixmap(QPixmap())
            return

        tw, th = self._base_size()
        canvas = QPixmap(tw, th)
        canvas.fill(QColor(24, 24, 28))
        painter = QPainter(canvas)

        if self._split_mode and self._orig_pix is not None and self._enh_pix is not None:
            orig_s = self._orig_pix.scaled(tw, th, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            enh_s = self._enh_pix.scaled(tw, th, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            ox = (tw - orig_s.width()) // 2
            oy = (th - orig_s.height()) // 2
            split_x = ox + int(round(orig_s.width() * self._split_ratio))

            # Draw left = Original, right = Enhanced
            painter.drawPixmap(ox, oy, orig_s)
            painter.save()
            painter.setClipRect(split_x, oy, ox + orig_s.width() - split_x, orig_s.height())
            painter.drawPixmap(ox, oy, enh_s)
            painter.restore()

            # Divider handle line + clean corner pills
            painter.setPen(QPen(QColor(228, 232, 240), 2))
            painter.drawLine(split_x, oy, split_x, oy + orig_s.height())
            painter.fillRect(ox + 6, oy + 6, 44, 20, QColor(20, 22, 26, 190))
            painter.drawText(ox + 12, oy + 20, "ORIG")
            enh_x = max(ox + 60, ox + orig_s.width() - 50)
            painter.fillRect(enh_x - 4, oy + 6, 44, 20, QColor(20, 22, 26, 190))
            painter.drawText(enh_x + 2, oy + 20, "ENH")
        else:
            pix_s = base.scaled(tw, th, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            ox = (tw - pix_s.width()) // 2
            oy = (th - pix_s.height()) // 2
            painter.drawPixmap(ox, oy, pix_s)

        # Draw protected regions (amber) and Mode C subject box (cyan) overlays
        if self._norm_regions or self._norm_subject_box or (self._drag_start and self._drag_cur):
            painter.setPen(QPen(QColor(255, 175, 40), 2, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(255, 175, 40, 45))
            for nx, ny, nw, nh in self._norm_regions:
                painter.drawRect(int(nx * tw), int(ny * th), int(nw * tw), int(nh * th))
            if self._norm_subject_box is not None:
                sx, sy, sw, sh = self._norm_subject_box
                painter.setPen(QPen(QColor(80, 225, 255), 2, Qt.PenStyle.DashDotLine))
                painter.setBrush(QColor(80, 225, 255, 35))
                painter.drawRect(int(sx * tw), int(sy * th), int(sw * tw), int(sh * th))
            if self._drag_start and self._drag_cur:
                rect = QRect(self._drag_start, self._drag_cur).normalized()
                if self._draw_region_mode == "subject":
                    painter.setPen(QPen(QColor(80, 225, 255), 2, Qt.PenStyle.DashDotLine))
                    painter.setBrush(QColor(80, 225, 255, 35))
                else:
                    painter.setPen(QPen(QColor(255, 175, 40), 2, Qt.PenStyle.DashLine))
                    painter.setBrush(QColor(255, 175, 40, 45))
                painter.drawRect(rect)

        painter.end()
        super().setPixmap(canvas)
        self.resize(tw, th)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            factor = 1.12 if delta > 0 else (1.0 / 1.12)
            self.set_zoom(self._zoom * factor)
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._draw_region_mode and event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = event.position().toPoint()
            self._drag_cur = self._drag_start
            self._render()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._draw_region_mode and self._drag_start is not None:
            self._drag_cur = event.position().toPoint()
            self._render()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._draw_region_mode and self._drag_start is not None and self._drag_cur is not None:
            rect = QRect(self._drag_start, self._drag_cur).normalized()
            self._drag_start = None
            self._drag_cur = None
            tw, th = self._base_size()
            if rect.width() >= 10 and rect.height() >= 10 and tw > 0 and th > 0:
                norm = (
                    max(0.0, rect.x() / tw),
                    max(0.0, rect.y() / th),
                    min(1.0, rect.width() / tw),
                    min(1.0, rect.height() / th),
                )
                if self._draw_region_mode == "subject":
                    self._norm_subject_box = norm
                    self.subject_box_drawn.emit(norm)
                else:
                    self._norm_regions.append(norm)
                    self.region_added.emit(norm)
            self._render()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class ComparisonViewportWidget(QWidget):
    """Dual/Split artwork inspection viewport with zoom, split slider, and region lock."""

    regions_changed = Signal(list)  # list[tuple[float, float, float, float]]

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Toolbar
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.chk_split = QCheckBox("Split Wipe")
        self.chk_split.setToolTip("Compare Original vs Enhanced interactively with a draggable divider")
        self.chk_split.toggled.connect(self._on_split_toggled)
        self.slider_split = QSlider(Qt.Orientation.Horizontal)
        self.slider_split.setRange(0, 100)
        self.slider_split.setValue(50)
        self.slider_split.setMaximumWidth(140)
        self.slider_split.setEnabled(False)
        self.slider_split.valueChanged.connect(self._on_split_moved)

        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_out.setObjectName("CompactBtn")
        self.btn_zoom_out.setFixedWidth(28)
        self.btn_zoom_out.setToolTip("Zoom out")
        self.btn_zoom_out.clicked.connect(lambda: self.set_zoom(self._zoom / 1.2))
        self.lbl_zoom = QLabel("100%")
        self.lbl_zoom.setMinimumWidth(36)
        self.lbl_zoom.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setObjectName("CompactBtn")
        self.btn_zoom_in.setFixedWidth(28)
        self.btn_zoom_in.setToolTip("Zoom in")
        self.btn_zoom_in.clicked.connect(lambda: self.set_zoom(self._zoom * 1.2))
        self.btn_zoom_fit = QPushButton("Fit")
        self.btn_zoom_fit.setObjectName("CompactBtn")
        self.btn_zoom_fit.setFixedWidth(44)
        self.btn_zoom_fit.setToolTip("Fit artwork to viewport")
        self.btn_zoom_fit.clicked.connect(self.fit_to_view)

        self.chk_draw_protect = QCheckBox("Protect Area")
        self.chk_draw_protect.setToolTip("Drag a box on the original image to protect a region (e.g. logo or text) from heavy edits")
        self.chk_draw_protect.toggled.connect(self._on_protect_toggled)
        self.chk_draw_subject = QCheckBox("Subject Box")
        self.chk_draw_subject.setToolTip("Draw a box around the main object for flat-image layer extraction")
        self.chk_draw_subject.toggled.connect(self._on_subject_toggled)
        self.btn_clear_protect = QPushButton("Clear Boxes")
        self.btn_clear_protect.clicked.connect(self.clear_protected_regions)

        bar.addWidget(self.chk_split)
        bar.addWidget(self.slider_split)
        bar.addStretch()
        bar.addWidget(QLabel("Zoom:"))
        bar.addWidget(self.btn_zoom_out)
        bar.addWidget(self.lbl_zoom)
        bar.addWidget(self.btn_zoom_in)
        bar.addWidget(self.btn_zoom_fit)
        bar.addWidget(self.chk_draw_protect)
        bar.addWidget(self.chk_draw_subject)
        bar.addWidget(self.btn_clear_protect)
        layout.addLayout(bar)

        # Side-by-side scroll containers OR shared split view
        self._zoom = 0.68
        self._orig_bytes: bytes | None = None
        self._enh_bytes: bytes | None = None
        self._norm_regions: list[tuple[float, float, float, float]] = []
        self._norm_subject_box: tuple[float, float, float, float] | None = None

        self.side_container = QWidget()
        self.side_row = QHBoxLayout(self.side_container)
        self.side_row.setContentsMargins(0, 0, 0, 0)
        self.scroll_orig = QScrollArea()
        self.scroll_orig.setWidgetResizable(False)
        self.scroll_orig.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_orig = _CanvasLabel("No artwork loaded")
        self.lbl_orig.region_added.connect(self._on_region_added)
        self.lbl_orig.subject_box_drawn.connect(self._on_subject_box_drawn)
        self.scroll_orig.setWidget(self.lbl_orig)

        self.scroll_enh = QScrollArea()
        self.scroll_enh.setWidgetResizable(False)
        self.scroll_enh.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_enh = _CanvasLabel("Open artwork and click Creative Enhancement")
        self.scroll_enh.setWidget(self.lbl_enh)

        self.side_row.addWidget(self.scroll_orig)
        self.side_row.addWidget(self.scroll_enh)
        layout.addWidget(self.side_container, stretch=1)

        self.scroll_split = QScrollArea()
        self.scroll_split.setWidgetResizable(False)
        self.scroll_split.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_split = _CanvasLabel("Load artwork and click Creative Enhancement")
        self.lbl_split.set_split_mode(True, 0.5)
        self.lbl_split.region_added.connect(self._on_region_added)
        self.lbl_split.subject_box_drawn.connect(self._on_subject_box_drawn)
        self.scroll_split.setWidget(self.lbl_split)
        self.scroll_split.setVisible(False)
        layout.addWidget(self.scroll_split, stretch=1)

    def set_original_bytes(self, raw: bytes | None) -> None:
        self._orig_bytes = raw
        self.lbl_orig.set_images(raw, None)
        self.lbl_split.set_images(raw, self._enh_bytes)
        if raw:
            self.fit_to_view()

    def fit_to_view(self) -> None:
        pix = self.lbl_orig._orig_pix
        if pix is None or pix.isNull():
            self.set_zoom(0.68)
            return
        avail_w = max(260, self.scroll_orig.viewport().width() - 12)
        avail_h = max(260, self.scroll_orig.viewport().height() - 12)
        fit_z = min(avail_w / max(1, pix.width()), avail_h / max(1, pix.height()), 1.0)
        self.set_zoom(max(0.35, round(fit_z, 2)))

    def set_enhanced_bytes(self, raw: bytes | None) -> None:
        self._enh_bytes = raw
        self.lbl_enh.set_images(raw, None)
        self.lbl_split.set_images(self._orig_bytes, raw)

    def set_zoom(self, zoom: float) -> None:
        self._zoom = max(0.25, min(3.5, zoom))
        self.lbl_zoom.setText(f"{int(round(self._zoom * 100))}%")
        self.lbl_orig.set_zoom(self._zoom)
        self.lbl_enh.set_zoom(self._zoom)
        self.lbl_split.set_zoom(self._zoom)

    def _on_split_toggled(self, checked: bool) -> None:
        self.slider_split.setEnabled(checked)
        # Capture scroll fraction cleanly before switching viewports so image stays steady
        src_scroll = self.scroll_orig if checked else self.scroll_split
        dst_scroll = self.scroll_split if checked else self.scroll_orig
        h_bar_s = src_scroll.horizontalScrollBar()
        v_bar_s = src_scroll.verticalScrollBar()
        h_frac = (h_bar_s.value() / max(1, h_bar_s.maximum())) if h_bar_s.maximum() > 0 else 0.5
        v_frac = (v_bar_s.value() / max(1, v_bar_s.maximum())) if v_bar_s.maximum() > 0 else 0.5

        self.side_container.setVisible(not checked)
        self.scroll_split.setVisible(checked)
        if checked:
            self.lbl_split.set_images(self._orig_bytes, self._enh_bytes)
            self.lbl_split.set_split_mode(True, self.slider_split.value() / 100.0)
            self.lbl_split.set_zoom(self._zoom)
        else:
            self.lbl_orig.set_zoom(self._zoom)
            self.lbl_enh.set_zoom(self._zoom)

        # Keep viewport scroll center consistent without jarring jump
        h_bar_d = dst_scroll.horizontalScrollBar()
        v_bar_d = dst_scroll.verticalScrollBar()
        if h_bar_d.maximum() > 0:
            h_bar_d.setValue(int(round(h_frac * h_bar_d.maximum())))
        if v_bar_d.maximum() > 0:
            v_bar_d.setValue(int(round(v_frac * v_bar_d.maximum())))

    def _on_split_moved(self, val: int) -> None:
        self.lbl_split.set_split_ratio(val / 100.0)

    def _on_protect_toggled(self, checked: bool) -> None:
        if checked and self.chk_draw_subject.isChecked():
            self.chk_draw_subject.setChecked(False)
        mode = "protect" if checked else ("subject" if self.chk_draw_subject.isChecked() else None)
        self.lbl_orig.set_draw_mode(mode)
        self.lbl_split.set_draw_mode(mode)

    def _on_subject_toggled(self, checked: bool) -> None:
        if checked and self.chk_draw_protect.isChecked():
            self.chk_draw_protect.setChecked(False)
        mode = "subject" if checked else ("protect" if self.chk_draw_protect.isChecked() else None)
        self.lbl_orig.set_draw_mode(mode)
        self.lbl_split.set_draw_mode(mode)

    def _on_region_added(self, norm: tuple[float, float, float, float]) -> None:
        self._norm_regions.append(norm)
        self.lbl_orig.set_norm_regions(self._norm_regions)
        self.lbl_split.set_norm_regions(self._norm_regions)
        self.regions_changed.emit(list(self._norm_regions))

    def _on_subject_box_drawn(self, norm: tuple[float, float, float, float]) -> None:
        self._norm_subject_box = norm
        self.lbl_orig.set_norm_subject_box(norm)
        self.lbl_split.set_norm_subject_box(norm)

    def clear_protected_regions(self) -> None:
        self._norm_regions.clear()
        self._norm_subject_box = None
        self.lbl_orig.clear_regions()
        self.lbl_split.clear_regions()
        self.regions_changed.emit([])

    def get_pixel_subject_box(self, doc_w: int, doc_h: int) -> tuple[int, int, int, int] | None:
        if self._norm_subject_box is None:
            return None
        nx, ny, nw, nh = self._norm_subject_box
        return (
            int(round(nx * doc_w)),
            int(round(ny * doc_h)),
            max(8, int(round(nw * doc_w))),
            max(8, int(round(nh * doc_h))),
        )

    def get_pixel_protected_regions(self, doc_w: int, doc_h: int) -> tuple[tuple[int, int, int, int], ...]:
        out: list[tuple[int, int, int, int]] = []
        for nx, ny, nw, nh in self._norm_regions:
            out.append(
                (
                    int(round(nx * doc_w)),
                    int(round(ny * doc_h)),
                    max(4, int(round(nw * doc_w))),
                    max(4, int(round(nh * doc_h))),
                )
            )
        return tuple(out)
