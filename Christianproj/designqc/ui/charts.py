"""Visual CNN defect distribution chart and plain-English quality summary cards."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from designqc.classifier.analyzer import TechnicalQualityReport

_CLASS_LABELS: list[tuple[str, str]] = [
    ("clean", "Clean & Crisp"),
    ("blur", "Soft / Blur"),
    ("pixelated", "Pixelated"),
    ("jpeg_artifacts", "Compression"),
    ("noise", "Grain / Noise"),
]


def _extract_class_distribution(report: TechnicalQualityReport | None) -> dict[str, float]:
    """Compute actual mean CNN patch probabilities across all 5 classes."""
    if report is None or not report.patch_reports:
        return {k: 0.0 for k, _ in _CLASS_LABELS}
    totals = {k: 0.0 for k, _ in _CLASS_LABELS}
    n = float(len(report.patch_reports))
    for pr in report.patch_reports:
        for k, _ in _CLASS_LABELS:
            totals[k] += float(pr.class_probs.get(k, 0.0))
    return {k: round(v / max(1.0, n), 4) for k, v in totals.items()}


class DefectDistributionChart(QWidget):
    """QPainter horizontal bar chart comparing Before vs After CNN defect probabilities."""

    def __init__(self) -> None:
        super().__init__()
        self._before: TechnicalQualityReport | None = None
        self._after: TechnicalQualityReport | None = None
        self.setMinimumHeight(182)
        self.setMaximumHeight(205)

    def set_reports(
        self,
        before: TechnicalQualityReport | None,
        after: TechnicalQualityReport | None = None,
    ) -> None:
        self._before = before
        self._after = after
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        h = self.height()

        # Card surface
        painter.setPen(QPen(QColor("#2D3139"), 1))
        painter.setBrush(QColor("#17191D"))
        painter.drawRoundedRect(1, 1, w - 2, h - 2, 6, 6)

        if self._before is None:
            painter.setPen(QColor("#7E8594"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Analyze an artwork to visualize CNN defect probabilities")
            painter.end()
            return

        before_dist = _extract_class_distribution(self._before)
        after_dist = _extract_class_distribution(self._after) if self._after is not None else None

        pad_l = 108
        pad_r = 46
        bar_max_w = max(40, w - pad_l - pad_r)

        # Header & Legend
        f_head = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
        painter.setFont(f_head)
        painter.setPen(QColor("#CFD4DC"))
        painter.drawText(12, 20, "CNN Patch Analysis (Mean Class Probability)")

        f_leg = QFont("Segoe UI", 8)
        painter.setFont(f_leg)
        lx = w - (142 if after_dist is not None else 76)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#6E7684"))
        painter.drawRoundedRect(lx, 11, 10, 10, 2, 2)
        painter.setPen(QColor("#A7ADB9"))
        painter.drawText(lx + 14, 20, "Before")
        if after_dist is not None:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#3E7CEE"))
            painter.drawRoundedRect(lx + 68, 11, 10, 10, 2, 2)
            painter.setPen(QColor("#CFD4DC"))
            painter.drawText(lx + 82, 20, "After")

        # Baseline grid lines + 0% / 50% / 100% scale ticks
        top_y = 32
        bot_y = h - 22
        row_h = max(22, (bot_y - top_y) // len(_CLASS_LABELS))
        painter.setPen(QPen(QColor("#252931"), 1, Qt.PenStyle.DashLine))
        painter.setFont(QFont("Segoe UI", 8))
        for frac, tick_lbl in ((0.0, "0%"), (0.5, "50%"), (1.0, "100%")):
            gx = pad_l + int(round(bar_max_w * frac))
            painter.setPen(QPen(QColor("#252931"), 1, Qt.PenStyle.DashLine))
            painter.drawLine(gx, top_y, gx, bot_y)
            painter.setPen(QColor("#6E7684"))
            painter.drawText(gx - 14, bot_y + 2, 32, 16, Qt.AlignmentFlag.AlignCenter, tick_lbl)

        f_lbl = QFont("Segoe UI", 9)
        f_val = QFont("Segoe UI", 8)
        for idx, (key, title) in enumerate(_CLASS_LABELS):
            ry = top_y + idx * row_h
            b_val = before_dist.get(key, 0.0)
            a_val = after_dist.get(key, 0.0) if after_dist is not None else None

            painter.setFont(f_lbl)
            painter.setPen(QColor("#D2D6DF") if key == "clean" else QColor("#B4BAC6"))
            painter.drawText(12, ry, pad_l - 18, row_h, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, title)

            if a_val is None:
                bar_y = ry + (row_h - 10) // 2
                bw = max(2, int(round(bar_max_w * b_val))) if b_val > 0.005 else 0
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#4CA874") if key == "clean" else QColor("#6E7684"))
                if bw:
                    painter.drawRoundedRect(pad_l, bar_y, bw, 10, 3, 3)
                painter.setFont(f_val)
                painter.setPen(QColor("#9BA1AD"))
                painter.drawText(pad_l + bw + 6, ry, 42, row_h, Qt.AlignmentFlag.AlignVCenter, f"{int(round(b_val * 100))}%")
            else:
                bw1 = max(2, int(round(bar_max_w * b_val))) if b_val > 0.005 else 0
                bw2 = max(2, int(round(bar_max_w * a_val))) if a_val > 0.005 else 0
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#606773"))
                if bw1:
                    painter.drawRoundedRect(pad_l, ry + 4, bw1, 7, 2, 2)
                painter.setBrush(QColor("#4CA874") if key == "clean" else QColor("#3E7CEE"))
                if bw2:
                    painter.drawRoundedRect(pad_l, ry + 13, bw2, 7, 2, 2)
                painter.setFont(f_val)
                painter.setPen(QColor("#CFD4DC"))
                painter.drawText(
                    pad_l + max(bw1, bw2) + 6,
                    ry,
                    44,
                    row_h,
                    Qt.AlignmentFlag.AlignVCenter,
                    f"{int(round(a_val * 100))}%",
                )
        painter.end()


class QualitySummaryStrip(QFrame):
    """Plain-English image health summary with clean vs sharpness gauges."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("ControlBar")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        top = QHBoxLayout()
        self.lbl_headline = QLabel("No artwork analyzed yet")
        self.lbl_headline.setStyleSheet("font-weight: 600; font-size: 13px; color: #F0F2F5;")
        self.lbl_badge = QLabel("Ready")
        self.lbl_badge.setObjectName("ModePill")
        top.addWidget(self.lbl_headline, stretch=1)
        top.addWidget(self.lbl_badge)
        lay.addLayout(top)

        self.lbl_plain = QLabel("Import a PSD, PNG, JPEG, or .pcraft file to inspect technical clarity and composition.")
        self.lbl_plain.setObjectName("MutedHint")
        self.lbl_plain.setWordWrap(True)
        lay.addWidget(self.lbl_plain)

        bars = QHBoxLayout()
        bars.setSpacing(12)

        c_col = QVBoxLayout()
        c_col.setSpacing(2)
        self.lbl_clean_pct = QLabel("Clarity Index: —")
        self.lbl_clean_pct.setObjectName("MutedHint")
        self.bar_clean = QProgressBar()
        self.bar_clean.setRange(0, 100)
        self.bar_clean.setValue(0)
        self.bar_clean.setTextVisible(False)
        c_col.addWidget(self.lbl_clean_pct)
        c_col.addWidget(self.bar_clean)

        s_col = QVBoxLayout()
        s_col.setSpacing(2)
        self.lbl_sharp_pct = QLabel("Edge Crispness: —")
        self.lbl_sharp_pct.setObjectName("MutedHint")
        self.bar_sharp = QProgressBar()
        self.bar_sharp.setRange(0, 100)
        self.bar_sharp.setValue(0)
        self.bar_sharp.setTextVisible(False)
        s_col.addWidget(self.lbl_sharp_pct)
        s_col.addWidget(self.bar_sharp)

        bars.addLayout(c_col, stretch=1)
        bars.addLayout(s_col, stretch=1)
        lay.addLayout(bars)

    def update_reports(
        self,
        initial: TechnicalQualityReport | None,
        final: TechnicalQualityReport | None = None,
    ) -> None:
        if initial is None:
            self.lbl_headline.setText("No artwork analyzed yet")
            self.lbl_badge.setText("Ready")
            self.lbl_plain.setText("Import an artwork file to begin analysis.")
            self.bar_clean.setValue(0)
            self.bar_sharp.setValue(0)
            return

        cur = final or initial
        clean_pct = int(round(max(0.0, min(1.0, cur.clean_score)) * 100))
        sharp_norm = int(round(max(0.0, min(1.0, cur.cv_metrics.laplacian_sharpness / 350.0)) * 100))

        self.bar_clean.setValue(clean_pct)
        self.bar_sharp.setValue(sharp_norm)

        if final is not None:
            delta_c = int(round((final.clean_score - initial.clean_score) * 100))
            sign = "+" if delta_c >= 0 else ""
            self.lbl_clean_pct.setText(f"Clarity Index: {clean_pct}% ({sign}{delta_c}%)")
        else:
            self.lbl_clean_pct.setText(f"Clarity Index: {clean_pct}%")
        self.lbl_sharp_pct.setText(f"Edge Crispness: {sharp_norm}% (Lap {cur.cv_metrics.laplacian_sharpness:.0f})")

        if not cur.defects and cur.clean_score >= 0.72:
            self.lbl_badge.setText("Clean")
            self.lbl_headline.setText("Strong Technical Baseline")
            self.lbl_plain.setText("No blocking compression, noise, or blur defects found. Safe for Creative Redesign.")
        elif cur.defects:
            names = ", ".join(d.defect_type.replace("_", " ") for d in cur.defects[:3])
            self.lbl_badge.setText(f"{len(cur.defects)} Finding(s)")
            self.lbl_headline.setText(f"Detected: {names.title()}")
            top_fix = cur.defects[0].recommended_operation
            self.lbl_plain.setText(
                f"Found {names} across {cur.patches_analyzed} sampled patches. "
                f"DesignQC can apply '{top_fix}' automatically or adapt safely for textured styles."
            )
        else:
            self.lbl_badge.setText("Mixed")
            self.lbl_headline.setText("Textured / Stylized Surface")
            self.lbl_plain.setText("Moderate surface detail detected; artistic texture toggles let you keep intentional grain or halftone.")


class _ScoreBarCanvas(QWidget):
    """QPainter 0-100 visual metric gauge list explaining refinement scores clearly."""

    def __init__(self) -> None:
        super().__init__()
        self._rows: list[tuple[str, float, str, str]] = []  # (label, 0..1 val, hint, color_hex)
        self.setMinimumHeight(148)
        self.setMaximumHeight(165)

    def set_metrics(self, ev: Any) -> None:
        if ev is None:
            self._rows = []
            self.update()
            return
        style_balance = float(max(0.0, min(1.0, 0.5 * ev.A + 0.5 * ev.L)))
        self._rows = [
            ("Technical Quality (Q)", float(ev.Q), "CNN & sharpness health", "#4CA874"),
            ("Visual Impact (V)", float(ev.V), "Depth, contrast & focal pop*", "#3E7CEE"),
            ("Structure Kept (Pc)", float(ev.P_content), "Subjects & text preserved", "#58A6FF"),
            ("Color & Contrast (C)", float(ev.C), "Harmony & readability*", "#9E8CFC"),
            ("Style & Layout Fit", style_balance, "Aesthetic & balance*", "#4CC3D9"),
        ]
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        painter.setPen(QPen(QColor("#2D3139"), 1))
        painter.setBrush(QColor("#17191D"))
        painter.drawRoundedRect(1, 1, w - 2, h - 2, 6, 6)

        if not self._rows:
            painter.setPen(QColor("#7E8594"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Run enhancement to visualize quality & creative score breakdown")
            painter.end()
            return

        pad_l = 132
        pad_r = 44
        top_y = 10
        row_h = max(24, (h - 24) // len(self._rows))
        bar_w = max(50, w - pad_l - pad_r)

        f_lbl = QFont("Segoe UI", 9)
        f_val = QFont("Segoe UI", 8, QFont.Weight.DemiBold)
        for idx, (label, val, _hint, hex_c) in enumerate(self._rows):
            ry = top_y + idx * row_h
            clamped = max(0.0, min(1.0, val))
            painter.setFont(f_lbl)
            painter.setPen(QColor("#CFD4DC"))
            painter.drawText(10, ry, pad_l - 16, row_h, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, label)

            track_y = ry + (row_h - 8) // 2
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#262A31"))
            painter.drawRoundedRect(pad_l, track_y, bar_w, 8, 4, 4)

            fill_w = max(3, int(round(bar_w * clamped))) if clamped > 0.01 else 0
            if fill_w:
                painter.setBrush(QColor(hex_c))
                painter.drawRoundedRect(pad_l, track_y, fill_w, 8, 4, 4)

            painter.setFont(f_val)
            painter.setPen(QColor("#E4E6EB"))
            painter.drawText(pad_l + bar_w + 8, ry, 34, row_h, Qt.AlignmentFlag.AlignVCenter, f"{int(round(clamped * 100))}")

        painter.setFont(QFont("Segoe UI", 7))
        painter.setPen(QColor("#7E8594"))
        painter.drawText(10, h - 6, "*Visual Impact, Color, and Balance are heuristic design estimates (0–100 scale); Q blends custom CNN + CV.")
        painter.end()


class ScoreBreakdownCard(QFrame):
    """Visual score card explaining S, Q, V, Pc, C, L, A and L1 visual change in plain English."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("ControlBar")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        head = QHBoxLayout()
        self.lbl_title = QLabel("Enhancement Scorecard")
        self.lbl_title.setStyleSheet("font-weight: 600; font-size: 13px; color: #F0F2F5;")
        self.lbl_total_badge = QLabel("Score: —")
        self.lbl_total_badge.setObjectName("ModePill")
        self.lbl_change_badge = QLabel("Shift: —")
        self.lbl_change_badge.setObjectName("ModePill")
        head.addWidget(self.lbl_title, stretch=1)
        head.addWidget(self.lbl_change_badge)
        head.addWidget(self.lbl_total_badge)
        lay.addLayout(head)

        self.canvas = _ScoreBarCanvas()
        lay.addWidget(self.canvas)

        self.lbl_takeaway = QLabel("Click any alternative on the left to inspect why its creative and quality scores ranked high.")
        self.lbl_takeaway.setObjectName("MutedHint")
        self.lbl_takeaway.setWordWrap(True)
        lay.addWidget(self.lbl_takeaway)

    def update_evaluation(self, ev: Any, candidate_label: str = "", detected_aesthetic: str | None = None) -> None:
        if ev is None:
            self.lbl_total_badge.setText("Score: —")
            self.lbl_change_badge.setText("Shift: —")
            self.canvas.set_metrics(None)
            return
        self.lbl_title.setText(candidate_label or "Enhancement Scorecard")
        self.lbl_total_badge.setText(f"Score {ev.total_score:.2f}")
        self.lbl_change_badge.setText(f"{ev.l1_drift * 100:.1f}% Visual Change")
        self.canvas.set_metrics(ev)
        aes_note = f" | Style: {detected_aesthetic}" if detected_aesthetic else ""
        if ev.is_original:
            self.lbl_takeaway.setText(f"Baseline unmodified artwork (100% original structure){aes_note}.")
        else:
            self.lbl_takeaway.setText(
                f"Preserved {ev.P_content * 100:.0f}% of subject & text structure while achieving {int(round(ev.V * 100))}/100 visual impact{aes_note}."
            )


class ArtDirectionPlanCard(QFrame):
    """Structured visual summary card for Art Direction Plan & What Changed."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("ControlBar")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(5)

        top = QHBoxLayout()
        self.lbl_head = QLabel("Art Direction Plan & Decisions")
        self.lbl_head.setStyleSheet("font-weight: 600; font-size: 13px; color: #F0F2F5;")
        self.lbl_strategy_pill = QLabel("Auto")
        self.lbl_strategy_pill.setObjectName("ModePill")
        top.addWidget(self.lbl_head, stretch=1)
        top.addWidget(self.lbl_strategy_pill)
        lay.addLayout(top)

        self._rows_box = QVBoxLayout()
        self._rows_box.setSpacing(4)
        lay.addLayout(self._rows_box)

    def update_plan(
        self,
        *,
        strategy_name: str,
        rows: list[tuple[str, str]],
    ) -> None:
        self.lbl_strategy_pill.setText(strategy_name)
        while self._rows_box.count():
            item = self._rows_box.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for tag, desc in rows:
            row_w = QWidget()
            rl = QHBoxLayout(row_w)
            rl.setContentsMargins(0, 1, 0, 1)
            rl.setSpacing(8)
            pill = QLabel(tag)
            pill.setStyleSheet(
                "background-color: #262A31; border: 1px solid #353A45; border-radius: 3px; "
                "color: #9EC0FF; padding: 2px 6px; font-size: 10px; font-weight: 600;"
            )
            pill.setFixedWidth(96)
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            txt = QLabel(desc)
            txt.setWordWrap(True)
            txt.setStyleSheet("color: #D2D6DF; font-size: 11px;")
            rl.addWidget(pill, alignment=Qt.AlignmentFlag.AlignTop)
            rl.addWidget(txt, stretch=1)
            self._rows_box.addWidget(row_w)
