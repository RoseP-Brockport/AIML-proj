"""Cohesive neutral dark charcoal studio stylesheet for DesignQC Studio."""

from __future__ import annotations

STUDIO_QSS = """
QMainWindow, QWidget {
    background-color: #1A1C20;
    color: #E4E6EB;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}

QLabel, QCheckBox {
    background-color: transparent;
}

QFrame#HeaderBar, QFrame#FooterBar {
    background-color: #141619;
    border-top: 1px solid #2A2D34;
    border-bottom: 1px solid #2A2D34;
}

QFrame#ControlBar {
    background-color: #202328;
    border: 1px solid #2D3139;
    border-radius: 6px;
}

QLabel#FileTitle {
    color: #F0F2F5;
    font-size: 13px;
    font-weight: 600;
}

QLabel#MutedHint {
    color: #9399A6;
    font-size: 11px;
}

QLabel#ModePill {
    background-color: #262A31;
    border: 1px solid #353A45;
    border-radius: 4px;
    color: #D2D6DF;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 600;
}

QGroupBox {
    background-color: #202328;
    border: 1px solid #2D3139;
    border-radius: 6px;
    margin-top: 14px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
    color: #CFD4DC;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    color: #A7ADB9;
    font-size: 11px;
}

QPushButton {
    background-color: #2B2F37;
    border: 1px solid #3B404B;
    border-radius: 5px;
    color: #E6E8EC;
    padding: 6px 12px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #343943;
    border-color: #4A5160;
}

QPushButton:pressed {
    background-color: #23272E;
}

QPushButton:disabled {
    background-color: #202227;
    border-color: #2A2D33;
    color: #5E6470;
}

QPushButton#CompactBtn {
    padding: 3px 6px;
    min-width: 24px;
}

QPushButton#PrimaryAction {
    background-color: #326EE6;
    border: 1px solid #417BF0;
    color: #FFFFFF;
    font-weight: 600;
    padding: 6px 14px;
}

QPushButton#PrimaryAction:hover {
    background-color: #3D79F2;
}

QPushButton#PrimaryAction:pressed {
    background-color: #285CC4;
}

QPushButton#PrimaryAction:disabled {
    background-color: #243352;
    border-color: #2B3B5E;
    color: #6B7B9C;
}

QComboBox, QSpinBox {
    background-color: #262A31;
    border: 1px solid #363B46;
    border-radius: 4px;
    padding: 4px 8px;
    color: #E4E6EB;
    min-height: 22px;
}

QComboBox:hover, QSpinBox:hover {
    border-color: #4B5261;
}

QComboBox::drop-down {
    border: none;
    width: 18px;
}

QComboBox QAbstractItemView {
    background-color: #23262D;
    border: 1px solid #3A404D;
    selection-background-color: #326EE6;
    selection-color: #FFFFFF;
}

QTabWidget::pane {
    border: 1px solid #2D3139;
    border-radius: 6px;
    background-color: #1E2126;
    top: -1px;
}

QTabBar::tab {
    background-color: #191B1F;
    border: 1px solid #2B2F37;
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    padding: 7px 13px;
    margin-right: 3px;
    color: #9399A6;
    font-weight: 500;
}

QTabBar::tab:selected {
    background-color: #1E2126;
    color: #F0F2F5;
    border-bottom: 2px solid #326EE6;
    font-weight: 600;
}

QTabBar::tab:hover:!selected {
    color: #CFD4DC;
    background-color: #202328;
}

QListWidget, QTextEdit, QTableWidget {
    background-color: #17191D;
    border: 1px solid #2B2F37;
    border-radius: 5px;
    color: #DCDFE6;
    padding: 4px;
}

QListWidget::item {
    padding: 6px 8px;
    border-radius: 4px;
    margin: 1px 0;
}

QListWidget::item:selected {
    background-color: #2B3B59;
    color: #FFFFFF;
}

QListWidget::item:hover:!selected {
    background-color: #23272F;
}

QHeaderView::section {
    background-color: #23262D;
    color: #A7ADB9;
    border: none;
    border-bottom: 1px solid #2F333D;
    padding: 5px 6px;
    font-size: 11px;
    font-weight: 600;
}

QScrollArea {
    background-color: #141619;
    border: 1px solid #2A2D34;
    border-radius: 6px;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #31353E;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #CFD4DC;
    border: 1px solid #1A1C20;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}

QSlider::handle:horizontal:hover {
    background: #FFFFFF;
}

QCheckBox {
    spacing: 6px;
    color: #D2D6DF;
}

QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 1px solid #484E5C;
    background-color: #22252A;
}

QCheckBox::indicator:checked {
    background-color: #326EE6;
    border-color: #417BF0;
}

QSplitter::handle {
    background-color: #262930;
    width: 3px;
}

QProgressBar {
    background-color: #262A31;
    border: 1px solid #343944;
    border-radius: 3px;
    height: 10px;
    text-align: center;
}

QProgressBar::chunk {
    background-color: #326EE6;
    border-radius: 2px;
}
"""
