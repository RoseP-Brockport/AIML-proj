"""Professional neutral studio PySide6 desktop companion for DesignQC Studio."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from designqc.adapters.photocraft import PhotoCraftClient
from designqc.analysis.composition import VALID_ROLES, infer_layer_roles
from designqc.classifier import (
    AestheticPrediction,
    DefectClassifierModel,
    TechnicalQualityReport,
    analyze_artwork_quality,
    detect_artwork_aesthetic,
    render_defect_heatmap,
)
from designqc.importers import SUPPORTED_EXTENSIONS, ArtworkDocument, ProcessingMode, export_artwork, import_artwork
from designqc.optimization import OperationSpec, RefinementResult, refine_artwork
from designqc.optimization.refiner import DEFAULT_CLASSIFIER_PATH, _apply_operations, _pick_filter_target_layer
from designqc.paths import find_photocraft_dir, get_app_dir, get_bundle_root
from designqc.planning import IntentPreferences
from designqc.planning.director import CREATIVE_STRATEGIES, OPERATING_MODES
from designqc.profiles import list_style_profiles, load_style_profile
from designqc.segmentation import ExtractionResult, build_extracted_photocraft_doc, extract_layers, extract_with_foreground_box
from designqc.ui.charts import (
    ArtDirectionPlanCard,
    DefectDistributionChart,
    QualitySummaryStrip,
    ScoreBreakdownCard,
)
from designqc.ui.theme import STUDIO_QSS
from designqc.ui.widgets import ComparisonViewportWidget

REPO_ROOT = get_bundle_root()
PHOTOCRAFT_GUI_EXE = find_photocraft_dir() / "photocraft.exe"
DEFAULT_WORK_ROOT = get_app_dir() / "designqc_work"


class _AnalyzeWorker(QObject):
    finished = Signal(object, bytes, object, object)  # doc, preview_bytes, qa, aesthetic
    failed = Signal(str)

    def __init__(self, source_path: Path, work_root: Path) -> None:
        super().__init__()
        self.source_path = source_path
        self.work_root = work_root
        self._client: PhotoCraftClient | None = None

    def run(self) -> None:
        try:
            self._client = PhotoCraftClient([self.source_path.parent], self.work_root)
            with self._client as pc:
                doc = import_artwork(
                    pc,
                    self.source_path,
                    work_dir=self.work_root / "inspect",
                    approve_high_memory=True,
                )
                preview_bytes = pc.render_preview(max_side=512, index=doc.doc_index)
                assert isinstance(preview_bytes, bytes)
                clf = DefectClassifierModel.load(DEFAULT_CLASSIFIER_PATH, backend="im2col")
                if doc.format_family in {"png", "jpeg"}:
                    with Image.open(doc.working_path) as im:
                        arr_rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
                else:
                    comp_dir = pc.allocate_temp_dir("inspect_comp")
                    comp_png = comp_dir / "_composite.png"
                    pc.export_png(comp_png, index=doc.doc_index)
                    with Image.open(comp_png) as im:
                        arr_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                qa = analyze_artwork_quality(arr_rgb, clf, max_patches=36)
                aesthetic = detect_artwork_aesthetic(arr_rgb)
                pc.close_document(index=doc.doc_index)
            self.finished.emit(doc, preview_bytes, qa, aesthetic)
        except Exception as exc:
            self.failed.emit(str(exc))

    def cancel(self) -> None:
        if self._client is not None:
            self._client.cancel()


class _RefineWorker(QObject):
    finished = Signal(object)  # RefinementResult
    failed = Signal(str)

    def __init__(
        self,
        source_path: Path,
        out_path: Path,
        editable_out: Path,
        manifest_out: Path,
        work_root: Path,
        *,
        style_id: str,
        strength: float,
        allow_effects: bool,
        allow_composition: bool,
        preferred_tier: str,
        optimizer_mode: str = "search",
        layer_roles: dict[int, str] | None = None,
        intent: IntentPreferences | None = None,
        operating_mode: str = "creative_redesign",
        strategy: str | None = None,
        allow_procedural: bool = True,
        allow_reuse: bool = True,
        force_composition: bool = False,
    ) -> None:
        super().__init__()
        self.source_path = source_path
        self.out_path = out_path
        self.editable_out = editable_out
        self.manifest_out = manifest_out
        self.work_root = work_root
        self.style_id = style_id
        self.strength = strength
        self.allow_effects = allow_effects
        self.allow_composition = allow_composition
        self.preferred_tier = preferred_tier
        self.optimizer_mode = optimizer_mode
        self.layer_roles = layer_roles
        self.intent = intent
        self.operating_mode = operating_mode
        self.strategy = strategy
        self.allow_procedural = allow_procedural
        self.allow_reuse = allow_reuse
        self.force_composition = force_composition
        self._client: PhotoCraftClient | None = None

    def run(self) -> None:
        try:
            self._client = PhotoCraftClient([self.source_path.parent, self.out_path.parent], self.work_root)
            with self._client as pc:
                res = refine_artwork(
                    pc,
                    self.source_path,
                    self.out_path,
                    editable_out_path=self.editable_out,
                    manifest_out_path=self.manifest_out,
                    budget="balanced",
                    strength=self.strength,
                    style_profile=self.style_id,
                    preferred_tier=self.preferred_tier,
                    allow_effects=self.allow_effects,
                    allow_composition=self.allow_composition,
                    approve_high_memory=True,
                    optimizer_mode=self.optimizer_mode,
                    layer_roles=self.layer_roles,
                    intent=self.intent,
                    operating_mode=self.operating_mode,
                    strategy=self.strategy,
                    allow_procedural=self.allow_procedural,
                    allow_reuse=self.allow_reuse,
                    force_composition=self.force_composition,
                )
            self.finished.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))

    def cancel(self) -> None:
        if self._client is not None:
            self._client.cancel()


def _scale_operation_intensity(op: OperationSpec, scale_pct: int) -> OperationSpec:
    """Scale key numeric intensity parameters of an OperationSpec proportionally."""
    factor = max(0.2, min(2.0, scale_pct / 100.0))
    if abs(factor - 1.0) < 1e-3:
        return op
    p = dict(op.params)
    for k in ("brightness", "contrast", "vibrance", "saturation"):
        if k in p:
            p[k] = int(round(float(p[k]) * factor))
    if "amount" in p and op.name in {"unsharpMask", "addNoise"}:
        p["amount"] = round(float(p["amount"]) * factor, 1)
    for k in ("intensity", "strength", "blend"):
        if k in p:
            upper = 1.25 if op.kind in {"lighting", "procedural", "reuse"} else 0.85
            p[k] = round(max(0.02, min(upper, float(p[k]) * factor)), 2)
    if op.name == "colorBalance":
        for ck in ("shadows", "midtones", "highlights"):
            if ck in p and isinstance(p[ck], list):
                p[ck] = [int(round(float(v) * factor)) for v in p[ck]]
    if "opacity" in p:
        p["opacity"] = round(max(10.0, min(95.0, float(p["opacity"]) * factor)), 1)
    return OperationSpec(op.kind, op.name, p, op.as_layer)


class _CustomPipelineWorker(QObject):
    """Apply user-edited operation sequence to a preview copy through PhotoCraft."""

    finished = Signal(bytes, list)  # preview_png_bytes, custom_ops
    failed = Signal(str)

    def __init__(self, source_path: Path, work_root: Path, ops: list[OperationSpec]) -> None:
        super().__init__()
        self.source_path = source_path
        self.work_root = work_root
        self.ops = ops
        self._client: PhotoCraftClient | None = None

    def run(self) -> None:
        try:
            self._client = PhotoCraftClient([self.source_path.parent], self.work_root)
            with self._client as pc:
                doc = import_artwork(pc, self.source_path, work_dir=self.work_root / "custom_edit", approve_high_memory=True)
                max_dim = max(doc.width, doc.height)
                proxy_scale = min(1.0, 512.0 / max(1, max_dim))
                if max_dim > 512:
                    pc.execute("image.imageSize", {"width": max(32, int(round(doc.width * proxy_scale))), "height": max(32, int(round(doc.height * proxy_scale)))})
                insp = pc.inspect_document(index=doc.doc_index)
                from designqc.importers.models import LayerRecord
                cur_layers = [LayerRecord.from_inspect_dict(item) for item in insp.get("layers", [])]
                orig_layers = doc.iter_layers()
                lmap = {o.id: c.id for o, c in zip(orig_layers, cur_layers)}
                scaled_ops = [op.scaled_for_proxy(proxy_scale) for op in self.ops]
                if doc.processing_mode == ProcessingMode.FLAT:
                    valid_layer_ids = {layer.id for layer in cur_layers}
                    safe_ops = []
                    for op in scaled_ops:
                        if op.kind == "transform":
                            layer_id = int(op.params["layer_id"])
                            mapped_id = lmap.get(layer_id, layer_id)
                            if mapped_id not in valid_layer_ids:
                                logging.warning("Skipping custom preview transform for missing layer %s", mapped_id)
                                continue
                        safe_ops.append(op)
                    scaled_ops = safe_ops
                fx_dir = pc.allocate_temp_dir("custom_fx")
                _apply_operations(
                    pc,
                    scaled_ops,
                    filter_target_layer_id=_pick_filter_target_layer(cur_layers),
                    layer_id_map=lmap,
                    scratch_dir=fx_dir,
                    doc_index=doc.doc_index,
                    step_tag="ui_edit",
                )
                preview_raw = pc.render_preview(max_side=512, index=doc.doc_index)
                assert isinstance(preview_raw, bytes)
                pc.close_document(index=doc.doc_index)
            self.finished.emit(preview_raw, self.ops)
        except Exception as exc:
            self.failed.emit(str(exc))

    def cancel(self) -> None:
        if self._client is not None:
            self._client.cancel()


class DesignQCWindow(QMainWindow):
    """Main desktop companion window for DesignQC Studio."""

    def __init__(self, initial_file: Path | None = None, work_root: Path = DEFAULT_WORK_ROOT) -> None:
        super().__init__()
        self.setWindowTitle("DesignQC Studio — Intelligent Design Quality & Creative Enhancement")
        self.resize(1320, 860)
        self.setAcceptDrops(True)

        self.work_root = Path(work_root).resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.current_source: Path | None = None
        self.current_doc: ArtworkDocument | None = None
        self.current_qa: TechnicalQualityReport | None = None
        self.current_aesthetic: AestheticPrediction | None = None
        self.current_orig_preview: bytes | None = None
        self.current_heatmap_preview: bytes | None = None
        self.current_result: RefinementResult | None = None
        self.current_extraction: ExtractionResult | None = None
        self.custom_ops_override: list[OperationSpec] | None = None
        self._current_ops: list[OperationSpec] = []
        self._worker_thread: QThread | None = None
        self._active_worker: Any = None

        self.setStyleSheet(STUDIO_QSS)
        self._build_ui()
        if initial_file is not None and initial_file.is_file():
            self.load_artwork(initial_file)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # 1. Clean Top Header Bar
        header = QFrame()
        header.setObjectName("HeaderBar")
        top_bar = QHBoxLayout(header)
        top_bar.setContentsMargins(14, 10, 14, 10)
        top_bar.setSpacing(10)

        self.btn_open = QPushButton("Open Artwork…")
        self.btn_open.clicked.connect(self._on_open_dialog)
        self.lbl_file = QLabel("Drop a PSD, .pcraft, PNG, or JPEG file anywhere to begin")
        self.lbl_file.setObjectName("FileTitle")
        self.lbl_workflow = QLabel("Import  ›  Analyze  ›  Enhance  ›  Compare  ›  Export")
        self.lbl_workflow.setObjectName("MutedHint")
        self.lbl_mode = QLabel("Mode: —")
        self.lbl_mode.setObjectName("ModePill")

        top_bar.addWidget(self.btn_open)
        top_bar.addWidget(self.lbl_file, stretch=1)
        top_bar.addWidget(self.lbl_workflow)
        top_bar.addWidget(self.lbl_mode)
        root_layout.addWidget(header)

        # Main Padded Content Container
        body = QWidget()
        body_l = QVBoxLayout(body)
        body_l.setContentsMargins(12, 10, 12, 10)
        body_l.setSpacing(10)

        # 2. Compact Primary Controls Bar (only high-value choices visible upfront)
        ctrl_frame = QFrame()
        ctrl_frame.setObjectName("ControlBar")
        ctrl_layout = QHBoxLayout(ctrl_frame)
        ctrl_layout.setContentsMargins(12, 8, 12, 8)
        ctrl_layout.setSpacing(10)

        ctrl_layout.addWidget(QLabel("Mode:"))
        self.combo_op_mode = QComboBox()
        for mid in ("creative_redesign", "professional_polish", "technical_repair", "experimental_art_direction"):
            m_cfg = OPERATING_MODES[mid]
            self.combo_op_mode.addItem(str(m_cfg.get("display_name", mid.replace("_", " ").title())), mid)
        self.combo_op_mode.setToolTip(
            "Creative Redesign (default noticeable upgrade), Prof. Polish (subtle depth), "
            "Technical Repair (clean defects only), or Experimental Art Direction"
        )
        ctrl_layout.addWidget(self.combo_op_mode)

        ctrl_layout.addWidget(QLabel("Style:"))
        self.combo_style = QComboBox()
        self.combo_style.addItem("Auto-Detect Aesthetic (CNN)", "auto")
        for pid in list_style_profiles():
            prof = load_style_profile(pid)
            self.combo_style.addItem(prof.display_name, pid)
        self.combo_style.setCurrentIndex(0)
        ctrl_layout.addWidget(self.combo_style)

        ctrl_layout.addWidget(QLabel("Intensity:"))
        self.slider_strength = QSlider(Qt.Orientation.Horizontal)
        self.slider_strength.setRange(10, 150)
        self.slider_strength.setValue(95)
        self.slider_strength.setMaximumWidth(130)
        self.lbl_strength = QLabel("0.95")
        self.lbl_strength.setMinimumWidth(30)
        self.slider_strength.valueChanged.connect(
            lambda v: self.lbl_strength.setText(f"{v / 100.0:.2f}")
        )
        ctrl_layout.addWidget(self.slider_strength)
        ctrl_layout.addWidget(self.lbl_strength)

        ctrl_layout.addStretch()

        self.btn_analyze = QPushButton("Re-Analyze")
        self.btn_analyze.setEnabled(False)
        self.btn_analyze.clicked.connect(self.run_analysis)

        self.btn_enhance = QPushButton("Run Mode")
        self.btn_enhance.setEnabled(False)
        self.btn_enhance.setToolTip("Optimize artwork using the selected Mode, Style, and Inspector options")
        self.btn_enhance.clicked.connect(lambda: self.run_refinement())

        self.btn_make_pop = QPushButton("Creative Enhancement")
        self.btn_make_pop.setObjectName("PrimaryAction")
        self.btn_make_pop.setEnabled(False)
        self.btn_make_pop.setToolTip(
            "Run focal-depth lighting, surface shading, procedural accents, and balanced creative redesign"
        )
        self.btn_make_pop.clicked.connect(self.run_make_it_pop)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_active_task)

        ctrl_layout.addWidget(self.btn_analyze)
        ctrl_layout.addWidget(self.btn_enhance)
        ctrl_layout.addWidget(self.btn_make_pop)
        ctrl_layout.addWidget(self.btn_cancel)
        body_l.addWidget(ctrl_frame)

        # 3. Main Workspace Splitter: Viewport + Alternatives (left) | 3-Tab Inspector (right)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        preview_pane = QWidget()
        prev_layout = QVBoxLayout(preview_pane)
        prev_layout.setContentsMargins(0, 0, 6, 0)
        prev_layout.setSpacing(8)

        self.viewport = ComparisonViewportWidget()
        self.lbl_orig_img = self.viewport.lbl_orig
        self.lbl_enh_img = self.viewport.lbl_enh
        prev_layout.addWidget(self.viewport, stretch=4)

        gallery_box = QGroupBox("Generated Alternatives (Click to Compare)")
        gal_l = QVBoxLayout(gallery_box)
        self.list_alternatives = QListWidget()
        self.list_alternatives.currentItemChanged.connect(self._on_alternative_selected)
        gal_l.addWidget(self.list_alternatives)
        prev_layout.addWidget(gallery_box, stretch=1)

        splitter.addWidget(preview_pane)

        # Tabbed Progressive Right Inspector
        self.inspector_tabs = QTabWidget()

        # --- Tab 0: Quality & Defects (Visual Graph + Plain-English Health) ---
        tab_quality = QWidget()
        q_lay = QVBoxLayout(tab_quality)
        q_lay.setContentsMargins(10, 10, 10, 10)
        q_lay.setSpacing(10)

        self.quality_summary = QualitySummaryStrip()
        q_lay.addWidget(self.quality_summary)

        self.defect_chart = DefectDistributionChart()
        q_lay.addWidget(self.defect_chart)

        hm_row = QHBoxLayout()
        self.chk_heatmap = QCheckBox("Show Defect Heatmap Overlay on Original")
        self.chk_heatmap.setEnabled(False)
        self.chk_heatmap.toggled.connect(self._refresh_orig_preview)
        hm_row.addWidget(self.chk_heatmap)
        hm_row.addStretch()
        q_lay.addLayout(hm_row)

        q_lay.addWidget(QLabel("Technical Findings & Details:"))
        self.txt_defect_report = QTextEdit()
        self.txt_defect_report.setReadOnly(True)
        q_lay.addWidget(self.txt_defect_report, stretch=1)
        self.inspector_tabs.addTab(tab_quality, "Quality Report")

        # --- Tab 1: Enhancement (Visual Scorecard + Structured Plan + Settings + Ops) ---
        tab_enhance = QWidget()
        e_lay = QVBoxLayout(tab_enhance)
        e_lay.setContentsMargins(10, 10, 10, 10)
        e_lay.setSpacing(8)

        self.score_card = ScoreBreakdownCard()
        e_lay.addWidget(self.score_card)

        self.plan_card = ArtDirectionPlanCard()
        e_lay.addWidget(self.plan_card)

        self.txt_mod_report = QTextEdit()
        self.txt_mod_report.setReadOnly(True)
        self.txt_mod_report.setMaximumHeight(92)
        e_lay.addWidget(self.txt_mod_report)

        adv_box = QGroupBox("Creative Direction / Artistic Preservation")
        adv_grid = QGridLayout(adv_box)
        adv_grid.setSpacing(6)

        adv_grid.addWidget(QLabel("Strategy:"), 0, 0)
        self.combo_strategy = QComboBox()
        self.combo_strategy.addItem("Auto Strategy (Plan-Guided)", "")
        for sid, sspec in CREATIVE_STRATEGIES.items():
            self.combo_strategy.addItem(sspec.display_name, sid)
        for tid, tname in (
            ("synthwave_transform", "Style Shift: Cyberpunk Neon Horizon"),
            ("blueprint_transform", "Style Shift: Technical Blueprint"),
            ("brutalist_transform", "Style Shift: Brutalist Stamp"),
            ("iridescent_transform", "Style Shift: Acid Iridescent Holo"),
            ("dreamcore_transform", "Style Shift: Dreamcore Painterly"),
            ("thermal_transform", "Style Shift: Thermal Infrared"),
        ):
            self.combo_strategy.addItem(tname, tid)
        adv_grid.addWidget(self.combo_strategy, 0, 1)

        adv_grid.addWidget(QLabel("Tier:"), 0, 2)
        self.combo_tier = QComboBox()
        self.combo_tier.addItem("Expressive (Bold & Unique)", "expressive")
        self.combo_tier.addItem("Balanced (Polished)", "balanced")
        self.combo_tier.addItem("Conservative (Subtle)", "conservative")
        adv_grid.addWidget(self.combo_tier, 0, 3)

        adv_grid.addWidget(QLabel("Search:"), 1, 0)
        self.combo_optimizer = QComboBox()
        self.combo_optimizer.addItem("Bounded Search", "search")
        self.combo_optimizer.addItem("Genetic Algorithm", "ga")
        adv_grid.addWidget(self.combo_optimizer, 1, 1)

        self.chk_effects = QCheckBox("Creative Effects")
        self.chk_effects.setChecked(True)
        self.chk_composition = QCheckBox("Composition Moves")
        self.chk_composition.setChecked(True)
        adv_grid.addWidget(self.chk_effects, 1, 2)
        adv_grid.addWidget(self.chk_composition, 1, 3)

        self.chk_procedural = QCheckBox("Procedural Graphics")
        self.chk_procedural.setChecked(True)
        self.chk_reuse = QCheckBox("Element Reuse")
        self.chk_reuse.setChecked(True)
        adv_grid.addWidget(self.chk_procedural, 2, 0, 1, 2)
        adv_grid.addWidget(self.chk_reuse, 2, 2)

        self.chk_force_composition = QCheckBox("Force Layout Move")
        self.chk_force_composition.setToolTip(
            "Force noticeable layer relocation/scaling on PSDs, or auto-extract & move subject on flat PNG/JPG artwork"
        )
        adv_grid.addWidget(self.chk_force_composition, 2, 3)

        self.chk_preserve_grain = QCheckBox("Keep Film Grain")
        self.chk_preserve_pixelation = QCheckBox("Keep Pixel Art Grid")
        self.chk_preserve_blur = QCheckBox("Keep Soft Focus")
        self.chk_preserve_faded = QCheckBox("Keep Muted Palette")
        adv_grid.addWidget(self.chk_preserve_grain, 3, 0, 1, 2)
        adv_grid.addWidget(self.chk_preserve_pixelation, 3, 2, 1, 2)
        adv_grid.addWidget(self.chk_preserve_blur, 4, 0, 1, 2)
        adv_grid.addWidget(self.chk_preserve_faded, 4, 2, 1, 2)
        e_lay.addWidget(adv_box)

        ops_box = QGroupBox("Fine-Tune Operations")
        ops_l = QVBoxLayout(ops_box)
        self.table_ops = QTableWidget(0, 4)
        self.table_ops.setHorizontalHeaderLabels(["Use", "Operation", "Intensity %", "Parameters"])
        self.table_ops.setColumnWidth(0, 40)
        self.table_ops.setColumnWidth(1, 130)
        self.table_ops.setColumnWidth(2, 78)
        self.table_ops.horizontalHeader().setStretchLastSection(True)
        self.table_ops.setMaximumHeight(135)
        self.btn_apply_ops = QPushButton("Apply Edited Operations")
        self.btn_apply_ops.setEnabled(False)
        self.btn_apply_ops.clicked.connect(self._on_apply_custom_ops)
        ops_l.addWidget(self.table_ops)
        ops_l.addWidget(self.btn_apply_ops)
        e_lay.addWidget(ops_box)
        self.inspector_tabs.addTab(tab_enhance, "Enhancement Controls")

        # --- Tab 2: Layers & Extraction ---
        tab_layers = QWidget()
        l_lay = QVBoxLayout(tab_layers)
        l_lay.setContentsMargins(10, 10, 10, 10)
        l_lay.setSpacing(10)

        roles_box = QGroupBox("Document Layer Roles (PSD / .pcraft)")
        roles_l = QVBoxLayout(roles_box)
        self.table_roles = QTableWidget(0, 3)
        self.table_roles.setHorizontalHeaderLabels(["Layer", "Kind", "Role"])
        self.table_roles.horizontalHeader().setStretchLastSection(True)
        roles_l.addWidget(self.table_roles)
        l_lay.addWidget(roles_box, stretch=1)

        exp_box = QGroupBox("Flat-Image Layer Extraction (Optional)")
        exp_l = QVBoxLayout(exp_box)
        exp_btns = QHBoxLayout()
        self.btn_extract = QPushButton("Extract Layers")
        self.btn_extract.setEnabled(False)
        self.btn_extract.clicked.connect(self.run_layer_extraction)
        self.btn_optimize_extracted = QPushButton("Enhance Extracted Layout")
        self.btn_optimize_extracted.setEnabled(False)
        self.btn_optimize_extracted.clicked.connect(self.run_extracted_refinement)
        exp_btns.addWidget(self.btn_extract)
        exp_btns.addWidget(self.btn_optimize_extracted)
        exp_l.addLayout(exp_btns)
        self.lbl_extract_status = QLabel("Available when a flat PNG or JPEG artwork is loaded.")
        self.lbl_extract_status.setObjectName("MutedHint")
        self.lbl_extract_status.setWordWrap(True)
        self.list_extracted = QListWidget()
        self.list_extracted.itemChanged.connect(self._on_extracted_item_toggled)
        exp_l.addWidget(self.lbl_extract_status)
        exp_l.addWidget(self.list_extracted)
        l_lay.addWidget(exp_box, stretch=1)
        self.inspector_tabs.addTab(tab_layers, "Layers / Extraction")

        splitter.addWidget(self.inspector_tabs)
        splitter.setSizes([800, 490])
        body_l.addWidget(splitter, stretch=1)
        root_layout.addWidget(body, stretch=1)

        # 4. Clean Bottom Export Footer Bar
        footer = QFrame()
        footer.setObjectName("FooterBar")
        bottom_bar = QHBoxLayout(footer)
        bottom_bar.setContentsMargins(14, 9, 14, 9)
        bottom_bar.setSpacing(10)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setMaximumWidth(140)
        self.progress.setVisible(False)
        self.lbl_status = QLabel("Ready. Open an artwork to inspect or enhance.")
        self.lbl_status.setObjectName("MutedHint")

        self.btn_export = QPushButton("Save Enhanced Image…")
        self.btn_export.setObjectName("PrimaryAction")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._on_export)

        self.btn_export_editable = QPushButton("Save Editable (.pcraft / .psd)…")
        self.btn_export_editable.setEnabled(False)
        self.btn_export_editable.clicked.connect(self._on_export_editable)

        self.btn_open_pc = QPushButton("Open in PhotoCraft")
        self.btn_open_pc.setEnabled(False)
        self.btn_open_pc.clicked.connect(self._on_open_in_photocraft)

        bottom_bar.addWidget(self.lbl_status, stretch=1)
        bottom_bar.addWidget(self.progress)
        bottom_bar.addWidget(self.btn_export)
        bottom_bar.addWidget(self.btn_export_editable)
        bottom_bar.addWidget(self.btn_open_pc)
        root_layout.addWidget(footer)

    # --- Drag & Drop ---

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in SUPPORTED_EXTENSIONS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.suffix.lower() in SUPPORTED_EXTENSIONS and p.is_file():
                self.load_artwork(p)
                break

    def _on_open_dialog(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Open Artwork",
            str(REPO_ROOT),
            "Artwork Files (*.psd *.pcraft *.png *.jpg *.jpeg)",
        )
        if path_str:
            self.load_artwork(Path(path_str))

    def load_artwork(self, path: Path) -> None:
        self.current_source = path.resolve()
        self.current_doc = None
        self.current_qa = None
        self.current_aesthetic = None
        self.current_orig_preview = None
        self.current_heatmap_preview = None
        self.current_result = None
        self.current_extraction = None
        self.custom_ops_override = None
        self._current_ops = []
        self.chk_heatmap.setChecked(False)
        self.chk_heatmap.setEnabled(False)
        self.table_roles.setRowCount(0)
        self.table_ops.setRowCount(0)
        self.btn_apply_ops.setEnabled(False)
        self.score_card.update_evaluation(None)
        self.plan_card.update_plan(strategy_name="Auto", rows=[])
        self.viewport.clear_protected_regions()
        self.viewport.set_original_bytes(None)
        self.viewport.set_enhanced_bytes(None)
        self.list_alternatives.clear()
        self.list_extracted.clear()
        self.btn_extract.setEnabled(False)
        self.btn_optimize_extracted.setEnabled(False)
        self.lbl_extract_status.setText("Available when a flat PNG or JPEG artwork is loaded.")
        self.quality_summary.update_reports(None, None)
        self.defect_chart.set_reports(None, None)
        self.txt_defect_report.clear()
        self.txt_mod_report.clear()
        self.btn_export.setEnabled(False)
        self.btn_export_editable.setEnabled(False)
        self.btn_open_pc.setEnabled(False)
        self.lbl_file.setText(self.current_source.name)
        self.lbl_file.setToolTip(str(self.current_source))
        self.btn_analyze.setEnabled(True)
        self.btn_enhance.setEnabled(True)
        self.btn_make_pop.setEnabled(True)
        self.inspector_tabs.setCurrentIndex(0)
        self.run_analysis()

    def _set_busy(self, busy: bool, msg: str) -> None:
        self.progress.setVisible(busy)
        self.lbl_status.setText(msg)
        self.btn_open.setEnabled(not busy)
        self.btn_analyze.setEnabled((not busy) and self.current_source is not None)
        self.btn_enhance.setEnabled((not busy) and self.current_source is not None)
        self.btn_make_pop.setEnabled((not busy) and self.current_source is not None)
        self.btn_cancel.setEnabled(busy)

    def cancel_active_task(self) -> None:
        if self._active_worker is not None:
            self._active_worker.cancel()
        self.lbl_status.setText("Cancelling active PhotoCraft task…")

    def run_analysis(self) -> None:
        if self.current_source is None or self._worker_thread is not None:
            return
        self._set_busy(True, "Importing and analyzing artwork quality…")
        thread = QThread(self)
        worker = _AnalyzeWorker(self.current_source, self.work_root)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_analysis_done)
        worker.failed.connect(self._on_worker_error)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._cleanup_thread)
        self._worker_thread = thread
        self._active_worker = worker
        thread.start()

    def _on_analysis_done(
        self,
        doc: ArtworkDocument,
        preview_bytes: bytes,
        qa: TechnicalQualityReport,
        aesthetic: AestheticPrediction | None = None,
    ) -> None:
        self.current_doc = doc
        self.current_qa = qa
        self.current_aesthetic = aesthetic
        self.current_orig_preview = preview_bytes
        self.current_heatmap_preview = render_defect_heatmap(preview_bytes, qa)
        self.chk_heatmap.setEnabled(True)
        self._refresh_orig_preview()
        is_layered = doc.processing_mode == ProcessingMode.LAYERED
        trans_txt = " | Transparent" if doc.has_transparency else ""
        self.lbl_mode.setText(
            f"Mode: {'A — Layered' if is_layered else 'B — Flat'} ({doc.width}×{doc.height}, {len(doc.layers)} layer(s){trans_txt})"
        )
        self.chk_composition.setEnabled(is_layered)
        if not is_layered:
            self.chk_composition.setChecked(False)
        self.btn_extract.setEnabled(not is_layered)
        self._populate_layer_roles(doc)
        self.quality_summary.update_reports(qa, None)
        self.defect_chart.set_reports(qa, None)
        aes_note = ""
        if aesthetic is not None:
            aes_note = (
                f"\nDetected Aesthetic (CNN+CV): {aesthetic.display_name} ({aesthetic.confidence*100:.0f}%)"
                + (f" — {'; '.join(aesthetic.visual_cues)}" if aesthetic.visual_cues else "")
            )
            existing = self.quality_summary.lbl_badge.text()
            short_style = aesthetic.display_name.split('/')[0].strip()
            self.quality_summary.lbl_badge.setText(f"{existing} · {short_style}")
        self.txt_defect_report.setPlainText(self._format_qa_report(qa) + aes_note)
        self.lbl_status.setText(
            f"Analysis complete ({aesthetic.display_name if aesthetic else 'Ready'}). Click Creative Enhancement to refine."
        )

    def _refresh_orig_preview(self) -> None:
        raw = self.current_heatmap_preview if self.chk_heatmap.isChecked() else self.current_orig_preview
        self.viewport.set_original_bytes(raw)

    def _build_intent_preferences(self) -> IntentPreferences:
        prot: tuple[tuple[int, int, int, int], ...] = ()
        if self.current_doc is not None:
            prot = self.viewport.get_pixel_protected_regions(self.current_doc.width, self.current_doc.height)
        return IntentPreferences(
            preserve_grain=self.chk_preserve_grain.isChecked(),
            preserve_pixelation=self.chk_preserve_pixelation.isChecked(),
            preserve_blur=self.chk_preserve_blur.isChecked(),
            preserve_faded_colors=self.chk_preserve_faded.isChecked(),
            protected_regions=prot,
        )

    def _populate_layer_roles(self, doc: ArtworkDocument) -> None:
        layers = doc.iter_layers()
        inferred = infer_layer_roles(layers, doc.width, doc.height)
        self.table_roles.setRowCount(len(layers))
        role_choices = sorted(VALID_ROLES)
        for row, layer in enumerate(layers):
            name_item = QTableWidgetItem(layer.name or f"Layer {layer.id}")
            name_item.setData(Qt.ItemDataRole.UserRole, layer.id)
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            kind_item = QTableWidgetItem(layer.kind)
            kind_item.setFlags(kind_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            combo = QComboBox()
            for r in role_choices:
                combo.addItem(r, r)
            cur_role = inferred.get(layer.id, "locked")
            idx = combo.findData(cur_role)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            self.table_roles.setItem(row, 0, name_item)
            self.table_roles.setItem(row, 1, kind_item)
            self.table_roles.setCellWidget(row, 2, combo)

    def _collect_layer_roles(self) -> dict[int, str] | None:
        if self.table_roles.rowCount() == 0:
            return None
        roles: dict[int, str] = {}
        for row in range(self.table_roles.rowCount()):
            item = self.table_roles.item(row, 0)
            combo = self.table_roles.cellWidget(row, 2)
            if item is not None and isinstance(combo, QComboBox):
                lid = item.data(Qt.ItemDataRole.UserRole)
                roles[int(lid)] = str(combo.currentData())
        return roles

    def run_layer_extraction(self) -> None:
        if self.current_source is None:
            return
        ex_dir = self.work_root / "extracted" / self.current_source.stem
        subj_box = (
            self.viewport.get_pixel_subject_box(self.current_doc.width, self.current_doc.height)
            if self.current_doc is not None
            else None
        )
        if subj_box is not None:
            res = extract_with_foreground_box(self.current_source, ex_dir, fg_box=subj_box)
        else:
            res = extract_layers(self.current_source, ex_dir, allow_complex_background=True)
        self.current_extraction = res
        self.list_extracted.blockSignals(True)
        self.list_extracted.clear()
        for obj in res.objects:
            item = QListWidgetItem(
                f"{obj.name} [{obj.role}] bounds={obj.bounds} contrast={obj.boundary_score:.1f}"
            )
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if obj.approved else Qt.CheckState.Unchecked)
            item.setData(Qt.ItemDataRole.UserRole, obj.object_id)
            self.list_extracted.addItem(item)
        self.list_extracted.blockSignals(False)

        if res.safety.reposition_safe:
            warn_txt = f" | Caution: {res.safety.experimental_warning}" if res.safety.experimental_warning else ""
            self.lbl_extract_status.setText(
                f"Extracted {len(res.objects)} layer(s) ({res.safety.method}).{warn_txt}"
            )
            self.btn_optimize_extracted.setEnabled(len(res.objects) > 0)
        else:
            self.lbl_extract_status.setText(
                f"Extraction unsafe for repositioning: {res.safety.rejection_reason}"
            )
            self.btn_optimize_extracted.setEnabled(False)

    def _on_extracted_item_toggled(self, item: QListWidgetItem) -> None:
        if self.current_extraction is None:
            return
        oid = item.data(Qt.ItemDataRole.UserRole)
        checked = item.checkState() == Qt.CheckState.Checked
        for obj in self.current_extraction.objects:
            if obj.object_id == oid:
                obj.approved = checked
        has_approved = any(o.approved for o in self.current_extraction.objects)
        self.btn_optimize_extracted.setEnabled(
            self.current_extraction.safety.reposition_safe and has_approved
        )

    def run_extracted_refinement(self) -> None:
        if self.current_extraction is None or not self.current_extraction.safety.reposition_safe:
            return
        session_dir = self.work_root / "ui_session"
        session_dir.mkdir(parents=True, exist_ok=True)
        layered_pcraft = session_dir / f"{self.current_extraction.source_path.stem}_extracted.pcraft"
        out_png = session_dir / f"{self.current_extraction.source_path.stem}_extracted_refined.png"
        ed_pcraft = session_dir / f"{self.current_extraction.source_path.stem}_extracted_refined.pcraft"
        man_path = session_dir / f"{self.current_extraction.source_path.stem}_extracted_manifest.json"
        ex_dir = self.work_root / "extracted" / self.current_extraction.source_path.stem

        style_id = str(self.combo_style.currentData())
        strength = self.slider_strength.value() / 100.0
        with PhotoCraftClient([ex_dir, session_dir], self.work_root) as pc:
            _doc, roles = build_extracted_photocraft_doc(pc, self.current_extraction, layered_pcraft)
            pc.close_document()
            res = refine_artwork(
                pc,
                layered_pcraft,
                out_png,
                editable_out_path=ed_pcraft,
                manifest_out_path=man_path,
                budget="balanced",
                strength=strength,
                style_profile=style_id,
                preferred_tier=str(self.combo_tier.currentData()),
                allow_effects=self.chk_effects.isChecked(),
                allow_composition=True,
                layer_roles=roles,
                intent=self._build_intent_preferences(),
                operating_mode=str(self.combo_op_mode.currentData() or "creative_redesign"),
                strategy=str(self.combo_strategy.currentData() or "") or None,
                allow_procedural=self.chk_procedural.isChecked(),
                allow_reuse=self.chk_reuse.isChecked(),
            )
        self._on_refinement_done(res)

    def run_make_it_pop(self) -> None:
        """One-click Creative Enhancement prioritizing focal depth, lighting, and graphic layers."""
        idx = self.combo_op_mode.findData("creative_redesign")
        if idx >= 0:
            self.combo_op_mode.setCurrentIndex(idx)
        if self.slider_strength.value() < 90:
            self.slider_strength.setValue(95)
        self.chk_effects.setChecked(True)
        self.chk_procedural.setChecked(True)
        self.chk_reuse.setChecked(True)
        chosen_strat = str(self.combo_strategy.currentData() or "") or "material_lighting"
        self.run_refinement(override_mode="creative_redesign", override_strategy=chosen_strat)

    def run_refinement(
        self,
        *,
        override_mode: str | None = None,
        override_strategy: str | None = None,
    ) -> None:
        if self.current_source is None or self._worker_thread is not None:
            return
        op_mode = override_mode or str(self.combo_op_mode.currentData() or "creative_redesign")
        strat = override_strategy if override_strategy is not None else (str(self.combo_strategy.currentData() or "") or None)
        self._set_busy(True, f"Running {op_mode.replace('_', ' ')} with PhotoCraft + CNN…")
        session_dir = self.work_root / "ui_session"
        session_dir.mkdir(parents=True, exist_ok=True)
        ext = self.current_source.suffix.lower()
        out_ext = ".png" if ext not in {".jpg", ".jpeg", ".psd", ".pcraft"} else ext
        out_path = session_dir / f"{self.current_source.stem}_refined{out_ext}"
        ed_path = session_dir / f"{self.current_source.stem}_editable.pcraft"
        man_path = session_dir / f"{self.current_source.stem}_manifest.json"

        style_id = str(self.combo_style.currentData())
        strength = self.slider_strength.value() / 100.0
        thread = QThread(self)
        worker = _RefineWorker(
            self.current_source,
            out_path,
            ed_path,
            man_path,
            self.work_root,
            style_id=style_id,
            strength=strength,
            allow_effects=self.chk_effects.isChecked(),
            allow_composition=self.chk_composition.isChecked() or self.chk_force_composition.isChecked(),
            preferred_tier=str(self.combo_tier.currentData()),
            optimizer_mode=str(self.combo_optimizer.currentData()),
            layer_roles=self._collect_layer_roles(),
            intent=self._build_intent_preferences(),
            operating_mode=op_mode,
            strategy=strat,
            allow_procedural=self.chk_procedural.isChecked(),
            allow_reuse=self.chk_reuse.isChecked(),
            force_composition=self.chk_force_composition.isChecked(),
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_refinement_done)
        worker.failed.connect(self._on_worker_error)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._cleanup_thread)
        self._worker_thread = thread
        self._active_worker = worker
        thread.start()

    def _on_refinement_done(self, res: RefinementResult) -> None:
        self.current_result = res
        self.quality_summary.update_reports(res.initial_qa, res.final_qa)
        self.defect_chart.set_reports(res.initial_qa, res.final_qa)
        self.txt_defect_report.setPlainText(self._format_qa_report(res.initial_qa, res.final_qa))
        self.list_alternatives.clear()

        orig_item = QListWidgetItem(
            f"Original — Unchanged baseline (Score {res.all_evaluations[0].total_score:.3f})"
        )
        orig_item.setData(Qt.ItemDataRole.UserRole, ("original", None))
        self.list_alternatives.addItem(orig_item)

        selected_row = 0
        for idx, alt in enumerate(res.alternatives, start=1):
            ev = alt.evaluation
            txt = (
                f"{alt.tier.title()} — {alt.candidate.label}  "
                f"({ev.l1_drift*100:.1f}% change | Score {ev.total_score:.3f})"
            )
            item = QListWidgetItem(txt)
            item.setData(Qt.ItemDataRole.UserRole, (alt.tier, alt))
            self.list_alternatives.addItem(item)
            if alt.candidate.candidate_id == res.selected_candidate.candidate_id:
                selected_row = idx

        self.list_alternatives.setCurrentRow(selected_row)
        self.btn_export.setEnabled(True)
        self.btn_export_editable.setEnabled(True)
        self.btn_open_pc.setEnabled(PHOTOCRAFT_GUI_EXE.is_file())
        self.inspector_tabs.setCurrentIndex(1)
        self.lbl_status.setText(
            f"Done in {res.latency_s:.2f}s — Selected: {res.selected_candidate.label}. Ready to save or inspect."
        )

    def _populate_ops_inspector(self, ops: list[OperationSpec]) -> None:
        self._current_ops = list(ops)
        self.table_ops.setRowCount(len(ops))
        for row, op in enumerate(ops):
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            chk.setCheckState(Qt.CheckState.Checked)
            name_it = QTableWidgetItem(f"{op.name} ({op.kind})")
            name_it.setFlags(name_it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            spin = QSpinBox()
            spin.setRange(25, 175)
            spin.setValue(100)
            spin.setSingleStep(10)
            param_it = QTableWidgetItem(str(op.params))
            param_it.setFlags(param_it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table_ops.setItem(row, 0, chk)
            self.table_ops.setItem(row, 1, name_it)
            self.table_ops.setCellWidget(row, 2, spin)
            self.table_ops.setItem(row, 3, param_it)
        self.btn_apply_ops.setEnabled(len(ops) > 0)

    def _collect_edited_ops(self) -> list[OperationSpec]:
        out: list[OperationSpec] = []
        for row, op in enumerate(self._current_ops):
            chk = self.table_ops.item(row, 0)
            if chk is not None and chk.checkState() != Qt.CheckState.Checked:
                continue
            spin = self.table_ops.cellWidget(row, 2)
            pct = spin.value() if isinstance(spin, QSpinBox) else 100
            out.append(_scale_operation_intensity(op, pct))
        return out

    def _on_apply_custom_ops(self) -> None:
        if self.current_source is None or self._worker_thread is not None:
            return
        edited = self._collect_edited_ops()
        self._set_busy(True, f"Applying {len(edited)} edited operation(s)…")
        thread = QThread(self)
        worker = _CustomPipelineWorker(self.current_source, self.work_root, edited)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_custom_ops_done)
        worker.failed.connect(self._on_worker_error)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._cleanup_thread)
        self._worker_thread = thread
        self._active_worker = worker
        thread.start()

    def _on_custom_ops_done(self, preview_raw: bytes, ops: list[OperationSpec]) -> None:
        self.custom_ops_override = list(ops)
        self.viewport.set_enhanced_bytes(preview_raw)
        self.lbl_status.setText(f"Applied custom pipeline ({len(ops)} active operation(s)).")

    def _on_alternative_selected(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        if current is None or self.current_result is None:
            return
        self.custom_ops_override = None
        tier, alt = current.data(Qt.ItemDataRole.UserRole)
        if tier == "original":
            self.viewport.set_enhanced_bytes(self.current_orig_preview)
            self._populate_ops_inspector([])
            orig_ev = self.current_result.all_evaluations[0]
            aes_name = self.current_result.detected_aesthetic.display_name if self.current_result.detected_aesthetic else None
            self.score_card.update_evaluation(orig_ev, "Original Baseline", detected_aesthetic=aes_name)
            plan_rows: list[tuple[str, str]] = []
            if self.current_result.plan is not None:
                plan_rows.append(("Summary", "; ".join(self.current_result.plan.artwork_summary)))
            if self.current_result.detected_aesthetic is not None:
                da = self.current_result.detected_aesthetic
                plan_rows.append(("Detected Style", f"{da.display_name} ({da.confidence*100:.0f}% confidence)"))
            plan_rows.append(("State", "No changes applied — showing original unmodified artwork."))
            self.plan_card.update_plan(strategy_name="Original", rows=plan_rows)

            lines = ["Original artwork (no modifications applied)."]
            if self.current_result.plan is not None:
                pl = self.current_result.plan
                lines.append("")
                lines.append(f"Plan Summary: {'; '.join(pl.artwork_summary)}")
                if pl.blocked_operations:
                    lines.append("Protected/Blocked: " + "; ".join(f"{k}: {v}" for k, v in pl.blocked_operations.items()))
                if self.current_result.decision_explanations:
                    lines.append("")
                    lines.append("Decision Notes:")
                    lines.extend(f"  • {r}" for r in self.current_result.decision_explanations)
            self.txt_mod_report.setPlainText("\n".join(lines))
            return

        if alt.preview_png:
            self.viewport.set_enhanced_bytes(alt.preview_png)
        elif (
            self.current_result.output_path.is_file()
            and self.current_result.output_path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ):
            self.viewport.set_enhanced_bytes(self.current_result.output_path.read_bytes())
        self._populate_ops_inspector(alt.candidate.operations)

        ev = alt.evaluation
        aes_name = self.current_result.detected_aesthetic.display_name if self.current_result.detected_aesthetic else None
        self.score_card.update_evaluation(ev, f"{alt.tier.title()} — {alt.candidate.label}", detected_aesthetic=aes_name)

        plan_rows = []
        if self.current_result.detected_aesthetic is not None:
            da = self.current_result.detected_aesthetic
            plan_rows.append(("Detected Style", f"{da.display_name} ({da.confidence*100:.0f}%) -> Profile '{self.current_result.style_profile_id}'"))
        if self.current_result.direction_plan is not None:
            dp = self.current_result.direction_plan
            plan_rows.append(("Focal", dp.focal_action))
            plan_rows.append(("Lighting", dp.lighting_action))
            plan_rows.append(("Background", dp.background_action))
            plan_rows.append(("Typography", dp.typography_action))
        if self.current_result.forced_composition_used:
            plan_rows.append(("Layout Move", "Force Composition actively relocated/scaled subject & secondary balance."))
        if ev.reasons:
            plan_rows.append(("What Changed", "; ".join(ev.reasons[:2])))
        self.plan_card.update_plan(strategy_name=alt.candidate.strategy.replace("_", " ").title(), rows=plan_rows[:6])

        ops_lines = [
            f"• {op.name} ({op.kind}): {op.params}" for op in alt.candidate.operations
        ]
        rep = [
            f"Selected Design: {alt.tier.title()} — {alt.candidate.label} (Mode: {ev.operating_mode})",
            f"Creative Goal: {alt.candidate.rationale}",
            (
                f"Metrics -> Quality Q={ev.Q:.3f} (CNN+CV) | Visual Impact V={ev.V:.3f} | "
                f"Structure Kept Pc={ev.P_content*100:.0f}% | Visual Shift={ev.l1_drift*100:.1f}% | Total S={ev.total_score:.3f}"
            ),
        ]
        if self.current_result.direction_plan is not None:
            dp = self.current_result.direction_plan
            rep.append(f"Art Direction Plan ({dp.operating_mode} -> {dp.selected_strategy}):")
        if self.current_result.plan is not None:
            pl = self.current_result.plan
            rep.append(f"Plan Summary: {'; '.join(pl.artwork_summary)}")
            if pl.blocked_operations:
                rep.append("Protected/Blocked: " + "; ".join(f"{k}: {v}" for k, v in pl.blocked_operations.items()))
        if ev.reasons:
            rep.append("Why Chosen: " + " | ".join(ev.reasons))
        rep.append("Operations: " + (", ".join(ops_lines) if ops_lines else "None"))
        self.txt_mod_report.setPlainText("\n".join(rep))

    def export_enhanced_to_path(
        self,
        target: str | Path,
        *,
        allow_transparency_loss: bool = False,
        interactive: bool = False,
    ) -> Path:
        """Render or copy the selected enhancement reliably to ANY local path via staged PhotoCraft export."""
        if self.current_result is None or self.current_source is None:
            raise RuntimeError("No enhancement result is ready to export.")

        dest = Path(target).resolve()
        if dest == self.current_source:
            raise ValueError("Cannot overwrite the original source artwork.")
        dest.parent.mkdir(parents=True, exist_ok=True)

        stage_dir = self.work_root / "export_stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        ext = dest.suffix.lower() or ".png"
        staged_file = stage_dir / f"{self.current_source.stem}_export{ext}"

        cur_item = self.list_alternatives.currentItem()
        chosen_tier = "selected"
        chosen_alt = None
        if cur_item is not None:
            chosen_tier, chosen_alt = cur_item.data(Qt.ItemDataRole.UserRole)

        is_selected_result = (
            self.custom_ops_override is None
            and chosen_tier != "original"
            and (chosen_alt is None or chosen_alt.candidate.candidate_id == self.current_result.selected_candidate.candidate_id)
        )
        editable_path = self.current_result.editable_path
        use_editable_result = (
            is_selected_result
            and self.current_result.forced_composition_used
            and editable_path is not None
            and editable_path.is_file()
        )

        # Fast path when saving unmodified result in matching format
        if is_selected_result and not use_editable_result:
            if ext in {".pcraft"} and self.current_result.editable_path and self.current_result.editable_path.is_file():
                shutil.copy2(self.current_result.editable_path, dest)
                return dest
            if ext == self.current_result.output_path.suffix.lower() and self.current_result.output_path.is_file():
                shutil.copy2(self.current_result.output_path, dest)
                return dest

        ops_to_apply: list[OperationSpec]
        if use_editable_result:
            # The saved project already contains the promoted layers and selected edits.
            ops_to_apply = []
        elif self.custom_ops_override is not None:
            ops_to_apply = list(self.custom_ops_override)
        elif chosen_tier == "original":
            ops_to_apply = []
        elif chosen_alt is not None:
            ops_to_apply = list(chosen_alt.candidate.operations)
        else:
            ops_to_apply = list(self.current_result.selected_candidate.operations)

        # Always pass work_root as PhotoCraft write_root, then atomically copy staged_file -> dest
        doc_work_dir = stage_dir / "doc_work"
        shutil.rmtree(doc_work_dir, ignore_errors=True)
        export_source = editable_path if use_editable_result else self.current_source
        with PhotoCraftClient([self.current_source.parent, export_source.parent, stage_dir], self.work_root) as pc:
            doc = import_artwork(
                pc,
                export_source,
                work_dir=doc_work_dir,
                approve_high_memory=True,
            )
            if doc.processing_mode == ProcessingMode.FLAT:
                valid_layer_ids = {layer.id for layer in doc.iter_layers()}
                safe_ops = []
                for op in ops_to_apply:
                    if op.kind == "transform" and int(op.params["layer_id"]) not in valid_layer_ids:
                        logging.warning("Skipping export transform for missing layer %s", op.params["layer_id"])
                        continue
                    safe_ops.append(op)
                ops_to_apply = safe_ops
            if ops_to_apply:
                rm = None
                if any(o.kind in {"lighting", "procedural", "reuse"} for o in ops_to_apply):
                    from designqc.analysis.regions import build_region_map
                    from designqc.optimization.refiner import _read_highres_rgb

                    rm = build_region_map(
                        _read_highres_rgb(pc, doc),
                        layers=doc.iter_layers(),
                    )
                fx_dir = pc.allocate_temp_dir("export_fx")
                _apply_operations(
                    pc,
                    ops_to_apply,
                    filter_target_layer_id=_pick_filter_target_layer(doc.iter_layers()),
                    layer_id_map=None,
                    scratch_dir=fx_dir,
                    doc_index=doc.doc_index,
                    step_tag="export",
                    region_map=rm,
                )
            exp = export_artwork(
                pc,
                doc,
                staged_file,
                quality=92,
                allow_transparency_loss=allow_transparency_loss,
            )
            pc.close_document(index=doc.doc_index)
            shutil.copy2(exp.output_path, dest)
        shutil.rmtree(doc_work_dir, ignore_errors=True)

        if not dest.is_file() or dest.stat().st_size == 0:
            raise RuntimeError(f"Export did not create output file at {dest}")

        self.lbl_status.setText(f"Saved to {dest}")
        if interactive:
            QMessageBox.information(self, "Export Complete", f"Saved enhanced file to:\n{dest}")
        return dest

    def _run_save_dialog(self, *, editable_only: bool) -> None:
        if self.current_result is None or self.current_source is None:
            return
        if editable_only:
            default_name = f"{self.current_source.stem}_enhanced_editable.pcraft"
            filt = "PhotoCraft Layered (*.pcraft);;Photoshop PSD (*.psd)"
            title = "Save Editable Layered Project"
        else:
            default_name = f"{self.current_source.stem}_enhanced.png"
            filt = "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;Photoshop PSD (*.psd);;PhotoCraft (*.pcraft)"
            title = "Save Enhanced Artwork"

        out_str, _ = QFileDialog.getSaveFileName(
            self,
            title,
            str(self.current_source.with_name(default_name)),
            filt,
        )
        if not out_str:
            return
        target = Path(out_str).resolve()
        if target == self.current_source:
            QMessageBox.warning(self, "Protected Source", "Cannot overwrite the original source artwork.")
            return

        allow_alpha_loss = False
        if self.current_doc and self.current_doc.has_transparency and target.suffix.lower() in {".jpg", ".jpeg"}:
            ans = QMessageBox.question(
                self,
                "Transparency Warning",
                "JPEG does not support transparency; transparent areas will be flattened. Continue?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
            allow_alpha_loss = True

        self.lbl_status.setText(f"Saving to {target.name}…")
        try:
            saved = self.export_enhanced_to_path(
                target,
                allow_transparency_loss=allow_alpha_loss,
                interactive=True,
            )
            self.lbl_status.setText(f"Saved cleanly to {saved}")
        except Exception as exc:
            self.lbl_status.setText(f"Export failed: {exc}")
            QMessageBox.critical(self, "Export Failed", f"Could not save artwork:\n\n{exc}")

    def _on_export(self) -> None:
        self._run_save_dialog(editable_only=False)

    def _on_export_editable(self) -> None:
        self._run_save_dialog(editable_only=True)

    def _on_open_in_photocraft(self) -> None:
        if self.current_result is None or not PHOTOCRAFT_GUI_EXE.is_file():
            return
        target = self.current_result.editable_path or self.current_result.output_path
        subprocess.Popen([str(PHOTOCRAFT_GUI_EXE), str(target)])

    def _on_worker_error(self, msg: str) -> None:
        self.lbl_status.setText(f"Error / Cancelled: {msg}")

    def _cleanup_thread(self) -> None:
        self._set_busy(False, self.lbl_status.text())
        if self._worker_thread is not None:
            self._worker_thread.deleteLater()
            self._worker_thread = None
        self._active_worker = None

    @staticmethod
    def _format_qa_report(
        initial: TechnicalQualityReport, final: TechnicalQualityReport | None = None
    ) -> str:
        lines = [
            f"Resolution: {initial.image_size[0]}×{initial.image_size[1]} px | Sampled patches: {initial.patches_analyzed}",
            f"CNN Clean Score (calibrated): {initial.clean_score:.3f}",
            f"Edge Crispness (Laplacian): {initial.cv_metrics.laplacian_sharpness:.1f} | Noise est: {initial.cv_metrics.noise_sigma_est:.2f} | Compression: {initial.cv_metrics.jpeg_blockiness:.2f}",
            f"Contrast RMS: {initial.cv_metrics.contrast_rms:.1f} | Dynamic Range (P5–P95): {initial.cv_metrics.dynamic_range_p5_p95:.1f}",
            "Detected Issues:",
        ]
        if initial.defects:
            for d in initial.defects:
                lines.append(
                    f"  • {d.defect_type.replace('_', ' ').title()} ({d.severity} severity, "
                    f"{d.patch_count}/{initial.patches_analyzed} patches, cal={d.mean_calibrated_prob:.2f}) -> Suggested: {d.recommended_operation}"
                )
        else:
            lines.append("  • None detected — artwork is structurally clean")
        if final is not None:
            lines.append("")
            lines.append(
                f"After Enhancement -> CNN Clean: {final.clean_score:.3f} | "
                f"Edge Crispness: {final.cv_metrics.laplacian_sharpness:.1f} | Contrast RMS: {final.cv_metrics.contrast_rms:.1f}"
            )
        lines.append(f"\nNote: {initial.calibration_note}")
        return "\n".join(lines)


def launch_app(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv
    app = QApplication.instance() or QApplication(args)
    init_file = Path(args[1]).resolve() if len(args) > 1 else None
    win = DesignQCWindow(initial_file=init_file)
    win.show()
    return app.exec()
