"""Custom CNN artwork defect classifier and patch quality analyzer."""

from __future__ import annotations

from typing import Any

from .aesthetic import (
    AESTHETIC_CLASSES,
    DEFAULT_AESTHETIC_CKPT,
    AestheticPrediction,
    detect_artwork_aesthetic,
)
from .model import (
    CLASS_TO_IDX,
    DEFECT_CLASSES,
    VALID_ARCHS,
    DefectClassifierModel,
    build_defect_cnn,
    build_defect_cnn_v4,
    count_parameters,
    softmax,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DefectPrediction": (".analyzer", "DefectPrediction"),
    "KADID_DISTORTION_TO_CLASS": (".kadid", "KADID_DISTORTION_TO_CLASS"),
    "PatchMetadata": (".dataset", "PatchMetadata"),
    "PatchReport": (".analyzer", "PatchReport"),
    "TechnicalQualityReport": (".analyzer", "TechnicalQualityReport"),
    "analyze_artwork_quality": (".analyzer", "analyze_artwork_quality"),
    "generate_custom_artwork_defect_dataset": (".custom_artwork", "generate_custom_artwork_defect_dataset"),
    "generate_defect_dataset": (".dataset", "generate_defect_dataset"),
    "generate_diverse_source_artwork": (".dataset", "generate_diverse_source_artwork"),
    "generate_kadid_defect_dataset": (".kadid", "generate_kadid_defect_dataset"),
    "generate_real_style_validation_set": (".dataset", "generate_real_style_validation_set"),
    "generate_typography_ui_dataset": (".dataset", "generate_typography_ui_dataset"),
    "generate_v2_defect_dataset": (".dataset", "generate_v2_defect_dataset"),
    "load_cached_patch_dataset": (".kadid", "load_cached_patch_dataset"),
    "mix_patch_datasets": (".kadid", "mix_patch_datasets"),
    "render_defect_heatmap": (".analyzer", "render_defect_heatmap"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AESTHETIC_CLASSES",
    "AestheticPrediction",
    "CLASS_TO_IDX",
    "DEFAULT_AESTHETIC_CKPT",
    "DEFECT_CLASSES",
    "DefectClassifierModel",
    "DefectPrediction",
    "KADID_DISTORTION_TO_CLASS",
    "PatchMetadata",
    "PatchReport",
    "TechnicalQualityReport",
    "VALID_ARCHS",
    "analyze_artwork_quality",
    "build_defect_cnn",
    "build_defect_cnn_v4",
    "count_parameters",
    "detect_artwork_aesthetic",
    "generate_custom_artwork_defect_dataset",
    "generate_defect_dataset",
    "generate_diverse_source_artwork",
    "generate_kadid_defect_dataset",
    "generate_real_style_validation_set",
    "generate_typography_ui_dataset",
    "generate_v2_defect_dataset",
    "load_cached_patch_dataset",
    "mix_patch_datasets",
    "render_defect_heatmap",
    "softmax",
]
