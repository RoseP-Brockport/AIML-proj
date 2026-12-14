"""Curated procedural effects registry, localization masks, and OpenCV/Pillow processors."""

from .lighting import apply_depth_and_lighting
from .localized import compute_region_masks
from .processors import apply_opencv_effect_array, apply_opencv_effect_file
from .registry import EFFECTS_REGISTRY, EffectSpec, get_effect_spec, list_effects

__all__ = [
    "EFFECTS_REGISTRY",
    "EffectSpec",
    "apply_depth_and_lighting",
    "apply_opencv_effect_array",
    "apply_opencv_effect_file",
    "compute_region_masks",
    "get_effect_spec",
    "list_effects",
]
