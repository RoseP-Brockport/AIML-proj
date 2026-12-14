"""Loader for editable artistic style profile JSON configurations."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from designqc.optimization.evaluator import HybridWeights
from designqc.paths import get_bundle_root

CONFIGS_DIR = get_bundle_root() / "designqc" / "profiles" / "configs"


@dataclass(frozen=True)
class StyleProfile:
    """Editable style configuration governing optimization weights, effects, and limits."""

    id: str
    display_name: str
    description: str
    weights: HybridWeights
    allowed_effects: tuple[str, ...]
    max_effect_intensity: float
    max_operations: int
    allow_composition_move: bool
    max_position_shift_ratio: float
    max_scale_delta: float
    min_preservation: float
    tolerated_defects: tuple[str, ...] = ()
    color_constraints: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StyleProfile:
        w = data.get("weights", {})
        weights = HybridWeights(
            wQ=float(w.get("wQ", 0.35)),
            wC=float(w.get("wC", 0.22)),
            wL=float(w.get("wL", 0.13)),
            wP=float(w.get("wP", 0.25)),
            wD=float(w.get("wD", 0.25)),
            wA=float(w.get("wA", 0.20)),
        )
        return cls(
            id=str(data["id"]),
            display_name=str(data.get("display_name", data["id"])),
            description=str(data.get("description", "")),
            weights=weights,
            allowed_effects=tuple(data.get("allowed_effects", [])),
            max_effect_intensity=float(data.get("max_effect_intensity", 0.7)),
            max_operations=int(data.get("max_operations", 3)),
            allow_composition_move=bool(data.get("allow_composition_move", False)),
            max_position_shift_ratio=float(data.get("max_position_shift_ratio", 0.0)),
            max_scale_delta=float(data.get("max_scale_delta", 0.0)),
            min_preservation=float(data.get("min_preservation", 0.65)),
            tolerated_defects=tuple(data.get("tolerated_defects", [])),
            color_constraints=dict(data.get("color_constraints", {})),
        )


def list_style_profiles(configs_dir: Path = CONFIGS_DIR) -> list[str]:
    """Return sorted profile IDs found in the configs directory."""
    return sorted(p.stem for p in configs_dir.glob("*.json"))


def load_style_profile(profile_id: str, configs_dir: Path = CONFIGS_DIR) -> StyleProfile:
    """Load a style profile by ID (or path to a custom JSON file)."""
    candidate_path = Path(profile_id)
    if candidate_path.is_file():
        path = candidate_path
    else:
        path = configs_dir / f"{profile_id}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Style profile '{profile_id}' not found. Available: {list_style_profiles(configs_dir)}"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    return StyleProfile.from_dict(data)
