"""Data models for imported artwork documents and layer trees."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class ProcessingMode(str, Enum):
    """Document processing mode selected from structure, not extension alone."""

    LAYERED = "layered"       # Mode A: editable multi-layer or vector/smart/text document
    FLAT = "flat"             # Mode B: single-layer raster or flattened document
    EXTRACTION = "extraction" # Mode C: experimental layer extraction from flat artwork


@dataclass
class LayerRecord:
    """Normalized metadata for a PhotoCraft document layer."""

    id: int
    name: str
    kind: str
    bounds: list[int] | None
    visible: bool = True
    opacity: float = 1.0
    fill: float = 1.0
    blend: str = "Normal"
    has_mask: bool = False
    has_vector_mask: bool = False
    clipped: bool = False
    label_color: str = "none"
    link_group: Any = None
    children: list[LayerRecord] = field(default_factory=list)
    role: str | None = None

    @property
    def is_background(self) -> bool:
        return self.name == "Background" and self.kind == "Pixel"

    @property
    def is_group(self) -> bool:
        return self.kind.lower() == "group" or len(self.children) > 0

    @classmethod
    def from_inspect_dict(cls, raw: dict[str, Any]) -> LayerRecord:
        raw_children = raw.get("children") or raw.get("layers") or []
        return cls(
            id=int(raw["id"]),
            name=str(raw.get("name", "")),
            kind=str(raw.get("kind", "Pixel")),
            bounds=list(raw["bounds"]) if raw.get("bounds") is not None else None,
            visible=bool(raw.get("visible", True)),
            opacity=float(raw.get("opacity", 1.0)),
            fill=float(raw.get("fill", 1.0)),
            blend=str(raw.get("blend", "Normal")),
            has_mask=bool(raw.get("hasMask", False)),
            has_vector_mask=bool(raw.get("hasVectorMask", False)),
            clipped=bool(raw.get("clipped", False)),
            label_color=str(raw.get("labelColor", "none")),
            link_group=raw.get("linkGroup"),
            children=[cls.from_inspect_dict(c) for c in raw_children],
        )


@dataclass
class ArtworkDocument:
    """Imported artwork metadata, layer tree, and working-copy references."""

    source_path: Path
    working_path: Path
    extension: str
    format_family: str
    width: int
    height: int
    mode: str
    depth: int
    resolution: float
    processing_mode: ProcessingMode
    layers: list[LayerRecord]
    has_transparency: bool = False
    exif_orientation: int = 1
    has_icc_profile: bool = False
    warnings: list[str] = field(default_factory=list)
    doc_index: int = 0

    def iter_layers(self) -> list[LayerRecord]:
        """Return a flat top-to-bottom list of all layers including group children."""
        out: list[LayerRecord] = []

        def _walk(items: list[LayerRecord]) -> None:
            for item in items:
                out.append(item)
                if item.children:
                    _walk(item.children)

        _walk(self.layers)
        return out
