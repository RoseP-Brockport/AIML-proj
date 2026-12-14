"""Safe exporter for PNG, JPEG, PSD, and PhotoCraft (.pcraft) documents."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from designqc.adapters.photocraft import PhotoCraftClient, PhotoCraftPathError

from .models import ArtworkDocument, ProcessingMode


@dataclass
class ExportResult:
    """Summary of an exported artwork file."""

    output_path: Path
    format_ext: str
    warnings: list[str] = field(default_factory=list)
    transparency_warning: str | None = None


def export_artwork(
    client: PhotoCraftClient,
    doc: ArtworkDocument,
    out_path: str | Path,
    *,
    quality: int = 92,
    allow_transparency_loss: bool = False,
    maximize_compatibility: bool = True,
) -> ExportResult:
    """Export the active/indexed document safely without overwriting the original source."""
    target = Path(out_path).resolve()
    if target == doc.source_path.resolve():
        raise PhotoCraftPathError(
            "Refusing to overwrite original source artwork during export."
        )

    ext = target.suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".psd", ".pcraft"}:
        raise ValueError(
            f"Unsupported export extension '{ext}'. Use .png, .jpg, .jpeg, .psd, or .pcraft."
        )

    transparency_warning: str | None = None
    if doc.has_transparency and ext in {".jpg", ".jpeg"}:
        msg = (
            "Source artwork contains transparency, which JPEG does not support; "
            "transparent regions will be composited."
        )
        if not allow_transparency_loss:
            raise ValueError(
                msg + " Pass allow_transparency_loss=True or export as PNG/PSD/.pcraft."
            )
        transparency_warning = msg

    if ext == ".png":
        res = client.export_png(target, index=doc.doc_index)
    elif ext in {".jpg", ".jpeg"}:
        res = client.export_jpeg(target, quality=quality, index=doc.doc_index)
    elif ext == ".psd":
        res = client.save_document(
            target,
            maximize_compatibility=maximize_compatibility,
            index=doc.doc_index,
        )
    else:  # .pcraft
        res = client.save_document(target, index=doc.doc_index)

    warnings = list(res.get("warnings", []))
    if (
        doc.processing_mode == ProcessingMode.LAYERED
        and ext in {".png", ".jpg", ".jpeg"}
        and not any("flattened" in w.lower() for w in warnings)
    ):
        warnings.append("Layered document exported as flattened raster.")

    if transparency_warning:
        warnings.append(transparency_warning)

    return ExportResult(
        output_path=target,
        format_ext=ext,
        warnings=warnings,
        transparency_warning=transparency_warning,
    )
