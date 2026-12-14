"""Universal artwork importer for PSD, PhotoCraft (.pcraft), PNG, and JPEG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from designqc.adapters.photocraft import PhotoCraftClient, PhotoCraftPathError

from .models import ArtworkDocument, LayerRecord, ProcessingMode

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".psd", ".pcraft", ".png", ".jpg", ".jpeg"}
)

_FORMAT_FAMILIES: dict[str, str] = {
    ".psd": "psd",
    ".pcraft": "pcraft",
    ".png": "png",
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
}


@dataclass(frozen=True)
class RasterMetadata:
    """Pre-import inspection metadata for flattened raster formats."""

    width: int
    height: int
    exif_orientation: int
    has_icc_profile: bool
    has_transparency: bool
    raw_mode: str


def inspect_raster_metadata(path: str | Path) -> RasterMetadata:
    """Inspect PNG/JPEG dimensions, EXIF orientation, ICC profile, and alpha channel."""
    p = Path(path)
    with Image.open(p) as img:
        exif = img.getexif()
        orientation = int(exif.get(274, 1)) if exif else 1
        has_icc = bool(img.info.get("icc_profile"))
        raw_mode = img.mode

        # Check transparency without forcing lossy conversion
        has_alpha = False
        if "A" in img.getbands():
            alpha = img.getchannel("A")
            lo, _hi = alpha.getextrema()
            has_alpha = lo < 255
        elif img.mode == "P" and "transparency" in img.info:
            rgba = img.convert("RGBA")
            lo, _hi = rgba.getchannel("A").getextrema()
            has_alpha = lo < 255

        oriented = ImageOps.exif_transpose(img)
        w, h = oriented.size

    return RasterMetadata(
        width=w,
        height=h,
        exif_orientation=orientation,
        has_icc_profile=has_icc,
        has_transparency=has_alpha,
        raw_mode=raw_mode,
    )


def _infer_processing_mode(layers: list[LayerRecord]) -> ProcessingMode:
    """Select Mode A (Layered) vs Mode B (Flat) from document layer structure."""
    if len(layers) > 1:
        return ProcessingMode.LAYERED
    if len(layers) == 1:
        only = layers[0]
        if only.children or only.kind != "Pixel":
            return ProcessingMode.LAYERED
    return ProcessingMode.FLAT


def _psd_has_transparency(layers: list[LayerRecord], inspect_payload: dict) -> bool:
    """Heuristically detect non-background transparency in layered/single-layer docs."""
    alpha_channels = inspect_payload.get("channels", {}).get("alpha", [])
    if alpha_channels:
        return True
    for layer in layers:
        if layer.kind == "Pixel" and not layer.is_background:
            return True
    return False


def import_artwork(
    client: PhotoCraftClient,
    source_path: str | Path,
    *,
    work_dir: str | Path | None = None,
    approve_high_memory: bool = False,
) -> ArtworkDocument:
    """Safely stage a working copy of `source_path` and open/inspect it in PhotoCraft."""
    src = Path(source_path).resolve()
    if not src.is_file():
        raise PhotoCraftPathError(f"Artwork file not found: {src}")

    ext = src.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported artwork format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    raster_meta: RasterMetadata | None = None
    if ext in {".png", ".jpg", ".jpeg"}:
        raster_meta = inspect_raster_metadata(src)

    working_copy = client.create_working_copy(src, work_dir=work_dir)
    open_res = client.open_document(
        working_copy, approve_high_memory=approve_high_memory
    )
    inspect_res = client.inspect_document(index=open_res.get("index"))

    layers = [
        LayerRecord.from_inspect_dict(item)
        for item in inspect_res.get("layers", [])
    ]
    proc_mode = _infer_processing_mode(layers)

    has_transparency = (
        raster_meta.has_transparency
        if raster_meta is not None
        else _psd_has_transparency(layers, inspect_res)
    )

    warnings = list(open_res.get("warnings", []))
    return ArtworkDocument(
        source_path=src,
        working_path=working_copy,
        extension=ext,
        format_family=_FORMAT_FAMILIES[ext],
        width=int(inspect_res["width"]),
        height=int(inspect_res["height"]),
        mode=str(inspect_res.get("mode", "Rgb")),
        depth=int(inspect_res.get("depth", 8)),
        resolution=float(inspect_res.get("resolution", 72.0)),
        processing_mode=proc_mode,
        layers=layers,
        has_transparency=has_transparency,
        exif_orientation=raster_meta.exif_orientation if raster_meta else 1,
        has_icc_profile=raster_meta.has_icc_profile if raster_meta else False,
        warnings=warnings,
        doc_index=int(open_res.get("index", 0)),
    )
