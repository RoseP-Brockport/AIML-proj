"""Build defect patch datasets from a directory of pristine artwork."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .dataset import _apply_realistic_defect, _sample_informative_coords
from .kadid import _SPLITS, _assemble_patch_dataset, _save_patch_dataset, _split_sources
from .model import CLASS_TO_IDX, DEFECT_CLASSES

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _apply_artwork_defect(
    image: Image.Image, name: str, rng: np.random.Generator
) -> tuple[Image.Image, float, dict[str, Any]]:
    w, h = image.size
    lanczos = Image.Resampling.LANCZOS
    nearest = Image.Resampling.NEAREST
    if name == "clean":
        if rng.random() < 0.25:
            smaller = (max(1, round(w * 0.92)), max(1, round(h * 0.92)))
            return image.resize(smaller, lanczos).resize((w, h), lanczos), 0.0, {"benign_resample": True}
        return image, 0.0, {}

    if name == "blur":
        if rng.random() < 0.5:
            return _apply_realistic_defect(image, name, rng)
        length = int(rng.choice((5, 7, 9, 11)))
        angle = float(rng.uniform(0, 180))
        radius = length // 2
        dx = round(radius * math.cos(math.radians(angle)))
        dy = round(radius * math.sin(math.radians(angle)))
        kernel = np.zeros((length, length), dtype=np.float32)
        cv2.line(kernel, (radius - dx, radius - dy), (radius + dx, radius + dy), color=1)
        blurred = cv2.filter2D(np.asarray(image), ddepth=-1, kernel=kernel / kernel.sum())
        return Image.fromarray(blurred), (length - 3) / 8, {
            "motion_length": length,
            "angle_degrees": round(angle, 2),
        }

    if name == "pixelated":
        if rng.random() < 0.5:
            factor = int(rng.integers(2, 6))
        else:
            factor = float(rng.uniform(1.8, 4.5))
        smaller = (max(1, round(w / factor)), max(1, round(h / factor)))
        return image.resize(smaller, nearest).resize((w, h), nearest), (factor - 1) / 4, {
            "downscale_factor": factor,
        }

    if name == "jpeg_artifacts":
        quality = int(rng.integers(10, 43))
        subsampling = "4:2:0" if rng.random() < 0.5 else "4:4:4"
        progressive = bool(rng.integers(2))
        with io.BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=quality, subsampling=subsampling, progressive=progressive)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                recompressed = decoded.convert("RGB")
        return recompressed, (50 - quality) / 40, {
            "jpeg_quality": quality,
            "subsampling": subsampling,
            "progressive": progressive,
        }

    # The shared noise degradation already supports both mono and RGB sensor noise.
    return _apply_realistic_defect(image, name, rng)


def generate_custom_artwork_defect_dataset(
    image_dir: str | Path,
    *,
    patch_size: int = 32,
    patches_per_class_per_source: int = 8,
    seed: int = 2026,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    max_side: int = 768,
    min_edge: float = 8.0,
    min_std: float = 10.0,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Sample balanced patches from user artwork and split by source file.

    Metadata paths are relative to ``image_dir``. Sizes are ``[width, height]``
    after EXIF orientation, and regions refer to the resized source.
    """
    if patch_size <= 0 or patches_per_class_per_source <= 0:
        raise ValueError("patch_size and patches_per_class_per_source must be positive")
    if max_side < patch_size:
        raise ValueError("max_side must be at least patch_size")
    if not (0 <= train_ratio <= 1 and 0 <= val_ratio <= 1 and train_ratio + val_ratio <= 1):
        raise ValueError("train_ratio and val_ratio must be nonnegative and sum to at most 1")

    root = Path(image_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Artwork image directory does not exist: {root}")

    # Keep split assignment independent of patch counts and sampling thresholds.
    split_rng, rng = np.random.default_rng(seed).spawn(2)
    source_buckets: list[tuple[list[np.ndarray], list[dict[str, Any]]]] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in _IMAGE_SUFFIXES or not path.is_file():
            continue
        try:
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            continue

        w, h = image.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            image = image.resize(size, resample=Image.Resampling.LANCZOS)
        if min(image.size) < patch_size:
            continue

        source_id = len(source_buckets)
        source_path = path.relative_to(root).as_posix()
        original_size = [w, h]
        source_size = list(image.size)
        source_patches: list[np.ndarray] = []
        source_records: list[dict[str, Any]] = []
        clean_arr = np.asarray(image)
        for name in DEFECT_CLASSES:
            degraded, severity, params = _apply_artwork_defect(image, name, rng)
            degraded_arr = np.asarray(degraded)
            coords = _sample_informative_coords(
                clean_arr, patch_size, patches_per_class_per_source, rng, min_std=min_std, min_edge=min_edge
            )
            for y, x in coords:
                crop = degraded_arr[y : y + patch_size, x : x + patch_size]
                source_patches.append(crop.transpose(2, 0, 1).astype(np.float32) / 255.0)
                source_records.append(
                    {
                        "source_id": source_id,
                        "source_path": source_path,
                        "original_size": original_size,
                        "source_size": source_size,
                        "label": CLASS_TO_IDX[name],
                        "defect_name": name,
                        "severity": severity,
                        "params": params,
                        "region": [x, y, patch_size, patch_size],
                        "seed": seed,
                    }
                )
        source_buckets.append((source_patches, source_records))

    if len(source_buckets) < 3:
        raise ValueError("Custom artwork requires at least 3 valid source images")

    split_by_id = _split_sources(list(range(len(source_buckets))), train_ratio, val_ratio, split_rng)
    patches: dict[str, list[np.ndarray]] = {split: [] for split in _SPLITS}
    records: dict[str, list[dict[str, Any]]] = {split: [] for split in _SPLITS}
    for source_id, (source_patches, source_records) in enumerate(source_buckets):
        split = split_by_id[source_id]
        patches[split].extend(source_patches)
        for record in source_records:
            record["split"] = split
        records[split].extend(source_records)

    result = _assemble_patch_dataset(patches, records, patch_size, seed, rng)
    if save_path is not None:
        _save_patch_dataset(result, save_path)
    return result
