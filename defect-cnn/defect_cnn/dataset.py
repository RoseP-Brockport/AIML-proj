"""Reproducible zero-leakage synthetic artwork defect dataset generator."""

from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .kadid import _SPLITS, _assemble_patch_dataset, _split_sources
from .model import CLASS_TO_IDX, DEFECT_CLASSES

_TYPOGRAPHY_SOURCE_SIZE = 384


@dataclass
class PatchMetadata:
    """Provenance record for a labeled 32x32 synthetic patch."""

    source_id: int
    split: str
    label: int
    defect_name: str
    severity: float
    params: dict[str, Any]
    region: list[int]
    seed: int


def _generate_source_artwork(source_id: int, size: int = 384) -> Image.Image:
    """Procedurally generate a crisp graphic-design-like artwork (shapes, gradients, text, patterns)."""
    rng = np.random.default_rng(10_000 + source_id)

    # Background: smooth gradient or solid poster color
    c0 = rng.integers(15, 240, size=3, dtype=np.int32)
    c1 = rng.integers(15, 240, size=3, dtype=np.int32)
    t = np.linspace(0.0, 1.0, size, dtype=np.float32)
    if source_id % 2 == 0:
        grid = t[:, None, None]
    else:
        grid = t[None, :, None]
    bg = np.clip((1.0 - grid) * c0 + grid * c1, 0, 255).astype(np.uint8)
    if bg.shape[0] == 1:
        bg = np.repeat(bg, size, axis=0)
    if bg.shape[1] == 1:
        bg = np.repeat(bg, size, axis=1)
    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Fine line / grid texture on a subset of posters
    if source_id % 3 == 0:
        step = int(rng.integers(12, 28))
        line_col = tuple(int(v) for v in rng.integers(40, 230, size=3))
        for k in range(0, size, step):
            draw.line([(k, 0), (k, size)], fill=line_col, width=1)
            draw.line([(0, k), (size, k)], fill=line_col, width=1)

    # Crisp geometric shapes (poster / album-cover motifs)
    n_shapes = int(rng.integers(6, 14))
    for _ in range(n_shapes):
        x0 = int(rng.integers(0, size - 40))
        y0 = int(rng.integers(0, size - 40))
        w = int(rng.integers(28, size // 2))
        h = int(rng.integers(28, size // 2))
        x1 = min(size - 1, x0 + w)
        y1 = min(size - 1, y0 + h)
        col = tuple(int(v) for v in rng.integers(0, 255, size=3))
        outline = tuple(int(v) for v in rng.integers(0, 255, size=3))
        shape_kind = int(rng.integers(0, 3))
        if shape_kind == 0:
            draw.rectangle([x0, y0, x1, y1], fill=col, outline=outline, width=2)
        elif shape_kind == 1:
            draw.ellipse([x0, y0, x1, y1], fill=col, outline=outline, width=2)
        else:
            pts = [
                (x0, y1),
                ((x0 + x1) // 2, y0),
                (x1, y1),
            ]
            draw.polygon(pts, fill=col, outline=outline)

    # Crisp typography blocks
    words = ["DESIGN", "STUDIO", "2026", "TYPE", "GRID", "FORM", "VECTOR", "SCALE"]
    for _ in range(int(rng.integers(3, 7))):
        font_sz = int(rng.integers(18, 46))
        try:
            font = ImageFont.load_default(size=font_sz)
        except TypeError:
            font = ImageFont.load_default()
        text = " ".join(rng.choice(words, size=int(rng.integers(1, 3))))
        tx = int(rng.integers(10, max(12, size - 120)))
        ty = int(rng.integers(10, max(12, size - 60)))
        tcol = tuple(int(v) for v in rng.integers(0, 255, size=3))
        draw.text((tx, ty), text, fill=tcol, font=font)

    return img


def _apply_defect(
    img: Image.Image, defect_name: str, rng: np.random.Generator
) -> tuple[Image.Image, float, dict[str, Any]]:
    """Apply a controlled synthetic defect to a source artwork."""
    if defect_name == "clean":
        return img.copy(), 0.0, {}

    if defect_name == "blur":
        radius = float(rng.uniform(1.15, 2.75))
        severity = float(np.clip((radius - 1.0) / 2.0, 0.2, 1.0))
        return img.filter(ImageFilter.GaussianBlur(radius=radius)), severity, {"radius": round(radius, 3)}

    if defect_name == "pixelated":
        factor = int(rng.integers(2, 6))
        w, h = img.size
        down = img.resize((max(8, w // factor), max(8, h // factor)), resample=Image.Resampling.NEAREST)
        up = down.resize((w, h), resample=Image.Resampling.NEAREST)
        severity = float(np.clip((factor - 1) / 4.0, 0.25, 1.0))
        return up, severity, {"downscale_factor": factor}

    if defect_name == "jpeg_artifacts":
        quality = int(rng.integers(8, 26))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, subsampling="4:2:0")
        buf.seek(0)
        with Image.open(buf) as decoded:
            out = decoded.convert("RGB")
        severity = float(np.clip((30 - quality) / 24.0, 0.25, 1.0))
        return out, severity, {"jpeg_quality": quality}

    if defect_name == "noise":
        sigma = float(rng.uniform(12.0, 32.0))
        arr = np.asarray(img, dtype=np.float32)
        noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        noisy = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
        severity = float(np.clip((sigma - 8.0) / 28.0, 0.2, 1.0))
        return Image.fromarray(noisy, mode="RGB"), severity, {"sigma": round(sigma, 2)}

    raise ValueError(f"Unknown defect class: {defect_name}")


def _sample_informative_coords(
    clean_arr: np.ndarray,
    patch_size: int,
    count: int,
    rng: np.random.Generator,
    *,
    min_std: float = 10.0,
    min_edge: float = 6.0,
) -> list[tuple[int, int]]:
    """Sample patch top-left coordinates preferring regions with edges/detail."""
    h, w, _ = clean_arr.shape
    gray = cv2.cvtColor(clean_arr, cv2.COLOR_RGB2GRAY)
    grad = np.abs(cv2.Laplacian(gray, cv2.CV_32F))

    candidates: list[tuple[float, int, int]] = []
    for _ in range(count * 5):
        y = int(rng.integers(0, h - patch_size + 1))
        x = int(rng.integers(0, w - patch_size + 1))
        patch_std = float(np.std(clean_arr[y : y + patch_size, x : x + patch_size]))
        patch_edge = float(np.mean(grad[y : y + patch_size, x : x + patch_size]))
        if patch_std < min_std or patch_edge < min_edge:
            continue
        candidates.append((patch_edge + 0.3 * patch_std, y, x))

    if len(candidates) < count:
        for _ in range(count - len(candidates)):
            y = int(rng.integers(0, h - patch_size + 1))
            x = int(rng.integers(0, w - patch_size + 1))
            candidates.append((0.0, y, x))

    candidates.sort(key=lambda t: t[0], reverse=True)
    # Mix top high-detail patches and random valid patches for diversity
    top_k = max(1, count // 2)
    selected = [(y, x) for _, y, x in candidates[:top_k]]
    rest = [(y, x) for _, y, x in candidates[top_k:]]
    if rest:
        idx = rng.choice(len(rest), size=min(count - len(selected), len(rest)), replace=False)
        for i in idx:
            selected.append(rest[int(i)])
    while len(selected) < count:
        selected.append((int(rng.integers(0, h - patch_size + 1)), int(rng.integers(0, w - patch_size + 1))))
    return selected[:count]


def generate_defect_dataset(
    *,
    num_sources: int = 150,
    patches_per_class_per_source: int = 5,
    patch_size: int = 32,
    seed: int = 42,
    save_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate train/val/test NCHW float32 patch datasets split by source artwork ID."""
    rng = np.random.default_rng(seed)
    source_ids = np.arange(num_sources)
    rng.shuffle(source_ids)

    n_train = int(round(0.70 * num_sources))
    n_val = int(round(0.15 * num_sources))
    split_map: dict[int, str] = {}
    for sid in source_ids[:n_train]:
        split_map[int(sid)] = "train"
    for sid in source_ids[n_train : n_train + n_val]:
        split_map[int(sid)] = "val"
    for sid in source_ids[n_train + n_val :]:
        split_map[int(sid)] = "test"

    buckets: dict[str, tuple[list[np.ndarray], list[int]]] = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }
    metadata: list[PatchMetadata] = []

    for sid in range(num_sources):
        split = split_map[sid]
        src_img = _generate_source_artwork(sid)
        clean_arr = np.asarray(src_img, dtype=np.uint8)
        coords = _sample_informative_coords(
            clean_arr, patch_size, patches_per_class_per_source, rng
        )

        for defect_name in DEFECT_CLASSES:
            label = CLASS_TO_IDX[defect_name]
            degraded_img, severity, params = _apply_defect(src_img, defect_name, rng)
            deg_arr = np.asarray(degraded_img, dtype=np.float32) / 255.0

            # Sample fresh offset coords per defect from informative pool
            deg_coords = _sample_informative_coords(
                clean_arr, patch_size, patches_per_class_per_source, rng
            ) if defect_name != "clean" else coords

            for y, x in deg_coords:
                patch_hwc = deg_arr[y : y + patch_size, x : x + patch_size, :]
                patch_chw = np.transpose(patch_hwc, (2, 0, 1))
                buckets[split][0].append(patch_chw)
                buckets[split][1].append(label)
                metadata.append(
                    PatchMetadata(
                        source_id=sid,
                        split=split,
                        label=label,
                        defect_name=defect_name,
                        severity=severity,
                        params=params,
                        region=[x, y, patch_size, patch_size],
                        seed=seed,
                    )
                )

    result: dict[str, Any] = {
        "classes": list(DEFECT_CLASSES),
        "patch_size": patch_size,
        "seed": seed,
        "metadata": [asdict(m) for m in metadata],
    }
    for split, (xs, ys) in buckets.items():
        x_arr = np.stack(xs, axis=0).astype(np.float32)
        y_arr = np.array(ys, dtype=np.int64)
        perm = rng.permutation(len(y_arr))
        result[f"x_{split}"] = x_arr[perm]
        result[f"y_{split}"] = y_arr[perm]

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / "defect_patches_32.npz",
            x_train=result["x_train"],
            y_train=result["y_train"],
            x_val=result["x_val"],
            y_val=result["y_val"],
            x_test=result["x_test"],
            y_test=result["y_test"],
        )
        (out / "defect_patches_meta.json").write_text(
            json.dumps(
                {
                    "classes": result["classes"],
                    "patch_size": patch_size,
                    "seed": seed,
                    "num_sources": num_sources,
                    "counts": {s: len(result[f"y_{s}"]) for s in ("train", "val", "test")},
                    "sample_records": result["metadata"][:200],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return result


# ---------------------------------------------------------------------------
# V2 Milestone 4: Diverse Real-Style Source Artwork & Strict Source-Split V2
# ---------------------------------------------------------------------------

def generate_diverse_source_artwork(source_id: int, size: int = 384) -> Image.Image:
    """Generate diverse poster, typography, radial glow, photo-gradient, and textured sources.

    Vector graphics & typography are rendered at 2x resolution and LANCZOS-downsampled
    (matching Illustrator/PhotoCraft anti-aliased vector rasterization) so clean artwork
    has realistic subpixel edges rather than 1px un-antialiased jagged stair-steps.
    """
    ss = size * 2
    rng = np.random.default_rng(50_000 + source_id)
    archetype = source_id % 7
    yy, xx = np.mgrid[0:ss, 0:ss].astype(np.float32)

    if archetype in {1, 2, 4}:  # Smooth radial glow / photographic terrain / softclub airbrush
        c0 = rng.integers(15, 225, size=3, dtype=np.int32).astype(np.float32)
        c1 = rng.integers(25, 245, size=3, dtype=np.int32).astype(np.float32)
        c2 = rng.integers(40, 250, size=3, dtype=np.int32).astype(np.float32)
        cx = float(rng.uniform(0.25, 0.75) * ss)
        cy = float(rng.uniform(0.25, 0.75) * ss)
        r = float(rng.uniform(0.35, 0.75) * ss)
        dist = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * r * r)))[:, :, None]
        wave = (0.5 + 0.5 * np.sin(xx / max(36.0, float(rng.integers(48, 140)))) * np.cos(yy / max(36.0, float(rng.integers(48, 140)))))[:, :, None]
        arr = (1.0 - dist) * c0 + dist * c1 + 0.25 * wave * (c2 - c0)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    else:
        c0 = rng.integers(18, 240, size=3, dtype=np.int32)
        c1 = rng.integers(18, 240, size=3, dtype=np.int32)
        t = np.linspace(0.0, 1.0, ss, dtype=np.float32)[:, None, None]
        bg = np.clip((1.0 - t) * c0 + t * c1, 0, 255).astype(np.uint8)
        bg = np.repeat(bg, ss, axis=1)
        img = Image.fromarray(bg, mode="RGB")

    draw = ImageDraw.Draw(img)

    # Archetype-specific graphic elements (drawn at 2x supersampled resolution)
    if archetype in {0, 3}:  # Editorial typography & minimalist swiss posters
        margin = int(ss * 0.06)
        border_col = tuple(int(v) for v in rng.integers(20, 240, size=3))
        draw.rectangle([margin, margin, ss - margin, ss - margin], outline=border_col, width=int(rng.integers(2, 6)))
        if archetype == 3:
            cx_i, cy_i = ss // 2, ss // 2
            rad = int(ss * rng.uniform(0.18, 0.30))
            col = tuple(int(v) for v in rng.integers(25, 240, size=3))
            draw.ellipse([cx_i - rad, cy_i - rad, cx_i + rad, cy_i + rad], fill=col)
            draw.rectangle([cx_i - rad, cy_i + rad + 24, cx_i + rad, cy_i + rad + 52], fill=border_col)
        else:
            for _ in range(int(rng.integers(3, 6))):
                x0 = int(rng.integers(margin, ss - 180))
                y0 = int(rng.integers(margin, ss - 180))
                col = tuple(int(v) for v in rng.integers(20, 235, size=3))
                draw.rectangle([x0, y0, min(ss - margin, x0 + int(rng.integers(80, 280))), min(ss - margin, y0 + int(rng.integers(48, 180)))], fill=col)

    elif archetype == 1:  # Y2K / Depthcore concentric HUD rings
        cx_i, cy_i = ss // 2, ss // 2
        ring_col = tuple(int(v) for v in rng.integers(110, 255, size=3))
        for rr in range(int(ss * 0.40), 48, -int(rng.integers(44, 76))):
            draw.ellipse([cx_i - rr, cy_i - rr, cx_i + rr, cy_i + rr], outline=ring_col, width=int(rng.integers(2, 7)))

    elif archetype == 5:  # Crisp anti-aliased vector UI / retro clean geometric cards
        for _ in range(int(rng.integers(4, 9))):
            x0, y0 = int(rng.integers(24, ss - 160)), int(rng.integers(24, ss - 160))
            x1, y1 = min(ss - 20, x0 + int(rng.integers(72, 240))), min(ss - 20, y0 + int(rng.integers(56, 180)))
            col = tuple(int(v) for v in rng.integers(20, 245, size=3))
            out_c = tuple(int(v) for v in rng.integers(20, 245, size=3))
            draw.rounded_rectangle([x0, y0, x1, y1], radius=16, fill=col, outline=out_c, width=4)

    elif archetype == 6:  # Distressed / textured print layered shapes
        for _ in range(int(rng.integers(5, 10))):
            x0, y0 = int(rng.integers(20, ss - 180)), int(rng.integers(20, ss - 180))
            pts = [(x0, y0 + 120), (x0 + 90, y0), (x0 + 190, y0 + 130)]
            col = tuple(int(v) for v in rng.integers(30, 220, size=3))
            draw.polygon(pts, fill=col)

    words = [
        "TYPOGRAPHY", "EXHIBITION", "2026", "ARCHIVE", "EDITION", "MINIMAL",
        "STUDIO", "DESIGN", "SERIF", "GRID", "DEPTHCORE", "SOFTCLUB", "FORM",
    ]
    n_txt = int(rng.integers(5, 10)) if archetype in {0, 3, 5} else int(rng.integers(3, 6))
    for i in range(n_txt):
        font_sz = int(rng.integers(28, 92))
        try:
            font = ImageFont.load_default(size=font_sz)
        except TypeError:
            font = ImageFont.load_default()
        label = " ".join(rng.choice(words, size=int(rng.integers(1, 4))))
        tx = int(rng.integers(28, max(32, ss - 260)))
        ty = int(rng.integers(28, max(32, ss - 96)))
        bg_px = np.mean(np.asarray(img)[min(ss - 1, ty), min(ss - 1, tx)])
        if i % 2 == 0:
            tcol = (242, 245, 250) if bg_px < 128 else (22, 24, 30)
        else:
            tcol = tuple(int(v) for v in rng.integers(15, 245, size=3))
        draw.text((tx, ty), label, fill=tcol, font=font)

    return img.resize((size, size), resample=Image.Resampling.LANCZOS)


def _apply_realistic_defect(
    img: Image.Image, defect_name: str, rng: np.random.Generator
) -> tuple[Image.Image, float, dict[str, Any]]:
    """Apply realistic graphic/artwork degradations across diverse intensities."""
    if defect_name == "clean":
        # Include benign mild tonal/sharpness variations on lossless art so clean stays robust
        if rng.random() < 0.25:
            # Subtle lossless downscale+LANCZOS resample (clean crisp artwork)
            w, h = img.size
            s_w = max(64, int(w * 0.92))
            out = img.resize((s_w, s_w), resample=Image.Resampling.LANCZOS).resize((w, h), resample=Image.Resampling.LANCZOS)
            return out, 0.0, {"benign_resample": True}
        return img.copy(), 0.0, {}

    if defect_name == "blur":
        radius = float(rng.uniform(1.10, 2.80))
        severity = float(np.clip((radius - 0.95) / 2.0, 0.2, 1.0))
        return img.filter(ImageFilter.GaussianBlur(radius=radius)), severity, {"radius": round(radius, 3)}

    if defect_name == "pixelated":
        factor = int(rng.integers(2, 6))
        w, h = img.size
        down = img.resize((max(8, w // factor), max(8, h // factor)), resample=Image.Resampling.NEAREST)
        up = down.resize((w, h), resample=Image.Resampling.NEAREST)
        severity = float(np.clip((factor - 1) / 4.0, 0.25, 1.0))
        return up, severity, {"downscale_factor": factor}

    if defect_name == "jpeg_artifacts":
        quality = int(rng.integers(8, 36))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, subsampling="4:2:0")
        buf.seek(0)
        with Image.open(buf) as decoded:
            out = decoded.convert("RGB")
        severity = float(np.clip((40 - quality) / 34.0, 0.2, 1.0))
        return out, severity, {"jpeg_quality": quality}

    if defect_name == "noise":
        sigma = float(rng.uniform(11.0, 32.0))
        arr = np.asarray(img, dtype=np.float32)
        if rng.random() < 0.4:
            # Monochrome film-style sensor noise
            mono = rng.normal(0.0, sigma, size=(arr.shape[0], arr.shape[1], 1)).astype(np.float32)
            noisy = np.clip(arr + mono, 0.0, 255.0).astype(np.uint8)
        else:
            noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
            noisy = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
        severity = float(np.clip((sigma - 8.0) / 26.0, 0.2, 1.0))
        return Image.fromarray(noisy, mode="RGB"), severity, {"sigma": round(sigma, 2)}

    raise ValueError(f"Unknown defect class: {defect_name}")


def generate_v2_defect_dataset(
    *,
    num_sources: int = 220,
    patches_per_class_per_source: int = 6,
    patch_size: int = 32,
    seed: int = 2026,
    source_offset: int = 0,
) -> dict[str, Any]:
    """Generate source-split V2 dataset combining classic geometric + diverse real-style artwork."""
    rng = np.random.default_rng(seed)
    source_ids = np.arange(source_offset, source_offset + num_sources)
    rng.shuffle(source_ids)

    n_train = int(round(0.70 * num_sources))
    n_val = int(round(0.15 * num_sources))
    split_map: dict[int, str] = {}
    for sid in source_ids[:n_train]:
        split_map[int(sid)] = "train"
    for sid in source_ids[n_train : n_train + n_val]:
        split_map[int(sid)] = "val"
    for sid in source_ids[n_train + n_val :]:
        split_map[int(sid)] = "test"

    buckets: dict[str, tuple[list[np.ndarray], list[int]]] = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }
    metadata: list[PatchMetadata] = []

    for sid in range(source_offset, source_offset + num_sources):
        split = split_map[sid]
        src_img = generate_diverse_source_artwork(sid) if (sid % 3 != 0) else _generate_source_artwork(sid)
        clean_arr = np.asarray(src_img, dtype=np.uint8)
        coords = _sample_informative_coords(clean_arr, patch_size, patches_per_class_per_source, rng)

        for defect_name in DEFECT_CLASSES:
            label = CLASS_TO_IDX[defect_name]
            degraded_img, severity, params = _apply_realistic_defect(src_img, defect_name, rng)
            deg_arr = np.asarray(degraded_img, dtype=np.float32) / 255.0
            deg_coords = (
                _sample_informative_coords(clean_arr, patch_size, patches_per_class_per_source, rng)
                if defect_name != "clean"
                else coords
            )
            for y, x in deg_coords:
                patch_hwc = deg_arr[y : y + patch_size, x : x + patch_size, :]
                buckets[split][0].append(np.transpose(patch_hwc, (2, 0, 1)))
                buckets[split][1].append(label)
                metadata.append(
                    PatchMetadata(
                        source_id=sid,
                        split=split,
                        label=label,
                        defect_name=defect_name,
                        severity=severity,
                        params=params,
                        region=[x, y, patch_size, patch_size],
                        seed=seed,
                    )
                )

    result: dict[str, Any] = {
        "classes": list(DEFECT_CLASSES),
        "patch_size": patch_size,
        "seed": seed,
        "metadata": [asdict(m) for m in metadata],
    }
    for split, (xs, ys) in buckets.items():
        x_arr = np.stack(xs, axis=0).astype(np.float32)
        y_arr = np.array(ys, dtype=np.int64)
        perm = rng.permutation(len(y_arr))
        result[f"x_{split}"] = x_arr[perm]
        result[f"y_{split}"] = y_arr[perm]
    return result


def generate_real_style_validation_set(
    *,
    num_sources: int = 50,
    patches_per_class_per_source: int = 5,
    patch_size: int = 32,
    seed: int = 95_000,
) -> dict[str, Any]:
    """Disjoint diverse real-style validation benchmark (never overlaps V1 or V2 training IDs)."""
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    ys: list[int] = []
    meta: list[dict[str, Any]] = []
    for i in range(num_sources):
        sid = seed + i
        src_img = generate_diverse_source_artwork(sid)
        clean_arr = np.asarray(src_img, dtype=np.uint8)
        for defect_name in DEFECT_CLASSES:
            label = CLASS_TO_IDX[defect_name]
            degraded_img, sev, _ = _apply_realistic_defect(src_img, defect_name, rng)
            deg_arr = np.asarray(degraded_img, dtype=np.float32) / 255.0
            for y, x in _sample_informative_coords(clean_arr, patch_size, patches_per_class_per_source, rng):
                xs.append(np.transpose(deg_arr[y : y + patch_size, x : x + patch_size, :], (2, 0, 1)))
                ys.append(label)
                meta.append({"source_id": sid, "label": label, "defect_name": defect_name, "severity": sev})
    return {
        "x": np.stack(xs, axis=0).astype(np.float32),
        "y": np.array(ys, dtype=np.int64),
        "classes": list(DEFECT_CLASSES),
        "metadata": meta,
    }


def _generate_typography_ui_source(source_id: int, rng: np.random.Generator) -> Image.Image:
    """Render crisp text and hairlines over a subtle studio gradient at 2x."""
    size = _TYPOGRAPHY_SOURCE_SIZE
    ss = size * 2
    style = source_id % 3
    palettes = (
        # Muted poster, dark mode, and light editorial palettes.
        ((130, 143, 151), (154, 162, 168), (103, 115, 125), (186, 194, 195)),
        ((19, 22, 30), (42, 44, 57), (94, 103, 123), (144, 151, 171)),
        ((195, 186, 178), (223, 217, 206), (85, 76, 74), (142, 111, 108)),
    )
    background, glow_color, foreground, accent = palettes[style]
    axis = np.linspace(0, 1, ss, dtype=np.float32)
    center_x, center_y = rng.uniform(0.2, 0.8, size=2)
    glow = np.exp(-4 * ((axis[None, :] - center_x) ** 2 + (axis[:, None] - center_y) ** 2))
    gradient = np.asarray(background) + glow[..., None] * np.subtract(glow_color, background)
    image = Image.fromarray(gradient.astype(np.uint8))
    draw = ImageDraw.Draw(image)

    def draw_text(position: tuple[int, int], label: str, font_size: int, color: tuple[int, int, int]) -> None:
        try:
            font = ImageFont.load_default(size=font_size * 2)
        except TypeError:  # Pillow 10.0 does not accept a size for the default font.
            glyphs = ImageFont.load_default().getmask(label, mode="L")
            mask = Image.frombytes("L", glyphs.size, bytes(glyphs))
            width = round(mask.width * font_size * 2 / mask.height)
            mask = mask.resize((width, font_size * 2), resample=Image.Resampling.LANCZOS)
            image.paste(color, position, mask)
        else:
            draw.text(position, label, fill=color, font=font, anchor="lt")

    for y in (64, 244, 424):
        inset = int(rng.integers(36, 64))
        draw.rounded_rectangle((inset, y, ss - inset, y + 158), radius=16, outline=accent, width=2)
        draw.line((inset + 20, y + 112, ss - inset - 20, y + 112), fill=accent, width=2)
        draw.rounded_rectangle(
            (ss - inset - 112, y + 20, ss - inset - 20, y + 62),
            radius=18,
            outline=foreground,
            width=4,
        )
    draw.line((28, 620, ss - 28, int(rng.integers(550, 720))), fill=accent, width=2)
    draw.line((32, 700, ss - 32, int(rng.integers(350, 520))), fill=foreground, width=4)

    headline = str(rng.choice(("FORM", "GRID", "STUDIO", "TYPE", "SHAPE", "ARCHIVE")))
    subtitle = str(rng.choice(("DESIGN NOTES", "SELECTED WORKS", "LAYOUT STUDIES", "INDEX OF FORMS")))
    top = int(rng.integers(125, 180))
    draw_text((76, top), headline, int(rng.integers(52, 65)), foreground)
    draw_text((int(rng.integers(118, 240)), top + 58), subtitle, 24, accent)
    draw_text((82, 326), "Aa Bb Cc", 42, foreground)
    draw_text((96, 506), str(rng.choice(("COLLECTION", "EDITIONS", "ELEMENTS"))), 32, foreground)
    draw_text((80, 646), "TYPE SPECIMEN", 18, accent)
    return image.resize((size, size), resample=Image.Resampling.LANCZOS)


def generate_typography_ui_dataset(
    *,
    num_sources: int = 80,
    patches_per_class_per_source: int = 5,
    patch_size: int = 32,
    seed: int = 4040,
    source_offset: int = 20_000,
) -> dict[str, Any]:
    """Generate balanced patches from supersampled editorial and UI artwork."""
    if num_sources < 6:
        raise ValueError("num_sources must be at least 6")
    if patches_per_class_per_source <= 0:
        raise ValueError("patches_per_class_per_source must be positive")
    if not 0 < patch_size <= _TYPOGRAPHY_SOURCE_SIZE:
        raise ValueError(f"patch_size must be between 1 and {_TYPOGRAPHY_SOURCE_SIZE}")

    rng = np.random.default_rng(seed)
    source_ids = range(source_offset, source_offset + num_sources)
    split_by_id = _split_sources(list(source_ids), 0.70, 0.15, rng)
    patches: dict[str, list[np.ndarray]] = {split: [] for split in _SPLITS}
    records: dict[str, list[dict[str, Any]]] = {split: [] for split in _SPLITS}

    for source_id in source_ids:
        split = split_by_id[source_id]
        image = _generate_typography_ui_source(source_id, rng)
        clean_arr = np.asarray(image)
        for name in DEFECT_CLASSES:
            degraded, severity, params = _apply_realistic_defect(image, name, rng)
            degraded_arr = np.asarray(degraded)
            # Muted type and thin lines produce weaker edges than the general artwork.
            coords = _sample_informative_coords(
                clean_arr, patch_size, patches_per_class_per_source, rng, min_std=4.0, min_edge=2.0
            )
            for y, x in coords:
                crop = degraded_arr[y : y + patch_size, x : x + patch_size]
                patches[split].append(crop.transpose(2, 0, 1).astype(np.float32) / 255.0)
                records[split].append(
                    {
                        "source_id": source_id,
                        "split": split,
                        "label": CLASS_TO_IDX[name],
                        "defect_name": name,
                        "severity": severity,
                        "params": params,
                        "region": [x, y, patch_size, patch_size],
                        "seed": seed,
                    }
                )

    return _assemble_patch_dataset(patches, records, patch_size, seed, rng)
