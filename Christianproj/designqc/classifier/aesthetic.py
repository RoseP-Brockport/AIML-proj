"""Custom CSC434 CNN + deterministic CV aesthetic style auto-detector."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from designqc.paths import get_bundle_root
from engine.layers import Conv2D, Flatten, Linear, MaxPool2D, ReLU, Sequential
from engine.serialization import load_checkpoint

AESTHETIC_CLASSES: tuple[str, ...] = (
    "y2k_depthcore",
    "frutiger_aero",
    "genx_softclub",
    "grunge_experimental",
    "minimalist",
    "editorial",
    "retro_digital",
    "clean_professional",
)

AESTHETIC_LABELS: dict[str, str] = {
    "y2k_depthcore": "Y2K / Depthcore Sci-Fi",
    "frutiger_aero": "Frutiger Aero / Glass",
    "genx_softclub": "Gen X Soft Club",
    "grunge_experimental": "Grunge / Textured Experimental",
    "minimalist": "Minimalist Modernist",
    "editorial": "Editorial / Magazine",
    "retro_digital": "Retro Digital / CRT",
    "clean_professional": "Clean & Professional",
}

DEFAULT_AESTHETIC_CKPT = get_bundle_root() / "models" / "aesthetic_cnn_v1.npz"


@dataclass
class AestheticPrediction:
    """Auto-detected artwork aesthetic with confidence and visual cues."""

    predicted_style: str
    display_name: str
    confidence: float
    top_candidates: list[dict[str, Any]] = field(default_factory=list)
    visual_cues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_aesthetic_cnn(
    num_classes: int = len(AESTHETIC_CLASSES),
    *,
    backend: str = "im2col",
    seed: int = 42,
) -> Sequential:
    """Compact CSC434 CNN classifying 32x32 global+center artwork thumbnails by aesthetic."""
    rng = np.random.default_rng(seed)
    return Sequential(
        [
            Conv2D(3, 16, kernel_size=3, padding=1, backend=backend, rng=rng),
            ReLU(),
            MaxPool2D(pool_size=2, stride=2),  # 16 x 16 x 16
            Conv2D(16, 24, kernel_size=3, padding=1, backend=backend, rng=rng),
            ReLU(),
            MaxPool2D(pool_size=2, stride=2),  # 24 x 8 x 8
            Conv2D(24, 32, kernel_size=3, padding=1, backend=backend, rng=rng),
            ReLU(),
            MaxPool2D(pool_size=2, stride=2),  # 32 x 4 x 4
            Flatten(),
            Linear(32 * 4 * 4, 64, rng=rng),
            ReLU(),
            Linear(64, num_classes, rng=rng),
        ]
    )


def _softmax(logits: np.ndarray, temp: float = 1.15) -> np.ndarray:
    s = logits / max(1e-5, float(temp))
    s = s - np.max(s, axis=1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=1, keepdims=True)


def generate_aesthetic_sample(style_id: str, seed: int, size: int = 192) -> np.ndarray:
    """Generate diverse style-authentic artwork for CSC434 CNN training & evaluation."""
    rng = np.random.default_rng(seed)
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / max(1.0, w - 1)
    ny = yy / max(1.0, h - 1)

    if style_id == "y2k_depthcore":
        base_b = float(rng.uniform(75, 130))
        bg = np.stack([18 + 25 * (1 - ny), 32 + 38 * ny, base_b + 55 * (1 - nx * 0.6)], axis=-1)
        im = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        if rng.random() > 0.35:
            step = int(rng.integers(16, 28))
            for g in range(0, size, step):
                d.line([(g, 0), (g, size)], fill=(60, 88, 138), width=1)
                d.line([(0, g), (size, g)], fill=(60, 88, 138), width=1)
        cx, cy = int(w * rng.uniform(0.38, 0.62)), int(h * rng.uniform(0.38, 0.62))
        r = int(size * rng.uniform(0.16, 0.28))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(165, 205, 238), outline=(232, 245, 255), width=2)
        d.arc([cx - int(r * 1.4), cy - int(r * 0.55), cx + int(r * 1.4), cy + int(r * 0.55)], 0, 360, fill=(190, 225, 255), width=2)
        d.rectangle([int(w * 0.2), int(h * 0.1), int(w * 0.72), int(h * 0.17)], fill=(235, 244, 255))
        return np.asarray(im, dtype=np.uint8)

    if style_id == "frutiger_aero":
        top = np.array([rng.uniform(35, 95), rng.uniform(165, 215), rng.uniform(225, 255)], dtype=np.float32)
        bot = np.array([rng.uniform(135, 195), rng.uniform(225, 250), rng.uniform(180, 235)], dtype=np.float32)
        t = np.clip(0.55 * ny + 0.45 * nx, 0, 1)[:, :, None]
        im = Image.fromarray(np.clip(top * (1 - t) + bot * t, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        for _ in range(int(rng.integers(2, 5))):
            cx, cy = int(rng.uniform(0.2, 0.8) * w), int(rng.uniform(0.2, 0.8) * h)
            r = int(rng.uniform(0.10, 0.24) * size)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(205, 245, 255), outline=(255, 255, 255), width=3)
            d.arc([cx - r + 4, cy - r + 4, cx + r - 4, cy + r - 4], 200, 340, fill=(255, 255, 255), width=4)
        return np.asarray(im, dtype=np.uint8)

    if style_id == "genx_softclub":
        bg = np.stack([128 + 38 * (1 - ny) + rng.uniform(-12, 12), 142 + 28 * ny, 162 + 30 * (1 - nx)], axis=-1)
        im = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        cx, cy = int(w * rng.uniform(0.35, 0.65)), int(h * rng.uniform(0.4, 0.65))
        r = int(size * rng.uniform(0.18, 0.28))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(228, 224, 218))
        d.rectangle([int(w * 0.16), int(h * 0.12), int(w * 0.62), int(h * 0.17)], fill=(238, 240, 244))
        arr = np.asarray(im, dtype=np.int16) + rng.integers(-8, 9, size=(h, w, 3))
        return np.clip(arr, 0, 255).astype(np.uint8)

    if style_id == "grunge_experimental":
        bg = np.stack([55 + 32 * ny + rng.uniform(-10, 15), 42 + 22 * nx, 36 + 18 * (1 - ny)], axis=-1)
        im = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        d.rectangle([int(w * 0.2), int(h * 0.24), int(w * 0.78), int(h * 0.72)], fill=(int(rng.uniform(145, 200)), int(rng.uniform(65, 115)), int(rng.uniform(42, 75))))
        for _ in range(int(rng.integers(5, 12))):
            y0 = int(rng.integers(0, h))
            d.line([(0, y0), (w, int(y0 + rng.integers(-18, 18)))], fill=(115, 95, 80), width=1)
        arr = np.asarray(im, dtype=np.int16) + rng.integers(-16, 17, size=(h, w, 3))
        return np.clip(arr, 0, 255).astype(np.uint8)

    if style_id == "minimalist":
        v = float(rng.uniform(228, 246))
        bg = np.full((h, w, 3), [v, v - 2, v - 6], dtype=np.uint8)
        im = Image.fromarray(bg)
        d = ImageDraw.Draw(im)
        cx, cy = int(w * rng.uniform(0.42, 0.58)), int(h * rng.uniform(0.40, 0.60))
        r = int(size * rng.uniform(0.12, 0.20))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(28, 32, 38))
        d.line([(int(w * 0.22), int(h * 0.80)), (int(w * 0.78), int(h * 0.80))], fill=(48, 52, 58), width=2)
        d.rectangle([int(w * 0.30), int(h * 0.14), int(w * 0.65), int(h * 0.18)], fill=(36, 38, 44))
        return np.asarray(im, dtype=np.uint8)

    if style_id == "editorial":
        dark = rng.random() > 0.45
        bg_c = (24, 28, 40) if dark else (238, 236, 230)
        fg_c = (238, 240, 246) if dark else (22, 24, 30)
        acc_c = (int(rng.uniform(110, 210)), int(rng.uniform(95, 165)), int(rng.uniform(155, 225)))
        im = Image.new("RGB", (w, h), bg_c)
        d = ImageDraw.Draw(im)
        d.rectangle([int(w * 0.10), int(h * 0.10), int(w * 0.72), int(h * 0.19)], fill=fg_c)
        d.rectangle([int(w * 0.10), int(h * 0.22), int(w * 0.54), int(h * 0.25)], fill=acc_c)
        d.rectangle([int(w * 0.25), int(h * 0.34), int(w * 0.78), int(h * 0.72)], fill=acc_c)
        d.rectangle([int(w * 0.10), int(h * 0.84), int(w * 0.66), int(h * 0.87)], fill=fg_c)
        return np.asarray(im, dtype=np.uint8)

    if style_id == "retro_digital":
        im = Image.new("RGB", (w, h), (18, 12, 36))
        d = ImageDraw.Draw(im)
        for y_s in range(0, h, 3):
            if y_s > h // 2:
                d.line([(0, y_s), (w, y_s)], fill=(195, 48, 145), width=1)
        d.ellipse([int(w * 0.28), int(h * 0.16), int(w * 0.72), int(h * 0.60)], fill=(255, 125, 72))
        d.rectangle([int(w * 0.14), int(h * 0.68), int(w * 0.86), int(h * 0.76)], fill=(70, 235, 245))
        arr = np.asarray(im, dtype=np.float32)
        arr[::2, :, :] *= 0.72
        return np.clip(arr, 0, 255).astype(np.uint8)

    # clean_professional (default balanced presentation card)
    bg = (
        np.stack([210 - 20 * ny, 220 - 15 * ny, 232 - 10 * nx], axis=-1)
        if rng.random() > 0.5
        else np.stack([32 + 18 * ny, 44 + 22 * ny, 62 + 28 * ny], axis=-1)
    )
    im = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle(
        [int(w * 0.18), int(h * 0.22), int(w * 0.82), int(h * 0.78)],
        radius=14,
        fill=(75, 125, 195),
        outline=(235, 242, 252),
        width=2,
    )
    return np.asarray(im, dtype=np.uint8)


def _extract_thumbnail_patches(rgb: np.ndarray) -> np.ndarray:
    """Return 2 NCHW 32x32 float32 patches (full resized view + center 68% crop)."""
    h, w = rgb.shape[:2]
    full32 = cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    y0, y1 = int(h * 0.16), max(int(h * 0.84), int(h * 0.16) + 8)
    x0, x1 = int(w * 0.16), max(int(w * 0.84), int(w * 0.16) + 8)
    cen32 = cv2.resize(rgb[y0:y1, x0:x1], (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    batch = np.stack([full32, cen32], axis=0).transpose(0, 3, 1, 2)
    return batch.astype(np.float32)


def _heuristic_style_prior(rgb: np.ndarray) -> tuple[dict[str, float], list[str]]:
    """Deterministic CV color/luminance/noise/scanline style prior paired cleanly with CNN probs."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    mean_v = float(np.mean(hsv[:, :, 2])) / 255.0
    mean_s = float(np.mean(hsv[:, :, 1])) / 255.0
    r_m, g_m, b_m = [float(np.mean(rgb[:, :, c])) / 255.0 for c in range(3)]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    row_diff = float(np.mean(np.abs(np.diff(gray, axis=0))))
    col_diff = float(np.mean(np.abs(np.diff(gray, axis=1))))
    lap_med = float(np.median(np.abs(cv2.Laplacian(gray, cv2.CV_32F))))

    scores = {k: 0.08 for k in AESTHETIC_CLASSES}
    cues: list[str] = []

    if mean_v > 0.78 and mean_s < 0.14:
        scores["minimalist"] += 0.45
        cues.append("Bright open whitespace & low saturation (Minimalist cue)")
    if b_m > r_m + 0.08 and b_m > g_m * 0.95:
        if g_m > 0.48 and mean_v > 0.52:
            scores["frutiger_aero"] += 0.35
            cues.append("Luminous cyan/sky gradient tones (Frutiger Aero cue)")
        else:
            scores["y2k_depthcore"] += 0.35
            cues.append("Cool deep-cobalt palette (Y2K / Depthcore cue)")
    if row_diff > col_diff * 1.38 and mean_s > 0.35:
        scores["retro_digital"] += 0.42
        cues.append("Horizontal scanline rhythm & vibrant chroma (Retro Digital cue)")
    if lap_med > 5.5 and r_m >= b_m and mean_v < 0.55:
        scores["grunge_experimental"] += 0.38
        cues.append("Organic surface grain & warm muted ground (Grunge cue)")
    if 0.12 <= mean_s <= 0.35 and 0.42 <= mean_v <= 0.72 and lap_med >= 2.2:
        scores["genx_softclub"] += 0.26
        cues.append("Soft midtone haze & gentle contrast (Gen X Soft Club cue)")
    if mean_s < 0.25 and abs(r_m - b_m) < 0.08 and mean_v < 0.78:
        scores["editorial"] += 0.24
        scores["clean_professional"] += 0.22
        cues.append("Balanced neutral editorial contrast")

    tot = sum(scores.values())
    norm_scores = {k: v / max(1e-5, tot) for k, v in scores.items()}
    return norm_scores, cues[:3]


def detect_artwork_aesthetic(
    image_or_path: str | Path | np.ndarray | Image.Image,
    *,
    ckpt_path: Path = DEFAULT_AESTHETIC_CKPT,
    backend: str = "im2col",
) -> AestheticPrediction:
    """Auto-detect an artwork's aesthetic style using our trained CSC434 CNN + CV cues."""
    if isinstance(image_or_path, np.ndarray):
        rgb = image_or_path[:, :, :3].astype(np.uint8)
    elif isinstance(image_or_path, Image.Image):
        rgb = np.asarray(ImageOps.exif_transpose(image_or_path).convert("RGB"), dtype=np.uint8)
    else:
        with Image.open(image_or_path) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)

    prior, cues = _heuristic_style_prior(rgb)
    cnn_probs = {k: 1.0 / len(AESTHETIC_CLASSES) for k in AESTHETIC_CLASSES}

    if ckpt_path.is_file():
        model = build_aesthetic_cnn(backend=backend)
        meta = load_checkpoint(model, ckpt_path) or {}
        classes = tuple(meta.get("classes", AESTHETIC_CLASSES))
        temp = float(meta.get("temperature", 1.15))
        batch = _extract_thumbnail_patches(rgb)
        logits = model.forward(batch)
        probs_mean = _softmax(logits, temp=temp).mean(axis=0)
        cnn_probs = {cls_name: float(probs_mean[i]) for i, cls_name in enumerate(classes) if cls_name in AESTHETIC_CLASSES}

    blended = {
        k: 0.70 * cnn_probs.get(k, 0.0) + 0.30 * prior.get(k, 0.0)
        for k in AESTHETIC_CLASSES
    }
    ranked = sorted(blended.items(), key=lambda kv: kv[1], reverse=True)
    best_id, best_conf = ranked[0]
    if not cues:
        cues = [f"CNN matched visual signature of '{AESTHETIC_LABELS.get(best_id, best_id)}'"]

    return AestheticPrediction(
        predicted_style=best_id,
        display_name=AESTHETIC_LABELS.get(best_id, best_id),
        confidence=round(float(best_conf), 4),
        top_candidates=[
            {"style": k, "display_name": AESTHETIC_LABELS.get(k, k), "confidence": round(float(v), 4)}
            for k, v in ranked[:3]
        ],
        visual_cues=cues,
    )
