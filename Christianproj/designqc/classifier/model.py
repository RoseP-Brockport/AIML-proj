"""Compact custom CNN defect classifier built on the custom NumPy/C engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from engine.layers import (
    BatchNorm2d,
    Conv2D,
    Dropout,
    Flatten,
    GlobalAvgMaxPool2D,
    Linear,
    MaxPool2D,
    ReLU,
    Sequential,
)
from engine.serialization import load_checkpoint, save_checkpoint

DEFECT_CLASSES: tuple[str, ...] = (
    "clean",
    "blur",
    "pixelated",
    "jpeg_artifacts",
    "noise",
)
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(DEFECT_CLASSES)}
VALID_ARCHS: tuple[str, ...] = ("v1", "v4")


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(1e-6, float(temperature))
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


def build_defect_cnn(
    num_classes: int = len(DEFECT_CLASSES),
    *,
    arch: str = "v1",
    backend: str = "auto",
    seed: int = 42,
    dropout: float = 0.2,
) -> Sequential:
    """Build the selected defect CNN architecture."""
    if arch == "v4":
        return build_defect_cnn_v4(num_classes=num_classes, backend=backend, seed=seed, dropout=dropout)
    if arch != "v1":
        raise ValueError(f"Unknown arch '{arch}'; expected one of {VALID_ARCHS}")

    rng = np.random.default_rng(seed)
    return Sequential(
        [
            Conv2D(3, 16, kernel_size=3, padding=1, backend=backend, rng=rng),
            ReLU(),                            # 16 x 32 x 32 (preserves 1px edges & 8x8 blocks)
            Conv2D(16, 24, kernel_size=3, padding=1, backend=backend, rng=rng),
            ReLU(),                            # 24 x 32 x 32
            MaxPool2D(pool_size=2, stride=2),  # 24 x 16 x 16
            Conv2D(24, 32, kernel_size=3, padding=1, backend=backend, rng=rng),
            ReLU(),                            # 32 x 16 x 16
            MaxPool2D(pool_size=2, stride=2),  # 32 x 8 x 8
            MaxPool2D(pool_size=2, stride=2),  # 32 x 4 x 4
            Flatten(),                         # 512
            Linear(32 * 4 * 4, 64, rng=rng),
            ReLU(),
            Linear(64, num_classes, rng=rng),
        ]
    )


def build_defect_cnn_v4(
    num_classes: int = len(DEFECT_CLASSES),
    *,
    backend: str = "auto",
    seed: int = 42,
    dropout: float = 0.2,
) -> Sequential:
    """Build the v4 CNN with batch normalization and global average/max pooling."""
    rng = np.random.default_rng(seed)
    return Sequential(
        [
            Conv2D(3, 24, kernel_size=3, stride=1, padding=1, backend=backend, rng=rng),
            BatchNorm2d(24),
            ReLU(),
            Conv2D(24, 32, kernel_size=3, stride=2, padding=1, backend=backend, rng=rng),
            BatchNorm2d(32),
            ReLU(),
            Conv2D(32, 48, kernel_size=3, stride=1, padding=1, backend=backend, rng=rng),
            BatchNorm2d(48),
            ReLU(),
            Conv2D(48, 64, kernel_size=3, stride=2, padding=1, backend=backend, rng=rng),
            BatchNorm2d(64),
            ReLU(),
            Conv2D(64, 64, kernel_size=3, stride=1, padding=1, backend=backend, rng=rng),
            BatchNorm2d(64),
            ReLU(),
            GlobalAvgMaxPool2D(),
            Dropout(dropout, rng=rng),
            Linear(128, num_classes, rng=rng),
        ]
    )


def count_parameters(model: Sequential) -> int:
    """Count the trainable scalar parameters in a model."""
    return sum(int(param.size) for param, _ in model.parameters())


class DefectClassifierModel:
    """Inference & checkpoint wrapper around the custom Sequential CNN."""

    def __init__(
        self,
        model: Sequential | None = None,
        *,
        classes: tuple[str, ...] = DEFECT_CLASSES,
        temperature: float = 1.0,
        backend: str = "auto",
        arch: str | None = None,
    ) -> None:
        self.classes = tuple(classes)
        self.temperature = float(temperature)
        if model is None:
            resolved_arch = arch or "v1"
            model = build_defect_cnn(len(self.classes), arch=resolved_arch, backend=backend)
        else:
            resolved_arch = arch or (
                "v4" if any(type(layer).__name__ == "BatchNorm2d" for layer in model.layers) else "v1"
            )
        self.model = model
        self.arch = resolved_arch

    def set_backend(self, backend: str) -> None:
        for layer in self.model.layers:
            if isinstance(layer, Conv2D):
                layer.backend = backend

    def predict_batch(self, patches_nchw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (pred_indices, raw_softmax_scores, calibrated_probs) for (N, 3, 32, 32)."""
        was_training = getattr(self.model, "training", False)
        if was_training:
            self.model.eval()
        try:
            logits = self.model.forward(patches_nchw.astype(np.float32, copy=False))
        finally:
            if was_training:
                self.model.train()
        raw_scores = softmax(logits, temperature=1.0)
        cal_probs = softmax(logits, temperature=self.temperature)
        preds = np.argmax(cal_probs, axis=1)
        return preds, raw_scores, cal_probs

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> Path:
        meta = dict(metadata or {})
        meta["arch"] = self.arch
        meta["classes"] = list(self.classes)
        meta["temperature"] = self.temperature
        return save_checkpoint(self.model, path, metadata=meta)

    @classmethod
    def load(cls, path: str | Path, *, backend: str = "auto") -> DefectClassifierModel:
        with np.load(path, allow_pickle=False) as data:
            meta = {}
            if "__metadata_json__" in data.files:
                meta = json.loads(str(data["__metadata_json__"].item())) or {}

        arch = str(meta.get("arch", "v1"))
        model = build_defect_cnn(len(meta.get("classes", DEFECT_CLASSES)), arch=arch, backend=backend)
        meta = load_checkpoint(model, path) or {}
        if hasattr(model, "eval"):
            model.eval()
        classes = tuple(meta.get("classes", DEFECT_CLASSES))
        temperature = float(meta.get("temperature", 1.0))
        return cls(model, classes=classes, temperature=temperature, backend=backend, arch=arch)
