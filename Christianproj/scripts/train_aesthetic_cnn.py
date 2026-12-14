"""Train and evaluate the custom CSC434 CNN aesthetic style classifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from designqc.classifier.aesthetic import (
    AESTHETIC_CLASSES,
    DEFAULT_AESTHETIC_CKPT,
    _extract_thumbnail_patches,
    build_aesthetic_cnn,
    generate_aesthetic_sample,
)
from engine.losses import SoftmaxCrossEntropy
from engine.optimizer import Adam
from engine.serialization import save_checkpoint


def _build_split(samples_per_class: int, seed_offset: int) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for cls_idx, style_id in enumerate(AESTHETIC_CLASSES):
        for i in range(samples_per_class):
            rgb = generate_aesthetic_sample(style_id, seed=seed_offset + cls_idx * 1000 + i, size=192)
            patches = _extract_thumbnail_patches(rgb)
            for p in patches:
                xs.append(p)
                ys.append(cls_idx)
    return np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.int64)


def main() -> None:
    x_train, y_train = _build_split(samples_per_class=40, seed_offset=10_000)
    x_test, y_test = _build_split(samples_per_class=12, seed_offset=90_000)

    model = build_aesthetic_cnn(num_classes=len(AESTHETIC_CLASSES), backend="im2col", seed=42)
    loss_fn = SoftmaxCrossEntropy()
    opt = Adam(model.parameters(), lr=0.0025)

    rng = np.random.default_rng(42)
    batch_size = 32
    epochs = 28
    for ep in range(epochs):
        perm = rng.permutation(len(x_train))
        ep_loss = 0.0
        steps = 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = x_train[idx], y_train[idx]
            opt.zero_grad()
            logits = model.forward(xb)
            ep_loss += loss_fn.forward(logits, yb)
            grad = loss_fn.backward()
            model.backward(grad)
            opt.step()
            steps += 1
        if (ep + 1) % 7 == 0 or ep == epochs - 1:
            test_logits = model.forward(x_test)
            test_acc = float(np.mean(np.argmax(test_logits, axis=1) == y_test))
            print(f"Epoch {ep+1:02d}/{epochs} | loss={ep_loss/steps:.4f} | heldout_acc={test_acc*100:.2f}%")

    test_logits = model.forward(x_test)
    preds = np.argmax(test_logits, axis=1)
    test_acc = float(np.mean(preds == y_test))
    per_class = {}
    for cls_idx, style_id in enumerate(AESTHETIC_CLASSES):
        mask = y_test == cls_idx
        per_class[style_id] = round(float(np.mean(preds[mask] == cls_idx)), 4)

    DEFAULT_AESTHETIC_CKPT.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        model,
        DEFAULT_AESTHETIC_CKPT,
        metadata={"classes": list(AESTHETIC_CLASSES), "temperature": 1.15, "heldout_accuracy": test_acc},
    )
    metrics_path = REPO_ROOT / "models" / "aesthetic_cnn_v1_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "checkpoint": str(DEFAULT_AESTHETIC_CKPT.name),
                "classes": list(AESTHETIC_CLASSES),
                "train_samples": int(len(x_train)),
                "test_samples": int(len(x_test)),
                "heldout_accuracy": round(test_acc, 4),
                "per_class_recall": per_class,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {DEFAULT_AESTHETIC_CKPT} (heldout_acc={test_acc*100:.2f}%)")


if __name__ == "__main__":
    main()
