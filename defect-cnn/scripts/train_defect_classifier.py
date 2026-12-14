"""Generate synthetic defect dataset, train custom CNN, calibrate, and evaluate."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from defect_cnn.dataset import DEFECT_CLASSES, _generate_source_artwork, generate_defect_dataset
from defect_cnn.model import DefectClassifierModel, build_defect_cnn
from engine.losses import SoftmaxCrossEntropy
from engine.optimizer import Adam
from scripts.train_utils import calibrate_temperature, classification_metrics, evaluate_logits


def _evaluate_artistic_edge_cases(clf: DefectClassifierModel) -> list[dict]:
    """Evaluate CNN behavior on intentionally stylized artwork (film grain, pixel art, soft glow)."""
    rng = np.random.default_rng(9001)
    base = _generate_source_artwork(999, size=128)
    arr = np.asarray(base, dtype=np.float32)

    grain_arr = np.clip(arr + rng.normal(0.0, 9.0, size=arr.shape), 0, 255).astype(np.uint8)
    pix_arr = np.asarray(
        base.resize((32, 32), resample=Image.Resampling.NEAREST).resize((128, 128), resample=Image.Resampling.NEAREST),
        dtype=np.uint8,
    )
    glow_arr = np.asarray(base.filter(ImageFilter.GaussianBlur(radius=1.5)), dtype=np.uint8)

    cases = [
        ("intentional_film_grain", grain_arr),
        ("intentional_pixel_art", pix_arr),
        ("intentional_soft_glow", glow_arr),
    ]
    reports = []
    for name, img_arr in cases:
        patch = np.transpose(img_arr[48:80, 48:80, :].astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        preds, raw, cal = clf.predict_batch(patch)
        idx = int(preds[0])
        reports.append(
            {
                "case": name,
                "predicted_defect": clf.classes[idx],
                "model_score": round(float(raw[0, idx]), 4),
                "calibrated_prob": round(float(cal[0, idx]), 4),
                "note": "CNN detects visual signal only; downstream policy determines whether to preserve or correct.",
            }
        )
    return reports


def main() -> None:
    data_dir = REPO_ROOT / "data" / "synthetic_defects"
    ds = generate_defect_dataset(
        num_sources=160,
        patches_per_class_per_source=5,
        patch_size=32,
        seed=42,
        save_dir=data_dir,
    )
    x_train, y_train = ds["x_train"], ds["y_train"]
    x_val, y_val = ds["x_val"], ds["y_val"]
    x_test, y_test = ds["x_test"], ds["y_test"]
    print(f"Dataset shapes -> train: {x_train.shape}, val: {x_val.shape}, test: {x_test.shape}")

    model = build_defect_cnn(len(DEFECT_CLASSES), backend="im2col", seed=42)
    criterion = SoftmaxCrossEntropy()
    opt = Adam(model.parameters(), lr=2.5e-3)
    rng = np.random.default_rng(42)

    epochs = 16
    batch_size = 64
    best_val_acc = -1.0
    ckpt_path = REPO_ROOT / "models" / "defect_cnn_v1.npz"
    history = []

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        perm = rng.permutation(len(x_train))
        loss_sum = 0.0
        steps = 0
        for s in range(0, len(x_train), batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            logits = model.forward(x_train[idx])
            loss = criterion.forward(logits, y_train[idx])
            model.backward(criterion.backward())
            opt.step()
            loss_sum += loss
            steps += 1

        val_logits = evaluate_logits(model, x_val)
        val_preds = np.argmax(val_logits, axis=1)
        val_acc = float(np.mean(val_preds == y_val))
        dt = time.perf_counter() - t0
        history.append(
            {"epoch": epoch, "train_loss": round(loss_sum / steps, 4), "val_acc": round(val_acc, 4), "time_s": round(dt, 2)}
        )
        print(f"Epoch {epoch:2d}/{epochs} | train_loss={loss_sum/steps:.4f} | val_acc={val_acc*100:.2f}% | {dt:.2f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            DefectClassifierModel(model, backend="im2col").save(ckpt_path, metadata={"epoch": epoch, "val_acc": val_acc})

    total_train_s = time.perf_counter() - t_start
    best_clf = DefectClassifierModel.load(ckpt_path, backend="im2col")
    val_logits = evaluate_logits(best_clf.model, x_val)
    temp = calibrate_temperature(val_logits, y_val)
    best_clf.temperature = temp
    best_clf.save(ckpt_path, metadata={"best_val_acc": best_val_acc, "temperature": temp})

    test_logits = evaluate_logits(best_clf.model, x_test)
    test_preds = np.argmax(test_logits, axis=1)
    test_metrics = classification_metrics(y_test, test_preds, DEFECT_CLASSES)
    edge_cases = _evaluate_artistic_edge_cases(best_clf)

    summary = {
        "model_path": str(ckpt_path.relative_to(REPO_ROOT)),
        "total_train_time_s": round(total_train_s, 2),
        "best_val_acc": round(best_val_acc, 4),
        "calibrated_temperature": round(temp, 4),
        "test_metrics": test_metrics,
        "artistic_edge_cases": edge_cases,
        "history": history,
    }
    metrics_path = REPO_ROOT / "models" / "defect_cnn_v1_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nHeld-out test accuracy: {test_metrics['accuracy']*100:.2f}% (T={temp:.3f})")
    print("Per-class metrics:", json.dumps(test_metrics["per_class"], indent=2))
    print("Artistic edge cases:", json.dumps(edge_cases, indent=2))


if __name__ == "__main__":
    main()
