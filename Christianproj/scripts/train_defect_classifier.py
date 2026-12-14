"""Generate synthetic defect dataset, train custom CNN, calibrate, and evaluate."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.optimize import minimize_scalar

from designqc.classifier.dataset import DEFECT_CLASSES, _generate_source_artwork, generate_defect_dataset
from designqc.classifier.model import DefectClassifierModel, build_defect_cnn, softmax
from engine.losses import SoftmaxCrossEntropy
from engine.optimizer import Adam

REPO_ROOT = Path(__file__).resolve().parents[1]


def _evaluate_logits(model, x: np.ndarray, batch_size: int = 128) -> np.ndarray:
    outs = []
    for i in range(0, len(x), batch_size):
        outs.append(model.forward(x[i : i + batch_size]))
    return np.concatenate(outs, axis=0)


def _calibrate_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    def nll(temp: float) -> float:
        probs = softmax(val_logits, temperature=temp)
        p = np.clip(probs[np.arange(len(val_y)), val_y], 1e-12, 1.0)
        return float(-np.mean(np.log(p)))

    res = minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded")
    return float(res.x)


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: tuple[str, ...]) -> dict:
    n_c = len(classes)
    cm = np.zeros((n_c, n_c), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    per_class = {}
    for c_idx, name in enumerate(classes):
        tp = int(cm[c_idx, c_idx])
        fp = int(np.sum(cm[:, c_idx]) - tp)
        fn = int(np.sum(cm[c_idx, :]) - tp)
        tn = int(np.sum(cm) - tp - fp - fn)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec) / max(1e-12, prec + rec)
        fpr = fp / max(1, fp + tn)
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "false_positive_rate": round(fpr, 4),
            "support": int(np.sum(cm[c_idx, :])),
        }

    acc = float(np.mean(y_true == y_pred))
    return {
        "accuracy": round(acc, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _evaluate_artistic_edge_cases(clf: DefectClassifierModel) -> list[dict]:
    """Evaluate CNN behavior on intentionally stylized artwork (film grain, pixel art, soft glow)."""
    rng = np.random.default_rng(9001)
    base = _generate_source_artwork(999, size=128)
    arr = np.asarray(base, dtype=np.float32)

    # 1. Intentional subtle film grain
    grain_arr = np.clip(arr + rng.normal(0.0, 9.0, size=arr.shape), 0, 255).astype(np.uint8)
    # 2. Intentional pixel art (blocky 4x4 sprites)
    pix_arr = np.asarray(
        base.resize((32, 32), resample=Image.Resampling.NEAREST).resize((128, 128), resample=Image.Resampling.NEAREST),
        dtype=np.uint8,
    )
    # 3. Intentional soft glow/bloom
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
                "note": "CNN detects visual signal only; style profile determines whether to preserve or correct.",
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

        val_logits = _evaluate_logits(model, x_val)
        val_preds = np.argmax(val_logits, axis=1)
        val_acc = float(np.mean(val_preds == y_val))
        dt = time.perf_counter() - t0
        history.append(
            {"epoch": epoch, "train_loss": round(loss_sum / steps, 4), "val_acc": round(val_acc, 4), "time_s": round(dt, 2)}
        )
        print(f"Epoch {epoch:2d}/{epochs} | train_loss={loss_sum/steps:.4f} | val_acc={val_acc*100:.2f}% | {dt:.2f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            DefectClassifierModel(model, backend="c").save(ckpt_path, metadata={"epoch": epoch, "val_acc": val_acc})

    total_train_s = time.perf_counter() - t_start
    best_clf = DefectClassifierModel.load(ckpt_path, backend="c")
    val_logits = _evaluate_logits(best_clf.model, x_val)
    temp = _calibrate_temperature(val_logits, y_val)
    best_clf.temperature = temp
    best_clf.save(ckpt_path, metadata={"best_val_acc": best_val_acc, "temperature": temp})

    test_logits = _evaluate_logits(best_clf.model, x_test)
    test_preds = np.argmax(test_logits, axis=1)
    test_metrics = _classification_metrics(y_test, test_preds, DEFECT_CLASSES)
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
