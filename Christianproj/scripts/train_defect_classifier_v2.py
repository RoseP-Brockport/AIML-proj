"""Train & rigorously validate defect_cnn_v2.npz against defect_cnn_v1.npz (pure CSC434 CNN)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import minimize_scalar

from designqc.classifier.dataset import (
    DEFECT_CLASSES,
    generate_defect_dataset,
    generate_diverse_source_artwork,
    generate_real_style_validation_set,
    generate_v2_defect_dataset,
)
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
        "macro_f1": round(float(np.mean([v["f1"] for v in per_class.values()])), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _evaluate_clean_typography_stress(clf: DefectClassifierModel) -> dict:
    """Measure clean-class preservation on crisp lossless typography & minimalist posters."""
    rng = np.random.default_rng(77001)
    patches = []
    # Anti-aliased supersampled typography stress test (realistic vector/font rasterization)
    words = ["TYPOGRAPHY", "ARCHIVE", "POSTER", "2026", "EDITORIAL", "STUDIO"]
    for i in range(40):
        img = Image.new("RGB", (384, 384), tuple(int(v) for v in rng.integers(15, 240, size=3)))
        dr = ImageDraw.Draw(img)
        if i % 2 == 0:
            dr.rectangle([24, 24, 360, 360], outline=(242, 244, 250), width=4)
        for row in range(3):
            try:
                fnt = ImageFont.load_default(size=int(rng.integers(28, 60)))
            except TypeError:
                fnt = ImageFont.load_default()
            dr.text((32, 40 + row * 96), words[(i + row) % len(words)], fill=(245, 245, 250) if i % 2 == 0 else (20, 22, 28), font=fnt)
        img = img.resize((192, 192), resample=Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        for py, px in [(16, 16), (64, 32), (112, 48)]:
            patches.append(np.transpose(arr[py : py + 32, px : px + 32, :], (2, 0, 1)))
    batch = np.stack(patches, axis=0).astype(np.float32)
    preds, _, cal = clf.predict_batch(batch)
    clean_idx = clf.classes.index("clean")
    clean_acc = float(np.mean(preds == clean_idx))
    jpeg_fp = float(np.mean(preds == clf.classes.index("jpeg_artifacts")))
    pix_fp = float(np.mean(preds == clf.classes.index("pixelated")))
    return {
        "samples": int(len(batch)),
        "clean_accuracy": round(clean_acc, 4),
        "mean_clean_prob": round(float(np.mean(cal[:, clean_idx])), 4),
        "jpeg_false_positive_rate": round(jpeg_fp, 4),
        "pixelated_false_positive_rate": round(pix_fp, 4),
    }


def main() -> None:
    print("Generating V2 source-split diverse dataset...", flush=True)
    ds_v2 = generate_v2_defect_dataset(
        num_sources=160,
        patches_per_class_per_source=5,
        patch_size=32,
        seed=2026,
        source_offset=1000,
    )
    x_train, y_train = ds_v2["x_train"], ds_v2["y_train"]
    x_val, y_val = ds_v2["x_val"], ds_v2["y_val"]
    x_test, y_test = ds_v2["x_test"], ds_v2["y_test"]
    print(f"V2 dataset shapes -> train: {x_train.shape}, val: {x_val.shape}, test: {x_test.shape}", flush=True)

    # Warm-start from defect_cnn_v1 baseline to preserve V1 capabilities while mastering diverse artwork
    v1_path = REPO_ROOT / "models" / "defect_cnn_v1.npz"
    model = DefectClassifierModel.load(v1_path, backend="im2col").model
    criterion = SoftmaxCrossEntropy()
    opt = Adam(model.parameters(), lr=1.1e-3)
    rng = np.random.default_rng(2026)

    epochs = 12
    batch_size = 96
    best_val_acc = -1.0
    ckpt_v2 = REPO_ROOT / "models" / "defect_cnn_v2.npz"
    history = []

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        if epoch == 7:
            opt.lr = 5.0e-4
        elif epoch == 10:
            opt.lr = 2.5e-4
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
        val_acc = float(np.mean(np.argmax(val_logits, axis=1) == y_val))
        dt = time.perf_counter() - t0
        history.append({"epoch": epoch, "train_loss": round(loss_sum / steps, 4), "val_acc": round(val_acc, 4), "time_s": round(dt, 2)})
        print(f"Epoch {epoch:2d}/{epochs} | loss={loss_sum/steps:.4f} | val_acc={val_acc*100:.2f}% | {dt:.2f}s", flush=True)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            DefectClassifierModel(model, backend="im2col").save(ckpt_v2, metadata={"epoch": epoch, "val_acc": val_acc, "version": "v2"})

    total_train_s = time.perf_counter() - t_start
    best_v2 = DefectClassifierModel.load(ckpt_v2, backend="im2col")
    temp = _calibrate_temperature(_evaluate_logits(best_v2.model, x_val), y_val)
    best_v2.temperature = temp
    best_v2.save(ckpt_v2, metadata={"best_val_acc": best_val_acc, "temperature": temp, "version": "v2"})

    # Head-to-head comparison: V1 baseline vs V2 on 4 distinct evaluations!
    v1_path = REPO_ROOT / "models" / "defect_cnn_v1.npz"
    clf_v1 = DefectClassifierModel.load(v1_path, backend="im2col")

    ds_orig = generate_defect_dataset(num_sources=160, patches_per_class_per_source=5, patch_size=32, seed=42)
    ds_real = generate_real_style_validation_set(num_sources=60, patches_per_class_per_source=5, patch_size=32, seed=95_000)

    def _bench(clf: DefectClassifierModel, label: str) -> dict:
        v2_preds = np.argmax(_evaluate_logits(clf.model, x_test), axis=1)
        orig_preds = np.argmax(_evaluate_logits(clf.model, ds_orig["x_test"]), axis=1)
        real_preds = np.argmax(_evaluate_logits(clf.model, ds_real["x"]), axis=1)
        return {
            "label": label,
            "v2_diverse_test": _classification_metrics(y_test, v2_preds, DEFECT_CLASSES),
            "v1_synthetic_test": _classification_metrics(ds_orig["y_test"], orig_preds, DEFECT_CLASSES),
            "disjoint_real_style_val": _classification_metrics(ds_real["y"], real_preds, DEFECT_CLASSES),
            "typography_clean_stress": _evaluate_clean_typography_stress(clf),
        }

    comp = {
        "v1_baseline": _bench(clf_v1, "defect_cnn_v1"),
        "v2_candidate": _bench(best_v2, "defect_cnn_v2"),
        "total_train_time_s": round(total_train_s, 2),
        "calibrated_temperature_v2": round(temp, 4),
        "history": history,
    }
    out_json = REPO_ROOT / "models" / "defect_cnn_v2_metrics.json"
    out_json.write_text(json.dumps(comp, indent=2), encoding="utf-8")

    for k in ("v1_baseline", "v2_candidate"):
        b = comp[k]
        print(
            f"\n[{b['label']}] V2_test={b['v2_diverse_test']['accuracy']*100:.2f}% | "
            f"V1_test={b['v1_synthetic_test']['accuracy']*100:.2f}% | "
            f"Disjoint_RealStyle={b['disjoint_real_style_val']['accuracy']*100:.2f}% | "
            f"Typo_CleanAcc={b['typography_clean_stress']['clean_accuracy']*100:.2f}% "
            f"(JPEG_FP={b['typography_clean_stress']['jpeg_false_positive_rate']*100:.1f}%, "
            f"Pix_FP={b['typography_clean_stress']['pixelated_false_positive_rate']*100:.1f}%)"
        )


if __name__ == "__main__":
    main()
