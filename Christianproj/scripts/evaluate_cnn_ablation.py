"""Compare 32x32 5-class, 32x32 8-class, and 64x64 5-class custom CNN defect classifiers."""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from designqc.classifier.dataset import (
    DEFECT_CLASSES,
    _apply_defect,
    _generate_source_artwork,
    _sample_informative_coords,
)
from designqc.classifier.model import DefectClassifierModel
from engine.layers import Conv2D, Flatten, Linear, MaxPool2D, ReLU, Sequential
from engine.losses import SoftmaxCrossEntropy
from engine.optimizer import Adam

EXTENDED_8_CLASSES: tuple[str, ...] = DEFECT_CLASSES + (
    "oversharpened",
    "color_banding",
    "weak_contrast",
)


def _apply_extended_defect(
    img: Image.Image, defect_name: str, rng: np.random.Generator
) -> Image.Image:
    if defect_name in DEFECT_CLASSES:
        out, _, _ = _apply_defect(img, defect_name, rng)
        return out
    if defect_name == "oversharpened":
        pct = int(rng.integers(240, 420))
        return img.filter(ImageFilter.UnsharpMask(radius=1.6, percent=pct, threshold=0))
    if defect_name == "color_banding":
        bits = int(rng.integers(2, 4))
        arr = np.asarray(img, dtype=np.uint8)
        step = 256 // (1 << bits)
        banded = ((arr // step) * step + step // 2).clip(0, 255).astype(np.uint8)
        return Image.fromarray(banded, mode="RGB")
    if defect_name == "weak_contrast":
        factor = float(rng.uniform(0.28, 0.48))
        return ImageEnhance.Contrast(img).enhance(factor)
    raise ValueError(defect_name)


def _build_dataset(classes: tuple[str, ...], num_sources: int, patches_per_cls: int, patch_size: int, seed: int):
    rng = np.random.default_rng(seed)
    sids = np.arange(num_sources)
    rng.shuffle(sids)
    n_tr = int(round(0.7 * num_sources))
    n_va = int(round(0.15 * num_sources))
    split_map = {}
    for sid in sids[:n_tr]:
        split_map[int(sid)] = "train"
    for sid in sids[n_tr : n_tr + n_va]:
        split_map[int(sid)] = "val"
    for sid in sids[n_tr + n_va :]:
        split_map[int(sid)] = "test"

    buckets = {"train": ([], []), "val": ([], []), "test": ([], [])}
    for sid in range(num_sources):
        sp = split_map[sid]
        src = _generate_source_artwork(2000 + sid, size=384)
        clean_arr = np.asarray(src, dtype=np.uint8)
        for lbl, cls_name in enumerate(classes):
            deg = _apply_extended_defect(src, cls_name, rng)
            deg_arr = np.asarray(deg, dtype=np.float32) / 255.0
            coords = _sample_informative_coords(clean_arr, patch_size, patches_per_cls, rng)
            for y, x in coords:
                p = np.transpose(deg_arr[y : y + patch_size, x : x + patch_size, :], (2, 0, 1))
                buckets[sp][0].append(p)
                buckets[sp][1].append(lbl)

    out = {}
    for sp, (xs, ys) in buckets.items():
        x_arr = np.stack(xs, axis=0).astype(np.float32)
        y_arr = np.array(ys, dtype=np.int64)
        perm = rng.permutation(len(y_arr))
        out[f"x_{sp}"] = x_arr[perm]
        out[f"y_{sp}"] = y_arr[perm]
    return out


def _build_cnn_for_size(num_classes: int, patch_size: int, seed: int = 42) -> Sequential:
    rng = np.random.default_rng(seed)
    layers = [
        Conv2D(3, 16, kernel_size=3, padding=1, backend="im2col", rng=rng),
        ReLU(),
        Conv2D(16, 24, kernel_size=3, padding=1, backend="im2col", rng=rng),
        ReLU(),
        MaxPool2D(2),  # 16 (or 32 for 64px)
        Conv2D(24, 32, kernel_size=3, padding=1, backend="im2col", rng=rng),
        ReLU(),
        MaxPool2D(2),  # 8 (or 16 for 64px)
        MaxPool2D(2),  # 4 (or 8 for 64px)
    ]
    if patch_size == 64:
        layers.append(MaxPool2D(2))  # -> 4x4
    layers.extend([Flatten(), Linear(32 * 4 * 4, 64, rng=rng), ReLU(), Linear(64, num_classes, rng=rng)])
    return Sequential(layers)


def _train_and_eval(name: str, classes: tuple[str, ...], patch_size: int, num_sources: int, epochs: int) -> dict:
    ds = _build_dataset(classes, num_sources=num_sources, patches_per_cls=3, patch_size=patch_size, seed=77)
    x_tr, y_tr = ds["x_train"], ds["y_train"]
    x_va, y_va = ds["x_val"], ds["y_val"]
    x_te, y_te = ds["x_test"], ds["y_test"]

    model = _build_cnn_for_size(len(classes), patch_size, seed=77)
    crit = SoftmaxCrossEntropy()
    opt = Adam(model.parameters(), lr=2.5e-3)
    rng = np.random.default_rng(77)

    t0 = time.perf_counter()
    best_val = -1.0
    best_params = None
    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(x_tr))
        for s in range(0, len(x_tr), 64):
            idx = perm[s : s + 64]
            opt.zero_grad()
            loss = crit.forward(model.forward(x_tr[idx]), y_tr[idx])
            model.backward(crit.backward())
            opt.step()
        val_preds = np.argmax(np.concatenate([model.forward(x_va[i : i + 64]) for i in range(0, len(x_va), 64)], axis=0), axis=1)
        val_acc = float(np.mean(val_preds == y_va))
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p, _ in model.parameters()]
        print(f"[{name}] Epoch {ep}/{epochs} val_acc={val_acc*100:.2f}%")

    train_s = time.perf_counter() - t0
    if best_params is not None:
        for (p, _), bp in zip(model.parameters(), best_params):
            p[...] = bp

    te_logits = np.concatenate([model.forward(x_te[i : i + 64]) for i in range(0, len(x_te), 64)], axis=0)
    te_preds = np.argmax(te_logits, axis=1)
    te_acc = float(np.mean(te_preds == y_te))

    # Measure batch-16 inference latency
    probe = x_te[:16]
    _ = model.forward(probe)
    t_inf = []
    for _ in range(8):
        ti0 = time.perf_counter()
        _ = model.forward(probe)
        t_inf.append((time.perf_counter() - ti0) * 1000.0)

    per_cls = {}
    for ci, cname in enumerate(classes):
        tp = int(np.sum((y_te == ci) & (te_preds == ci)))
        fp = int(np.sum((y_te != ci) & (te_preds == ci)))
        fn = int(np.sum((y_te == ci) & (te_preds != ci)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-12, prec + rec)
        per_cls[cname] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    return {
        "name": name,
        "patch_size": patch_size,
        "num_classes": len(classes),
        "train_samples": int(len(x_tr)),
        "test_samples": int(len(x_te)),
        "train_time_s": round(train_s, 2),
        "best_val_acc": round(best_val, 4),
        "test_acc": round(te_acc, 4),
        "batch16_infer_ms": round(float(np.mean(t_inf)), 2),
        "per_class": per_cls,
    }


def main() -> None:
    v1_metrics = json.loads((REPO_ROOT / "models" / "defect_cnn_v1_metrics.json").read_text(encoding="utf-8"))
    clf_v1 = DefectClassifierModel.load(REPO_ROOT / "models" / "defect_cnn_v1.npz", backend="im2col")
    probe32 = np.zeros((16, 3, 32, 32), dtype=np.float32)
    _ = clf_v1.model.forward(probe32)
    t32 = []
    for _ in range(8):
        t0 = time.perf_counter()
        _ = clf_v1.model.forward(probe32)
        t32.append((time.perf_counter() - t0) * 1000.0)

    res_v1 = {
        "name": "32x32_5class_v1",
        "patch_size": 32,
        "num_classes": 5,
        "train_samples": 2800,
        "test_samples": 600,
        "train_time_s": v1_metrics["total_train_time_s"],
        "best_val_acc": v1_metrics["best_val_acc"],
        "test_acc": v1_metrics["test_metrics"]["accuracy"],
        "batch16_infer_ms": round(float(np.mean(t32)), 2),
        "per_class": v1_metrics["test_metrics"]["per_class"],
    }

    res_8cls = _train_and_eval("32x32_8class", EXTENDED_8_CLASSES, patch_size=32, num_sources=90, epochs=10)
    res_64px = _train_and_eval("64x64_5class", DEFECT_CLASSES, patch_size=64, num_sources=70, epochs=8)

    summary = {"variants": [res_v1, res_8cls, res_64px]}
    out_path = REPO_ROOT / "models" / "cnn_ablation_study.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
