"""Shared inference, calibration, and metrics for defect classifier scripts."""

from __future__ import annotations

import time

import numpy as np

from designqc.classifier.model import softmax


def evaluate_logits(model, x: np.ndarray, batch_size: int = 128) -> np.ndarray:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    was_training = getattr(model, "training", False)
    try:
        if hasattr(model, "eval"):
            model.eval()
        if len(x) == 0:
            return model.forward(x)
        outs = []
        for i in range(0, len(x), batch_size):
            outs.append(model.forward(x[i : i + batch_size]))
        return np.concatenate(outs, axis=0)
    finally:
        if was_training and hasattr(model, "train"):
            model.train()


def augment_patch_batch(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply independent D4 transforms (shape-preserving transforms for rectangles)."""
    if x.ndim != 4:
        raise ValueError("x must have shape (N, C, H, W)")
    if len(x) == 0:
        return np.ascontiguousarray(x, dtype=np.float32)
    out = np.array(x, dtype=np.float32, copy=True, order="C")
    n = len(out)
    hflip = rng.random(n) < 0.5
    vflip = rng.random(n) < 0.5
    out[hflip] = out[hflip, :, :, ::-1]
    out[vflip] = out[vflip, :, ::-1, :]
    square = out.shape[2] == out.shape[3]
    ks = rng.integers(0, 4, size=n) if square else 2 * rng.integers(0, 2, size=n)
    for k in ((1, 2, 3) if square else (2,)):
        mask = ks == k
        out[mask] = np.rot90(out[mask], k=k, axes=(2, 3))
    return np.ascontiguousarray(out, dtype=np.float32)


def benchmark_inference_latency(
    model, x: np.ndarray, *, batch_size: int = 96, warmup_batches: int = 1, repeats: int = 3
) -> dict[str, float]:
    """Measure mean full-pass CPU latency, restoring the caller's training mode."""
    if len(x) == 0:
        raise ValueError("x must contain at least one sample")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if warmup_batches < 0:
        raise ValueError("warmup_batches must be nonnegative")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    was_training = getattr(model, "training", False)
    try:
        if hasattr(model, "eval"):
            model.eval()
        for i in range(warmup_batches):
            start = (i * batch_size) % len(x)
            model.forward(x[start : start + batch_size])
        elapsed = []
        for _ in range(repeats):
            start = time.perf_counter()
            for offset in range(0, len(x), batch_size):
                model.forward(x[offset : offset + batch_size])
            elapsed.append(time.perf_counter() - start)
        mean_total_ms = float(np.mean(elapsed)) * 1000.0
        ms_per_sample = mean_total_ms / len(x)
        return {
            "samples": int(len(x)),
            "batch_size": int(batch_size),
            "mean_total_ms": round(mean_total_ms, 3),
            "ms_per_sample": round(ms_per_sample, 4),
            "ms_per_batch_96": round(ms_per_sample * 96.0, 3),
        }
    finally:
        if was_training and hasattr(model, "train"):
            model.train()


def calibrate_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    def nll(temp: float) -> float:
        probs = softmax(val_logits, temperature=temp)
        p = np.clip(probs[np.arange(len(val_y)), val_y], 1e-12, 1.0)
        return float(-np.mean(np.log(p)))

    try:
        from scipy.optimize import minimize_scalar

        res = minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded")
        return float(res.x)
    except ImportError:
        # Pure-NumPy golden-section search fallback
        lo, hi = 0.3, 5.0
        phi = (np.sqrt(5.0) - 1.0) / 2.0
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        fc, fd = nll(c), nll(d)
        for _ in range(40):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - phi * (hi - lo)
                fc = nll(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + phi * (hi - lo)
                fd = nll(d)
        return float(0.5 * (lo + hi))


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: tuple[str, ...],
    *,
    include_macro_f1: bool = False,
    include_fpr: bool = True,
    include_support: bool = True,
    include_confusion_matrix: bool = True,
) -> dict:
    """Compute rounded classification metrics for integer class labels."""
    n_c = len(classes)
    cm = np.zeros((n_c, n_c), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    total = int(np.sum(cm))
    per_class = {}
    for c_idx, name in enumerate(classes):
        tp = int(cm[c_idx, c_idx])
        fp = int(np.sum(cm[:, c_idx]) - tp)
        support = int(np.sum(cm[c_idx, :]))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, support)
        f1 = (2 * prec * rec) / max(1e-12, prec + rec)
        metrics = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if include_fpr:
            metrics["false_positive_rate"] = round(fp / max(1, total - support), 4)
        if include_support:
            metrics["support"] = support
        per_class[name] = metrics

    result = {"accuracy": round(float(np.mean(y_true == y_pred)), 4)}
    if include_macro_f1:
        result["macro_f1"] = round(float(np.mean([v["f1"] for v in per_class.values()])), 4)
    result["per_class"] = per_class
    if include_confusion_matrix:
        result["confusion_matrix"] = cm.tolist()
    return result
