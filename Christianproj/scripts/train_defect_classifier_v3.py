"""Train a defect CNN on KADID-10k and optional V2 synthetic patches."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from designqc.classifier.model import DEFECT_CLASSES, DefectClassifierModel, build_defect_cnn
from engine.layers import Conv2D
from engine.losses import SoftmaxCrossEntropy
from engine.optimizer import Adam
from scripts.train_utils import calibrate_temperature, classification_metrics, evaluate_logits


def _npz_path(value: str) -> Path:
    path = Path(value)
    return path if path.suffix == ".npz" else path.with_name(f"{path.name}.npz")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kadid-cache", type=_npz_path, default=REPO_ROOT / "data/kadid_patches_32.npz")
    parser.add_argument("--rebuild-cache", action="store_true", help="Regenerate the KADID patch cache.")
    parser.add_argument("--kadid-dir", type=Path, default=REPO_ROOT / "kadid10k")
    parser.add_argument(
        "--kadid-patches-per-class", type=int, default=16,
        help="Patches per class per reference source when building the cache.",
    )
    parser.add_argument("--levels", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--v2-sources", type=int, default=160, help="Use 0 for KADID-only training.")
    parser.add_argument("--v2-patches-per-class", type=int, default=5, help="Patches per class per V2 source.")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--init-from", type=Path, help="Initialize from this checkpoint (default V2, or V1 if absent).")
    init.add_argument("--from-scratch", action="store_true", help="Initialize with seeded random weights.")
    parser.add_argument("--backend", choices=Conv2D.VALID_BACKENDS, default="im2col")
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--output", type=_npz_path, default=REPO_ROOT / "models/defect_cnn_v3.npz")
    parser.add_argument("--metrics-out", type=Path, default=REPO_ROOT / "models/defect_cnn_v3_metrics.json")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.kadid_patches_per_class < 1 or args.v2_patches_per_class < 1:
        parser.error("patches per class must be positive")
    if args.v2_sources != 0 and args.v2_sources < 6:
        parser.error("--v2-sources must be 0 or at least 6 to populate all three splits")
    if args.init_from is not None and not args.init_from.is_file():
        parser.error(f"initialization checkpoint not found: {args.init_from}")
    return args


def _train(
    clf: DefectClassifierModel, dataset: dict, args: argparse.Namespace, output: Path
) -> tuple[float, list[dict]]:
    model = clf.model
    x_train, y_train = dataset["x_train"], dataset["y_train"]
    x_val, y_val = dataset["x_val"], dataset["y_val"]
    criterion = SoftmaxCrossEntropy()
    opt = Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    half_lr_epoch = max(2, math.ceil(0.55 * args.epochs))
    quarter_lr_epoch = max(2, math.ceil(0.80 * args.epochs))
    best_val_acc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        if epoch == quarter_lr_epoch:
            opt.lr = args.lr * 0.25
        elif epoch == half_lr_epoch:
            opt.lr = args.lr * 0.5
        start = time.perf_counter()
        permutation = rng.permutation(len(x_train))
        loss_sum = 0.0
        steps = 0
        for offset in range(0, len(x_train), args.batch_size):
            idx = permutation[offset : offset + args.batch_size]
            opt.zero_grad()
            logits = model.forward(x_train[idx])
            loss_sum += criterion.forward(logits, y_train[idx])
            model.backward(criterion.backward())
            opt.step()
            steps += 1

        val_logits = evaluate_logits(model, x_val)
        val_acc = float(np.mean(np.argmax(val_logits, axis=1) == y_val))
        train_loss = loss_sum / steps
        elapsed = time.perf_counter() - start
        history.append(
            {
                "epoch": epoch,
                "lr": opt.lr,
                "train_loss": round(train_loss, 4),
                "val_acc": round(val_acc, 4),
                "time_s": round(elapsed, 2),
            }
        )
        print(
            f"Epoch {epoch:2d}/{args.epochs} | loss={train_loss:.4f} | "
            f"val_acc={val_acc:.2%} | {elapsed:.2f}s",
            flush=True,
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            clf.save(output, metadata={"epoch": epoch, "val_acc": val_acc, "version": "v3"})

    return best_val_acc, history


def _benchmark(
    clf: DefectClassifierModel, label: str, datasets: dict[str, tuple[np.ndarray, np.ndarray]]
) -> dict:
    from scripts.train_defect_classifier_v2 import _evaluate_clean_typography_stress

    results = {"label": label}
    for name, (x, y) in datasets.items():
        preds = np.argmax(evaluate_logits(clf.model, x), axis=1)
        results[name] = classification_metrics(y, preds, DEFECT_CLASSES, include_macro_f1=True)
    results["typography_clean_stress"] = _evaluate_clean_typography_stress(clf)
    return results


def main() -> None:
    args = _parse_args()

    baseline_path = REPO_ROOT / "models/defect_cnn_v2.npz"
    if not baseline_path.is_file():
        baseline_path = REPO_ROOT / "models/defect_cnn_v1.npz"
    if not baseline_path.is_file():
        raise SystemExit("Benchmarking requires models/defect_cnn_v2.npz or models/defect_cnn_v1.npz.")

    from designqc.classifier.dataset import (
        generate_defect_dataset,
        generate_real_style_validation_set,
        generate_v2_defect_dataset,
    )
    from designqc.classifier.kadid import (
        generate_kadid_defect_dataset,
        load_cached_patch_dataset,
        mix_patch_datasets,
    )

    baseline = DefectClassifierModel.load(baseline_path, backend=args.backend)
    if args.from_scratch:
        model = build_defect_cnn(backend=args.backend, seed=args.seed)
        clf = DefectClassifierModel(model, backend=args.backend)
    else:
        clf = DefectClassifierModel.load(args.init_from or baseline_path, backend=args.backend)

    if args.kadid_cache.is_file() and not args.rebuild_cache:
        print(f"Loading KADID patches from {args.kadid_cache}", flush=True)
        kadid = load_cached_patch_dataset(args.kadid_cache)
    else:
        print(f"Generating KADID patches from {args.kadid_dir}", flush=True)
        kadid = generate_kadid_defect_dataset(
            args.kadid_dir,
            patch_size=32,
            patches_per_class_per_source=args.kadid_patches_per_class,
            levels=tuple(args.levels),
            seed=args.seed,
            save_path=args.kadid_cache,
        )

    datasets = [kadid]
    benchmarks = {"kadid_test": (kadid["x_test"], kadid["y_test"])}
    if args.v2_sources:
        print("Generating V2 source-split diverse dataset", flush=True)
        v2 = generate_v2_defect_dataset(
            num_sources=args.v2_sources,
            patches_per_class_per_source=args.v2_patches_per_class,
            patch_size=32,
            seed=args.seed,
            source_offset=1000,
        )
        datasets.append(v2)
        benchmarks["v2_diverse_test"] = (v2["x_test"], v2["y_test"])
    mixed = mix_patch_datasets(datasets, seed=args.seed)
    if any(classes != DEFECT_CLASSES for classes in (tuple(mixed["classes"]), clf.classes, baseline.classes)):
        raise SystemExit("Training data and checkpoints must use the standard defect class order.")
    print(
        f"Mixed patches | train={len(mixed['y_train'])} | val={len(mixed['y_val'])} | test={len(mixed['y_test'])}",
        flush=True,
    )

    output = args.output
    start = time.perf_counter()
    best_val_acc, history = _train(clf, mixed, args, output)
    total_train_s = time.perf_counter() - start
    candidate = DefectClassifierModel.load(output, backend=args.backend)
    temperature = calibrate_temperature(evaluate_logits(candidate.model, mixed["x_val"]), mixed["y_val"])
    candidate.temperature = temperature
    candidate.save(
        output,
        metadata={
            "best_val_acc": best_val_acc,
            "temperature": temperature,
            "version": "v3",
            "kadid_patches_per_class": args.kadid_patches_per_class,
            "v2_sources": args.v2_sources,
        },
    )

    v1 = generate_defect_dataset(num_sources=160, patches_per_class_per_source=5, patch_size=32, seed=42)
    real_style = generate_real_style_validation_set(
        num_sources=60, patches_per_class_per_source=5, patch_size=32, seed=95_000
    )
    benchmarks["v1_synthetic_test"] = (v1["x_test"], v1["y_test"])
    benchmarks["disjoint_real_style_val"] = (real_style["x"], real_style["y"])
    baseline_results = _benchmark(baseline, baseline_path.stem, benchmarks)
    candidate_results = _benchmark(candidate, "defect_cnn_v3", benchmarks)
    comparison = {
        "baseline": baseline_results,
        "v3_candidate": candidate_results,
        "best_val_acc": best_val_acc,
        "total_train_time_s": round(total_train_s, 2),
        "calibrated_temperature_v3": round(temperature, 4),
        "history": history,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    for result in (baseline_results, candidate_results):
        scores = [f"{name}={result[name]['accuracy']:.2%}" for name in benchmarks]
        scores.append(f"typography_clean_stress={result['typography_clean_stress']['clean_accuracy']:.2%}")
        print(f"[{result['label']}] " + " | ".join(scores))
    print(f"Best validation accuracy {best_val_acc:.2%} | temperature={temperature:.4f}")
    print(f"Checkpoint {output}\nMetrics {args.metrics_out}")


if __name__ == "__main__":
    main()
