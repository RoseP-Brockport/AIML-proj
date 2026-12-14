"""Train the V4 defect CNN and compare it with the best available baseline."""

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

from designqc.classifier.model import DEFECT_CLASSES, DefectClassifierModel, build_defect_cnn, count_parameters
from engine.layers import Conv2D, Dropout
from engine.losses import SoftmaxCrossEntropy
from engine.optimizer import Adam
from scripts.train_utils import (
    augment_patch_batch,
    benchmark_inference_latency,
    calibrate_temperature,
    classification_metrics,
    evaluate_logits,
)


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
    parser.add_argument("--kadid-min-edge", type=float, default=12.0, help="Minimum edge score for new KADID patches.")
    parser.add_argument("--kadid-min-std", type=float, default=14.0, help="Minimum standard deviation for new KADID patches.")
    parser.add_argument("--levels", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--v2-sources", type=int, default=160, help="Use 0 to exclude V2 sources from training.")
    parser.add_argument("--v2-patches-per-class", type=int, default=5, help="Patches per class per V2 source.")
    parser.add_argument("--v2-train-repeat", type=int, default=1, help="Repeat non-KADID training patches this many times.")
    parser.add_argument("--typography-sources", type=int, default=0, help="Number of typography UI sources to include.")
    parser.add_argument("--custom-dir", type=Path, default=None, help="Directory containing clean custom artwork.")
    parser.add_argument("--custom-patches-per-class", type=int, default=8, help="Patches per class per custom artwork source.")
    parser.add_argument("--init-from", type=Path, default=None, help="V4 checkpoint to warm-start training from.")
    parser.add_argument("--baseline", type=Path, default=None, help="Baseline checkpoint (default V3, then V2/V1).")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--no-augment", action="store_true", help="Disable training patch augmentation.")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--backend", choices=Conv2D.VALID_BACKENDS, default="im2col")
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--output", type=_npz_path, default=REPO_ROOT / "models/defect_cnn_v4.npz")
    parser.add_argument("--metrics-out", type=Path, default=REPO_ROOT / "models/defect_cnn_v4_metrics.json")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.kadid_patches_per_class < 1 or args.v2_patches_per_class < 1:
        parser.error("patches per class must be positive")
    for flag, value in (("--kadid-min-edge", args.kadid_min_edge), ("--kadid-min-std", args.kadid_min_std)):
        if not math.isfinite(value) or value < 0.0:
            parser.error(f"{flag} must be finite and nonnegative")
    if args.v2_sources != 0 and args.v2_sources < 6:
        parser.error("--v2-sources must be 0 or at least 6 to populate all three splits")
    if args.typography_sources != 0 and args.typography_sources < 6:
        parser.error("--typography-sources must be 0 or at least 6 to populate all three splits")
    if args.custom_patches_per_class < 1:
        parser.error("--custom-patches-per-class must be positive")
    if args.custom_dir is not None and not args.custom_dir.is_dir():
        parser.error(f"--custom-dir must be an existing directory: {args.custom_dir}")
    if args.v2_train_repeat < 1:
        parser.error("--v2-train-repeat must be positive")
    if args.init_from is not None and not args.init_from.is_file():
        parser.error(f"--init-from checkpoint not found: {args.init_from}")
    if not math.isfinite(args.dropout) or not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout must be finite and in [0.0, 1.0)")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0.0:
        parser.error("--weight-decay must be finite and nonnegative")
    if any(level < 1 or level > 5 for level in args.levels):
        parser.error("--levels must be in 1..5")
    if args.baseline is not None and not args.baseline.is_file():
        parser.error(f"baseline checkpoint not found: {args.baseline}")
    if args.baseline is None:
        args.baseline = next(
            (path for version in ("v3", "v2", "v1")
             if (path := REPO_ROOT / f"models/defect_cnn_{version}.npz").is_file()),
            None,
        )
        if args.baseline is None:
            parser.error("Benchmarking requires a V3, V2, or V1 checkpoint in models/.")
    if args.output.resolve() == args.baseline.resolve():
        parser.error("--output must differ from the baseline checkpoint")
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
    aug_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 1]))
    lr_min = 0.05 * args.lr
    best_val_acc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        progress = (epoch - 1) / max(1, args.epochs - 1)
        opt.lr = lr_min + 0.5 * (args.lr - lr_min) * (1.0 + math.cos(math.pi * progress))
        if hasattr(model, "train"):
            model.train()
        start = time.perf_counter()
        permutation = rng.permutation(len(x_train))
        loss_sum = 0.0
        steps = 0
        for offset in range(0, len(x_train), args.batch_size):
            idx = permutation[offset : offset + args.batch_size]
            opt.zero_grad()
            batch_x = x_train[idx]
            if not args.no_augment:
                batch_x = augment_patch_batch(batch_x, aug_rng)
            logits = model.forward(batch_x)
            loss_sum += criterion.forward(logits, y_train[idx])
            model.backward(criterion.backward())
            if args.weight_decay > 0.0:
                for param, _ in opt.params:
                    if param.ndim > 1:
                        param -= param * param.dtype.type(opt.lr * args.weight_decay)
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
            clf.save(output, metadata={"epoch": epoch, "val_acc": val_acc, "version": "v4", "arch": "v4"})

    return best_val_acc, history


def _kadid_levels_3_5_mask(kadid: dict, cache_path: Path) -> np.ndarray | None:
    """Select clean patches and levels 3 through 5 in cached test order."""
    records = kadid.get("metadata")
    if records is None:
        meta_path = cache_path.with_name(f"{cache_path.stem}_meta.json")
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return None
        if not isinstance(metadata, dict):
            return None
        records = metadata.get("metadata")
    if not isinstance(records, list):
        return None

    selected = []
    for record in records:
        if not isinstance(record, dict) or record.get("split") not in ("train", "val", "test"):
            return None
        if record["split"] != "test":
            continue
        if "level" not in record:
            return None
        level = record["level"]
        if level is not None and (type(level) is not int or not 1 <= level <= 5):
            return None
        selected.append(level is None or level in (3, 4, 5))
    if len(selected) != len(kadid["y_test"]) or not any(selected):
        return None
    return np.asarray(selected, dtype=bool)


def _benchmark(
    clf: DefectClassifierModel, label: str, datasets: dict[str, tuple[np.ndarray, np.ndarray]],
    *, batch_size: int = 96, kadid_levels_3_5_mask: np.ndarray | None = None,
) -> dict:
    from designqc.classifier.analyzer import analyze_artwork_quality
    from designqc.classifier.dataset import generate_diverse_source_artwork
    from scripts.train_defect_classifier_v2 import _evaluate_clean_typography_stress

    clf.model.eval()
    latency_x = datasets["kadid_test"][0][:288]
    results = {
        "label": label,
        "parameter_count": count_parameters(clf.model),
        "inference_latency": benchmark_inference_latency(clf.model, latency_x, batch_size=batch_size),
    }
    for name, (x, y) in datasets.items():
        preds = np.argmax(evaluate_logits(clf.model, x), axis=1)
        results[name] = classification_metrics(y, preds, DEFECT_CLASSES, include_macro_f1=True)
        mask = kadid_levels_3_5_mask
        if name == "kadid_test" and mask is not None and mask.shape == (len(y),) and mask.any():
            results["kadid_test_levels_3_to_5"] = classification_metrics(
                y[mask], preds[mask], DEFECT_CLASSES, include_macro_f1=True,
            )
    results["typography_clean_stress"] = _evaluate_clean_typography_stress(clf)
    reports = []
    for i in range(12):
        img = generate_diverse_source_artwork(source_id=98_000 + i, size=256)
        reports.append(analyze_artwork_quality(img, clf, max_patches=24, multi_scale=True))
    results["qa_clean_poster_fp"] = {
        "samples": len(reports),
        "false_defect_rate": sum(bool(report.defects) for report in reports) / len(reports),
        "mean_clean_score": float(np.mean([report.clean_score for report in reports])),
        "defects_flagged_count": sum(len(report.defects) for report in reports),
    }
    return results


def main() -> None:
    args = _parse_args()

    baseline_path = args.baseline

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
    if args.init_from is None:
        model = build_defect_cnn(arch="v4", backend=args.backend, seed=args.seed, dropout=args.dropout)
        clf = DefectClassifierModel(model, backend=args.backend, arch="v4")
    else:
        try:
            clf = DefectClassifierModel.load(args.init_from, backend=args.backend)
        except ValueError as exc:
            raise SystemExit(f"--init-from requires a valid V4 checkpoint: {exc}") from exc
        if clf.arch != "v4":
            raise SystemExit(f"--init-from requires arch='v4', got {clf.arch!r} in {args.init_from}")
        clf.temperature = 1.0
        for layer in clf.model.layers:
            if isinstance(layer, Dropout):
                layer.p = args.dropout

    if args.kadid_cache.is_file() and not args.rebuild_cache:
        print(f"Loading KADID patches from {args.kadid_cache}", flush=True)
        try:
            kadid = load_cached_patch_dataset(args.kadid_cache)
        except (OSError, json.JSONDecodeError, UnicodeError, AttributeError, TypeError, RecursionError):
            # The loader also reads the optional sidecar. Use the standard class order if it is unreadable.
            with np.load(args.kadid_cache, allow_pickle=False) as arrays:
                kadid = {"classes": list(DEFECT_CLASSES)}
                for split in ("train", "val", "test"):
                    for kind in ("x", "y"):
                        key = f"{kind}_{split}"
                        kadid[key] = arrays[key]
    else:
        print(f"Generating KADID patches from {args.kadid_dir}", flush=True)
        kadid = generate_kadid_defect_dataset(
            args.kadid_dir,
            patch_size=32,
            patches_per_class_per_source=args.kadid_patches_per_class,
            levels=tuple(args.levels),
            seed=args.seed,
            save_path=args.kadid_cache,
            min_edge=args.kadid_min_edge,
            min_std=args.kadid_min_std,
        )

    kadid_mask = _kadid_levels_3_5_mask(kadid, args.kadid_cache)
    datasets = [kadid]
    benchmarks = {"kadid_test": (kadid["x_test"], kadid["y_test"])}
    v2 = None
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
    if args.typography_sources:
        from designqc.classifier.dataset import generate_typography_ui_dataset

        print("Generating typography UI dataset", flush=True)
        typography = generate_typography_ui_dataset(
            num_sources=args.typography_sources,
            patches_per_class_per_source=args.v2_patches_per_class,
            patch_size=32,
            seed=args.seed,
            source_offset=20_000,
        )
        datasets.append(typography)
        if len(typography["x_test"]) and len(typography["y_test"]):
            benchmarks["typography_ui_test"] = (typography["x_test"], typography["y_test"])
    if args.custom_dir is not None:
        from designqc.classifier.custom_artwork import generate_custom_artwork_defect_dataset

        print(f"Generating custom artwork dataset from {args.custom_dir}", flush=True)
        custom = generate_custom_artwork_defect_dataset(
            args.custom_dir,
            patch_size=32,
            patches_per_class_per_source=args.custom_patches_per_class,
            seed=args.seed,
        )
        datasets.append(custom)
        if len(custom["x_test"]) and len(custom["y_test"]):
            benchmarks["custom_artwork_test"] = (custom["x_test"], custom["y_test"])
    if args.v2_train_repeat > 1:
        datasets[1:] = [
            {
                **dataset,
                "x_train": np.concatenate([dataset["x_train"]] * args.v2_train_repeat),
                "y_train": np.concatenate([dataset["y_train"]] * args.v2_train_repeat),
            }
            for dataset in datasets[1:]
        ]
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
    candidate.model.eval()
    temperature = calibrate_temperature(evaluate_logits(candidate.model, mixed["x_val"]), mixed["y_val"])
    candidate.temperature = temperature
    params_count = count_parameters(candidate.model)
    candidate.save(
        output,
        metadata={
            "best_val_acc": best_val_acc,
            "temperature": temperature,
            "version": "v4", "arch": "v4",
            "kadid_patches_per_class": args.kadid_patches_per_class,
            "kadid_min_edge": args.kadid_min_edge,
            "kadid_min_std": args.kadid_min_std,
            "levels": list(args.levels),
            "v2_sources": args.v2_sources,
            "v2_train_repeat": args.v2_train_repeat,
            "typography_sources": args.typography_sources,
            "custom_dir": str(args.custom_dir) if args.custom_dir is not None else None,
            **({"init_from": str(args.init_from)} if args.init_from is not None else {}),
            "params_count": params_count,
            "augment": not args.no_augment,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
        },
    )

    if v2 is None:
        print("Generating V2 dataset for benchmarking only", flush=True)
        v2 = generate_v2_defect_dataset(
            num_sources=160,
            patches_per_class_per_source=args.v2_patches_per_class,
            patch_size=32,
            seed=args.seed,
            source_offset=1000,
        )
    benchmarks["v2_diverse_test"] = (v2["x_test"], v2["y_test"])
    v1 = generate_defect_dataset(num_sources=160, patches_per_class_per_source=5, patch_size=32, seed=42)
    real_style = generate_real_style_validation_set(
        num_sources=60, patches_per_class_per_source=5, patch_size=32, seed=95_000
    )
    benchmarks["v1_synthetic_test"] = (v1["x_test"], v1["y_test"])
    benchmarks["disjoint_real_style_val"] = (real_style["x"], real_style["y"])
    baseline_results = _benchmark(
        baseline, baseline_path.stem, benchmarks, batch_size=args.batch_size, kadid_levels_3_5_mask=kadid_mask,
    )
    candidate_results = _benchmark(
        candidate, "defect_cnn_v4", benchmarks, batch_size=args.batch_size, kadid_levels_3_5_mask=kadid_mask,
    )
    comparison = {
        "baseline": baseline_results,
        "v4_candidate": candidate_results,
        "best_val_acc": best_val_acc,
        "total_train_time_s": round(total_train_s, 2),
        "calibrated_temperature_v4": round(temperature, 4),
        "history": history,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    for result in (baseline_results, candidate_results):
        scores = [
            f"{name}: accuracy={result[name]['accuracy']:.2%}, macro_f1={result[name]['macro_f1']:.4f}"
            for name in (*benchmarks, "kadid_test_levels_3_to_5")
            if name in result
        ]
        scores.append(f"typography_clean_stress={result['typography_clean_stress']['clean_accuracy']:.2%}")
        qa = result["qa_clean_poster_fp"]
        scores.append(
            f"qa_clean_poster_fp: false_defect_rate={qa['false_defect_rate']:.2%}, "
            f"mean_clean_score={qa['mean_clean_score']:.4f}, defects_flagged_count={qa['defects_flagged_count']}"
        )
        scores.append(f"params={result['parameter_count']:,}")
        latency = result["inference_latency"]
        scores.append(
            f"latency={latency['ms_per_sample']:.4f} ms/sample "
            f"({latency['ms_per_batch_96']:.3f} ms/96 samples)"
        )
        print(f"[{result['label']}] " + " | ".join(scores))
    print(f"Best validation accuracy {best_val_acc:.2%} | temperature={temperature:.4f}")
    print(f"Checkpoint {output}\nMetrics {args.metrics_out}")


if __name__ == "__main__":
    main()
