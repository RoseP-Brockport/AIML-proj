"""Generate publication-quality matplotlib charts in docs/figures/ from measured JSON results."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MPL_TMP = REPO_ROOT / ".tmp_mpl"
MPL_TMP.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPL_TMP)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _plot_conv_benchmark(fig_dir: Path) -> None:
    data = json.loads((REPO_ROOT / "models" / "conv_benchmark.json").read_text(encoding="utf-8"))
    scopes = ["single_patch", "batch_8", "artwork_qa_8_patches"]
    labels = ["Single Patch\n(32×32)", "Batch 8\n(8×32×32)", "Artwork QA\n(8 patches)"]
    backends = ["naive", "im2col", "c"]
    names = ["Naive Python", "im2col + BLAS", "Native C DLL"]
    colors = ["#8d99ae", "#2b9348", "#1d70b8"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160)
    x = np.arange(len(scopes))
    width = 0.25

    for i, (b, nm, col) in enumerate(zip(backends, names, colors)):
        vals = [data[s][b]["mean_ms"] for s in scopes]
        ax1.bar(x + (i - 1) * width, vals, width, label=nm, color=col)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Latency (ms, log scale)")
    ax1.set_title("Convolution Backend Inference Latency")
    ax1.legend(frameon=False)
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Throughput vs Peak Python Memory on Batch 32 fast backends + Batch 8
    b32 = data["batch_32_fast_backends"]
    fast_names = ["im2col + BLAS\n(Batch 32)", "Native C DLL\n(Batch 32)"]
    tput = [b32["im2col"]["patches_per_sec"], b32["c"]["patches_per_sec"]]
    mem_mb = [b32["im2col"]["peak_py_kb"] / 1024.0, b32["c"]["peak_py_kb"] / 1024.0]

    ax2_twin = ax2.twinx()
    x2 = np.arange(2)
    bars1 = ax2.bar(x2 - 0.16, tput, 0.32, color="#2b9348", label="Throughput (patches/s)")
    bars2 = ax2_twin.bar(x2 + 0.16, mem_mb, 0.32, color="#e76f51", label="Peak Python Mem (MB)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(fast_names)
    ax2.set_ylabel("Throughput (patches/sec)", color="#2b9348")
    ax2_twin.set_ylabel("Peak Python Memory (MB)", color="#e76f51")
    ax2.set_title("Speed vs. Memory Trade-off (Batch 32)")
    for b in bars1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 12, f"{b.get_height():.0f}", ha="center", fontsize=8)
    for b in bars2:
        ax2_twin.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f} MB", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "conv_benchmark_comparison.png", dpi=160)
    plt.close(fig)


def _plot_cnn_confusion_and_f1(fig_dir: Path) -> None:
    m = json.loads((REPO_ROOT / "models" / "defect_cnn_v1_metrics.json").read_text(encoding="utf-8"))
    cm = np.array(m["test_metrics"]["confusion_matrix"])
    classes = ["clean", "blur", "pixelated", "jpeg_art", "noise"]
    per_cls = m["test_metrics"]["per_class"]
    raw_classes = ["clean", "blur", "pixelated", "jpeg_artifacts", "noise"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=160)
    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks(range(5))
    ax1.set_yticks(range(5))
    ax1.set_xticklabels(classes, rotation=25, ha="right")
    ax1.set_yticklabels(classes)
    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("True Class")
    ax1.set_title(f"Held-Out Confusion Matrix (Acc = {m['test_metrics']['accuracy']*100:.2f}%)")
    for r in range(5):
        for c in range(5):
            ax1.text(c, r, str(cm[r, c]), ha="center", va="center", color="white" if cm[r, c] > cm.max() * 0.5 else "black")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    x = np.arange(5)
    f1s = [per_cls[k]["f1"] for k in raw_classes]
    fprs = [per_cls[k]["false_positive_rate"] for k in raw_classes]
    ax2.bar(x - 0.17, f1s, 0.34, label="F1 Score", color="#1d70b8")
    ax2.bar(x + 0.17, fprs, 0.34, label="False Positive Rate", color="#e63946")
    ax2.set_xticks(x)
    ax2.set_xticklabels(classes, rotation=25, ha="right")
    ax2.set_ylim(0, 1.12)
    ax2.set_title("Per-Class F1 & False-Positive Rate")
    ax2.legend(frameon=False)
    ax2.grid(axis="y", alpha=0.25)
    for i, v in enumerate(f1s):
        ax2.text(i - 0.17, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "cnn_confusion_and_f1.png", dpi=160)
    plt.close(fig)


def _plot_ablation_ae(fig_dir: Path) -> None:
    ev_path = REPO_ROOT / "models" / "research_evaluation_12.json"
    if not ev_path.is_file():
        ev_path = REPO_ROOT / "models" / "research_evaluation.json"
    data = json.loads(ev_path.read_text(encoding="utf-8"))
    cases = data["cases"]

    fig, ax = plt.subplots(figsize=(12, 4.8), dpi=160)
    x = np.arange(len(cases))
    w = 0.16
    methods = [
        ("A_original", "A: Original", "#6c757d"),
        ("B_fixed_filter", "B: Fixed Filter", "#d62828"),
        ("C_heuristic_only", "C: Heuristic (No CNN)", "#f77f00"),
        ("D_cnn_guided", "D: CNN-Guided", "#0077b6"),
        ("E_style_aware_cnn", "E: Style-Aware CNN", "#2a9d8f"),
    ]
    for i, (key, label, col) in enumerate(methods):
        scores = [c[key]["total_score"] for c in cases]
        ax.bar(x + (i - 2) * w, scores, w, label=label, color=col)

    ax.set_xticks(x)
    ax.set_xticklabels([c["case"] for c in cases], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Unified Hybrid Score S")
    ax.set_ylim(0.45, 0.88)
    ax.set_title("Methods A–E Comparison Across Held-Out Artwork Suite")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_methods_ae.png", dpi=160)
    plt.close(fig)


def _plot_cnn_variant_ablation(fig_dir: Path) -> None:
    abl_path = REPO_ROOT / "models" / "cnn_ablation_study.json"
    if not abl_path.is_file():
        return
    data = json.loads(abl_path.read_text(encoding="utf-8"))["variants"]
    names = [v["name"] for v in data]
    accs = [v["test_acc"] * 100.0 for v in data]
    lat = [v["batch16_infer_ms"] for v in data]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.0), dpi=160)
    ax2 = ax1.twinx()
    x = np.arange(len(names))
    b1 = ax1.bar(x - 0.17, accs, 0.34, color="#1d70b8", label="Test Accuracy (%)")
    b2 = ax2.bar(x + 0.17, lat, 0.34, color="#f4a261", label="Batch-16 Infer (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylabel("Held-Out Test Accuracy (%)", color="#1d70b8")
    ax2.set_ylabel("Batch-16 Inference Latency (ms)", color="#e76f51")
    ax1.set_ylim(0, 105)
    ax1.set_title("CNN Patch Size & Class Count Ablation")
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f} ms", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "cnn_variant_ablation.png", dpi=160)
    plt.close(fig)


def main() -> None:
    fig_dir = REPO_ROOT / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    try:
        _plot_conv_benchmark(fig_dir)
        _plot_cnn_confusion_and_f1(fig_dir)
        _plot_ablation_ae(fig_dir)
        _plot_cnn_variant_ablation(fig_dir)
        print("Generated charts in:", fig_dir)
    finally:
        shutil.rmtree(MPL_TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
