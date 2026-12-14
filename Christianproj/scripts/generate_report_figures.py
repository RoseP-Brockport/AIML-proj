"""Generate publication-ready 300-DPI IEEE-style report figures in docs/figures/."""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MPL_TMP = REPO_ROOT / ".tmp_mpl"
MPL_TMP.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPL_TMP)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

from designqc.classifier.analyzer import analyze_artwork_quality, render_defect_heatmap
from designqc.classifier.dataset import _apply_realistic_defect, generate_diverse_source_artwork
from designqc.classifier.model import DefectClassifierModel


DEFECT_DISPLAY_NAMES = {
    "clean": "Clean",
    "blur": "Blur",
    "pixelated": "Pixelated",
    "jpeg_artifacts": "JPEG Art.",
    "noise": "Noise",
}
CLASS_ORDER = ["clean", "blur", "pixelated", "jpeg_artifacts", "noise"]


def _configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.5,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10.5,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "savefig.dpi": 300,
        }
    )


def _load_json(rel_path: str) -> dict:
    return json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def plot_fig1_conv_benchmark(fig_dir: Path) -> Path:
    data = _load_json("models/conv_benchmark.json")
    sp = data["single_patch"]
    b32 = data["batch_32_fast_backends"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), dpi=300)

    # Left: Single 32x32 patch latency (log scale)
    backends = ["naive", "c", "im2col"]
    labels = ["Naive\nPython", "Native C\n(conv2d.dll)", "im2col +\nBLAS GEMM"]
    colors = ["#7f8c8d", "#1f6fb2", "#2a9d8f"]
    lat_ms = [sp[b]["mean_ms"] for b in backends]
    speedups = [sp[b]["speedup_vs_naive"] for b in backends]

    x = np.arange(len(backends))
    bars = ax1.bar(x, lat_ms, width=0.52, color=colors, edgecolor="#222222", linewidth=0.7)
    ax1.set_yscale("log")
    ax1.set_ylim(0.5, 16000)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Mean Latency (ms, log scale)")
    ax1.set_title("(a) Single 32×32 Patch Latency")
    ax1.grid(axis="y", which="major", linestyle="--", alpha=0.35)

    for bar, val, spd in zip(bars, lat_ms, speedups):
        spd_txt = "1×" if spd <= 1.05 else f"{spd:,.0f}× faster"
        val_txt = f"{val:,.0f} ms" if val >= 100 else f"{val:.2f} ms"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.28,
            f"{val_txt}\n({spd_txt})",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold" if spd > 1.05 else "normal",
            color="#111111",
        )

    # Right: Batch-32 throughput vs peak Python memory
    fast_keys = ["im2col", "c"]
    fast_labels = ["im2col + BLAS\n(Batch 32)", "Native C DLL\n(Batch 32)"]
    tput = [b32[k]["patches_per_sec"] for k in fast_keys]
    mem_mb = [b32[k]["peak_py_kb"] / 1024.0 for k in fast_keys]

    x2 = np.arange(len(fast_keys))
    w = 0.34
    ax2_mem = ax2.twinx()
    ax2_mem.spines["top"].set_visible(False)

    b_tput = ax2.bar(
        x2 - w / 2 - 0.02, tput, width=w, color="#2a9d8f", edgecolor="#222222", linewidth=0.7,
        label="Throughput (patches/s)",
    )
    b_mem = ax2_mem.bar(
        x2 + w / 2 + 0.02, mem_mb, width=w, color="#e76f51", edgecolor="#222222", linewidth=0.7,
        label="Peak Python Mem (MB)",
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(fast_labels)
    ax2.set_ylabel("Throughput (patches / sec)", color="#1f7a6e", fontweight="bold")
    ax2_mem.set_ylabel("Peak Python Memory (MB)", color="#c04b2d", fontweight="bold")
    ax2.set_ylim(0, 620)
    ax2_mem.set_ylim(0, 56)
    ax2.set_title("(b) Batch-32 Throughput vs. Python Memory")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    for b in b_tput:
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 14,
            f"{b.get_height():.1f} /s",
            ha="center",
            va="bottom",
            fontsize=10.5,
            color="#15574e",
            fontweight="bold",
        )
    for b in b_mem:
        ax2_mem.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 1.2,
            f"{b.get_height():.1f} MB",
            ha="center",
            va="bottom",
            fontsize=10.5,
            color="#a3381e",
            fontweight="bold",
        )

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_mem.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle("Convolution Backend Performance & Memory Profile", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = fig_dir / "fig1_conv_benchmark.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_fig2_cnn_progression(fig_dir: Path) -> Path:
    m_v1 = _load_json("models/defect_cnn_v1_metrics.json")
    m_v2 = _load_json("models/defect_cnn_v2_metrics.json")
    m_v3 = _load_json("models/defect_cnn_v3_metrics.json")
    m_v4 = _load_json("models/defect_cnn_v4_metrics.json")
    m_v4r = _load_json("models/defect_cnn_v4_realworld_metrics.json")

    versions = ["v1", "v2", "v3", "v4", "v4_rw"]
    vx = np.arange(len(versions))

    # Extract verified accuracies (%)
    disjoint_rs = [
        m_v2["v1_baseline"]["disjoint_real_style_val"]["accuracy"] * 100.0,
        m_v2["v2_candidate"]["disjoint_real_style_val"]["accuracy"] * 100.0,
        m_v3["v3_candidate"]["disjoint_real_style_val"]["accuracy"] * 100.0,
        m_v4["v4_candidate"]["disjoint_real_style_val"]["accuracy"] * 100.0,
        m_v4r["v4_candidate"]["disjoint_real_style_val"]["accuracy"] * 100.0,
    ]
    typo_clean = [
        m_v2["v1_baseline"]["typography_clean_stress"]["clean_accuracy"] * 100.0,
        m_v2["v2_candidate"]["typography_clean_stress"]["clean_accuracy"] * 100.0,
        m_v3["v3_candidate"]["typography_clean_stress"]["clean_accuracy"] * 100.0,
        m_v4["v4_candidate"]["typography_clean_stress"]["clean_accuracy"] * 100.0,
        m_v4r["v4_candidate"]["typography_clean_stress"]["clean_accuracy"] * 100.0,
    ]
    kadid_25 = [
        np.nan,
        m_v3["baseline"]["kadid_test"]["accuracy"] * 100.0,
        m_v3["v3_candidate"]["kadid_test"]["accuracy"] * 100.0,
        m_v4["v4_candidate"]["kadid_test"]["accuracy"] * 100.0,
        np.nan,
    ]
    kadid_35 = [
        np.nan,
        np.nan,
        np.nan,
        m_v4r["baseline"]["kadid_test_levels_3_to_5"]["accuracy"] * 100.0,
        m_v4r["v4_candidate"]["kadid_test_levels_3_to_5"]["accuracy"] * 100.0,
    ]
    typo_ui = [
        np.nan,
        np.nan,
        np.nan,
        m_v4r["baseline"]["typography_ui_test"]["accuracy"] * 100.0,
        m_v4r["v4_candidate"]["typography_ui_test"]["accuracy"] * 100.0,
    ]

    jpeg_fp = [
        m_v2["v1_baseline"]["typography_clean_stress"]["jpeg_false_positive_rate"] * 100.0,
        m_v2["v2_candidate"]["typography_clean_stress"]["jpeg_false_positive_rate"] * 100.0,
        m_v3["v3_candidate"]["typography_clean_stress"]["jpeg_false_positive_rate"] * 100.0,
        m_v4["v4_candidate"]["typography_clean_stress"]["jpeg_false_positive_rate"] * 100.0,
        m_v4r["v4_candidate"]["typography_clean_stress"]["jpeg_false_positive_rate"] * 100.0,
    ]
    poster_fp_v4 = m_v4r["baseline"]["qa_clean_poster_fp"]["false_defect_rate"] * 100.0
    poster_fp_v4r = m_v4r["v4_candidate"]["qa_clean_poster_fp"]["false_defect_rate"] * 100.0
    poster_flags_v4 = m_v4r["baseline"]["qa_clean_poster_fp"]["defects_flagged_count"]
    poster_flags_v4r = m_v4r["v4_candidate"]["qa_clean_poster_fp"]["defects_flagged_count"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=300)

    # Panel A: Accuracy progression
    ax1.plot(vx, disjoint_rs, "-o", color="#1f6fb2", lw=2.2, ms=7, label="Disjoint Real-Style Val")
    ax1.plot(vx, typo_clean, "-s", color="#2a9d8f", lw=2.2, ms=7, label="Typo Clean Stress")
    ax1.plot(vx[1:4], kadid_25[1:4], "--^", color="#e76f51", lw=2.0, ms=7.5, label="KADID-10k (lvl 2–5)")
    ax1.plot(vx[3:5], kadid_35[3:5], "-D", color="#6a4c93", lw=2.4, ms=7.5, label="KADID-10k (lvl 3–5)")
    ax1.plot(vx[3:5], typo_ui[3:5], "-P", color="#d48806", lw=2.2, ms=8, label="Typography/UI Test")

    # Selective non-overlapping endpoint labels (place right-side endpoints in right margin)
    ax1.annotate(f"{disjoint_rs[0]:.1f}%", (0, disjoint_rs[0]), xytext=(6, 7), textcoords="offset points", fontsize=10.5, color="#1f6fb2", fontweight="bold")
    ax1.annotate(f"{typo_clean[0]:.1f}%", (0, typo_clean[0]), xytext=(8, -5), textcoords="offset points", fontsize=10.5, color="#2a9d8f", fontweight="bold")
    ax1.annotate(f"{kadid_25[1]:.1f}%", (1, kadid_25[1]), xytext=(8, -4), textcoords="offset points", fontsize=10.5, color="#e76f51", fontweight="bold")
    ax1.annotate(f"{kadid_25[3]:.1f}%", (3, kadid_25[3]), xytext=(-8, -16), textcoords="offset points", ha="right", fontsize=10.5, color="#e76f51")
    ax1.annotate(f"{typo_ui[3]:.1f}%", (3, typo_ui[3]), xytext=(-8, -4), textcoords="offset points", ha="right", fontsize=10.5, color="#b07004")

    # Right-side endpoint labels neatly stacked in x > 4.08 margin
    ax1.text(4.09, 98.8, f"{typo_clean[4]:.1f}%", va="center", ha="left", fontsize=10.5, color="#2a9d8f", fontweight="bold")
    ax1.text(4.09, 95.8, f"{kadid_35[4]:.1f}%", va="center", ha="left", fontsize=10.5, color="#6a4c93", fontweight="bold")
    ax1.text(4.09, 93.0, f"{typo_ui[4]:.1f}%", va="center", ha="left", fontsize=10.5, color="#b07004", fontweight="bold")
    ax1.text(4.09, 90.2, f"{disjoint_rs[4]:.1f}%", va="center", ha="left", fontsize=10.5, color="#1f6fb2", fontweight="bold")

    ax1.set_xticks(vx)
    ax1.set_xticklabels(versions)
    ax1.set_xlim(-0.25, 4.72)
    ax1.set_ylim(42, 105)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(a) Benchmark Accuracy Progression (v1 → v4_realworld)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: False Positive Rates
    w = 0.36
    b_jpeg = ax2.bar(vx - w / 2, jpeg_fp, width=w, color="#d64550", edgecolor="#222222", linewidth=0.7, label="Typo Clean Stress JPEG FP (%)")
    poster_x = np.array([3, 4])
    poster_vals = [poster_fp_v4, poster_fp_v4r]
    b_poster = ax2.bar(poster_x + w / 2, poster_vals, width=w, color="#3d5a80", edgecolor="#222222", linewidth=0.7, label="Clean Poster QA False-Defect Rate (%)")

    for i, b in enumerate(b_jpeg):
        val = jpeg_fp[i]
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            val + 1.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            color="#a32630",
            fontweight="bold" if i in (0, 4) else "normal",
        )

    for b, val, flg in zip(b_poster, poster_vals, [poster_flags_v4, poster_flags_v4r]):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            val + 1.8,
            f"{val:.0f}%\n({flg} flags)",
            ha="center",
            va="bottom",
            fontsize=10.5,
            color="#243a54",
            fontweight="bold",
        )

    # Callout arrows for key drops placed cleanly in open mid-space
    ax2.annotate(
        "47.5% → 0.0%",
        xy=(4 - w / 2, 8.5),
        xytext=(2.0, 32),
        arrowprops=dict(arrowstyle="->", color="#a32630", lw=1.4),
        fontsize=10.5,
        fontweight="bold",
        color="#a32630",
        ha="center",
    )
    ax2.annotate(
        "100% → 50%\n(16 → 7 flags)",
        xy=(4 + w / 2, 66),
        xytext=(1.8, 79),
        arrowprops=dict(arrowstyle="->", color="#243a54", lw=1.4),
        fontsize=10.5,
        fontweight="bold",
        color="#243a54",
        ha="center",
    )

    ax2.set_xticks(vx)
    ax2.set_xticklabels(versions)
    ax2.set_ylim(0, 120)
    ax2.set_ylabel("False-Positive / False-Defect Rate (%)")
    ax2.set_title("(b) False-Positive Rate Reduction")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle("Controlled Defect CNN Progression Across Real-World & Stress Benchmarks", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = fig_dir / "fig2_cnn_progression.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _draw_norm_cm(ax, cm: np.ndarray, title: str, show_ylabel: bool = True) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = cm / np.maximum(1, row_sums) * 100.0
    ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")

    short_labels = [DEFECT_DISPLAY_NAMES[c] for c in CLASS_ORDER]
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(short_labels, rotation=28, ha="right")
    if show_ylabel:
        ax.set_yticklabels(short_labels)
        ax.set_ylabel("True Class")
    else:
        ax.set_yticklabels([])
    ax.set_xlabel("Predicted Class")
    ax.set_title(title)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)

    for r in range(5):
        for c in range(5):
            pct = cm_norm[r, c]
            cnt = int(cm[r, c])
            txt_col = "white" if pct >= 55.0 else "#111111"
            ax.text(
                c,
                r,
                f"{pct:.1f}%\n({cnt})",
                ha="center",
                va="center",
                fontsize=9.8 if cnt >= 100 else 10.2,
                fontweight="bold" if r == c else "normal",
                color=txt_col,
            )


def plot_fig3_v4_confusion_and_perclass(fig_dir: Path) -> Path:
    m = _load_json("models/defect_cnn_v4_realworld_metrics.json")["v4_candidate"]
    kadid = m["kadid_test_levels_3_to_5"]
    typo = m["typography_ui_test"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(15.6, 5.3), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.0, 1.32]}
    )

    _draw_norm_cm(
        ax1,
        np.array(kadid["confusion_matrix"]),
        f"(a) KADID-10k lvl 3–5\n(Acc = {kadid['accuracy']*100:.2f}%, n = 960)",
        show_ylabel=True,
    )
    _draw_norm_cm(
        ax2,
        np.array(typo["confusion_matrix"]),
        f"(b) Typography / UI Test\n(Acc = {typo['accuracy']*100:.2f}%, n = 300)",
        show_ylabel=False,
    )

    # Panel (c): Per-class Precision, Recall, F1 on KADID lvl 3-5
    x = np.arange(5)
    w = 0.26
    per_cls = kadid["per_class"]
    prec = [per_cls[c]["precision"] * 100.0 for c in CLASS_ORDER]
    rec = [per_cls[c]["recall"] * 100.0 for c in CLASS_ORDER]
    f1 = [per_cls[c]["f1"] * 100.0 for c in CLASS_ORDER]
    typo_f1 = [typo["per_class"][c]["f1"] * 100.0 for c in CLASS_ORDER]

    ax3.bar(x - w, prec, width=w, color="#457b9d", edgecolor="#222222", linewidth=0.6, label="Precision (KADID)")
    ax3.bar(x, rec, width=w, color="#2a9d8f", edgecolor="#222222", linewidth=0.6, label="Recall (KADID)")
    b_f1 = ax3.bar(x + w, f1, width=w, color="#1d3557", edgecolor="#222222", linewidth=0.6, label="F1 Score (KADID)")
    ax3.plot(x + w, typo_f1, "D", color="#e76f51", ms=6.5, label="F1 Score (Typo/UI)", zorder=5)

    for b, val in zip(b_f1, f1):
        ax3.text(
            b.get_x() + b.get_width() / 2.0,
            val + 1.2,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#1d3557",
        )

    ax3.set_xticks(x)
    ax3.set_xticklabels([DEFECT_DISPLAY_NAMES[c] for c in CLASS_ORDER], rotation=28, ha="right")
    ax3.set_ylim(75, 105)
    ax3.set_ylabel("Score (%)")
    ax3.set_title("(c) Per-Class Precision / Recall / F1")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93)

    fig.suptitle("defect_cnn_v4_realworld: Normalized Confusion & Per-Class Performance", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = fig_dir / "fig3_v4_confusion_and_perclass.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_fig4_ablations(fig_dir: Path, include_v2: bool = False) -> list[Path]:
    abl = _load_json("models/cnn_ablation_study.json")["variants"]
    ev12 = _load_json("models/research_evaluation_12.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.8, 5.9), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.58]}
    )

    # Left: Patch-size & class-count ablation
    v_labels = ["32×32\n5-Class (v1)", "32×32\n8-Class", "64×64\n5-Class"]
    accs = [v["test_acc"] * 100.0 for v in abl]
    lats = [v["batch16_infer_ms"] for v in abl]

    x1 = np.arange(len(abl))
    w1 = 0.34
    ax1_lat = ax1.twinx()
    ax1_lat.spines["top"].set_visible(False)

    b_acc = ax1.bar(x1 - w1 / 2 - 0.02, accs, width=w1, color="#1f6fb2", edgecolor="#222222", linewidth=0.7, label="Test Accuracy (%)")
    b_lat = ax1_lat.bar(x1 + w1 / 2 + 0.02, lats, width=w1, color="#e76f51", edgecolor="#222222", linewidth=0.7, label="Batch-16 Infer (ms)")

    for b in b_acc:
        ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.8, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=10.5, color="#144a78", fontweight="bold")
    for b in b_lat:
        ax1_lat.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 2.5, f"{b.get_height():.1f} ms", ha="center", va="bottom", fontsize=10.5, color="#a3381e", fontweight="bold")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(v_labels)
    ax1.set_ylim(0, 118)
    ax1_lat.set_ylim(0, 178)
    ax1.set_ylabel("Held-Out Test Accuracy (%)", color="#144a78", fontweight="bold")
    ax1_lat.set_ylabel("Batch-16 Inference Latency (ms)", color="#a3381e", fontweight="bold")
    ax1.set_title("(a) Patch Size & Class Count Ablation", pad=32)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_lat.get_legend_handles_labels()
    ax1.legend(
        h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=10.0,
    )

    # Right: V1 12-case Methods A-E ablation
    cases = ev12["cases"]
    methods = [
        ("A_original", "A: Original", "#6c757d"),
        ("B_fixed_filter", "B: Fixed Filter", "#d62828"),
        ("C_heuristic_only", "C: Heuristic", "#f77f00"),
        ("D_cnn_guided", "D: CNN (Unstyled)", "#0077b6"),
        ("E_style_aware_cnn", "E: Style-Aware CNN", "#2a9d8f"),
    ]
    short_case_names = [
        "01 Blurry Poster",
        "02 Blurry Y2K",
        "03 Underexposed",
        "04 Weak Contrast",
        "05 Excess Noise",
        "06 JPEG q=14",
        "07 JPEG q=22",
        "08 Transp. Logo",
        "09 Clean Preserve",
        "10 Clean Pro",
        "11 Grunge Grain",
        "12 Layered PSD",
    ]

    x2 = np.arange(len(cases))
    w2 = 0.165
    for i, (key, label, col) in enumerate(methods):
        vals = [c[key]["total_score"] for c in cases]
        ax2.bar(x2 + (i - 2) * w2, vals, width=w2, color=col, label=label)

    # Callout placed cleanly in open space above cases 05-08 (bars max out ~0.68 there)
    ax2.annotate(
        "E preserves grain\n(0.722 vs C=0.633)",
        xy=(10 + 2 * w2, 0.726),
        xytext=(5.7, 0.805),
        arrowprops=dict(arrowstyle="->", color="#1d6f65", lw=1.3),
        fontsize=10.5,
        fontweight="bold",
        color="#1d6f65",
        ha="center",
    )

    agg = ev12["aggregates"]
    mean_txt = (
        f"Mean S (12 cases):  A={agg['mean_score_A_original']:.4f}  |  "
        f"B={agg['mean_score_B_fixed']:.4f}  |  "
        f"C={agg['mean_score_C_heuristic']:.4f}  |  "
        f"D={agg['mean_score_D_cnn']:.4f}  |  "
        f"E={agg['mean_score_E_style_cnn']:.4f}"
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(short_case_names, rotation=32, ha="right")
    ax2.set_ylim(0.46, 0.90)
    ax2.set_ylabel("Hybrid Quality Score S")
    ax2.set_title("(b) V1 12-Case Methods A–E Ablation", pad=32)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(
        ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.01),
        frameon=True, facecolor="white", framealpha=0.95, fontsize=9.8,
        columnspacing=0.9, handlelength=1.4,
    )

    fig.text(
        0.65, 0.015, mean_txt, ha="center", va="bottom", fontsize=10.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )
    fig.suptitle("Architecture & End-to-End Pipeline Ablation Studies", y=0.985)
    fig.tight_layout(rect=[0, 0.055, 1, 0.945])
    out = fig_dir / "fig4_ablations.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    outputs = [out]

    if include_v2:
        v2_path = REPO_ROOT / "models" / "research_evaluation_v2.json"
        if v2_path.is_file():
            ev2 = json.loads(v2_path.read_text(encoding="utf-8"))
            v2_cases = ev2.get("cases", [])
            fig_v2, ax_v2 = plt.subplots(figsize=(12.5, 5.2), dpi=300)
            m_v2 = [
                ("A_orig_score", "A: Original", "#6c757d"),
                ("B_fixed_score", "B: Fixed", "#d62828"),
                ("C_heur_score", "C: Heuristic", "#f77f00"),
                ("D_v1_score", "D: V1 CNN", "#0077b6"),
                ("E_v2_score", "E: V2 Search", "#2a9d8f"),
                ("F_v2ga_score", "F: V2 GA", "#6a4c93"),
            ]
            xv2 = np.arange(len(v2_cases))
            wv2 = 0.135
            for i, (k, lbl, col) in enumerate(m_v2):
                ax_v2.bar(xv2 + (i - 2.5) * wv2, [c[k] for c in v2_cases], width=wv2, color=col, label=lbl)
            ax_v2.set_xticks(xv2)
            ax_v2.set_xticklabels([c["case"] for c in v2_cases], rotation=28, ha="right")
            ax_v2.set_ylabel("Unified Hybrid Score S")
            ax_v2.set_title("V2 10-Case Methods A–F Ablation (research_evaluation_v2.json)")
            ax_v2.grid(axis="y", linestyle="--", alpha=0.35)
            ax_v2.legend(ncol=3, loc="upper right", frameon=True, facecolor="white", framealpha=0.92)
            fig_v2.tight_layout()
            out_v2 = fig_dir / "fig4b_v2_ablation.png"
            fig_v2.savefig(out_v2, dpi=300)
            plt.close(fig_v2)
            outputs.append(out_v2)
    else:
        print("Skipping stale mixed-config models/research_evaluation_v2.json (pass --include-v2 after Windows rerun).")

    return outputs


def _render_overlay_rgb(img: Image.Image, clf: DefectClassifierModel) -> tuple[np.ndarray, object]:
    rep = analyze_artwork_quality(img, clf, max_patches=24, multi_scale=True)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    overlay_bytes = render_defect_heatmap(buf.getvalue(), rep, alpha=0.45)
    with Image.open(io.BytesIO(overlay_bytes)) as ov:
        return np.asarray(ov.convert("RGB")), rep


def plot_fig5_v1_vs_v4_poster_comparison(fig_dir: Path) -> Path | None:
    v1_ckpt = REPO_ROOT / "models" / "defect_cnn_v1.npz"
    v4r_ckpt = REPO_ROOT / "models" / "defect_cnn_v4_realworld.npz"
    if not (v1_ckpt.is_file() and v4r_ckpt.is_file()):
        print("Skipping fig5: checkpoints not found.")
        return None

    v1 = DefectClassifierModel.load(v1_ckpt, backend="im2col")
    v4r = DefectClassifierModel.load(v4r_ckpt, backend="im2col")

    # 1. Clean poster from the 12-poster clean benchmark (source_id=98000, size=256)
    clean_poster = generate_diverse_source_artwork(source_id=98_000, size=256)

    # 2. Degraded image: prefer held-out KADID test image I05_21_04.png (pixelated lvl 4) if on disk,
    #    otherwise fall back to demo_input.png or JPEG-degraded poster.
    kadid_deg = REPO_ROOT.parent / "defect-cnn" / "kadid10k" / "images" / "I05_21_04.png"
    demo_input = REPO_ROOT / "examples" / "demo_input.png"
    if kadid_deg.is_file():
        with Image.open(kadid_deg) as im:
            degraded_img = im.convert("RGB")
        deg_label = "KADID Test I05_21_04 (Pixelated Lvl 4)"
    elif demo_input.is_file():
        with Image.open(demo_input) as im:
            degraded_img = im.convert("RGB")
        deg_label = "Degraded Poster (demo_input.png)"
    else:
        rng = np.random.default_rng(2026)
        degraded_img, _, _ = _apply_realistic_defect(clean_poster, "jpeg_artifacts", rng)
        deg_label = "Degraded Poster (JPEG Artifacts)"

    clean_v1_rgb, rep_c_v1 = _render_overlay_rgb(clean_poster, v1)
    clean_v4_rgb, rep_c_v4 = _render_overlay_rgb(clean_poster, v4r)
    deg_v1_rgb, rep_d_v1 = _render_overlay_rgb(degraded_img, v1)
    deg_v4_rgb, rep_d_v4 = _render_overlay_rgb(degraded_img, v4r)

    def _summary(rep) -> str:
        n_flagged = sum(1 for pr in rep.patch_reports if pr.predicted_class != "clean")
        top = ", ".join(f"{d.defect_type} ({d.patch_count})" for d in rep.defects) if rep.defects else "none (clean)"
        return f"clean={rep.clean_score:.2f} | flags={n_flagged}/{rep.patches_analyzed} [{top}]"

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.8), dpi=300)
    panels = [
        (axes[0, 0], clean_v1_rgb, f"Clean Poster #98000 — v1\n{_summary(rep_c_v1)}"),
        (axes[0, 1], clean_v4_rgb, f"Clean Poster #98000 — v4_realworld\n{_summary(rep_c_v4)}"),
        (axes[1, 0], deg_v1_rgb, f"{deg_label} — v1\n{_summary(rep_d_v1)}"),
        (axes[1, 1], deg_v4_rgb, f"{deg_label} — v4_realworld\n{_summary(rep_d_v4)}"),
    ]
    for ax, rgb, title in panels:
        ax.imshow(rgb)
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_name in ("top", "right", "bottom", "left"):
            ax.spines[sp_name].set_visible(True)
            ax.spines[sp_name].set_color("#444444")

    legend_handles = [
        mpatches.Patch(color=(255 / 255, 145 / 255, 0 / 255), label="Blur"),
        mpatches.Patch(color=(235 / 255, 55 / 255, 55 / 255), label="Noise"),
        mpatches.Patch(color=(215 / 255, 60 / 255, 215 / 255), label="JPEG Artifacts"),
        mpatches.Patch(color=(245 / 255, 215 / 255, 40 / 255), label="Pixelated"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=11,
        bbox_to_anchor=(0.5, 0.012),
    )
    fig.suptitle("Patch-Flag Heatmap Comparison: defect_cnn_v1 vs. defect_cnn_v4_realworld", y=0.985)
    fig.tight_layout(rect=[0, 0.055, 1, 0.955])
    out = fig_dir / "fig5_v1_vs_v4_poster_comparison.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body_lines: list[str],
    *,
    facecolor: str = "#f8fafc",
    edgecolor: str = "#334155",
    header_color: str = "#1e3a5f",
    title_fs: float = 11.5,
    body_fs: float = 10.2,
    lw: float = 1.4,
    radius: float = 0.9,
    title_y_offset: float = 1.2,
) -> None:
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.35,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(box)
    cx = x + w / 2.0
    if title:
        ax.text(
            cx,
            y + h - title_y_offset,
            title,
            ha="center",
            va="top",
            fontsize=title_fs,
            fontweight="bold",
            color=header_color,
            zorder=3,
        )
    if body_lines:
        body_y = y + (h - title_y_offset - 2.3 if title else h / 2.0 + (len(body_lines) - 1) * 1.1)
        if not title:
            ax.text(
                cx,
                y + h / 2.0,
                "\n".join(body_lines),
                ha="center",
                va="center",
                fontsize=body_fs,
                color="#1e293b",
                linespacing=1.32,
                zorder=3,
            )
        else:
            ax.text(
                cx,
                y + (h - 2.4) / 2.0,
                "\n".join(body_lines),
                ha="center",
                va="center",
                fontsize=body_fs,
                color="#1e293b",
                linespacing=1.30,
                zorder=3,
            )


def _draw_arrow(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = "#334155",
    lw: float = 1.7,
    ls: str = "-",
    rad: float = 0.0,
) -> None:
    arr = mpatches.FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=7,head_width=4.2",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=4,
    )
    ax.add_patch(arr)


def plot_fig0_system_architecture(fig_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(13.6, 7.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    ax.text(
        50,
        56.2,
        "DesignQC Studio: End-to-End Non-Destructive Artwork QA & Refinement Pipeline",
        ha="center",
        va="center",
        fontsize=14.0,
        fontweight="bold",
        color="#0f172a",
    )

    # Row 1: Ingestion -> Patch Extraction -> Dual CNN/CV -> Abstention & Gating
    _draw_box(
        ax,
        1.5,
        34.0,
        16.5,
        16.0,
        "1. Input Artwork",
        [
            "Flat PNG / JPEG",
            "Layered PSD / .pcraft",
            "EXIF & Alpha Guard",
            "Read-Only Source Hash",
        ],
        facecolor="#eef6ff",
        edgecolor="#1f6fb2",
        header_color="#124673",
        title_fs=11.5,
        body_fs=10.5,
        title_y_offset=1.0,
    )

    _draw_box(
        ax,
        21.5,
        34.0,
        20.5,
        16.0,
        "2. Multi-Scale Patches",
        [
            "Up to 36× (32×32) Primary",
            "+ 6× Half-Res (min ≥ 160 px)",
            "Laplacian + Std Selection",
            "NCHW float32 [0, 1]",
        ],
        facecolor="#eef6ff",
        edgecolor="#1f6fb2",
        header_color="#124673",
        title_fs=11.5,
        body_fs=10.5,
        title_y_offset=1.0,
    )

    # Stage 3 container with two sub-modules
    outer_3 = mpatches.FancyBboxPatch(
        (45.5, 31.8),
        29.5,
        20.4,
        boxstyle="round,pad=0.35,rounding_size=1.0",
        facecolor="#f0fdf9",
        edgecolor="#1f7a6e",
        linewidth=1.5,
        zorder=1,
    )
    ax.add_patch(outer_3)
    ax.text(
        60.25,
        51.1,
        "3. Pure-NumPy / C11 Inference & CV Priors",
        ha="center",
        va="top",
        fontsize=11.5,
        fontweight="bold",
        color="#134e4a",
        zorder=3,
    )
    _draw_box(
        ax,
        46.8,
        41.4,
        26.9,
        7.3,
        "v4_realworld Defect CNN (87,237 params)",
        [
            "im2col BLAS / C11 conv2d | T = 0.9393",
            "5 Classes: clean, blur, pixelated, jpeg, noise",
        ],
        facecolor="#ffffff",
        edgecolor="#2a9d8f",
        header_color="#115e59",
        title_fs=10.8,
        body_fs=9.8,
        lw=1.1,
        radius=0.6,
        title_y_offset=0.6,
    )
    _draw_box(
        ax,
        46.8,
        32.8,
        26.9,
        7.3,
        "Aesthetic CNN + CV Priors",
        [
            "aesthetic_cnn_v1 (70% CNN + 30% CV prior)",
            "Laplacian, Immerkaer Noise, HSV/Lab Stats",
        ],
        facecolor="#ffffff",
        edgecolor="#2a9d8f",
        header_color="#115e59",
        title_fs=10.8,
        body_fs=9.8,
        lw=1.1,
        radius=0.6,
        title_y_offset=0.6,
    )

    _draw_box(
        ax,
        78.5,
        34.0,
        20.0,
        16.0,
        "4. Calibration & Gating",
        [
            "p_defect ≥ 0.55 & margin ≥ 0.10",
            "Abstain below cutoff -> clean",
            "Trigger Op iff ratio ≥ 0.15",
            "Style Profile Tolerances",
        ],
        facecolor="#fff8eb",
        edgecolor="#c97a06",
        header_color="#8a5200",
        title_fs=11.5,
        body_fs=10.4,
        title_y_offset=1.0,
    )

    # Row 1 forward arrows
    _draw_arrow(ax, (18.4, 42.0), (21.1, 42.0))
    _draw_arrow(ax, (42.4, 42.0), (45.1, 42.0))
    _draw_arrow(ax, (75.4, 42.0), (78.1, 42.0))

    # Routing corridor from Stage 4 down and left to Stage 5
    corridor_pts = [(88.5, 33.6), (88.5, 26.8), (17.0, 26.8), (17.0, 22.4)]
    ax.plot(
        [p[0] for p in corridor_pts[:3]],
        [p[1] for p in corridor_pts[:3]],
        color="#334155",
        linewidth=1.8,
        zorder=3,
    )
    _draw_arrow(ax, corridor_pts[2], corridor_pts[3], color="#334155", lw=1.8)
    ax.text(
        52.8,
        28.1,
        "TechnicalQualityReport + CreativeRefinementPlan + Style Profile",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#cbd5e1"),
        zorder=4,
    )

    # Row 2: Hybrid Search / GA -> PhotoCraft JSON-Lines Bridge -> PySide6 Studio
    _draw_box(
        ax,
        2.0,
        3.5,
        30.0,
        18.4,
        "5. Hybrid Search & GA Refinement",
        [
            "S = wQ·Q + wV·V + wC·C + wL·L + wP·P + wA·A − wD·D",
            "Bounded Grid + Elitist GA (pop = 6, gen = 2)",
            "29 Effects, Meaningful-Change & Overlap Gates",
            "Selects Primary + 3 Diverse Alternatives",
        ],
        facecolor="#f5f3ff",
        edgecolor="#6a4c93",
        header_color="#4c1d95",
        title_fs=11.5,
        body_fs=10.2,
        title_y_offset=1.0,
    )

    _draw_box(
        ax,
        37.5,
        3.5,
        27.5,
        18.4,
        "6. PhotoCraft v0.24.3 Bridge",
        [
            "Persistent stdio 'photocraft-cli serve'",
            "JSON-Lines RPC (Adjustments, Filters, Layers)",
            "Non-Destructive Layer Stack Execution",
            "Allowlisted Roots + SHA-256 Session Manifest",
        ],
        facecolor="#fff1f2",
        edgecolor="#be123c",
        header_color="#881337",
        title_fs=11.5,
        body_fs=10.2,
        title_y_offset=1.0,
    )

    _draw_box(
        ax,
        69.5,
        3.5,
        29.0,
        18.4,
        "7. PySide6 Studio Preview & Export",
        [
            "Split-Wipe Before/After + Defect Heatmap",
            "Visual Scorecard (Q / V / C / L / P / A)",
            "Force Layout Move (PSD / Flat Extraction)",
            "Atomic Export: PNG, JPEG, Layered PSD, .pcraft",
        ],
        facecolor="#ecfdf5",
        edgecolor="#15803d",
        header_color="#14532d",
        title_fs=11.5,
        body_fs=10.2,
        title_y_offset=1.0,
    )

    # Bidir candidate eval arrows between 5 and 6
    _draw_arrow(ax, (32.4, 15.2), (37.1, 15.2), color="#4c1d95", lw=1.6)
    ax.text(34.75, 16.5, "Ops", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#4c1d95")
    _draw_arrow(ax, (37.1, 10.2), (32.4, 10.2), color="#be123c", lw=1.5, ls="--")
    ax.text(34.75, 8.8, "Render", ha="center", va="top", fontsize=9.8, fontweight="bold", color="#be123c")

    # Forward arrow 6 -> 7
    _draw_arrow(ax, (65.4, 12.7), (69.1, 12.7), color="#15803d", lw=1.8)

    fig.tight_layout(pad=0.4)
    out = fig_dir / "fig0_system_architecture.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_fig6_v1_vs_v4_architecture(fig_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(13.6, 8.8), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 96)
    ax.axis("off")

    ax.text(
        50,
        93.6,
        "Defect CNN Architecture Evolution: Spatial-Grid Overfitting (v1–v3) vs. Translation Invariance (v4)",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
    )

    # Column container frames
    left_panel = mpatches.FancyBboxPatch(
        (2.0, 2.5),
        45.5,
        88.0,
        boxstyle="round,pad=0.4,rounding_size=1.2",
        facecolor="#f8fafc",
        edgecolor="#94a3b8",
        linewidth=1.3,
        zorder=1,
    )
    right_panel = mpatches.FancyBboxPatch(
        (52.5, 2.5),
        45.5,
        88.0,
        boxstyle="round,pad=0.4,rounding_size=1.2",
        facecolor="#f8fafc",
        edgecolor="#2a9d8f",
        linewidth=1.5,
        zorder=1,
    )
    ax.add_patch(left_panel)
    ax.add_patch(right_panel)

    # Column Headers
    ax.text(
        24.75,
        88.6,
        "v1 / v2 / v3 (arch=\"v1\")",
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#1e293b",
    )
    ax.text(
        24.75,
        85.7,
        "44,029 Trainable Params | 0 State Buffers",
        ha="center",
        va="center",
        fontsize=11.0,
        color="#475569",
        fontweight="bold",
    )

    ax.text(
        75.25,
        88.6,
        "v4 / v4_realworld (arch=\"v4\")",
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#115e59",
    )
    ax.text(
        75.25,
        85.7,
        "87,237 Trainable Params | 464 BatchNorm2d Buffers",
        ha="center",
        va="center",
        fontsize=11.0,
        color="#0f766e",
        fontweight="bold",
    )

    # Left column blocks (v1/v2/v3)
    v1_blocks = [
        (76.2, 6.2, "Input Patch (NCHW, float32 [0, 1])", "Shape: (1, 3, 32, 32)", "#eef2ff", "#4f46e5", "#312e81"),
        (66.5, 6.8, "Conv2D(3→16, 3×3, s=1, p=1) + ReLU", "Out: (1, 16, 32, 32) | 448 params", "#e0f2fe", "#0284c7", "#0c4a6e"),
        (56.8, 6.8, "Conv2D(16→24, 3×3, s=1, p=1) + ReLU", "Out: (1, 24, 32, 32) | 3,480 params  [large 32×32 im2col]", "#e0f2fe", "#0284c7", "#0c4a6e"),
        (48.0, 5.9, "MaxPool2D(2×2, s=2)", "Out: (1, 24, 16, 16) | 0 params", "#f1f5f9", "#64748b", "#334155"),
        (38.3, 6.8, "Conv2D(24→32, 3×3, s=1, p=1) + ReLU", "Out: (1, 32, 16, 16) | 6,944 params", "#e0f2fe", "#0284c7", "#0c4a6e"),
        (29.5, 5.9, "MaxPool2D(2×2, s=2) → MaxPool2D(2×2, s=2)", "Out: (1, 32, 8, 8) → (1, 32, 4, 4)", "#f1f5f9", "#64748b", "#334155"),
        (16.6, 10.0, "Spatial-Grid Overfitting Bottleneck", "Flatten → (1, 512)\nLinear(512→64) + ReLU → (1, 64)\n32,832 params (74.6% of total weights!)", "#fee2e2", "#dc2626", "#991b1b"),
        (5.0, 8.6, "Linear(64→5) Classification Head", "Out: (1, 5) logits | 325 params\nTypo Clean JPEG FP: 47.5% (v1) / 6.7% (v2/v3)", "#fef3c7", "#d97706", "#92400e"),
    ]

    for i, (y, h, title, body, fc, ec, hc) in enumerate(v1_blocks):
        _draw_box(
            ax,
            4.5,
            y,
            40.5,
            h,
            title,
            [body] if "\n" not in body else body.split("\n"),
            facecolor=fc,
            edgecolor=ec,
            header_color=hc,
            title_fs=11.0,
            body_fs=10.1,
            lw=1.7 if ec == "#dc2626" else 1.2,
            radius=0.7,
            title_y_offset=0.65,
        )
        if i > 0:
            prev_y = v1_blocks[i - 1][0]
            _draw_arrow(ax, (24.75, prev_y - 0.3), (24.75, y + h + 0.3), color="#475569", lw=1.4)

    # Right column blocks (v4/v4_realworld)
    v4_blocks = [
        (76.2, 6.2, "Input Patch (NCHW, float32 [0, 1])", "Shape: (1, 3, 32, 32)", "#eef2ff", "#4f46e5", "#312e81"),
        (66.5, 6.8, "Stage 1: Conv2D(3→24, s=1) + BN + ReLU", "Out: (1, 24, 32, 32) | 720 params, 48 buf", "#e6fffa", "#0d9488", "#115e59"),
        (56.8, 6.8, "Stage 2: Conv2D(24→32, s=2) + BN + ReLU", "Out: (1, 32, 16, 16) | 7,008 params, 64 buf", "#ccfbf1", "#0f766e", "#134e4a"),
        (47.1, 6.8, "Stage 3: Conv2D(32→48, s=1) + BN + ReLU", "Out: (1, 48, 16, 16) | 13,968 params, 96 buf", "#e6fffa", "#0d9488", "#115e59"),
        (37.4, 6.8, "Stage 4: Conv2D(48→64, s=2) + BN + ReLU", "Out: (1, 64, 8, 8) | 27,840 params, 128 buf", "#ccfbf1", "#0f766e", "#134e4a"),
        (27.7, 6.8, "Stage 5: Conv2D(64→64, s=1) + BN + ReLU", "Out: (1, 64, 8, 8) | 37,056 params, 128 buf", "#e6fffa", "#0d9488", "#115e59"),
        (16.2, 8.6, "Translation-Invariant Pooling Head", "GlobalAvgMaxPool2D → (1, 128) [Avg ‖ Max]\nDropout(p=0.2, train only) → (1, 128)", "#dcfce7", "#16a34a", "#14532d"),
        (5.0, 8.3, "Linear(128→5) Classification Head", "Out: (1, 5) logits | 645 params (0.7% of total)\nTypo Clean JPEG FP: 0.00% (v4_rw) | 69–71 ms QA", "#d1fae5", "#059669", "#064e3b"),
    ]

    for i, (y, h, title, body, fc, ec, hc) in enumerate(v4_blocks):
        _draw_box(
            ax,
            55.0,
            y,
            40.5,
            h,
            title,
            [body] if "\n" not in body else body.split("\n"),
            facecolor=fc,
            edgecolor=ec,
            header_color=hc,
            title_fs=11.0,
            body_fs=10.1,
            lw=1.7 if ec == "#16a34a" else 1.2,
            radius=0.7,
            title_y_offset=0.65,
        )
        if i > 0:
            prev_y = v4_blocks[i - 1][0]
            _draw_arrow(ax, (75.25, prev_y - 0.3), (75.25, y + h + 0.3), color="#0f766e", lw=1.4)

    fig.tight_layout(pad=0.4)
    out = fig_dir / "fig6_v1_vs_v4_architecture.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-v2",
        action="store_true",
        help="Also generate fig4b_v2_ablation.png from models/research_evaluation_v2.json (use only after Windows rerun).",
    )
    args = parser.parse_args()

    _configure_ieee_style()
    fig_dir = REPO_ROOT / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    try:
        generated: list[Path] = []
        generated.append(plot_fig0_system_architecture(fig_dir))
        generated.append(plot_fig1_conv_benchmark(fig_dir))
        generated.append(plot_fig2_cnn_progression(fig_dir))
        generated.append(plot_fig3_v4_confusion_and_perclass(fig_dir))
        generated.extend(plot_fig4_ablations(fig_dir, include_v2=args.include_v2))
        fig5 = plot_fig5_v1_vs_v4_poster_comparison(fig_dir)
        if fig5 is not None:
            generated.append(fig5)
        generated.append(plot_fig6_v1_vs_v4_architecture(fig_dir))

        for p in generated:
            with Image.open(p) as im:
                w, h = im.size
            print(f"Saved {p.relative_to(REPO_ROOT)} | {w}x{h} px | {p.stat().st_size:,} bytes")
    finally:
        shutil.rmtree(MPL_TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
