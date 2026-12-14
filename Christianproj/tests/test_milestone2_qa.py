"""Milestone 2 regression tests: synthetic dataset split, CNN defect QA, and CV metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from designqc.analysis import compute_cv_metrics
from designqc.classifier import DefectClassifierModel, analyze_artwork_quality, generate_defect_dataset
from designqc.classifier.dataset import _apply_defect, _generate_source_artwork

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = REPO_ROOT / "models" / "defect_cnn_v1.npz"


def test_synthetic_dataset_zero_source_leakage() -> None:
    ds = generate_defect_dataset(num_sources=20, patches_per_class_per_source=2, seed=123)
    by_split: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
    for rec in ds["metadata"]:
        by_split[rec["split"]].add(rec["source_id"])

    assert len(by_split["train"] & by_split["val"]) == 0
    assert len(by_split["train"] & by_split["test"]) == 0
    assert len(by_split["val"] & by_split["test"]) == 0
    assert ds["x_train"].shape[1:] == (3, 32, 32)
    assert ds["x_train"].dtype == np.float32


def test_cv_metrics_distinguish_blur_and_noise() -> None:
    clean = _generate_source_artwork(77, size=256)
    blurred = clean.filter(ImageFilter.GaussianBlur(radius=2.5))
    rng = np.random.default_rng(77)
    noisy_arr = np.clip(
        np.asarray(clean, dtype=np.float32) + rng.normal(0.0, 24.0, size=(256, 256, 3)),
        0,
        255,
    ).astype(np.uint8)

    m_clean = compute_cv_metrics(np.asarray(clean))
    m_blur = compute_cv_metrics(np.asarray(blurred))
    m_noisy = compute_cv_metrics(noisy_arr)

    assert m_clean.laplacian_sharpness > m_blur.laplacian_sharpness * 2.0
    assert m_noisy.noise_sigma_est > m_clean.noise_sigma_est * 3.0


def test_trained_cnn_quality_analyzer_detects_defects() -> None:
    assert CKPT_PATH.is_file(), "Trained defect CNN checkpoint missing; run scripts/train_defect_classifier.py"
    clf = DefectClassifierModel.load(CKPT_PATH, backend="c")

    # Held-out source artwork id (outside 0..159 training sources)
    clean_img = _generate_source_artwork(501, size=256)
    rng = np.random.default_rng(501)
    blur_img, _, _ = _apply_defect(clean_img, "blur", rng)
    noise_img, _, _ = _apply_defect(clean_img, "noise", rng)
    pix_img, _, _ = _apply_defect(clean_img, "pixelated", rng)
    jpg_img, _, _ = _apply_defect(clean_img, "jpeg_artifacts", rng)

    rep_clean = analyze_artwork_quality(clean_img, clf, max_patches=24)
    rep_blur = analyze_artwork_quality(blur_img, clf, max_patches=24)
    rep_noise = analyze_artwork_quality(noise_img, clf, max_patches=24)
    rep_pix = analyze_artwork_quality(pix_img, clf, max_patches=24)
    rep_jpg = analyze_artwork_quality(jpg_img, clf, max_patches=24)

    assert rep_clean.clean_score > rep_blur.clean_score
    assert rep_clean.clean_score > rep_noise.clean_score
    assert rep_clean.clean_score > rep_pix.clean_score
    assert rep_clean.clean_score > rep_jpg.clean_score

    assert any(d.defect_type == "blur" for d in rep_blur.defects)
    assert any(d.defect_type == "noise" for d in rep_noise.defects)
    assert any(d.defect_type == "pixelated" for d in rep_pix.defects)
    assert any(d.defect_type == "jpeg_artifacts" for d in rep_jpg.defects)
    assert any(op["operation"] == "unsharpMask" for op in rep_blur.recommended_operations)
