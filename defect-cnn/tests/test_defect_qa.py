"""Defect QA, dataset zero-leakage, and generalization tests (requires pillow + opencv-python)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import ImageFilter

from defect_cnn import (
    DefectClassifierModel,
    analyze_artwork_quality,
    compute_cv_metrics,
    generate_defect_dataset,
    generate_diverse_source_artwork,
    generate_real_style_validation_set,
    generate_v2_defect_dataset,
)
from defect_cnn.dataset import _apply_defect, _generate_source_artwork

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_V1 = REPO_ROOT / "models" / "defect_cnn_v1.npz"
CKPT_V2 = REPO_ROOT / "models" / "defect_cnn_v2.npz"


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
    assert CKPT_V1.is_file(), "Trained defect CNN checkpoint missing; run scripts/train_defect_classifier.py"
    clf = DefectClassifierModel.load(CKPT_V1, backend="c")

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


def test_v2_dataset_strict_source_separation() -> None:
    ds = generate_v2_defect_dataset(num_sources=20, patches_per_class_per_source=2, seed=99, source_offset=5000)
    by_split: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
    for rec in ds["metadata"]:
        by_split[rec["split"]].add(rec["source_id"])

    assert len(by_split["train"] & by_split["val"]) == 0
    assert len(by_split["train"] & by_split["test"]) == 0
    assert len(by_split["val"] & by_split["test"]) == 0


def test_v2_checkpoint_preserved_v1_and_improves_real_style_generalization() -> None:
    assert CKPT_V1.is_file()
    assert CKPT_V2.is_file()

    clf_v1 = DefectClassifierModel.load(CKPT_V1, backend="im2col")
    clf_v2 = DefectClassifierModel.load(CKPT_V2, backend="im2col")

    val_ds = generate_real_style_validation_set(num_sources=20, patches_per_class_per_source=3, seed=98_000)
    x_val, y_val = val_ds["x"], val_ds["y"]

    preds_v1, _, _ = clf_v1.predict_batch(x_val)
    preds_v2, _, _ = clf_v2.predict_batch(x_val)
    acc_v1 = float(np.mean(preds_v1 == y_val))
    acc_v2 = float(np.mean(preds_v2 == y_val))

    assert acc_v2 >= 0.80
    assert acc_v2 > acc_v1 + 0.05


def test_v2_cnn_reduces_clean_typography_false_positives_and_supports_multiscale() -> None:
    clf_v2 = DefectClassifierModel.load(CKPT_V2, backend="im2col")
    img = generate_diverse_source_artwork(source_id=99021, size=256)
    qa = analyze_artwork_quality(img, clf_v2, max_patches=24, multi_scale=True)

    assert qa.multi_scale_clean_score is not None
    assert qa.clean_score >= 0.55

    blurred = img.filter(ImageFilter.GaussianBlur(radius=2.2))
    qa_blur = analyze_artwork_quality(blurred, clf_v2, max_patches=24, multi_scale=True)
    assert qa.clean_score > qa_blur.clean_score
    assert any(d.defect_type == "blur" for d in qa_blur.defects)


def test_analyzer_abstains_on_borderline_defects() -> None:
    classes = ["clean", "jpeg_artifacts", "blur", "pixelated", "noise"]
    clf = Mock(spec=DefectClassifierModel, classes=classes)
    clf.predict_batch.return_value = (
        np.array([1]),
        np.array([[0.30, 0.55, 0.15, 0.0, 0.0]]),
        np.array([[0.38, 0.42, 0.20, 0.0, 0.0]]),
    )
    image = np.full((32, 32, 3), 128, dtype=np.uint8)

    # Each default cutoff should also reject this patch on its own.
    for cutoffs in ({}, {"defect_confidence_threshold": 0.0}, {"clean_margin": 0.0}):
        report = analyze_artwork_quality(image, clf, **cutoffs)
        patch, = report.patch_reports
        assert patch.predicted_class == "clean"
        assert patch.model_score == 0.30
        assert patch.calibrated_prob == 0.38
        assert patch.class_probs == dict(zip(classes, [0.38, 0.42, 0.20, 0.0, 0.0]))
        assert report.clean_score == report.cnn_quality_score == 0.38
        assert report.defects == []
        assert not any(op["trigger"].startswith("cnn:") for op in report.recommended_operations)

    argmax_report = analyze_artwork_quality(
        image, clf, defect_confidence_threshold=0.0, clean_margin=0.0
    )
    assert argmax_report.patch_reports[0].predicted_class == "jpeg_artifacts"
    assert [defect.defect_type for defect in argmax_report.defects] == ["jpeg_artifacts"]


def test_analyzer_reports_confident_defects() -> None:
    clf = Mock(
        spec=DefectClassifierModel,
        classes=["clean", "jpeg_artifacts", "blur", "pixelated", "noise"],
    )
    clf.predict_batch.return_value = (
        np.array([1]),
        np.array([[0.05, 0.89, 0.06, 0.0, 0.0]]),
        np.array([[0.10, 0.78, 0.12, 0.0, 0.0]]),
    )
    image = np.full((32, 32, 3), 128, dtype=np.uint8)

    report = analyze_artwork_quality(image, clf)

    assert [defect.defect_type for defect in report.defects] == ["jpeg_artifacts"]
    assert any(
        op["trigger"] == "cnn:jpeg_artifacts" and op["operation"] == "despeckle"
        for op in report.recommended_operations
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("defect_confidence_threshold", -0.1),
        ("defect_confidence_threshold", 1.1),
        ("clean_margin", -0.05),
    ],
)
def test_analyzer_rejects_invalid_confidence_cutoffs(name: str, value: float) -> None:
    image = np.full((32, 32, 3), 128, dtype=np.uint8)
    clf = Mock(spec=DefectClassifierModel)

    with pytest.raises(ValueError, match=name):
        analyze_artwork_quality(image, clf, **{name: value})

    clf.predict_batch.assert_not_called()


def test_v4_cnn_distinguishes_clean_and_blurred_artwork() -> None:
    checkpoint = REPO_ROOT / "models" / "defect_cnn_v4.npz"
    if not checkpoint.is_file():
        pytest.skip("Trained v4 defect CNN checkpoint is unavailable")
    clf = DefectClassifierModel.load(checkpoint, backend="im2col")
    image = generate_diverse_source_artwork(source_id=99021, size=256)
    blurred_image = image.filter(ImageFilter.GaussianBlur(radius=2.2))

    clean = analyze_artwork_quality(image, clf, max_patches=24)
    blurred = analyze_artwork_quality(blurred_image, clf, max_patches=24)

    assert clean.clean_score >= 0.55
    assert clean.clean_score > blurred.clean_score
    assert any(defect.defect_type == "blur" for defect in blurred.defects)
