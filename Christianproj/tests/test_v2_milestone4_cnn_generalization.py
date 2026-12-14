"""V2 Milestone 4 tests: defect_cnn_v2 source-split dataset, generalization, and multi-scale QA."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from designqc.classifier import (
    DefectClassifierModel,
    analyze_artwork_quality,
    generate_diverse_source_artwork,
    generate_real_style_validation_set,
    generate_v2_defect_dataset,
)
from designqc.optimization.refiner import DEFAULT_CLASSIFIER_PATH

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_V1 = REPO_ROOT / "models" / "defect_cnn_v1.npz"
CKPT_V2 = REPO_ROOT / "models" / "defect_cnn_v2.npz"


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

    # Crisp 2x supersampled typography poster
    img = generate_diverse_source_artwork(source_id=99021, size=256)
    qa = analyze_artwork_quality(img, clf_v2, max_patches=24, multi_scale=True)

    assert qa.multi_scale_clean_score is not None
    assert qa.clean_score >= 0.55

    # Explicit blur detection works smoothly alongside multi-scale
    from PIL import ImageFilter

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


def test_default_classifier_path_loads_v4_realworld() -> None:
    assert DEFAULT_CLASSIFIER_PATH.name == "defect_cnn_v4_realworld.npz"
    assert DEFAULT_CLASSIFIER_PATH.is_file()
    clf = DefectClassifierModel.load(DEFAULT_CLASSIFIER_PATH, backend="im2col")
    assert clf.arch == "v4"
    assert not clf.model.training
    image = generate_diverse_source_artwork(source_id=99021, size=256)
    report = analyze_artwork_quality(image, clf, max_patches=24, multi_scale=True)
    assert report.clean_score >= 0.55
