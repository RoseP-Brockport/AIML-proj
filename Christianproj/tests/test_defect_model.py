"""Pure-NumPy tests for DefectClassifierModel, checkpoints, and backend parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from designqc.classifier.model import (
    DEFECT_CLASSES,
    DefectClassifierModel,
    build_defect_cnn,
    build_defect_cnn_v4,
    count_parameters,
    softmax,
)
from engine.layers import Linear
from engine.losses import SoftmaxCrossEntropy
from engine.optimizer import Adam

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_V1 = REPO_ROOT / "models" / "defect_cnn_v1.npz"
CKPT_V2 = REPO_ROOT / "models" / "defect_cnn_v2.npz"


def test_linear_weights_and_gradients_are_float32() -> None:
    layer = Linear(8, 4)
    assert layer.W.dtype == np.float32
    assert layer.dW.dtype == np.float32


def test_defect_classifier_checkpoint_round_trips_custom_classes(tmp_path: Path) -> None:
    classes = ("clean", "blur", "noise")
    original = DefectClassifierModel(classes=classes, temperature=1.5)
    checkpoint = original.save(tmp_path / "custom_classes.npz")

    restored = DefectClassifierModel.load(checkpoint)

    assert restored.classes == classes
    assert restored.temperature == original.temperature
    rng = np.random.default_rng(17)
    patches = rng.standard_normal((2, 3, 32, 32), dtype=np.float32)
    expected_preds, expected_raw, expected_calibrated = original.predict_batch(patches)
    preds, raw, calibrated = restored.predict_batch(patches)
    assert raw.shape == calibrated.shape == (len(patches), len(classes))
    np.testing.assert_array_equal(preds, expected_preds)
    np.testing.assert_array_equal(raw, expected_raw)
    np.testing.assert_array_equal(calibrated, expected_calibrated)


def test_defect_cnn_forward_and_backend_parity() -> None:
    rng = np.random.default_rng(17)
    x = rng.standard_normal((4, 3, 32, 32)).astype(np.float32)

    clf_im2col = DefectClassifierModel(build_defect_cnn(backend="im2col", seed=42), backend="im2col")
    clf_c = DefectClassifierModel(build_defect_cnn(backend="c", seed=42), backend="c")

    p1, r1, c1 = clf_im2col.predict_batch(x)
    p2, r2, c2 = clf_c.predict_batch(x)

    assert p1.shape == (4,)
    assert r1.shape == (4, len(DEFECT_CLASSES))
    assert c1.shape == (4, len(DEFECT_CLASSES))
    np.testing.assert_allclose(np.sum(r1, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.sum(c1, axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_allclose(r1, r2, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(c1, c2, rtol=1e-5, atol=1e-5)


def test_defect_cnn_pretrained_checkpoints_load_and_infer() -> None:
    assert CKPT_V1.is_file()
    assert CKPT_V2.is_file()

    with np.load(REPO_ROOT / "data" / "synthetic_defects" / "defect_patches_32.npz") as data:
        x_test = data["x_test"][:32]
        y_test = data["y_test"][:32]

    for ckpt in (CKPT_V1, CKPT_V2):
        clf_im2col = DefectClassifierModel.load(ckpt, backend="im2col")
        clf_c = DefectClassifierModel.load(ckpt, backend="c")
        preds_im, _, probs_im = clf_im2col.predict_batch(x_test)
        preds_c, _, probs_c = clf_c.predict_batch(x_test)
        np.testing.assert_array_equal(preds_im, preds_c)
        np.testing.assert_allclose(probs_im, probs_c, rtol=1e-4, atol=1e-4)
        assert float(np.mean(preds_im == y_test)) >= 0.70


def test_temperature_softmax_smooths_probabilities() -> None:
    logits = np.array([[3.0, 1.0, 0.0, -1.0, -2.0]], dtype=np.float32)
    sharp = softmax(logits, temperature=0.5)
    soft = softmax(logits, temperature=2.0)
    assert float(sharp[0, 0]) > float(soft[0, 0])
    np.testing.assert_allclose(np.sum(soft, axis=1), 1.0, atol=1e-6)


def test_defect_cnn_architecture_parameter_counts() -> None:
    assert count_parameters(build_defect_cnn()) == 44029
    assert count_parameters(build_defect_cnn(arch="v1")) == 44029

    channels = (3, 24, 32, 48, 64, 64)
    conv_params = sum(
        (in_channels * 3 * 3 + 1) * out_channels
        for in_channels, out_channels in zip(channels, channels[1:])
    )
    batchnorm_params = 2 * sum(channels[1:])
    linear_params = (2 * channels[-1] + 1) * len(DEFECT_CLASSES)
    expected_v4 = conv_params + batchnorm_params + linear_params
    assert expected_v4 == 87237
    assert count_parameters(build_defect_cnn(arch="v4")) == expected_v4
    assert count_parameters(build_defect_cnn_v4()) == expected_v4


def test_defect_cnn_rejects_unknown_architecture() -> None:
    with pytest.raises(ValueError) as exc_info:
        build_defect_cnn(arch="unknown")
    assert str(exc_info.value) == "Unknown arch 'unknown'; expected one of ('v1', 'v4')"


def test_defect_cnn_v4_training_reduces_loss() -> None:
    model = build_defect_cnn_v4(backend="im2col", seed=42)
    model.train()
    rng = np.random.default_rng(17)
    patches = rng.standard_normal((4, 3, 8, 8), dtype=np.float32)
    targets = np.array([0, 1, 2, 3])
    loss_fn = SoftmaxCrossEntropy()
    optimizer = Adam(model.parameters(), lr=1e-3)

    losses = []
    for _ in range(12):
        optimizer.zero_grad()
        logits = model.forward(patches)
        assert logits.shape == (len(patches), len(DEFECT_CLASSES))
        losses.append(loss_fn.forward(logits, targets))
        input_grad = model.backward(loss_fn.backward())
        assert input_grad.shape == patches.shape
        assert np.isfinite(input_grad).all()
        assert all(np.isfinite(grad).all() for _, grad in model.parameters())
        optimizer.step()

    assert np.isfinite(losses).all()
    assert losses[-1] < losses[0]


def test_defect_cnn_v4_eval_backend_parity() -> None:
    rng = np.random.default_rng(17)
    patches = rng.standard_normal((2, 3, 8, 8), dtype=np.float32)
    reference = DefectClassifierModel(arch="v4", backend="naive", temperature=1.5)
    reference.model.eval()
    expected_preds, expected_raw, expected_calibrated = reference.predict_batch(patches)

    for backend in ("im2col", "c"):
        clf = DefectClassifierModel(arch="v4", backend=backend, temperature=1.5)
        clf.model.eval()
        preds, raw, calibrated = clf.predict_batch(patches)
        np.testing.assert_array_equal(preds, expected_preds)
        np.testing.assert_allclose(raw, expected_raw, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(calibrated, expected_calibrated, rtol=1e-5, atol=1e-5)


def test_defect_cnn_v4_predict_batch_is_deterministic_and_preserves_mode() -> None:
    clf = DefectClassifierModel(build_defect_cnn_v4(backend="im2col", dropout=0.5), temperature=1.5)
    assert clf.arch == "v4"
    rng = np.random.default_rng(17)
    patches = rng.standard_normal((2, 3, 8, 8), dtype=np.float32)

    clf.model.train()
    first = clf.predict_batch(patches)
    assert clf.model.training
    second = clf.predict_batch(patches)
    assert clf.model.training

    clf.model.eval()
    eval_output = clf.predict_batch(patches)
    assert not clf.model.training
    for first_value, second_value, eval_value in zip(first, second, eval_output):
        np.testing.assert_array_equal(first_value, second_value)
        np.testing.assert_array_equal(first_value, eval_value)


def test_defect_cnn_v4_checkpoint_round_trip(tmp_path: Path) -> None:
    classes = ("clear", "soft", "grainy")
    original = DefectClassifierModel(arch="v4", classes=classes, temperature=1.75, backend="im2col")
    rng = np.random.default_rng(17)
    patches = rng.standard_normal((2, 3, 8, 8), dtype=np.float32)

    original.model.eval()
    initial_logits = original.model.forward(patches)
    original.model.train()
    for _ in range(3):
        training_patches = rng.normal(2.0, 0.5, size=(4, 3, 8, 8)).astype(np.float32)
        original.model.forward(training_patches)
    original.model.eval()
    expected_logits = original.model.forward(patches)
    assert not np.allclose(expected_logits, initial_logits)
    expected_preds, expected_raw, expected_calibrated = original.predict_batch(patches)
    checkpoint = original.save(tmp_path / "v4.npz")

    for backend in ("im2col", "c"):
        restored = DefectClassifierModel.load(checkpoint, backend=backend)
        assert restored.arch == "v4"
        assert restored.classes == classes
        assert restored.temperature == original.temperature
        assert not restored.model.training

        logits = restored.model.forward(patches)
        preds, raw, calibrated = restored.predict_batch(patches)
        np.testing.assert_array_equal(preds, expected_preds)
        for actual, expected in (
            (logits, expected_logits),
            (raw, expected_raw),
            (calibrated, expected_calibrated),
        ):
            if backend == "im2col":
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
