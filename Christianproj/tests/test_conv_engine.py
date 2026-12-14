"""Gradient, backend parity, and checkpoint tests for the convolution engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.c_bridge import is_c_backend_available
from engine.layers import (
    BatchNorm2d,
    Conv2D,
    Dropout,
    Flatten,
    GlobalAvgMaxPool2D,
    GlobalAvgPool2D,
    GlobalMaxPool2D,
    Linear,
    MaxPool2D,
    ReLU,
    Sequential,
)
from engine.losses import SoftmaxCrossEntropy
from engine.optimizer import Adam
from engine.serialization import load_checkpoint, save_checkpoint
from tests.test_grad_check import eval_numerical_gradient, rel_error


@pytest.mark.parametrize("stride,padding", [(1, 1), (2, 0), (2, 1)])
def test_conv2d_backend_numerical_parity(stride: int, padding: int) -> None:
    assert is_c_backend_available(), "Native C conv2d library must be compiled"
    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, 3, 9, 8)).astype(np.float32)

    layers = {}
    for b in ("naive", "im2col", "c"):
        layer = Conv2D(3, 4, kernel_size=3, stride=stride, padding=padding, backend=b)
        layers[b] = layer

    # Copy identical weights and biases
    for b in ("im2col", "c"):
        layers[b].W[...] = layers["naive"].W
        layers[b].b[...] = layers["naive"].b

    outs = {b: layers[b].forward(x) for b in layers}
    dy = rng.standard_normal(outs["naive"].shape).astype(np.float32)
    dxs = {b: layers[b].backward(dy) for b in layers}

    for b in ("im2col", "c"):
        np.testing.assert_allclose(outs[b], outs["naive"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(dxs[b], dxs["naive"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(layers[b].dW, layers["naive"].dW, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(layers[b].db, layers["naive"].db, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend", ["naive", "im2col", "c"])
def test_cnn_finite_difference_gradients(backend: str) -> None:
    rng = np.random.default_rng(99)
    x = rng.standard_normal((2, 2, 6, 6)).astype(np.float64)
    y = np.array([1, 0])

    model = Sequential(
        [
            Conv2D(2, 3, kernel_size=3, stride=1, padding=1, backend=backend, rng=rng),
            ReLU(),
            MaxPool2D(pool_size=2, stride=2),
            Flatten(),
            Linear(3 * 3 * 3, 2, rng=rng),
        ]
    )
    criterion = SoftmaxCrossEntropy()

    for layer in model.layers:
        if hasattr(layer, "W"):
            layer.W = layer.W.astype(np.float64)
            layer.b = layer.b.astype(np.float64)
            layer.dW = layer.dW.astype(np.float64)
            layer.db = layer.db.astype(np.float64)

    logits = model.forward(x)
    criterion.forward(logits, y)
    dx = model.backward(criterion.backward())

    loss_fn = lambda: criterion.forward(model.forward(x), y)
    num_dx = eval_numerical_gradient(loss_fn, x)
    assert rel_error(num_dx, dx) < 1e-6

    for idx, layer in enumerate(model.layers):
        for name in ("W", "b"):
            param = getattr(layer, name, None)
            grad = getattr(layer, f"d{name}", None)
            if param is None:
                continue
            num_g = eval_numerical_gradient(loss_fn, param)
            err = rel_error(num_g, grad)
            assert err < 1e-6, f"{backend} layer {idx} {name} rel_error={err}"


def test_maxpool_nondivisible_grad_check() -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal((2, 2, 5, 5)).astype(np.float64)
    pool = MaxPool2D(pool_size=2, stride=1)
    y = pool.forward(x)
    dout = rng.standard_normal(y.shape).astype(np.float64)
    dx = pool.backward(dout)

    def loss_fn() -> float:
        return float(np.sum(pool.forward(x) * dout))

    num_dx = eval_numerical_gradient(loss_fn, x)
    assert rel_error(num_dx, dx) < 1e-7


def test_adam_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    x = rng.standard_normal((8, 1, 8, 8)).astype(np.float32)
    y = rng.integers(0, 2, size=(8,))
    model = Sequential(
        [
            Conv2D(1, 4, kernel_size=3, padding=1, backend="c", rng=rng),
            ReLU(),
            MaxPool2D(2),
            Flatten(),
            Linear(4 * 4 * 4, 2, rng=rng),
        ]
    )
    crit = SoftmaxCrossEntropy()
    opt = Adam(model.parameters(), lr=1e-2)

    l0 = crit.forward(model.forward(x), y)
    for _ in range(10):
        opt.zero_grad()
        loss = crit.forward(model.forward(x), y)
        model.backward(crit.backward())
        opt.step()
    assert loss < l0

    ckpt = save_checkpoint(model, tmp_path / "test_ckpt.npz", metadata={"step": 10})
    model2 = Sequential(
        [
            Conv2D(1, 4, kernel_size=3, padding=1, backend="c", rng=np.random.default_rng(1)),
            ReLU(),
            MaxPool2D(2),
            Flatten(),
            Linear(4 * 4 * 4, 2, rng=np.random.default_rng(1)),
        ]
    )
    meta = load_checkpoint(model2, ckpt)
    assert meta == {"step": 10}
    np.testing.assert_allclose(model.forward(x), model2.forward(x), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("backend", ["naive", "im2col", "c"])
def test_conv2d_strided_padded_gradients(backend: str) -> None:
    rng = np.random.default_rng(123)
    x = rng.standard_normal((2, 2, 5, 4))
    conv = Conv2D(2, 3, kernel_size=3, stride=2, padding=1, backend=backend, rng=rng)
    conv.W = conv.W.astype(np.float64)
    conv.b = rng.standard_normal(conv.b.shape)
    conv.dW = np.zeros_like(conv.W)
    conv.db = np.zeros_like(conv.b)
    dout = rng.standard_normal((2, 3, 3, 2))
    assert conv.forward(x).shape == dout.shape
    dx = conv.backward(dout)

    def loss_fn() -> float:
        return float(np.sum(conv.forward(x) * dout))

    for param, grad in ((x, dx), *conv.params_and_grads()):
        np.testing.assert_allclose(eval_numerical_gradient(loss_fn, param), grad, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_batchnorm_gradients_and_running_statistics(training: bool) -> None:
    rng = np.random.default_rng(21)
    x = rng.normal(loc=2.0, scale=1.5, size=(2, 3, 2, 4))
    dout = rng.standard_normal(x.shape)
    bn = BatchNorm2d(3, momentum=0.25)
    bn.gamma = np.array([1.2, -0.7, 0.4])
    bn.beta = np.array([0.1, 0.2, -0.3])
    bn.dgamma = np.zeros_like(bn.gamma)
    bn.dbeta = np.zeros_like(bn.beta)
    bn.running_mean[:] = [-1.0, 0.5, -0.25]
    bn.running_var[:] = [0.5, 2.0, 0.75]
    mean_before = bn.running_mean.copy()
    var_before = bn.running_var.copy()

    def set_forward_mode() -> None:
        if training:
            assert bn.train() is bn
        else:
            assert bn.eval() is bn

    set_forward_mode()
    out = bn.forward(x)
    axes = (0, 2, 3)
    if training:
        mean = x.mean(axis=axes)
        var = x.var(axis=axes)
        np.testing.assert_allclose(bn.running_mean, 0.75 * mean_before + 0.25 * mean)
        np.testing.assert_allclose(bn.running_var, 0.75 * var_before + 0.25 * x.var(axis=axes, ddof=1))
    else:
        mean = mean_before.astype(x.dtype)
        var = var_before.astype(x.dtype)

    expected = (x - mean[None, :, None, None]) / np.sqrt(var[None, :, None, None] + bn.eps)
    expected = expected * bn.gamma[None, :, None, None] + bn.beta[None, :, None, None]
    assert out.dtype == x.dtype
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

    # Backward follows the mode of the cached forward pass.
    bn.train(not training)
    dx = bn.backward(dout)
    set_forward_mode()

    def loss_fn() -> float:
        return float(np.sum(bn.forward(x) * dout))

    for param, grad in ((x, dx), *bn.params_and_grads()):
        np.testing.assert_allclose(eval_numerical_gradient(loss_fn, param), grad, rtol=1e-6, atol=1e-8)

    if not training:
        np.testing.assert_array_equal(bn.running_mean, mean_before)
        np.testing.assert_array_equal(bn.running_var, var_before)


def test_batchnorm_single_value_per_channel() -> None:
    bn = BatchNorm2d(2, momentum=0.5)
    x = np.array([[[[2.0]], [[-4.0]]]], dtype=np.float32)
    out = bn.forward(x)
    assert out.dtype == x.dtype
    np.testing.assert_array_equal(out, np.zeros_like(x))
    np.testing.assert_array_equal(bn.running_mean, [1.0, -2.0])
    np.testing.assert_array_equal(bn.running_var, [0.5, 0.5])
    np.testing.assert_array_equal(bn.backward(np.ones_like(out)), np.zeros_like(x))


@pytest.mark.parametrize("pool_type", [GlobalAvgPool2D, GlobalMaxPool2D, GlobalAvgMaxPool2D])
def test_global_pool_gradients(pool_type: type) -> None:
    rng = np.random.default_rng(30)
    x = rng.standard_normal((2, 3, 2, 4))
    pool = pool_type()
    out = pool.forward(x)
    avg = np.mean(x, axis=(2, 3))
    maximum = np.max(x, axis=(2, 3))
    expected = {
        GlobalAvgPool2D: avg,
        GlobalMaxPool2D: maximum,
        GlobalAvgMaxPool2D: np.concatenate((avg, maximum), axis=1),
    }[pool_type]
    np.testing.assert_array_equal(out, expected)
    dout = rng.standard_normal(out.shape)
    dx = pool.backward(dout)
    assert dx.shape == x.shape
    assert dx.flags.c_contiguous

    def loss_fn() -> float:
        return float(np.sum(pool.forward(x) * dout))

    np.testing.assert_allclose(eval_numerical_gradient(loss_fn, x), dx, rtol=1e-6, atol=1e-8)
    pool.forward(x.astype(np.float32))
    assert pool.backward(dout.astype(np.float32)).dtype == np.float32


def test_dropout_training_scaling_and_eval_identity() -> None:
    p = 0.25
    seed = 42
    x = np.arange(1, 25, dtype=np.float32).reshape(2, 3, 2, 2)
    dropout = Dropout(p=p, rng=np.random.default_rng(seed))
    keep = np.random.default_rng(seed).random(x.shape) >= p
    assert np.any(keep) and np.any(~keep)
    mask = keep.astype(x.dtype) * np.float32(1.0 / (1.0 - p))

    assert dropout.train() is dropout
    out = dropout.forward(x)
    assert out.dtype == x.dtype
    np.testing.assert_array_equal(out, x * mask)
    np.testing.assert_array_equal(dropout.backward(x), x * mask)

    assert dropout.eval() is dropout
    assert dropout.forward(x) is x
    assert dropout.forward(x) is x
    assert dropout.backward(x) is x


@pytest.mark.parametrize(
    "training,p",
    [(False, 0.25), (True, 0.25), (True, 0.0)],
    ids=["eval", "frozen-mask", "zero-probability"],
)
def test_dropout_gradients(training: bool, p: float) -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal((2, 3, 2, 2))
    dout = rng.standard_normal(x.shape)
    mask_rng = np.random.default_rng(35)
    rng_state = mask_rng.bit_generator.state
    dropout = Dropout(p=p, rng=mask_rng).train(training)
    dropout.forward(x)
    dx = dropout.backward(dout)

    def loss_fn() -> float:
        mask_rng.bit_generator.state = rng_state
        return float(np.sum(dropout.forward(x) * dout))

    np.testing.assert_allclose(eval_numerical_gradient(loss_fn, x), dx, rtol=1e-6, atol=1e-8)


def test_checkpoint_roundtrip_with_batchnorm_and_dropout(tmp_path: Path) -> None:
    def make_model(seed: int) -> tuple[Sequential, BatchNorm2d]:
        rng = np.random.default_rng(seed)
        bn = BatchNorm2d(3)
        return Sequential([
            Conv2D(2, 3, kernel_size=3, stride=2, padding=1, rng=rng),
            bn,
            GlobalAvgMaxPool2D(),
            Dropout(rng=rng),
            Linear(6, 2, rng=rng),
        ]), bn

    rng = np.random.default_rng(45)
    x = rng.normal(loc=2.0, scale=1.5, size=(4, 2, 5, 6)).astype(np.float32)
    model, bn = make_model(46)
    assert model.training and all(layer.training for layer in model.layers)
    assert model.eval() is model
    assert not model.training and all(not layer.training for layer in model.layers)
    assert model.train() is model
    assert model.training and all(layer.training for layer in model.layers)
    model.forward(x)
    assert np.any(bn.running_mean != 0.0)
    assert np.any(bn.running_var != 1.0)

    path = save_checkpoint(model, tmp_path / "batchnorm_ckpt.npz", metadata={"step": 1})
    model2, bn2 = make_model(47)
    mean_buffer, var_buffer = model2.buffers()
    assert load_checkpoint(model2, path) == {"step": 1}
    assert bn2.running_mean is mean_buffer
    assert bn2.running_var is var_buffer
    np.testing.assert_array_equal(bn2.running_mean, bn.running_mean)
    np.testing.assert_array_equal(bn2.running_var, bn.running_var)

    for net in (model, model2):
        assert net.eval() is net
        assert not net.training and all(not layer.training for layer in net.layers)
    out = model.forward(x)
    assert out.dtype == x.dtype
    np.testing.assert_allclose(model2.forward(x), out, rtol=1e-6, atol=1e-6)
