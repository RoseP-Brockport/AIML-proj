"""MNIST CNN demonstration preserving the original CSC434 academic benchmark."""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

import numpy as np

from engine.layers import Conv2D, Flatten, Linear, MaxPool2D, ReLU, Sequential
from engine.losses import SoftmaxCrossEntropy
from engine.optimizer import Adam

REPO_ROOT = Path(__file__).resolve().parents[1]
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DEFAULT_MNIST_PATH = REPO_ROOT / "data" / "mnist.npz"


def ensure_mnist(path: Path = DEFAULT_MNIST_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        print(f"Downloading MNIST dataset to {path}...")
        urllib.request.urlretrieve(MNIST_URL, path)
    return path


def load_mnist(path: Path = DEFAULT_MNIST_PATH):
    ensure_mnist(path)
    with np.load(path) as data:
        x_train = data["x_train"].astype(np.float32)[:, None, :, :] / 255.0
        y_train = data["y_train"].astype(np.int64)
        x_test = data["x_test"].astype(np.float32)[:, None, :, :] / 255.0
        y_test = data["y_test"].astype(np.int64)
    return x_train, y_train, x_test, y_test


def build_mnist_cnn(backend: str = "c", seed: int = 42) -> Sequential:
    rng = np.random.default_rng(seed)
    return Sequential(
        [
            Conv2D(1, 8, kernel_size=3, padding=1, backend=backend, rng=rng),
            ReLU(),
            MaxPool2D(2),
            Conv2D(8, 16, kernel_size=3, padding=1, backend=backend, rng=rng),
            ReLU(),
            MaxPool2D(2),
            Flatten(),
            Linear(16 * 7 * 7, 64, rng=rng),
            ReLU(),
            Linear(64, 10, rng=rng),
        ]
    )


def evaluate_accuracy(model: Sequential, x: np.ndarray, y: np.ndarray, batch_size: int = 256) -> float:
    correct = 0
    for i in range(0, len(x), batch_size):
        logits = model.forward(x[i:i + batch_size])
        preds = np.argmax(logits, axis=1)
        correct += int(np.sum(preds == y[i:i + batch_size]))
    return correct / len(x)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom CNN on MNIST.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-limit", type=int, default=12000)
    parser.add_argument("--test-limit", type=int, default=2000)
    parser.add_argument("--backend", type=str, default="c")
    args = parser.parse_args()

    x_train, y_train, x_test, y_test = load_mnist()
    x_train, y_train = x_train[: args.train_limit], y_train[: args.train_limit]
    x_test, y_test = x_test[: args.test_limit], y_test[: args.test_limit]

    model = build_mnist_cnn(backend=args.backend)
    criterion = SoftmaxCrossEntropy()
    opt = Adam(model.parameters(), lr=2e-3)
    rng = np.random.default_rng(42)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        perm = rng.permutation(len(x_train))
        total_loss = 0.0
        steps = 0
        for start in range(0, len(x_train), args.batch_size):
            idx = perm[start : start + args.batch_size]
            xb, yb = x_train[idx], y_train[idx]
            opt.zero_grad()
            logits = model.forward(xb)
            loss = criterion.forward(logits, yb)
            model.backward(criterion.backward())
            opt.step()
            total_loss += loss
            steps += 1
        acc = evaluate_accuracy(model, x_test, y_test)
        dt = time.perf_counter() - t0
        print(
            f"Epoch {epoch}/{args.epochs} | backend={args.backend} | "
            f"train_loss={total_loss / steps:.4f} | test_acc={acc * 100:.2f}% | time={dt:.2f}s"
        )


if __name__ == "__main__":
    main()
