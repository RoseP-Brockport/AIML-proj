"""Pure NumPy + native C neural network engine."""

from .c_bridge import is_c_backend_available
from .layers import (
    BatchNorm2d,
    Conv2D,
    Dropout,
    Flatten,
    GlobalAvgMaxPool2D,
    GlobalAvgPool2D,
    GlobalMaxPool2D,
    Layer,
    Linear,
    MaxPool2D,
    ReLU,
    Sequential,
)
from .losses import SoftmaxCrossEntropy
from .optimizer import Adam, SGD
from .serialization import load_checkpoint, save_checkpoint

__all__ = [
    "Adam",
    "BatchNorm2d",
    "Conv2D",
    "Dropout",
    "Flatten",
    "GlobalAvgMaxPool2D",
    "GlobalAvgPool2D",
    "GlobalMaxPool2D",
    "Layer",
    "Linear",
    "MaxPool2D",
    "ReLU",
    "SGD",
    "Sequential",
    "SoftmaxCrossEntropy",
    "is_c_backend_available",
    "load_checkpoint",
    "save_checkpoint",
]
