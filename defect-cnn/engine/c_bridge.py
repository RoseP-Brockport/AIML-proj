"""ctypes bridge to the compiled native C convolution library."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np


def _native_lib_name() -> str:
    if sys.platform == "win32":
        return "conv2d.dll"
    if sys.platform == "darwin":
        return "conv2d.dylib"
    return "conv2d.so"


def _resolve_lib_path() -> Path:
    lib_name = _native_lib_name()
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "engine" / "native" / lib_name
    return Path(__file__).resolve().parent / "native" / lib_name


_LIB_PATH = _resolve_lib_path()
_LIB: ctypes.CDLL | None = None


def _load_lib() -> ctypes.CDLL | None:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _LIB_PATH.is_file():
        return None
    lib = ctypes.CDLL(str(_LIB_PATH))

    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)
    c_int = ctypes.c_int

    lib.conv2d_forward_f32.argtypes = [
        f32_p, f32_p, f32_p, f32_p,
        c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int,
    ]
    lib.conv2d_forward_f32.restype = None

    lib.conv2d_backward_f32.argtypes = [
        f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
        c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int,
    ]
    lib.conv2d_backward_f32.restype = None

    lib.conv2d_forward_f64.argtypes = [
        f64_p, f64_p, f64_p, f64_p,
        c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int,
    ]
    lib.conv2d_forward_f64.restype = None

    lib.conv2d_backward_f64.argtypes = [
        f64_p, f64_p, f64_p, f64_p, f64_p, f64_p,
        c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int,
    ]
    lib.conv2d_backward_f64.restype = None

    _LIB = lib
    return _LIB


def is_c_backend_available() -> bool:
    """Return True if the compiled native C convolution shared library is available."""
    return _load_lib() is not None


def conv2d_forward_c(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None,
    stride: int,
    padding: int,
) -> np.ndarray:
    """Run Conv2D forward pass via native C library."""
    lib = _load_lib()
    if lib is None:
        raise RuntimeError(
            f"Native C convolution library not found at {_LIB_PATH}. "
            "Run `python scripts/build_native_conv.py` first."
        )

    dtype = np.float64 if x.dtype == np.float64 else np.float32
    x_c = np.ascontiguousarray(x, dtype=dtype)
    w_c = np.ascontiguousarray(w, dtype=dtype)
    b_c = np.ascontiguousarray(b, dtype=dtype) if b is not None else None

    n, c_in, h, w_in = x_c.shape
    c_out, _, kh, kw = w_c.shape
    h_out = (h + 2 * padding - kh) // stride + 1
    w_out = (w_in + 2 * padding - kw) // stride + 1
    y = np.empty((n, c_out, h_out, w_out), dtype=dtype)

    if dtype == np.float64:
        p_t = ctypes.POINTER(ctypes.c_double)
        lib.conv2d_forward_f64(
            x_c.ctypes.data_as(p_t),
            w_c.ctypes.data_as(p_t),
            b_c.ctypes.data_as(p_t) if b_c is not None else ctypes.cast(0, p_t),
            y.ctypes.data_as(p_t),
            n, c_in, h, w_in, c_out, kh, kw, stride, padding, h_out, w_out,
        )
    else:
        p_t = ctypes.POINTER(ctypes.c_float)
        lib.conv2d_forward_f32(
            x_c.ctypes.data_as(p_t),
            w_c.ctypes.data_as(p_t),
            b_c.ctypes.data_as(p_t) if b_c is not None else ctypes.cast(0, p_t),
            y.ctypes.data_as(p_t),
            n, c_in, h, w_in, c_out, kh, kw, stride, padding, h_out, w_out,
        )
    return y


def conv2d_backward_c(
    x: np.ndarray,
    w: np.ndarray,
    dy: np.ndarray,
    stride: int,
    padding: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Conv2D backward pass via native C library."""
    lib = _load_lib()
    if lib is None:
        raise RuntimeError(
            f"Native C convolution library not found at {_LIB_PATH}. "
            "Run `python scripts/build_native_conv.py` first."
        )

    dtype = np.float64 if x.dtype == np.float64 else np.float32
    x_c = np.ascontiguousarray(x, dtype=dtype)
    w_c = np.ascontiguousarray(w, dtype=dtype)
    dy_c = np.ascontiguousarray(dy, dtype=dtype)

    n, c_in, h, w_in = x_c.shape
    c_out, _, kh, kw = w_c.shape
    _, _, h_out, w_out = dy_c.shape

    dx = np.empty_like(x_c)
    dw = np.empty_like(w_c)
    db = np.empty((c_out,), dtype=dtype)

    if dtype == np.float64:
        p_t = ctypes.POINTER(ctypes.c_double)
        lib.conv2d_backward_f64(
            x_c.ctypes.data_as(p_t),
            w_c.ctypes.data_as(p_t),
            dy_c.ctypes.data_as(p_t),
            dx.ctypes.data_as(p_t),
            dw.ctypes.data_as(p_t),
            db.ctypes.data_as(p_t),
            n, c_in, h, w_in, c_out, kh, kw, stride, padding, h_out, w_out,
        )
    else:
        p_t = ctypes.POINTER(ctypes.c_float)
        lib.conv2d_backward_f32(
            x_c.ctypes.data_as(p_t),
            w_c.ctypes.data_as(p_t),
            dy_c.ctypes.data_as(p_t),
            dx.ctypes.data_as(p_t),
            dw.ctypes.data_as(p_t),
            db.ctypes.data_as(p_t),
            n, c_in, h, w_in, c_out, kh, kw, stride, padding, h_out, w_out,
        )
    return dx, dw, db
