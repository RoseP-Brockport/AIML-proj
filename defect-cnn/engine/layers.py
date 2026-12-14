from __future__ import annotations

import numpy as np


class Layer:
    training: bool = True

    def train(self, mode: bool = True) -> Layer:
        self.training = bool(mode)
        return self

    def eval(self) -> Layer:
        return self.train(False)

    def forward(self, x:np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, dout:np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def params_and_grads(self):
        return []

    def state_buffers(self) -> list[np.ndarray]:
        return []


class Sequential:
    def __init__(self, layers: list[Layer]):
        self.layers = layers
        self.training = True

    def train(self, mode: bool = True) -> Sequential:
        self.training = bool(mode)
        for layer in self.layers:
            layer.train(mode)
        return self

    def eval(self) -> Sequential:
        return self.train(False)

    def forward(self, x:np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dout: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def parameters(self):
        for layer in self.layers:
            yield from layer.params_and_grads()

    def buffers(self):
        for layer in self.layers:
            yield from layer.state_buffers()


class Linear(Layer):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.Generator | None = None,
    ):
        if rng is None:
            rng = np.random.default_rng()

        # He initialization scaled for ReLU stability
        scale = np.float32(np.sqrt(2.0 / in_features))
        self.W = rng.standard_normal((in_features, out_features), dtype=np.float32) * scale
        self.b = np.zeros(out_features, dtype=np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x_cache = None

    def forward(self, x:np.ndarray) -> np.ndarray:
        self.x_cache = x
        return x @ self.W + self.b

    def backward(self, dout: np.ndarray) -> np.ndarray:
        self.dW[...] = self.x_cache.T @ dout
        self.db[...] = np.sum(dout, axis=0)
        return dout @ self.W.T

    def params_and_grads(self):
        yield (self.W, self.dW)
        yield (self.b, self.db)


class ReLU(Layer):
    def __init__(self):
        self.mask = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.mask = x > 0
        return np.where(self.mask, x, 0.0)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self.mask


class Conv2D(Layer):
    """2D Convolution layer supporting naive Python, im2col GEMM, and native C backends."""

    VALID_BACKENDS = ("auto", "naive", "im2col", "c")

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int = 1,
        padding: int = 0,
        backend: str = "auto",
        rng: np.random.Generator | None = None,
    ):
        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"Unknown backend '{backend}'; expected one of {self.VALID_BACKENDS}")
        if rng is None:
            rng = np.random.default_rng()

        if isinstance(kernel_size, int):
            kh, kw = kernel_size, kernel_size
        else:
            kh, kw = int(kernel_size[0]), int(kernel_size[1])

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = (kh, kw)
        self.stride = int(stride)
        self.padding = int(padding)
        self.backend = backend

        fan_in = self.in_channels * kh * kw
        scale = np.float32(np.sqrt(2.0 / fan_in))
        self.W = (rng.standard_normal((self.out_channels, self.in_channels, kh, kw), dtype=np.float32) * scale).astype(np.float32)
        self.b = np.zeros(self.out_channels, dtype=np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x_cache: np.ndarray | None = None
        self._cols_cache: np.ndarray | None = None

    def _resolve_backend(self) -> str:
        if self.backend != "auto":
            return self.backend
        # Benchmark-verified fastest backend on CPU is im2col + NumPy BLAS GEMM
        return "im2col"

    def _out_dims(self, h: int, w: int) -> tuple[int, int]:
        kh, kw = self.kernel_size
        h_out = (h + 2 * self.padding - kh) // self.stride + 1
        w_out = (w + 2 * self.padding - kw) // self.stride + 1
        return h_out, w_out

    def _im2col(self, x: np.ndarray) -> np.ndarray:
        n, c, h, w = x.shape
        kh, kw = self.kernel_size
        s, p = self.stride, self.padding
        h_out, w_out = self._out_dims(h, w)
        x_pad = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode="constant") if p > 0 else x
        cols = np.empty((n, c, kh, kw, h_out, w_out), dtype=x.dtype)
        for y_i in range(kh):
            y_max = y_i + s * h_out
            for x_i in range(kw):
                x_max = x_i + s * w_out
                cols[:, :, y_i, x_i, :, :] = x_pad[:, :, y_i:y_max:s, x_i:x_max:s]
        return cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * h_out * w_out, -1)

    def _col2im(self, dcols_2d: np.ndarray, x_shape: tuple[int, int, int, int]) -> np.ndarray:
        n, c, h, w = x_shape
        kh, kw = self.kernel_size
        s, p = self.stride, self.padding
        h_out, w_out = self._out_dims(h, w)
        dcols = dcols_2d.reshape(n, h_out, w_out, c, kh, kw).transpose(0, 3, 4, 5, 1, 2)
        dx_pad = np.zeros((n, c, h + 2 * p, w + 2 * p), dtype=dcols_2d.dtype)
        for y_i in range(kh):
            y_max = y_i + s * h_out
            for x_i in range(kw):
                x_max = x_i + s * w_out
                dx_pad[:, :, y_i:y_max:s, x_i:x_max:s] += dcols[:, :, y_i, x_i, :, :]
        return dx_pad[:, :, p:-p, p:-p] if p > 0 else dx_pad

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x_cache = x
        self._cols_cache = None
        mode = self._resolve_backend()
        n, c_in, h, w_in = x.shape
        kh, kw = self.kernel_size
        h_out, w_out = self._out_dims(h, w_in)

        if mode == "c":
            from engine.c_bridge import conv2d_forward_c

            return conv2d_forward_c(x, self.W, self.b, self.stride, self.padding)

        if mode == "im2col":
            cols_2d = self._im2col(x)
            self._cols_cache = cols_2d
            w_col = self.W.reshape(self.out_channels, -1).T
            out_2d = cols_2d @ w_col + self.b
            return out_2d.reshape(n, h_out, w_out, self.out_channels).transpose(0, 3, 1, 2)

        # Naive Python loop implementation preserved for academic comparison
        s, p = self.stride, self.padding
        x_pad = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode="constant") if p > 0 else x
        out = np.zeros((n, self.out_channels, h_out, w_out), dtype=x.dtype)
        for ni in range(n):
            for co in range(self.out_channels):
                bias = self.b[co]
                for oh in range(h_out):
                    ih0 = oh * s
                    for ow in range(w_out):
                        iw0 = ow * s
                        acc = bias
                        for ci in range(c_in):
                            for ky in range(kh):
                                for kx in range(kw):
                                    acc += x_pad[ni, ci, ih0 + ky, iw0 + kx] * self.W[co, ci, ky, kx]
                        out[ni, co, oh, ow] = acc
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self.x_cache is not None
        x = self.x_cache
        mode = self._resolve_backend()
        n, c_in, h, w_in = x.shape
        kh, kw = self.kernel_size
        _, _, h_out, w_out = dout.shape

        if mode == "c":
            from engine.c_bridge import conv2d_backward_c

            dx, dw, db = conv2d_backward_c(x, self.W, dout, self.stride, self.padding)
            self.dW[...] = dw
            self.db[...] = db
            return dx

        if mode == "im2col":
            cols_2d = self._cols_cache if self._cols_cache is not None else self._im2col(x)
            dy_2d = dout.transpose(0, 2, 3, 1).reshape(n * h_out * w_out, self.out_channels)
            self.db[...] = np.sum(dy_2d, axis=0)
            self.dW[...] = (cols_2d.T @ dy_2d).T.reshape(self.W.shape)
            w_col = self.W.reshape(self.out_channels, -1).T
            dcols_2d = dy_2d @ w_col.T
            return self._col2im(dcols_2d, x.shape)

        # Naive Python loop backward implementation
        s, p = self.stride, self.padding
        x_pad = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode="constant") if p > 0 else x
        dx_pad = np.zeros_like(x_pad)
        self.dW.fill(0.0)
        self.db.fill(0.0)
        for ni in range(n):
            for co in range(self.out_channels):
                for oh in range(h_out):
                    ih0 = oh * s
                    for ow in range(w_out):
                        iw0 = ow * s
                        g = dout[ni, co, oh, ow]
                        self.db[co] += g
                        for ci in range(c_in):
                            for ky in range(kh):
                                for kx in range(kw):
                                    self.dW[co, ci, ky, kx] += x_pad[ni, ci, ih0 + ky, iw0 + kx] * g
                                    dx_pad[ni, ci, ih0 + ky, iw0 + kx] += self.W[co, ci, ky, kx] * g
        return dx_pad[:, :, p:-p, p:-p] if p > 0 else dx_pad

    def params_and_grads(self):
        yield (self.W, self.dW)
        yield (self.b, self.db)


class MaxPool2D(Layer):
    """2D max pooling layer."""

    def __init__(self, pool_size: int = 2, stride: int | None = None):
        self.pool_size = int(pool_size)
        self.stride = int(pool_size if stride is None else stride)
        self._x_shape: tuple[int, int, int, int] | None = None
        self._argmax: np.ndarray | None = None
        self._fast_path = False

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c, h, w = x.shape
        p, s = self.pool_size, self.stride
        self._x_shape = x.shape
        if p == s and h % p == 0 and w % p == 0:
            self._fast_path = True
            x_reshaped = x.reshape(n, c, h // p, p, w // p, p).transpose(0, 1, 2, 4, 3, 5)
            x_flat = x_reshaped.reshape(n, c, h // p, w // p, p * p)
            self._argmax = np.argmax(x_flat, axis=-1)
            return np.max(x_flat, axis=-1)

        self._fast_path = False
        h_out = (h - p) // s + 1
        w_out = (w - p) // s + 1
        out = np.empty((n, c, h_out, w_out), dtype=x.dtype)
        argmax = np.empty((n, c, h_out, w_out), dtype=np.int64)
        for oh in range(h_out):
            ih0 = oh * s
            for ow in range(w_out):
                iw0 = ow * s
                patch = x[:, :, ih0:ih0 + p, iw0:iw0 + p].reshape(n, c, p * p)
                idx = np.argmax(patch, axis=-1)
                argmax[:, :, oh, ow] = idx
                out[:, :, oh, ow] = np.take_along_axis(patch, idx[..., None], axis=-1)[..., 0]
        self._argmax = argmax
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._x_shape is not None and self._argmax is not None
        n, c, h, w = self._x_shape
        p, s = self.pool_size, self.stride
        if self._fast_path:
            h_out, w_out = h // p, w // p
            dx_flat = np.zeros((n, c, h_out, w_out, p * p), dtype=dout.dtype)
            np.put_along_axis(dx_flat, self._argmax[..., None], dout[..., None], axis=-1)
            return dx_flat.reshape(n, c, h_out, w_out, p, p).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h, w)

        _, _, h_out, w_out = dout.shape
        dx = np.zeros(self._x_shape, dtype=dout.dtype)
        for oh in range(h_out):
            ih0 = oh * s
            for ow in range(w_out):
                iw0 = ow * s
                idx = self._argmax[:, :, oh, ow]
                kh = idx // p
                kw = idx % p
                n_idx = np.arange(n)[:, None]
                c_idx = np.arange(c)[None, :]
                np.add.at(dx, (n_idx, c_idx, ih0 + kh, iw0 + kw), dout[:, :, oh, ow])
        return dx


class Flatten(Layer):
    """Flatten (N, C, H, W) tensor to (N, C*H*W)."""

    def __init__(self):
        self._x_shape: tuple[int, ...] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._x_shape is not None
        return dout.reshape(self._x_shape)


class BatchNorm2d(Layer):
    """Normalize each channel across the batch and spatial dimensions."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        if num_features <= 0:
            raise ValueError("num_features must be positive")

        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.training = True

        self.gamma = np.ones(self.num_features, dtype=np.float32)
        self.beta = np.zeros(self.num_features, dtype=np.float32)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self.running_mean = np.zeros(self.num_features, dtype=np.float32)
        self.running_var = np.ones(self.num_features, dtype=np.float32)
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        channel_shape = (1, self.num_features, 1, 1)
        gamma = self.gamma.reshape(channel_shape).astype(x.dtype, copy=False)
        beta = self.beta.reshape(channel_shape).astype(x.dtype, copy=False)
        eps = x.dtype.type(self.eps)
        if self.training:
            axes = (0, 2, 3)
            mean = np.mean(x, axis=axes, keepdims=True)
            var = np.var(x, axis=axes, keepdims=True)
            n, _, h, w = x.shape
            count = n * h * w
            unbiased_var = var * (count / (count - 1)) if count > 1 else var

            momentum = self.momentum
            batch_mean = mean.reshape(-1).astype(self.running_mean.dtype, copy=False)
            batch_var = unbiased_var.reshape(-1).astype(self.running_var.dtype, copy=False)
            self.running_mean[...] = (1.0 - momentum) * self.running_mean + momentum * batch_mean
            self.running_var[...] = (1.0 - momentum) * self.running_var + momentum * batch_var
        else:
            mean = self.running_mean.reshape(channel_shape).astype(x.dtype, copy=False)
            var = self.running_var.reshape(channel_shape).astype(x.dtype, copy=False)

        inv_std = 1.0 / np.sqrt(var + eps)
        x_hat = (x - mean) * inv_std
        self._cache = (x_hat, inv_std, self.training)
        return gamma * x_hat + beta

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        x_hat, inv_std, was_training = self._cache
        axes = (0, 2, 3)
        self.dbeta[...] = np.sum(dout, axis=axes)
        self.dgamma[...] = np.sum(dout * x_hat, axis=axes)
        gamma = self.gamma.reshape(1, self.num_features, 1, 1).astype(dout.dtype, copy=False)

        if was_training:
            n, _, h, w = dout.shape
            count = n * h * w
            dx_hat = dout * gamma
            return (inv_std / count) * (
                count * dx_hat
                - np.sum(dx_hat, axis=axes, keepdims=True)
                - x_hat * np.sum(dx_hat * x_hat, axis=axes, keepdims=True)
            )

        return dout * (gamma * inv_std)

    def params_and_grads(self):
        yield self.gamma, self.dgamma
        yield self.beta, self.dbeta

    def state_buffers(self):
        yield self.running_mean
        yield self.running_var


class GlobalAvgPool2D(Layer):
    def __init__(self):
        self._x_shape: tuple[int, ...] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x_shape = x.shape
        return np.mean(x, axis=(2, 3))

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._x_shape is not None
        _, _, h, w = self._x_shape
        dx = np.empty(self._x_shape, dtype=dout.dtype)
        dx[...] = dout[:, :, None, None] / (h * w)
        return dx


class GlobalMaxPool2D(Layer):
    def __init__(self):
        self._x_shape: tuple[int, ...] | None = None
        self._argmax: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c, h, w = x.shape
        self._x_shape = x.shape
        x_flat = x.reshape(n, c, h * w)
        self._argmax = np.argmax(x_flat, axis=-1)
        return np.take_along_axis(x_flat, self._argmax[..., None], axis=-1)[..., 0]

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._x_shape is not None and self._argmax is not None
        n, c, h, w = self._x_shape
        dx_flat = np.zeros((n, c, h * w), dtype=dout.dtype)
        np.put_along_axis(dx_flat, self._argmax[..., None], dout[..., None], axis=-1)
        return dx_flat.reshape(self._x_shape)


class GlobalAvgMaxPool2D(Layer):
    def __init__(self):
        self._avg_pool = GlobalAvgPool2D()
        self._max_pool = GlobalMaxPool2D()

    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate((self._avg_pool.forward(x), self._max_pool.forward(x)), axis=1)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        davg, dmax = np.split(dout, 2, axis=1)
        return self._avg_pool.backward(davg) + self._max_pool.backward(dmax)


class Dropout(Layer):
    def __init__(self, p: float = 0.2, rng: np.random.Generator | None = None):
        if not 0.0 <= p < 1.0:
            raise ValueError("p must satisfy 0.0 <= p < 1.0")

        self.p = float(p)
        self._rng = rng if rng is not None else np.random.default_rng()
        self._mask: np.ndarray | None = None
        self.training = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            self._mask = None
            return x

        keep = self._rng.random(x.shape) >= self.p
        self._mask = keep.astype(x.dtype) * x.dtype.type(1.0 / (1.0 - self.p))
        return x * self._mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._mask is None:
            return dout
        return dout * self._mask
