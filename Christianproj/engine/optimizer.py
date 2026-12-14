import numpy as np

class SGD:
    def __init__(self, parameters, lr: float=0.01, momentum: float=0.0):
        # materialize the generator into a list so we can iterate every epoch
        self.params = list(parameters)
        self.lr = np.float32(lr)
        self.momentum = np.float32(momentum)
        self.velocities = [np.zeros_like(param) for param, _ in self.params]

    def step(self) -> None:
        # apply one gradient descent update in place
        for i, (param, grad) in enumerate(self.params):
            if self.momentum > 0.0:
                self.velocities[i][...] = self.momentum * self.velocities[i] + grad
                param -= self.lr * self.velocities[i]
            else:
                param -= self.lr * grad

    def zero_grad(self) -> None:
        # reset all gradient buffers to zero before the next batch
        for _, grad in self.params:
            grad.fill(0.0)


class Adam:
    """Adam optimizer preserving parameter/gradient pairs from Sequential.parameters()."""

    def __init__(
        self,
        parameters,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        self.params = list(parameters)
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.m = [np.zeros_like(p) for p, _ in self.params]
        self.v = [np.zeros_like(p) for p, _ in self.params]
        self.t = 0

    def step(self) -> None:
        self.t += 1
        b1_corr = 1.0 - (self.beta1 ** self.t)
        b2_corr = 1.0 - (self.beta2 ** self.t)
        for i, (param, grad) in enumerate(self.params):
            self.m[i][...] = self.beta1 * self.m[i] + (1.0 - self.beta1) * grad
            self.v[i][...] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (grad * grad)
            m_hat = self.m[i] / b1_corr
            v_hat = self.v[i] / b2_corr
            param -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps)).astype(param.dtype, copy=False)

    def zero_grad(self) -> None:
        for _, grad in self.params:
            grad.fill(0.0)


