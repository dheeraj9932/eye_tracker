"""One Euro filter — adaptive low-pass filter for cursor smoothing.

Reference: Casiez et al., CHI 2012, "1€ Filter: A Simple Speed-based
Low-pass Filter for Noisy Input in Interactive Systems".
"""

import math


class OneEuro:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev = None
        self._dx_prev = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x: float, dt: float) -> float:
        """Feed one new sample; returns smoothed value."""
        if self._x_prev is None:
            self._x_prev = x
            return x
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


class GazeSmoother:
    """One OneEuro filter per feature dimension."""

    def __init__(self, n: int, min_cutoff: float = 1.0, beta: float = 0.007):
        self._filters = [OneEuro(min_cutoff=min_cutoff, beta=beta) for _ in range(n)]
        self._t_prev = None

    def filter(self, features, timestamp_s: float):
        if self._t_prev is None:
            dt = 1.0 / 30.0  # nominal camera fps for the first frame
        else:
            dt = max(timestamp_s - self._t_prev, 1e-4)
        self._t_prev = timestamp_s
        return [f.filter(x, dt) for f, x in zip(self._filters, features)]
