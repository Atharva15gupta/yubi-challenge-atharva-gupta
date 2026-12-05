"""Zero-coupon discount curve (continuously compounded, ACT/365F time)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .errors import InvalidMarketData


class ZeroCurve:
    """Linear interpolation on zero rates, flat extrapolation at both ends.

    Linear-on-zero-rate keeps discount factors strictly positive and is
    stable under the out-of-sample bumps used in risk; flat extrapolation
    avoids exploding forwards beyond the last pillar.
    """

    __slots__ = ("tenors", "rates")

    def __init__(self, tenors: Sequence[float], rates: Sequence[float]):
        t = np.asarray(tenors, dtype=np.float64)
        r = np.asarray(rates, dtype=np.float64)
        if t.ndim != 1 or t.size == 0 or t.size != r.size:
            raise InvalidMarketData("curve needs >=1 (tenor, rate) pair of equal length")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(r))):
            raise InvalidMarketData("curve contains non-finite values")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise InvalidMarketData("curve tenors must be positive and strictly increasing")
        if np.any(r <= -0.5) or np.any(r >= 1.0):
            raise InvalidMarketData("curve zero rates outside (-50%, 100%)")
        self.tenors = t
        self.rates = r

    @classmethod
    def flat(cls, rate: float) -> "ZeroCurve":
        return cls([1.0], [rate])

    def zero_rate(self, t):
        return np.interp(t, self.tenors, self.rates)

    def discount(self, t):
        return np.exp(-self.zero_rate(t) * np.asarray(t, dtype=np.float64))

    def zero_rate_scalar(self, t: float) -> float:
        return float(np.interp(t, self.tenors, self.rates))

    def discount_scalar(self, t: float) -> float:
        return math.exp(-self.zero_rate_scalar(t) * t)
