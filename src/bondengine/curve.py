"""Zero-coupon discount curve (continuously compounded, ACT/365F time) and bootstrapping.

The curve can be supplied directly as zero rates, or **bootstrapped from market
quotes**: a par-yield curve (``bootstrap_par_curve``) or traded bond prices
(``bootstrap`` with each bond's cash flows), so every input instrument reprices
exactly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .errors import InvalidMarketData


class ZeroCurve:
    """Linear interpolation on zero rates, flat extrapolation at both ends.

    Linear-on-zero-rate keeps discount factors strictly positive and is
    stable under the out-of-sample bumps used in risk; flat extrapolation
    avoids exploding forwards beyond the last pillar.
    """

    __slots__ = ("rates", "tenors")

    def __init__(self, tenors: Sequence[float], rates: Sequence[float]):
        t = np.asarray(tenors, dtype=np.float64)
        r = np.asarray(rates, dtype=np.float64)
        if t.ndim != 1 or t.size == 0 or t.size != r.size:
            raise InvalidMarketData("curve needs >=1 (tenor, rate) pair of equal length")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(r))):
            raise InvalidMarketData("curve contains non-finite values")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise InvalidMarketData("curve tenors must be positive and strictly increasing")
        if np.any(r <= -0.5) or np.any(r > 1.0):
            raise InvalidMarketData("curve zero rates outside (-50%, 100%]")
        self.tenors = t
        self.rates = r

    @classmethod
    def flat(cls, rate: float) -> ZeroCurve:
        return cls([1.0], [rate])

    def zero_rate(self, t):
        return np.interp(t, self.tenors, self.rates)

    def discount(self, t):
        return np.exp(-self.zero_rate(t) * np.asarray(t, dtype=np.float64))

    def zero_rate_scalar(self, t: float) -> float:
        return float(np.interp(t, self.tenors, self.rates))

    def discount_scalar(self, t: float) -> float:
        return math.exp(-self.zero_rate_scalar(t) * t)


# --------------------------------------------------------------------------- bootstrapping
BOOT_LO, BOOT_HI = -0.20, 1.00
_BOOT_TOL = 1e-12


def bootstrap(instruments: Sequence[tuple[np.ndarray, np.ndarray, float]]) -> ZeroCurve:
    """Sequential bootstrap: each instrument pins the zero rate at its final payment time.

    ``instruments`` are ``(times_years, cash_flows, dirty_price)`` triples. They are
    processed in order of maturity; for each, the new pillar rate is solved (by
    bisection - the PV is strictly decreasing in it) so the instrument reprices
    *exactly* with the curve built so far. Flows before the new pillar are
    discounted with already-fixed pillars (plus the linear segment to the new
    one), so earlier instruments are never disturbed.
    """
    if not instruments:
        raise InvalidMarketData("bootstrap needs at least one instrument")
    items = sorted(instruments, key=lambda x: float(np.max(x[0])))
    tenors: list[float] = []
    rates: list[float] = []
    for times, flows, price in items:
        t = np.asarray(times, dtype=np.float64)
        cf = np.asarray(flows, dtype=np.float64)
        if t.size == 0 or t.size != cf.size or np.any(t <= 0) or not math.isfinite(price) or price <= 0:
            raise InvalidMarketData("bootstrap instrument needs positive times, matching flows and a positive price")
        mat = float(t.max())
        if tenors and mat <= tenors[-1] + 1e-12:
            raise InvalidMarketData(f"two bootstrap instruments mature at {mat:.6f}y; maturities must be distinct")

        def pv(r: float, t=t, cf=cf, mat=mat) -> float:
            return float(np.sum(cf * ZeroCurve([*tenors, mat], [*rates, r]).discount(t)))

        lo, hi = BOOT_LO, BOOT_HI
        if not (pv(hi) <= price <= pv(lo)):
            raise InvalidMarketData(
                f"instrument maturing at {mat:.4f}y: price {price} implies a zero rate outside [-20%, 100%]"
            )
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            err = pv(mid) - price
            if abs(err) <= _BOOT_TOL or hi - lo < 1e-16:
                break
            if err > 0:
                lo = mid
            else:
                hi = mid
        tenors.append(mat)
        rates.append(mid)
    return ZeroCurve(tenors, rates)


def par_instrument(tenor: float, par_yield: float, frequency: int = 2) -> tuple[np.ndarray, np.ndarray, float]:
    """A par instrument priced at 100.

    Tenors up to one coupon period are money-market (simple interest, single
    payment); longer tenors are par bonds with ``tenor * frequency`` coupons,
    which must be a whole number (e.g. G-Sec par curve: 0.25, 0.5, 1, 2, 5, 10, 30y).
    """
    if not (math.isfinite(tenor) and tenor > 0 and math.isfinite(par_yield)):
        raise InvalidMarketData("par instrument needs a positive tenor and finite yield")
    if tenor <= 1.0 / frequency + 1e-12:
        return np.array([tenor]), np.array([100.0 * (1.0 + par_yield * tenor)]), 100.0
    n = tenor * frequency
    if abs(n - round(n)) > 1e-9:
        raise InvalidMarketData(f"par tenor {tenor}y is not a whole number of {frequency}x-yearly coupons")
    n_cpn = round(n)
    times = np.arange(1, n_cpn + 1, dtype=np.float64) / frequency
    flows = np.full(n_cpn, 100.0 * par_yield / frequency)
    flows[-1] += 100.0
    return times, flows, 100.0


def bootstrap_par_curve(tenors: Sequence[float], par_yields: Sequence[float], frequency: int = 2) -> ZeroCurve:
    """Zero curve from a par-yield curve (e.g. FBIL/CCIL G-Sec par yields, semi-annual)."""
    if len(tenors) != len(par_yields):
        raise InvalidMarketData("tenors and par yields must have equal length")
    return bootstrap([par_instrument(t, y, frequency) for t, y in zip(tenors, par_yields, strict=True)])
