"""Scalar reference pricer.

Deliberately written as plain Python loops over a ``FlowSet``: it is the
*readable* specification of the maths. The vectorised ``batch`` module must
agree with it to 1e-9 (enforced by tests/test_parity.py).

Price/yield relation (per 100 face, dirty)::

    P(y) = sum_j CF_j * (1 + y/f) ** -t_j

Risk (analytic, from the same expression)::

    dP/dy        = -sum_j (t_j / f) * CF_j * (1 + y/f) ** -(t_j + 1)
    Macaulay D   =  sum_j (t_j / f) * PV_j / P                    (years)
    Modified D   =  -dP/dy / P = Macaulay D / (1 + y/f)
    Convexity    =  sum_j t_j (t_j + 1) CF_j (1 + y/f) ** -(t_j + 2) / (f^2 P)
    DV01         =  Modified D * P * 1e-4                          (per 100 face)
    Yield elast. =  (dP/P) / (dy/y) = -Modified D * y
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from .curve import ZeroCurve
from .errors import PricingError
from .flows import FlowSet

# Admissible solution ranges. Beyond +100% YTM a bond is distressed and is
# valued on expected recovery, not on yield; a quote implying such a yield is
# almost always a fat-finger (e.g. a 0.0001 price), so we reject rather than
# publish a 270% "yield". -20% comfortably covers real negative-yield markets.
YIELD_LO, YIELD_HI = -0.20, 1.00
ZSPREAD_LO, ZSPREAD_HI = -0.20, 1.00
PRICE_TOL = 1e-10  # absolute, per 100 face
MAX_ITER = 200


@dataclass(frozen=True, slots=True)
class RiskMetrics:
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    yield_elasticity: float


# --------------------------------------------------------------------- yields
def dirty_from_yield(fs: FlowSet, y: float) -> float:
    base = 1.0 + y / fs.frequency
    if base <= 0.0:
        raise PricingError(f"yield {y} makes the discount base non-positive")
    return math.fsum(a * base ** (-t) for a, t in zip(fs.amounts.tolist(), fs.t_periods.tolist(), strict=True))


def ddirty_dyield(fs: FlowSet, y: float) -> float:
    f = fs.frequency
    base = 1.0 + y / f
    return -math.fsum(
        (t / f) * a * base ** (-t - 1.0) for a, t in zip(fs.amounts.tolist(), fs.t_periods.tolist(), strict=True)
    )


def clean_from_yield(fs: FlowSet, y: float) -> float:
    return dirty_from_yield(fs, y) - fs.accrued


def yield_from_dirty(fs: FlowSet, dirty: float) -> float:
    return _solve_decreasing(
        lambda y: dirty_from_yield(fs, y), lambda y: ddirty_dyield(fs, y), dirty, YIELD_LO, YIELD_HI, "yield"
    )


def yield_from_clean(fs: FlowSet, clean: float) -> float:
    return yield_from_dirty(fs, clean + fs.accrued)


def risk_from_yield(fs: FlowSet, y: float) -> RiskMetrics:
    f = fs.frequency
    base = 1.0 + y / f
    amts, ts = fs.amounts.tolist(), fs.t_periods.tolist()
    pv = [a * base ** (-t) for a, t in zip(amts, ts, strict=True)]
    p = math.fsum(pv)
    mac = math.fsum((t / f) * v for t, v in zip(ts, pv, strict=True)) / p
    mod = mac / base
    conv = math.fsum(t * (t + 1.0) * v for t, v in zip(ts, pv, strict=True)) / (base * base * f * f * p)
    return RiskMetrics(mac, mod, conv, mod * p * 1e-4, -mod * y)


# --------------------------------------------------------------------- curve
def dirty_from_curve(fs: FlowSet, curve: ZeroCurve, z: float = 0.0) -> float:
    return math.fsum(
        a * math.exp(-(curve.zero_rate_scalar(t) + z) * t)
        for a, t in zip(fs.amounts.tolist(), fs.t_years.tolist(), strict=True)
    )


def _ddirty_dz(fs: FlowSet, curve: ZeroCurve, z: float) -> float:
    return -math.fsum(
        t * a * math.exp(-(curve.zero_rate_scalar(t) + z) * t)
        for a, t in zip(fs.amounts.tolist(), fs.t_years.tolist(), strict=True)
    )


def zspread_from_dirty(fs: FlowSet, curve: ZeroCurve, dirty: float) -> float:
    return _solve_decreasing(
        lambda z: dirty_from_curve(fs, curve, z),
        lambda z: _ddirty_dz(fs, curve, z),
        dirty,
        ZSPREAD_LO,
        ZSPREAD_HI,
        "z-spread",
    )


# --------------------------------------------------------------------- solver
def _solve_decreasing(
    fn: Callable[[float], float],
    dfn: Callable[[float], float],
    target: float,
    lo: float,
    hi: float,
    what: str,
) -> float:
    """Root of fn(x) = target for strictly decreasing fn on [lo, hi].

    Safeguarded Newton on **log price**: g(x) = ln P(x) - ln target, so the
    step is (ln P - ln target) * P / P'. Bond prices are sums of exponentials
    in the yield; in log space a zero-coupon bond is exactly linear (1 step)
    and deep-discount / long bonds converge in a handful of steps, where plain
    Newton on P crawls (observed: 19 iterations on 40y zeros at 50% yield).

    A Newton step is accepted only if it stays strictly inside the current
    bracket, otherwise we bisect. The bracket shrinks every iteration, so
    convergence is guaranteed and the result is deterministic.
    """
    if not math.isfinite(target) or target <= 0.0:
        raise PricingError(f"target price must be positive and finite, got {target}")
    p_lo, p_hi = fn(lo), fn(hi)
    if not (p_hi <= target <= p_lo):
        raise PricingError(f"price {target:.6f} implies {what} outside [{lo:.0%}, {hi:.0%}]")
    x = 0.5 * (lo + hi) if not (lo < 0.05 < hi) else 0.05
    for _ in range(MAX_ITER):
        err = fn(x) - target
        if abs(err) <= PRICE_TOL:
            return x
        if err > 0.0:  # price too high -> x too low
            lo = x
        else:
            hi = x
        d = dfn(x)
        p = err + target
        nx = x - (math.log(p) - math.log(target)) * p / d if (d < 0.0 and p > 0.0) else lo - 1.0
        x = nx if lo < nx < hi else 0.5 * (lo + hi)
        if hi - lo < 1e-15:
            return x
    raise PricingError(f"{what} solver did not converge")  # pragma: no cover
