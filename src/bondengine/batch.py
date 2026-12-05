"""Vectorised batch pricer (the throughput path).

Layout: ragged / CSR
--------------------
N settlement views are stored as flat arrays of all remaining cash flows plus
a row-pointer array (Compressed Sparse Row). A padded (N x M) matrix was the
first design, but bond universes are heavily skewed - a 40y monthly payer has
~480 flows while the median bond has ~15 - so padding wasted >90% of the
FLOPs. CSR makes every kernel O(total cash flows).

Kernel trick: ``(1 + y/f) ** -t == exp(-t * log1p(y/f))``; the log is taken
once per *row*, leaving a single ``exp`` per cash flow.

All solvers run Newton on the whole vector at once with a per-row bisection
safeguard, so each row converges exactly as the scalar reference would.
Rows whose target is outside the admissible bracket come back as NaN with
``ok == False`` (never silently clamped).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .curve import ZeroCurve
from .flows import FlowSet
from .pricing import MAX_ITER, PRICE_TOL, YIELD_HI, YIELD_LO, ZSPREAD_HI, ZSPREAD_LO


@dataclass(frozen=True)
class BatchRisk:
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray
    yield_elasticity: np.ndarray


class FlowMatrix:
    __slots__ = ("accrued", "amounts", "freq", "max_flows", "n", "nnz", "row", "starts", "t_periods", "t_years")

    def __init__(self, flowsets: Sequence[FlowSet]):
        self.n = len(flowsets)
        counts = np.fromiter((fs.n for fs in flowsets), dtype=np.int64, count=self.n)
        if self.n and counts.min() < 1:
            raise ValueError("every FlowSet must contain at least one cash flow")
        self.starts = np.zeros(self.n, dtype=np.int64)
        if self.n:
            np.cumsum(counts[:-1], out=self.starts[1:])
        self.nnz = int(counts.sum())
        self.max_flows = int(counts.max()) if self.n else 0
        self.row = np.repeat(np.arange(self.n), counts)
        if self.n:
            self.amounts = np.concatenate([fs.amounts for fs in flowsets])
            self.t_periods = np.concatenate([fs.t_periods for fs in flowsets])
            self.t_years = np.concatenate([fs.t_years for fs in flowsets])
        else:
            self.amounts = self.t_periods = self.t_years = np.zeros(0)
        self.freq = np.fromiter((fs.frequency for fs in flowsets), dtype=np.float64, count=self.n)
        self.accrued = np.fromiter((fs.accrued for fs in flowsets), dtype=np.float64, count=self.n)

    def _rowsum(self, v: np.ndarray) -> np.ndarray:
        return np.add.reduceat(v, self.starts) if self.n else np.zeros(0)

    def _vec(self, x) -> np.ndarray:
        return np.broadcast_to(np.asarray(x, dtype=np.float64), (self.n,))

    # ----------------------------------------------------------- yield based
    def _pv(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(invalid="ignore", divide="ignore"):
            lb = np.log1p(y / self.freq)  # NaN when 1 + y/f <= 0
        return self.amounts * np.exp(-self.t_periods * lb[self.row]), lb

    def dirty_from_yield(self, y) -> np.ndarray:
        pv, _ = self._pv(self._vec(y))
        return self._rowsum(pv)

    def _dirty_and_deriv(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pv, lb = self._pv(y)
        p = self._rowsum(pv)
        d = -self._rowsum(self.t_periods * pv) / (self.freq * np.exp(lb))
        return p, d

    def clean_from_yield(self, y) -> np.ndarray:
        return self.dirty_from_yield(y) - self.accrued

    def yield_from_dirty(self, dirty) -> tuple[np.ndarray, np.ndarray]:
        return _vsolve(self._dirty_and_deriv, np.asarray(dirty, dtype=np.float64), YIELD_LO, YIELD_HI)

    def yield_from_clean(self, clean) -> tuple[np.ndarray, np.ndarray]:
        return self.yield_from_dirty(np.asarray(clean, dtype=np.float64) + self.accrued)

    def risk_from_yield(self, y) -> BatchRisk:
        y = self._vec(y)
        f = self.freq
        pv, lb = self._pv(y)
        base = np.exp(lb)
        p = self._rowsum(pv)
        mac = self._rowsum(self.t_periods * pv) / (f * p)
        mod = mac / base
        conv = self._rowsum(self.t_periods * (self.t_periods + 1.0) * pv) / (base * base * f * f * p)
        return BatchRisk(mac, mod, conv, mod * p * 1e-4, -mod * y)

    # ----------------------------------------------------------- curve based
    def dirty_from_curve(self, curve: ZeroCurve, z=0.0) -> np.ndarray:
        z = self._vec(z)
        r = curve.zero_rate(self.t_years)
        return self._rowsum(self.amounts * np.exp(-(r + z[self.row]) * self.t_years))

    def zspread_from_dirty(self, curve: ZeroCurve, dirty) -> tuple[np.ndarray, np.ndarray]:
        df0 = self.amounts * curve.discount(self.t_years)  # z-independent part, computed once

        def fn(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            pv = df0 * np.exp(-z[self.row] * self.t_years)
            return self._rowsum(pv), -self._rowsum(self.t_years * pv)

        return _vsolve(fn, np.asarray(dirty, dtype=np.float64), ZSPREAD_LO, ZSPREAD_HI)


def _vsolve(
    fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    target: np.ndarray,
    lo_bound: float,
    hi_bound: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised safeguarded Newton (in log-price space) for strictly decreasing price functions."""
    n = target.shape[0]
    lo = np.full(n, lo_bound)
    hi = np.full(n, hi_bound)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        p_lo, _ = fn(lo)
        p_hi, _ = fn(hi)
        ok = np.isfinite(target) & (target > 0) & (p_hi <= target) & (target <= p_lo)
        x = np.full(n, 0.05)
        done = ~ok
        for _ in range(MAX_ITER):
            if done.all():
                break
            p, d = fn(x)
            err = p - target
            done = done | (np.abs(err) <= PRICE_TOL)
            active = ~done
            lo = np.where(active & (err > 0), x, lo)
            hi = np.where(active & (err <= 0), x, hi)
            nx = x - (np.log(p) - np.log(target)) * p / d  # Newton on log P (see pricing._solve_decreasing)
            good = (d < 0) & (nx > lo) & (nx < hi)
            x = np.where(active, np.where(good, nx, 0.5 * (lo + hi)), x)
            done = done | (hi - lo < 1e-15)
    return np.where(ok, x, np.nan), ok
