"""Size-aware quoting and the price elasticity of demand.

Corporate bonds are illiquid: the price you can actually trade at depends on
*how much* you trade. We model the yield concession with the empirically
robust square-root market-impact law::

    impact_bps(Q) = s0 + eta * sigma_y * sqrt(Q / ADV)

    s0       base half-spread in bps of yield (dealer's quote at zero size)
    sigma_y  daily yield volatility in bps
    ADV      average daily traded face value
    eta      impact coefficient (O(1); calibrated per desk)

    bid_yield = mid_yield + impact     (selling Q: the market demands a concession)
    ask_yield = mid_yield - impact     (buying Q: you pay up)

Prices are obtained by *exact* repricing at the shifted yield (not a
duration/convexity approximation), so the quotes stay correct for large moves.
Shifted yields are clipped to the admissible range [-50%, 500%]: for paper a
few days from maturity a modest price concession is thousands of bps of
yield, and an unclipped ask yield would fall below -100% (undefined price).

Price elasticity of demand
--------------------------
The bid side, P_bid(Q), is the inverse demand curve the market presents to a
seller: to place a larger block the price must fall. Its elasticity::

    eps(Q) = (dQ/Q) / (dP/P) = P_bid / (Q * dP_bid/dQ)          (< 0)

    dP_bid/dQ = (dP/dy)|y_bid * eta * sigma_y * 1e-4 / (2 sqrt(Q * ADV))

|eps| is large for liquid, short bonds and shrinks with duration, volatility
and block size - which is the economic behaviour a dealer expects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .batch import FlowMatrix
from .errors import InvalidMarketData, PricingError
from .flows import FlowSet
from .pricing import YIELD_HI, YIELD_LO, ddirty_dyield, dirty_from_yield, yield_from_dirty


@dataclass(frozen=True, slots=True)
class LiquidityParams:
    base_half_spread_bps: float
    yield_vol_bps: float
    adv: float
    impact_coeff: float = 1.0

    def __post_init__(self) -> None:
        for name in ("base_half_spread_bps", "yield_vol_bps", "impact_coeff"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0):
                raise InvalidMarketData(f"{name} must be finite and >= 0, got {v}")
        if not (math.isfinite(self.adv) and self.adv > 0):
            raise InvalidMarketData(f"adv must be finite and > 0, got {self.adv}")


def impact_bps(params: LiquidityParams, size) -> np.ndarray | float:
    size_arr = np.asarray(size, dtype=np.float64)
    if np.any(size_arr < 0) or not np.all(np.isfinite(size_arr)):
        raise InvalidMarketData("trade size must be finite and >= 0")
    out = params.base_half_spread_bps + params.impact_coeff * params.yield_vol_bps * np.sqrt(size_arr / params.adv)
    return float(out) if np.ndim(out) == 0 else out


@dataclass(frozen=True, slots=True)
class SizedQuote:
    size: float
    impact_bps: float
    bid_yield: float
    ask_yield: float
    bid_dirty: float
    ask_dirty: float
    demand_elasticity: float  # NaN for size == 0


def sized_quote(fs: FlowSet, mid_yield: float, params: LiquidityParams, size: float) -> SizedQuote:
    imp = float(impact_bps(params, size))
    dy = imp * 1e-4
    by, ay = min(mid_yield + dy, YIELD_HI), max(mid_yield - dy, YIELD_LO)
    bid, ask = dirty_from_yield(fs, by), dirty_from_yield(fs, ay)
    if size > 0:
        dimpact_dq = params.impact_coeff * params.yield_vol_bps * 1e-4 / (2.0 * math.sqrt(size * params.adv))
        dp_dq = ddirty_dyield(fs, by) * dimpact_dq
        eps = bid / (size * dp_dq) if dp_dq != 0 else float("-inf")
    else:
        eps = float("nan")
    return SizedQuote(size, imp, by, ay, bid, ask, eps)


def max_size_for_concession(fs: FlowSet, mid_yield: float, params: LiquidityParams, max_concession: float) -> float:
    """Largest face amount sellable with a dirty-price drop <= ``max_concession`` (per 100).

    Inverts the impact model: find the yield at the concession price, then
    solve the square-root law for Q. Returns 0 if even the base spread costs
    more than the allowed concession.
    """
    if not (math.isfinite(max_concession) and max_concession >= 0):
        raise InvalidMarketData("max_concession must be finite and >= 0")
    mid = dirty_from_yield(fs, mid_yield)
    floor_price = mid - max_concession
    if floor_price <= 0:
        raise PricingError("concession exceeds the bond's price")
    if floor_price < dirty_from_yield(fs, YIELD_HI):
        return float("inf")  # bid yield is capped at YIELD_HI, so no size can breach the floor
    y_floor = yield_from_dirty(fs, floor_price)
    allowed_bps = (y_floor - mid_yield) * 1e4 - params.base_half_spread_bps
    if allowed_bps <= 0:
        return 0.0
    k = params.impact_coeff * params.yield_vol_bps
    if k == 0:
        return float("inf")
    return params.adv * (allowed_bps / k) ** 2


# ------------------------------------------------------------- batch variant
def batch_sized_quotes(
    fm: FlowMatrix,
    mid_yield: np.ndarray,
    base_bps: np.ndarray,
    vol_bps: np.ndarray,
    adv: np.ndarray,
    size: np.ndarray,
    eta: float = 1.0,
) -> dict[str, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        imp = base_bps + eta * vol_bps * np.sqrt(size / adv)
        dy = imp * 1e-4
        by, ay = np.minimum(mid_yield + dy, YIELD_HI), np.maximum(mid_yield - dy, YIELD_LO)
        bid, dpdy = fm._dirty_and_deriv(by)
        ask = fm.dirty_from_yield(ay)
        dimp = eta * vol_bps * 1e-4 / (2.0 * np.sqrt(size * adv))
        eps = np.where(size > 0, bid / (size * dpdy * dimp), np.nan)
    return {
        "impact_bps": imp,
        "bid_yield": by,
        "ask_yield": ay,
        "bid_dirty": bid,
        "ask_dirty": ask,
        "demand_elasticity": eps,
    }
