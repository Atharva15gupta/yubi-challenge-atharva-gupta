"""Settlement-date view of a bond: accrued interest + remaining cash flows.

``FlowSet`` is the single hand-off point between term-sheet logic (dates,
conventions) and the numeric pricers (scalar reference and vectorised batch).
Both pricers consume the *same* FlowSet, so any difference between them is a
pure numerical bug - which the parity tests check for.

Discounting exponent (street / ICMA convention)
------------------------------------------------
Cash flow j is discounted by ``(1 + y/f) ** -t_j`` with ``t_j`` measured in
coupon periods::

    t_j = f * ICMA(settle, end_k)  +  sum_{i=k+1..j} f * ICMA(start_i, end_i)

The first term is DSC/E (fraction of the current period still to run); every
regular later period contributes exactly 1; stubs contribute their ICMA length.
This is independent of the accrual day count, matching how ICMA, FIMMDA and
US street convention quote yields.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from .bond import FixedRateBond
from .daycount import icma_fraction
from .errors import PricingError


@dataclass(frozen=True, slots=True)
class FlowSet:
    bond_id: str
    settlement: date
    frequency: int
    accrued: float  # per 100 face; negative when settling inside the ex-coupon window
    amounts: np.ndarray  # per 100 face, strictly future cash flows
    t_periods: np.ndarray  # discount exponent in coupon periods
    t_years: np.ndarray  # ACT/365F time from settlement to payment date (curve pricing)
    pay_ordinals: np.ndarray  # adjusted payment dates (proleptic ordinals)
    ex_coupon: bool
    factor: float = 1.0  # outstanding / original face for the buyer (amortizing bonds)

    @property
    def n(self) -> int:
        return int(self.amounts.shape[0])

    @property
    def pay_dates(self) -> tuple[date, ...]:
        return tuple(date.fromordinal(int(o)) for o in self.pay_ordinals)


def build_flows(bond: FixedRateBond, settle: date) -> FlowSet:
    """O(log n) period lookup + array slicing over the bond's cached leg."""
    if settle < bond.issue_date:
        raise PricingError(f"{bond.bond_id}: settlement {settle} before issue {bond.issue_date}")
    if settle >= bond.maturity_date:
        raise PricingError(f"{bond.bond_id}: settlement {settle} on/after maturity {bond.maturity_date}")

    leg = bond.leg
    f = bond.frequency
    s_ord = settle.toordinal()
    k = bisect_right(leg.end_ordinals, s_ord)  # first period whose accrual_end > settle
    cur = bond.schedule[k]

    ex = bond.ex_coupon_days > 0 and settle >= cur.accrual_end - timedelta(days=bond.ex_coupon_days)
    if ex:
        # Buyer does not receive coupon k; buyer is compensated for the days
        # until the coupon date -> negative accrued.
        accrued = -100.0 * bond.coupon_rate * bond.accrual_fraction(settle, cur.accrual_end, cur)
    else:
        accrued = 100.0 * bond.coupon_rate * bond.accrual_fraction(cur.accrual_start, settle, cur)

    first = f * icma_fraction(settle, cur.accrual_end, cur.notional, f)
    # Sequential cumulative sum: t_j = first + u_{k+1} + ... + u_j
    t = np.cumsum(np.concatenate(([first], leg.units[k + 1 :])))
    last = len(leg.coupons) - 1
    amts = leg.coupons[k:] + leg.principal[k:]
    outstanding = leg.notionals[k]
    if ex:
        # Coupon k (and any sinking instalment on that date) goes to the record-date
        # holder. The final redemption is still paid to the buyer.
        amts[0] = leg.principal[k] if k == last else 0.0
        if k < last:
            outstanding = leg.notionals[k + 1]
    # Express everything per 100 of the face the buyer actually holds.
    if outstanding != 100.0:
        amts = amts * (100.0 / outstanding)
    pays = leg.pay_ordinals[k:]
    keep = amts != 0.0  # zero-coupon intermediate dates carry no flow
    if not keep.all():
        amts, t, pays = amts[keep], t[keep], pays[keep]

    return FlowSet(
        bond_id=bond.bond_id,
        settlement=settle,
        frequency=f,
        accrued=accrued,
        amounts=amts,
        t_periods=t,
        t_years=(pays - s_ord) / 365.0,
        pay_ordinals=pays,
        ex_coupon=ex,
        factor=float(outstanding) / 100.0,
    )
