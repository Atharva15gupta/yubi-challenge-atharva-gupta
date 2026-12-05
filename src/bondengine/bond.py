"""Term sheet of a fixed-rate bond: bullet, zero-coupon or amortizing (sinking fund)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property

import numpy as np

from .calendars import WEEKEND_ONLY, BusinessDayConvention, HolidayCalendar
from .daycount import DayCount, icma_fraction, year_fraction
from .errors import InvalidTermSheet
from .schedule import CouponPeriod, build_schedule

MAX_COUPON = 1.0  # 100% p.a. - anything above is treated as a data error


@dataclass(frozen=True)
class FixedRateBond:
    """Static data.

    ``coupon_rate`` is a decimal (0.0726 == 7.26%). A zero-coupon bond is a bond
    with ``coupon_rate == 0``; ``frequency`` then only sets the yield
    compounding basis.

    ``amortization`` lists sinking-fund instalments as (coupon date, % of
    *original* face repaid at par). Coupons accrue on the notional outstanding
    during each period. The schedule arrays below are per 100 of original face;
    ``flows.build_flows`` rescales them so that prices and accrued interest are
    quoted **per 100 of currently outstanding face** (market convention, same
    as QuantLib / Bloomberg factor-adjusted pricing).
    """

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    frequency: int
    day_count: DayCount
    redemption: float = 100.0
    first_coupon_date: date | None = None
    eom: bool = False
    bdc: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: HolidayCalendar = field(default=WEEKEND_ONLY, compare=False)
    ex_coupon_days: int = 0
    settlement_days: int = 1
    last_regular_date: date | None = None
    amortization: tuple[tuple[date, float], ...] = ()

    def __post_init__(self) -> None:
        if not self.bond_id:
            raise InvalidTermSheet("bond_id is empty")
        if not (math.isfinite(self.coupon_rate) and 0.0 <= self.coupon_rate <= MAX_COUPON):
            raise InvalidTermSheet(f"{self.bond_id}: coupon_rate {self.coupon_rate} outside [0, {MAX_COUPON}]")
        if not (math.isfinite(self.redemption) and self.redemption > 0):
            raise InvalidTermSheet(f"{self.bond_id}: redemption must be > 0")
        if not (0 <= self.ex_coupon_days <= 31):
            raise InvalidTermSheet(f"{self.bond_id}: ex_coupon_days must be within [0, 31]")
        if not (0 <= self.settlement_days <= 5):
            raise InvalidTermSheet(f"{self.bond_id}: settlement_days must be within [0, 5]")
        # Building the schedule validates dates / frequency / stubs eagerly.
        _ = self.schedule
        self._validate_amortization()

    def _validate_amortization(self) -> None:
        if not self.amortization:
            return
        ends = {p.accrual_end for p in self.schedule[:-1]}
        seen: set[date] = set()
        total = 0.0
        for d, pct in self.amortization:
            if d not in ends:
                raise InvalidTermSheet(f"{self.bond_id}: amortization date {d} is not an intermediate coupon date")
            if d in seen:
                raise InvalidTermSheet(f"{self.bond_id}: duplicate amortization date {d}")
            if not (math.isfinite(pct) and pct > 0):
                raise InvalidTermSheet(f"{self.bond_id}: amortization amount must be > 0")
            seen.add(d)
            total += pct
        if total >= 100.0 - 1e-9:
            raise InvalidTermSheet(f"{self.bond_id}: amortization repays {total}% before maturity; must be < 100%")

    @cached_property
    def schedule(self) -> tuple[CouponPeriod, ...]:
        return build_schedule(
            self.issue_date,
            self.maturity_date,
            self.frequency,
            self.calendar,
            self.bdc,
            self.first_coupon_date,
            self.eom,
            self.last_regular_date,
        )

    def accrual_fraction(self, start: date, end: date, period: CouponPeriod) -> float:
        return year_fraction(self.day_count, start, end, period.notional, self.frequency)

    @cached_property
    def notionals(self) -> tuple[float, ...]:
        """Outstanding face during each period, per 100 of original face."""
        sinks = dict(self.amortization)
        out, n = [], 100.0
        for p in self.schedule:
            out.append(n)
            n -= sinks.get(p.accrual_end, 0.0)
        return tuple(out)

    @cached_property
    def coupon_amounts(self) -> tuple[float, ...]:
        """Coupon paid at the end of each period, per 100 of original face."""
        return tuple(
            self.coupon_rate * n * self.accrual_fraction(p.accrual_start, p.accrual_end, p)
            for p, n in zip(self.schedule, self.notionals, strict=True)
        )

    @cached_property
    def principal_amounts(self) -> tuple[float, ...]:
        """Principal paid at the end of each period, per 100 of original face (final includes redemption premium)."""
        sinks = dict(self.amortization)
        amts = [sinks.get(p.accrual_end, 0.0) for p in self.schedule]
        amts[-1] = self.notionals[-1] * self.redemption / 100.0
        return tuple(amts)

    @cached_property
    def leg(self) -> BondLeg:
        """Settlement-independent arrays, computed once per bond and reused by every quote."""
        f = self.frequency
        sched = self.schedule
        return BondLeg(
            end_ordinals=[p.accrual_end.toordinal() for p in sched],
            units=np.array([f * icma_fraction(p.accrual_start, p.accrual_end, p.notional, f) for p in sched]),
            coupons=np.array(self.coupon_amounts),
            principal=np.array(self.principal_amounts),
            notionals=np.array(self.notionals),
            pay_ordinals=np.array([p.payment_date.toordinal() for p in sched], dtype=np.int64),
        )


@dataclass(frozen=True, slots=True)
class BondLeg:
    end_ordinals: list[int]  # unadjusted accrual end dates (for bisection)
    units: np.ndarray  # length of each period in coupon periods (1.0 if regular)
    coupons: np.ndarray  # coupon per 100 original face
    principal: np.ndarray  # principal repaid per 100 original face
    notionals: np.ndarray  # outstanding face during each period, per 100 original
    pay_ordinals: np.ndarray  # adjusted payment dates
