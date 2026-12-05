"""Term sheet of a fixed-rate (or zero-coupon) bullet bond."""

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
    """Static data. All amounts are per 100 of face value.

    ``coupon_rate`` is a decimal (0.0726 == 7.26%). A zero-coupon bond is a bond
    with ``coupon_rate == 0``; ``frequency`` then only sets the yield
    compounding basis.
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
        # Building the schedule validates dates / frequency / first coupon eagerly.
        _ = self.schedule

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
        )

    def accrual_fraction(self, start: date, end: date, period: CouponPeriod) -> float:
        return year_fraction(self.day_count, start, end, period.notional, self.frequency)

    @cached_property
    def coupon_amounts(self) -> tuple[float, ...]:
        """Coupon paid at the end of each period, per 100 face."""
        return tuple(
            100.0 * self.coupon_rate * self.accrual_fraction(p.accrual_start, p.accrual_end, p)
            for p in self.schedule
        )

    @cached_property
    def leg(self) -> "BondLeg":
        """Settlement-independent arrays, computed once per bond and reused by every quote."""
        f = self.frequency
        sched = self.schedule
        return BondLeg(
            end_ordinals=[p.accrual_end.toordinal() for p in sched],
            units=np.array([f * icma_fraction(p.accrual_start, p.accrual_end, p.notional, f) for p in sched]),
            coupons=np.array(self.coupon_amounts),
            pay_ordinals=np.array([p.payment_date.toordinal() for p in sched], dtype=np.int64),
        )


@dataclass(frozen=True, slots=True)
class BondLeg:
    end_ordinals: list[int]  # unadjusted accrual end dates (for bisection)
    units: np.ndarray  # length of each period in coupon periods (1.0 if regular)
    coupons: np.ndarray  # coupon per 100 face
    pay_ordinals: np.ndarray  # adjusted payment dates
