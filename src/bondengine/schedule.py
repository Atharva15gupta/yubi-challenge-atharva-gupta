"""Coupon schedule generation.

Rules (market standard for bullet bonds):

* Dates are rolled **backward from maturity** in steps of ``12/frequency``
  months. Every date is computed directly from the maturity anchor
  (``maturity - k*step``) rather than iteratively, so day-of-month never drifts
  (31 Jan -> 30 Nov -> 30 Sep ... would be wrong).
* Any irregularity therefore lands at the **front**: a short first coupon by
  default, or a long first coupon when ``first_coupon_date`` skips grid dates.
* A **back stub** is requested with ``last_regular_date`` (the penultimate
  coupon date): the grid is then anchored there instead of at maturity, and
  the final period [last_regular, maturity] is short or long. Its ICMA
  notional periods roll *forward* from the anchor (ICMA Rule 251).
* Accrual uses **unadjusted** dates; payment dates are business-day adjusted.
* Each period carries its ICMA *notional* periods so ACT/ACT-ICMA accrual and
  the discounting exponent are exact for regular periods and stubs alike.
"""

from __future__ import annotations

import calendar as _calendar
from dataclasses import dataclass
from datetime import date
from itertools import pairwise

from .calendars import BusinessDayConvention, HolidayCalendar
from .errors import InvalidTermSheet

VALID_FREQUENCIES = (1, 2, 4, 12)


def is_month_end(d: date) -> bool:
    return d.day == _calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift by calendar months, clamping the day; ``eom`` pins to month end."""
    idx = d.year * 12 + (d.month - 1) + months
    y, m = divmod(idx, 12)
    m += 1
    last = _calendar.monthrange(y, m)[1]
    day = last if eom else min(d.day, last)
    return date(y, m, day)


@dataclass(frozen=True, slots=True)
class CouponPeriod:
    accrual_start: date
    accrual_end: date
    payment_date: date
    notional: tuple[tuple[date, date], ...]

    @property
    def is_stub(self) -> bool:
        return len(self.notional) != 1 or self.notional[0] != (self.accrual_start, self.accrual_end)


def build_schedule(
    issue: date,
    maturity: date,
    frequency: int,
    calendar: HolidayCalendar,
    bdc: BusinessDayConvention,
    first_coupon: date | None = None,
    eom: bool = False,
    last_regular: date | None = None,
) -> tuple[CouponPeriod, ...]:
    if frequency not in VALID_FREQUENCIES:
        raise InvalidTermSheet(f"frequency must be one of {VALID_FREQUENCIES}, got {frequency}")
    if maturity <= issue:
        raise InvalidTermSheet(f"maturity {maturity} must be after issue {issue}")
    if first_coupon is not None and not (issue < first_coupon <= maturity):
        raise InvalidTermSheet(f"first_coupon_date {first_coupon} must lie in (issue, maturity]")
    if last_regular is not None and not (issue < last_regular < maturity):
        raise InvalidTermSheet(f"last_regular_date {last_regular} must lie in (issue, maturity)")
    if first_coupon is not None and last_regular is not None and first_coupon > last_regular:
        raise InvalidTermSheet("first_coupon_date must not be after last_regular_date")

    step = 12 // frequency
    anchor = last_regular if last_regular is not None else maturity
    anchor_eom = eom and is_month_end(anchor)

    # Grid descending from the anchor until we reach a date <= issue.
    grid = [anchor]
    k = 1
    while grid[-1] > issue:
        grid.append(add_months(anchor, -k * step, anchor_eom))
        k += 1
    grid.reverse()  # ascending: grid[0] <= issue < grid[1] ... grid[-1] == anchor

    coupon_dates = grid[1:]
    if first_coupon is not None:
        if first_coupon not in coupon_dates:
            raise InvalidTermSheet(
                f"first_coupon_date {first_coupon} is not on the coupon grid rolled back from {anchor}"
            )
        coupon_dates = [d for d in coupon_dates if d >= first_coupon]

    periods: list[CouponPeriod] = []
    prev = issue
    for i, end in enumerate(coupon_dates):
        if i == 0:
            pts = [g for g in grid if g <= end]  # starts at grid[0] <= issue
            notional = tuple(pairwise(pts))
        else:
            notional = ((prev, end),)
        periods.append(
            CouponPeriod(
                accrual_start=prev,
                accrual_end=end,
                payment_date=calendar.adjust(end, bdc),
                notional=notional,
            )
        )
        prev = end

    if last_regular is not None:  # back stub: notional periods roll forward from the anchor
        pts = [anchor]
        j = 1
        while pts[-1] < maturity:
            pts.append(add_months(anchor, j * step, anchor_eom))
            j += 1
        periods.append(
            CouponPeriod(
                accrual_start=anchor,
                accrual_end=maturity,
                payment_date=calendar.adjust(maturity, bdc),
                notional=tuple(pairwise(pts)),
            )
        )
    return tuple(periods)
