"""Day-count conventions.

All functions are pure and operate on ``datetime.date`` (no time-of-day, no
time zones) so results are fully deterministic.

Conventions implemented (ISDA 2006 Definitions section 4.16 / ICMA Rule 251):

* ``30/360``        - Bond Basis (ISDA 4.16(f)). Indian G-Secs, US corporates.
* ``30E/360``       - Eurobond Basis (ISDA 4.16(g)).
* ``ACT/360``       - money-market basis (T-bills, CP, CDs).
* ``ACT/365F``      - Actual/365 Fixed. Common for Indian corporate bonds.
* ``ACT/ACT-ISDA``  - splits the period at calendar-year boundaries.
* ``ACT/ACT-ICMA``  - ICMA Rule 251; needs the *notional* (reference) coupon
                      periods so short and long stubs are handled exactly.
"""

from __future__ import annotations

import calendar as _calendar
from collections.abc import Sequence
from datetime import date
from enum import Enum

from .errors import InvalidTermSheet

NotionalPeriods = Sequence[tuple[date, date]]


class DayCount(str, Enum):
    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"

    @classmethod
    def parse(cls, raw: str) -> DayCount:
        key = str(raw).strip().upper().replace(" ", "").replace("_", "/")
        try:
            return _ALIASES[key]
        except KeyError:
            raise InvalidTermSheet(f"unknown day-count convention {raw!r}") from None


_ALIASES = {
    "30/360": DayCount.THIRTY_360,
    "30U/360": DayCount.THIRTY_360,
    "BONDBASIS": DayCount.THIRTY_360,
    "30E/360": DayCount.THIRTY_E_360,
    "EUROBONDBASIS": DayCount.THIRTY_E_360,
    "ACT/360": DayCount.ACT_360,
    "ACTUAL/360": DayCount.ACT_360,
    "ACT/365": DayCount.ACT_365F,
    "ACT/365F": DayCount.ACT_365F,
    "ACTUAL/365FIXED": DayCount.ACT_365F,
    "ACT/ACT-ISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACT/ISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACT": DayCount.ACT_ACT_ICMA,
    "ACT/ACT-ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACT/ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACT-ISMA": DayCount.ACT_ACT_ICMA,
}


def _thirty_360(d1: date, d2: date, european: bool) -> float:
    dd1, dd2 = d1.day, d2.day
    if european:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    else:  # Bond basis: D2 is only capped when D1 was (after capping) 30.
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 == 30:
            dd2 = 30
    days = 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)
    return days / 360.0


def _act_act_isda(d1: date, d2: date) -> float:
    total = 0.0
    cur = d1
    while cur.year < d2.year:
        nxt = date(cur.year + 1, 1, 1)
        total += (nxt - cur).days / (366.0 if _calendar.isleap(cur.year) else 365.0)
        cur = nxt
    total += (d2 - cur).days / (366.0 if _calendar.isleap(cur.year) else 365.0)
    return total


def icma_fraction(d1: date, d2: date, notional: NotionalPeriods, frequency: int) -> float:
    """ICMA Rule 251 year fraction of [d1, d2] measured against notional periods.

    Each notional period contributes ``overlap_days / (frequency * period_days)``.
    For a regular period this collapses to ``days / (f * period_days)``; for a
    long stub the period is split across several notional periods, which is
    exactly what ICMA prescribes.
    """
    total = 0.0
    for ns, ne in notional:
        lo = d1 if d1 > ns else ns
        hi = d2 if d2 < ne else ne
        if hi > lo:
            total += (hi - lo).days / ((ne - ns).days * frequency)
    return total


def year_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    notional: NotionalPeriods | None = None,
    frequency: int | None = None,
) -> float:
    """Year fraction between ``d1`` and ``d2`` (requires ``d1 <= d2``)."""
    if d2 < d1:
        raise ValueError(f"year_fraction requires d1 <= d2, got {d1} > {d2}")
    if d1 == d2:
        return 0.0
    if dc is DayCount.THIRTY_360:
        return _thirty_360(d1, d2, european=False)
    if dc is DayCount.THIRTY_E_360:
        return _thirty_360(d1, d2, european=True)
    if dc is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if dc is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if dc is DayCount.ACT_ACT_ICMA:
        if not notional or not frequency:
            raise ValueError("ACT/ACT-ICMA requires notional periods and frequency")
        return icma_fraction(d1, d2, notional, frequency)
    raise AssertionError(f"unhandled day count {dc}")  # pragma: no cover
