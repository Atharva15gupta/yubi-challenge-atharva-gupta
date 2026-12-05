"""Holiday calendars and business-day adjustment."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from datetime import date, timedelta
from enum import Enum
from pathlib import Path

from .errors import InvalidMarketData, InvalidTermSheet

_MAX_SCAN = 400  # a calendar can never have >400 consecutive non-business days


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"

    @classmethod
    def parse(cls, raw: str) -> BusinessDayConvention:
        key = str(raw).strip().upper().replace(" ", "_")
        aliases = {
            "": cls.FOLLOWING,
            "NONE": cls.UNADJUSTED,
            "UNADJUSTED": cls.UNADJUSTED,
            "F": cls.FOLLOWING,
            "FOLLOWING": cls.FOLLOWING,
            "MF": cls.MODIFIED_FOLLOWING,
            "MODIFIED_FOLLOWING": cls.MODIFIED_FOLLOWING,
            "MODFOLLOWING": cls.MODIFIED_FOLLOWING,
            "P": cls.PRECEDING,
            "PRECEDING": cls.PRECEDING,
        }
        try:
            return aliases[key]
        except KeyError:
            raise InvalidTermSheet(f"unknown business-day convention {raw!r}") from None


class HolidayCalendar:
    """Weekends + an explicit holiday set. Immutable after construction."""

    __slots__ = ("_holidays", "_weekend", "name")

    def __init__(self, name: str, holidays: Iterable[date] = (), weekend: Iterable[int] = (5, 6)):
        self.name = name
        self._holidays = frozenset(holidays)
        self._weekend = frozenset(weekend)

    def __repr__(self) -> str:
        return f"HolidayCalendar({self.name!r}, {len(self._holidays)} holidays)"

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self._weekend and d not in self._holidays

    def _roll(self, d: date, step: int) -> date:
        for _ in range(_MAX_SCAN):
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise InvalidMarketData(f"calendar {self.name} has no business day near {d}")

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED:
            return d
        if bdc is BusinessDayConvention.FOLLOWING:
            return self._roll(d, +1)
        if bdc is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        # Modified following: following, unless that crosses a month end.
        fwd = self._roll(d, +1)
        return fwd if fwd.month == d.month else self._roll(d, -1)

    def add_business_days(self, d: date, n: int) -> date:
        if n < 0:
            raise ValueError("n must be >= 0")
        d = self._roll(d, +1) if n == 0 else d
        for _ in range(n):
            d = self._roll(d + timedelta(days=1), +1)
        return d


WEEKEND_ONLY = HolidayCalendar("WEEKEND")


class CalendarRegistry:
    """Name -> calendar lookup. Unknown names are an input error, not a silent default."""

    def __init__(self) -> None:
        self._cals: dict[str, HolidayCalendar] = {"WEEKEND": WEEKEND_ONLY}

    def register(self, cal: HolidayCalendar) -> None:
        self._cals[cal.name] = cal

    def get(self, name: str) -> HolidayCalendar:
        key = (name or "WEEKEND").strip().upper()
        try:
            return self._cals[key]
        except KeyError:
            raise InvalidTermSheet(f"unknown calendar {name!r}") from None

    @classmethod
    def from_csv(cls, path: Path | None) -> CalendarRegistry:
        reg = cls()
        if path is None or not Path(path).exists():
            return reg
        by_name: dict[str, set[date]] = {}
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                name = row["calendar"].strip().upper()
                by_name.setdefault(name, set()).add(date.fromisoformat(row["date"].strip()))
        for name, hols in by_name.items():
            reg.register(HolidayCalendar(name, hols))
        return reg
