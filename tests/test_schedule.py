"""Coupon schedule generation: regular, stubs, EOM, adjustment, and invariants."""

from datetime import date
from itertools import pairwise

import pytest
from hypothesis import given

from bondengine.calendars import WEEKEND_ONLY, BusinessDayConvention, HolidayCalendar
from bondengine.daycount import icma_fraction
from bondengine.errors import InvalidTermSheet
from bondengine.schedule import add_months, build_schedule
from conftest import bonds

D = date
F = BusinessDayConvention.FOLLOWING
U = BusinessDayConvention.UNADJUSTED


def ends(s):
    return [p.accrual_end for p in s]


def test_regular_semiannual():
    s = build_schedule(D(2023, 2, 6), D(2033, 2, 6), 2, WEEKEND_ONLY, U)
    assert len(s) == 20
    assert s[0].accrual_start == D(2023, 2, 6) and s[0].accrual_end == D(2023, 8, 6)
    assert not any(p.is_stub for p in s)


def test_short_front_stub():
    s = build_schedule(D(2024, 3, 20), D(2027, 6, 15), 2, WEEKEND_ONLY, U)
    assert s[0].accrual_start == D(2024, 3, 20) and s[0].accrual_end == D(2024, 6, 15)
    assert s[0].is_stub and s[0].notional == ((D(2023, 12, 15), D(2024, 6, 15)),)
    assert icma_fraction(s[0].accrual_start, s[0].accrual_end, s[0].notional, 2) < 0.5


def test_long_front_stub_via_first_coupon():
    s = build_schedule(D(2024, 3, 20), D(2027, 6, 15), 2, WEEKEND_ONLY, U, first_coupon=D(2024, 12, 15))
    assert s[0].accrual_end == D(2024, 12, 15)
    assert s[0].notional == ((D(2023, 12, 15), D(2024, 6, 15)), (D(2024, 6, 15), D(2024, 12, 15)))
    assert 0.5 < icma_fraction(s[0].accrual_start, s[0].accrual_end, s[0].notional, 2) < 1.0


def test_first_coupon_off_grid_rejected():
    with pytest.raises(InvalidTermSheet, match="not on the coupon grid"):
        build_schedule(D(2024, 3, 20), D(2027, 6, 15), 2, WEEKEND_ONLY, U, first_coupon=D(2024, 10, 1))


def test_no_day_of_month_drift():
    # Iterative rolling would give 31 May -> 28 Feb -> 28 Nov -> 28 Aug ...; anchored rolling must not.
    s = build_schedule(D(2020, 1, 1), D(2025, 5, 31), 4, WEEKEND_ONLY, U)
    assert D(2024, 8, 31) in ends(s) and D(2024, 11, 30) in ends(s) and D(2025, 2, 28) in ends(s)


def test_end_of_month_rule():
    s = build_schedule(D(2023, 1, 1), D(2026, 2, 28), 2, WEEKEND_ONLY, U, eom=True)
    assert D(2025, 8, 31) in ends(s)
    s2 = build_schedule(D(2023, 1, 1), D(2026, 2, 28), 2, WEEKEND_ONLY, U, eom=False)
    assert D(2025, 8, 28) in ends(s2)


def test_payment_dates_business_day_adjusted_but_accrual_unadjusted():
    cal = HolidayCalendar("X", [D(2026, 8, 6)])
    s = build_schedule(D(2023, 2, 6), D(2033, 2, 6), 2, cal, F)
    p = next(p for p in s if p.accrual_end == D(2026, 8, 6))
    assert p.payment_date == D(2026, 8, 7)
    p2 = next(p for p in s if p.accrual_end == D(2027, 2, 6))  # Saturday
    assert p2.payment_date == D(2027, 2, 8)


def test_modified_following_does_not_cross_month():
    cal = WEEKEND_ONLY
    assert cal.adjust(D(2026, 1, 31), BusinessDayConvention.MODIFIED_FOLLOWING) == D(2026, 1, 30)
    assert cal.adjust(D(2026, 1, 31), BusinessDayConvention.FOLLOWING) == D(2026, 2, 2)
    assert cal.adjust(D(2026, 2, 1), BusinessDayConvention.PRECEDING) == D(2026, 1, 30)


@pytest.mark.parametrize(
    "issue, mat, freq",
    [(D(2025, 1, 1), D(2025, 1, 1), 2), (D(2025, 1, 1), D(2024, 1, 1), 2), (D(2025, 1, 1), D(2030, 1, 1), 3)],
)
def test_invalid_term_sheets(issue, mat, freq):
    with pytest.raises(InvalidTermSheet):
        build_schedule(issue, mat, freq, WEEKEND_ONLY, U)


def test_add_months_clamps():
    assert add_months(D(2024, 1, 31), 1) == D(2024, 2, 29)
    assert add_months(D(2023, 1, 31), 1) == D(2023, 2, 28)
    assert add_months(D(2024, 2, 29), -12) == D(2023, 2, 28)
    assert add_months(D(2023, 2, 28), 6, eom=True) == D(2023, 8, 31)


@given(bonds())
def test_schedule_invariants(b):
    s = b.schedule
    assert s[0].accrual_start == b.issue_date
    assert s[-1].accrual_end == b.maturity_date
    for a, c in pairwise(s):
        assert a.accrual_end == c.accrual_start  # contiguous, no gaps / overlaps
    for p in s:
        assert p.accrual_start < p.accrual_end
        # notional periods tile a superset of the accrual period (front stubs end on it,
        # back stubs start on it), contiguously
        assert p.notional[0][0] <= p.accrual_start and p.notional[-1][1] >= p.accrual_end
        assert all(a[1] == b[0] for a, b in pairwise(p.notional))
        units = icma_fraction(p.accrual_start, p.accrual_end, p.notional, b.frequency) * b.frequency
        if p.is_stub:
            assert 0 < units < len(p.notional) + 1e-12
        else:
            assert units == pytest.approx(1.0, abs=1e-14)
        if b.bdc is not BusinessDayConvention.UNADJUSTED:
            assert b.calendar.is_business_day(p.payment_date)
        assert abs((p.payment_date - p.accrual_end).days) <= 7


def test_short_back_stub():
    s = build_schedule(D(2024, 1, 15), D(2027, 3, 1), 2, WEEKEND_ONLY, U, last_regular=D(2027, 1, 15))
    assert s[-2].accrual_end == D(2027, 1, 15) and s[-1].accrual_start == D(2027, 1, 15)
    assert s[-1].accrual_end == D(2027, 3, 1) and s[-1].is_stub
    assert s[-1].notional == ((D(2027, 1, 15), D(2027, 7, 15)),)  # rolls forward from the anchor
    assert not any(p.is_stub for p in s[:-1])
    units = icma_fraction(D(2027, 1, 15), D(2027, 3, 1), s[-1].notional, 2) * 2
    assert units == pytest.approx(45 / 181, abs=1e-15)


def test_long_back_stub():
    s = build_schedule(D(2024, 1, 15), D(2027, 10, 1), 2, WEEKEND_ONLY, U, last_regular=D(2027, 1, 15))
    assert s[-1].notional == ((D(2027, 1, 15), D(2027, 7, 15)), (D(2027, 7, 15), D(2028, 1, 15)))
    units = icma_fraction(D(2027, 1, 15), D(2027, 10, 1), s[-1].notional, 2) * 2
    assert 1.0 < units < 2.0


def test_front_and_back_stub_together():
    s = build_schedule(D(2024, 3, 20), D(2027, 9, 1), 2, WEEKEND_ONLY, U, last_regular=D(2027, 6, 15))
    assert s[0].is_stub and s[-1].is_stub
    assert s[0].accrual_end == D(2024, 6, 15)


@pytest.mark.parametrize("lr", [D(2024, 1, 15), D(2027, 3, 1), D(2028, 1, 1)])
def test_back_stub_anchor_must_be_inside_life(lr):
    with pytest.raises(InvalidTermSheet):
        build_schedule(D(2024, 1, 15), D(2027, 3, 1), 2, WEEKEND_ONLY, U, last_regular=lr)


def test_stub_notional_keeps_coupon_cycle():
    """Day-31 cycle, short first coupon ending on a clamped 28 Feb: the notional period
    starts on 31 Aug (the bond's real previous coupon date), not 28 Aug (QuantLib)."""
    s = build_schedule(D(2005, 1, 1), D(2005, 10, 1), 2, WEEKEND_ONLY, U, last_regular=D(2005, 8, 31))
    assert s[0].accrual_end == D(2005, 2, 28)
    assert s[0].notional == ((D(2004, 8, 31), D(2005, 2, 28)),)
    assert s[-1].notional == ((D(2005, 8, 31), D(2006, 2, 28)),)
