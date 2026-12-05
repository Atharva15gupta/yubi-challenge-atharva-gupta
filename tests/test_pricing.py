"""Pricing, accrued interest and risk against closed-form and textbook values."""

from datetime import date

import pytest

from bondengine.curve import ZeroCurve
from bondengine.daycount import DayCount
from bondengine.errors import InvalidTermSheet, PricingError
from bondengine.flows import build_flows
from bondengine.pricing import (
    clean_from_yield,
    dirty_from_curve,
    dirty_from_yield,
    risk_from_yield,
    yield_from_clean,
    zspread_from_dirty,
)
from conftest import make_bond

D = date


def annuity_price(c, y, n, f, face=100.0):
    """Closed-form price of a bullet bond on a coupon date (independent formula)."""
    r = y / f
    return face * (c / f) * (1 - (1 + r) ** -n) / r + face * (1 + r) ** -n


@pytest.mark.parametrize("dc", [DayCount.THIRTY_360, DayCount.ACT_ACT_ICMA, DayCount.THIRTY_E_360])
def test_par_bond_prices_at_par_on_coupon_date(dc):
    b = make_bond(day_count=dc)
    fs = build_flows(b, D(2025, 2, 6))
    assert fs.accrued == 0.0
    assert clean_from_yield(fs, 0.0726) == pytest.approx(100.0, abs=1e-10)


@pytest.mark.parametrize("c, y", [(0.09, 0.12), (0.10, 0.11), (0.07, 0.05), (0.0726, 0.0699)])
def test_matches_closed_form_annuity(c, y):
    b = make_bond(issue_date=D(2006, 2, 6), maturity_date=D(2026, 2, 6), coupon_rate=c)
    fs = build_flows(b, D(2006, 2, 6))
    assert dirty_from_yield(fs, y) == pytest.approx(annuity_price(c, y, 40, 2), abs=1e-10)


def test_textbook_fabozzi_9pct_20y_at_12pct():
    b = make_bond(issue_date=D(2006, 2, 6), maturity_date=D(2026, 2, 6), coupon_rate=0.09)
    assert clean_from_yield(build_flows(b, D(2006, 2, 6)), 0.12) == pytest.approx(77.4306, abs=5e-5)


def test_gsec_accrued_30_360():
    # 7.26% GS 2033: last coupon 6 Aug 2025, settle 15 Oct 2025 -> 69 days (30/360)
    fs = build_flows(make_bond(), D(2025, 10, 15))
    assert fs.accrued == pytest.approx(7.26 * 69 / 360, abs=1e-12)


def test_zero_coupon_closed_form():
    b = make_bond(coupon_rate=0.0, frequency=1, issue_date=D(2020, 3, 1), maturity_date=D(2030, 3, 1))
    fs = build_flows(b, D(2022, 3, 1))
    assert fs.accrued == 0.0 and fs.n == 1
    assert dirty_from_yield(fs, 0.07) == pytest.approx(100 / 1.07**8, abs=1e-10)


def test_fractional_first_period_exponent():
    # Settle exactly half-way (ICMA) through a regular period: first exponent is 0.5
    b = make_bond(day_count=DayCount.ACT_ACT_ICMA, issue_date=D(2024, 1, 1), maturity_date=D(2026, 1, 1))
    fs = build_flows(b, D(2024, 4, 1))  # 91 of 182 days in H1 2024
    assert fs.t_periods[0] == pytest.approx(91 / 182, abs=1e-15)
    assert fs.t_periods[1] - fs.t_periods[0] == pytest.approx(1.0, abs=1e-15)


def test_ex_coupon_negative_accrued_and_coupon_dropped():
    b = make_bond(ex_coupon_days=15)
    cum = build_flows(b, D(2025, 7, 21))  # 16 days before 6 Aug: still cum-coupon
    ex = build_flows(b, D(2025, 7, 22))  # 15 days before: ex-coupon
    assert not cum.ex_coupon and cum.accrued > 0
    assert ex.ex_coupon and ex.accrued == pytest.approx(-7.26 * 14 / 360, abs=1e-12)
    assert ex.n == cum.n - 1
    assert ex.pay_dates[0] == D(2026, 2, 6)


def test_yield_round_trip_and_risk_sanity():
    fs = build_flows(make_bond(), D(2025, 10, 15))
    y = yield_from_clean(fs, 101.2345)
    assert clean_from_yield(fs, y) == pytest.approx(101.2345, abs=1e-10)
    r = risk_from_yield(fs, y)
    assert 0 < r.modified_duration < r.macaulay_duration < 7.4
    assert r.convexity > 0 and r.dv01 > 0
    assert r.yield_elasticity == pytest.approx(-r.modified_duration * y)


def test_dv01_and_convexity_match_finite_differences():
    fs = build_flows(make_bond(), D(2025, 10, 15))
    y, h = 0.071, 1e-5
    p0, pu, pd = dirty_from_yield(fs, y), dirty_from_yield(fs, y + h), dirty_from_yield(fs, y - h)
    r = risk_from_yield(fs, y)
    assert r.dv01 == pytest.approx((pd - pu) / (2 * h) * 1e-4, rel=1e-8)
    assert r.convexity == pytest.approx((pu + pd - 2 * p0) / (h * h * p0), rel=1e-5)


def test_curve_pricing_and_zspread_round_trip():
    fs = build_flows(make_bond(), D(2025, 10, 15))
    curve = ZeroCurve([0.5, 1, 2, 5, 10], [0.060, 0.062, 0.064, 0.067, 0.070])
    p = dirty_from_curve(fs, curve, 0.0125)
    assert zspread_from_dirty(fs, curve, p) == pytest.approx(0.0125, abs=1e-12)
    assert dirty_from_curve(fs, curve, 0.0) > p


@pytest.mark.parametrize("settle", [D(2023, 2, 5), D(2033, 2, 6), D(2040, 1, 1)])
def test_settlement_outside_life_rejected(settle):
    with pytest.raises(PricingError):
        build_flows(make_bond(), settle)


@pytest.mark.parametrize("clean", [0.0, -5.0, float("nan"), 1e-6, 1e6])
def test_unreachable_prices_rejected(clean):
    fs = build_flows(make_bond(), D(2025, 10, 15))
    with pytest.raises(PricingError):
        yield_from_clean(fs, clean)


def test_bad_term_sheets_rejected():
    with pytest.raises(InvalidTermSheet):
        make_bond(coupon_rate=-0.01)
    with pytest.raises(InvalidTermSheet):
        make_bond(coupon_rate=float("nan"))
    with pytest.raises(InvalidTermSheet):
        make_bond(redemption=0.0)
    with pytest.raises(InvalidTermSheet):
        make_bond(ex_coupon_days=-1)


# ------------------------------------------------------------- amortizing bonds
SINK = ((D(2031, 2, 6), 25.0), (D(2032, 2, 6), 25.0))


def test_amortizing_bond_prices_at_par_at_coupon_yield():
    """Quoted per 100 of current face, an amortizing bond yielding its coupon is at par - before and after sinks."""
    b = make_bond(amortization=SINK)
    for settle in (D(2025, 2, 6), D(2031, 8, 6), D(2032, 2, 6)):
        fs = build_flows(b, settle)
        assert clean_from_yield(fs, 0.0726) == pytest.approx(100.0, abs=1e-10)
    assert build_flows(b, D(2031, 8, 6)).factor == pytest.approx(0.75)
    assert build_flows(b, D(2032, 6, 1)).factor == pytest.approx(0.50)


def test_amortizing_coupons_accrue_on_outstanding():
    b = make_bond(amortization=SINK)
    i = next(i for i, p in enumerate(b.schedule) if p.accrual_start == D(2032, 2, 6))
    assert b.notionals[i] == 50.0
    assert b.coupon_amounts[i] == pytest.approx(7.26 / 2 * 0.5, abs=1e-12)
    assert sum(b.principal_amounts) == pytest.approx(100.0)


def test_amortizing_ex_coupon_buyer_misses_coupon_and_instalment():
    b = make_bond(amortization=SINK, ex_coupon_days=15)
    fs = build_flows(b, D(2031, 1, 30))  # inside record window before the 25% sink on 6 Feb 2031
    assert fs.ex_coupon and fs.factor == pytest.approx(0.75)  # buyer holds post-sink face
    assert fs.pay_dates[0] == D(2031, 8, 6)  # first flow is the *next* coupon
    assert fs.amounts[0] == pytest.approx(3.63, abs=1e-12)  # per 100 of current face


@pytest.mark.parametrize(
    "amort",
    [
        ((D(2031, 2, 7), 10.0),),  # not a coupon date
        ((D(2033, 2, 6), 10.0),),  # maturity is not an instalment date
        ((D(2031, 2, 6), 60.0), (D(2032, 2, 6), 40.0)),  # repays 100% before maturity
        ((D(2031, 2, 6), -5.0),),
    ],
)
def test_bad_amortization_rejected(amort):
    with pytest.raises(InvalidTermSheet):
        make_bond(amortization=amort)
