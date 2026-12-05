"""Property-based invariants over randomly generated term sheets.

Each test states a law that must hold for *every* valid bond / settlement /
yield - not a hand-picked example - so hard-coded or over-fitted logic would
fail here.
"""

from datetime import timedelta
from itertools import pairwise

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from bondengine.curve import ZeroCurve
from bondengine.errors import PricingError
from bondengine.flows import build_flows
from bondengine.pricing import (
    YIELD_HI,
    YIELD_LO,
    clean_from_yield,
    dirty_from_curve,
    dirty_from_yield,
    risk_from_yield,
    yield_from_clean,
    yield_from_dirty,
    zspread_from_dirty,
)
from conftest import bond_and_settle, yields


@given(bond_and_settle(), yields)
def test_price_yield_round_trip(bs, y):
    b, s = bs
    fs = build_flows(b, s)
    p = dirty_from_yield(fs, y)
    assume(p > 1e-3)
    assert yield_from_dirty(fs, p) == pytest.approx(y, abs=1e-9)


@given(bond_and_settle(), yields, st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_in_yield(bs, y, dy):
    fs = build_flows(*bs)
    assert dirty_from_yield(fs, y + dy) < dirty_from_yield(fs, y)


@given(bond_and_settle(), yields)
def test_risk_bounds(bs, y):
    b, s = bs
    fs = build_flows(b, s)
    r = risk_from_yield(fs, y)
    years_to_last_cf = (fs.pay_dates[-1] - s).days / 365.0
    assert r.macaulay_duration > 0 and r.modified_duration > 0
    assert r.convexity > 0 and r.dv01 > 0
    # Macaulay duration is a PV-weighted average time, hence <= time of last flow (ICMA vs ACT/365 slack).
    assert r.macaulay_duration <= years_to_last_cf * 1.01 + 0.02
    if b.coupon_rate == 0.0 and not b.amortization:  # bullet zero: duration == maturity in period units
        assert r.macaulay_duration == pytest.approx(fs.t_periods[-1] / b.frequency, rel=1e-12)


@given(bond_and_settle(), yields)
def test_dv01_matches_finite_difference(bs, y):
    fs = build_flows(*bs)
    h = 1e-6
    fd = (dirty_from_yield(fs, y - h) - dirty_from_yield(fs, y + h)) / (2 * h) * 1e-4
    assert risk_from_yield(fs, y).dv01 == pytest.approx(fd, rel=1e-6, abs=1e-12)


@given(bond_and_settle())
def test_accrued_bounded_by_current_coupon(bs):
    b, s = bs
    fs = build_flows(b, s)
    k = next(i for i, p in enumerate(b.schedule) if p.accrual_end > s)
    cpn = b.coupon_amounts[k] * 100.0 / b.notionals[k]  # per 100 of the face accruing in period k
    if fs.ex_coupon:
        assert -cpn - 1e-12 <= fs.accrued <= 0
    else:
        assert 0 <= fs.accrued <= cpn + 1e-12


@given(bond_and_settle(allow_ex=False))
def test_cash_flow_conservation(bs):
    """Undiscounted remaining flows == remaining coupons + redemption, and accrued + future coupons cover the period."""
    b, s = bs
    fs = build_flows(b, s)
    k = next(i for i, p in enumerate(b.schedule) if p.accrual_end > s)
    expected = (sum(b.coupon_amounts[k:]) + sum(b.principal_amounts[k:])) * 100.0 / b.notionals[k]
    assert float(fs.amounts.sum()) == pytest.approx(expected, rel=1e-12)
    # principal is fully repaid: sum of principal == outstanding face (at par) + redemption premium
    assert sum(b.principal_amounts) == pytest.approx(
        100.0 - b.notionals[-1] + b.notionals[-1] * b.redemption / 100, rel=1e-12
    )
    assert all(t2 > t1 for t1, t2 in pairwise(fs.t_periods))
    assert fs.t_periods[0] > 0


@given(bond_and_settle(allow_ex=False, allow_amortization=False), st.floats(0.0, 0.2))
def test_clean_price_continuous_across_coupon_date(bs, y):
    """Clean price must not jump when a coupon is paid (dirty drops by the coupon)."""
    b, _ = bs
    regular = [p for p in b.schedule[1:-1] if not p.is_stub]
    assume(regular)
    cd = regular[0].accrual_start  # a coupon date strictly inside the bond's life
    before = build_flows(b, cd - timedelta(days=1))
    after = build_flows(b, cd)
    # One calendar day can be worth up to 3 accrual days under 30/360 (28 Feb -> 1 Mar),
    # plus one day of yield carry (~ y * P / 365, P <= ~365 here).
    tol = 100 * b.coupon_rate * 4 / 360 + y + 0.005
    assert abs(clean_from_yield(before, y) - clean_from_yield(after, y)) < tol
    k = b.schedule.index(regular[0]) - 1
    jump = dirty_from_yield(before, y) - dirty_from_yield(after, y)
    assert jump == pytest.approx(b.coupon_amounts[k], abs=tol)


@given(bond_and_settle(), st.floats(-0.01, 0.05))
def test_zspread_round_trip(bs, z):
    fs = build_flows(*bs)
    curve = ZeroCurve([0.25, 1, 3, 5, 10, 30], [0.055, 0.058, 0.062, 0.065, 0.068, 0.07])
    p = dirty_from_curve(fs, curve, z)
    assert zspread_from_dirty(fs, curve, p) == pytest.approx(z, abs=1e-9)


@given(bond_and_settle(), st.floats(0.0, 300.0))
def test_yield_solver_never_returns_out_of_range(bs, clean):
    fs = build_flows(*bs)
    try:
        y = yield_from_clean(fs, clean)
    except PricingError:
        return  # explicit rejection is the correct behaviour
    assert YIELD_LO <= y <= YIELD_HI
    assert clean_from_yield(fs, y) == pytest.approx(clean, abs=1e-8)
