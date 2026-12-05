"""Exact numerical parity against QuantLib (independent industry reference).

Covers bullet and amortizing bonds, front and back stubs, every day count.

For ACT/ACT-ICMA bonds QuantLib's yield convention (compounded at coupon
frequency, time measured by the ICMA day counter with reference periods) is
identical to ours, so clean price, accrued and yield must agree to ~1e-9.
For every other day count we check coupon amounts and accrued interest.
"""

from datetime import date, timedelta

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from bondengine.daycount import DayCount
from bondengine.flows import build_flows
from bondengine.pricing import clean_from_yield, yield_from_clean
from conftest import bonds

ql = pytest.importorskip("QuantLib")

QL_FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def qd(d: date) -> "ql.Date":
    return ql.Date(d.day, d.month, d.year)


def ql_ref_period_drifts(b) -> bool:
    """True where QuantLib's stub reference period differs from the ICMA coupon cycle by design.

    QuantLib derives a stub's notional period as ``coupon_end - tenor`` (front) or
    ``start + tenor`` (back) from the *clamped* date, so for a 31st-of-month cycle
    it uses 28 Aug instead of 31 Aug before a 28 Feb coupon (day drift). We roll
    the notional grid from the anchor date, which keeps the bond's real cycle.
    The divergence is confined to stub bonds whose anchor day is 29-31 and is
    pinned down by test_schedule.py::test_stub_notional_keeps_coupon_cycle.
    """
    anchor = b.last_regular_date or b.maturity_date
    return anchor.day > 28 and any(p.is_stub for p in b.schedule)


def ql_bond(b):
    sched = ql.Schedule(
        qd(b.issue_date),
        qd(b.maturity_date),
        ql.Period(QL_FREQ[b.frequency]),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        b.eom,
        qd(b.first_coupon_date) if b.first_coupon_date else ql.Date(),
        qd(b.last_regular_date) if b.last_regular_date else ql.Date(),
    )
    dc = {
        DayCount.THIRTY_360: ql.Thirty360(ql.Thirty360.BondBasis),
        DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.EurobondBasis),
        DayCount.ACT_360: ql.Actual360(),
        DayCount.ACT_365F: ql.Actual365Fixed(),
        DayCount.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
        # NB: the schedule-aware ql.ActualActual(ISMA, sched) is degenerate for single-period
        # schedules (3m stub priced at 0.1406 instead of 90/365); the per-coupon reference
        # period variant is the correct ICMA Rule 251 reference.
        DayCount.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA),
    }[b.day_count]
    if b.amortization:
        # QuantLib quotes amortizing bonds per 100 of *current* notional, as we do.
        bond = ql.AmortizingFixedRateBond(
            0, list(b.notionals), sched, [b.coupon_rate], dc, ql.Unadjusted, qd(b.issue_date)
        )
    else:
        bond = ql.FixedRateBond(0, 100.0, sched, [b.coupon_rate], dc, ql.Unadjusted, b.redemption)
    return bond, dc


@settings(max_examples=150)
@given(bonds(day_counts=(DayCount.ACT_ACT_ICMA,), allow_ex=False), st.data(), st.floats(0.0, 0.25))
def test_icma_price_accrued_yield_parity(b, data, y):
    assume(not ql_ref_period_drifts(b))
    # Payment-date adjustment does not enter accrual or the ICMA exponent, so the
    # randomly drawn calendar / BDC are irrelevant to this comparison.
    life = (b.maturity_date - b.issue_date).days
    settle = b.issue_date + timedelta(days=data.draw(st.integers(0, life - 1)))
    qb, dc = ql_bond(b)
    ql.Settings.instance().evaluationDate = qd(settle)
    fs = build_flows(b, settle)

    assert fs.accrued == pytest.approx(qb.accruedAmount(qd(settle)), abs=1e-9)
    ours = clean_from_yield(fs, y)
    ref = ql.BondFunctions.cleanPrice(qb, y, dc, ql.Compounded, QL_FREQ[b.frequency], qd(settle))
    assert ours == pytest.approx(ref, abs=1e-8)
    if ours > 1e-6:
        theirs_y = ql.BondFunctions.bondYield(
            qb, ql.BondPrice(ours, ql.BondPrice.Clean), dc, ql.Compounded, QL_FREQ[b.frequency], qd(settle), 1e-14, 200
        )
        assert yield_from_clean(fs, ours) == pytest.approx(theirs_y, abs=1e-9)


@settings(max_examples=150)
@given(bonds(day_counts=tuple(DayCount), allow_ex=False), st.data())
def test_coupon_amounts_and_accrued_parity_all_daycounts(b, data):
    assume(not ql_ref_period_drifts(b))
    qb, _ = ql_bond(b)
    ql_cpns = [cf.amount() for cf in qb.cashflows() if ql.as_coupon(cf) is not None]
    assert len(ql_cpns) == len(b.coupon_amounts)
    for ours, ref in zip(b.coupon_amounts, ql_cpns, strict=True):
        assert ours == pytest.approx(ref, abs=1e-9)
    life = (b.maturity_date - b.issue_date).days
    settle = b.issue_date + timedelta(days=data.draw(st.integers(0, life - 1)))
    assert build_flows(b, settle).accrued == pytest.approx(qb.accruedAmount(qd(settle)), abs=1e-9)


@settings(max_examples=100)
@given(
    bonds(day_counts=(DayCount.ACT_ACT_ICMA,), allow_ex=False, allow_first_coupon=False),
    st.data(),
    st.floats(0.0, 0.25),
)
def test_redemption_schedule_parity(b, data, y):
    """Principal flows (sinking instalments + final redemption) match QuantLib's redemptions."""
    qb, _ = ql_bond(b)
    ql_red = [cf.amount() for cf in qb.cashflows() if ql.as_coupon(cf) is None]
    ours = [a for a in b.principal_amounts if a != 0.0]
    assert len(ours) == len(ql_red)
    for o, r in zip(ours, ql_red, strict=True):
        assert o == pytest.approx(r, abs=1e-9)
