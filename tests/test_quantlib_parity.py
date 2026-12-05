"""Exact numerical parity against QuantLib (independent industry reference).

For ACT/ACT-ICMA bonds QuantLib's yield convention (compounded at coupon
frequency, time measured by the ICMA day counter with reference periods) is
identical to ours, so clean price, accrued and yield must agree to ~1e-9.
For every other day count we check coupon amounts and accrued interest.
"""

from datetime import date, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.daycount import DayCount
from bondengine.flows import build_flows
from bondengine.pricing import clean_from_yield, yield_from_clean

from conftest import bonds

ql = pytest.importorskip("QuantLib")

QL_FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def qd(d: date) -> "ql.Date":
    return ql.Date(d.day, d.month, d.year)


def ql_bond(b):
    sched = ql.Schedule(
        qd(b.issue_date), qd(b.maturity_date), ql.Period(QL_FREQ[b.frequency]), ql.NullCalendar(),
        ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, b.eom,
        qd(b.first_coupon_date) if b.first_coupon_date else ql.Date(),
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
    bond = ql.FixedRateBond(0, 100.0, sched, [b.coupon_rate], dc, ql.Unadjusted, b.redemption)
    return bond, dc


@settings(max_examples=150)
@given(bonds(day_counts=(DayCount.ACT_ACT_ICMA,), allow_ex=False), st.data(), st.floats(0.0, 0.25))
def test_icma_price_accrued_yield_parity(b, data, y):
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
    qb, _ = ql_bond(b)
    ql_cpns = [cf.amount() for cf in qb.cashflows()][:-1]  # last cash flow is redemption
    assert len(ql_cpns) == len(b.coupon_amounts)
    for ours, ref in zip(b.coupon_amounts, ql_cpns):
        assert ours == pytest.approx(ref, abs=1e-9)
    life = (b.maturity_date - b.issue_date).days
    settle = b.issue_date + timedelta(days=data.draw(st.integers(0, life - 1)))
    assert build_flows(b, settle).accrued == pytest.approx(qb.accruedAmount(qd(settle)), abs=1e-9)
