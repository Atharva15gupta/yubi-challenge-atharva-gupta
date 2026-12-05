"""Zero curve construction and bootstrapping from market quotes."""

import math
from datetime import date

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.curve import ZeroCurve, bootstrap, bootstrap_par_curve, par_instrument
from bondengine.errors import InvalidMarketData
from bondengine.flows import build_flows
from bondengine.pricing import dirty_from_curve
from conftest import make_bond

TENORS = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]


def pv(curve, inst):
    t, cf, _ = inst
    return float(np.sum(cf * curve.discount(t)))


@st.composite
def par_curves(draw):
    """Realistic curves of any shape (upward, inverted, humped): random walk, level 1-12%,
    <= 50bp between neighbouring pillars.

    Not *every* par curve is bootstrappable: at a flat 14%, 20y of 7% semi-annual coupons
    are already worth ~99.9, so a 30y par of 15% would need a >100% forward rate. Such
    inputs are rejected explicitly (see test_arbitrage_inconsistent_par_curve_rejected).
    """
    y = draw(st.floats(0.01, 0.12))
    out = [y]
    for _ in TENORS[1:]:
        y = min(0.12, max(0.002, y + draw(st.floats(-0.005, 0.005))))
        out.append(y)
    return out


@given(par_curves())
def test_every_par_instrument_reprices_to_100(par):
    """Core bootstrap invariant: the curve reproduces every input quote (any shape: humped, inverted...)."""
    curve = bootstrap_par_curve(TENORS, par, 2)
    for t, y in zip(TENORS, par, strict=True):
        assert pv(curve, par_instrument(t, y, 2)) == pytest.approx(100.0, abs=1e-9)


@pytest.mark.parametrize("f", [1, 2, 4])
def test_flat_par_curve_gives_flat_zero_curve(f):
    y = 0.07
    tenors = [1, 2, 5, 10, 30]
    curve = bootstrap_par_curve(tenors, [y] * len(tenors), f)
    # a par bond on a flat continuous curve r has coupon f*(e^{r/f}-1)  =>  r = f*ln(1+y/f)
    np.testing.assert_allclose(curve.rates, f * math.log1p(y / f), atol=1e-12)


def test_money_market_short_end_is_simple_interest():
    curve = bootstrap_par_curve([0.25], [0.064], 2)
    assert curve.rates[0] == pytest.approx(math.log1p(0.064 * 0.25) / 0.25, abs=1e-13)


def test_bootstrap_from_traded_bond_prices_round_trips():
    """Price a strip of G-Sec-like bonds off a known curve, bootstrap from those prices, recover it."""
    settle = date(2025, 10, 15)
    truth = ZeroCurve([0.5, 1, 2, 4, 6, 8], [0.060, 0.061, 0.063, 0.066, 0.068, 0.069])
    insts = []
    for yrs, cpn in [(1, 0.06), (2, 0.0625), (4, 0.0675), (6, 0.07), (8, 0.0726)]:
        b = make_bond(issue_date=date(2025, 4, 15), maturity_date=date(2025 + yrs, 4, 15), coupon_rate=cpn)
        fs = build_flows(b, settle)
        insts.append((fs.t_years, fs.amounts, dirty_from_curve(fs, truth)))
    fitted = bootstrap(insts)
    for t, cf, p in insts:
        assert float(np.sum(cf * fitted.discount(t))) == pytest.approx(p, abs=1e-9)


@pytest.mark.parametrize(
    "tenors, ys",
    [([1, 1], [0.06, 0.07]), ([1.3], [0.06]), ([1], [float("nan")]), ([], [])],
)
def test_bad_par_curves_rejected(tenors, ys):
    with pytest.raises(InvalidMarketData):
        bootstrap_par_curve(tenors, ys, 2)


def test_arbitrage_inconsistent_par_curve_rejected():
    """Found by Hypothesis: 20y par 6.25% then 30y par 12.5% cannot both price at par with positive
    discount factors (the 30y coupons alone are worth > 100 on the fitted 0-20y curve)."""
    par = [0.125] * 9 + [0.0625, 0.125]
    with pytest.raises(InvalidMarketData, match="outside"):
        bootstrap_par_curve(TENORS, par, 2)


def test_unreachable_price_rejected():
    with pytest.raises(InvalidMarketData, match="outside"):
        bootstrap([(np.array([1.0]), np.array([100.0]), 1e-6)])


@pytest.mark.parametrize("t, r", [([1, 1], [0.05, 0.06]), ([0, 1], [0.05, 0.05]), ([1], [float("inf")])])
def test_invalid_zero_curves_rejected(t, r):
    with pytest.raises(InvalidMarketData):
        ZeroCurve(t, r)
