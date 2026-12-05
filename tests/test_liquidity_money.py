"""Size-aware quoting, demand elasticity, and decimal cash rounding."""

from datetime import date
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.batch import FlowMatrix
from bondengine.errors import InvalidMarketData
from bondengine.flows import build_flows
from bondengine.liquidity import (
    LiquidityParams,
    batch_sized_quotes,
    impact_bps,
    max_size_for_concession,
    sized_quote,
)
from bondengine.money import consideration, quantize
from bondengine.pricing import dirty_from_yield, risk_from_yield
from conftest import bond_and_settle, make_bond

params_st = st.builds(
    LiquidityParams,
    base_half_spread_bps=st.floats(0, 50),
    yield_vol_bps=st.floats(0.1, 30),
    adv=st.floats(1e5, 1e10),
    impact_coeff=st.floats(0.1, 3),
)
sizes = st.floats(1e3, 1e9)


@given(bond_and_settle(), st.floats(0.0, 0.2), params_st, sizes, sizes)
def test_quote_ordering_and_monotonicity(bs, y, prm, q1, q2):
    fs = build_flows(*bs)
    mid = dirty_from_yield(fs, y)
    a, b = sorted((q1, q2))
    qa, qb = sized_quote(fs, y, prm, a), sized_quote(fs, y, prm, b)
    assert qa.bid_dirty <= mid <= qa.ask_dirty  # never quote through mid
    assert qb.bid_dirty <= qa.bid_dirty + 1e-12  # bigger sell -> lower bid
    assert qb.ask_dirty >= qa.ask_dirty - 1e-12  # bigger buy  -> higher ask
    assert qa.demand_elasticity < 0  # downward-sloping demand


def test_zero_size_quotes_base_spread_only():
    fs = build_flows(make_bond(), date(2025, 10, 15))
    prm = LiquidityParams(5.0, 8.0, 1e8)
    q = sized_quote(fs, 0.07, prm, 0.0)
    assert q.impact_bps == 5.0
    assert q.bid_yield == pytest.approx(0.0705) and q.ask_yield == pytest.approx(0.0695)
    assert np.isnan(q.demand_elasticity)


def test_square_root_law_scaling():
    prm = LiquidityParams(0.0, 10.0, 1e8)
    assert impact_bps(prm, 4e8) == pytest.approx(2 * impact_bps(prm, 1e8))


def test_demand_elasticity_analytic_form():
    """eps ~= -2 sqrt(ADV/Q) / (ModDur * eta * sigma) for small impacts."""
    fs = build_flows(make_bond(), date(2025, 10, 15))
    prm = LiquidityParams(0.0, 5.0, 1e9)
    q = sized_quote(fs, 0.07, prm, 1e6)
    md = risk_from_yield(fs, q.bid_yield).modified_duration
    approx = -2 * np.sqrt(1e9 / 1e6) / (md * 5.0 * 1e-4)
    assert q.demand_elasticity == pytest.approx(approx, rel=1e-9)


@given(bond_and_settle(), st.floats(0.01, 0.15), params_st, st.floats(0.05, 5.0))
def test_max_size_inverts_impact(bs, y, prm, conc):
    fs = build_flows(*bs)
    q = max_size_for_concession(fs, y, prm, conc)
    mid = dirty_from_yield(fs, y)
    if q == 0.0:
        assert mid - sized_quote(fs, y, prm, 0.0).bid_dirty >= conc - 1e-9
    elif np.isfinite(q):
        assert mid - sized_quote(fs, y, prm, q).bid_dirty == pytest.approx(conc, abs=1e-7)


def test_batch_quotes_match_scalar():
    fs = build_flows(make_bond(), date(2025, 10, 15))
    fm = FlowMatrix([fs, fs])
    out = batch_sized_quotes(
        fm,
        np.array([0.07, 0.08]),
        np.array([3.0, 4.0]),
        np.array([6.0, 7.0]),
        np.array([1e8, 2e8]),
        np.array([5e6, 1e7]),
    )
    s = sized_quote(fs, 0.08, LiquidityParams(4.0, 7.0, 2e8), 1e7)
    assert out["bid_dirty"][1] == pytest.approx(s.bid_dirty, rel=1e-13)
    assert out["demand_elasticity"][1] == pytest.approx(s.demand_elasticity, rel=1e-11)


@pytest.mark.parametrize(
    "kw", [dict(adv=0.0), dict(adv=-1.0), dict(yield_vol_bps=-1.0), dict(base_half_spread_bps=float("nan"))]
)
def test_invalid_liquidity_params(kw):
    base = dict(base_half_spread_bps=1.0, yield_vol_bps=1.0, adv=1e6)
    with pytest.raises(InvalidMarketData):
        LiquidityParams(**{**base, **kw})


# ------------------------------------------------------------------- money
def test_bankers_rounding():
    assert quantize(0.125, 2) == Decimal("0.12")
    assert quantize(0.135, 2) == Decimal("0.14")
    assert quantize(2.5, 0) == Decimal("2")


@given(st.floats(1.0, 300.0), st.floats(-5.0, 15.0), st.integers(1, 10**9))
def test_settlement_amount_is_exactly_additive(clean, acc, face):
    p, a, total = consideration(clean, acc, float(face))
    assert total == p + a
    assert p.as_tuple().exponent == -2 and a.as_tuple().exponent == -2
    # reproducible from the *published* 6-dp price
    assert p == (quantize(clean, 6) * Decimal(face) / 100).quantize(Decimal("0.01"))
