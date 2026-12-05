"""Vectorised batch path must agree with the scalar reference, row by row."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.batch import FlowMatrix
from bondengine.curve import ZeroCurve
from bondengine.flows import build_flows
from bondengine.pricing import (
    dirty_from_curve,
    dirty_from_yield,
    risk_from_yield,
    yield_from_dirty,
    zspread_from_dirty,
)
from conftest import bond_and_settle

CURVE = ZeroCurve([0.25, 1, 3, 5, 10, 30], [0.055, 0.058, 0.062, 0.065, 0.068, 0.07])


@settings(max_examples=60)
@given(st.lists(bond_and_settle(), min_size=1, max_size=25), st.data())
def test_batch_equals_scalar(items, data):
    flows = [build_flows(b, s) for b, s in items]
    ys = np.array([data.draw(st.floats(-0.01, 0.25)) for _ in flows])
    fm = FlowMatrix(flows)

    p_b = fm.dirty_from_yield(ys)
    p_s = np.array([dirty_from_yield(fs, y) for fs, y in zip(flows, ys, strict=True)])
    np.testing.assert_allclose(p_b, p_s, rtol=1e-12, atol=1e-10)

    y_b, ok = fm.yield_from_dirty(p_s)
    assert ok.all()
    np.testing.assert_allclose(y_b, [yield_from_dirty(fs, p) for fs, p in zip(flows, p_s, strict=True)], atol=1e-9)

    rb = fm.risk_from_yield(ys)
    for i, (fs, y) in enumerate(zip(flows, ys, strict=True)):
        rs = risk_from_yield(fs, y)
        assert rb.modified_duration[i] == pytest.approx(rs.modified_duration, rel=1e-11)
        assert rb.convexity[i] == pytest.approx(rs.convexity, rel=1e-11)
        assert rb.dv01[i] == pytest.approx(rs.dv01, rel=1e-11)

    pc = fm.dirty_from_curve(CURVE, 0.01)
    np.testing.assert_allclose(pc, [dirty_from_curve(fs, CURVE, 0.01) for fs in flows], rtol=1e-12)
    z_b, zok = fm.zspread_from_dirty(CURVE, pc)
    assert zok.all()
    np.testing.assert_allclose(
        z_b, [zspread_from_dirty(fs, CURVE, p) for fs, p in zip(flows, pc, strict=True)], atol=1e-9
    )


@given(st.lists(bond_and_settle(), min_size=2, max_size=10), st.data())
def test_row_result_independent_of_batch_composition(items, data):
    """A row's numbers must not depend on which other rows share the batch."""
    flows = [build_flows(b, s) for b, s in items]
    ys = np.array([data.draw(st.floats(0.0, 0.2)) for _ in flows])
    full = FlowMatrix(flows).dirty_from_yield(ys)
    perm = data.draw(st.permutations(range(len(flows))))
    shuffled = FlowMatrix([flows[i] for i in perm]).dirty_from_yield(ys[list(perm)])
    np.testing.assert_array_equal(full[list(perm)], shuffled)
    solo = FlowMatrix([flows[0]]).dirty_from_yield(ys[:1])
    assert solo[0] == full[0]


def test_unreachable_targets_flagged_not_clamped():
    from datetime import date

    from conftest import make_bond

    fs = build_flows(make_bond(), date(2025, 10, 15))
    fm = FlowMatrix([fs, fs, fs, fs])
    y, ok = fm.yield_from_dirty(np.array([100.0, 1e-9, np.nan, -1.0]))
    assert ok.tolist() == [True, False, False, False]
    assert np.isfinite(y[0]) and np.isnan(y[1:]).all()
