"""Day-count conventions against published ISDA / ICMA reference examples."""

from datetime import date

import pytest

from bondengine.daycount import DayCount, year_fraction
from bondengine.errors import InvalidTermSheet

D = date


class TestIsdaReferenceExample:
    """ISDA 'EMU and market conventions' paper: 1 Nov 2003 -> 1 May 2004."""

    d1, d2 = D(2003, 11, 1), D(2004, 5, 1)

    def test_act_act_isda(self):
        assert year_fraction(DayCount.ACT_ACT_ISDA, self.d1, self.d2) == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)

    def test_act_act_icma_regular_semiannual(self):
        yf = year_fraction(DayCount.ACT_ACT_ICMA, self.d1, self.d2, [(self.d1, self.d2)], 2)
        assert yf == pytest.approx(0.5, abs=1e-15)

    def test_act_365f(self):
        assert year_fraction(DayCount.ACT_365F, self.d1, self.d2) == pytest.approx(182 / 365, abs=1e-15)

    def test_act_360(self):
        assert year_fraction(DayCount.ACT_360, self.d1, self.d2) == pytest.approx(182 / 360, abs=1e-15)


@pytest.mark.parametrize(
    "d1, d2, bond_basis_days, eurobond_days",
    [
        (D(2007, 1, 15), D(2007, 1, 31), 16, 15),  # D2=31 kept in bond basis because D1<30
        (D(2007, 1, 30), D(2007, 3, 31), 60, 60),  # D1=30 -> D2 capped
        (D(2007, 1, 31), D(2007, 2, 28), 28, 28),
        (D(2007, 2, 28), D(2007, 3, 31), 33, 32),
        (D(2006, 8, 31), D(2007, 2, 28), 178, 178),
        (D(2007, 3, 31), D(2008, 3, 31), 360, 360),
    ],
)
def test_thirty_360_variants(d1, d2, bond_basis_days, eurobond_days):
    assert year_fraction(DayCount.THIRTY_360, d1, d2) * 360 == pytest.approx(bond_basis_days, abs=1e-12)
    assert year_fraction(DayCount.THIRTY_E_360, d1, d2) * 360 == pytest.approx(eurobond_days, abs=1e-12)


def test_icma_long_stub_splits_across_notional_periods():
    # Long first coupon 2020-01-15 -> 2020-12-31 with semi-annual notional periods
    notional = [(D(2019, 12, 31), D(2020, 6, 30)), (D(2020, 6, 30), D(2020, 12, 31))]
    yf = year_fraction(DayCount.ACT_ACT_ICMA, D(2020, 1, 15), D(2020, 12, 31), notional, 2)
    expected = (D(2020, 6, 30) - D(2020, 1, 15)).days / (2 * 182) + 184 / (2 * 184)
    assert yf == pytest.approx(expected, abs=1e-15)


def test_act_act_isda_multi_year():
    yf = year_fraction(DayCount.ACT_ACT_ISDA, D(2019, 7, 1), D(2021, 7, 1))
    expected = 184 / 365 + 1.0 + 181 / 365
    assert yf == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("dc", list(DayCount))
def test_zero_length_and_reversed(dc):
    nt = [(D(2020, 1, 1), D(2020, 7, 1))]
    assert year_fraction(dc, D(2020, 3, 1), D(2020, 3, 1), nt, 2) == 0.0
    with pytest.raises(ValueError):
        year_fraction(dc, D(2020, 3, 2), D(2020, 3, 1), nt, 2)


def test_icma_requires_reference_periods():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, D(2020, 1, 1), D(2020, 2, 1))


@pytest.mark.parametrize(
    "raw, dc",
    [
        ("30/360", DayCount.THIRTY_360),
        ("act/365", DayCount.ACT_365F),
        ("ACT/ACT", DayCount.ACT_ACT_ICMA),
        ("Actual/360", DayCount.ACT_360),
        ("act_act_isda", DayCount.ACT_ACT_ISDA),
        (" 30E/360 ", DayCount.THIRTY_E_360),
    ],
)
def test_parse_aliases(raw, dc):
    assert DayCount.parse(raw) is dc


def test_parse_rejects_unknown():
    with pytest.raises(InvalidTermSheet):
        DayCount.parse("ACT/999")
