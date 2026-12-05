import sys
from datetime import date, timedelta
from pathlib import Path

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bondengine.bond import FixedRateBond  # noqa: E402
from bondengine.calendars import BusinessDayConvention, HolidayCalendar  # noqa: E402
from bondengine.daycount import DayCount  # noqa: E402
from bondengine.schedule import add_months, is_month_end  # noqa: E402

# Derandomised: every CI run explores the same examples -> reproducible verdicts.
settings.register_profile(
    "ci", max_examples=200, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile("ci")

TEST_CAL = HolidayCalendar("TEST", [date(2026, 1, 26), date(2026, 8, 15), date(2027, 1, 26)])


def make_bond(**kw) -> FixedRateBond:
    base = dict(
        bond_id="T",
        issue_date=date(2023, 2, 6),
        maturity_date=date(2033, 2, 6),
        coupon_rate=0.0726,
        frequency=2,
        day_count=DayCount.THIRTY_360,
    )
    base.update(kw)
    return FixedRateBond(**base)


@st.composite
def bonds(draw, day_counts=tuple(DayCount), allow_first_coupon=True, allow_ex=True):
    freq = draw(st.sampled_from([1, 2, 4, 12]))
    issue = date(2005, 1, 1) + timedelta(days=draw(st.integers(0, 365 * 20)))
    months = draw(st.integers(3, 12 * 40))
    maturity = add_months(issue, months) + timedelta(days=draw(st.integers(0, 40)))
    eom = draw(st.booleans())
    first_coupon = None
    if allow_first_coupon and draw(st.booleans()):
        step = 12 // freq
        grid, k = [], 1
        while True:
            d = add_months(maturity, -k * step, eom and is_month_end(maturity))
            if d <= issue:
                break
            grid.append(d)
            k += 1
        if len(grid) >= 3:
            first_coupon = grid[-2]
    return FixedRateBond(
        bond_id="H",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=draw(st.sampled_from([0.0, 0.01, 0.05, 0.0726, 0.0925, 0.15])),
        frequency=freq,
        day_count=draw(st.sampled_from(day_counts)),
        first_coupon_date=first_coupon,
        eom=eom,
        bdc=draw(st.sampled_from(list(BusinessDayConvention))),
        calendar=TEST_CAL,
        ex_coupon_days=draw(st.sampled_from([0, 0, 15])) if allow_ex else 0,
    )


@st.composite
def bond_and_settle(draw, **kw):
    b = draw(bonds(**kw))
    life = (b.maturity_date - b.issue_date).days
    settle = b.issue_date + timedelta(days=draw(st.integers(0, life - 1)))
    return b, settle


yields = st.floats(min_value=-0.02, max_value=0.30, allow_nan=False)
