"""Seeded synthetic data generator (sample + stress/out-of-sample workloads).

Produces a realistic Indian-market flavoured universe: G-Sec style 30/360
semi-annual bonds, ACT/365F and ACT/ACT corporates, annual/quarterly/monthly
payers, zero-coupon strips, odd first coupons, end-of-month bonds, record-date
(ex-coupon) windows, and a configurable fraction of deliberately corrupted rows
to exercise the rejection path.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

from .calendars import BusinessDayConvention, CalendarRegistry
from .daycount import DayCount
from .errors import BondEngineError
from .flows import build_flows
from .marketdata import parse_bond
from .pricing import clean_from_yield
from .schedule import add_months, is_month_end

BOND_FIELDS = [
    "bond_id",
    "issue_date",
    "maturity_date",
    "coupon_pct",
    "frequency",
    "day_count",
    "first_coupon_date",
    "eom",
    "bdc",
    "calendar",
    "redemption",
    "ex_coupon_days",
    "settlement_days",
    "last_regular_date",
    "amortization",
]
QUOTE_FIELDS = [
    "quote_id",
    "bond_id",
    "trade_date",
    "settlement_date",
    "quote_type",
    "quote_value",
    "size_face",
    "base_half_spread_bps",
    "yield_vol_bps",
    "adv_face",
]


def _india_like_holidays(years: range) -> list[date]:
    """Illustrative fixed-date settlement holidays (not an official list)."""
    out = []
    for y in years:
        for m, d in ((1, 26), (5, 1), (8, 15), (10, 2), (12, 25)):
            out.append(date(y, m, d))
    return out


def write_holidays(path: Path, years: range = range(2000, 2071)) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["calendar", "date"])
        for d in _india_like_holidays(years):
            w.writerow(["IN", d.isoformat()])


def write_curve(path: Path, rng: random.Random) -> None:
    """Writes a semi-annual par-yield curve (``par_curve.csv``); the engine bootstraps it."""
    level = rng.uniform(0.055, 0.07)
    slope = rng.uniform(0.002, 0.012)
    tenors = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40]
    with open(path.with_name("par_curve.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["tenor_years", "par_yield_pct", "frequency"])
        for t in tenors:
            r = level + slope * (1 - pow(2.718281828, -t / 4.0))
            w.writerow([t, f"{r * 100:.4f}", 2])


def random_bond_row(rng: random.Random, i: int) -> dict:
    style = rng.random()
    if style < 0.35:  # G-Sec style
        freq, dc, cal = 2, DayCount.THIRTY_360, "IN"
    elif style < 0.65:  # corporate ACT/365F
        freq, dc, cal = rng.choice([1, 1, 2, 4, 12]), DayCount.ACT_365F, "IN"
    elif style < 0.85:
        freq, dc, cal = rng.choice([1, 2, 4]), DayCount.ACT_ACT_ICMA, rng.choice(["IN", "WEEKEND"])
    else:
        freq, dc, cal = rng.choice([1, 2, 4, 12]), rng.choice(list(DayCount)), "WEEKEND"

    issue = date(2010, 1, 1) + timedelta(days=rng.randrange(0, 365 * 16))
    tenor_m = rng.choice([12, 24, 36, 60, 84, 120, 180, 240, 360, 480]) + rng.randrange(0, 12)
    maturity = add_months(issue, tenor_m) + timedelta(days=rng.randrange(0, 28))
    eom = rng.random() < 0.15
    coupon = 0.0 if rng.random() < 0.08 else round(rng.uniform(4.5, 11.5), 2)

    first_coupon = ""
    if rng.random() < 0.12:  # long first coupon: skip the first grid date
        step = 12 // freq
        k = 1
        grid = []
        while True:
            d = add_months(maturity, -k * step, eom and is_month_end(maturity))
            if d <= issue:
                break
            grid.append(d)
            k += 1
        if len(grid) >= 3:
            first_coupon = grid[-2].isoformat()

    # Back stub: anchor the grid on a date that is not a whole number of periods before maturity.
    last_regular = ""
    if not first_coupon and rng.random() < 0.08 and tenor_m >= 24:
        lr = add_months(maturity, -rng.randrange(1, 12 // freq + 6)) - timedelta(days=rng.randrange(0, 10))
        if issue < lr < maturity:
            last_regular = lr.isoformat()

    # Sinking fund: repay a share of face on some of the last coupon dates.
    amort = ""
    if rng.random() < 0.10:
        try:
            b = parse_bond(
                {
                    "bond_id": "tmp",
                    "issue_date": issue.isoformat(),
                    "maturity_date": maturity.isoformat(),
                    "coupon_pct": "5",
                    "frequency": str(freq),
                    "day_count": dc.value,
                    "first_coupon_date": first_coupon,
                    "eom": "Y" if eom else "N",
                    "last_regular_date": last_regular,
                },
                CalendarRegistry(),
            )
            ends = [p.accrual_end for p in b.schedule[:-1]]
            n = min(len(ends), rng.choice([2, 3, 4]))
            if n >= 1:
                pct = round(rng.uniform(40, 90) / (n + 1), 2)
                amort = "|".join(f"{d.isoformat()}:{pct}" for d in ends[-n:])
        except BondEngineError:
            amort = ""

    return {
        "bond_id": f"BND{i:06d}",
        "issue_date": issue.isoformat(),
        "maturity_date": maturity.isoformat(),
        "coupon_pct": f"{coupon:.2f}",
        "frequency": freq,
        "day_count": dc.value,
        "first_coupon_date": first_coupon,
        "eom": "Y" if eom else "N",
        "bdc": rng.choice([b.value for b in BusinessDayConvention]),
        "calendar": cal,
        "redemption": "100",
        "ex_coupon_days": rng.choice([0, 0, 0, 15]),
        "settlement_days": rng.choice([0, 1, 1, 1, 2]),
        "last_regular_date": last_regular,
        "amortization": amort,
    }


def _corrupt(rng: random.Random, row: dict, kind: str) -> dict:
    row = dict(row)
    if kind == "bond":
        choice = rng.randrange(5)
        if choice == 0:
            row["maturity_date"] = row["issue_date"]
        elif choice == 1:
            row["day_count"] = "ACT/999"
        elif choice == 2:
            row["coupon_pct"] = "-3"
        elif choice == 3:
            row["frequency"] = "3"
        else:
            row["issue_date"] = "2020-13-45"
    else:
        choice = rng.randrange(6)
        if choice == 0:
            row["bond_id"] = "DOES_NOT_EXIST"
        elif choice == 1:
            row["size_face"] = "-1000000"
        elif choice == 2:
            row["quote_value"] = "nan"
        elif choice == 3:
            row["quote_type"] = "OAS"
        elif choice == 4:
            row["trade_date"] = "2099-01-01"  # after every maturity
        else:
            row["quote_type"], row["quote_value"] = "CLEAN_PRICE", "0.0001"  # absurd price
    return row


def generate(out_dir: Path, n_bonds: int, n_quotes: int, seed: int, corrupt_frac: float = 0.01) -> None:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_holidays(out_dir / "holidays.csv")
    write_curve(out_dir / "curve.csv", rng)
    cals = CalendarRegistry.from_csv(out_dir / "holidays.csv")

    bond_rows, bonds = [], {}
    for i in range(n_bonds):
        row = random_bond_row(rng, i)
        if rng.random() < corrupt_frac:
            row = _corrupt(rng, row, "bond")
        bond_rows.append(row)
        try:
            b = parse_bond(row, cals)
            bonds[b.bond_id] = b
        except BondEngineError:
            pass
    with open(out_dir / "bonds.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=BOND_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(bond_rows)

    ids = sorted(bonds)
    valuation_start = date(2026, 1, 5)
    quote_rows = []
    for q in range(n_quotes):
        b = bonds[ids[rng.randrange(len(ids))]]
        trade = valuation_start + timedelta(days=rng.randrange(0, 330))
        if trade >= b.maturity_date - timedelta(days=10) or trade < b.issue_date:
            trade = max(b.issue_date, b.maturity_date - timedelta(days=rng.randrange(30, 400)))
        settle = b.calendar.add_business_days(trade, b.settlement_days)
        y = rng.uniform(0.045, 0.14)
        qt = rng.choice(["YIELD", "CLEAN_PRICE", "CLEAN_PRICE", "ZSPREAD"])
        try:
            if qt == "YIELD":
                val = f"{y * 100:.4f}"
            elif qt == "CLEAN_PRICE":
                val = f"{clean_from_yield(build_flows(b, settle), y):.4f}"
            else:
                val = f"{rng.uniform(-20, 450):.2f}"
        except BondEngineError:
            qt, val = "YIELD", f"{y * 100:.4f}"
        row = {
            "quote_id": f"Q{q:07d}",
            "bond_id": b.bond_id,
            "trade_date": trade.isoformat(),
            "settlement_date": "",
            "quote_type": qt,
            "quote_value": val,
            "size_face": str(rng.choice([1, 5, 10, 25, 50, 100, 250]) * 100_000),
            "base_half_spread_bps": f"{rng.uniform(1, 15):.2f}",
            "yield_vol_bps": f"{rng.uniform(2, 12):.2f}",
            "adv_face": str(rng.choice([5, 20, 50, 200, 1000]) * 1_000_000),
        }
        if rng.random() < corrupt_frac:
            row = _corrupt(rng, row, "quote")
        quote_rows.append(row)
    with open(out_dir / "quotes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=QUOTE_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(quote_rows)
