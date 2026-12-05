"""CSV ingestion with row-level validation.

Bad rows never crash the run: each parse error is captured with its row
number and reason, and surfaced in the output as a REJECTED record.

Schemas (header row required; extra columns ignored):

bonds.csv   bond_id, issue_date, maturity_date, coupon_pct, frequency, day_count,
            [first_coupon_date], [eom], [bdc], [calendar], [redemption],
            [ex_coupon_days], [settlement_days], [last_regular_date],
            [amortization]   e.g. "2030-02-06:25|2031-02-06:25" (date:% of original face)
quotes.csv  quote_id, bond_id, trade_date, [settlement_date], quote_type,
            quote_value, size_face, [base_half_spread_bps], [yield_vol_bps], [adv_face]
            quote_type in {CLEAN_PRICE (per 100), YIELD (pct), ZSPREAD (bps)}
curve.csv   tenor_years, zero_rate_pct        (continuously compounded), or
par_curve.csv tenor_years, par_yield_pct, [frequency=2]   (bootstrapped)
holidays.csv calendar, date
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path

from .bond import FixedRateBond
from .calendars import BusinessDayConvention, CalendarRegistry
from .curve import ZeroCurve, bootstrap_par_curve
from .daycount import DayCount
from .errors import BondEngineError, InvalidMarketData, InvalidTermSheet


class QuoteType(str, Enum):
    CLEAN_PRICE = "CLEAN_PRICE"
    YIELD = "YIELD"
    ZSPREAD = "ZSPREAD"


@dataclass(frozen=True, slots=True)
class Quote:
    quote_id: str
    bond_id: str
    trade_date: date
    settlement_date: date | None
    quote_type: QuoteType
    value: float
    size_face: float
    base_half_spread_bps: float
    yield_vol_bps: float
    adv_face: float


@dataclass(frozen=True, slots=True)
class RowError:
    source: str
    row: int
    key: str
    code: str
    message: str


# ------------------------------------------------------------------ helpers
def _s(row: dict, key: str) -> str:
    v = row.get(key)
    return "" if v is None else str(v).strip()


def _opt_date(row: dict, key: str) -> date | None:
    raw = _s(row, key)
    if not raw:
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError:
        raise InvalidMarketData(f"{key}={raw!r} is not an ISO date (YYYY-MM-DD)") from None


def _date(row: dict, key: str) -> date:
    d = _opt_date(row, key)
    if d is None:
        raise InvalidMarketData(f"missing {key}")
    return d


def _float(row: dict, key: str, default: float | None = None) -> float:
    raw = _s(row, key)
    if not raw:
        if default is None:
            raise InvalidMarketData(f"missing {key}")
        return default
    try:
        v = float(raw)
    except ValueError:
        raise InvalidMarketData(f"{key}={raw!r} is not a number") from None
    if not math.isfinite(v):
        raise InvalidMarketData(f"{key} is not finite")
    return v


def _int(row: dict, key: str, default: int | None = None) -> int:
    v = _float(row, key, None if default is None else float(default))
    if v != int(v):
        raise InvalidMarketData(f"{key}={v} is not an integer")
    return int(v)


def _amortization(row: dict) -> tuple[tuple[date, float], ...]:
    raw = _s(row, "amortization")
    if not raw:
        return ()
    out = []
    for part in raw.split("|"):
        try:
            d, pct = part.split(":")
            out.append((date.fromisoformat(d.strip()), float(pct)))
        except ValueError:
            raise InvalidMarketData(f"amortization entry {part!r} is not 'YYYY-MM-DD:pct'") from None
    return tuple(sorted(out))


def _bool(row: dict, key: str) -> bool:
    return _s(row, key).upper() in {"1", "TRUE", "Y", "YES"}


# ------------------------------------------------------------------ loaders
def parse_bond(row: dict, calendars: CalendarRegistry) -> FixedRateBond:
    try:
        return FixedRateBond(
            bond_id=_s(row, "bond_id"),
            issue_date=_date(row, "issue_date"),
            maturity_date=_date(row, "maturity_date"),
            coupon_rate=_float(row, "coupon_pct") / 100.0,
            frequency=_int(row, "frequency"),
            day_count=DayCount.parse(_s(row, "day_count")),
            redemption=_float(row, "redemption", 100.0),
            first_coupon_date=_opt_date(row, "first_coupon_date"),
            eom=_bool(row, "eom"),
            bdc=BusinessDayConvention.parse(_s(row, "bdc")),
            calendar=calendars.get(_s(row, "calendar")),
            ex_coupon_days=_int(row, "ex_coupon_days", 0),
            settlement_days=_int(row, "settlement_days", 1),
            last_regular_date=_opt_date(row, "last_regular_date"),
            amortization=_amortization(row),
        )
    except InvalidMarketData as e:  # a malformed field in a term sheet is a term-sheet error
        raise InvalidTermSheet(str(e)) from None


def parse_quote(row: dict) -> Quote:
    qt_raw = _s(row, "quote_type").upper()
    try:
        qt = QuoteType(qt_raw)
    except ValueError:
        raise InvalidMarketData(f"unknown quote_type {qt_raw!r}") from None
    value = _float(row, "quote_value")
    size = _float(row, "size_face")
    if size <= 0:
        raise InvalidMarketData(f"size_face must be > 0, got {size}")
    if qt is QuoteType.CLEAN_PRICE and value <= 0:
        raise InvalidMarketData(f"clean price must be > 0, got {value}")
    trade = _date(row, "trade_date")
    settle = _opt_date(row, "settlement_date")
    if settle is not None and settle < trade:
        raise InvalidMarketData(f"settlement_date {settle} before trade_date {trade}")
    return Quote(
        quote_id=_s(row, "quote_id") or _s(row, "bond_id"),
        bond_id=_s(row, "bond_id"),
        trade_date=trade,
        settlement_date=settle,
        quote_type=qt,
        value=value,
        size_face=size,
        base_half_spread_bps=_float(row, "base_half_spread_bps", 5.0),
        yield_vol_bps=_float(row, "yield_vol_bps", 5.0),
        adv_face=_float(row, "adv_face", 50_000_000.0),
    )


def _read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def load_bonds(path: Path, calendars: CalendarRegistry) -> tuple[dict[str, FixedRateBond], list[RowError]]:
    bonds: dict[str, FixedRateBond] = {}
    errors: list[RowError] = []
    for i, row in enumerate(_read_rows(path), start=2):
        key = _s(row, "bond_id")
        try:
            b = parse_bond(row, calendars)
            if b.bond_id in bonds:
                raise InvalidTermSheet(f"duplicate bond_id {b.bond_id}")
            bonds[b.bond_id] = b
        except BondEngineError as e:
            errors.append(RowError("bonds", i, key, e.code, str(e)))
    return bonds, errors


def load_quotes(path: Path) -> list[tuple[int, dict, Quote | BondEngineError]]:
    """Returns every row (row number, raw row, parsed quote or the error)."""
    out: list[tuple[int, dict, Quote | BondEngineError]] = []
    for i, row in enumerate(_read_rows(path), start=2):
        try:
            out.append((i, row, parse_quote(row)))
        except BondEngineError as e:
            out.append((i, row, e))
    return out


def load_curve(path: Path | None) -> ZeroCurve | None:
    """Zero curve from ``curve.csv`` (zero rates) or, if absent, bootstrapped from
    ``par_curve.csv`` in the same directory (columns: tenor_years, par_yield_pct, [frequency])."""
    if path is None:
        return None
    path = Path(path)
    if path.exists():
        rows = sorted(_read_rows(path), key=lambda r: float(r["tenor_years"]))
        return ZeroCurve(
            [_float(r, "tenor_years") for r in rows],
            [_float(r, "zero_rate_pct") / 100.0 for r in rows],
        )
    par = path.with_name("par_curve.csv")
    if par.exists():
        rows = sorted(_read_rows(par), key=lambda r: float(r["tenor_years"]))
        freqs = {_int(r, "frequency", 2) for r in rows}
        if len(freqs) != 1:
            raise InvalidMarketData("par_curve.csv must use a single coupon frequency")
        return bootstrap_par_curve(
            [_float(r, "tenor_years") for r in rows],
            [_float(r, "par_yield_pct") / 100.0 for r in rows],
            freqs.pop(),
        )
    return None
