"""Deterministic decimal rounding for reported figures.

Analytics run in IEEE-754 float64 (needed for root finding and vectorisation);
everything that leaves the engine is quantised to a fixed number of decimals.

Rounding rule: the *exact* binary value of the float is rounded half-to-even
(Python's ``format(x, ".Nf")`` is correctly rounded, platform-independent and
~10x faster than building a Decimal per field). Cash amounts are then
computed in ``Decimal`` from the *published* price strings, so a settlement
amount can be reproduced by hand from the report and principal + accrued ==
total exactly, to the paisa/cent.
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_EVEN, Decimal

PRICE_DP = 6
YIELD_DP = 6
CASH_DP = 2
_CASH_Q = Decimal(1).scaleb(-CASH_DP)


def fmt(x: float, places: int) -> str:
    """Quantised string; empty string for NaN/inf (missing value). Never emits '-0.00'."""
    x = float(x)
    if not math.isfinite(x):
        return ""
    s = format(x, f".{places}f")
    if s[0] == "-" and not s.strip("-0."):
        s = s[1:]
    return s


def quantize(x: float, places: int) -> Decimal:
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"cannot quantize non-finite value {x}")
    return Decimal(fmt(x, places))


def consideration(clean_per_100: float, accrued_per_100: float, face: float) -> tuple[Decimal, Decimal, Decimal]:
    """(principal, accrued, total) cash for ``face`` nominal, each rounded to the paisa.

    total == principal + accrued exactly (Decimal addition), as on a contract note.
    """
    nominal = quantize(face, CASH_DP)
    principal = (quantize(clean_per_100, PRICE_DP) * nominal / 100).quantize(_CASH_Q, rounding=ROUND_HALF_EVEN)
    acc = (quantize(accrued_per_100, PRICE_DP) * nominal / 100).quantize(_CASH_Q, rounding=ROUND_HALF_EVEN)
    return principal, acc, principal + acc
