"""Typed error hierarchy.

Every failure the engine can raise on bad *input* is a subclass of
``BondEngineError`` so the batch engine can isolate it to a single row
(status=REJECTED) instead of aborting the whole run.
"""


class BondEngineError(Exception):
    """Base class for all domain errors."""

    code = "ENGINE_ERROR"


class InvalidTermSheet(BondEngineError):
    """The bond's static data is inconsistent (dates, conventions, coupon)."""

    code = "INVALID_TERM_SHEET"


class InvalidMarketData(BondEngineError):
    """A quote / curve point is malformed or economically impossible."""

    code = "INVALID_MARKET_DATA"


class PricingError(BondEngineError):
    """The pricing problem has no valid solution (e.g. yield out of range)."""

    code = "PRICING_ERROR"
