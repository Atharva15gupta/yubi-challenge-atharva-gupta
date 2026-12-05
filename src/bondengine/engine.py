"""End-to-end pricing pipeline.

    quotes ──► validate ──► resolve bond + settlement ──► FlowSet (per row)
                 │                                          │
                 └─► REJECTED rows (reason)                 ▼
                                                     FlowMatrix (N x M)
                                                            │
       vectorised: target dirty ─► YTM ─► z-spread ─► risk ─► sized bid/ask
                                                            │
                                     Decimal quantisation ─► results.csv

Guarantees: one output row per input row, in input order; a bad row can only
ever reject itself; identical inputs produce byte-identical output.
"""

from __future__ import annotations

import csv
import hashlib
import io
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from .batch import FlowMatrix
from .bond import FixedRateBond
from .curve import ZeroCurve
from .errors import BondEngineError, InvalidMarketData, PricingError
from .flows import FlowSet, build_flows
from .liquidity import LiquidityParams, batch_sized_quotes
from .marketdata import Quote, QuoteType
from .money import CASH_DP, PRICE_DP, YIELD_DP, consideration, fmt
from .pricing import YIELD_HI, YIELD_LO

OUTPUT_COLUMNS = [
    "quote_id",
    "bond_id",
    "status",
    "error_code",
    "error",
    "settlement_date",
    "quote_type",
    "quote_value",
    "factor",
    "clean_price",
    "accrued",
    "dirty_price",
    "ytm_pct",
    "zspread_bps",
    "macaulay_dur",
    "modified_dur",
    "convexity",
    "dv01",
    "yield_elasticity",
    "size_face",
    "impact_bps",
    "bid_clean",
    "ask_clean",
    "demand_elasticity",
    "principal",
    "accrued_cash",
    "settlement_amount",
]


@dataclass
class RunStats:
    n_input: int = 0
    n_priced: int = 0
    n_rejected: int = 0
    rejects_by_code: dict[str, int] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    output_sha256: str = ""


def _reject(row_no: int, raw: dict, code: str, msg: str) -> dict:
    out = {c: "" for c in OUTPUT_COLUMNS}
    out.update(
        quote_id=(raw.get("quote_id") or "").strip() or f"row{row_no}",
        bond_id=(raw.get("bond_id") or "").strip(),
        status="REJECTED",
        error_code=code,
        error=msg,
    )
    return out


class PricingEngine:
    def __init__(self, bonds: dict[str, FixedRateBond], curve: ZeroCurve | None = None, impact_coeff: float = 1.0):
        self.bonds = bonds
        self.curve = curve
        self.eta = impact_coeff

    def settlement_for(self, bond: FixedRateBond, q: Quote) -> date:
        if q.settlement_date is not None:
            return q.settlement_date
        return bond.calendar.add_business_days(q.trade_date, bond.settlement_days)

    def run(self, parsed: list[tuple[int, dict, Quote | BondEngineError]]) -> tuple[list[dict], RunStats]:
        stats = RunStats(n_input=len(parsed))
        t0 = time.perf_counter()
        results: list[dict | None] = [None] * len(parsed)
        valid_idx: list[int] = []
        quotes: list[Quote] = []
        flows: list[FlowSet] = []

        # ---- 1. per-row validation and cash-flow construction ---------------
        for i, (row_no, raw, q) in enumerate(parsed):
            if isinstance(q, BondEngineError):
                results[i] = _reject(row_no, raw, q.code, str(q))
                continue
            bond = self.bonds.get(q.bond_id)
            if bond is None:
                results[i] = _reject(row_no, raw, "UNKNOWN_BOND", f"no valid term sheet for bond_id {q.bond_id!r}")
                continue
            try:
                if q.quote_type is QuoteType.ZSPREAD and self.curve is None:
                    raise InvalidMarketData("ZSPREAD quote requires a discount curve")
                if q.quote_type is QuoteType.YIELD and not (YIELD_LO < q.value / 100.0 < YIELD_HI):
                    raise PricingError(f"yield {q.value}% outside admissible range")
                LiquidityParams(q.base_half_spread_bps, q.yield_vol_bps, q.adv_face, self.eta)
                fs = build_flows(bond, self.settlement_for(bond, q))
            except BondEngineError as e:
                results[i] = _reject(row_no, raw, e.code, str(e))
                continue
            valid_idx.append(i)
            quotes.append(q)
            flows.append(fs)
        t1 = time.perf_counter()

        # ---- 2. vectorised analytics -----------------------------------------
        if flows:
            fm = FlowMatrix(flows)
            qtype = np.array([q.quote_type.value for q in quotes])
            val = np.array([q.value for q in quotes], dtype=np.float64)
            is_y = qtype == QuoteType.YIELD.value
            is_p = qtype == QuoteType.CLEAN_PRICE.value
            is_z = qtype == QuoteType.ZSPREAD.value

            y_in = np.where(is_y, val / 100.0, 0.0)
            dirty = np.where(is_p, val + fm.accrued, np.nan)
            dirty = np.where(is_y, fm.dirty_from_yield(y_in), dirty)
            if self.curve is not None and is_z.any():
                dirty = np.where(is_z, fm.dirty_from_curve(self.curve, np.where(is_z, val / 1e4, 0.0)), dirty)

            ytm, ok = fm.yield_from_dirty(dirty)
            ytm = np.where(is_y, y_in, ytm)
            ok = np.where(is_y, np.isfinite(dirty) & (dirty > 0), ok)

            if self.curve is not None:
                zs, zok = fm.zspread_from_dirty(self.curve, np.where(ok, dirty, 1.0))
                zs = np.where(is_z, val / 1e4, np.where(zok & ok, zs, np.nan))
            else:
                zs = np.full(fm.n, np.nan)

            safe_y = np.where(ok, ytm, 0.0)
            risk = fm.risk_from_yield(safe_y)
            size = np.array([q.size_face for q in quotes])
            liq = batch_sized_quotes(
                fm,
                safe_y,
                np.array([q.base_half_spread_bps for q in quotes]),
                np.array([q.yield_vol_bps for q in quotes]),
                np.array([q.adv_face for q in quotes]),
                size,
                self.eta,
            )
            t2 = time.perf_counter()

            # ---- 3. quantise + assemble --------------------------------------
            for j, i in enumerate(valid_idx):
                row_no, raw, _ = parsed[i]
                q = quotes[j]
                fs = flows[j]
                if not ok[j]:
                    results[i] = _reject(row_no, raw, PricingError.code, "price/yield outside admissible range")
                    continue
                clean = dirty[j] - fs.accrued
                principal, acc_cash, total = consideration(clean, fs.accrued, q.size_face)
                results[i] = {
                    "quote_id": q.quote_id,
                    "bond_id": q.bond_id,
                    "status": "PRICED",
                    "error_code": "",
                    "error": "",
                    "settlement_date": fs.settlement.isoformat(),
                    "quote_type": q.quote_type.value,
                    "quote_value": raw.get("quote_value", "").strip(),
                    "factor": fmt(fs.factor, 6),
                    "clean_price": fmt(clean, PRICE_DP),
                    "accrued": fmt(fs.accrued, PRICE_DP),
                    "dirty_price": fmt(dirty[j], PRICE_DP),
                    "ytm_pct": fmt(ytm[j] * 100.0, YIELD_DP),
                    "zspread_bps": fmt(zs[j] * 1e4, 4),
                    "macaulay_dur": fmt(risk.macaulay_duration[j], 6),
                    "modified_dur": fmt(risk.modified_duration[j], 6),
                    "convexity": fmt(risk.convexity[j], 6),
                    "dv01": fmt(risk.dv01[j], 8),
                    "yield_elasticity": fmt(risk.yield_elasticity[j], 6),
                    "size_face": fmt(q.size_face, CASH_DP),
                    "impact_bps": fmt(liq["impact_bps"][j], 4),
                    "bid_clean": fmt(liq["bid_dirty"][j] - fs.accrued, PRICE_DP),
                    "ask_clean": fmt(liq["ask_dirty"][j] - fs.accrued, PRICE_DP),
                    "demand_elasticity": fmt(liq["demand_elasticity"][j], 4),
                    "principal": str(principal),
                    "accrued_cash": str(acc_cash),
                    "settlement_amount": str(total),
                }
        else:
            t2 = t1
        t3 = time.perf_counter()

        rows = [r for r in results if r is not None]
        assert len(rows) == len(parsed), "invariant: one output row per input row"
        for r in rows:
            if r["status"] == "PRICED":
                stats.n_priced += 1
            else:
                stats.n_rejected += 1
                stats.rejects_by_code[r["error_code"]] = stats.rejects_by_code.get(r["error_code"], 0) + 1
        stats.timings_ms = {
            "validate_and_build_flows": (t1 - t0) * 1e3,
            "vectorised_analytics": (t2 - t1) * 1e3,
            "quantise_and_assemble": (t3 - t2) * 1e3,
        }
        return rows, stats


def write_results(rows: list[dict], path: Path) -> str:
    """Write CSV deterministically and return its SHA-256."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data = buf.getvalue().encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()
