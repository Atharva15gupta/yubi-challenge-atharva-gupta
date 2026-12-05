# Yubi Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput pricing engine for fixed-rate and zero-coupon
bonds. It handles real term-sheet conventions (6 day counts, holiday calendars,
short and long first coupons, end-of-month rolls, record-date / ex-coupon
windows), prices from **clean price, yield or z-spread**, produces full risk,
and generates **size-aware bid/ask quotes with the price elasticity of demand**.

The core math is verified for exact numerical parity against **QuantLib**, and
**96 automated tests** (unit, property-based invariants, parity, end-to-end)
run as a gate inside the Docker build.

---

## One-command run

```bash
make run
```

This is equivalent to `docker build -t yubi-bond-engine:1.0.0 . && docker run --rm yubi-bond-engine:1.0.0`.

What it does (about 30 s locally, well under the 3-minute budget):

1. **Build**: installs hash-pinned wheels, then runs the full test suite. A failing invariant fails the build.
2. **Sample run**: prices the shipped dataset `data/sample/` (300 bonds, 2,000 quotes).
3. **Out-of-sample stress**: generates a fresh seeded universe (20k bonds, 100k quotes, 1% deliberately corrupted rows) and prices it.
4. **Benchmark**: compares the scalar reference against the vectorised batch path (latency percentiles, throughput, speed-up, parity error).

Other commands:

| Command | Purpose |
|---|---|
| `make test` | Re-run the suite verbosely inside the image |
| `make export` | Same as `run`, but writes CSV results and `benchmark.json` to `./out` |
| `make local-install local-test local-run` | Install, test and run without Docker (Python 3.12) |
| `python -m bondengine run --data <dir> --out <csv>` | Price your own dataset (schemas below) |
| `python -m bondengine generate --out <dir> --bonds N --quotes M --seed S` | Generate a synthetic dataset |
| `python -m bondengine bench` | Run the stand-alone benchmark |

---

## Architecture and execution flow

```
 bonds.csv ─► marketdata.parse_bond ─► FixedRateBond (validated term sheet)
                                            │  cached: schedule, coupons, BondLeg arrays
 holidays.csv ─► CalendarRegistry ──────────┘
 quotes.csv ─► marketdata.parse_quote ─┐
 curve.csv  ─► ZeroCurve               │
                                       ▼
                       engine.PricingEngine.run
   per row:  validate ─► resolve bond + settlement (T+n business days) ─► flows.build_flows ─► FlowSet
             any BondEngineError ─► row REJECTED with error code (never aborts the run)
                                       │
                                       ▼
                         batch.FlowMatrix  (CSR: flat cash flows + row pointers)
   vectorised: target dirty price ─► YTM (log-Newton) ─► z-spread ─► risk ─► sized bid/ask + elasticity
                                       │
                                       ▼
            money: fixed-dp rounding, Decimal cash ─► results.csv (+ SHA-256 of output)
```

| Module | Responsibility |
|---|---|
| `daycount.py` | 30/360 (Bond basis), 30E/360, ACT/360, ACT/365F, ACT/ACT-ISDA, ACT/ACT-ICMA (with notional periods for stubs) |
| `calendars.py` | Holiday calendars; Following, Modified Following and Preceding adjustment; T+n settlement |
| `schedule.py` | Coupon dates rolled backward from maturity with no day drift; short and long front stubs; end-of-month rule |
| `bond.py` | Validated term sheet; cached schedule, coupons and settlement-independent `BondLeg` arrays |
| `flows.py` | `FlowSet`: accrued interest (including negative ex-coupon accrued), remaining flows, ICMA discount exponents |
| `pricing.py` | Scalar reference: price/yield, z-spread, analytic risk, safeguarded log-Newton solver |
| `batch.py` | CSR-vectorised versions of every kernel; must match the scalar reference to 1e-9 |
| `curve.py` | Zero curve: continuously compounded, linear on zero rate, flat extrapolation |
| `liquidity.py` | Square-root market-impact quotes, demand elasticity, maximum size for a given price concession |
| `money.py` | Deterministic rounding; settlement amounts computed exactly in `Decimal` from published prices |
| `engine.py` | Row isolation, vectorised pipeline, deterministic CSV output |
| `datagen.py`, `bench.py`, `cli.py` | Seeded data generator, benchmarks, command-line interface |

## Conventions

- **Yield**: compounded at the coupon frequency (street / ICMA convention).
  `P = Σ CFⱼ (1+y/f)^-tⱼ`. The exponent `tⱼ` counts coupon periods: the ICMA fraction of the current period still to run, plus 1 per later regular period and the ICMA length of each stub.
- **Accrual** uses unadjusted dates. **Payment** dates are business-day adjusted. Curve discounting uses ACT/365F time to the adjusted payment date.
- **Ex-coupon / record date**: if settlement falls within `ex_coupon_days` of the coupon date, the buyer does not receive that coupon and accrued interest is negative.
- **Admissible solutions**: yield and z-spread must lie in [-20%, +100%]. Anything outside is rejected, never clamped.

## Input schemas (CSV with header)

| File | Columns (`[ ]` = optional) |
|---|---|
| `bonds.csv` | `bond_id, issue_date, maturity_date, coupon_pct, frequency(1/2/4/12), day_count, [first_coupon_date], [eom Y/N], [bdc], [calendar], [redemption=100], [ex_coupon_days=0], [settlement_days=1]` |
| `quotes.csv` | `quote_id, bond_id, trade_date, [settlement_date], quote_type(CLEAN_PRICE/YIELD/ZSPREAD), quote_value, size_face, [base_half_spread_bps], [yield_vol_bps], [adv_face]` |
| `curve.csv` | `tenor_years, zero_rate_pct` (continuously compounded) |
| `holidays.csv` | `calendar, date` |

Dates are ISO `YYYY-MM-DD`. Units: prices per 100 face, `coupon_pct` and `YIELD` in percent, `ZSPREAD` in basis points.

**Output** (`results.csv`): one row per input row, in input order. Columns: `status` (PRICED/REJECTED), `error_code`, clean / accrued / dirty price, YTM, z-spread, Macaulay and modified duration, convexity, DV01, yield elasticity, impact, bid/ask clean, demand elasticity, principal, accrued cash, settlement amount.

## Tests (`tests/`, 96 tests, about 10 s)

| File | What it proves |
|---|---|
| `test_daycount.py` | ISDA/ICMA published reference values for every convention |
| `test_schedule.py` | Stubs, end-of-month, no day drift, business-day adjustment; property test that the schedule tiles the bond's life exactly |
| `test_pricing.py` | Closed-form annuity, textbook values, G-Sec accrued interest, ex-coupon, finite-difference risk, rejection of unreachable inputs |
| `test_quantlib_parity.py` | 300 random bonds compared with QuantLib: accrued, coupons, clean price, yield (1e-9) |
| `test_invariants.py` | Hypothesis properties: price↔yield round trip, monotonicity, convexity > 0, accrued bounds, cash-flow conservation, coupon-date continuity, z-spread round trip |
| `test_parity.py` | Batch equals scalar; a row's result is independent of the other rows in its batch; unreachable rows are flagged, not clamped |
| `test_liquidity_money.py` | bid ≤ mid ≤ ask, quotes monotone in size, square-root law, analytic elasticity, impact inversion, exact cash additivity |
| `test_engine.py` | One output row per input; bad rows cannot change good rows; byte-identical reruns; full consistency of the shipped sample |

Hypothesis runs **derandomised**, so every CI run explores the same examples and verdicts are reproducible.

## Benchmark (latest local run)

Windows 11, 16 logical CPUs, Python 3.12.10, numpy 2.2.6, single thread. Workload: 99,145 quotes on 19,798 bonds, 2.32M cash flows.

| Path | Result |
|---|---|
| Scalar YTM + full risk, per bond | p50 15.7 µs · p99 509 µs · p99.9 814 µs · 22k bonds/s |
| Batch YTM + full risk | 195k bonds/s (8.7× scalar), max yield deviation from the true yield 1.7e-11 |
| Batch reprice on a market tick (cash flows cached) | 2.3M bonds/s |
| End-to-end engine (validate → price → risk → quotes → rounded output) | 17.4k quotes/s |

The pipeline writes the full figures to `out/benchmark.json`.
