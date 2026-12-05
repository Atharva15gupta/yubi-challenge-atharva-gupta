# Yubi Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput pricing engine for fixed-rate bonds: bullet,
zero-coupon and **amortizing (sinking-fund)**. It handles real term-sheet
conventions: 6 day counts, holiday calendars, short and long coupons at the
**front and back** of the schedule, end-of-month rolls, and record-date /
ex-coupon windows. It **bootstraps the discount curve from market quotes**
(par yields or traded bond prices) and prices from **clean price, yield or
z-spread**. It produces full risk and **size-aware bid/ask quotes with the
price elasticity of demand**.

The core math is verified for exact numerical parity against **QuantLib**. The
Docker build fails unless lint (ruff), types (mypy) and **126 automated tests**
(unit, property-based invariants, parity, end-to-end) all pass.

---

## One-command run

```bash
make run
```

This is equivalent to `docker build -t yubi-bond-engine:1.0.0 . && docker run --rm yubi-bond-engine:1.0.0`.

What it does (77 s end to end on a GitHub-hosted runner, well under the 3-minute budget):

1. **Build**: a verification stage installs the hash-pinned toolchain and runs ruff, mypy and the full test suite. The production stage then ships **numpy only**. A failing check fails the build.
2. **Sample run**: prices the shipped dataset `data/sample/` (300 bonds, 2,000 quotes).
3. **Out-of-sample stress**: generates a fresh seeded universe (20k bonds, 100k quotes, 1% deliberately corrupted rows) and prices it.
4. **Benchmark**: compares the scalar reference against the vectorised batch path (latency percentiles, throughput, speed-up, parity error).

Other commands:

| Command | Purpose |
|---|---|
| `make test` | Re-run the suite verbosely inside the image |
| `make export` | Same as `run`, but writes CSV results and `benchmark.json` to `./out` |
| `make local-install local-test local-lint local-run` | Install, test, lint and run without Docker (Python 3.12) |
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
 curve.csv | par_curve.csv ─► ZeroCurve (bootstrapped) │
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
| `schedule.py` | Coupon dates rolled backward from an anchor with no day drift; short and long **front and back** stubs; end-of-month rule |
| `bond.py` | Validated term sheet including **sinking-fund amortization**; cached schedule, notionals, coupons, principal and settlement-independent `BondLeg` arrays |
| `flows.py` | `FlowSet`: accrued interest (including negative ex-coupon accrued), remaining flows, ICMA discount exponents |
| `pricing.py` | Scalar reference: price/yield, z-spread, analytic risk, safeguarded log-Newton solver |
| `batch.py` | CSR-vectorised versions of every kernel; must match the scalar reference to 1e-9 |
| `curve.py` | Zero curve (continuously compounded, linear on zero rate, flat extrapolation) and **sequential bootstrapping** from par yields or bond prices |
| `liquidity.py` | Square-root market-impact quotes, demand elasticity, maximum size for a given price concession |
| `money.py` | Deterministic rounding; settlement amounts computed exactly in `Decimal` from published prices |
| `engine.py` | Row isolation, vectorised pipeline, deterministic CSV output |
| `datagen.py`, `bench.py`, `cli.py` | Seeded data generator, benchmarks, command-line interface |

## Conventions

- **Yield**: compounded at the coupon frequency (street / ICMA convention).
  `P = Σ CFⱼ (1+y/f)^-tⱼ`. The exponent `tⱼ` counts coupon periods: the ICMA fraction of the current period still to run, plus 1 per later regular period and the ICMA length of each stub.
- **Accrual** uses unadjusted dates. **Payment** dates are business-day adjusted. Curve discounting uses ACT/365F time to the adjusted payment date.
- **Ex-coupon / record date**: if settlement falls within `ex_coupon_days` of the coupon date, the buyer does not receive that coupon (or a sinking instalment due that day), and accrued interest is negative.
- **Amortizing bonds**: coupons accrue on the notional outstanding in each period. Prices and accrued are quoted **per 100 of current face** (the market / QuantLib convention), and the output's `factor` column shows outstanding ÷ original face.
- **Back stubs**: `last_regular_date` anchors the coupon grid. The final period's ICMA notional periods roll *forward* from that anchor.
- **Curve bootstrapping**: each instrument fixes the zero rate at its maturity so that it reprices exactly; earlier pillars are never disturbed. The short end (up to one coupon period) is money-market simple interest. Inconsistent quotes are rejected rather than producing a curve with arbitrage.
- **Admissible solutions**: yield and z-spread must lie in [-20%, +100%]. Anything outside is rejected, never clamped.

## Input schemas (CSV with header)

| File | Columns (`[ ]` = optional) |
|---|---|
| `bonds.csv` | `bond_id, issue_date, maturity_date, coupon_pct, frequency(1/2/4/12), day_count, [first_coupon_date], [eom Y/N], [bdc], [calendar], [redemption=100], [ex_coupon_days=0], [settlement_days=1], [last_regular_date], [amortization]`, where `amortization` is e.g. `2030-02-06:25\|2031-02-06:25` (date:% of original face) |
| `quotes.csv` | `quote_id, bond_id, trade_date, [settlement_date], quote_type(CLEAN_PRICE/YIELD/ZSPREAD), quote_value, size_face, [base_half_spread_bps], [yield_vol_bps], [adv_face]` |
| `curve.csv` | `tenor_years, zero_rate_pct` (continuously compounded), **or** |
| `par_curve.csv` | `tenor_years, par_yield_pct, [frequency=2]`, bootstrapped into a zero curve |
| `holidays.csv` | `calendar, date` |

Dates are ISO `YYYY-MM-DD`. Units: prices per 100 face, `coupon_pct` and `YIELD` in percent, `ZSPREAD` in basis points.

**Output** (`results.csv`): one row per input row, in input order. Columns: `status` (PRICED/REJECTED), `error_code`, `factor`, clean / accrued / dirty price, YTM, z-spread, Macaulay and modified duration, convexity, DV01, yield elasticity, impact, bid/ask clean, demand elasticity, principal, accrued cash, settlement amount.

## Tests (`tests/`, 126 tests, about 15 s) and static checks

| File | What it proves |
|---|---|
| `test_daycount.py` | ISDA/ICMA published reference values for every convention |
| `test_schedule.py` | Front and back stubs, end-of-month, no day drift, business-day adjustment; property test that the schedule tiles the bond's life exactly |
| `test_pricing.py` | Closed-form annuity, textbook values, G-Sec accrued interest, ex-coupon, finite-difference risk, amortizing bonds at par / factor / record date, rejection of bad inputs |
| `test_curve.py` | Bootstrap reprices every par instrument exactly on random curve shapes; flat-curve closed form; bond-price round trip; inconsistent curves rejected |
| `test_quantlib_parity.py` | 400 random bullet and amortizing bonds with front and back stubs, compared with QuantLib (including `AmortizingFixedRateBond`): accrued, coupons, redemptions, clean price, yield (1e-9). One deliberate divergence is documented: QuantLib's stub reference period drifts on day-29–31 coupon cycles. |
| `test_invariants.py` | Hypothesis properties: price↔yield round trip, monotonicity, convexity > 0, accrued bounds, cash-flow conservation, coupon-date continuity, z-spread round trip |
| `test_parity.py` | Batch equals scalar; a row's result is independent of the other rows in its batch; unreachable rows are flagged, not clamped |
| `test_liquidity_money.py` | bid ≤ mid ≤ ask, quotes monotone in size, square-root law, analytic elasticity, impact inversion, exact cash additivity |
| `test_engine.py` | One output row per input; bad rows cannot change good rows; byte-identical reruns; full consistency of the shipped sample |

Hypothesis runs **derandomised**, so every CI run explores the same examples and verdicts are reproducible. Static checks: `ruff check`, `ruff format --check` and `mypy` (all clean); `zip(..., strict=True)` is used wherever paired sequences must match in length.

## Benchmark

Measured on every CI run on a GitHub-hosted Linux runner (4 vCPU), inside the Docker image: Python 3.12.10, numpy 2.2.6, single thread. Workload: 99,138 quotes on 19,799 bonds, 2.35M cash flows. The figures are posted as annotations on each run in the Actions tab.

| Path | Result |
|---|---|
| Full `make run`: build, lint, types, 126 tests, sample + stress run, benchmark | 77 s |
| Scalar YTM + full risk, per bond | p50 22 µs · p99 542 µs · 17k bonds/s |
| Batch YTM + full risk | 719k bonds/s (42× scalar), max yield deviation from the true yield 1.6e-11 |
| Batch reprice on a market tick (cash flows cached) | 10.3M bonds/s |
| End-to-end engine (validate → price → risk → quotes → rounded output) | 17.3k quotes/s |

The pipeline writes the full figures to `out/benchmark.json`.
