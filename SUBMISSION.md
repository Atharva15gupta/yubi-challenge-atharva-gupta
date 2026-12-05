**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Atharva Gupta
**Institution & Roll Identifier:** VIT | 23BAI11076
**GitHub Repository Link:** https://github.com/Atharva15gupta/yubi-challenge-atharva-gupta
**Target Commit Hash:** 35629ebcdc19a8b02e04446ce074c0115e773fad

## 1. Problem Definition
Price bonds **deterministically** at high throughput. Day counts, calendars, stub coupons, ex-coupon accrued interest, price↔yield↔spread transforms and risk must all be exact. Prices must also reflect trade **size**: demand for illiquid credit is price-elastic.

## 2. Solution Approach
1. The desk supplies CSV files: term sheets, quotes (clean price, yield or z-spread, plus size), a zero curve and holidays.
2. `make run` returns, for each quote: clean/dirty price, YTM, z-spread, duration, convexity, DV01, size-adjusted bid/ask, demand elasticity and a paisa-exact settlement amount.
3. Bad rows are **rejected individually** with a reason code.

**Trade-offs:** float64 analytics (needed for vectorisation); cash computed in `Decimal` from *published* prices; out-of-range results rejected, never clamped.

## 3. User Interface
A CLI (`run | generate | bench | pipeline`) with a CSV contract. Each run prints a JSON summary with timings and output SHA-256.

## 4. Architecture & Technical Approach
- **Formulas.** `P = Σ CFⱼ(1+y/f)^-tⱼ`, where `tⱼ` is measured in ICMA coupon periods, so stubs are exact. Risk measures are analytic derivatives. Z-spread: `Σ CFⱼe^{-(r(tⱼ)+z)tⱼ}`.
- **Schedules.** Dates are rolled back from the maturity anchor, so there is no day drift. Periods carry ICMA notional periods, which handles long and short stubs.
- **Elasticity.** Impact `= s₀ + η·σ_y·√(Q/ADV)`, with exact repricing at the shifted yield. `ε = P_bid/(Q·dP_bid/dQ) ≈ -2√(ADV/Q)/(D_mod·η·σ_y)`.
- **Data structures.** Each bond's schedule, coupons and period lengths are cached once. Per-quote flows are a binary search plus array slicing. The batch uses a **CSR layout** (flat flows plus row pointers). A padded matrix wasted more than 90% of the work because flow counts range from 1 to about 480; CSR was **24× faster** with byte-identical output.
- **Solver.** Newton's method on ln P, safeguarded by bisection. It is guaranteed to converge, and needs 8 iterations where Newton on P needed 19.
- **Dependencies.** numpy only; tests add QuantLib and Hypothesis.

## 5. Invariants & Edge Conditions
Property-tested on random term sheets:
- Price↔yield and z-spread round-trip to 1e-9.
- P(y) is strictly decreasing; convexity and DV01 are positive and match finite differences.
- Accrued is in [0, coupon], or [−coupon, 0] when ex-coupon.
- Cash flows are conserved, and clean price is continuous across coupon dates.
- bid ≤ mid ≤ ask, monotone in size; principal + accrued equals the total exactly.
- Batch equals scalar, and results are independent of batch composition.
- One output row per input row; reruns are byte-identical.

Edge cases: 30/360 month-end rules, leap years, single-period stubs, final-period ex-coupon, coupon-date settlement, fat-finger prices, NaN fields, unknown bonds.

Runs are pure with immutable term sheets, so work shards freely.

## 6. Empirical Benchmarks
Windows 11, 16 logical CPUs, Python 3.12.10, numpy 2.2.6, single thread. Seeded universe: 99k quotes, 19.8k bonds, 2.32M cash flows, 1% corrupted rows.

| Metric | Value |
|---|---|
| Scalar YTM + risk | p50 15.7µs, p99 509µs |
| Batch YTM + risk | 195k bonds/s (8.7×), yield error 1.7e-11 |
| Tick reprice | 2.3M bonds/s |
| End-to-end | 17.4k quotes/s; `make run` ≈30s |
| QuantLib parity, 300 random bonds | ≤1e-9 |

## 7. Trade-offs & Scalability Limits
- Cached legs trade memory for O(log n) lookup; NumPy over Numba/C++ for reproducible builds.
- At 10× scale (1M quotes):
  - Python row validation and CSV parsing take about 65% of the time.
  - Kernels run single-threaded.
  - 23M cash flows need about 0.6 GB.
- Remediation:
  - Arrow columnar ingestion.
  - Cache flows per (bond, settlement), since most quotes share T+1.
  - Shard by bond_id across processes.
  - Numba kernels.
  - Chunked streaming.

## 8. AI Assistance Audit Log
Tool: **Claude (Anthropic) via Claude Code.** I validated every change with tests and QuantLib.
1. **Wrong reference.** The AI chose QuantLib's `ActualActual(ISMA, schedule)`, which prices a single-period 3-month stub coupon at 0.1406 instead of the ICMA 90/365 = 0.2466. I diagnosed it by comparing QuantLib variants against the rule, and switched to the per-coupon reference variant.
2. **Unsafe yield range.** With the AI's [-50%, 500%] range, a 0.0001 fat-finger price was reported as a 270% yield. Fixed by narrowing the range to [-20%, 100%] and solving in log space.
3. **Crash near maturity.** The AI's ask yield fell below −100% days before maturity, a crash found by Hypothesis. Fixed by clipping.
4. **Wasteful layout.** The AI's padded batch matrix wasted more than 90% of the work; replaced with CSR.
5. **Faulty test.** An AI-written test assumed one day equals one accrual day, which fails under 30/360 across 28 Feb → 1 Mar. Fixed with a convention-derived tolerance.
