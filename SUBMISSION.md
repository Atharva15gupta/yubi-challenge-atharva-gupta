**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Atharva Gupta
**Institution & Roll Identifier:** VIT | 23BAI11076
**GitHub Repository Link:** https://github.com/Atharva15gupta/yubi-challenge-atharva-gupta
**Target Commit Hash:** 48266b53950231017e0b1acc99be279b6fae99ee

## 1. Problem Definition
Price bonds **deterministically** at high throughput. Day counts, calendars, stub coupons, amortization, ex-coupon accrual, curve construction, price↔yield↔spread transforms and risk must all be exact. Prices must also reflect trade **size**: demand for illiquid credit is price-elastic.

## 2. Solution Approach
1. The desk supplies CSV files: term sheets (bullet, zero, sinking-fund), quotes (clean price, yield or z-spread, plus size), a par-yield or zero curve, and holidays.
2. `make run` returns, for each quote: clean/dirty price, YTM, z-spread, duration, convexity, DV01, size-adjusted bid/ask, demand elasticity and a paisa-exact settlement amount.
3. Bad rows are **rejected individually** with a reason code.

**Trade-offs:** float64 analytics (needed for vectorisation); cash computed in `Decimal` from *published* prices; out-of-range results rejected, never clamped.

## 3. User Interface
A CLI (`run | generate | bench | pipeline`) with a CSV contract. Each run prints a JSON summary with timings and output SHA-256.

## 4. Architecture & Technical Approach
- **Formulas.** `P = Σ CFⱼ(1+y/f)^-tⱼ`, where `tⱼ` is measured in ICMA coupon periods, so stubs are exact. Risk measures are analytic derivatives. Z-spread: `Σ CFⱼe^{-(r(tⱼ)+z)tⱼ}`.
- **Schedules.** Dates roll from an anchor (maturity, or the last regular date for back stubs), so there is no day drift. Periods carry ICMA notional periods, covering front and back stubs.
- **Amortization.** Coupons accrue on outstanding notional; prices are per 100 of current face (factor-adjusted, as in QuantLib).
- **Curve.** Sequential bootstrap: each par instrument or bond fixes one pillar and reprices exactly.
- **Elasticity.** Impact `= s₀ + η·σ_y·√(Q/ADV)`, with exact repricing at the shifted yield. `ε = P_bid/(Q·dP_bid/dQ) ≈ -2√(ADV/Q)/(D_mod·η·σ_y)`.
- **Data structures.** Per-bond legs are cached once; per-quote flows are a binary search plus slicing. The batch uses a **CSR layout**: a padded matrix wasted more than 90% of the work (1 to ~480 flows per bond). CSR was **24× faster** with byte-identical output.
- **Solver.** Newton on ln P, safeguarded by bisection: guaranteed convergence, 8 iterations where Newton on P needed 19.
- **Build.** Runtime image is numpy-only. The build fails unless ruff, mypy and all tests pass.

## 5. Invariants & Edge Conditions
126 tests, property-tested on random term sheets:
- Price↔yield and z-spread round-trip to 1e-9.
- P(y) is strictly decreasing; convexity and DV01 are positive and match finite differences.
- Accrued is in [0, coupon], or [−coupon, 0] when ex-coupon.
- Cash flows are conserved; principal is fully repaid.
- The bootstrapped curve reprices every input exactly.
- bid ≤ mid ≤ ask, monotone in size; principal + accrued equals the total exactly.
- Batch equals scalar; results are independent of batch composition; reruns are byte-identical.

Edge cases: 30/360 month-end rules, leap years, single-period stubs, final-period ex-coupon, sinking instalments inside the record window, fat-finger prices, arbitrage-inconsistent curves, NaN fields, unknown bonds.

## 6. Empirical Benchmarks
GitHub-hosted Linux runner (4 vCPU) inside the Docker image; Python 3.12.10, numpy 2.2.6, single thread. Seeded universe: 99k quotes, 19.8k bonds, 2.35M cash flows, 1% corrupted rows. Figures are published as annotations on every CI run.

| Metric | Value |
|---|---|
| `make run` (build + lint + tests + pipeline) | 77 s |
| Scalar YTM + risk | p50 22µs, p99 542µs |
| Batch YTM + risk | 719k bonds/s (42×), yield error 1.6e-11 |
| Tick reprice | 10.3M bonds/s |
| End-to-end | 17.3k quotes/s |
| QuantLib parity, 400 random bonds | ≤1e-9 |

## 7. Trade-offs & Scalability Limits
- Cached legs trade memory for O(log n) lookup; NumPy over Numba/C++ for reproducible builds.
- At 10× scale (1M quotes): Python row validation and CSV parsing dominate (~65%); kernels are single-threaded; 23M cash flows need ~0.6 GB.
- Remediation: Arrow columnar ingestion; caching flows per (bond, settlement); sharding by bond_id; Numba kernels; chunked streaming.

## 8. AI Assistance Audit Log
Tool: **Claude (Anthropic) via Claude Code.** I validated every change with tests and QuantLib.
1. **Wrong reference.** The AI chose QuantLib's `ActualActual(ISMA, schedule)`, which prices a single-period 3-month stub at 0.1406 instead of 90/365 = 0.2466. I switched to the per-coupon reference variant.
2. **Unsafe yield range.** With the AI's [-50%, 500%] range, a 0.0001 fat-finger price became a 270% yield. Fixed by narrowing to [-20%, 100%] and solving in log space.
3. **Crash near maturity.** The AI's ask yield fell below −100% days before maturity (found by Hypothesis). Fixed by clipping.
4. **Wasteful layout.** The AI's padded batch matrix wasted more than 90% of the work; replaced with CSR.
5. **Silent truncation.** The AI accepted ruff's auto-fix, which added `zip(strict=False)` and would hide length mismatches; I made them `strict=True`.
