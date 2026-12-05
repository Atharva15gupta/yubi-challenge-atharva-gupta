"""Micro/macro benchmarks: scalar reference vs vectorised batch path."""

from __future__ import annotations

import json
import os
import platform
import random
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from .batch import FlowMatrix
from .calendars import CalendarRegistry
from .datagen import generate
from .engine import PricingEngine
from .errors import BondEngineError
from .flows import build_flows
from .marketdata import load_bonds, load_curve, load_quotes
from .pricing import clean_from_yield, risk_from_yield, yield_from_clean


def _pct(xs: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(xs), p))


def _load(d: Path):
    cals = CalendarRegistry.from_csv(d / "holidays.csv")
    bonds, _ = load_bonds(d / "bonds.csv", cals)
    return bonds, load_curve(d / "curve.csv"), load_quotes(d / "quotes.csv")


def run_benchmark(
    n_quotes: int = 100_000,
    n_bonds: int = 20_000,
    seed: int = 42,
    scalar_sample: int = 3_000,
    repeats: int = 3,
    data_dir: Path | None = None,
) -> dict:
    """Benchmark on ``data_dir`` if given (rejected rows are skipped), else on a fresh seeded universe."""
    t = time.perf_counter()
    if data_dir is not None:
        bonds, curve, parsed = _load(data_dir)
    else:
        with tempfile.TemporaryDirectory() as td:
            generate(Path(td), n_bonds=n_bonds, n_quotes=n_quotes, seed=seed, corrupt_frac=0.0)
            bonds, curve, parsed = _load(Path(td))
    gen_s = time.perf_counter() - t

    # ---- end-to-end engine ---------------------------------------------------
    engine = PricingEngine(bonds, curve)
    e2e = []
    for _ in range(repeats):
        t = time.perf_counter()
        rows, stats = engine.run(parsed)
        e2e.append(time.perf_counter() - t)
    e2e_s = statistics.median(e2e)

    # ---- isolate the numeric kernels on a common workload --------------------
    rng = random.Random(seed)
    flows = []
    for _, _, q in parsed:
        b = bonds.get(getattr(q, "bond_id", None))
        if b is None:
            continue
        try:
            flows.append(build_flows(b, engine.settlement_for(b, q)))
        except BondEngineError:
            continue
    ys = np.array([rng.uniform(0.045, 0.14) for _ in flows])
    cleans = np.array([clean_from_yield(fs, y) for fs, y in zip(flows, ys, strict=True)])

    # scalar: per-bond latency of (clean -> YTM -> full risk)
    sample = rng.sample(range(len(flows)), min(scalar_sample, len(flows)))
    lat_us = []
    for i in sample:
        t = time.perf_counter_ns()
        y = yield_from_clean(flows[i], float(cleans[i]))
        risk_from_yield(flows[i], y)
        lat_us.append((time.perf_counter_ns() - t) / 1e3)
    scalar_tput = 1e6 / statistics.mean(lat_us)

    # batch: same work for all N at once
    t = time.perf_counter()
    fm = FlowMatrix(flows)
    pack_s = time.perf_counter() - t
    batch_times = []
    for _ in range(repeats):
        t = time.perf_counter()
        y_fit, _ = fm.yield_from_clean(cleans)
        fm.risk_from_yield(y_fit)
        batch_times.append(time.perf_counter() - t)
    batch_s = statistics.median(batch_times)
    max_err = float(np.nanmax(np.abs(y_fit - ys)))

    # market-tick reprice: yields move, cash flows are cached
    tick_times = []
    for k in range(repeats):
        t = time.perf_counter()
        fm.dirty_from_yield(ys + 1e-4 * (k + 1))
        tick_times.append(time.perf_counter() - t)
    tick_s = statistics.median(tick_times)

    n = len(flows)
    return {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "seed": seed,
        },
        "workload": {
            "n_quotes": n,
            "n_bonds": len(bonds),
            "total_cashflows": fm.nnz,
            "max_cashflows_per_bond": fm.max_flows,
            "data_prep_s": round(gen_s, 3),
        },
        "end_to_end": {
            "median_s": round(e2e_s, 4),
            "quotes_per_s": round(n / e2e_s),
            "stage_ms": {k: round(v, 1) for k, v in stats.timings_ms.items()},
            "priced": stats.n_priced,
            "rejected": stats.n_rejected,
        },
        "scalar_ytm_plus_risk": {
            "sample": len(sample),
            "p50_us": round(_pct(lat_us, 50), 2),
            "p99_us": round(_pct(lat_us, 99), 2),
            "p999_us": round(_pct(lat_us, 99.9), 2),
            "bonds_per_s": round(scalar_tput),
        },
        "batch_ytm_plus_risk": {
            "pack_s": round(pack_s, 4),
            "median_s": round(batch_s, 4),
            "bonds_per_s": round(n / batch_s),
            "speedup_vs_scalar": round((n / batch_s) / scalar_tput, 1),
            "max_abs_yield_error": max_err,
        },
        "batch_tick_reprice": {"median_s": round(tick_s, 4), "bonds_per_s": round(n / tick_s)},
    }


def print_report(r: dict) -> None:
    print("\n=== Benchmark ===")
    print(json.dumps(r, indent=2))
