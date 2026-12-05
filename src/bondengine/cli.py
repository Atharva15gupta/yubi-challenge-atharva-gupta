"""Command line interface.

python -m bondengine run      --data data/sample --out out/results.csv
python -m bondengine generate --out data/stress --bonds 20000 --quotes 100000 --seed 7
python -m bondengine bench    --quotes 100000
python -m bondengine pipeline           # what `make run` / `docker run` executes
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .calendars import CalendarRegistry
from .datagen import generate
from .engine import PricingEngine, write_results
from .marketdata import load_bonds, load_curve, load_quotes


def cmd_run(data: Path, out: Path, quiet: bool = False) -> int:
    t0 = time.perf_counter()
    cals = CalendarRegistry.from_csv(data / "holidays.csv")
    bonds, bond_errors = load_bonds(data / "bonds.csv", cals)
    curve = load_curve(data / "curve.csv")
    parsed = load_quotes(data / "quotes.csv")
    t_load = time.perf_counter() - t0

    rows, stats = PricingEngine(bonds, curve).run(parsed)
    stats.output_sha256 = write_results(rows, out)
    if bond_errors:
        errs = out.with_name(out.stem + "_bond_errors.csv")
        errs.write_text(
            "row,bond_id,error_code,error\n"
            + "".join(f'{e.row},{e.key},{e.code},"{e.message}"\n' for e in bond_errors),
            encoding="utf-8",
        )
    total = time.perf_counter() - t0
    summary = {
        "data": str(data),
        "output": str(out),
        "bonds_loaded": len(bonds),
        "bonds_rejected": len(bond_errors),
        "quotes_in": stats.n_input,
        "quotes_priced": stats.n_priced,
        "quotes_rejected": stats.n_rejected,
        "rejects_by_code": stats.rejects_by_code,
        "timings_ms": {
            "load": round(t_load * 1e3, 1),
            **{k: round(v, 1) for k, v in stats.timings_ms.items()},
            "total": round(total * 1e3, 1),
        },
        "output_sha256": stats.output_sha256,
    }
    if not quiet:
        print(json.dumps(summary, indent=2))
    return 0


def cmd_pipeline(args) -> int:
    print(">>> [1/3] pricing shipped sample data (data/sample)")
    cmd_run(Path("data/sample"), Path("out/sample_results.csv"))
    print("\n>>> [2/3] out-of-sample stress: fresh seeded universe (20k bonds / 100k quotes, 1% corrupted rows)")
    stress = Path("out/stress_data")
    generate(stress, n_bonds=20_000, n_quotes=100_000, seed=args.seed, corrupt_frac=0.01)
    cmd_run(stress, Path("out/stress_results.csv"))
    print("\n>>> [3/3] benchmark: scalar reference vs vectorised batch")
    from .bench import print_report, run_benchmark

    report = run_benchmark(seed=args.seed, repeats=1, data_dir=stress)
    Path("out").mkdir(exist_ok=True)
    Path("out/benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_report(report)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bondengine", description="Deterministic bond pricing engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="price a quotes file")
    r.add_argument("--data", type=Path, default=Path("data/sample"))
    r.add_argument("--out", type=Path, default=Path("out/results.csv"))

    g = sub.add_parser("generate", help="generate a seeded synthetic dataset")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--bonds", type=int, default=2_000)
    g.add_argument("--quotes", type=int, default=10_000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--corrupt", type=float, default=0.01)

    b = sub.add_parser("bench", help="benchmark scalar vs batch")
    b.add_argument("--quotes", type=int, default=100_000)
    b.add_argument("--bonds", type=int, default=20_000)
    b.add_argument("--seed", type=int, default=42)

    pl = sub.add_parser("pipeline", help="sample run + stress run + benchmark")
    pl.add_argument("--seed", type=int, default=20261206)

    args = p.parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args.data, args.out)
    if args.cmd == "generate":
        generate(args.out, args.bonds, args.quotes, args.seed, args.corrupt)
        print(f"wrote dataset to {args.out}")
        return 0
    if args.cmd == "bench":
        from .bench import print_report, run_benchmark

        print_report(run_benchmark(args.quotes, args.bonds, args.seed))
        return 0
    if args.cmd == "pipeline":
        return cmd_pipeline(args)
    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
