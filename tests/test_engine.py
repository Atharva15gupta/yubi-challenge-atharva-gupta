"""End-to-end engine: isolation of bad rows, determinism, shipped sample data."""

import csv
import io
from pathlib import Path

import pytest

from bondengine.calendars import CalendarRegistry
from bondengine.cli import main
from bondengine.datagen import QUOTE_FIELDS, generate
from bondengine.engine import OUTPUT_COLUMNS, PricingEngine, write_results
from bondengine.marketdata import load_bonds, load_curve, load_quotes

ROOT = Path(__file__).resolve().parents[1]


def _engine(d: Path):
    cals = CalendarRegistry.from_csv(d / "holidays.csv")
    bonds, bond_errs = load_bonds(d / "bonds.csv", cals)
    return PricingEngine(bonds, load_curve(d / "curve.csv")), bond_errs


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("ds")
    generate(d, n_bonds=150, n_quotes=1500, seed=11, corrupt_frac=0.05)
    return d


def test_one_output_row_per_input_in_order(dataset):
    eng, _ = _engine(dataset)
    parsed = load_quotes(dataset / "quotes.csv")
    rows, stats = eng.run(parsed)
    assert len(rows) == len(parsed) == stats.n_input
    assert stats.n_priced + stats.n_rejected == stats.n_input
    assert stats.n_rejected > 0  # corrupted rows were injected
    for (row_no, raw, _), out in zip(parsed, rows, strict=True):
        assert out["quote_id"] == (raw["quote_id"] or f"row{row_no}")
        assert set(out) == set(OUTPUT_COLUMNS)
        if out["status"] == "REJECTED":
            assert out["error_code"] and out["error"]
        else:
            assert out["status"] == "PRICED" and out["clean_price"] and out["ytm_pct"]


def test_bad_rows_cannot_affect_good_rows(dataset, tmp_path):
    """Corrupting other rows must leave every originally-priced row byte-identical."""
    eng, _ = _engine(dataset)
    with open(dataset / "quotes.csv", newline="") as fh:
        raw_rows = list(csv.DictReader(fh))
    clean_parsed = load_quotes(dataset / "quotes.csv")
    base_rows, _ = eng.run(clean_parsed)

    poisoned = []
    for i, r in enumerate(raw_rows):
        poisoned.append(r)
        if i % 7 == 0:
            poisoned.append({**r, "quote_id": f"BAD{i}", "quote_value": "-1e308", "quote_type": "CLEAN_PRICE"})
            poisoned.append({**r, "quote_id": f"BAD{i}b", "size_face": "abc"})
    p = tmp_path / "q.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=QUOTE_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(poisoned)
    rows, _ = eng.run(load_quotes(p))
    by_id = {r["quote_id"]: r for r in rows}
    for r in base_rows:
        assert by_id[r["quote_id"]] == r
    assert all(by_id[r["quote_id"]]["status"] == "REJECTED" for r in rows if r["quote_id"].startswith("BAD"))


def test_byte_identical_output_across_runs(dataset, tmp_path):
    eng, _ = _engine(dataset)
    parsed = load_quotes(dataset / "quotes.csv")
    h1 = write_results(eng.run(parsed)[0], tmp_path / "a.csv")
    h2 = write_results(_engine(dataset)[0].run(load_quotes(dataset / "quotes.csv"))[0], tmp_path / "b.csv")
    assert h1 == h2


def test_generator_is_seed_deterministic(tmp_path):
    generate(tmp_path / "a", 50, 200, seed=3)
    generate(tmp_path / "b", 50, 200, seed=3)
    for f in ("bonds.csv", "quotes.csv", "par_curve.csv"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()


def test_priced_rows_are_internally_consistent(dataset):
    eng, _ = _engine(dataset)
    rows, _ = eng.run(load_quotes(dataset / "quotes.csv"))
    from decimal import Decimal

    for r in rows:
        if r["status"] != "PRICED":
            continue
        clean, acc, dirty = Decimal(r["clean_price"]), Decimal(r["accrued"]), Decimal(r["dirty_price"])
        assert abs(clean + acc - dirty) <= Decimal("0.000001")
        assert Decimal(r["bid_clean"]) <= clean <= Decimal(r["ask_clean"])
        assert Decimal(r["principal"]) + Decimal(r["accrued_cash"]) == Decimal(r["settlement_amount"])
        assert Decimal(r["modified_dur"]) > 0 and Decimal(r["convexity"]) > 0
        if r["quote_type"] == "CLEAN_PRICE":
            assert clean == Decimal(r["quote_value"]).quantize(Decimal("0.000001"))


def test_unknown_bond_and_missing_curve(tmp_path):
    from bondengine.datagen import BOND_FIELDS

    d = tmp_path
    (d / "bonds.csv").write_text(
        ",".join(BOND_FIELDS) + "\nGS2033,2023-02-06,2033-02-06,7.26,2,30/360,,N,F,WEEKEND,100,0,1\n"
    )
    (d / "quotes.csv").write_text(
        ",".join(QUOTE_FIELDS)
        + "\nq1,GS2033,2025-10-14,2025-10-15,CLEAN_PRICE,101.25,10000000,,,"
        + "\nq2,NOPE,2025-10-14,,YIELD,7,1000000,,,"
        + "\nq3,GS2033,2025-10-14,,ZSPREAD,50,1000000,,,"
        + "\nq4,GS2033,2025-10-14,2025-10-13,YIELD,7,1000000,,,\n"
    )
    eng, _ = _engine(d)
    rows, _ = eng.run(load_quotes(d / "quotes.csv"))
    st = {r["quote_id"]: (r["status"], r["error_code"]) for r in rows}
    assert st["q1"] == ("PRICED", "")
    assert st["q2"] == ("REJECTED", "UNKNOWN_BOND")
    assert st["q3"] == ("REJECTED", "INVALID_MARKET_DATA")  # no curve.csv supplied
    assert st["q4"] == ("REJECTED", "INVALID_MARKET_DATA")  # settles before trade
    q1 = next(r for r in rows if r["quote_id"] == "q1")
    assert q1["accrued"] == "1.391500"  # 7.26 * 69/360
    assert q1["settlement_amount"] == "10264150.00"


def test_shipped_sample_runs_via_cli(tmp_path):
    out = tmp_path / "res.csv"
    assert main(["run", "--data", str(ROOT / "data" / "sample"), "--out", str(out)]) == 0
    rows = list(csv.DictReader(io.StringIO(out.read_text())))
    assert len(rows) > 1000
    assert sum(r["status"] == "PRICED" for r in rows) / len(rows) > 0.95
