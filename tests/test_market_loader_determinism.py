import json
from datetime import date
from decimal import Decimal as D
from pathlib import Path

import pytest

from bondengine.calendars import load_holidays
from bondengine.cashflows import build_cashflows
from bondengine.loader import bond_from_dict, load_bonds
from bondengine.market import YieldCurve
from bondengine.pricing import analytics, round_price
from bondengine.randgen import random_bonds

ROOT = Path(__file__).resolve().parents[1]
SETTLE = date(2026, 12, 7)


def test_curve_interpolation_flat_extrapolation_and_validation():
    c = YieldCurve((D(1), D(3)), (D("0.06"), D("0.08")))
    assert c.at(D(2)) == D("0.07") and c.at(D("0.5")) == D("0.06") and c.at(D(10)) == D("0.08")
    assert c.bond_yield(D(2), D(150)) == D("0.085")
    for bad in (((D(3), D(1)), (D("0.06"), D("0.08"))), ((D(1),), (D("0.06"), D("0.07"))), ((), ())):
        with pytest.raises(ValueError):
            YieldCurve(*bad)


def test_curve_from_csv_sorts_rows():
    c = YieldCurve.from_csv(ROOT / "data" / "gsec_curve.csv")
    assert c.tenors == tuple(sorted(c.tenors)) and c.at(D(5)) == D("0.067")


def test_every_sample_bond_prices_sanely():
    curve = YieldCurve.from_csv(ROOT / "data" / "gsec_curve.csv")
    bonds = load_bonds(ROOT / "data" / "sample_bonds.json")
    assert len(bonds) >= 12
    for bid, bond, spread in bonds:
        y = curve.bond_yield(D((bond.maturity_date - SETTLE).days) / D("365.25"), spread)
        a = analytics(build_cashflows(bond, SETTLE), y)
        assert 0 < a.clean < 200 and a.modified > 0 and a.convexity > 0, bid


def test_golden_prices_are_stable():
    """Regression guard: exact 6dp clean prices for fixed inputs must never change silently."""
    golden = json.loads((ROOT / "tests" / "golden_sample_prices.json").read_text())
    curve = YieldCurve.from_csv(ROOT / "data" / "gsec_curve.csv")
    for bid, bond, spread in load_bonds(ROOT / "data" / "sample_bonds.json"):
        y = curve.bond_yield(D((bond.maturity_date - SETTLE).days) / D("365.25"), spread)
        assert str(round_price(analytics(build_cashflows(bond, SETTLE), y).clean)) == golden[bid], bid


def test_determinism_same_inputs_same_bits_and_call_order_independent():
    pairs = random_bonds(40, seed=5)
    run = lambda order: {i: analytics(build_cashflows(pairs[i][0], pairs[i][1]), D("0.0731")) for i in order}
    fwd, rev = run(range(40)), run(reversed(range(40)))
    assert fwd == rev                                             # exact Decimal equality, any order
    assert run(range(40)) == fwd                                  # repeatable
    assert [random_bonds(5, seed=1)[k][0] for k in range(5)] == [random_bonds(5, seed=1)[k][0] for k in range(5)]


def test_holiday_file_roundtrip(tmp_path):
    f = tmp_path / "h.json"
    f.write_text(json.dumps(["2026-03-04", "2026-11-08"]))
    assert load_holidays(f) == {date(2026, 3, 4), date(2026, 11, 8)}


def test_loader_rejects_bad_enum_values():
    base = {"issue_date": "2024-01-01", "maturity_date": "2030-01-01", "coupon_rate": "0.07",
            "frequency": 2, "day_count": "30/360US"}
    assert bond_from_dict(base).frequency == 2
    with pytest.raises(ValueError):
        bond_from_dict({**base, "day_count": "ACT/999"})
    with pytest.raises(ValueError):
        bond_from_dict({**base, "frequency": 7})
