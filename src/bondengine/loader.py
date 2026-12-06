"""JSON term-sheet loader -> Bond."""
from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

from .calendars import BDC, india_calendar, load_holidays, null_calendar
from .daycount import DayCount
from .instruments import Bond, Exercise, YieldBasis

D = Decimal


def bond_from_dict(d: dict, holidays=frozenset()) -> Bond:
    cal = null_calendar() if d.get("calendar") == "null" else india_calendar(holidays)
    return Bond(
        issue_date=date.fromisoformat(d["issue_date"]),
        maturity_date=date.fromisoformat(d["maturity_date"]),
        coupon_rate=D(str(d["coupon_rate"])),
        frequency=int(d["frequency"]),
        day_count=DayCount(d["day_count"]),
        face=D(str(d.get("face", 100))),
        calendar=cal,
        bdc=BDC(d.get("bdc", "modified_following")),
        eom=bool(d.get("eom", False)),
        step_ups=tuple((date.fromisoformat(a), D(str(b))) for a, b in d.get("step_ups", [])),
        amortization=tuple((date.fromisoformat(a), D(str(b))) for a, b in d.get("amortization", [])),
        calls=tuple(Exercise(date.fromisoformat(a), D(str(b))) for a, b in d.get("calls", [])),
        puts=tuple(Exercise(date.fromisoformat(a), D(str(b))) for a, b in d.get("puts", [])),
        redemption_pct=D(str(d.get("redemption_pct", 100))),
        ex_coupon_days=int(d.get("ex_coupon_days", 0)),
        yield_basis=YieldBasis(d.get("yield_basis", "daycount")),
    )


def load_bonds(path: str | Path, holidays=frozenset()) -> list[tuple[str, Bond, Decimal]]:
    """Returns (id, bond, spread_bps) triples."""
    rows = json.loads(Path(path).read_text())
    return [(r["id"], bond_from_dict(r["terms"], holidays), D(str(r.get("spread_bps", 0)))) for r in rows]
