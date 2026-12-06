"""Seeded random term-sheet generator (out-of-sample stress workloads and parity benchmarks)."""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import numpy as np

from .calendars import BDC, india_calendar, null_calendar
from .daycount import DayCount
from .instruments import Bond, YieldBasis

_CONVS = list(DayCount)


def random_bonds(n: int, seed: int = 0, base: date = date(2026, 12, 7)):
    """n random (bond, settle) pairs. Settlement is `base` plus 0-400 days, always inside the bond's life."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        life_days = int(rng.integers(120, 365 * 15))
        issue = base - timedelta(days=int(rng.integers(0, 365 * 4)))
        maturity = issue + timedelta(days=life_days)
        settle = base + timedelta(days=int(rng.integers(0, 400)))
        if not (issue <= settle < maturity - timedelta(days=1)):
            continue
        freq = int(rng.choice([1, 2, 4]))
        bond = Bond(
            issue_date=issue, maturity_date=maturity,
            coupon_rate=Decimal(str(round(float(rng.uniform(0.0, 0.14)), 4))),
            frequency=freq, day_count=_CONVS[int(rng.integers(len(_CONVS)))],
            calendar=india_calendar() if rng.random() < 0.7 else null_calendar(),
            bdc=BDC(rng.choice([b.value for b in BDC])), eom=bool(rng.random() < 0.3),
            ex_coupon_days=int(rng.choice([0, 0, 7, 15])),
            yield_basis=YieldBasis(rng.choice([b.value for b in YieldBasis])),
        )
        out.append((bond, settle))
    return out
