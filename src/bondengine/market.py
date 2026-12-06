"""Market-data ingestion: benchmark yield curve and spread-based bond yields."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

D = Decimal


@dataclass(frozen=True)
class YieldCurve:
    """Piecewise-linear benchmark curve on (tenor in years, yield as fraction). Flat extrapolation."""
    tenors: tuple[Decimal, ...]
    yields: tuple[Decimal, ...]

    def __post_init__(self) -> None:
        if len(self.tenors) != len(self.yields) or len(self.tenors) < 1:
            raise ValueError("curve needs matching, non-empty tenors and yields")
        if any(b <= a for a, b in zip(self.tenors, self.tenors[1:])):
            raise ValueError("tenors must be strictly increasing")
        if self.tenors[0] < 0:
            raise ValueError("tenors must be non-negative")

    def at(self, tenor: Decimal) -> Decimal:
        ts, ys = self.tenors, self.yields
        if tenor <= ts[0]:
            return ys[0]
        if tenor >= ts[-1]:
            return ys[-1]
        for i in range(1, len(ts)):
            if tenor <= ts[i]:
                w = (tenor - ts[i - 1]) / (ts[i] - ts[i - 1])
                return ys[i - 1] + w * (ys[i] - ys[i - 1])
        raise AssertionError("unreachable")

    def bond_yield(self, tenor: Decimal, spread_bps: Decimal) -> Decimal:
        return self.at(tenor) + spread_bps / D(10_000)

    @classmethod
    def from_csv(cls, path: str | Path) -> "YieldCurve":
        """CSV with header `tenor_years,yield_pct` (yield in percent)."""
        with open(path, newline="") as fh:
            rows = sorted(((D(r["tenor_years"]), D(r["yield_pct"]) / 100) for r in csv.DictReader(fh)))
        return cls(tuple(t for t, _ in rows), tuple(y for _, y in rows))
