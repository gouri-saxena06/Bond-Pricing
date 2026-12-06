"""Bond term-sheet model with validation."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import Enum

from .calendars import BDC, HolidayCalendar, india_calendar
from .daycount import DayCount
from .schedule import generate_schedule


class YieldBasis(str, Enum):
    """How cash-flow times are measured when discounting at a yield.

    DAYCOUNT: t accumulates f * yearfrac under the bond's day count: the unexpired part of the current
              period (period minus accrued), then each later period (FIMMDA/ACT-365 practice; identical
              to QuantLib's yield pricing).
    STREET:   t = w + k coupon periods (US Treasury / Excel PRICE). Identical to DAYCOUNT for ACT/ACT
              ICMA and for regular 30/360 schedules.
    """
    DAYCOUNT = "daycount"
    STREET = "street"


@dataclass(frozen=True)
class Exercise:
    """Issuer call or holder put on a coupon date, at `price` % of outstanding principal."""
    on: date
    price: Decimal = Decimal(100)


@dataclass(frozen=True)
class Bond:
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal                      # annual rate as a fraction, e.g. 0.0575
    frequency: int                            # coupons per year == compounding frequency
    day_count: DayCount
    face: Decimal = Decimal(100)
    calendar: HolidayCalendar = field(default_factory=india_calendar)
    bdc: BDC = BDC.MODIFIED_FOLLOWING
    eom: bool = False
    step_ups: tuple[tuple[date, Decimal], ...] = ()      # (effective from accrual start >= date, new rate)
    amortization: tuple[tuple[date, Decimal], ...] = ()  # (coupon date, fraction of ORIGINAL face repaid)
    calls: tuple[Exercise, ...] = ()
    puts: tuple[Exercise, ...] = ()
    redemption_pct: Decimal = Decimal(100)    # % of outstanding paid at maturity
    ex_coupon_days: int = 0                   # record-date window (calendar days before coupon date)
    yield_basis: YieldBasis = YieldBasis.DAYCOUNT

    def __post_init__(self) -> None:
        periods = generate_schedule(self.issue_date, self.maturity_date, self.frequency,
                                    self.calendar, self.bdc, self.eom)
        ends = {p.accrual_end for p in periods}
        if self.face <= 0:
            raise ValueError("face must be positive")
        if self.coupon_rate < 0:
            raise ValueError("coupon_rate must be >= 0")
        if self.ex_coupon_days < 0:
            raise ValueError("ex_coupon_days must be >= 0")
        total = Decimal(0)
        seen: set[date] = set()
        for d, frac in self.amortization:
            if d not in ends or d == self.maturity_date:
                raise ValueError(f"amortization date {d} must be an interim coupon date")
            if d in seen or frac <= 0:
                raise ValueError("amortization entries must be unique and positive")
            seen.add(d)
            total += frac
        if total >= 1:
            raise ValueError("amortization fractions must sum to < 1 (remainder redeems at maturity)")
        for ex in (*self.calls, *self.puts):
            if ex.on not in ends or ex.on == self.maturity_date:
                raise ValueError(f"exercise date {ex.on} must be an interim coupon date")
            if ex.price <= 0:
                raise ValueError("exercise price must be positive")
        if [d for d, _ in self.step_ups] != sorted(d for d, _ in self.step_ups):
            raise ValueError("step_ups must be sorted by date")
