"""Coupon schedule generation (backward from maturity, with short first stub)."""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date

from .calendars import BDC, HolidayCalendar


@dataclass(frozen=True)
class Period:
    accrual_start: date   # actual accrual start (issue date for a stub)
    accrual_end: date     # unadjusted coupon date
    ref_start: date       # regular-period start (== accrual_start unless first stub)
    ref_end: date         # regular-period end   (== accrual_end)
    payment_date: date    # business-day adjusted accrual_end


def _eom(y: int, m: int) -> int:
    return calendar.monthrange(y, m)[1]


def add_months(d: date, n: int, eom: bool = False) -> date:
    """d shifted by n months. Day is clamped to month length; with `eom`, a month-end stays month-end."""
    idx = d.year * 12 + (d.month - 1) + n
    y, m = divmod(idx, 12)
    m += 1
    last = _eom(y, m)
    if eom and d.day == _eom(d.year, d.month):
        return date(y, m, last)
    return date(y, m, min(d.day, last))


def generate_schedule(
    issue: date,
    maturity: date,
    frequency: int,
    cal: HolidayCalendar,
    bdc: BDC,
    eom: bool = False,
) -> list[Period]:
    if frequency not in (1, 2, 3, 4, 6, 12):
        raise ValueError("frequency must divide 12")
    if issue >= maturity:
        raise ValueError("issue date must precede maturity")
    step = 12 // frequency
    # Every date is computed from maturity (not iteratively) so month-end clamping never drifts.
    dates = [maturity]
    k = 1
    while dates[-1] > issue:
        dates.append(add_months(maturity, -k * step, eom))
        k += 1
    dates.reverse()                      # ascending; dates[0] <= issue
    periods = []
    for i in range(len(dates) - 1):
        ref_s, ref_e = dates[i], dates[i + 1]
        acc_s = max(ref_s, issue)
        periods.append(Period(acc_s, ref_e, ref_s, ref_e, cal.adjust(ref_e, bdc)))
    return periods
