"""Day-count conventions. All year fractions are exact `Fraction`s (no float error)."""
from __future__ import annotations

import calendar
from datetime import date
from enum import Enum
from fractions import Fraction


class DayCount(str, Enum):
    THIRTY_360_US = "30/360US"      # NASD / US bond basis, with February end-of-month rules
    THIRTY_360_EU = "30E/360"       # Eurobond basis
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"   # needs reference period + frequency


def _is_leap(y: int) -> bool:
    return calendar.isleap(y)


def _last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def days_30_360_us(d1: date, d2: date) -> int:
    dd1, dd2 = d1.day, d2.day
    if _last_day_of_feb(d1) and _last_day_of_feb(d2):
        dd2 = 30
    if _last_day_of_feb(d1):
        dd1 = 30
    if dd2 == 31 and dd1 >= 30:
        dd2 = 30
    if dd1 == 31:
        dd1 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def days_30e_360(d1: date, d2: date) -> int:
    dd1, dd2 = min(d1.day, 30), min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _act_act_isda(d1: date, d2: date) -> Fraction:
    if d1 == d2:
        return Fraction(0)
    if d1 > d2:
        return -_act_act_isda(d2, d1)
    if d1.year == d2.year:
        return Fraction((d2 - d1).days, 366 if _is_leap(d1.year) else 365)
    first = Fraction((date(d1.year + 1, 1, 1) - d1).days, 366 if _is_leap(d1.year) else 365)
    last = Fraction((d2 - date(d2.year, 1, 1)).days, 366 if _is_leap(d2.year) else 365)
    return first + (d2.year - d1.year - 1) + last


def year_fraction(
    conv: DayCount,
    d1: date,
    d2: date,
    ref: tuple[date, date] | None = None,
    freq: int | None = None,
) -> Fraction:
    """Exact year fraction from d1 to d2 under `conv`.

    `ref`/`freq` (regular coupon period and coupons-per-year) are required for ACT/ACT ICMA
    and ignored otherwise. d1 and d2 must lie within the reference period for ICMA.
    """
    if conv is DayCount.THIRTY_360_US:
        return Fraction(days_30_360_us(d1, d2), 360)
    if conv is DayCount.THIRTY_360_EU:
        return Fraction(days_30e_360(d1, d2), 360)
    if conv is DayCount.ACT_365F:
        return Fraction((d2 - d1).days, 365)
    if conv is DayCount.ACT_360:
        return Fraction((d2 - d1).days, 360)
    if conv is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if conv is DayCount.ACT_ACT_ICMA:
        if ref is None or not freq:
            raise ValueError("ACT/ACT ICMA requires a reference period and frequency")
        rs, re_ = ref
        return Fraction((d2 - d1).days, (re_ - rs).days) / freq
    raise ValueError(f"unknown day count {conv}")
