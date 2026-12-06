from datetime import date
from decimal import Decimal as D

from bondengine.calendars import BDC, null_calendar
from bondengine.daycount import DayCount
from bondengine.instruments import Bond


def plain_bond(issue=date(2020, 1, 15), maturity=date(2030, 1, 15), coupon="0.06", freq=2,
               conv=DayCount.THIRTY_360_US, **kw) -> Bond:
    """Null-calendar, unadjusted bond: pure-maths conventions with no holiday noise."""
    kw.setdefault("calendar", null_calendar())
    kw.setdefault("bdc", BDC.UNADJUSTED)
    return Bond(issue, maturity, D(coupon), freq, conv, **kw)
