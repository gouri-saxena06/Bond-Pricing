"""Holiday calendars and business-day adjustment."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from pathlib import Path


class BDC(str, Enum):
    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"


@dataclass(frozen=True)
class HolidayCalendar:
    name: str
    weekend: frozenset[int] = frozenset({5, 6})                      # Mon=0 .. Sun=6
    fixed: frozenset[tuple[int, int]] = frozenset()                  # (month, day) every year
    extra: frozenset[date] = field(default_factory=frozenset)        # explicit dates (lunar etc.)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and (d.month, d.day) not in self.fixed and d not in self.extra

    def adjust(self, d: date, bdc: BDC) -> date:
        if bdc is BDC.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc in (BDC.FOLLOWING, BDC.MODIFIED_FOLLOWING):
            x = d
            while not self.is_business_day(x):
                x += timedelta(days=1)
            if bdc is BDC.MODIFIED_FOLLOWING and x.month != d.month:
                x = d
                while not self.is_business_day(x):
                    x -= timedelta(days=1)
            return x
        x = d
        while not self.is_business_day(x):
            x -= timedelta(days=1)
        return x

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        x = d
        for _ in range(abs(n)):
            x += timedelta(days=step)
            while not self.is_business_day(x):
                x += timedelta(days=step)
        return x


# National holidays that fall on the same Gregorian date every year.
# Lunar/festival holidays (Holi, Diwali, Eid ...) change yearly: load the RBI/NSE list via `extra`.
_INDIA_FIXED = frozenset({(1, 26), (8, 15), (10, 2), (12, 25)})


def india_calendar(extra_holidays: frozenset[date] | set[date] = frozenset()) -> HolidayCalendar:
    return HolidayCalendar("India", fixed=_INDIA_FIXED, extra=frozenset(extra_holidays))


def null_calendar() -> HolidayCalendar:
    """No weekends, no holidays: every day is a business day (used for pure-math parity tests)."""
    return HolidayCalendar("Null", weekend=frozenset())


def load_holidays(path: str | Path) -> frozenset[date]:
    """JSON list of ISO dates -> frozenset of dates."""
    return frozenset(date.fromisoformat(s) for s in json.loads(Path(path).read_text()))
