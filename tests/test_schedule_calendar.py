from datetime import date

import pytest

from bondengine.calendars import BDC, india_calendar, null_calendar
from bondengine.schedule import add_months, generate_schedule


def test_add_months_clamps_and_eom():
    assert add_months(date(2030, 8, 31), -6) == date(2030, 2, 28)
    assert add_months(date(2028, 8, 31), -6) == date(2028, 2, 29)
    assert add_months(date(2030, 2, 28), -6) == date(2029, 8, 28)
    assert add_months(date(2030, 2, 28), -6, eom=True) == date(2029, 8, 31)   # month-end stays month-end


def test_schedule_has_no_clamping_drift():
    s = generate_schedule(date(2025, 1, 1), date(2030, 8, 31), 2, null_calendar(), BDC.UNADJUSTED)
    ends = [p.accrual_end for p in s]
    assert date(2030, 2, 28) in ends       # clamped for February...
    assert date(2029, 8, 31) in ends       # ...but August is back to the 31st (no drift: computed from maturity)
    assert date(2029, 2, 28) in ends and date(2028, 8, 31) in ends


def test_short_first_stub():
    s = generate_schedule(date(2026, 9, 10), date(2031, 3, 15), 2, null_calendar(), BDC.UNADJUSTED)
    first = s[0]
    assert first.accrual_start == date(2026, 9, 10) and first.accrual_end == date(2026, 9, 15)
    assert (first.ref_start, first.ref_end) == (date(2026, 3, 15), date(2026, 9, 15))
    assert all(p.accrual_start == p.ref_start for p in s[1:])


def test_periods_are_contiguous():
    s = generate_schedule(date(2021, 5, 3), date(2029, 11, 30), 4, india_calendar(), BDC.MODIFIED_FOLLOWING, eom=True)
    assert all(a.accrual_end == b.accrual_start for a, b in zip(s, s[1:]))
    assert s[-1].accrual_end == date(2029, 11, 30)


def test_bdc_rules():
    cal = india_calendar()
    sat_month_end = date(2026, 10, 31)                       # Saturday
    assert cal.adjust(sat_month_end, BDC.FOLLOWING) == date(2026, 11, 2)
    assert cal.adjust(sat_month_end, BDC.MODIFIED_FOLLOWING) == date(2026, 10, 30)
    assert cal.adjust(sat_month_end, BDC.PRECEDING) == date(2026, 10, 30)
    assert cal.adjust(sat_month_end, BDC.UNADJUSTED) == sat_month_end


def test_indian_fixed_holiday_and_extra():
    cal = india_calendar({date(2026, 3, 4)})
    assert not cal.is_business_day(date(2026, 1, 26))        # Republic Day (Mon)
    assert cal.adjust(date(2026, 1, 26), BDC.FOLLOWING) == date(2026, 1, 27)
    assert not cal.is_business_day(date(2026, 3, 4))
    assert cal.add_business_days(date(2026, 1, 23), 1) == date(2026, 1, 27)   # skips weekend + holiday


@pytest.mark.parametrize("bad", [(date(2030, 1, 1), date(2030, 1, 1), 2), (date(2025, 1, 1), date(2030, 1, 1), 5)])
def test_schedule_rejects_bad_inputs(bad):
    with pytest.raises(ValueError):
        generate_schedule(bad[0], bad[1], bad[2], null_calendar(), BDC.UNADJUSTED)
