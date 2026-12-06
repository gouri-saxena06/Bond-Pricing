from datetime import date, timedelta
from fractions import Fraction

from hypothesis import given, settings, strategies as st

from bondengine.daycount import DayCount, days_30_360_us, days_30e_360, year_fraction

dates = st.dates(min_value=date(1990, 1, 1), max_value=date(2070, 12, 31))


def test_30_360_us_february_rules():
    # both last day of Feb -> 30; d1 last day of Feb -> 30; 31st handling
    assert days_30_360_us(date(2023, 2, 28), date(2023, 3, 31)) == 30
    assert days_30_360_us(date(2024, 2, 29), date(2024, 3, 31)) == 30
    assert days_30_360_us(date(2023, 2, 28), date(2024, 2, 29)) == 360  # non-leap eom -> leap eom
    assert days_30_360_us(date(2024, 1, 31), date(2024, 3, 1)) == 31
    assert days_30_360_us(date(2024, 1, 30), date(2024, 3, 31)) == 60
    assert days_30_360_us(date(2024, 1, 15), date(2024, 3, 31)) == 76  # d1 < 30 keeps 31


def test_30e_360():
    assert days_30e_360(date(2024, 1, 31), date(2024, 3, 31)) == 60
    assert days_30e_360(date(2024, 1, 15), date(2024, 3, 31)) == 75


def test_act_conventions_leap_year():
    d1, d2 = date(2024, 1, 1), date(2025, 1, 1)         # 366 days
    assert year_fraction(DayCount.ACT_365F, d1, d2) == Fraction(366, 365)
    assert year_fraction(DayCount.ACT_360, d1, d2) == Fraction(366, 360)
    assert year_fraction(DayCount.ACT_ACT_ISDA, d1, d2) == 1


def test_isda_splits_across_leap_boundary():
    assert year_fraction(DayCount.ACT_ACT_ISDA, date(2023, 7, 1), date(2024, 7, 1)) == Fraction(184, 365) + Fraction(182, 366)


def test_icma_regular_period_is_exactly_one_over_f():
    ref = (date(2024, 2, 15), date(2024, 8, 15))
    assert year_fraction(DayCount.ACT_ACT_ICMA, *ref, ref=ref, freq=2) == Fraction(1, 2)
    half = year_fraction(DayCount.ACT_ACT_ICMA, date(2024, 2, 15), date(2024, 5, 15), ref=ref, freq=2)
    assert half == Fraction(90, 182) / 2


@given(dates, st.integers(0, 4000), st.integers(0, 4000))
@settings(max_examples=300, deadline=None)
def test_additivity_for_act_conventions(a, n, m):
    b, c = a + timedelta(days=n), a + timedelta(days=n + m)
    for conv in (DayCount.ACT_365F, DayCount.ACT_360, DayCount.ACT_ACT_ISDA):
        assert year_fraction(conv, a, b) + year_fraction(conv, b, c) == year_fraction(conv, a, c)


@given(dates, st.integers(0, 4000))
@settings(max_examples=300, deadline=None)
def test_monotone_and_antisymmetric(a, n):
    b = a + timedelta(days=n)
    for conv in (DayCount.ACT_365F, DayCount.ACT_ACT_ISDA, DayCount.THIRTY_360_US, DayCount.THIRTY_360_EU):
        assert year_fraction(conv, a, b) >= 0
    assert year_fraction(DayCount.ACT_ACT_ISDA, b, a) == -year_fraction(DayCount.ACT_ACT_ISDA, a, b)


@given(dates, dates)
@settings(max_examples=300, deadline=None)
def test_30_360_bounded_by_calendar_days(a, b):
    if a <= b:   # 30/360 never wildly diverges from actual days
        assert abs(days_30_360_us(a, b) - (b - a).days) <= 5 + (b - a).days // 30
