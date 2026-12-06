"""Core invariants of the reference pricer (property-based + hand-computed cases)."""
from datetime import date, timedelta
from decimal import Decimal as D

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from bondengine.cashflows import build_cashflows
from bondengine.daycount import DayCount, year_fraction
from bondengine.instruments import Bond, Exercise, YieldBasis
from bondengine.pricing import (accrued_per_100, analytics, clean_price, dirty_price, price_to_worst,
                                yield_from_clean, yield_from_dirty, yield_to_put, yield_to_worst)
from bondengine.randgen import random_bonds
from helpers import plain_bond

S = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
seeds = st.integers(0, 10**6)
yields = st.decimals(min_value=D("0.001"), max_value=D("0.30"), places=5)


def sample(seed):
    return random_bonds(1, seed=seed)[0]


# --- exact hand-computed references ------------------------------------------------------------
def test_excel_price_reference_value():
    """Microsoft documents PRICE(2008-02-15, 2017-11-15, 5.75%, 6.5%, 100, 2, basis 0) = 94.63436162."""
    b = plain_bond(date(2007, 11, 15), date(2017, 11, 15), "0.0575", 2)
    cs = build_cashflows(b, date(2008, 2, 15))
    assert round(clean_price(cs, D("0.065")), 8) == D("94.63436162")


@given(st.integers(1, 12), st.decimals(min_value=D("0.0"), max_value=D("0.25"), places=4), st.sampled_from([1, 2, 4]))
@S
def test_par_bond_prices_at_par_when_yield_equals_coupon(years, c, freq):
    issue = date(2020, 3, 15)
    b = plain_bond(issue, date(2020 + years, 3, 15), str(c), freq)
    cs = build_cashflows(b, issue)
    assert abs(clean_price(cs, c) - 100) < D("1e-30")


@given(st.integers(1, 15), yields)
@S
def test_zero_coupon_closed_form_and_duration(years, y):
    issue = date(2021, 6, 30)
    b = plain_bond(issue, date(2021 + years, 6, 30), "0", 1, DayCount.THIRTY_360_US)
    cs = build_cashflows(b, issue)
    assert abs(dirty_price(cs, y) - 100 / (1 + y) ** years) < D("1e-30")
    a = analytics(cs, y)
    assert abs(a.macaulay - years) < D("1e-30")                    # Macaulay duration == maturity
    assert abs(a.modified - years / (1 + y)) < D("1e-30")


# --- identities & monotonicity -----------------------------------------------------------------
@given(seeds, yields)
@S
def test_clean_plus_accrued_equals_dirty(seed, y):
    b, s = sample(seed)
    cs = build_cashflows(b, s)
    # Identity holds to the 50-digit working precision (exact equality would be a rounding-order lottery).
    assert abs(clean_price(cs, y) + accrued_per_100(cs) - dirty_price(cs, y)) < D("1e-40")


@given(seeds, yields, st.decimals(min_value=D("0.0001"), max_value=D("0.05"), places=4))
@S
def test_price_strictly_decreasing_in_yield(seed, y, dy):
    b, s = sample(seed)
    cs = build_cashflows(b, s)
    assert dirty_price(cs, y) > dirty_price(cs, y + dy)


@given(seeds, yields)
@S
def test_yield_price_round_trip(seed, y):
    b, s = sample(seed)
    cs = build_cashflows(b, s)
    p = dirty_price(cs, y)
    assert abs(yield_from_dirty(cs, p) - y) < D("1e-18")
    assert abs(yield_from_clean(cs, clean_price(cs, y)) - y) < D("1e-18")


@given(seeds, yields)
@S
def test_analytic_duration_and_convexity_match_finite_differences(seed, y):
    b, s = sample(seed)
    cs = build_cashflows(b, s)
    a, h = analytics(cs, y), D("1e-7")
    p0, pu, pd = dirty_price(cs, y), dirty_price(cs, y + h), dirty_price(cs, y - h)
    assert abs(-(pu - pd) / (2 * h) / p0 - a.modified) < D("1e-8")
    assert abs((pu + pd - 2 * p0) / (h * h) / p0 - a.convexity) < D("1e-5")
    assert a.convexity > 0 and a.macaulay > 0 and a.dv01 > 0
    assert abs(a.dv01 - a.modified * a.dirty * D("0.0001")) < D("1e-30")


@given(seeds)
@S
def test_accrued_zero_on_coupon_date_and_bounded_within_period(seed):
    from bondengine.schedule import generate_schedule
    b, _ = sample(seed)
    b = Bond(**{**b.__dict__, "ex_coupon_days": 0})
    per = generate_schedule(b.issue_date, b.maturity_date, b.frequency, b.calendar, b.bdc, b.eom)
    if len(per) < 2:
        return
    d, nxt = per[0].accrual_end, per[1].accrual_end            # settle on an interim coupon date
    on_coupon = build_cashflows(b, d)
    assert on_coupon.accrued == 0                              # accrued is exactly zero on a coupon date
    mid = build_cashflows(b, d + (nxt - d) / 2)
    last = build_cashflows(b, nxt - timedelta(days=1))
    period_coupon = on_coupon.flows[0].coupon
    assert 0 <= mid.accrued <= last.accrued <= period_coupon + D("1e-30")


# --- pull to par, edge dates -------------------------------------------------------------------
@given(yields)
@S
def test_price_pulls_to_par_one_day_before_maturity(y):
    b = plain_bond(date(2020, 1, 15), date(2030, 1, 15), "0.06", 2)
    cs = build_cashflows(b, date(2030, 1, 14))
    assert abs(clean_price(cs, y) - 100) < D("0.2")


def test_settlement_bounds_enforced():
    b = plain_bond()
    with pytest.raises(ValueError):
        build_cashflows(b, b.maturity_date)
    with pytest.raises(ValueError):
        build_cashflows(b, b.issue_date - timedelta(days=1))


def test_negative_yield_and_domain_errors():
    cs = build_cashflows(plain_bond(), date(2024, 1, 15))
    assert dirty_price(cs, D("-0.01")) > dirty_price(cs, D("0"))
    assert abs(yield_from_dirty(cs, dirty_price(cs, D("-0.01"))) - D("-0.01")) < D("1e-20")
    with pytest.raises(ValueError):
        dirty_price(cs, D("-2"))                               # 1 + y/f <= 0
    with pytest.raises(ValueError):
        yield_from_dirty(cs, D("0"))
    with pytest.raises(ValueError):
        yield_from_dirty(cs, D("1e40"))                        # price above any attainable value
    assert yield_from_dirty(cs, D("0.5")) > 1                  # extremely distressed but bracketed


def test_leap_day_issue_and_bond_one_day_to_maturity():
    b = plain_bond(date(2020, 2, 29), date(2028, 2, 29), "0.07", 2, DayCount.ACT_ACT_ISDA)
    cs = build_cashflows(b, date(2028, 2, 28))
    assert len(cs.flows) == 1 and cs.flows[0].principal == 100
    assert clean_price(cs, D("0.07")) > 0


# --- term-sheet features -----------------------------------------------------------------------
def test_amortizing_principal_sums_to_face_and_coupons_follow_outstanding():
    b = plain_bond(date(2024, 1, 1), date(2027, 1, 1), "0.08", 1, DayCount.THIRTY_360_US,
                   amortization=((date(2025, 1, 1), D("0.25")), (date(2026, 1, 1), D("0.25"))))
    cs = build_cashflows(b, date(2024, 1, 1))
    assert sum(f.principal for f in cs.flows) == 100
    assert [f.coupon for f in cs.flows] == [D(8), D(6), D(4)]
    assert [f.principal for f in cs.flows] == [D(25), D(25), D(50)]


def test_step_up_coupons():
    b = plain_bond(date(2024, 1, 1), date(2027, 1, 1), "0.06", 1,
                   step_ups=((date(2025, 1, 1), D("0.07")), (date(2026, 1, 1), D("0.09"))))
    cs = build_cashflows(b, date(2024, 1, 1))
    assert [f.coupon for f in cs.flows] == [D(6), D(7), D(9)]


def test_callable_price_to_worst_and_yield_to_worst():
    b = plain_bond(date(2024, 1, 15), date(2034, 1, 15), "0.09", 2, calls=(Exercise(date(2029, 1, 15), D(100)),))
    s = date(2025, 1, 15)
    cs = build_cashflows(b, s)
    ptw, sc = price_to_worst(b, s, D("0.06"))                  # premium bond -> call is worst
    assert sc.kind == "call" and ptw < clean_price(cs, D("0.06"))
    ytw, sc2 = yield_to_worst(b, s, D("110"))
    assert sc2.kind == "call" and ytw < yield_from_clean(cs, D("110"))
    ptw2, sc3 = price_to_worst(b, s, D("0.12"))                # discount bond -> maturity is worst
    assert sc3.kind == "maturity"


def test_puttable_yield_to_put():
    b = plain_bond(date(2024, 1, 15), date(2034, 1, 15), "0.07", 2, puts=(Exercise(date(2028, 1, 15), D(100)),))
    s = date(2025, 1, 15)
    yp = yield_to_put(b, s, D("95"), date(2028, 1, 15))
    assert yp > yield_from_clean(build_cashflows(b, s), D("95"))      # discount bond: earlier put -> higher yield


def test_ex_coupon_accrued_negative_and_coupon_removed():
    b = plain_bond(date(2024, 1, 15), date(2030, 1, 15), "0.08", 2, DayCount.ACT_365F, ex_coupon_days=15)
    cum = build_cashflows(b, date(2025, 6, 20))                 # 25 days before the 15-Jul coupon: cum-coupon
    ex = build_cashflows(b, date(2025, 7, 5))                   # 10 days before: inside the 15-day record window
    assert cum.accrued > 0 and ex.accrued < 0
    assert ex.flows[0].coupon == 0 and cum.flows[0].coupon > 0
    assert ex.accrued == -(100 * D("0.08") * year_fraction(DayCount.ACT_365F, date(2025, 7, 5), date(2025, 7, 15)).numerator
                           / D(year_fraction(DayCount.ACT_365F, date(2025, 7, 5), date(2025, 7, 15)).denominator))


def test_yield_basis_street_equals_daycount_for_regular_30_360_and_icma():
    for conv in (DayCount.THIRTY_360_US, DayCount.ACT_ACT_ICMA):
        s_ = plain_bond(conv=conv, yield_basis=YieldBasis.STREET)
        d_ = plain_bond(conv=conv, yield_basis=YieldBasis.DAYCOUNT)
        st_, dt_ = build_cashflows(s_, date(2024, 3, 1)), build_cashflows(d_, date(2024, 3, 1))
        assert abs(clean_price(st_, D("0.07")) - clean_price(dt_, D("0.07"))) < D("1e-9")


def test_bond_validation_rejects_malformed_term_sheets():
    base = dict(issue_date=date(2024, 1, 15), maturity_date=date(2030, 1, 15), coupon_rate=D("0.06"),
                frequency=2, day_count=DayCount.THIRTY_360_US)
    from bondengine.calendars import BDC, null_calendar
    kw = dict(calendar=null_calendar(), bdc=BDC.UNADJUSTED)
    for bad in (
        dict(frequency=5), dict(coupon_rate=D("-0.01")), dict(face=D(0)),
        dict(amortization=((date(2030, 1, 15), D("0.5")),)),          # at maturity
        dict(amortization=((date(2025, 1, 15), D("1")),)),            # sums to 1
        dict(calls=(Exercise(date(2025, 2, 3), D(100)),)),            # not a coupon date
        dict(step_ups=((date(2026, 1, 1), D("0.07")), (date(2025, 1, 1), D("0.08")))),
    ):
        with pytest.raises(ValueError):
            Bond(**{**base, **kw, **bad})


def test_icma_single_short_stub_follows_rule_251_pro_rata():
    """Hand-computed (ICMA Rule 251): annual 6%, issue 2026-11-20, maturity 2027-03-28. Notional regular period is
    2026-03-28..2027-03-28 (365 days); stub is 128 days, accrued to 2027-03-02 is 102 days."""
    b = plain_bond(date(2026, 11, 20), date(2027, 3, 28), "0.06", 1, DayCount.ACT_ACT_ICMA)
    cs = build_cashflows(b, date(2027, 3, 2))
    assert cs.flows[0].coupon == 100 * D("0.06") * D(128) / D(365)
    assert cs.accrued == 100 * D("0.06") * D(102) / D(365)
    from fractions import Fraction
    assert cs.flows[0].t == Fraction(26, 365)                  # 26 days left in a 365-day notional period (f=1)
