"""Independent oracle: QuantLib. Skipped (not failed) if QuantLib is unavailable."""
from datetime import date
from decimal import Decimal as D

import pytest

ql = pytest.importorskip("QuantLib")

from bondengine.cashflows import build_cashflows
from bondengine.daycount import DayCount
from bondengine.instruments import Bond, YieldBasis
from bondengine.pricing import accrued_per_100, clean_price
from bondengine.randgen import random_bonds
from bondengine.schedule import generate_schedule


def _qd(d: date):
    return ql.Date(d.day, d.month, d.year)


def ql_clean_and_accrued(bond: Bond, settle: date, y: float):
    per = generate_schedule(bond.issue_date, bond.maturity_date, bond.frequency, bond.calendar, bond.bdc, bond.eom)
    dates = [_qd(per[0].accrual_start)] + [_qd(p.accrual_end) for p in per]
    regular = [per[0].accrual_start == per[0].ref_start] + [True] * (len(per) - 1)
    tenor = ql.Period(12 // bond.frequency, ql.Months)
    sched = ql.Schedule(dates, ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted, tenor,
                        ql.DateGeneration.Backward, False, regular)
    dc = {
        DayCount.THIRTY_360_US: lambda: ql.Thirty360(ql.Thirty360.USA),
        DayCount.THIRTY_360_EU: lambda: ql.Thirty360(ql.Thirty360.European),
        DayCount.ACT_365F: lambda: ql.Actual365Fixed(),
        DayCount.ACT_360: lambda: ql.Actual360(),
        DayCount.ACT_ACT_ISDA: lambda: ql.ActualActual(ql.ActualActual.ISDA),
        DayCount.ACT_ACT_ICMA: lambda: ql.ActualActual(ql.ActualActual.ISMA, sched),
    }[bond.day_count]()
    ql.Settings.instance().evaluationDate = _qd(settle)
    qb = ql.FixedRateBond(0, float(bond.face), sched, [float(bond.coupon_rate)], dc, ql.Unadjusted,
                          float(bond.redemption_pct), _qd(bond.issue_date))
    price = ql.BondFunctions.cleanPrice(qb, y, dc, ql.Compounded, getattr(ql, {1: "Annual", 2: "Semiannual", 4: "Quarterly"}[bond.frequency]), _qd(settle))
    acc = ql.BondFunctions.accruedAmount(qb, _qd(settle))
    return price, acc


def _single_short_stub(bond: Bond) -> bool:
    """Whole life is one coupon period shorter than the regular one. QuantLib's ACT/ACT ISMA diverges from
    ICMA Rule 251 pro-rata accrual on exactly this degenerate class (see tests/test_pricing_invariants.py
    for the hand-computed expectation), so it is excluded from the oracle comparison."""
    per = generate_schedule(bond.issue_date, bond.maturity_date, bond.frequency, bond.calendar, bond.bdc, bond.eom)
    return len(per) == 1 and per[0].accrual_start != per[0].ref_start


@pytest.mark.parametrize("conv", list(DayCount))
def test_clean_price_and_accrued_match_quantlib_per_convention(conv):
    checked, worst_p, worst_a = 0, 0.0, 0.0
    for b, s in random_bonds(2000, seed=21):
        if b.day_count is not conv or b.ex_coupon_days or b.yield_basis is not YieldBasis.DAYCOUNT:
            continue
        if _single_short_stub(b):
            continue
        for y in (0.02, 0.0725, 0.11):
            cs = build_cashflows(b, s)
            qp, qa = ql_clean_and_accrued(b, s, y)
            worst_p = max(worst_p, abs(float(clean_price(cs, D(str(y)))) - qp))
            worst_a = max(worst_a, abs(float(accrued_per_100(cs)) - qa))
        checked += 1
        if checked >= 40:
            break
    assert checked >= 10
    assert worst_a < 1e-9, f"accrued mismatch {worst_a} for {conv}"
    assert worst_p < 1e-7, f"price mismatch {worst_p} for {conv}"


def test_icma_with_first_stub_matches_quantlib():
    """Multi-period ICMA bonds that start with a short stub (495/495 matched in a 600-bond sweep)."""
    import numpy as np
    from datetime import timedelta
    from bondengine.calendars import BDC, null_calendar
    rng = np.random.default_rng(5)
    checked = 0
    while checked < 40:
        f = int(rng.choice([1, 2, 4]))
        mat = date(2027, 1, 1) + timedelta(days=int(rng.integers(0, 1500)))
        issue = mat - timedelta(days=int(rng.integers(400, 1200)))
        b = Bond(issue, mat, D("0.06"), f, DayCount.ACT_ACT_ICMA, calendar=null_calendar(), bdc=BDC.UNADJUSTED)
        per = generate_schedule(issue, mat, f, b.calendar, b.bdc, False)
        if len(per) < 2 or per[0].accrual_start == per[0].ref_start:
            continue
        s = issue + timedelta(days=int(rng.integers(0, (mat - issue).days - 2)))
        qp, qa = ql_clean_and_accrued(b, s, 0.07)
        cs = build_cashflows(b, s)
        assert abs(float(clean_price(cs, D("0.07"))) - qp) < 1e-7 and abs(float(accrued_per_100(cs)) - qa) < 1e-9
        checked += 1
