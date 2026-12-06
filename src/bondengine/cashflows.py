"""Cash-flow construction: the single source of truth consumed by both pricing paths."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

from .daycount import DayCount, year_fraction
from .instruments import Bond, YieldBasis
from .schedule import Period, generate_schedule

D = Decimal


def frac_to_dec(x: Fraction) -> Decimal:
    return D(x.numerator) / D(x.denominator)


@dataclass(frozen=True)
class CashFlow:
    pay_date: date            # business-day adjusted payment date (reporting)
    accrual_end: date         # unadjusted coupon date (used for discounting)
    coupon: Decimal
    principal: Decimal
    t: Fraction               # discount exponent in coupon periods from settlement

    @property
    def amount(self) -> Decimal:
        return self.coupon + self.principal


@dataclass(frozen=True)
class CashflowSet:
    settle: date
    frequency: int
    face: Decimal
    accrued: Decimal          # absolute accrued interest on the bond's face (negative if ex-coupon)
    flows: tuple[CashFlow, ...]

    @property
    def price_scale(self) -> Decimal:
        """Multiplier converting currency amounts to price per 100 of original face."""
        return D(100) / self.face


def coupon_rate_for(bond: Bond, p: Period) -> Decimal:
    rate = bond.coupon_rate
    for eff, r in bond.step_ups:
        if p.accrual_start >= eff:
            rate = r
    return rate


def build_cashflows(
    bond: Bond,
    settle: date,
    *,
    to_date: date | None = None,
    final_price: Decimal | None = None,
) -> CashflowSet:
    """Remaining cash flows after `settle`.

    With `to_date`, the bond is truncated at that interim coupon date and the outstanding
    principal is redeemed at `final_price` (call/put scenarios).
    """
    if settle < bond.issue_date:
        raise ValueError("settlement precedes issue date")
    if settle >= bond.maturity_date:
        raise ValueError("settlement on/after maturity")
    conv, freq = bond.day_count, bond.frequency
    periods = generate_schedule(bond.issue_date, bond.maturity_date, freq,
                                bond.calendar, bond.bdc, bond.eom)
    if to_date is not None:
        periods = [p for p in periods if p.accrual_end <= to_date]
        if not periods or periods[-1].accrual_end != to_date:
            raise ValueError("to_date must be a coupon date")
        if settle >= to_date:
            raise ValueError("settlement on/after exercise date")
    amort = dict(bond.amortization)
    last_idx = len(periods) - 1
    redeem_pct = bond.redemption_pct if to_date is None else (final_price if final_price is not None else D(100))

    # Outstanding principal at the start of each period and principal paid in it.
    outstanding, rows = bond.face, []
    for i, p in enumerate(periods):
        start_out = outstanding
        rate = coupon_rate_for(bond, p)
        yf = year_fraction(conv, p.accrual_start, p.accrual_end, (p.ref_start, p.ref_end), freq)
        coupon = start_out * rate * frac_to_dec(yf)
        paid = bond.face * amort.get(p.accrual_end, D(0))
        if i == last_idx:
            principal = paid + (start_out - paid) * redeem_pct / D(100)
        else:
            principal = paid
        outstanding = start_out - paid
        rows.append((p, start_out, rate, coupon, principal, yf))

    j = next(i for i, p in enumerate(periods) if p.accrual_end > settle)
    pj, out_j, rate_j, coupon_j, _, _ = rows[j]
    ref = (pj.ref_start, pj.ref_end)
    exclude_coupon = bond.ex_coupon_days > 0 and settle >= pj.accrual_end - timedelta(days=bond.ex_coupon_days)
    if exclude_coupon:   # ex-coupon: buyer forgoes this coupon; accrued is negative
        accrued = -(out_j * rate_j * frac_to_dec(year_fraction(conv, settle, pj.accrual_end, ref, freq)))
    else:
        accrued = out_j * rate_j * frac_to_dec(year_fraction(conv, pj.accrual_start, settle, ref, freq))
    # Fraction of the current regular period remaining at settlement.
    w = year_fraction(conv, settle, pj.accrual_end, ref, freq) / year_fraction(conv, pj.ref_start, pj.ref_end, ref, freq)

    flows = []
    t_cum = None
    for i in range(j, len(periods)):
        p, _, _, coupon, principal, yf_i = rows[i]
        if i == j and exclude_coupon:
            coupon = D(0)
        if bond.yield_basis is YieldBasis.STREET or conv is DayCount.ACT_ACT_ICMA:
            t = w + (i - j)
        else:
            # First flow: complement of accrued, f*(yf(period) - yf(period start->settle)), so that accrued
            # fraction + remaining fraction == one full period under ANY convention (30/360 across month-ends
            # is not additive, so a direct settle->date count would break this). Later flows add whole
            # periods. This is also how QuantLib prices from a yield, which the test-suite uses as oracle.
            if i == j:
                t_cum = freq * (yf_i - year_fraction(conv, p.accrual_start, settle, (p.ref_start, p.ref_end), freq))
            else:
                t_cum = t_cum + freq * yf_i
            t = t_cum
        flows.append(CashFlow(p.payment_date, p.accrual_end, coupon, principal, t))
    return CashflowSet(settle, freq, bond.face, accrued, tuple(flows))
