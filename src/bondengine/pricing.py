"""Reference pricing in 50-digit Decimal arithmetic (the 'ground truth' path).

PV = sum CF_k * (1 + y/f)^(-t_k). t_k comes from the CashflowSet and depends on the bond's
`yield_basis` (day-count based by default; "street" = w + k coupon periods).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal, localcontext

from .cashflows import CashflowSet, build_cashflows, frac_to_dec
from .instruments import Bond

D = Decimal
PREC = 50


def round_price(x: Decimal, places: int = 6) -> Decimal:
    """Quote-time rounding (banker's rounding). Internal math is never rounded."""
    return x.quantize(D(1).scaleb(-places), rounding=ROUND_HALF_EVEN)


def _terms(cs: CashflowSet):
    return [(cf.amount, frac_to_dec(cf.t)) for cf in cs.flows]


def _check_yield(y: Decimal, f: int) -> Decimal:
    base = D(1) + y / f
    if base <= 0:
        raise ValueError("yield must satisfy 1 + y/f > 0")
    return base


def dirty_price(cs: CashflowSet, y: Decimal) -> Decimal:
    """Dirty price per 100 of original face."""
    with localcontext() as ctx:
        ctx.prec = PREC
        base = _check_yield(y, cs.frequency)
        pv = sum((amt * base ** (-t) for amt, t in _terms(cs)), D(0))
        return pv * cs.price_scale


def accrued_per_100(cs: CashflowSet) -> Decimal:
    return cs.accrued * cs.price_scale


def clean_price(cs: CashflowSet, y: Decimal) -> Decimal:
    return dirty_price(cs, y) - accrued_per_100(cs)


def _dirty_and_slope(cs: CashflowSet, y: Decimal) -> tuple[Decimal, Decimal]:
    f = cs.frequency
    base = _check_yield(y, f)
    p = d = D(0)
    for amt, t in _terms(cs):
        disc = base ** (-t)
        p += amt * disc
        d -= amt * t / f * disc / base
    return p * cs.price_scale, d * cs.price_scale


def yield_from_dirty(cs: CashflowSet, dirty: Decimal, tol: Decimal = D("1e-25")) -> Decimal:
    """Safeguarded Newton: Newton steps inside a maintained bisection bracket (price is strictly
    decreasing in yield, so a unique root exists whenever the target is attainable)."""
    if dirty <= 0:
        raise ValueError("price must be positive")
    f = cs.frequency
    with localcontext() as ctx:
        ctx.prec = PREC
        lo, hi = D("-0.99") * f, D("0.5")
        # Expand the upper bracket until the target is bracketed.
        while dirty_price(cs, hi) > dirty:
            hi *= 2
            if hi > D(10_000):
                raise ValueError("price too low to bracket a yield")
        if dirty_price(cs, lo) < dirty:
            raise ValueError("price too high to bracket a yield")
        x = D("0.05")
        for _ in range(500):
            p, slope = _dirty_and_slope(cs, x)
            err = p - dirty
            if abs(err) < tol:
                return x
            if err > 0:
                lo = x
            else:
                hi = x
            nx = x - err / slope if slope != 0 else (lo + hi) / 2
            if not (lo <= nx <= hi):
                nx = (lo + hi) / 2
            if abs(nx - x) < tol:
                return nx
            x = nx
        raise ArithmeticError("yield solver did not converge")


def yield_from_clean(cs: CashflowSet, clean: Decimal) -> Decimal:
    return yield_from_dirty(cs, clean + accrued_per_100(cs))


@dataclass(frozen=True)
class Analytics:
    yield_: Decimal
    dirty: Decimal
    clean: Decimal
    accrued: Decimal
    macaulay: Decimal
    modified: Decimal
    convexity: Decimal
    dv01: Decimal       # price change per 100 face for +1bp


def analytics(cs: CashflowSet, y: Decimal) -> Analytics:
    f = cs.frequency
    with localcontext() as ctx:
        ctx.prec = PREC
        base = _check_yield(y, f)
        pv = d1 = d2 = D(0)
        for amt, t in _terms(cs):
            disc = base ** (-t)
            pv += amt * disc
            d1 += amt * t / f * disc / base
            d2 += amt * t * (t + 1) / (f * f) * disc / (base * base)
        modified, convexity = d1 / pv, d2 / pv
        dirty = pv * cs.price_scale
        acc = accrued_per_100(cs)
        return Analytics(y, dirty, dirty - acc, acc, modified * base, modified, convexity,
                         modified * dirty * D("0.0001"))


# ---- Callable / puttable bonds -------------------------------------------------------------

@dataclass(frozen=True)
class Scenario:
    kind: str            # "maturity" | "call" | "put"
    on: date
    cashflows: CashflowSet


def scenarios(bond: Bond, settle: date) -> list[Scenario]:
    out = [Scenario("maturity", bond.maturity_date, build_cashflows(bond, settle))]
    for kind, items in (("call", bond.calls), ("put", bond.puts)):
        for ex in items:
            if ex.on > settle:
                out.append(Scenario(kind, ex.on, build_cashflows(bond, settle, to_date=ex.on, final_price=ex.price)))
    return out


def yield_to_worst(bond: Bond, settle: date, clean: Decimal) -> tuple[Decimal, Scenario]:
    """Lowest yield across maturity and issuer-call scenarios (puts are holder options, so excluded)."""
    cands = [s for s in scenarios(bond, settle) if s.kind != "put"]
    ys = [(yield_from_clean(s.cashflows, clean), s) for s in cands]
    return min(ys, key=lambda t: t[0])


def price_to_worst(bond: Bond, settle: date, y: Decimal) -> tuple[Decimal, Scenario]:
    """Lowest clean price at a given yield across maturity and call scenarios."""
    cands = [s for s in scenarios(bond, settle) if s.kind != "put"]
    ps = [(clean_price(s.cashflows, y), s) for s in cands]
    return min(ps, key=lambda t: t[0])


def yield_to_put(bond: Bond, settle: date, clean: Decimal, on: date) -> Decimal:
    for s in scenarios(bond, settle):
        if s.kind == "put" and s.on == on:
            return yield_from_clean(s.cashflows, clean)
    raise ValueError("no such put date")
