# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

Deterministic, high-throughput pricing for Indian fixed-income instruments: term-sheet conventions, exact
day-count fractions, cash-flow schedules, yield/price/risk analytics, benchmark-curve market data and a
price-elasticity-of-demand model. Write-up: [`SUBMISSION.md`](SUBMISSION.md).

## Run (one command, ~1 minute)

```bash
make run          # docker build + run the end-to-end demo on bundled sample data
make test         # full automated suite inside Docker (63 tests)
make local        # same demo without Docker (needs Python 3.12)
make local-test   # test suite without Docker
```

Outputs: console report, `results/pricing_table.csv`, `results/benchmarks.json`.

## Architecture

```mermaid
flowchart LR
  TS[Term sheet JSON] --> L[loader / Bond validation]
  L --> S[schedule.py<br/>backward gen, stubs, EOM]
  CAL[calendars.py<br/>India holidays, BDC] --> S
  S --> CF[cashflows.py<br/>exact Fraction year fracs<br/>single source of truth]
  DC[daycount.py<br/>6 conventions] --> CF
  CF --> REF[pricing.py<br/>Decimal-50 reference<br/>price, yield, risk, YTW]
  CF --> FAST[fastpath.py<br/>NumPy batch<br/>compile once, reprice per tick]
  MKT[market.py<br/>benchmark curve + spread] --> REF
  MKT --> FAST
  REF -. parity test .- FAST
  REF -. oracle .- QL[(QuantLib)]
  EL[elasticity.py<br/>ln Q = a - eps ln P] --> DEMO[demo.py]
  REF --> DEMO
  FAST --> DEMO
```

Key design rule: **cash flows are built once, exactly (`Fraction` + `Decimal`)**, then consumed by both the exact
reference path and the vectorised float64 path, so parity is a meaningful test.

## Modules (`src/bondengine/`)

| Module | Responsibility |
|---|---|
| `daycount.py` | 30/360 US (NASD, Feb rules), 30E/360, ACT/365F, ACT/360, ACT/ACT ISDA, ACT/ACT ICMA – exact `Fraction`s |
| `calendars.py` | Holiday calendar, Following / Modified Following / Preceding / Unadjusted, Indian fixed holidays + loadable extras |
| `schedule.py` | Backward schedule from maturity, short first stub, end-of-month rule, no month-clamping drift |
| `instruments.py` | `Bond` term sheet: fixed, zero, step-up, amortizing, call/put, ex-coupon (record date), redemption %, yield basis |
| `cashflows.py` | Remaining cash flows, accrued interest, discount times |
| `pricing.py` | Decimal reference: dirty/clean, yield (safeguarded Newton + bisection), Macaulay/modified duration, convexity, DV01, yield-/price-to-worst, yield-to-put |
| `fastpath.py` | Vectorised batch price / analytics / yield solve |
| `market.py` | Benchmark yield curve (CSV), spread-based bond yields |
| `elasticity.py` | Constant-elasticity demand fit, HC3 robust CI, bootstrap, demand/revenue response, link to duration |
| `randgen.py` | Seeded random term sheets for stress and out-of-sample testing |

## Conventions (explicit, because they differ by market)

* **Money** is `Decimal` at 50 digits; rounding happens only at quote time (`round_price`, banker's rounding).
* **Yield basis** (`Bond.yield_basis`): `DAYCOUNT` (default; FIMMDA / ACT-365 practice, identical to QuantLib's
  yield pricing) or `STREET` (US Treasury / Excel `PRICE`: `w + k` coupon periods). They coincide for ICMA and regular 30/360.
* **Prices** are per 100 of *original* face; amortizing bonds therefore quote below par as principal is repaid.
* **Ex-coupon**: inside the record-date window the coupon is dropped and accrued turns negative.

## Known limits

* Only fixed-date Indian national holidays are bundled. Lunar holidays (Holi, Diwali, Eid...) change yearly: load the
  RBI/NSE list with `calendars.load_holidays()`.
* QuantLib's ACT/ACT ISMA disagrees with ICMA Rule 251 on one degenerate case (a bond whose whole life is a single
  short stub). The engine follows the rule (hand-computed test); that class is excluded from the oracle comparison.
* The elasticity OLS is causal only with exogenous price variation (otherwise use 2SLS).
* `ex_coupon_days` removes the coupon only; interim amortization due in the same period is still paid to the buyer.
