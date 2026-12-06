# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Gouri Saxena
**Institution \& Roll Identifier:** VIT Bhopal University \& 23BEY10087
**GitHub Repository Link:** https://github.com/gouri-saxena06/Bond-Pricing
**Target Commit Hash:  6e9164a816910252babd627c5993656c93a56724s**

## 1\. Problem Definition

Price fixed-income instruments deterministically and fast: parse term sheets, build exact cash-flow schedules under real day-count/calendar conventions, convert price↔yield, produce risk (duration, convexity, DV01), consume market data, and quantify price elasticity of demand.

## 2\. Solution Approach with Use Case

1. User supplies a term sheet (JSON) and benchmark curve (CSV).
2. Engine validates the bond, builds the schedule and cash flows, discounts at curve yield + spread.
3. Output: clean/dirty price, accrued, risk, yield-to-worst; batch repricing for a book on each market tick.
4. Elasticity: fit demand vs price, then translate a yield move into expected demand change with a confidence band.

Trade-offs: exact Decimal reference (slow) plus a vectorised float64 path (fast), both fed by one cash-flow builder so parity is testable. Default yield basis is day-count based (FIMMDA/QuantLib); US "street" is selectable.

## 3\. User Interface

CLI report (`make run`) plus `results/pricing\\\\\\\\\\\\\\\_table.csv` and `benchmarks.json`. No GUI: reviewers need reproducibility.

## 4\. System Architecture \& Technical Approach

Price = Σ CFₖ(1+y/f)^(−tₖ). Day-count fractions are exact `Fraction`s; money is 50-digit `Decimal`; rounding only at quote time. Schedules generate backward from maturity (no month-end drift), with stubs, EOM, business-day adjustment. Yield solve: Newton inside a bisection bracket (price is strictly decreasing in yield, so the root is unique). Duration/convexity are analytic. Calls/puts are truncated-cash-flow scenarios; yield-to-worst is the minimum.
Fast path compiles cash flows once into padded NumPy matrices; repricing is `exp(−t·log1p(y/f))` and a row sum. Elasticity: `ln Q = a − ε ln P`, OLS with HC3 errors and t-interval; `∂lnQ/∂y = ε·D\\\\\\\\\\\\\\\_mod` links demand to duration.

## 5\. Invariants, Concurrency \& Edge Conditions

Invariants (63 tests, Hypothesis property tests, stable across 11 seeds):

* yield(price(y)) = y; price strictly decreasing in y; clean + accrued = dirty.
* par bond at coupon yield prices at 100; zero-coupon Macaulay duration = maturity.
* Analytic duration/convexity match finite differences; accrued is zero on coupon dates.
* Amortizing principal sums to face; step-ups apply per period.
* Fast path matches reference; results are call-order independent and bit-repeatable.

Edge cases: Feb-29/EOM 30/360 rules, leap-year ISDA split, short stubs, one day to maturity, negative yields, unattainable prices, settlement on/after maturity, ex-coupon (negative accrued), holiday adjustment, malformed term sheets.

## 6\. Empirical Benchmarks

Environment: 1 vCPU Xeon 2.1 GHz, Python 3.12.3, NumPy 2.5.5; settlement 2026-12-07; seeded random bonds.

* Correctness: Excel `PRICE` documentation example reproduced to 8 dp (94.63436162). QuantLib oracle: five conventions agree to ≤1.2e-12 over 4,976 price/accrued comparisons; ICMA with stubs ≤2.1e-13 over 495 bonds.
* Fast vs Decimal: max |Δ| 4.3e-14 per 100 face (400 bonds); yield round trip 2.6e-15.
* Decimal reference: p50 8.7 ms, p99 42.8 ms per bond (build+price+solve).
* Vectorised reprice, 100,000 bonds: p50 38 ms, p99 56 ms (2.6M bonds/s); with analytics 0.6M/s; yield solve 163k/s. Cash-flow compile: 5.7k bonds/s.
* Elasticity (simulated, true ε=1.8): ε̂=1.774, 95% CI \[1.550, 1.997]; Monte-Carlo coverage of the CI tested within 92–98.5%.
Caveat: the 100k batch tiles 2,000 distinct bonds; throughput excludes compile cost.

## 7\. Trade-Offs \& Scalability

Trade-offs: padded matrices (simple, fast, memory-hungry) over ragged arrays; float64 fast path accepted at \~1e-13 error; elasticity assumes exogenous prices.
At 10×: (a) compile at 5.7k bonds/s dominates cold start → cache compiled flows by term-sheet hash, recompile only changes, port scheduling to Rust/PyO3; (b) padded memory (\~90 MB per 100k) → \~1 GB, so use ragged/CSR layout and sharded workers; (c) yield solve → warm-start from the previous tick.
Known limits: lunar Indian holidays must be loaded; QuantLib's ISMA diverges from ICMA Rule 251 on single-period short stubs (hand-computed test instead); OLS elasticity needs an instrument if prices are endogenous.

## 8\. AI Assistance Audit Log

Tool: Claude (Anthropic) generated the initial code and tests; I reviewed and ran everything.
Flaws found and fixed:

1. **Solver bug:** Newton steps equal to the bracket edge (exact root) were rejected by strict inequalities and replaced with the bisection midpoint, giving yield errors of 2e-8. Traced one bond iteration-by-iteration; non-strict bounds fixed it (now 2.6e-15).
2. **Wrong discount timing:** discounting used a direct settle→date 30/360 count, which is not additive across month-ends. QuantLib disagreed by up to 0.06 price. Fix: first flow = period minus accrued, then whole periods.
3. **Weak tests:** a vacuous `or True` assertion, exact Decimal equality that failed in the 47th digit, and 28-digit default context in test arithmetic. Replaced with tolerances and a 50-digit fixture.
4. **Oracle limits:** a small sample hid the ICMA single-stub divergence; a 6,000-bond sweep exposed it.

