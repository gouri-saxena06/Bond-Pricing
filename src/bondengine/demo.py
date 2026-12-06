"""End-to-end demo: `python -m bondengine.demo`. Fully deterministic (fixed seeds + settlement date)."""
from __future__ import annotations

import csv
import json
import platform
import sys
import time
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from . import __version__, elasticity as el, fastpath as fp
from .cashflows import build_cashflows
from .loader import load_bonds
from .market import YieldCurve
from .pricing import (analytics, clean_price, price_to_worst, round_price, yield_from_clean,
                      yield_to_worst)
from .randgen import random_bonds

D = Decimal
SETTLE = date(2026, 12, 7)   # fixed (a Monday, T+1 from Fri 4-Dec-2026) so output is reproducible
ROOT = Path(__file__).resolve().parents[2]


def pct(a, q):
    return float(np.percentile(a, q))


def main(out_dir: Path | None = None) -> dict:
    out_dir = out_dir or ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    curve = YieldCurve.from_csv(ROOT / "data" / "gsec_curve.csv")
    bonds = load_bonds(ROOT / "data" / "sample_bonds.json")

    print(f"== bondengine {__version__} | settlement {SETTLE} | benchmark curve {len(curve.tenors)} pillars ==\n")
    print(f"{'bond':<22}{'yield%':>9}{'clean':>13}{'accrued':>11}{'dirty':>13}{'ModDur':>8}{'Convex':>9}{'DV01':>9}")
    rows = []
    for bid, bond, spread in bonds:
        tenor = D((bond.maturity_date - SETTLE).days) / D("365.25")
        y = curve.bond_yield(tenor, spread)
        cs = build_cashflows(bond, SETTLE)
        a = analytics(cs, y)
        note = ""
        if bond.calls:
            ptw, sc = price_to_worst(bond, SETTLE, y)
            note = f"  price-to-worst {round_price(ptw, 4)} ({sc.kind} {sc.on})"
        print(f"{bid:<22}{float(y)*100:>9.4f}{float(round_price(a.clean)):>13.6f}{float(round_price(a.accrued)):>11.6f}"
              f"{float(round_price(a.dirty)):>13.6f}{float(a.modified):>8.3f}{float(a.convexity):>9.2f}"
              f"{float(a.dv01):>9.5f}{note}")
        rows.append([bid, f"{y:.10f}", f"{round_price(a.clean)}", f"{round_price(a.accrued)}",
                     f"{round_price(a.dirty)}", f"{a.modified:.8f}", f"{a.convexity:.6f}", f"{a.dv01:.8f}"])
        if bond.calls:   # yield-to-worst at a quoted price of 103.00
            ytw, sc = yield_to_worst(bond, SETTLE, D("103"))
            print(f"{'':<22}-> at clean 103.00: yield-to-worst {float(ytw)*100:.4f}% via {sc.kind} on {sc.on}")
    with open(out_dir / "pricing_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "yield", "clean", "accrued", "dirty", "mod_duration", "convexity", "dv01"])
        w.writerows(rows)

    # ---- Parity + latency of the Decimal reference path --------------------------------------
    print("\n== Parity & performance ==")
    pairs = random_bonds(400, seed=7)
    ref_clean, ref_lat, ys = [], [], []
    rng = np.random.default_rng(11)
    for b, s in pairs:
        y = D(str(round(float(rng.uniform(0.01, 0.15)), 6)))
        t0 = time.perf_counter()
        cs = build_cashflows(b, s)
        p = clean_price(cs, y)
        yield_from_clean(cs, p)
        ref_lat.append(time.perf_counter() - t0)
        ref_clean.append(p)
        ys.append(float(y))
    batch = fp.compile_cashflows([build_cashflows(b, s) for b, s in pairs])
    fast = fp.clean_price(batch, np.array(ys))
    abs_err = np.abs(fast - np.array([float(x) for x in ref_clean]))
    ref_y = np.array(ys)
    solved = fp.yield_from_dirty(batch, fp.dirty_price(batch, ref_y))
    y_err = np.abs(solved - ref_y)
    print(f"fast-vs-Decimal clean price, 400 random bonds: max |err| = {abs_err.max():.3e} per 100 face")
    print(f"vectorised yield round-trip: max |dy| = {np.nanmax(y_err):.3e} (NaN count {int(np.isnan(solved).sum())})")
    print(f"Decimal reference (build+price+solve) per bond: p50={pct(ref_lat,50)*1e3:.2f} ms  p99={pct(ref_lat,99)*1e3:.2f} ms"
          f"  -> {1/np.mean(ref_lat):,.0f} bonds/s")

    # Compile a unique pool once; tile to 100k to model repricing a large book on a market tick.
    pool = random_bonds(2000, seed=3)
    t0 = time.perf_counter()
    sets = [build_cashflows(b, s) for b, s in pool]
    compiled = fp.compile_cashflows(sets)
    compile_rate = len(pool) / (time.perf_counter() - t0)
    big = compiled.tile(50)   # 100,000 bonds
    n = len(big)
    yv = np.random.default_rng(5).uniform(0.02, 0.12, n)
    lat_price, lat_ana, lat_ytm = [], [], []
    for _ in range(40):
        t0 = time.perf_counter(); fp.clean_price(big, yv); lat_price.append(time.perf_counter() - t0)
    for _ in range(15):
        t0 = time.perf_counter(); fp.analytics(big, yv); lat_ana.append(time.perf_counter() - t0)
    tgt = fp.dirty_price(big, yv)
    for _ in range(5):
        t0 = time.perf_counter(); fp.yield_from_dirty(big, tgt); lat_ytm.append(time.perf_counter() - t0)
    print(f"cash-flow compile (schedule+exact math): {compile_rate:,.0f} bonds/s")
    print(f"vectorised repricing, N={n:,}, K={big.cf.shape[1]}: p50={pct(lat_price,50)*1e3:.1f} ms "
          f"p99={pct(lat_price,99)*1e3:.1f} ms -> {n/np.median(lat_price):,.0f} bonds/s")
    print(f"vectorised price+duration+convexity+DV01 : p50={pct(lat_ana,50)*1e3:.1f} ms -> {n/np.median(lat_ana):,.0f} bonds/s")
    print(f"vectorised yield solve (Newton+bisect)   : p50={pct(lat_ytm,50)*1e3:.1f} ms -> {n/np.median(lat_ytm):,.0f} bonds/s")

    # ---- Price elasticity of demand ----------------------------------------------------------
    print("\n== Price elasticity of demand (simulated subscription data, true eps = 1.8) ==")
    P, Q = el.simulate_orders(2000, 1.8, seed=42)
    fit = el.fit_elasticity(P, Q)
    blo, bhi = el.bootstrap_ci(P, Q, n_boot=500)
    print(f"eps_hat = {fit.eps:.4f}  95% CI (HC3, t) = [{fit.ci_low:.4f}, {fit.ci_high:.4f}]  bootstrap = [{blo:.4f}, {bhi:.4f}]  R2 = {fit.r2:.3f}")
    _, bond, spread = next(x for x in bonds if x[0] == "FIXED-SEMI-30360")
    y0 = curve.bond_yield(D((bond.maturity_date - SETTLE).days) / D("365.25"), spread)
    cs = build_cashflows(bond, SETTLE)
    a0, a1 = analytics(cs, y0), analytics(cs, y0 - D("0.005"))
    p0, p1 = float(a0.clean), float(a1.clean)
    print(f"FIXED-SEMI-30360: cutting yield 50bp moves clean price {p0:.4f} -> {p1:.4f} ({(p1/p0-1)*100:+.2f}%)")
    for label, e in (("point", fit.eps), ("CI low", fit.ci_low), ("CI high", fit.ci_high)):
        print(f"  expected demand change @ eps {label:<7}= {(el.demand_ratio(e, p0, p1)-1)*100:+.2f}% | revenue ratio {el.revenue_ratio(e, p0, p1):.4f}")
    print(f"  yield semi-elasticity d lnQ/dy = eps*D_mod = {el.yield_semi_elasticity(fit.eps, float(a0.modified)):.2f} per unit yield")

    result = {
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
                        "machine": platform.machine(), "processor_count": __import__("os").cpu_count()},
        "settlement": str(SETTLE),
        "parity_max_abs_clean_error_per_100": float(abs_err.max()),
        "yield_roundtrip_max_abs_error": float(np.nanmax(y_err)),
        "decimal_ref_ms_p50": pct(ref_lat, 50) * 1e3, "decimal_ref_ms_p99": pct(ref_lat, 99) * 1e3,
        "compile_bonds_per_s": compile_rate,
        "vector_price_ms_p50": pct(lat_price, 50) * 1e3, "vector_price_ms_p99": pct(lat_price, 99) * 1e3,
        "vector_price_bonds_per_s": n / float(np.median(lat_price)),
        "vector_analytics_bonds_per_s": n / float(np.median(lat_ana)),
        "vector_yield_solve_bonds_per_s": n / float(np.median(lat_ytm)),
        "batch_size": n, "batch_K": int(big.cf.shape[1]),
        "elasticity": {"true": 1.8, "est": fit.eps, "ci": [fit.ci_low, fit.ci_high], "bootstrap_ci": [blo, bhi]},
    }
    (out_dir / "benchmarks.json").write_text(json.dumps(result, indent=2))
    print(f"\nWrote {out_dir/'pricing_table.csv'} and {out_dir/'benchmarks.json'}")
    return result


if __name__ == "__main__":
    main()
