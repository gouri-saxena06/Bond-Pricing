import numpy as np
import pytest

from bondengine import elasticity as el


def test_recovers_true_elasticity_inside_ci():
    P, Q = el.simulate_orders(3000, 1.8, seed=1)
    fit = el.fit_elasticity(P, Q)
    assert fit.ci_low < 1.8 < fit.ci_high
    assert abs(fit.eps - 1.8) < 0.15 and fit.n == 3000


def test_ci_coverage_is_close_to_nominal():
    """Monte-Carlo calibration: a 95% interval must cover the truth ~95% of the time."""
    hits, reps = 0, 400
    for seed in range(reps):
        P, Q = el.simulate_orders(300, 1.2, seed=seed, price_sd=0.05)
        f = el.fit_elasticity(P, Q)
        hits += f.ci_low <= 1.2 <= f.ci_high
    assert 0.92 <= hits / reps <= 0.985


def test_robust_se_calibrated_under_heteroskedasticity():
    """Noise grows with price; HC3 should still cover, classical SEs are allowed to be off."""
    hits, reps = 0, 300
    for seed in range(reps):
        rng = np.random.default_rng(seed)
        lnp = np.log(100) + rng.normal(0, 0.05, 400)
        lnq = 7 - 1.5 * (lnp - np.log(100)) + rng.normal(0, 1, 400) * (0.05 + 4 * np.abs(lnp - np.log(100)))
        f = el.fit_elasticity(np.exp(lnp), np.exp(lnq), robust=True)
        hits += f.ci_low <= 1.5 <= f.ci_high
    assert 0.91 <= hits / reps <= 0.99


def test_scale_invariance_and_bootstrap_agrees():
    P, Q = el.simulate_orders(800, 2.0, seed=5)
    a, b = el.fit_elasticity(P, Q), el.fit_elasticity(P * 7.0, Q * 1e3)
    assert a.eps == pytest.approx(b.eps, abs=1e-9)                 # units of price/quantity don't matter
    lo, hi = el.bootstrap_ci(P, Q, n_boot=300)
    assert lo < a.eps < hi and abs((hi - lo) - (a.ci_high - a.ci_low)) < 0.15


def test_input_validation():
    with pytest.raises(ValueError):
        el.fit_elasticity([100, 100, 100, 100], [1, 2, 3, 4])      # no price variation: not identified
    with pytest.raises(ValueError):
        el.fit_elasticity([100, -1, 50], [1, 2, 3])
    with pytest.raises(ValueError):
        el.fit_elasticity([100, 101], [1, 2])
    with pytest.raises(ValueError):
        el.fit_elasticity([100, 101, np.nan], [1, 2, 3])


def test_demand_and_revenue_identities():
    assert el.demand_ratio(1.7, 100, 100) == 1
    assert el.demand_ratio(1.7, 100, 110) < 1 < el.demand_ratio(1.7, 100, 90)
    assert el.revenue_ratio(1.5, 100, 90) > 1                       # elastic: price cut raises revenue
    assert el.revenue_ratio(0.5, 100, 90) < 1                       # inelastic: price cut lowers revenue
    assert el.revenue_ratio(1.0, 100, 90) == pytest.approx(1.0)     # unit elasticity: revenue-neutral
    assert el.yield_semi_elasticity(2.0, 4.5) == 9.0
