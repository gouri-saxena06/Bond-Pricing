"""Price elasticity of demand: constant-elasticity model  ln Q = a - eps * ln P.

Identification note: the OLS estimate is causal only if price variation is exogenous to demand
shocks (e.g. randomised price discovery rounds). With market-determined prices use an instrument
(2SLS); see SUBMISSION.md limits.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class ElasticityFit:
    eps: float
    intercept: float
    se: float
    ci_low: float
    ci_high: float
    r2: float
    n: int
    alpha: float


def simulate_orders(n: int, true_eps: float, *, base_price: float = 100.0, base_qty: float = 1_000.0,
                    price_sd: float = 0.03, noise_sd: float = 0.15, seed: int = 0):
    """Synthetic subscription data with exogenous log-price variation and log-normal demand noise."""
    rng = np.random.default_rng(seed)
    ln_p = np.log(base_price) + rng.normal(0.0, price_sd, n)
    ln_q = np.log(base_qty) + true_eps * (np.log(base_price) - ln_p) + rng.normal(0.0, noise_sd, n)
    return np.exp(ln_p), np.exp(ln_q)


def fit_elasticity(price, qty, alpha: float = 0.05, robust: bool = True) -> ElasticityFit:
    """OLS on logs. `robust` uses HC3 heteroskedasticity-consistent SEs; CI from t(n-2)."""
    p, q = np.asarray(price, float), np.asarray(qty, float)
    if p.shape != q.shape or p.ndim != 1 or len(p) < 3:
        raise ValueError("need matching 1-D arrays with >= 3 observations")
    if np.any(p <= 0) or np.any(q <= 0) or not (np.isfinite(p).all() and np.isfinite(q).all()):
        raise ValueError("prices and quantities must be positive and finite")
    x, y = np.log(p), np.log(q)
    if np.ptp(x) == 0:
        raise ValueError("no price variation: elasticity is not identified")
    X = np.column_stack([np.ones_like(x), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    n = len(y)
    if robust:
        h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
        Xs = X * (resid / (1 - h))[:, None]        # HC3: residual inflated by leverage
        meat = Xs.T @ Xs
        cov = xtx_inv @ meat @ xtx_inv
    else:
        cov = xtx_inv * (resid @ resid) / (n - 2)
    se = float(np.sqrt(cov[1, 1]))
    tcrit = stats.t.ppf(1 - alpha / 2, n - 2)
    eps = -float(beta[1])
    r2 = 1.0 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
    return ElasticityFit(eps, float(beta[0]), se, eps - tcrit * se, eps + tcrit * se, r2, n, alpha)


def bootstrap_ci(price, qty, alpha: float = 0.05, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    p, q = np.asarray(price, float), np.asarray(qty, float)
    est = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(p), len(p))
        est[i] = fit_elasticity(p[idx], q[idx], robust=False).eps
    return tuple(np.quantile(est, [alpha / 2, 1 - alpha / 2]))  # type: ignore[return-value]


def demand_ratio(eps: float, p0: float, p1: float) -> float:
    """Q1/Q0 under constant elasticity."""
    return (p1 / p0) ** (-eps)


def revenue_ratio(eps: float, p0: float, p1: float) -> float:
    """(P1*Q1)/(P0*Q0): rises on a price cut iff eps > 1."""
    return (p1 / p0) * demand_ratio(eps, p0, p1)


def yield_semi_elasticity(eps: float, modified_duration: float) -> float:
    """d ln Q / d y  =  eps * D_mod  (since d ln P = -D_mod dy). Links demand to rate moves."""
    return eps * modified_duration
