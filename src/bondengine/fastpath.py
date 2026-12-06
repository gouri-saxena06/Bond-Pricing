"""Vectorised float64 batch pricer.

Cash flows are compiled ONCE from the exact reference `CashflowSet` (single source of truth) into
padded matrices; repricing on a market-data tick is then pure NumPy. Parity with the Decimal
reference path is enforced by tests (tolerance stated in SUBMISSION.md).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from .cashflows import CashflowSet, build_cashflows
from .instruments import Bond


@dataclass(frozen=True)
class CompiledBatch:
    cf: np.ndarray        # (N, K) cash amounts per 100 original face, zero padded
    t: np.ndarray         # (N, K) exponents in periods, zero padded
    freq: np.ndarray      # (N,)
    accrued: np.ndarray   # (N,) per 100 face

    def __len__(self) -> int:
        return self.cf.shape[0]

    def tile(self, reps: int) -> "CompiledBatch":
        return CompiledBatch(np.tile(self.cf, (reps, 1)), np.tile(self.t, (reps, 1)),
                             np.tile(self.freq, reps), np.tile(self.accrued, reps))


def compile_cashflows(sets: Sequence[CashflowSet]) -> CompiledBatch:
    n, k = len(sets), max(len(s.flows) for s in sets)
    cf, t = np.zeros((n, k)), np.zeros((n, k))
    for i, s in enumerate(sets):
        scale = s.price_scale
        for j, f in enumerate(s.flows):
            cf[i, j] = float(f.amount * scale)
            t[i, j] = float(f.t.numerator) / float(f.t.denominator)
    return CompiledBatch(cf, t, np.array([s.frequency for s in sets], dtype=float),
                         np.array([float(s.accrued * s.price_scale) for s in sets]))


def compile_batch(bonds: Sequence[Bond], settles: Sequence[date]) -> CompiledBatch:
    return compile_cashflows([build_cashflows(b, s) for b, s in zip(bonds, settles)])


def _disc(b: CompiledBatch, y: np.ndarray) -> np.ndarray:
    r = y / b.freq
    if np.any(r <= -1.0):
        raise ValueError("yield must satisfy 1 + y/f > 0")
    return np.exp(-b.t * np.log1p(r)[:, None])


def dirty_price(b: CompiledBatch, y: np.ndarray) -> np.ndarray:
    return (b.cf * _disc(b, y)).sum(axis=1)


def clean_price(b: CompiledBatch, y: np.ndarray) -> np.ndarray:
    return dirty_price(b, y) - b.accrued


def analytics(b: CompiledBatch, y: np.ndarray) -> dict[str, np.ndarray]:
    disc = _disc(b, y)
    base = (1.0 + y / b.freq)[:, None]
    w = b.cf * disc
    pv = w.sum(axis=1)
    d1 = (w * b.t / b.freq[:, None] / base).sum(axis=1)
    d2 = (w * b.t * (b.t + 1) / (b.freq[:, None] ** 2) / base**2).sum(axis=1)
    mod = d1 / pv
    return {"dirty": pv, "clean": pv - b.accrued, "modified": mod, "macaulay": mod * base[:, 0],
            "convexity": d2 / pv, "dv01": mod * pv * 1e-4}


def yield_from_dirty(b: CompiledBatch, target: np.ndarray, tol: float = 1e-13, max_iter: int = 100) -> np.ndarray:
    """Vectorised safeguarded Newton with a per-bond bisection bracket.

    Only unconverged rows are iterated (index compression), so cost shrinks as bonds converge.
    NaN where the target price is not bracketed by yields in [-50%, 500%].
    """
    n = len(b)
    lo, hi = np.full(n, -0.5), np.full(n, 5.0)
    ok = (dirty_price(b, lo) >= target) & (dirty_price(b, hi) <= target)
    x = np.full(n, 0.05)
    idx = np.flatnonzero(ok)
    for _ in range(max_iter):
        if idx.size == 0:
            break
        cf, t, f = b.cf[idx], b.t[idx], b.freq[idx]
        xi, loi, hii = x[idx], lo[idx], hi[idx]
        r = xi / f
        w = cf * np.exp(-t * np.log1p(r)[:, None])
        err = w.sum(axis=1) - target[idx]
        slope = -(w * t / f[:, None]).sum(axis=1) / (1.0 + r)
        loi = np.where(err > 0, xi, loi)
        hii = np.where(err <= 0, xi, hii)
        with np.errstate(divide="ignore", invalid="ignore"):
            nx = xi - err / slope
        bad = ~np.isfinite(nx) | (nx < loi) | (nx > hii)   # non-strict: an exact Newton fixed point sits ON the bracket edge
        nx = np.where(bad, 0.5 * (loi + hii), nx)
        done = (np.abs(nx - xi) <= tol) | (err == 0.0)
        x[idx], lo[idx], hi[idx] = nx, loi, hii
        idx = idx[~done]
    return np.where(ok, x, np.nan)
