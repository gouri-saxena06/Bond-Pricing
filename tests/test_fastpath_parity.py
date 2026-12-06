from datetime import date
from decimal import Decimal as D

import numpy as np
import pytest

from bondengine import fastpath as fp
from bondengine.cashflows import build_cashflows
from bondengine.pricing import analytics, clean_price, dirty_price, yield_from_dirty
from bondengine.randgen import random_bonds

N = 250


@pytest.fixture(scope="module")
def world():
    pairs = random_bonds(N, seed=99)
    sets = [build_cashflows(b, s) for b, s in pairs]
    ys = np.random.default_rng(1).uniform(-0.005, 0.2, N).round(6)
    return sets, fp.compile_cashflows(sets), ys


def test_clean_and_dirty_price_parity_with_decimal_reference(world):
    sets, batch, ys = world
    ref_d = np.array([float(dirty_price(c, D(str(y)))) for c, y in zip(sets, ys)])
    ref_c = np.array([float(clean_price(c, D(str(y)))) for c, y in zip(sets, ys)])
    assert np.max(np.abs(fp.dirty_price(batch, ys) - ref_d)) < 1e-10
    assert np.max(np.abs(fp.clean_price(batch, ys) - ref_c)) < 1e-10


def test_analytics_parity(world):
    sets, batch, ys = world
    a = fp.analytics(batch, ys)
    for i in range(0, N, 5):
        r = analytics(sets[i], D(str(ys[i])))
        assert abs(a["modified"][i] - float(r.modified)) < 1e-10
        assert abs(a["macaulay"][i] - float(r.macaulay)) < 1e-10
        assert abs(a["convexity"][i] - float(r.convexity)) < 1e-8
        assert abs(a["dv01"][i] - float(r.dv01)) < 1e-10


def test_vectorised_yield_solver_matches_reference_and_round_trips(world):
    sets, batch, ys = world
    tgt = fp.dirty_price(batch, ys)
    sol = fp.yield_from_dirty(batch, tgt)
    assert not np.isnan(sol).any()
    assert np.max(np.abs(fp.dirty_price(batch, sol) - tgt)) < 1e-9      # price-space residual
    for i in range(0, N, 25):
        assert abs(sol[i] - float(yield_from_dirty(sets[i], D(float(tgt[i]))))) < 1e-7


def test_unbracketable_price_returns_nan_not_garbage(world):
    _, batch, _ = world
    out = fp.yield_from_dirty(batch, np.full(len(batch), 1e12))
    assert np.isnan(out).all()


def test_row_independence_and_permutation_invariance(world):
    _, batch, ys = world
    perm = np.random.default_rng(3).permutation(len(batch))
    shuffled = fp.CompiledBatch(batch.cf[perm], batch.t[perm], batch.freq[perm], batch.accrued[perm])
    assert np.array_equal(fp.clean_price(batch, ys)[perm], fp.clean_price(shuffled, ys[perm]))   # bitwise


def test_zero_padding_does_not_change_prices(world):
    _, batch, ys = world
    pad = lambda a: np.hstack([a, np.zeros((a.shape[0], 7))])
    padded = fp.CompiledBatch(pad(batch.cf), pad(batch.t), batch.freq, batch.accrued)
    # NumPy's pairwise summation may change last bits when row length changes: tolerance, not bitwise.
    assert np.allclose(fp.clean_price(batch, ys), fp.clean_price(padded, ys), rtol=1e-13, atol=1e-12)


def test_domain_error_on_invalid_yield(world):
    _, batch, ys = world
    with pytest.raises(ValueError):
        fp.clean_price(batch, np.full(len(batch), -5.0))
