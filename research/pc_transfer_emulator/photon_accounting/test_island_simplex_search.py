"""Numerical and grouping checks for the frozen convex-mixture replay."""

import numpy as np
import pytest

from . import island_simplex_search as screen


def _row(x, y, c, coarse=None, seed=5):
    # A shared source s=c gives reserve/H = hydrogen-weighted neutral mass.
    c = np.asarray(c, dtype=float)
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    q = (x * c).sum(axis=(1, 2, 3)) / c.sum()
    t = np.average(y, weights=c)
    return (
        (seed, "dense", 6.5),
        "example",
        y,
        y if coarse is None else coarse,
        c,
        c,
        t,
        x,
        q,
    )


def _compare(row, weights):
    fast = next(screen.evaluate([row], weights))[1]
    direct = np.stack(
        [screen._audit(row, w)[: len(screen.METRICS)] for w in weights], axis=1
    )
    np.testing.assert_array_equal(fast[:12], direct[:12])
    np.testing.assert_allclose(fast[12:], direct[12:], rtol=1e-11, atol=2e-13)


def test_lattice():
    """Cover all one-, two- and three-way supports without duplication."""
    weights = np.stack(list(screen.lattice(5)))
    assert len(weights) == 5 + 10 * 7 + 10 * 21
    np.testing.assert_array_equal(weights[:5], np.eye(5))
    np.testing.assert_array_equal(weights[5], [0.125, 0.875, 0, 0, 0])
    np.testing.assert_array_equal(weights[-1], [0, 0, 0.75, 0.125, 0.125])
    assert np.unique(weights, axis=0).shape == weights.shape
    assert np.all(weights.sum(axis=1) == 1)
    assert np.all(weights >= 0)
    assert np.all((8 * weights) % 1 == 0)


@pytest.mark.parametrize("n", [8, 16])
def test_periodic_and_fourier_match_auditor(n):
    """Both registered grid sizes include a seam-crossing island and fragile bridge."""
    rng = np.random.default_rng(91 + n)
    shape = (n,) * 3
    c = rng.uniform(0.2, 1.7, shape)
    y = rng.uniform(0.15, 0.62, shape)
    y[0, 1, 2] = y[-1, 1, 2] = 0.97
    y[2, 1, 2] = 0.94
    y[1, 1, 2] = 0.865
    yc = y.copy()
    yc[2, 1, 2] = 0.89
    x = np.stack([y, y + rng.normal(0, 0.01, shape), 0.97 * y])
    x[1, 1, 1, 2] = 0.985
    x[2, 5, 4, 5] = 0.98
    x[2, -1, 1, 2] = 0.84
    _compare(_row(x, y, c, yc), np.stack(list(screen.lattice(3))))


def test_roundoff_floor_exact():
    """One weighted cell can lie exactly at, below or above its own ion ULP."""
    rng = np.random.default_rng(9187)
    c = rng.uniform(0.35, 1.6, (8,) * 3)
    floor = 1.0 - np.nextafter(c, 0.0) / c
    x = np.zeros((5, *c.shape))
    x[1, 2, 3, 1] = 8 * floor[2, 3, 1]
    x[2, 1, 2, 3] = np.nextafter(8 * floor[1, 2, 3], 1.0)
    x[3] = floor
    x[4, 3, 4, 5] = 1e-9
    w = np.stack(list(screen.lattice(len(x))))
    result = screen._endpoint(x, c, w, 1 / 8)
    assert result[5 + 6]
    assert not result[5 + 7 + 6]
    _compare(_row(x, floor, c), w)


def test_neutral_end_uses_rounded_mixture():
    """A sub-ULP weighted deficit can round back to exact unity."""
    c = np.random.default_rng(9187).uniform(0.35, 1.6, (8,) * 3)
    y = np.ones_like(c)
    x = np.stack([y, y, y])
    x[1, 0, 0, 0] = np.nextafter(1.0, 0.0)
    x[2, 1, 1, 1] = 0.98
    w = np.stack(list(screen.lattice(len(x))))
    assert screen._endpoint(x, c, w, 0.125, neutral=True)[9]
    _compare(_row(x, y, c), w)


def test_degenerate_reference_and_zero_forecast():
    """Check the ordinary zero-power decision and the finite screening loss."""
    c = np.ones((8,) * 3)
    y = 0.5 * c
    fluctuating = y.copy()
    fluctuating[2, 3, 4] = 0.62
    w = np.stack(list(screen.lattice(2)))
    _compare(_row(np.stack([y, fluctuating]), y, c), w)
    _compare(_row(np.stack([0 * c, fluctuating]), fluctuating, c), w)


def test_seed_groups_are_reproducible_and_balanced():
    """Paired coevals stay together across independently shuffled input lists."""
    seeds = list(range(101, 151, 2))
    groups = screen._folds(seeds * 2)
    assert groups == screen._folds(reversed(seeds))
    assert set(groups.values()) == set(range(6))
    assert (
        max(np.bincount(list(groups.values())))
        - min(np.bincount(list(groups.values())))
        == 1
    )
    order = np.random.default_rng(71216).permutation(seeds)
    assert [groups[s] for s in order] == [k % 6 for k in range(len(seeds))]


def test_no_held_out_votes():
    """The only nontrivial target cannot affect its own selected mixture."""
    c = np.random.default_rng(91).uniform(0.2, 1.7, (8,) * 3)
    a = np.full_like(c, 0.7)
    b = np.full_like(c, 0.4)
    x = np.stack([a, b])
    rows = [_row(x, b if seed == 1 else a, c, seed=seed) for seed in range(1, 13, 2)]
    report = screen._replay(rows, [screen._BASELINE, "other"])
    idx = screen._folds(range(1, 13, 2))[1]
    assert report["grouped"]["folds"][idx]["weights"] == {screen._BASELINE: 1.0}
    assert sum(z["fields"] > 0 for z in report["grouped"]["folds"]) == 6
    assert sum(z["fields"] > 0 for z in report["exploratory_seed_modulo"]["folds"]) == 3


@pytest.mark.parametrize("w", [[[-0.1, 1.1]], [[0.2, 0.9]], [[np.nan, 1.0]], []])
def test_invalid_weights(w):
    """Reject extrapolation, malformed coefficients and empty searches."""
    with pytest.raises(ValueError, match="convex"):
        list(screen.evaluate([], w))
