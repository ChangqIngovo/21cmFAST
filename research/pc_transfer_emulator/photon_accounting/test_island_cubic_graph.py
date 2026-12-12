"""Gradient, large-volume halo, equivariance and selection checks for the residual."""

import numpy as np
import pytest

from . import island_competition_model as model
from . import island_cubic_graph as graph
from . import island_graph_training as training


@pytest.mark.parametrize("kind", graph.KINDS)
def test_vjp(kind):
    """Check reverse differentiation against central directional differences."""
    rng = np.random.default_rng(17)
    w = [a.astype(float) for a in training.initial(kind, 3, rng, width=7, edge=3)]
    f = rng.normal(size=(64, 24))
    idx = graph.neighbours(4)
    d = rng.normal(size=64)
    _, cache = graph._run(f, idx, w, kind, training=True)
    grad = training._backward(f, idx, w, kind, cache, d)
    vector = [rng.normal(size=a.shape) for a in w]

    def objective(h):
        shifted = [a + h * b for a, b in zip(w, vector, strict=True)]
        return graph._run(f, idx, shifted, kind) @ d

    analytic = sum((x * y).sum() for x, y in zip(grad, vector, strict=True))
    np.testing.assert_allclose(
        analytic, (objective(1e-6) - objective(-1e-6)) / 2e-6, atol=2e-8
    )


def _row(seed, n=6):
    rng = np.random.default_rng(seed)
    shape = (n,) * 3
    c = rng.uniform(0.5, 1.5, shape)
    s = rng.random(shape) * c
    u = rng.uniform(0.2, 1, shape)
    x = u * rng.uniform(0.02, 0.99, shape)
    y = u * rng.uniform(0.02, 0.99, shape)
    f, odds = graph.inputs(c / c.mean(), s / c.mean(), u, x, x, x, 6.5)
    return {
        "f": f,
        "l": odds,
        "x": x,
        "u": u,
        "y": y,
        "rho": c,
        "seed": seed,
        "arm": "a",
        "k": 32,
    }, s


@pytest.mark.parametrize("kind", graph.KINDS)
def test_mass_cubic_and_periodic(kind):
    """Check translations, reflections, permutations, bounds and exact mass."""
    row, s = _row(119)
    x, c, u = (row[k] for k in ("x", "rho", "u"))
    head = model._network(training.fit_member([row], kind=kind, steps=3), {119}, 0.75)
    mass = np.average(x, weights=c)

    def evaluate(s, c, x, u):
        return graph.apply(head, s, c, x, u, mass, x, x, redshift=6.5)

    y = evaluate(s, c, x, u)
    assert np.max(np.abs(y - x)) > 1e-5
    assert np.all((y >= 0) & (y <= u))
    assert abs(np.average(y, weights=c) - mass) < 1e-13

    def transform(a):
        return np.roll(a[::-1].transpose(1, 2, 0), 3, axis=1)

    np.testing.assert_allclose(
        evaluate(*map(transform, (s, c, x, u))), transform(y), atol=3e-7
    )
    assert np.array_equal(y, evaluate(s, c, x, u))
    head["members"][0]["weights"][0] = []
    with pytest.raises(ValueError, match="weights"):
        evaluate(s, c, x, u)


def test_tiling_and_training_halo():
    """Check large-volume tiling and central training patches against a full graph."""
    rng = np.random.default_rng(147)
    row, _ = _row(17, n=33)
    f = row["f"]
    w = training.initial("straight", 2, rng, width=6, edge=4)
    result = graph._forward(f, 33, w, "straight")
    truth = graph._run(f, graph.neighbours(33), w, "straight")
    np.testing.assert_allclose(result, truth, atol=1e-7)
    patch, idx, core, (_, _, _, y) = training._crop(row, 2, 6, rng)
    index = np.argsort(row["y"].ravel())
    match = index[np.searchsorted(row["y"].ravel()[index], y)]
    np.testing.assert_allclose(
        graph._run(patch, idx, w, "straight")[core], truth[match], atol=1e-7
    )


def test_fold_screen():
    """Require a simultaneous improvement before adoption."""
    base = {
        "mae": 0.01,
        "primary": True,
        "power": True,
        "grid": True,
        "wrong_cells": 17,
        "false": 1,
        "missed": 1,
    }
    improved = dict(base, mae=0.009, wrong_cells=16)
    assert model._selection([{"control": base, "trial": improved}])
    for key, value in {
        "mae": 0.011,
        "primary": False,
        "power": False,
        "grid": False,
        "wrong_cells": 17,
        "false": 2,
        "missed": 2,
    }.items():
        assert not model._selection(
            [{"control": base, "trial": {**improved, key: value}}]
        )
    assert not model._selection([])


def test_training_excludes_the_other_arm_of_the_same_seed(monkeypatch):
    """Hold out both arms of the same seed in each fold."""
    rows = []
    for seed in (1, 2, 3):
        row, _ = _row(seed)
        rows.extend((row, dict(row, arm="b")))
    calls = []
    fit = training.fit_member

    def logged(records, **kwargs):
        calls.append([r["seed"] for r in records])
        return fit(records, **kwargs)

    monkeypatch.setattr(training, "fit_member", logged)
    monkeypatch.setattr(model, "_selection", lambda folds: False)
    head, report = model._select(rows, {1, 2, 3}, steps=1)
    assert head is None
    assert not report["selected"]
    assert len(report["folds"]) == 6
    assert calls == [[2, 2, 3, 3], [1, 1, 3, 3], [1, 1, 2, 2]] * 3
    assert not model._select(rows[:-1], {1, 2, 3}, steps=1)[1]["selected"]
