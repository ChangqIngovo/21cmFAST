"""Numerical and experimental controls for the response pilot."""

import numpy as np
import pytest
from scipy.special import expit

from . import island_aperture as net
from . import island_aperture_training as training
from . import island_distilled_score as score
from . import island_geometry_data as cohort
from . import island_geometry_pilot as prior
from . import island_ordered_pilot as pilot
from . import island_response_pilot as response


def test_pair_registration(tmp_path):
    """Exclude all earlier evaluation, calibration, and training initial conditions."""
    training_cases = [
        case for split in cohort.RESPONSE.values() for case in split.values()
    ]
    assert len(training_cases) == 184
    new = {v[0] for v in training_cases}
    old = {
        v[0] for group in (*pilot.SPLITS.values(), cohort.TRAIN) for v in group.values()
    }
    develop = {v[0] for name in prior.PANELS for v in score._cases(name).values()}
    assert len(new) == 22
    assert not new & (old | develop)
    seen = new | old | develop
    for panel, count in zip(response.NEW, (22, 12), strict=True):
        cases = score._cases(panel)
        ids = {v[0] for v in cases.values()}
        assert len(cases) == count
        assert not ids & seen
        seen.update(ids)
        for name, case in cases.items():
            for q in (384, 1536):
                assert score._checkpoint(tmp_path, case, q) == tmp_path / name / f"d{q}"
    z8 = next(v for v in training_cases if v[2] == 8)
    for orig, expected in zip(pilot._inputs(z8), score._native(z8[:4]), strict=True):
        np.testing.assert_array_equal(orig, expected)


@pytest.mark.parametrize("front", [True, False])
def test_auxiliary_losses(front):
    """Differentiate through the constrained shift with spectral, mean and soft BCE loss."""
    rng = np.random.default_rng(8923)
    z, v = rng.normal(size=(2, 6, 6, 6))
    u, c, y = rng.uniform(0.35, 1, (3, 6, 6, 6))
    u[:, 0] = 0
    y *= u

    def loss(logits):
        value, _ = training.train._objective(logits, u, y, c, 0.016)
        x = training.train._capped_odds(logits, u, c, np.average(y, weights=c))
        value += 0.3 * np.hypot(np.mean(x - y), 0.0008)
        if front:
            t = expit((y - 0.9) / 0.004)
            a = (x - 0.9) / 0.025
            value += (
                6
                * 0.025
                * np.sum(np.logaddexp(0, a) - t * a)
                / max(1, (u > 0.85).sum())
            )
        return value

    g = training._loss_gradient(z, u, c, y, 0.016, front)
    h = 1.0e-5
    assert abs(g.sum()) < 1.0e-12
    assert not np.any(g[:, 0])
    assert np.sum(g * v) == pytest.approx(
        (loss(z + h * v) - loss(z - h * v)) / (2 * h), abs=1.0e-8
    )


def test_cubic_symmetry_and_caps():
    """The face residual must commute with axis swaps, reflections and periodic shifts."""
    rng = np.random.default_rng(562)
    s, c, a, b, u = rng.uniform(0.1, 1.2, (5, 7, 7, 7))
    u = np.minimum(u, 1.0)
    u[:, 0] = 0
    a = np.minimum(0.49 * a, u)
    b = np.minimum(0.49 * b, u)
    x = (a + b) * 0.5

    def turn(g):
        return np.roll(g.swapaxes(0, 2)[::-1], 2, axis=1)

    f = net.features(s, c, 6.5, u, a, b, x)
    test = net.features(turn(s), turn(c), 6.5, turn(u), turn(a), turn(b), turn(x))
    np.testing.assert_allclose(
        turn(f.reshape((*x.shape, -1))).reshape(f.shape), test, atol=2e-6
    )
    rows = [{"f": f, "x": x, "rho": c, "u": u, "k": 32, "y": a, "seed": 43}]
    h = training.fit(rows, steps=2)
    h["early"] = training.fit(
        rows, steps=3, batch=160, spectral_weight=0, spectral_epochs=1, front=True
    )
    assert h["early"]["full_spectral_steps"] == 1
    for mass in (0.02, 0.2, 0.31):
        result = net.apply(h, s, c, x, u, mass, a, b, redshift=6.5)
        assert np.average(result, weights=c) == pytest.approx(mass, abs=1e-12)
        assert np.all((result >= 0) & (result <= u))
    with pytest.raises(ValueError, match="minibatch"):
        training.fit(rows, batch=20, steps=2, spectral_weight=0.02)


def test_selection_rejects_tradeoff():
    """An MAE improvement cannot hide new false islands or lost spectrum gates."""
    control = {
        "mae": 0.02,
        "primary": True,
        "power": True,
        "grid": True,
        "wrong_cells": 13,
        "false": 1,
        "missed": 2,
    }
    updated = {**control, "mae": 0.018}

    def choose(**overrides):
        return training._select(
            [{"control": control, "trial": {**updated, **overrides}}]
        )

    assert choose()
    assert not choose(false=2)
    assert not choose(primary=False)
    assert not choose(missed=3)


def test_final_panel_and_new_training_are_disjoint():
    """Forbid IC reuse across both rounds of evaluation and all training splits."""
    earlier = {
        v[0]
        for split in (*pilot.SPLITS.values(), cohort.TRAIN, *cohort.RESPONSE.values())
        for v in split.values()
    }
    earlier.update(
        v[0] for name in response.PANELS for v in score._cases(name).values()
    )
    train = {r[0] for r in cohort.TRANSITION.values()}
    final = {r[0] for r in score._cases(response.EXTRA_PANEL).values()}
    assert len(cohort.TRANSITION) == 60
    assert len(train) == 6
    assert not train & earlier
    assert len(final) == 10
    assert not final & (earlier | train)


def test_tail_redistribution_respects_strong_cells():
    """A single tail proposal preserves the exact mask and neutral mass."""
    from . import island_geometry_model as geometry

    rng = np.random.default_rng(317)
    c = rng.uniform(0.4, 2, (8, 8, 8))
    x = rng.uniform(1e-10, 0.003, c.shape)
    upper = rng.uniform(0.01, 1, c.shape)
    x[0, 0, :3] = [0.9, np.nextafter(0.9, 1.0), 0.98]
    upper[0, 0, :3] = 1.0
    x[2] = 0.0
    upper[2] = 0.0
    m = np.average(x, weights=c)
    y = geometry._concentrate(x, upper, c, m)
    assert np.average(y, weights=c) == pytest.approx(m, abs=1.0e-12)
    assert np.all((y >= 0) & (y <= upper))
    np.testing.assert_array_equal(y > 0.9, x > 0.9)
    assert not np.allclose(y, x)
    np.testing.assert_array_equal(geometry._concentrate(x, upper, c, 0.03), x)
