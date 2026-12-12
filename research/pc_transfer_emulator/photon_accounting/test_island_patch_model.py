"""Test Fourier gradients, budget projection and spatial symmetries of the patch decoder."""

import json

import numpy as np
import pytest

from . import island_patch_model as patch


@pytest.mark.parametrize("cropped", [False, True])
def test_power_derivative(cropped: bool) -> None:
    """The derivative includes shell powers, apodization and removal of the weighted mean."""
    rng = np.random.default_rng(51)
    b, t, step = rng.random((3, 16, 16, 16))
    geom = patch._fft_setup(16, cropped)
    _, target = patch._transform(t, geom)
    _, grad = patch._spectral(b, [target], geom)
    eps = 2.0e-6
    high = patch._spectral(b + eps * step, [target], geom)[0]
    low = patch._spectral(b - eps * step, [target], geom)[0]
    assert (high - low) / (2 * eps) == pytest.approx(
        float((grad * step).sum()), abs=5.0e-8
    )


def test_heldout_budget_bounds_and_periodic_translation() -> None:
    """Forecasts preserve the independently learned inventory after translating the field."""
    rng = np.random.default_rng(71)
    c = rng.uniform(0.7, 1.2, (16,) * 3)
    s = rng.uniform(0.0, 2.0, c.shape)
    upper = patch.local_bound(s, c, 6.5, 32.0)
    base = 0.8 * upper
    reserve = float(s.sum() - np.sum(c * (1.0 - base)))
    truth = upper * (0.35 + 0.25 * c)
    sample = (3, s, c, base, reserve, truth, truth)
    with pytest.raises(ValueError, match="training seed"):
        patch.fit([sample], box_len=32.0, training_seeds=[4])
    model = json.loads(
        json.dumps(patch.fit([sample], box_len=32.0, training_seeds=[3]))
    )
    field, audit = patch.predict(model, s, c, base, reserve, box_len=32.0)
    assert np.all((field >= 0) & (field <= upper))
    assert audit["relative_photon_residual"] < 2.0e-13
    moved = [np.roll(a, 4, axis=2) for a in (s, c, base)]
    again, _ = patch.predict(model, *moved, reserve, box_len=32.0)
    np.testing.assert_allclose(again, np.roll(field, 4, axis=2), atol=2.0e-13, rtol=0)
    dark, report = patch.predict(
        model, np.zeros_like(s), c, np.ones_like(s), 0.0, box_len=32.0
    )
    np.testing.assert_array_equal(dark, np.ones_like(c))
    assert report["relative_photon_residual"] == 0.0


def test_exact_neutral_endpoint_when_capacity_weights_round_up() -> None:
    """No photons may be absorbed when normalized weights sum just above one."""
    upper = np.ones(2)
    weights = np.full(2, np.nextafter(0.5, 1.0))
    assert np.dot(weights, upper) > 1.0
    field = patch._mass(np.array([-10.0, 2.0]), upper, weights, 1.0)
    np.testing.assert_array_equal(field, upper)


def test_periodic_patch_indices() -> None:
    """Every sampled patch is a contiguous periodic cube, reproducibly assigned by seed."""
    ids = patch._ids(32, 5)
    np.testing.assert_equal(ids, patch._ids(32, 5))
    cubes = np.array(np.unravel_index(ids, (32,) * 3)).reshape(3, 4, 16, 16, 16)
    for axis in range(3):
        np.testing.assert_equal(np.diff(cubes[axis], axis=axis + 1) % 32, 1)
