"""Check the angular event features, their time history and the constrained learned field."""

import numpy as np
import pytest

from . import island_transport_surrogate as sur


def _native():
    rng = np.random.default_rng(5141)
    c = 0.7 + rng.uniform(size=(8, 8, 8))
    s = rng.uniform(0.0, 0.02, size=c.shape) + 4 * rng.poisson(0.3, size=c.shape)
    s *= 0.8 * c.sum() / s.sum()
    return s, c


def test_event_energy_and_periodic_time_history():
    """An independent intermediate solve reproduces each cumulative event snapshot."""
    s, c = _native()
    t = np.array([0.0, 0.6, 0.83, 1.0])
    v = sur.transport_features(s, c, directions=96, times=t)
    assert v["closure_per_H"] < 1.0e-12
    assert np.max(np.diff(v["history"], axis=0)) < 2.0e-14
    for tau, x, r in zip(t, v["history"], v["escape_history_per_H"], strict=True):
        np.testing.assert_allclose(
            np.sum(c * (1 - x)) + r * c.sum(), tau * s.sum(), atol=2.0e-11
        )
    other = sur.transport_features(
        np.roll(s * 0.83, 3, 1), np.roll(c, 3, 1), directions=96
    )
    np.testing.assert_allclose(
        other["xhi"], np.roll(v["history"][2], 3, 1), atol=2.0e-12
    )
    short = sur.transport_features(s, c, directions=96, times=t, escape_only=True)
    assert short["history"] is None
    np.testing.assert_array_equal(
        short["escape_history_per_H"], v["escape_history_per_H"]
    )


def test_learned_shape_transfer_and_monotone_budget():
    """The native-only forecast matches its inventory and preserves the source-free endpoint."""
    s, c = _native()
    truth = sur.transport_features(s, c, directions=96)["xhi"]
    row = (17, s, c, None, None, truth, truth)
    with pytest.raises(ValueError, match="registered"):
        sur.fit([row], training_seeds=[19], redshift=6.5, box_len=16, directions=96)
    partial = sur.transport_features(0.75 * s, c, directions=96)
    prefix = (24, partial["xhi"], partial["escape_per_H"])
    m = sur.fit(
        [row],
        training_seeds=[17],
        redshift=6.5,
        box_len=16,
        directions=96,
        extra_exposures=[[prefix]],
    )
    assert m["prefix_constraints"] == 1
    with pytest.raises(ValueError, match="inventory"):
        sur.fit(
            [row],
            training_seeds=[17],
            box_len=16,
            directions=96,
            extra_exposures=[[(24, partial["xhi"], 0.5)]],
        )
    p, a = sur.predict(m, s, c, redshift=7.0, box_len=16, threads=3)
    p2, _ = sur.predict(m, s * (1.0 + 1.0e-4), c, redshift=7.0, box_len=16)
    assert a["encoder_threads"] == 1
    assert a["redshift_extrapolation"]
    assert np.max(p2 - p) < 1.0e-9
    assert a["relative_photon_residual"] < 1.0e-12
    empty = np.zeros((16,) * 3)
    e, a = sur.predict(m, empty, 1.0 + empty, box_len=32.0, redshift=20)
    assert a["geometry_extrapolation"]
    assert np.all(e == 1)
    assert a["predicted_unabsorbed"] == 0
    ionized, full = sur.predict(
        {**m, "warp": [0.04, 0.0, 0.0]}, 3 * c, c, box_len=16.0, redshift=3.0
    )
    np.testing.assert_array_equal(ionized, np.zeros_like(c))
    np.testing.assert_allclose(full["predicted_unabsorbed"], 2 * c.sum())
    with pytest.raises(ValueError, match="spacing"):
        sur.predict(m, s, c, box_len=32.0)


def test_first_escape_and_scalar_flux_timing():
    """Uniform emitters first clear at c/s; their net flux then escapes the domain."""
    c = np.ones((5,) * 3)
    times = np.array([0.25, 0.5, 0.6, 1.0])
    bright = sur.transport_features(2 * c, c, directions=96, escape_times=times)
    assert bright["first_escape_time"] == 0.5
    np.testing.assert_allclose(
        bright["extra_escape_history_per_H"],
        np.maximum(0.0, 2 * times - 1),
        atol=1.0e-12,
    )
    dim = sur.transport_features(0.5 * c, c, directions=96, escape_times=times)
    assert dim["first_escape_time"] == 1.0
    np.testing.assert_array_equal(dim["extra_escape_history_per_H"], 0.0)
