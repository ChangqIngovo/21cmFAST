"""Check finite-path angular exposure, inventory bounds and emissivity response."""

import numpy as np
import pytest

from research.pc_analytic_emulator.late_candidate import local_bound

from . import island_escape_budget as budget


def test_terminal_exposure_and_periodic_invariance():
    """Uniform opening times admit exactly the remaining fraction of emission."""
    rng = np.random.default_rng(19)
    s, c = rng.uniform(0.1, 3.0, (16, 16, 16)), rng.uniform(0.5, 1.5, (16, 16, 16))
    onset = np.full_like(c, 0.25)
    assert budget.terminal_escape(s, c, onset, directions=96) == pytest.approx(
        0.75 * s.sum() / c.sum()
    )
    onset = rng.uniform(0.0, 1.0, s.shape)
    a = budget.terminal_escape(s, c, onset, directions=96)
    fields = [np.roll(x, 2, axis=0) for x in (s, c, onset)]
    assert budget.terminal_escape(*fields, directions=96) == pytest.approx(
        a, rel=1.0e-13
    )


def test_anchored_surplus_and_monotonic_inventory():
    """Directly absorbed and globally transported photon counts respect their bounds."""
    rng = np.random.default_rng(21)
    s, c = rng.lognormal(-0.9, 1.5, (16, 16, 16)), np.ones((16, 16, 16))
    s *= 0.88 / s.mean()
    fine = np.full_like(c, 0.12023)
    sample = (7, s, c, None, None, fine, None)
    with pytest.raises(ValueError, match="Unregistered"):
        budget.fit([sample], training_seeds=[8], box_len=32.0, escape_proxies=[0.0004])
    model = budget.fit(
        [sample], training_seeds=[7], box_len=32.0, escape_proxies=[0.0004]
    )
    kwargs = {"redshift": 6.5, "box_len": 32.0, "escape_proxy": 0.0004}
    q, res = budget.predict(model, s, c, **kwargs)
    assert q == pytest.approx(0.12023, abs=1.0e-14)
    assert res / c.size == pytest.approx(0.00023, abs=1.0e-14)
    old_q, old_nonlocal = 1.0, 0.0
    for factor in (0.0, 0.1, 0.5, 0.99, 1.0, 1.01, 1.05, 1.1, 1.2, 2.0):
        scaled = factor * s
        q, res = budget.predict(model, scaled, c, **kwargs)
        upper = local_bound(scaled, c, 6.5, 32.0)
        nonlocal_count = (upper.mean() - q) * c.size
        assert res >= 0
        assert q >= 0
        assert q <= old_q + 1.0e-13
        assert res + c.size * (1.0 - q) == pytest.approx(scaled.sum(), abs=1.0e-11)
        assert q <= upper.mean() + 1.0e-13
        if q > 0:
            assert nonlocal_count >= old_nonlocal - 1.0e-11
        old_q, old_nonlocal = q, nonlocal_count
    assert old_q == 0
    with pytest.raises(ValueError, match="geometry"):
        budget.predict(model, s, c, redshift=7.0, box_len=48.0, escape_proxy=0.0004)


def test_angular_history_fits_only_training_inventories_and_remains_monotone():
    """Recover a known temporal shift and preserve the local and nonlocal bounds."""
    rng = np.random.default_rng(420)
    c = rng.uniform(0.5, 1.5, (8,) * 3)
    s = rng.lognormal(-1.2, 1.8, c.shape)
    energy, phase = 0.87, 0.30
    s *= energy * c.sum() / s.sum()
    q = np.linspace(0.0, 1.75, 513)
    h = 0.007 * np.maximum(q - 0.52, 0.0) ** 2
    info = {
        "times": q / q[-1],
        "escape_history_per_H": h,
        "anchor_emitted_per_H": q[-1],
    }

    def inventory(scale):
        shifted = scale * energy + phase * energy / 32.0
        return np.interp(shifted, q, h) * (scale * energy / shifted)

    fine = np.full_like(c, 1.0 - energy + inventory(1.0))
    samples = [(7, s, c, None, None, fine, None)]
    trajectory = [(scale, inventory(scale)) for scale in (0.8, 0.9)]
    model = budget.fit(
        samples,
        box_len=16,
        training_seeds=[7],
        escape_proxies=[info],
        trajectories=[trajectory],
    )
    assert model["phase_doses"] == pytest.approx(phase, abs=1e-5)
    assert model["trajectory_points"] == 2
    response = budget.response_from_history(model, s, c, **info, box_len=16)
    qlast = 1.0
    transported = 0.0
    for energy_new in np.arange(0, 1.5, 0.01):
        field = s * (energy_new / energy)
        upper = local_bound(field, c, 6.5, 16)
        neutral, unused = budget.predict(
            model, field, c, response=response, upper=upper, box_len=16
        )
        nonlocal_absorbed = float(np.average(upper, weights=c)) - neutral
        assert 0 <= unused <= field.sum() + 1e-10
        assert neutral <= qlast + 1e-12
        if neutral > 0:
            assert nonlocal_absorbed >= transported - 1e-12
        assert unused / c.sum() + 1.0 - neutral == pytest.approx(energy_new, abs=1e-12)
        qlast, transported = neutral, nonlocal_absorbed


def test_dense_donor_surplus_matches_direct_absorption():
    """The angular time grid uses the same local finite-opacity curve as a coeval."""
    rng = np.random.default_rng(935)
    s = rng.lognormal(0, 2.0, (16,) * 3)
    s[s < 0.5] = 0
    c = rng.lognormal(0, 0.6, s.shape)
    rate = np.ascontiguousarray(s / s.mean())
    h = np.ascontiguousarray(c / c.mean())
    q = np.arange(1025) / 512
    for redshift in (3.0, 20.0):
        out = np.empty_like(q)
        depth = budget.OPACITY_PREFACTOR * (1 + redshift) ** 2
        assert not budget._library().local_surplus_curve(
            c.size, len(q), 2, depth, *[a.ctypes.data for a in (rate, h, q, out)]
        )
        for j in (0, 1, 20, 151, 870, 1024):
            field = rate * c.mean() * q[j]
            upper = local_bound(field, c, redshift, 32.0)
            expected = budget._inventory(field, c, upper)[-1] / c.sum()
            assert out[j] == pytest.approx(expected, abs=3e-13)


def test_new_emerging_channel_and_complete_inventory():
    """A newly opened path has limited phase correction and a fully clear cube no residual."""
    x = np.arange(0, 2.01, 0.0001)
    onset = 0.5998
    tail = 0.005 * np.maximum(0.0, x - onset)
    # Fully ionized at E=1.1, after the path carries the extra 0.1 H.
    i = np.searchsorted(x, 0.75)
    tail[i:] = np.maximum(tail[i:], tail[i] + (0.1 - tail[i]) * (x[i:] - 0.75) / 0.35)
    tail[x >= 1.1] = x[x >= 1.1] - 1
    elapsed = 0.60
    bounded = budget._phase_value(
        x, tail, 1.0, np.asarray(elapsed), 0.35, elapsed / 32.0
    )
    ordinary = np.interp(elapsed * (1 + 0.35 / 32), x, tail) / (1 + 0.35 / 32)
    assert 0 < np.interp(elapsed, x, tail) < bounded < ordinary
    rng = np.random.default_rng(21)
    c = rng.uniform(0.5, 1.5, (8,) * 3)
    s = rng.lognormal(0, 1.5, c.shape)
    s *= 0.87 * c.sum() / s.sum()
    model = budget.fit(
        [(7, s, c, None, None, np.full_like(c, 0.1301), None)],
        box_len=16.0,
        training_seeds=[7],
        escape_proxies=[0.0001],
    )
    response = budget.response_from_history(
        model,
        s,
        c,
        times=x / x[-1],
        escape_history_per_H=tail,
        anchor_emitted_per_H=x[-1],
        box_len=16,
    )
    neutral, reserve = budget.predict(
        model, s * 1.50 / 0.87, c, box_len=16, response=response
    )
    assert neutral == pytest.approx(0.0, abs=1.0e-14)
    assert reserve / c.sum() == pytest.approx(0.5)


def test_independent_native_fluence_matches_open_grid_path_integrals():
    """Independent 8L ray integrals recover the native uncalibrated boundary ledger."""
    from .island_transport_surrogate import transport_features

    rng = np.random.default_rng(2351)
    c = rng.uniform(0.40, 1.45, (8,) * 3)
    s = rng.lognormal(-1.0, 2.4, c.shape)
    s *= 0.99 * c.sum() / s.sum()
    times = np.asarray([0.6, 0.8, 0.95, 1.0])
    native = transport_features(
        s, c, directions=96, diffuse_directions=96, times=times, escape_only=True
    )
    photons, rate = budget.terminal_curve(s, c, native["opening"], times, directions=96)
    np.testing.assert_allclose(
        photons, native["escape_history_per_H"], atol=1.0e-13, rtol=2.0e-12
    )
    assert photons[-1] > 1.0e-6
    assert rate[-1] == pytest.approx(native["escape_rate_per_H"], rel=2.0e-11)


def test_long_path_subdose_flux_and_parent_limit():
    """Long paths integrate finite packet flux; 8L retains its original phase."""
    x = np.arange(1_025) / 1_024
    h = np.maximum(0.0, x - 0.68) ** 2 / 15.0
    energy, phase = 0.86, 0.33
    packet = energy / 32
    raw = budget._phase_value(x, h, 0.0, energy, phase, packet)
    assert budget._phase_value(x, h, 0.0, energy, phase, packet, 8) == raw
    corrected = budget._phase_value(x, h, 0.0, energy, phase, packet, 16)

    def integral(half):
        centre = (np.arange(32) + 0.5 + phase) * packet
        return np.sum(
            np.interp(centre + half * packet, x, h)
            - np.interp(centre - half * packet, x, h)
        ) / (2 * half)

    expected = raw + (integral(0.5 * np.sqrt(0.5)) - integral(0.5)) / (1 + phase / 32)
    assert corrected == pytest.approx(expected, abs=1e-14)
