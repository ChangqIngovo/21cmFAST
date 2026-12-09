"""Validate shared absolute photon doses and monotone cellwise interpolation."""

import numpy as np
import pytest

from . import island_monotone_pulse as model
from . import island_sparse_pulse_audit as relative
from . import island_v3_study as original_gates


def _fields():
    rng = np.random.default_rng(882110)
    c = rng.uniform(0.75, 1.25, (4,) * 3)
    s = 0.02 + 1.5 * rng.poisson(0.5, c.shape)
    s *= model.TRAINING_PIVOT * c.sum() / s.sum()
    return s, c


def test_native_pivot_matches_original_at_32_and_interpolates_every_budget():
    """At the trained yield both schemes have the same pulse; the halfway dose is a convex mixture."""
    s, c = _fields()
    options = {"redshift": 6.5, "box_len": 8.0, "periods": 2, "directions": 96}
    scales = [33 / 32, 1.0, 32.5 / 32, 0.0]
    rows = model.predict_scales(s, c, scales, **options)
    raw = relative.predict(s, c, **options)
    np.testing.assert_allclose(rows[1]["xHI"], raw["xHI"], atol=5e-13, rtol=0)
    for key in ("xHI", "pending_per_H", "escaped_per_H", "absorbed_per_H"):
        np.testing.assert_allclose(
            rows[2][key], 0.5 * (rows[1][key] + rows[0][key]), atol=2e-14, rtol=0
        )
    for r in rows:
        np.testing.assert_allclose(
            r["emitted_per_H"],
            r["absorbed_per_H"] + r["escaped_per_H"] + r["pending_per_H"],
            atol=2e-14,
        )
        assert r["relative_photon_residual"] < 1e-12
    np.testing.assert_array_equal(rows[-1]["xHI"], 1.0)


def test_tiny_zero_and_high_emission_are_explicit(tmp_path):
    """Preserve sub-ULP absorption and continue a fully transparent finite box to high fluence."""
    c = np.ones((3,) * 3)
    opt = {"box_len": 6.0, "redshift": 6.5, "periods": 2, "directions": 96}
    zero = model.predict(np.zeros_like(c), c, checkpoint=tmp_path / "zero.npz", **opt)
    tiny = model.predict(1e-22 * c, c, **opt)
    high = model.predict(1000 * c, c, **opt)
    assert zero["lower_knot"] == zero["upper_knot"] == 0
    assert zero["absorbed_per_H"] == zero["escaped_per_H"] == zero["pending_per_H"] == 0
    assert (tmp_path / "zero.npz").exists()
    np.testing.assert_array_equal(tiny["xHI"], 1.0)
    assert tiny["absorbed_per_H"] == pytest.approx(1e-22, rel=5e-13, abs=0.0)
    assert tiny["field_absorbed_per_H"] == 0
    assert tiny["field_ledger_residual_per_H"] == pytest.approx(1e-22, abs=0.0)
    assert high["absorbed_per_H"] == pytest.approx(1.0, abs=1e-12)
    assert high["unabsorbed_per_H"] == pytest.approx(999.0, abs=2e-12)
    assert high["relative_photon_residual"] < 1e-12


def test_restart_preserves_native_trajectory_and_does_not_accept_mismatched_inputs(
    tmp_path, monkeypatch
):
    """Restarting between pulses preserves the recorded neighboring fields and fluxes."""
    s, c = _fields()
    factors = (0.999, 0.99999, 1.0, 1.00001, 1.001)
    opt = {"redshift": 6.5, "box_len": 8.0, "periods": 2, "directions": 96}
    baseline = model.predict_scales(s, c, factors, **opt)
    regular = model._one_pulse
    calls = 0

    def interrupt(*args):
        nonlocal calls
        calls += 1
        if calls == 7:
            raise RuntimeError("simulated interruption")
        return regular(*args)

    cp = tmp_path / "checkpoint.npz"
    monkeypatch.setattr(model, "_one_pulse", interrupt)
    with pytest.raises(RuntimeError, match="interruption"):
        model.predict_scales(s, c, factors, checkpoint=cp, **opt)
    monkeypatch.setattr(model, "_one_pulse", regular)
    with pytest.raises(ValueError, match="Changed fixed-fluence"):
        model.predict_scales(1.01 * s, c, factors, checkpoint=cp, **opt)
    resumed = model.predict_scales(s, c, factors, checkpoint=cp, **opt)
    assert original_gates.response_metrics([r["xHI"] for r in resumed])["pass"]
    for a, b in zip(baseline, resumed, strict=True):
        for key in ("xHI", "escaped_per_H", "pending_per_H"):
            np.testing.assert_array_equal(a[key], b[key])
    with np.load(cp, allow_pickle=False) as f:
        payload = {key: f[key] for key in f.files}
    payload["neutral"].flat[0] += 0.01
    np.savez(cp, **payload)
    with pytest.raises(ValueError, match="Damaged fixed-fluence"):
        model.predict_scales(s, c, factors, checkpoint=cp, **opt)
