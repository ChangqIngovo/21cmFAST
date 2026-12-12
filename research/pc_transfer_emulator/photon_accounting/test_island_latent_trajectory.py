"""Regression checks for native neural rollout and its constrained spectral readout."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_distilled_emulator as base
from . import island_latent_trajectory as trajectory


def test_spectral_readout_preserves_neutral_islands_and_hydrogen() -> None:
    """Apply a nonzero residual through the neutral threshold and its limiting values."""
    capacity = np.exp(np.linspace(-0.3, 0.3, 64)).reshape((4,) * 3)
    source = np.zeros_like(capacity)
    initial = np.linspace(0, 1, 64).reshape(capacity.shape)
    initial.flat[26:29] = [0.9 - 1e-9, 0.9, 0.9 + 1e-9]
    beta = np.linspace(-0.25, 0.22, 24).reshape(8, 3)
    corrected = trajectory._spectral_apply(beta, initial, source, capacity, 6.5, 8, 8)
    assert np.any(np.abs(corrected - initial) > 1e-4)
    assert corrected.min() >= 0
    assert corrected.max() <= 1
    np.testing.assert_equal(corrected > 0.9, initial > 0.9)
    np.testing.assert_allclose(corrected.flat[26:29], 0.9, atol=2e-8, rtol=0)
    assert np.average(corrected, weights=capacity) == pytest.approx(
        np.average(initial, weights=capacity), abs=1e-14
    )


def test_native_rollout_streams_supervised_states_and_holds_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Visit trajectory factories twice, predict from sources alone and restrict calibration."""
    source = np.zeros((4, 4, 4))
    source[0] = 1.35
    capacity = np.ones_like(source)
    parent = base.package_model({"training_seeds": [11]}, {"training_seeds": [11]})
    seen = []
    monkeypatch.setattr(base, "_reserve", lambda *args, **kwargs: 0.0)

    def field(_model, src, cap, *, target_mass, **_geometry):
        return np.maximum(0.0, 1 - src / cap) * (
            target_mass / np.average(np.maximum(0.0, 1 - src / cap), weights=cap)
        )

    monkeypatch.setattr(base, "_field", field)

    def samples():
        seen.append(True)
        stages = np.array([8, 16, 24, 32])
        truth = np.maximum(1 - stages[:, None, None, None] / 32 * source, 0)
        yield {
            "s": source,
            "c": capacity,
            "redshift": 6.5,
            "box_len": 8,
            "periods": 8,
            "stages": stages,
            "xhi_stages": truth,
            "seed": 12,
        }

    def zero_head(x, y, weight, epochs):
        assert x.shape[1] == 118
        assert len(x) == len(y) == len(weight)
        assert epochs == 1
        return {
            "mean": [0.0] * x.shape[1],
            "scale": [1.0] * x.shape[1],
            "target_scale": 1,
            "weights": [np.zeros((x.shape[1], 1)).tolist()],
            "bias": [[0.0]],
        }

    monkeypatch.setattr(trajectory, "_fit_model", zero_head)
    model = trajectory.fit(parent, samples, training_seeds=[12], epochs=1)
    assert len(seen) == 2
    for ratio in (0.999, 0.99999, 1.0, 1.00001, 1.001):
        xhi, audit = trajectory.predict(
            model, ratio * source, capacity, redshift=6.5, box_len=8
        )
        upper = trajectory.local_bound(ratio * source, capacity, 6.5, 8)
        assert np.all(xhi >= 0)
        assert np.all(xhi <= upper + 1e-14)
        assert abs(audit["relative_photon_residual"]) < 1e-13
        np.testing.assert_allclose((1 - xhi).sum(), (ratio * source).sum(), rtol=1e-13)
    for disallowed in [11, 12]:
        with pytest.raises(ValueError, match="overlap"):
            trajectory.calibrate(model, [{"seed": disallowed}])
    with pytest.raises(ValueError, match="Unregistered"):
        trajectory.fit(parent, samples, training_seeds=[13], epochs=1)


def test_cli_checkpoint_verification_and_zero_source(tmp_path: Path) -> None:
    """Release checkpoints are self-contained and the zero-source endpoint is exact."""
    payload = {
        "schema": trajectory.SCHEMA,
        "parent": base.package_model({}, {}),
        "stages": [8, 16, 24, 32],
        "readout": {},
        "training_seeds": [],
    }
    model = {**payload, "sha256": base._digest(payload)}
    checkpoint = tmp_path / "weights.json"
    native, out = tmp_path / "native.npz", tmp_path / "forecast.npz"
    capacity = np.ones((3, 3, 3))
    np.savez(native, source=0 * capacity, capacity=capacity)
    trajectory.save(checkpoint, model)
    assert trajectory.load(checkpoint) == model
    trajectory.main(
        [
            "--model",
            str(checkpoint),
            "--input",
            str(native),
            "--output",
            str(out),
            "--redshift",
            "6.5",
            "--box-len",
            "6",
        ]
    )
    with np.load(out) as prediction:
        np.testing.assert_equal(prediction["xHI"], capacity)
        audit = json.loads(prediction["diagnostics"].item())
    assert audit["relative_photon_residual"] == 0
    assert audit["model_sha256"] == model["sha256"]
    altered = {**model, "stages": [16, 32]}
    checkpoint.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="checksum"):
        trajectory.load(checkpoint)


def test_spectral_fit_recognizes_exact_or_unresolved_spectra() -> None:
    """Fit a null gain for an exact fluctuating reference and reject an empty spectrum."""
    c = np.ones((8, 8, 8))
    s = np.zeros_like(c)
    field = np.random.default_rng(101).uniform(0.1, 0.99, c.shape)
    beta = trajectory._spectral_fit([(field, field.copy(), s, c, 6.5, 16, 8)])
    np.testing.assert_allclose(beta, np.zeros((8, 3)), atol=1e-14)
    with pytest.raises(ValueError, match="No nonzero fluctuation spectra"):
        trajectory._spectral_fit([(s.copy(), s.copy(), s, c, 6.5, 16, 8)])


def test_smooth_confidence_channels_near_core_threshold():
    """Crossing 0.9 must not toggle a raw cell or any smoothed feature."""
    c = np.ones((4,) * 3)

    def columns(v):
        raw = np.full_like(c, v)
        return trajectory._features(
            c, c, raw, raw, raw, c, 32, 6.5, 8, 8, directional=True, continuous=True
        )

    x, y = columns(0.9 - 1e-6), columns(0.9 + 1e-6)
    assert 0 < np.max(abs(x - y)) < 1.0e-4


def test_ordered_queries_bracket_reversing_neural_fields(monkeypatch):
    """Use an intentionally nonmonotone network with a known inventory on both sides of a knot."""
    from . import island_learned_inventory as inv

    c = np.ones((4,) * 3)
    s = np.zeros_like(c)
    s[0] = 4.0

    def mass(_model, source, capacity, **kw):
        e = source.sum() / capacity.sum()
        return max(1 - e, 0.0), max(0.0, e - 1.0)

    def oscillate(model, source, capacity, **kw):
        value = np.ones_like(capacity) * 0.1
        value[round(source.mean() * 128) % 3 + 1] = 0.97
        return value, {}

    def no_teacher(*args, **kwargs):
        raise AssertionError("No transport or field labels at inference")

    monkeypatch.setattr(inv, "predict_mass", mass)
    monkeypatch.setattr(trajectory, "_propose", oscillate)
    monkeypatch.setattr(base, "predict", no_teacher)
    model = {
        "continuous": True,
        "decoder": "ordered-dose-v1",
        "schema": trajectory.SCHEMA,
        "sha256": "forced-reversal",
        "parent": {"inventory": {}},
    }
    geom = {"redshift": 6.5, "box_len": 8}
    scales = np.array(
        [
            0.0,
            0.65,
            0.78,
            0.81,
            0.864,
            0.87499,
            0.875,
            0.87501,
            0.88,
            0.92,
            0.99,
            1.0,
            1.3,
        ]
    )
    fields = []
    for scale, (field, audit) in zip(
        scales, trajectory.predict_scales(model, s, c, scales, **geom), strict=True
    ):
        direct, _ = trajectory.predict(model, s * scale, c, **geom)
        np.testing.assert_allclose(field, direct, atol=1e-12, rtol=0)
        assert np.all(field <= trajectory.local_bound(s * scale, c, 6.5, 8) + 1.0e-14)
        assert audit["relative_photon_residual"] < 1.0e-12
        assert abs(field.mean() - max(0.0, 1.0 - scale)) < 1.0e-12
        fields.append(field)
    assert np.diff(fields, axis=0).max() < 1.0e-10
    assert abs(fields[7] - fields[5]).max() < 0.005
    assert np.all(fields[0] == 1.0)
    assert np.all(fields[-1] == 0.0)
    with pytest.raises(ValueError, match="amplitude"):
        next(trajectory.predict_scales(model, s, c, [-1], **geom))


def test_stratified_sample_includes_rare_core_errors():
    """Both signs of rare core mismatch should survive the production-size cap."""
    y = np.full(20000, 0.7)
    p = y.copy()
    p[4], y[10] = 0.95, 0.95
    sel = trajectory._training_cells(
        np.random.default_rng(54), np.arange(len(y)), y, p, 32
    )
    assert len(set(sel)) == 16384
    assert 4 in sel
    assert 10 in sel
