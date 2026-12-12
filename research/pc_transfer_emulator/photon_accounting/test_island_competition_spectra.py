"""Check the small-box phase calibration independently of transport runs."""

import json

import numpy as np
import pytest
from scipy.special import expit, logit

from . import island_competition_spectra as phase
from .island_front_model import _capped_odds

_GEOM = {"redshift": 6.5, "box_len": 16.0, "periods": 8}
_PARENT = "f" * 64


def _example(seed):
    rng = np.random.default_rng(seed)
    s, c = rng.lognormal(sigma=0.6, size=(2, 8, 8, 8))
    s.ravel()[:4] = 0
    s *= 0.96 * c.sum() / s.sum()
    upper = phase.decoder.local_bound(s, c, 6.5, 16.0)
    x = upper * expit(rng.normal(size=c.shape) - 2.0)
    x.ravel()[:4] = [0.8, 0.89, 0.9, 0.91]
    # The hidden relation in this fixture is a phase-dependent perturbation.
    # Use a real cosine with a known Fourier frequency and its observed phase.
    k = 2 * np.pi * np.arange(8) / 8
    field = x * c
    single = (np.exp(1j * k) * np.fft.fftn(field)[1, 0, 0]).real[:, None, None]
    single = single / single.std()
    fixed = np.where(x >= 0.8, x, 0.0)
    span = np.where(x >= 0.8, 0.0, np.minimum(0.8, upper))
    frac = np.divide(x, span, out=np.zeros_like(x), where=span > 0)
    logs = logit(np.clip(frac, 1e-12, 1 - 1e-12))
    y = fixed + _capped_odds(
        1.12 * logs + 0.015 * single,
        span,
        c,
        np.average(x - fixed, weights=c),
    )
    return {
        **_GEOM,
        "seed": seed,
        "s": s,
        "c": c,
        "x": x,
        "y": y,
        "upper": upper,
        "directions": 1536,
        "doses": 32,
    }


def _run(head, row, **kw):
    x, c = row["x"], row["c"]
    return phase.apply(
        head,
        row["s"],
        c,
        x,
        row["upper"],
        np.average(x, weights=c),
        **{**_GEOM, **kw},
    )


@pytest.fixture(scope="module")
def head():
    """Round-trip the calibrated head with an explicitly disjoint training set."""
    seeds = range(12)
    model = phase.fit(
        [_example(i) for i in seeds], training_seeds=seeds, control_sha256=_PARENT
    )
    return json.loads(json.dumps(model, allow_nan=False))


def test_mask_ledger_and_power(head):
    """Reduce spectral bias on a new IC without moving the protected cells."""
    row = _example(24)
    assert head["training_seeds"] == list(range(12))
    assert head["control_sha256"] == _PARENT
    assert head["records"] == 12
    x, c, upper = row["x"], row["c"], row["upper"]
    result = _run(head, row)
    assert np.all((result >= 0) & (result <= upper))
    np.testing.assert_array_equal(result[x >= 0.8], x[x >= 0.8])
    np.testing.assert_array_equal(result > 0.9, x > 0.9)
    assert abs(np.average(result - x, weights=c)) < 1e-13

    def power(v):
        return np.log(phase._bands(c * v)[1])

    target = power(row["y"])
    assert np.linalg.norm(power(result) - target) < np.linalg.norm(power(x) - target)


def test_rotation_translation_and_scaling(head):
    """Keep translation, grid reflection, axis permutation and mass scale symmetry."""

    def move(a):
        return np.roll(a[::-1].transpose(2, 0, 1), 3, axis=1)

    row = _example(987)
    transformed = {k: move(row[k]) for k in ("s", "c", "x", "upper")}
    for key in ("s", "c"):
        transformed[key] *= 3.75
    np.testing.assert_allclose(
        _run(head, transformed), move(_run(head, row)), rtol=0.0, atol=1e-13
    )


def test_no_extrapolation(head):
    """Leave unresolved mass, other geometries and completely fixed cubes alone."""
    row = _example(57)
    for kwargs in ({"redshift": 6.4}, {"box_len": 32.0}, {"periods": 6}):
        assert _run(head, row, **kwargs) is row["x"]
    for x in (np.zeros_like(row["x"]), np.ones_like(row["x"])):
        assert _run(head, {**row, "x": x}) is x
    x = np.zeros_like(row["x"])
    x.flat[0] = 0.93
    assert _run(head, {**row, "x": x}) is x
    with pytest.raises(ValueError, match="weights"):
        _run({**head, "weights": [[1.0]]}, row)


def test_phase_jacobian():
    """Compare the analytic descent direction with a finite difference."""
    row = _example(338)
    ctx, y, target, mass = phase._example(row)
    rng = np.random.default_rng(3)
    weights = rng.normal(size=phase._SHAPE) * 0.015
    direction = rng.normal(size=weights.shape)
    _, rhs = phase._equations(ctx, y, target, mass, weights)
    sigma = 0.04 * (1 + 0.5 / (0.1 + 80 * mass))

    def huber(a, scale):
        t = np.abs(a)
        return 0.5 * np.minimum(t, scale) ** 2 + scale * np.maximum(0.0, t - scale)

    def loss(h):
        x = phase._update(ctx, weights + h * direction)[0]
        _, power = phase._bands(x * ctx.density)
        shell = huber(np.log(target / power), sigma)
        spectral = np.dot(shell, [2.0, 1.0, 1.0, 1.0]) * (0.04 / sigma) ** 2 / 4.0
        return spectral + 0.8 * np.mean(huber(y - x, 0.04)) / (0.05 + mass)

    step = 1e-6
    finite = (loss(step) - loss(-step)) / (2 * step)
    assert finite == pytest.approx(-rhs @ direction.ravel(), abs=1e-8)


def test_train_only_and_resolved():
    """Reject a foreign IC, a mismatched teacher and a degenerate field."""
    row = _example(2)
    kwargs = {"training_seeds": [2], "control_sha256": _PARENT}
    with pytest.raises(ValueError, match="training_seeds"):
        phase.fit([row, _example(3)], **kwargs)
    with pytest.raises(ValueError, match="resolved"):
        phase.fit([{**row, "directions": 384}], **kwargs)
    with pytest.raises(ValueError, match="resolved"):
        phase.fit([{**row, "y": np.zeros_like(row["x"])}], **kwargs)


def test_fit_control(monkeypatch):
    """Read the last stage, bind parent provenance and prevent a second pass."""
    row = _example(9)
    parent = {
        "decoder": "ordered-dose-v1",
        "continuous": True,
        "sha256": _PARENT,
        "geometry": {"anchor": 1},
        "spectral_training_seeds": [8],
    }
    monkeypatch.setattr(phase.decoder, "_verify", lambda model: None)
    monkeypatch.setattr(phase.decoder, "predict", lambda *a, **kw: (row["x"], {}))
    source = {
        **row,
        "stages": [0, 32],
        "xhi_stages": [np.ones_like(row["x"]), row["y"]],
    }
    trained = phase.fit_control(parent, [source], training_seeds=[9])
    assert trained["control_sha256"] == _PARENT
    assert trained == phase.fit([row], training_seeds=[9], control_sha256=_PARENT)
    with pytest.raises(ValueError, match="overlaps"):
        phase.fit_control(parent, [source], training_seeds=[8, 9])
    parent["geometry"]["competition_spectra"] = trained
    with pytest.raises(ValueError, match="ordered control"):
        phase.fit_control(parent, [source], training_seeds=[9])


def test_saturated_single_precision(head):
    """Keep finite logits where stored cells exactly attain a local cap."""
    row = _example(111)
    row = {k: row[k].astype(np.float32) for k in ("s", "c", "x", "upper")}
    below = row["upper"] < 0.8
    row["x"][below] = row["upper"][below]
    # Leave a non-saturated set for the common mass shift.
    row["x"][1:] *= 0.2
    x = _run(head, row)
    assert np.isfinite(x).all()
    assert np.all(x <= row["upper"])
    assert np.average(x, weights=row["c"]) == pytest.approx(
        np.average(row["x"], weights=row["c"]), abs=1e-13
    )
