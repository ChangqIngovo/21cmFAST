"""Tests for the calibrated ordered readouts and resumable paired validation."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_ordered_model as model
from . import island_ordered_study as study


def _inputs(seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.7, 1.3, (8,) * 3)
    s = (rng.random(c.shape) < 0.03) * rng.uniform(10, 45, c.shape)
    s *= 0.93 * c.sum() / s.sum()
    return s, c


def test_terminal_fit() -> None:
    """Recover a known rate law and handle degenerate or wrong-sign labels."""
    q = np.array([0.02, 0.04, 0.05, 0.075])
    fit = model._fit_rate(list(zip(q, q / (75 + 65 * q), strict=True)))
    assert fit == pytest.approx({"a": 75, "b": 65})
    assert model._fit_rate([(1.0, 0.0)]) is None
    assert model._fit_rate([(0.0, 1.0)]) is None
    assert model._fit_rate([(0.5, 1.0)]) == {"a": 32, "b": 0}
    with pytest.raises(ValueError, match="Invalid escape"):
        model._fit_rate([(-0.1, 0.1)])


def test_resume_and_fold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read fresh and cached states and reproduce the held-out maps from saved weights."""
    cases = {}
    for i, seed in enumerate(study.transfer.SEEDS):
        for j, arm in enumerate(study.experiment.ARMS):
            s, c = _inputs(500 + 2 * i + j)
            y = np.clip(1 - s / c, 0.0, 1.0)
            y *= 0.08 / np.average(y, weights=c)
            cases[seed, arm] = s, c, y, y
    original = model.fit
    monkeypatch.setattr(model, "fit", lambda samples: original(samples, steps=3))
    study.run(tmp_path, cases, threads=2)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert set(summary["aggregate"]) == set(model.MODES)
    assert not summary["full_release_passed"]
    overview = (tmp_path / "overview.txt").read_text().splitlines()
    assert {row.split()[0] for row in overview[1:]} == set(model.MODES)
    assert all(len(row.split()) == len(overview[0].split()) for row in overview)
    seed = study.transfer.SEEDS[0]
    head = json.loads((tmp_path / f"model_except_{seed}.json").read_text())
    assert seed not in head["training_seeds"]
    s, c = cases[seed, "rising"][:2]
    path = tmp_path / f"ordered_{seed}_rising_384.npz"
    field, rate, stats = study._state(path, s, c, 384)
    assert stats["from_cache"]
    with pytest.raises(ValueError, match="mismatch"):
        study._state(path, s * 0.99, c, 384)
    for name in model.MODES[1:]:
        with np.load(tmp_path / f"{seed}_rising_{name}.npz") as data:
            x = data["xHI"]
        raw, audit = model._decode(head, field, rate, (name,))[name]
        np.testing.assert_allclose(x, raw, rtol=0, atol=1e-13)
        assert audit["relative_photon_residual"] < 1e-12
        assert ((x >= 0) & (x <= field.upper)).all()
    with pytest.raises(ValueError, match="Expected L256"):
        model.predict(head, s, c)
    with pytest.raises(ValueError, match="Different ordered"):
        model.predict_all({**head, "encoder": "wrong"}, {})
    assert all(r["fields"] == 6 for r in summary["aggregate"].values())


def test_synthetic_control(tmp_path: Path) -> None:
    """Synthetic pairs share the density and total photons, and disallow overwrites."""
    from . import island_ordered_control as control

    s, c = control._source(1, -1, 0.95)
    t, d = control._source(1, 1, 0.95)
    assert s.shape == (32,) * 3
    assert not np.array_equal(s, t)
    np.testing.assert_array_equal(c, d)
    for a in (s, t):
        assert a.sum() / c.sum() == pytest.approx(0.95)
    with pytest.raises(ValueError, match="Invalid energy"):
        control.run(tmp_path, training_energy=1.0)
    (tmp_path / "keep").write_text("prior")
    with pytest.raises(ValueError, match="empty control"):
        control.run(tmp_path, training_energy=0.95)


def test_read_only_ordered_state(tmp_path: Path) -> None:
    """A missing archived feature file cannot trigger a fresh encoding."""
    s, c = _inputs(777)
    path = tmp_path / "absent.npz"
    with pytest.raises(FileNotFoundError):
        study._state(path, s, c, 384, read_only=True)
    assert not path.exists()
