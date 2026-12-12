"""Check group isolation and the interpretation of scalar validation scores."""

import numpy as np
import pytest

from . import island_competition_cv as cv


def test_grouped_holdout(monkeypatch):
    """All arms and energy rescalings of an IC must be excluded together."""
    samples = [
        {"seed": seed, "arm": arm, "energy": energy}
        for seed in (1, 2, 3)
        for arm in ("dense", "diffuse")
        for energy in (0.99, 1.01)
    ]

    def fit(_control, rows):
        assert len(rows) == 8
        return {r["seed"] for r in rows}

    def score(training, held):
        assert held["seed"] not in training
        assert 1 in training
        yield held["seed"]

    monkeypatch.setattr(cv, "_fit", fit)
    monkeypatch.setattr(cv, "_native", lambda row: row)
    monkeypatch.setattr(cv, "_measure", score)
    assert list(cv._folds({}, samples, {3, 2})) == [2] * 4 + [3] * 4


def test_joint_bound_and_floor(monkeypatch):
    """Count an unresolved spectral limit separately from a successful fit."""
    row = {
        "s": np.ones((4, 4, 4)),
        "c": np.ones((4, 4, 4)),
        "redshift": 6.5,
        "box_len": 8,
        "periods": 8,
        "seed": 2,
        "arm": "dense",
        "reference_floor": False,
        "reference_mass": 0.005,
        "reference_reserve": 0.005,
    }
    with pytest.raises(ValueError, match="Evaluation seed"):
        list(cv._measure({"law": {"training_seeds": [2]}}, row))

    def curve(*args, **kwargs):
        return np.array([0.0, 1.0]), np.array([0.0, 0.01]), 1.0

    monkeypatch.setattr(cv.base, "curve", curve)
    monkeypatch.setattr(cv.base, "_mass_at", lambda *a, **kw: (0.01, 0.01))
    models = {"law": {"training_seeds": [1]}}
    active = next(cv._measure(models, row))
    assert active["joint_bound"] == pytest.approx(0.6)
    assert active["power_feasible"] is False
    floor = next(
        cv._measure(models, {**row, "reference_floor": True, "reference_mass": 0})
    )
    assert floor["power_feasible"] is None
    assert cv._summary([active, floor])["active"] == 1


def test_development_requires_matched_metadata(monkeypatch, tmp_path):
    """Reject duplicate or mismatched entries in the explicit pilot CSV."""
    monkeypatch.setattr(cv, "_DEVELOPMENT", ("mini",))
    monkeypatch.setattr(cv.score, "_cases", lambda _: {"box": (5, "dense", 6.5, 1.005)})
    monkeypatch.setattr(cv.score, "_native", lambda _: (np.ones(2), np.ones(2)))
    path = tmp_path / "development.csv"
    header = (
        "model,panel,case,seed,arm,z,photons_per_H,reference_mass,reference_floor\n"
    )
    example = "overlap,mini,box,5,dense,6.5,1.005,0.01,False\n"
    path.write_text(header + example)
    assert len(list(cv._development(path))) == 1
    for bad in (example * 2, example.replace("dense", "diffuse"), ""):
        path.write_text(header + bad)
        with pytest.raises(ValueError, match="development"):
            list(cv._development(path))
