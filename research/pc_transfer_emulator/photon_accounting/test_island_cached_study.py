"""Test read-only 8L fitting and cross-validation with tiny paired cubes."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import island_cached_study as study
from . import island_static_model as network
from . import island_static_transfer as transfer


def _field(s: np.ndarray, c: np.ndarray, threads: int) -> network.Field:
    return network.Field(
        np.zeros((s.size, network.COLUMNS), dtype="f"),
        np.arange(s.size),
        1 - s,
        c,
        c,
        float(s.mean()),
        0.0,
        np.array([0.1, 0.01, 0.0]),
    )


def test_paired_folds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exclude both held-out labels and assess all modes from one prediction call."""
    cache = tmp_path / "cache"
    cache.mkdir()
    cases = {}
    monkeypatch.setattr(transfer, "_encode", _field)
    for seed in transfer.SEEDS:
        for arm in transfer.experiment.ARMS:
            rng = np.random.default_rng(seed + int(arm == "rising"))
            s = rng.uniform(0.4, 0.8, size=(8,) * 3)
            s[0, 0, 0] = 0.04
            c = np.ones_like(s)
            cases[seed, arm] = s, c, 0.9 * (1 - s), 1 - s
            transfer._cache(cache / f"features_{seed}_{arm}.npz", s, c, 1)

    calls = []

    def fit(rows: list) -> dict:
        return {"targets": [float(y.mean()) for _, y in rows]}

    def predict(head: dict, field: network.Field) -> dict:
        assert float(field.base.mean()) not in head["targets"]
        calls.append(field.energy)
        return {mode: network.project(field, field.base, 0.0) for mode in ("a", "b")}

    model = SimpleNamespace(
        SCHEMA="test",
        MODES=("a", "b"),
        augment=lambda f, s, c: f,
        fit=fit,
        predict_all=predict,
    )
    monkeypatch.setattr(study, "model", model)
    study.run(tmp_path, cases, cache=cache, threads=2)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert len(calls) == 6
    assert report["complete"]
    assert not report["full_release_passed"]
    for seed in transfer.SEEDS:
        head = json.loads((tmp_path / f"model_except_{seed}.json").read_text())
        assert head["training_seeds"] == sorted(set(transfer.SEEDS) - {seed})
        assert head["targets"] == [
            y.mean() for (i, _), (_, _, _, y) in cases.items() if i != seed
        ]
        with np.load(tmp_path / f"{seed}_rising_a.npz") as data:
            np.testing.assert_allclose(
                data["xHI"], cases[seed, "rising"][3], atol=1e-10, rtol=0
            )
    assert report["aggregate"] == study.summarize(report["folds"])
    scores = report["aggregate"]["a"]
    assert scores["primary_passes"] == scores["reserve_passes"] == 6
    assert scores["mean_mae"] < 1e-10
    assert scores["min_stable_island_recall"] is None
    assert scores["all_checks_passed"]
    pair = report["folds"][str(transfer.SEEDS[0])]["a"]
    pair["response"]["mass_xhi"].update(error_pp=-1.5, amplitude_pass=False)
    results = study.summarize(report["folds"])
    assert results["a"]["max_abs_mass_slope_error_pp"] == 1.5
    assert not results["a"]["all_checks_passed"]
    assert results["b"]["all_checks_passed"]
    del report["folds"][str(transfer.SEEDS[0])]["b"]
    with pytest.raises(ValueError, match="identical modes"):
        study.summarize(report["folds"])


def test_invalid_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never rebuild missing descriptors or train on invalid or unconverged ones."""
    path = tmp_path / "features.npz"
    s = np.full((8,) * 3, 0.25)
    c = np.ones_like(s)
    case = s, c, 1 - s, 1 - s
    monkeypatch.setattr(transfer, "_encode", _field)
    with pytest.raises(FileNotFoundError):
        study._load(path, case, 1)
    assert not path.exists()
    field = transfer._cache(path, s, c, 1)
    with pytest.raises(ValueError, match="Different"):
        study._load(path, (s * 0.9, *case[1:]), 1)
    with np.load(path) as data:
        key = data["key"]
    for name, bad in (("history", np.array([0.1])), ("ids", -field.ids)):
        np.savez(path, key=key, **{**vars(field), name: bad})
        with pytest.raises(ValueError, match="8L"):
            study._load(path, case, 1)
