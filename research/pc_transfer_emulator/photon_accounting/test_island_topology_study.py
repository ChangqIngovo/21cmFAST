"""Paired validation, source-only input checks and threshold diagnostics."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_refine_study as previous
from . import island_topology_study as study
from .test_island_refine_study import _panel


def test_threshold_flips() -> None:
    """Count recovered grids, new errors, threshold margins and periodic attachment."""
    y = np.zeros((8,) * 3)
    y[0, 0, 0] = 0.98
    y[4, 0, 0] = 0.901
    y[4, 4, 4] = 0.92
    y[4, 4, 3] = 0.95
    y[1, 3, 4] = 0.9
    p = y.copy()
    p[7, 0, 0] = 0.91
    p[4, 0, 0] = 0.89
    p[4, 4, 3] = 0.89
    p[1, 3, 4] = 0.903
    ref = y.copy()
    ref[0, 0, 0] = 0
    r = study._diagnose(p, y, ref)
    assert r["attached"]["count"] == 1
    assert r["attached"]["over_0p1"] == 1
    assert r["detached"]["count"] == 1
    assert r["missed"]["count"] == 1
    assert r["missed"]["within_0p02"] == 1
    assert r["false"]["count"] == 1
    assert r["fixed_grids"] == 1
    assert r["new_grid_errors"] == 4


def _inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    refined, cache, cases = _panel(tmp_path, monkeypatch)
    previous.run(refined, cases, cache=cache, threads=1)
    work = tmp_path / "topology"
    work.mkdir()

    def prepare(s: np.ndarray, c: np.ndarray, **kwargs: object) -> object:
        f = study.source.model.prepare(s, c)[0]
        f.features = f.features[:, :28]
        return f

    monkeypatch.setattr(study.source.ordered, "prepare", prepare)
    for (seed, arm), case in cases.items():
        s, c = case[:2]
        study.source._state(cache / f"ordered_{seed}_{arm}_96.npz", s, c, 96)
    for seed in study.transfer.SEEDS:
        path = refined / f"model_except_{seed}.json"
        doc = json.loads(path.read_text())
        doc["schema"] = study.parent.SCHEMA
        path.write_text(json.dumps(doc))
    path = refined / "summary.json"
    doc = json.loads(path.read_text())
    doc["schema"] = study.parent.SCHEMA
    for fold in doc["folds"].values():
        fold["boundary38"] = fold.pop("candidate")
    path.write_text(json.dumps(doc))
    return work, cache, refined, cases


def test_frozen_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Assert two ICs per fold, check the 96 map, replay and preserve both caches."""
    work, cache, refined, cases = _inputs(tmp_path, monkeypatch)

    def fit(head: dict, samples: list) -> dict:
        assert len(samples) == 4
        assert [y.mean() for _, y in samples] == head["targets"]
        return head

    def predict(head: dict, state: dict) -> dict:
        assert set(state) == {96, 384, "rate"}
        f = state[384]
        assert f.base.mean() not in head["targets"]
        assert state[96].features.shape[1] == 28
        return {
            m: study.model.network.project(f, f.base, 0.0) for m in study.model.MODES
        }

    monkeypatch.setattr(study.model, "fit", fit)
    monkeypatch.setattr(study.model, "predict_all", predict)

    def stamp() -> dict:
        return {p: p.read_bytes() for a in (cache, refined) for p in a.iterdir()}

    before = stamp()
    study.run(work, cases, cache=cache, refined=refined, threads=2)
    assert stamp() == before
    d = json.loads((work / "summary.json").read_text())
    assert d["complete"]
    assert not d["full_release_passed"]
    assert d["baseline_replay"]["fields"] == 6
    assert d["topology"]["boundary38"]["totals"]["missed_1"] == 0
    assert all(
        (work / f"{name}.txt").exists()
        for name in ["overview", "by_slope", "topology", "margins"]
    )
    path = refined / f"model_except_{study.transfer.SEEDS[0]}.json"
    doc = json.loads(path.read_text())
    doc["training_seeds"] = list(study.transfer.SEEDS)
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="fold"):
        study._parents(cache, refined)
    with pytest.raises(ValueError, match="separate"):
        study.run(refined, cases, cache=cache, refined=refined, threads=2)


def test_empty_field_and_mismatch() -> None:
    """Handle empty fields and refuse a changed baseline before publication."""
    zeros = np.zeros((8,) * 3)
    counts = study._diagnose(zeros, zeros, zeros)
    assert counts["attached"]["count"] == 0
    assert counts["missed"]["mean_abs_delta"] is None
    ref = {"mae": 0.01, "onset": {"reserve": 1e-4}}
    old = {"1": {"boundary38": {"fields": {"rising": ref}}}}
    new = {"1": {"boundary38": {"fields": {"rising": {**ref, "mae": 0.02}}}}}
    with pytest.raises(ValueError, match="replay"):
        study._replay(new, old)
