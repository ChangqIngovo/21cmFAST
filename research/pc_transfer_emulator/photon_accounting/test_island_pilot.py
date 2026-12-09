"""Check source realizations, budget matching and the small pilot's selection rule."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_pilot as pilot


def test_pilot_inputs_and_splits() -> None:
    """Share no realization across splits, and keep the mean source budget fixed."""
    seeds = (*pilot.TRAIN, pilot.VALIDATION, pilot.BLIND)
    assert len(set(seeds)) == len(seeds) == 4
    source, capacity = pilot._draw(seeds[0])
    rerun = pilot._draw(seeds[0])
    np.testing.assert_array_equal(source, rerun[0])
    np.testing.assert_array_equal(capacity, rerun[1])
    assert not np.array_equal(capacity, pilot._draw(seeds[-1])[1])
    assert capacity.shape == (16,) * 3
    assert source.sum() / capacity.sum() == pytest.approx(0.87)
    assert capacity.std() > 0
    assert source.min() >= 0


def test_pilot_selects_using_validation_mask_then_mae() -> None:
    """Keep the registration order on ties and exclude post-pilot ablations."""
    scores = {name: {"core_f1": 0.5, "mae": 0.1} for name in pilot.CANDIDATES}
    scores["small_island_weighted"] = {"core_f1": 1.0, "mae": 0.0}
    assert pilot._select(scores) == "frozen"
    scores["uniform"]["mae"] = 0.08
    assert pilot._select(scores) == "uniform"
    scores["island_weighted"]["core_f1"] = 0.51
    assert pilot._select(scores) == "island_weighted"


def test_selection_is_published_before_blind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blind reference generation may start only after the predictor choice is recorded."""
    x = np.ones((2,) * 3)
    visits = []

    def sample(work: Path, seed: int, coarse: int, fine: int, threads: int) -> tuple:
        visits.append((seed, coarse, fine))
        if seed == pilot.BLIND:
            saved = json.loads((work / "pilot_selection.json").read_text())
            assert saved["selected"] == "uniform"
        return (seed, x, x, x, 1.0, x, x), {}

    monkeypatch.setattr(pilot, "_sample", sample)
    monkeypatch.setattr(pilot.emulator, "fit", lambda *args, **kwargs: {})
    monkeypatch.setattr(pilot, "_score", lambda *args: {})
    monkeypatch.setattr(
        pilot,
        "_evaluate",
        lambda sample, model, names: {
            key: {"mae": 0.0, "core_f1": int(key == "uniform")} for key in names
        },
    )
    result = pilot.run_pilot(tmp_path, 1)
    assert visits == [(seed, 96, 384) for seed in (*pilot.TRAIN, pilot.VALIDATION)] + [
        (pilot.BLIND, 384, 1536)
    ]
    assert list(result["blind"]) == ["frozen", "uniform"]
