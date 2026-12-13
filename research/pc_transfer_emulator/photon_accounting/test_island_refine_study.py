"""Check cached 384-direction replay and paired leakage safeguards."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import island_ordered as ordered
from . import island_ordered_model as baseline
from . import island_ordered_study as source
from . import island_refine_study as study
from . import island_static_model as network
from . import island_static_transfer as transfer


def _panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Build a small reusable archive without any training or 96-direction maps."""
    cache, work = tmp_path / "archive", tmp_path / "work"
    cache.mkdir()
    work.mkdir()
    cases, folds = {}, {}

    def prepare(s: np.ndarray, c: np.ndarray) -> tuple:
        field = network.Field(
            np.zeros((s.size, 34), dtype="f"),
            np.arange(s.size),
            1 - s,
            c,
            c,
            float(s.mean()),
            0.0,
            np.zeros(1),
        )
        return field, 0.0

    monkeypatch.setattr(baseline, "prepare", prepare)
    for seed in transfer.SEEDS:
        training = sorted(set(transfer.SEEDS) - {seed})
        path = cache / f"model_except_{seed}.json"
        path.write_text(
            json.dumps(
                {
                    "schema": baseline.SCHEMA,
                    "encoder": ordered.EXTENDED_SCHEMA,
                    "min_fraction": baseline.FRACTION,
                    "training_seeds": training,
                }
            )
        )
        fields = {}
        for arm in transfer.experiment.ARMS:
            rng = np.random.default_rng(seed + int(arm == "rising"))
            s = rng.uniform(0.03, 0.98, (8,) * 3)
            c = np.ones_like(s)
            cases[seed, arm] = s, c, 0.9 * (1 - s), 1 - s
            source._state(cache / f"ordered_{seed}_{arm}_384.npz", s, c, 384)
            fields[arm] = {"mae": 0.0, "onset": {"reserve": 0.0}}
        folds[str(seed)] = {"guarded43": {"fields": fields}}
    summary = {
        "schema": baseline.SCHEMA,
        "encoder": ordered.EXTENDED_SCHEMA,
        "encoder_directions": 384,
        "reference_directions": 384,
        "complete": True,
        "periods": 8,
        "teacher_doses": 32,
        "redshift": 6.5,
        "min_fraction": baseline.FRACTION,
        "folds": folds,
    }
    (cache / "summary.json").write_text(json.dumps(summary))

    def fit(parent: dict, samples: list) -> dict:
        expected = [
            case[3].mean()
            for (i, _), case in cases.items()
            if i in parent["training_seeds"]
        ]
        assert len(samples) == 4
        assert [y.mean() for _, y in samples] == expected
        return {"previous": parent, "targets": expected}

    def predict(head: dict, state: dict) -> dict:
        assert set(state) == {384, "rate"}
        f = state[384]
        assert float(f.base.mean()) not in head["targets"]
        return {
            name: network.project(f, f.base, 0.0) for name in ("guarded43", "candidate")
        }

    mock = SimpleNamespace(
        SCHEMA="test", MODES=("guarded43", "candidate"), fit=fit, predict_all=predict
    )
    monkeypatch.setattr(study, "model", mock)
    return work, cache, cases


def test_paired_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read each original fold unchanged and preserve candidate output contracts."""
    work, cache, cases = _panel(tmp_path, monkeypatch)
    before = {p.name: p.read_bytes() for p in cache.iterdir()}
    study.run(work, cases, cache=cache, threads=3)
    assert before == {p.name: p.read_bytes() for p in cache.iterdir()}
    report = json.loads((work / "summary.json").read_text())
    assert report["complete"]
    assert len((work / "by_slope.txt").read_text().splitlines()) == 5
    assert report["by_slope"]["guarded43"]["rising"]["fields"] == 3
    assert report["by_slope"]["guarded43"]["falling"]["grid_disagreements"] == 0
    assert not report["full_release_passed"]
    assert report["baseline_replay"]["fields"] == 6
    assert report["aggregate"]["guarded43"] == report["aggregate"]["candidate"]
    assert report["aggregate"]["candidate"]["fields"] == 6
    assert "candidate" in (work / "overview.txt").read_text()
    for seed, arm in cases:
        head = json.loads((work / f"model_except_{seed}.json").read_text())
        assert head["training_seeds"] == head["previous"]["training_seeds"]
        with np.load(work / f"{seed}_{arm}_candidate.npz") as result:
            np.testing.assert_allclose(
                result["xHI"], cases[seed, arm][3], rtol=0, atol=1e-12
            )


def test_reject_wrong_fold_and_missing_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse leakage, overlapping directories and absent descriptors."""
    work, cache, cases = _panel(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="separate"):
        study.run(cache, cases, cache=cache, threads=2)
    with pytest.raises(ValueError, match="paired"):
        study.run(work, {}, cache=cache, threads=2)
    seed = transfer.SEEDS[0]
    missing = cache / f"ordered_{seed}_falling_384.npz"
    missing.rename(cache / "unavailable.npz")
    with pytest.raises(FileNotFoundError):
        study.run(work, cases, cache=cache, threads=2)
    assert not missing.exists()
    (cache / "unavailable.npz").rename(missing)
    path = cache / f"model_except_{seed}.json"
    model = json.loads(path.read_text())
    model["training_seeds"] = [seed]
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="training seeds"):
        study.run(work, cases, cache=cache, threads=2)
    assert not (work / "summary.json").exists()


@pytest.mark.parametrize("metric", ["mae", "reserve"])
def test_reject_replay_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric: str
) -> None:
    """Never mark a run complete if a single held-out arm fails replay."""
    work, cache, cases = _panel(tmp_path, monkeypatch)
    path = cache / "summary.json"
    doc = json.loads(path.read_text())
    row = doc["folds"][str(transfer.SEEDS[-1])]["guarded43"]["fields"]["rising"]
    if metric == "mae":
        row["mae"] = 0.001
    else:
        row["onset"]["reserve"] = 1e-6
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="guarded43"):
        study.run(work, cases, cache=cache, threads=1)
    assert not (work / "summary.json").exists()
