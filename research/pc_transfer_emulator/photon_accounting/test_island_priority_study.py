"""Test memory-limited priority encoding and paired cache replay."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import island_ordered_model as original
from . import island_priority_study as study
from . import island_static_model as network
from .test_island_ordered_model import _inputs as native
from .test_island_topology_study import _inputs


def test_worker_budget() -> None:
    """Retain six sparse lanes but cap dense prefix pools and CPU use."""
    n = 128**3
    assert study._workers(n, 0, 32) == 6
    assert study._workers(n, 0, 2) == 2
    assert study._workers(n, n, 32) == 3
    assert study._workers(n, n, 1) == 1


def test_unprojected_map_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Roundtrip the raw proposal, check its parent and authenticate all bytes."""
    s, c = native(565)
    field, _ = original.prepare(s, c)
    path = tmp_path / "proposal.npz"
    broken = replace(field, base=np.ones_like(c))
    with pytest.raises(ValueError, match="replay"):
        study._proposal(path, s, c, broken, 0.2)
    assert not path.exists()
    x, meta = study._proposal(path, s, c, field, 0.2)
    assert not meta["from_cache"]
    np.testing.assert_array_equal(x, study.priority.encode(s, c, min_fraction=0.2)[1])
    with pytest.raises(ValueError, match="input"):
        study._proposal(path, s, c, field, 0.2, study.priority.DEPTH)
    monkeypatch.setattr(
        study.priority, "encode", lambda *a, **k: pytest.fail("Re-encoded")
    )
    actual, hit = study._proposal(path, s, c, field, 0.2)
    assert hit["from_cache"]
    np.testing.assert_array_equal(actual, x)
    with pytest.raises(ValueError, match="input"):
        study._proposal(path, s, c, field, 0.03)
    with pytest.raises(ValueError, match="input"):
        study._proposal(path, s + 0.1, c, field, 0.2)
    with np.load(path, allow_pickle=False) as data:
        stored = dict(data)
    stored["proposal"].flat[0] = 0.4
    np.savez(path, **stored)
    with pytest.raises(ValueError, match="checksum"):
        study._proposal(path, s, c, field, 0.2)
    stored["proposal"].flat[0] = np.nan
    np.savez(path, **stored)
    with pytest.raises(ValueError, match="Invalid"):
        study._proposal(path, s, c, field, 0.2)


def test_priority_folds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fit each IC pair once and reuse all twenty-four proposals on a second pass."""
    work, cache, refined, cases = _inputs(tmp_path, monkeypatch)
    calls = []

    def encode(
        s: np.ndarray,
        c: np.ndarray,
        *,
        min_fraction: float,
        effective_depth: float,
        ledger: dict,
        chord_weighted: bool,
    ) -> tuple:
        ledger.update(exit_per_H=0.0, raw_defect_per_H=0.0)
        calls.append((min_fraction, effective_depth, chord_weighted))
        return (np.ones_like(s), np.zeros((13, *c.shape)), np.zeros(1)), np.full_like(
            c, min_fraction
        )

    monkeypatch.setattr(study.priority, "encode", encode)
    monkeypatch.setattr(study.ordered, "_compile", lambda *, priority: None)

    def fit(head: dict, samples: list) -> dict:
        assert [y.mean() for _, y in samples] == head["targets"]
        assert len(samples) == 4
        return {"controls": head}

    def predict(head: dict, state: dict) -> dict:
        assert set(state) == {
            384,
            96,
            "priority",
            "weak",
            "finite",
            "chord",
            "rate",
            "exit_per_H",
        }
        assert np.all(state["priority"] == 0.2)
        assert np.all(state["weak"] == 0.03)
        f = state[384]
        assert f.base.mean() not in head["controls"]["targets"]
        return {m: network.project(f, f.base, 0.0) for m in ("boundary38", "trial")}

    fake = SimpleNamespace(
        SCHEMA="fake-priority",
        MODES=("boundary38", "trial"),
        fit=fit,
        predict_all=predict,
    )
    monkeypatch.setattr(study, "model", fake)
    before = {p: p.read_bytes() for d in (cache, refined) for p in d.iterdir()}
    with pytest.raises(ValueError, match="separate"):
        study.run(cache, cases, cache=cache, refined=refined, threads=2)
    for cached in (False, True):
        study.run(work, cases, cache=cache, refined=refined, threads=2)
        assert (
            calls
            == [(0.2, 0.0, False)] * 6
            + [(0.03, 0.0, False)] * 6
            + [(0.03, 110.0, False)] * 6
            + [(0.03, 110.0, True)] * 6
        )
        doc = json.loads((work / "summary.json").read_text())
        assert doc["complete"]
        assert doc["baseline_replay"]["fields"] == 6
        assert doc["aggregate"]["boundary38"] == doc["aggregate"]["trial"]
        assert doc["crossings"]["trial"]["both"]["false_1"]["count"] == 0
        for view in ("priority", "weak", "finite", "chord"):
            assert doc["encodings"][view]["workers"] == 2
            rows = doc["encodings"][view]["fields"]
            assert len(rows) == 6
            assert all(row["from_cache"] == cached for row in rows.values())
        assert all(
            (work / f"{name}.txt").is_file()
            for name in ("overview", "by_slope", "topology", "margins", "crossings")
        )
    assert before == {p: p.read_bytes() for d in (cache, refined) for p in d.iterdir()}
