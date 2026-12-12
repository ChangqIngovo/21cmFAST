"""Exercise the transfer diagnostic without access to live Gadi data."""

import json

import numpy as np
import pytest

from . import island_exposure_gadi as audit


def _examples():
    rng = np.random.default_rng(1234)
    for seed in (1, 2, 3):
        for arm in audit.data.ARMS:
            x = rng.uniform(0.2, 0.98, size=(8,) * 3)
            g = np.roll(x, 1, axis=2)
            d = np.ones_like(x)
            f = rng.normal(size=(x.size, 66)).astype("f")
            f[:, 0] = seed
            yield {
                "seed": seed,
                "arm": arm,
                "mass": float(x.mean()),
                "inputs": (f, x, g, d, d, g),
            }


def test_crossfit(monkeypatch):
    """Verify that the optimizer never sees either held-out arm."""
    calls = []
    train = audit.training.fit

    def traced(rows, **kwargs):
        calls.append(sorted(int(row[0][0, 0]) for row in rows))
        return train(rows, **kwargs)

    monkeypatch.setattr(audit.training, "fit", traced)
    monkeypatch.setattr(audit.recipes, "RECIPES", audit.recipes.RECIPES[:2])
    report, _ = audit.compare(list(_examples()), 2, steps=2)
    assert sorted(x for x in calls if len(x) == 4) == sorted(
        2
        * [
            [1, 1, 2, 2],
            [1, 1, 3, 3],
            [2, 2, 3, 3],
        ]
    )
    assert len(report["recipes"]) == 2
    assert report["training_only"]
    assert all(len(q["folds"]) == 6 for q in report["recipes"])
    assert all(
        r["trial"]["mean_abs_mass_error"] < 1e-10 for r in report["recipes"][0]["folds"]
    )
    json.dumps(report, allow_nan=False)


def test_skip_and_incomplete():
    """Preserve the reason for a skip and reject duplicate arms."""
    rows = list(_examples())
    rows[1]["skip"] = True
    report, model = audit.compare(rows, 1)
    assert not report["selected"]
    assert not report["folds"]
    assert model is None
    with pytest.raises(ValueError, match="paired"):
        audit.compare([rows[1], *rows[1:]], 1)


def test_readout_checksum(tmp_path):
    """A replaced readout cannot authorize the next phase."""
    identity = {"response": "base"}
    head = audit.data.signed({"parent_sha256": "base", "w": 1})
    record = audit.data.signed(
        {
            "selected": True,
            "complete": True,
            "schema": audit.SCHEMA,
            "identity": identity,
            "readout_checksum": head["checksum"],
        }
    )
    (tmp_path / "exposure_transfer.json").write_text(json.dumps(record))
    path = tmp_path / "exposure_readout.json"
    path.write_text(json.dumps(head))
    assert audit.ready(tmp_path, identity)
    path.write_text(json.dumps(audit.data.signed({"parent_sha256": "base", "w": 2})))
    with pytest.raises(ValueError, match="readout"):
        audit.ready(tmp_path, identity)


def test_single_inference(tmp_path, monkeypatch):
    """Evaluate the atomic pair without a target and reject wrong geometries."""
    from types import SimpleNamespace

    example = next(_examples())
    row = dict(example, inputs=example["inputs"][:-1], reserve_per_H=0.02)
    fitted = audit.training.fit([example["inputs"]], steps=2)
    head = audit.data.signed(
        {**fitted, "parent_sha256": "base", "schema": audit.SCHEMA}
    )
    (tmp_path / "exposure_readout.json").write_text(json.dumps(head))
    record = audit.data.signed(
        {
            "selected": True,
            "complete": True,
            "schema": audit.SCHEMA,
            "identity": {"response": "base"},
            "readout_checksum": head["checksum"],
        }
    )
    (tmp_path / "exposure_transfer.json").write_text(json.dumps(record))
    monkeypatch.setattr(
        audit.spatial,
        "module",
        lambda _: SimpleNamespace(load=lambda _: {"sha256": "base"}),
    )
    monkeypatch.setattr(audit, "_features", lambda *_: row)
    cube, reserve = audit.predict(
        tmp_path, None, None, redshift=6.5, box_len=256.0, periods=8
    )
    assert abs(cube.mean() - example["mass"]) < 1e-10
    assert reserve == 0.02
    with pytest.raises(ValueError, match="geometry"):
        audit.predict(tmp_path, None, None, redshift=6.4, box_len=256.0, periods=8)
