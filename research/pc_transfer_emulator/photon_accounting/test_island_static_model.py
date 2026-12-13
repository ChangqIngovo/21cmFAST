"""Check the trained head, its photon constraint and the 1L replication driver."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_static as static
from . import island_static_experiment as run
from . import island_static_model as net


def _pair(seed: int = 308) -> tuple:
    rng = np.random.default_rng(seed)
    c = rng.lognormal(0, 0.25, (8,) * 3)
    s = c * rng.lognormal(-0.85, 1.1, (8,) * 3)
    return s, c


def _fit() -> tuple:
    s, c = _pair()
    state = net.prepare(s, c, static.encode(s, c), redshift=6.5, box_len=16.0)
    y = state.base * 0.99
    model = net.fit([state.training_row(y)], steps=12)
    return json.loads(json.dumps(model, allow_nan=False)), state, y


def test_other_field_has_no_label_input() -> None:
    """A fitted JSON readout works with two native arrays and respects local bounds."""
    model, _, _ = _fit()
    s, c = _pair(8850)
    x, audit = net.predict(model, s, c, redshift=6.5, box_len=16.0)
    assert np.all((x >= 0) & (x <= net.local_bound(s, c, 6.5, 16.0) + 1.0e-14))
    assert s.sum() == pytest.approx(
        ((1 - x) * c).sum() + audit["reserve"] * c.sum(), rel=1.0e-13
    )
    assert audit["relative_photon_residual"] < 1.0e-13
    assert audit["reserve"] >= 0.0
    assert np.array(model["inventory"]["weights"][0]).shape == (28, 48)
    assert model["inventory"]["weights"] != model["spatial"]["weights"]
    x0, _ = net.predict(model, s * 0, c, redshift=6.5, box_len=16.0)
    np.testing.assert_array_equal(x0, np.ones_like(c))
    with pytest.raises(ValueError, match="Unexpected"):
        net.predict({}, s, c, redshift=6.5, box_len=16.0)


def test_projection_and_report() -> None:
    """Evaluate a field and check that the scoring target never changes its forecast."""
    model, state, y = _fit()
    x, row = run.evaluate(model, state, y, 16.0)
    x1, row1 = run.evaluate(model, state, np.clip(y + 0.015, 0, 1), 16.0)
    np.testing.assert_array_equal(x, x1)
    assert row["learned"]["mae"] != row1["learned"]["mae"]
    assert "stable_island_recall" not in row["learned"]["islands"]
    r = run.report({"falling": row, "rising": row1})
    assert r["response"]["volume"]["prediction_pp"] == 0.0
    assert r["response"]["volume"]["reference_pp"] == pytest.approx(1.5)
    assert not r["full_release_passed"]
    json.dumps(r, allow_nan=False)
    with pytest.raises(ValueError, match="reference"):
        run.score(x, y + 2, state.density, 16.0)


def test_pair_selection() -> None:
    """Pair both slopes at each emission and keep spatial crops aligned."""
    one = np.ones((128,) * 3)
    a = np.broadcast_to(np.arange(128) + 0.01, one.shape)
    fields = {(seed, arm): (a, one) for seed in run.SEEDS for arm in run.ARMS}
    for i in range(0, run.COUNT, 2):
        s, c = run.crop(fields, i)
        assert s.shape == (32 if i < 32 else 64,) * 3
        assert s.mean() / c.mean() == pytest.approx(
            run.ENERGIES[(i // 4 + 4 * (i // 2 % 2)) % 8]
        )
        np.testing.assert_array_equal(s, run.crop(fields, i + 1)[0])
    assert a[0, 0, 0] == 0.01
    with pytest.raises(ValueError, match="crop"):
        run.crop(fields, 40)


def test_training_receipt(tmp_path: Path) -> None:
    """Run one exact small teacher, then check replay and mismatched input rejection."""
    s, c = _pair()
    path = tmp_path / "label.npz"
    y, receipt = run._label(path, s, c, 1)
    assert receipt["relative_photon_residual"] < 1.0e-10
    np.testing.assert_array_equal(y, run._label(path, s, c, 1)[0])
    with pytest.raises(ValueError, match="checkpoint"):
        run._label(path, s * 1.001, c, 1)


def test_ordered_sweep() -> None:
    """Check every grid, the nondecreasing reserve, and each photon ledger."""
    head, _, _ = _fit()
    s, c = _pair(232)
    kwargs = {"redshift": 6.5, "box_len": 16.0}
    forecast = net.predict_sequence(
        head, s, c, [0.0, 0.8, 0.99999, 1.0, 1.00001, 1.3], **kwargs
    )
    assert np.all(np.diff([x for x, _ in forecast], axis=0) <= 1.0e-13)
    assert np.all(np.diff([a["reserve"] for _, a in forecast]) >= -1.0e-13)
    assert max(a["relative_photon_residual"] for _, a in forecast) < 1.0e-12
    with pytest.raises(ValueError, match="increasing"):
        net.predict_sequence(head, s, c, [1.0, 0.9], **kwargs)


def test_two_readouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fit a shortened 1L run and replay both saved alternatives on a fresh field."""
    keys = [_pair(48), _pair(53), _pair(54), _pair(56)]
    monkeypatch.setattr(run, "COUNT", 4)
    monkeypatch.setattr(run.late, "REUSE", (0, 2))
    monkeypatch.setattr(run.late, "EXTRA", ((0, 1.12), (2, 1.21)))
    late_fit = run.late.fit
    monkeypatch.setattr(run.late, "fit", lambda rows: late_fit(rows, steps=4))
    monkeypatch.setattr(
        run, "crop", lambda training, i: tuple(a.copy() for a in keys[i])
    )
    train, fit_neighbors = net.fit, net.fit_neighbors
    monkeypatch.setattr(net, "fit", lambda rows: train(rows, steps=4))
    monkeypatch.setattr(net, "fit_neighbors", lambda rows: fit_neighbors(rows, steps=7))
    cases = {}
    for i, arm in enumerate(run.ARMS):
        s, c = _pair(230 + i)
        cases[arm] = s, c, np.clip(1 - s / c, 0, 1)
    run.run(tmp_path, {}, cases, threads=2)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["complete"]
    assert "neighbors_response" in summary
    head = json.loads((tmp_path / "model.json").read_text())
    s, c, _ = cases["falling"]
    with np.load(tmp_path / "falling.npz") as out:
        for key, flag in [("xHI", False), ("neighbors_xHI", True)]:
            x, _ = net.predict(head, s, c, redshift=6.5, box_len=256.0, neighbors=flag)
            np.testing.assert_allclose(out[key], x, atol=1.0e-12)


def test_late_prediction() -> None:
    """Use a separate late checkpoint, with no measured reference at inference."""
    s, c = _pair(979)
    s *= 1.12 * c.mean() / s.mean()
    maps = static.encode(s, c)
    field = net.prepare(s, c, maps, redshift=6.25, box_len=16.0)
    extended = run.late.augment(field, s, c, maps)
    assert extended.features.shape[1] == 31
    head = run.late.fit([(extended, field.base)], steps=5)
    x, audit = run.late.predict(head, s, c, redshift=6.25, box_len=16.0)
    assert audit["relative_photon_residual"] < 1.0e-12
    assert np.all((x >= 0) & (x <= field.upper + 1.0e-14))
    with pytest.raises(ValueError, match="Late calibration"):
        run.late.predict(head, s * 0.5, c, redshift=6.25, box_len=16.0)
    with pytest.raises(ValueError, match="late model"):
        run.late.decode(head, field)
