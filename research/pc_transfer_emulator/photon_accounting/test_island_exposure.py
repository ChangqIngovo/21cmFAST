"""Independent checks for the exposure encoder and its held-out protocol."""

from pathlib import Path

import numpy as np
import pytest

from . import island_distilled_score as score
from . import island_exposure as encoder
from . import island_exposure_training as training
from . import island_geometry_data as geometry
from . import island_search_pilot as pilot


def test_exposure_geometry_and_disjointness():
    """Check every seed and both arms before any fit."""
    final = score._cases(pilot.PANEL)
    assert len(final) == 54
    seeds = {r[0] for r in final.values()}
    assert len(seeds) == 28
    assert len(geometry.TAIL7) == 72
    dev = {c[0] for p in pilot.DEV for c in score._cases(p).values()}
    train = {c[0] for k in training.SPLITS for c in geometry.SPLITS[k].values()}
    assert not dev & train
    assert not seeds & (dev | train)
    assert sum(len(score._cases(p)) for p in pilot.DEV) == 180
    for key, case in final.items():
        if case[1] == "dense":
            assert final[key.replace("_dense_", "_diffuse_")][2:] == case[2:]
        assert score._checkpoint(Path("/tmp"), case, 1536).name


def test_encoder_one_face_and_periodicity():
    """Verify the nearest shell against one analytical excess."""
    d = np.ones((8,) * 3)
    p = d.copy()
    p[0, 0, 0] = 6
    t, table = encoder.encode(p, d, order=96, length=1, layers=1)
    e = 0.5
    feature = encoder.collapse(table, e)
    expected = (e * p.max() / p.mean() - 1) / 6
    assert feature[0, -1, 0, 0, 0] == pytest.approx(expected)
    assert feature[0, 1, 0, 0, 0] == pytest.approx(expected)
    assert np.count_nonzero(feature[..., 0]) == 6
    assert np.all(feature[1:] == 0)
    t2, other = encoder.encode(p * 2, d * 5, order=96, length=1, layers=1)
    np.testing.assert_allclose(t, t2)
    np.testing.assert_allclose(table, other)
    with pytest.raises(ValueError, match="outside"):
        encoder.collapse(table, 1.5)
    with pytest.raises(ValueError, match="geometry"):
        encoder.prepare(p, d, redshift=6.5, box_len=15, periods=8)


def test_encoder_equivariance_and_projection():
    """Check shift covariance and constrained projection."""
    rng = np.random.default_rng(712034)
    p, d = rng.lognormal(size=(2, 8, 8, 8))
    p = p / p.mean() * 0.83
    d = d / d.mean()
    t, table = encoder.encode(p, d, order=96, length=7, layers=5)
    other_t, other = encoder.encode(
        np.roll(p, 2, 1), np.roll(d, 2, 1), order=96, length=7, layers=5
    )
    np.testing.assert_allclose(np.roll(t, 2, 1), other_t, atol=1.0e-12)
    np.testing.assert_allclose(np.roll(table, 2, 1), other, atol=1.0e-12)
    u = (1 - p / d).clip(0)
    x = u * 0.5
    f, g, bound = encoder.features(
        p, d, t / 0.83, encoder.collapse(table, 0.83), x, 6.5
    )
    assert f.shape == (512, 66)
    assert np.isfinite(f).all()
    net = {
        "center": np.zeros(66),
        "std": np.ones(66),
        "alpha": 1.0,
        "weights": [np.zeros(shape) for shape in [(66, 3), 3, (3, 3), 3, (3, 1), 1]],
    }
    target = np.average(x, weights=d)
    y = encoder.correct(net, f, x, g, bound, d, target)
    assert np.all(y >= 0)
    assert np.all(y <= u)
    assert np.average(y, weights=d) == pytest.approx(target, abs=1.0e-12)


def test_unsupported_encoder_geometry_and_source():
    """Reject invalid cubes before invoking native code."""
    p = np.ones((8,) * 3)
    with pytest.raises(ValueError, match="inputs"):
        encoder.encode(p, np.ones((4,) * 3))
    with pytest.raises(ValueError, match="inputs"):
        encoder.encode(p * 0, p)


def test_selection_guard(monkeypatch):
    """Disallow a higher joint count with a guard regression."""

    def check(stats, control):
        return stats["mae"] < control["mae"]

    monkeypatch.setattr(pilot.pilot, "_guard", check)
    monkeypatch.setattr(pilot.pilot, "_rank", lambda v: (-v["joint"],))
    old = {"scores": {"mae": 1.0, "joint": 20}}
    bad = {"scores": {"mae": 1.3, "joint": 25}}
    data = {"previous": old, "challenger": bad}
    assert pilot._ballot(data)["selected"] == "previous"
    data["eligible"] = {"scores": {"mae": 0.5, "joint": 22}}
    result = pilot._ballot(data)
    assert result["selected"] == "eligible"
    assert set(result["final_models"]) == set(data)


def test_max_pooled_horizon_and_taper():
    """A constant onset has an exact aperture, independent of source positions."""
    from . import island_horizon as horizon

    rng = np.random.default_rng(72001)
    s = rng.lognormal(size=(8, 8, 8))
    t = np.full_like(s, 0.812)
    curve = horizon.pool(s, t)
    np.testing.assert_allclose(
        curve, np.maximum(0, np.arange(1101) * 0.001 - 0.812), atol=5.0e-11
    )
    examples = [
        (i, e, 1.25 * curve[round(e * 1000)], curve)
        for i, e in enumerate(np.linspace(0.84, 0.96, 16).round(3))
    ]
    for kind in horizon.RECIPES:
        head = horizon.fit_rows(examples, kind)
        e = np.array([0.66, 0.90, 0.995, 1.01])
        original = np.array([0, 0.01, 0.13, 0.14])
        value = horizon.refine(head, e, original, s, t)
        np.testing.assert_allclose(value[[0, 2, 3]], original[[0, 2, 3]])
        assert value[1] == pytest.approx(0.11, abs=1.0e-6)


def test_changed_final_rejected_before_scoring(tmp_path, monkeypatch):
    """A corrupted receipt cannot trigger any test evaluation."""
    import json

    (tmp_path / "selection.json").write_text(
        json.dumps({"checksum": "invalid", "selected": "other"})
    )

    def fail(*_):
        pytest.fail("A changed selection must stop before scoring")

    monkeypatch.setattr(pilot, "evaluate", fail)
    with pytest.raises(ValueError, match="Modified search selection"):
        pilot.heldout(tmp_path, tmp_path, 1)
