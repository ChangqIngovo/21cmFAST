"""Exercise the 8L archive-to-fold calculation on small, synthetic fields."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_static_model as net
from . import island_static_transfer as transfer


def _example(seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    c = rng.lognormal(0, 0.2, (8,) * 3)
    s = rng.lognormal(-0.8, 1, c.shape) * c
    s *= 0.87 * c.mean() / s.mean()
    y = transfer._encode(s, c, 1).base
    return s, c, y, 0.999 * y


def test_reuse_and_geometry(tmp_path: Path) -> None:
    """Invalidate cached descriptors if even the emission normalization changes."""
    s, c, y, _ = _example(204)
    path = tmp_path / "one.npz"
    a = transfer._cache(path, s, c, 1)
    b = transfer._cache(path, s, c, 2)
    np.testing.assert_array_equal(a.features, b.features)
    with pytest.raises(ValueError, match="Different"):
        transfer._cache(path, s * 1.0001, c, 1)
    head = transfer._fit([(a, y)], steps=3)
    with pytest.raises(ValueError, match="Unexpected"):
        net.decode(head, a)
    with pytest.raises(ValueError, match="L256"):
        transfer.predict(head, s, c, mode="additive")
    for mode in transfer.MODES:
        x, receipt = transfer._decode(head, b, mode)
        assert np.all((x >= 0) & (x <= a.upper + 1.0e-14))
        assert receipt["relative_photon_residual"] < 1.0e-10


def test_folds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the full pipeline with short fits, including JSON and forecast replay."""
    cases = {
        (seed, arm): _example(seed + j)
        for seed in transfer.SEEDS
        for j, arm in enumerate(transfer.experiment.ARMS)
    }
    fit = transfer._fit
    monkeypatch.setattr(transfer, "_fit", lambda rows: fit(rows, steps=5))
    transfer.run(tmp_path, cases, threads=2)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["complete"]
    assert not report["full_release_passed"]
    for seed in transfer.SEEDS:
        model = json.loads((tmp_path / f"model_except_{seed}.json").read_text())
        assert set(model["training_seeds"]) == set(transfer.SEEDS) - {seed}
        for mode in transfer.MODES:
            pair = report["folds"][str(seed)][mode]["fields"]
            for arm in transfer.experiment.ARMS:
                assert pair[arm]["gates"]["ledger"]
                x = np.load(tmp_path / f"{seed}_{arm}_{mode}.npz")["xHI"]
                field = transfer._cache(
                    tmp_path / f"features_{seed}_{arm}.npz", *cases[seed, arm][:2], 1
                )
                np.testing.assert_allclose(
                    transfer._decode(model, field, mode)[0], x, atol=1.0e-13
                )
