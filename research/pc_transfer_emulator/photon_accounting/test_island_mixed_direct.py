"""Tests for the direct source-to-neutral neural control."""

import json

import numpy as np
import pytest

from . import island_cached_study as study
from . import island_mixed_direct as direct


def _example() -> tuple:
    rng = np.random.default_rng(426)
    c = rng.uniform(0.5, 1.5, (8,) * 3)
    s = np.zeros_like(c)
    s[2:4] = 2.5 * c[2:4]
    # Some photons leave the box, all local source sites are saturated.
    y = np.where(s > 0, 0.0, 0.7)
    return s, c, y


def test_direct_control() -> None:
    """Match an independent ledger and mark onset inapplicable to this model."""
    s, c, y = _example()
    head = json.loads(json.dumps(direct.fit([(s, c, y)], steps=3), allow_nan=False))
    x, audit = direct.predict(head, s, c)
    assert np.all((x >= 0) & (x <= 1))
    assert np.all(x[s > 0] == 0)
    reserve = (s.sum() - ((1 - y) * c).sum()) / c.sum()
    assert audit["reserve"] == pytest.approx(reserve, abs=1e-13, rel=0)
    row = study._assess(x, audit, (s, c, y, y))
    assert row["gates"]["ledger"]
    assert row["gates"]["reserve"]
    assert not audit["onset_applicable"]
    assert not row["gates"]["onset"]
    assert not row["scientific_pass"]
    assert audit["layers"] == 0
    assert audit["last_change"] is None
    assert audit["relative_photon_residual"] < 1e-13


def test_direct_inference() -> None:
    """Keep predictions periodic, independent of count units, and bounded."""
    s, c, y = _example()
    head = direct.fit([(s, c, y)], steps=3)
    s = np.roll(s, 1, 1) * 0.9
    x, _ = direct.predict(head, s, c)
    other, _ = direct.predict(head, np.roll(8 * s, 1, 0), np.roll(8 * c, 1, 0))
    np.testing.assert_allclose(other, np.roll(x, 1, 0), rtol=0, atol=1e-7)
    for e in (0, 2):
        x, audit = direct.predict(head, e * c, c)
        np.testing.assert_allclose(x, float(e == 0), rtol=0, atol=1e-13)
        assert audit["reserve"] == pytest.approx(e / 2, rel=0, abs=1e-13)
        assert audit["relative_photon_residual"] < 1e-13


def test_direct_validation() -> None:
    """Fail early on invalid targets, inputs, training settings and weights."""
    s, c, y = _example()
    for samples in ([], [(s, c, y + 1)], [(s, c, y[0])], [(s, c, y * np.nan)]):
        with pytest.raises(ValueError, match="training"):
            direct.fit(samples, steps=1)
    with pytest.raises(ValueError, match="step"):
        direct.fit([(s, c, y)], steps=0)
    with pytest.raises(ValueError, match="model"):
        direct.predict({}, s, c)
    head = direct.fit([(s, c, y)], steps=1)
    for p, d in ((s[0], c), (-s, c), (s, 0 * c), (s, c * np.nan)):
        with pytest.raises(ValueError, match="cubes"):
            direct.predict(head, p, d)
