"""Training registration and signed numerical endpoints for the bounded completion envelope."""

import numpy as np
import pytest

from . import island_completion_head as model
from . import island_v3_study as score


def _curve():
    c = np.linspace(0.8, 1.6, 64).reshape((4, 4, 4))
    for seed in (17, 33):
        for arm in ("dense", "diffuse"):
            for e in (1.0, 1.04, 1.09):
                x = 0.02 * np.ones_like(c) if e < 1.09 else np.zeros_like(c)
                yield {
                    "seed": seed,
                    "arm": arm,
                    "s": e * c,
                    "c": c,
                    "xhi": x,
                    "box_len": 8,
                    "redshift": 5,
                    "periods": 8,
                    "doses": 32,
                }


def test_registered_bracket_keeps_live_and_unmatched_cubes():
    """Retain partial fields and close the photon ledger throughout the taper."""
    head = model.fit(_curve(), training_seeds=(17, 33))
    c = next(_curve())["c"]
    kw = {"box_len": 8, "redshift": 5, "periods": 8}
    a = {}
    active = np.full_like(c, 1e-6)
    x = np.full_like(c, 1e-11)
    for s, field, geom in [
        (1.01 * c, x, kw),
        (1.12 * c, active, kw),
        (1.12 * c, x, {**kw, "box_len": 12}),
    ]:
        got, diag = model.correct(head, s, c, field, a, **geom)
        assert got is field
        assert diag is a
    tapered, diagnostics = model.correct(head, 1.06 * c, c, x, a, **kw)
    assert np.all((tapered > 0) & (tapered < x))
    assert abs(diagnostics["signed_photon_residual"]) < 1.0e-15
    full, audit = model.correct(head, 1.09 * c, c, x, a, **kw)
    assert score._roundoff_ionized(full, c)
    assert audit["unabsorbed_per_H"] == pytest.approx(0.09)
    assert abs(audit["signed_photon_residual"]) < 1e-15


def test_incomplete_curves_cannot_certify_completion():
    """Require independent, fully bracketed training curves."""
    with pytest.raises(ValueError, match="unregistered"):
        model.fit(_curve(), training_seeds=(17,))
    subset = [
        r
        for r in _curve()
        if r["seed"] != 33 or r["arm"] != "dense" or np.any(r["xhi"])
    ]
    assert not model.fit(subset, training_seeds=(17, 33))["brackets"]
