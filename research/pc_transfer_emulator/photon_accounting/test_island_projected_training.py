"""Invariants for the projected field loss, frozen forecasts and independent ICs."""

import numpy as np
import pytest

from . import island_distilled_score as scoring
from . import island_geometry_data as cohort
from . import island_ordered_pilot as pilot
from . import island_projected_training as training


@pytest.mark.parametrize("n", [5, 8])
def test_shell_derivative(n):
    """Check conjugate weights and the real FFT adjoint on odd and even boxes."""
    rng = np.random.default_rng(62)
    x, y, rho, direction = rng.uniform(0.1, 1, size=(4, n, n, n))
    loss, grad = training._spectrum(x, y, rho)
    h = 1.0e-6
    assert np.isfinite(loss)

    def value(sign):
        return training._spectrum(x + sign * h * direction, y, rho)[0]

    assert np.sum(direction * grad) == pytest.approx(
        (value(1) - value(-1)) / (2 * h), abs=1.0e-8
    )


def test_logit_shift_gradient():
    """The constrained derivative annihilates a common logit shift."""
    rng = np.random.default_rng(6821)
    logits, direction = rng.normal(size=(2, 6, 6, 6))
    rho, upper, ratio = rng.uniform(0.1, 1, size=(3, 6, 6, 6))
    upper[0] = 0
    truth = ratio * upper

    def objective(z):
        return training._objective(z, upper, truth, rho, 0.016)

    loss, g = objective(logits)
    assert np.sum(g) == pytest.approx(0.0, abs=1e-14)
    assert np.max(np.abs(g[0])) == 0
    assert objective(logits + 2.71)[0] == pytest.approx(loss, abs=1e-12)
    h = 1.0e-5
    diff = objective(logits + h * direction)[0] - objective(logits - h * direction)[0]
    assert np.sum(g * direction) == pytest.approx(diff / (2 * h), abs=1e-9)


def test_new_panel_has_independent_seeds_and_orders(tmp_path):
    """The blind panel has no IC shared with any pilot or calibration split."""
    prior = {r[0] for g in (*pilot.SPLITS.values(), cohort.TRAIN) for r in g.values()}
    prior.update(r[0] for p in pilot.PANELS for r in scoring._cases(p).values())
    assert len(cohort.TRAIN) == 209
    cases = scoring._cases("prospective_v2")
    assert len(cases) == 14
    history = scoring._cases("history_v2")
    assert len(history) == 28
    assert not prior.union(v[0] for v in cases.values()).intersection(
        v[0] for v in history.values()
    )
    assert not prior.intersection(v[0] for v in cases.values())
    for name, case in cases.items():
        s, c = scoring._native(case)
        assert s.sum() / c.sum() == pytest.approx(case[3], abs=1e-12)
        for q in (384, 1536):
            assert scoring._checkpoint(tmp_path, case, q) == tmp_path / name / f"d{q}"


def test_optimizer_rejects_bad_split_or_empty_training():
    """The initialized CNN may only use declared training seeds."""
    model = {"schema": training.cnn.SCHEMA, "training_seeds": [77]}
    with pytest.raises(ValueError, match="split"):
        training.refine(model, [], training_seeds=[79])
    with pytest.raises(ValueError, match="schedule"):
        training.refine(model, [], training_seeds=[77])
