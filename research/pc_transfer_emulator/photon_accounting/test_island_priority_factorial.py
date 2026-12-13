"""Regression test for the finite-network ablation."""

import pytest

from . import island_priority_factorial as sweep


def test_paired_factor_changes_only_finite(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold the same IC pairs and parent for every comparison."""
    train = sweep._training()
    assert len(train) == 24
    for i in range(0, 24, 2):
        ic, arm, e = train[i]
        assert arm == -1
        assert train[i + 1] == (ic, 1, e)
    assert {e for _, _, e in train[:8]} == {0.9551535}
    assert {e for _, _, e in train[8:]} == {0.92, 0.98}
    fields = [({"finite": i, "weak": None}, i) for i in range(24)]

    def fit(data, weak, steps):
        assert weak
        assert all(s["weak"] == k for s, k in data)
        return steps, len(data)

    monkeypatch.setattr(sweep.model, "_train", fit)
    base = {"finite": None, "controls": {}, "rate_scale": 0.15}
    for n in (8, 24):
        for steps in (300, 1800):
            enc = sweep._factor(base, train, fields, n, steps)
            assert enc["rate_scale"] == base["rate_scale"]
            assert enc["controls"] is base["controls"]
            assert enc["finite"] == (steps, n)
            assert enc["factorial"]["finite_training"] == train[:n]
    assert base["finite"] is None
    with pytest.raises(ValueError, match="paired training"):
        sweep._factor(base, train, fields, 11, 300)
