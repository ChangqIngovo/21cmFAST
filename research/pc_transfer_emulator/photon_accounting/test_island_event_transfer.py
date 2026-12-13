"""Ensure box transfer changes the domain rather than cell spacing."""

import numpy as np
import pytest

from . import island_event_transfer as transfer


def test_box_pair() -> None:
    """The two source concentrations share one new 64-cubed density grid."""
    make = transfer.control.synthetic._source
    a, b = make(320, -1, 0.9551535, dimension=64)
    c, d = make(320, 1, 0.9551535, dimension=64)
    assert a.shape == (64,) * 3
    np.testing.assert_array_equal(b, d)
    assert not np.array_equal(a, c)
    assert np.sum(a) / np.sum(b) == pytest.approx(0.9551535)
    assert np.sum(c) / np.sum(d) == pytest.approx(0.9551535)
    for x, y in zip(
        make(121, -1, 0.9551535), make(121, -1, 0.9551535, dimension=32), strict=True
    ):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="dimension"):
        make(320, -1, 0.9551535, dimension=20)


def test_transfer_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Construct independent references only after freezing forecasts."""
    seen = []

    def encode(s, c, *, modes):
        seen.append("encode")
        assert tuple(modes) == transfer.Forecasts.MODES
        return s, c

    def predict(h, state, modes):
        seen.append("predict")
        return {k: (np.zeros_like(state[0]), {}) for k in modes}

    def compute(s, c, **kwargs):
        seen.append(kwargs["directions"])
        assert kwargs["box_len"] == 128
        assert kwargs["redshift"] == 6.5
        assert kwargs["periods"] == 8
        assert kwargs["memory_mib"] == 3700
        return {"xhi_stages": [None, np.zeros_like(c)]}

    monkeypatch.setattr(transfer.model, "prepare", encode)
    monkeypatch.setattr(transfer.model, "_decode", predict)
    monkeypatch.setattr(
        transfer.control.synthetic.trajectory, "sparse_trajectory", compute
    )
    output, case = transfer._case({}, (320, -1, 0.9551535), 3700)
    assert seen == ["encode", "predict", 96, 384]
    assert len(case) == 4
    assert set(output) == set(transfer.Forecasts.MODES)


def test_mixed_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the same two references across all model families."""
    seen = []

    def make(s, c, *, modes):
        seen.append(tuple(modes))
        return s, c

    def predict(head, state, modes):
        return {k: (state[0], {}) for k in modes}

    def label(s, c, **kwargs):
        seen.append(kwargs["directions"])
        return {"xhi_stages": [c]}

    for module in (transfer.model, transfer.mixed):
        monkeypatch.setattr(module, "prepare", make)
        monkeypatch.setattr(module, "_decode", predict)
    monkeypatch.setattr(transfer.direct, "predict", lambda h, s, c: (s, {}))
    monkeypatch.setattr(
        transfer.control.synthetic.trajectory, "sparse_trajectory", label
    )
    h = {"schema": transfer.mixed.SCHEMA, "controls": {}, "direct": {}}
    out, _ = transfer._case(h, (320, 1, 0.9551535), 3700, compare=True)
    assert seen == [transfer.Forecasts.MODES, transfer.MixedForecasts.ADAPTIVE, 96, 384]
    assert transfer.MixedForecasts.predict_all(h, out) is out
    with pytest.raises(ValueError, match="Missing"):
        transfer.MixedForecasts.predict_all(h, {})
