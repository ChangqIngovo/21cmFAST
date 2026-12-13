"""Check energy and geometry for assigning two quadratures in a shared graph."""

import numpy as np
import pytest

from . import island_event as event
from . import island_priority as priority
from .test_island_ordered_model import _inputs


def test_physical_rank_merge() -> None:
    """Verify both geometries, ordering and weights independently."""
    starts, shifts, weights, ranks, tau = priority._geometry(8, 384, include_weak=True)
    for start, nd in ((0, 96), (96, 384)):
        a, b, w, r, t = priority._geometry(8, nd)
        off = starts[start]
        np.testing.assert_array_equal(starts[start : start + nd + 1] - off, a)
        np.testing.assert_array_equal(shifts[off : off + len(b)], b)
        np.testing.assert_array_equal(weights[start : start + nd], w)
        assert abs(w.sum() - 1) < 1e-14
        ids = np.r_[start : start + nd, 480 + off : 480 + off + len(b)]
        np.testing.assert_array_equal(tau[ids], t)
        np.testing.assert_array_equal(np.unique(ranks[ids], return_inverse=True)[1], r)
    # A longer distance must rank later even across different quadratures.
    dist = tau.copy()
    for j in range(480):
        idx = slice(480 + starts[j], 480 + starts[j + 1])
        dist[idx] = tau[j] + np.cumsum(tau[idx])
    order = np.argsort(dist)
    far = np.diff(dist[order]) > 1e-6
    assert np.all(np.diff(ranks[order])[far] > 0)


@pytest.mark.parametrize("nd", [96, 384])
def test_homogeneous_limit(nd: int) -> None:
    """A single nonempty class reproduces the corresponding uniform graph."""
    s, c = _inputs(2732)
    cut = 2 * float(np.max(s / c)) if nd == 96 else 0.5 * float(np.min((s / c)[s > 0]))
    x, a = event.encode(s, c, min_fraction=0, weak_limit=cut)
    y, b = event.encode(s, c, min_fraction=0, directions=nd)
    np.testing.assert_array_equal(x, y)
    assert a["exit_per_H"] == b["exit_per_H"]
    assert a[f"donors_{nd}"] == np.count_nonzero(s)
    assert a["potential_links"] == nd * np.count_nonzero(s)


def test_mixed_shared_target() -> None:
    """An exact threshold tie goes to 96. Both classes illuminate the same site."""
    c = np.ones((8,) * 3)
    s = np.zeros_like(c)
    s[-1, 0, 0] = 2.0
    s[1, 0, 0] = 3.0
    s[4, 4, 4] = 0.01
    x, audit = event.encode(s, c, min_fraction=0.01, weak_limit=2.0)
    assert audit["donors_96"] == 1
    assert audit["donors_384"] == 1
    assert audit["potential_links"] == 480
    assert audit["photon_fraction_96"] == pytest.approx(2 / 5.01)
    assert abs(audit["raw_defect_per_H"]) < 1e-12
    assert x[0, 0, 0] == pytest.approx(0.5, abs=1e-12)
    assert x[4, 4, 4] == pytest.approx(0.99)
    assert audit["pool_pages"] <= audit["pool_limit"]


def test_mixed_covariance() -> None:
    """A shared periodic translation or unit change preserves the result."""
    s, c = _inputs(77)
    limit = float(np.quantile((s / c)[s > 0], 0.6))
    x, a = event.encode(s, c, min_fraction=0, weak_limit=limit)
    assert min(a["donors_96"], a["donors_384"]) > 0
    assert abs(a["raw_defect_per_H"]) < 1e-11
    y, b = event.encode(
        np.roll(8 * s, 2, 0), np.roll(8 * c, 2, 0), min_fraction=0, weak_limit=limit
    )
    np.testing.assert_allclose(y, np.roll(x, 2, 0), rtol=0, atol=1e-9)
    assert a["exit_per_H"] == pytest.approx(b["exit_per_H"], abs=1e-10)


def test_bad_mixed_request() -> None:
    """Reject ambiguous or invalid threshold settings."""
    s, c = _inputs(690)
    for limit in (True, -1, float("inf"), 0.01):
        with pytest.raises(ValueError, match="weak"):
            event.encode(s, c, weak_limit=limit)
    with pytest.raises(ValueError, match="weak"):
        event.encode(s, c, directions=96, weak_limit=1.0)


def test_mixed_residuals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round-trip models and skip unnecessary views for single-mode inference."""
    import json
    from pathlib import Path

    from . import island_mixed_model as model

    parent = json.loads(Path(__file__).with_name("activation_32_z65.json").read_text())
    s1, c1 = _inputs(7202)
    train = model.prepare(s1, c1, modes=tuple(model.LIMITS))
    assert "eventAll" not in train
    head = json.loads(
        json.dumps(model.fit(parent, [(train, train["mix010"])], steps=2))
    )
    s2, c2 = _inputs(7203)
    state = model.prepare(s2, c2)
    out = model.predict_all(head, state)
    assert set(out) == set(model.MODES)
    for name, (_y, audit) in out.items():
        assert audit["relative_photon_residual"] < 1e-11
        if name.startswith("mix"):
            assert audit["inventory_source"] == name[:6]
            assert (
                audit["proposal_reserve"] == state[name[:6] + "_ledger"]["exit_per_H"]
            )
    calls = []
    original = event.encode

    def traced(*args, **kwargs):
        calls.append(kwargs["weak_limit"])
        return original(*args, **kwargs)

    monkeypatch.setattr(event, "encode", traced)
    for mode in ("mix010", "mix030Net", "mix100Blend", "mix100Transfer"):
        y, audit = model.predict(head, s2, c2, mode=mode)
        np.testing.assert_array_equal(y, out[mode][0])
        assert audit == out[mode][1]
    assert calls == [0.01, 0.03, 0.10, 0.10]
    state["mix100_ledger"]["exit_per_H"] = float("inf")
    with pytest.raises(ValueError, match="exit"):
        model.predict_all(head, state)
    with pytest.raises(ValueError, match="Invalid"):
        model.predict({**head, "limits": {}}, s2, c2, mode="mix030")


def test_screen_design() -> None:
    """Training, development and confirmation use distinct paired ICs."""
    from . import island_mixed_screen as screen

    train, dev, holdout = screen.panels(340, 6)
    assert len(train) == 8
    assert len(dev) == 12
    assert len(holdout) == 12
    assert len({ic for ic, _, _ in train + dev + holdout}) == 16
    for panel in (train, dev, holdout):
        assert [(i, 1, e) for i, _, e in panel[::2]] == panel[1::2]
    assert holdout[0] == (340, -1, 0.92)
    with pytest.raises(ValueError, match="fresh"):
        screen.panels(121, 6)


def test_frozen_readout() -> None:
    """A transferred or raw prediction needs no fitted mixed weights."""
    import json
    from pathlib import Path

    from . import island_mixed_model as model

    h = json.loads(Path(__file__).with_name("activation_32_z65.json").read_text())
    s, c = _inputs(1041)
    old = json.dumps(h)
    for mode in ("mix030", "mix030Transfer"):
        x, audit = model.transfer(h, s, c, mode=mode)
        assert np.all((x >= 0) & (x <= 1))
        assert audit["relative_photon_residual"] < 1e-11
        assert audit["weak_limit"] == 0.03
    assert json.dumps(h) == old
    with pytest.raises(ValueError, match="transfer"):
        model.transfer(h, s, c, mode="mix030Blend")
