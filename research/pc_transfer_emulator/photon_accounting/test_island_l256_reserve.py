"""Check grouped controls, local dose ordering and exact baseline fallback."""

import json

import numpy as np
import pytest

from . import island_l256_reserve as reserve
from . import island_learned_inventory as base

SEEDS = (13, 27, 52)
GEO = {"box_len": 256.0, "periods": 8, "redshift": 6.5}


def _rows(*, paired=True):
    for i, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        c = rng.lognormal(size=(6,) * 3)
        source = rng.lognormal(size=c.shape)
        for arm, idx in zip(("falling", "rising"), (0, 1), strict=True):
            p = source ** (0.6 + idx)
            width = 0.02 * reserve._contrast(p, c) if paired else 0.012 + 0.011 * idx
            for z, energy, stages in (
                (6.5, 0.954 + 0.005 * i, (8, 16, 24, 28, 30, 31, 32)),
                (6.4, 1.024 + 0.003 * i, (32,)),
                (6.3, 1.1, (32,)),
            ):
                if i == 2 and z != 6.5:
                    continue
                for k in stages:
                    e = energy * k / 32
                    tail = (
                        width * np.logaddexp(0.0, -abs(e - 1) / width)
                        if z != 6.3
                        else 0.0
                    )
                    yield {
                        **GEO,
                        "seed": seed,
                        "ic": str(seed),
                        "arm": arm,
                        "redshift": z,
                        "directions": 1536,
                        "doses": k,
                        "parent_sample": k >= 24,
                        "s": p * (c.sum() * e / p.sum()),
                        "c": c,
                        "xhi": np.full_like(c, max(1 - e, 0.0) + tail),
                        "unabsorbed_per_H": max(0, e - 1) + tail,
                    }


def _parent(rows, seeds=SEEDS):
    return base.fit((r for r in rows if r["parent_sample"]), training_seeds=seeds)


def test_selection_and_curve(monkeypatch):
    """Use the original training subset for each complete out-of-seed control fit."""
    rows = list(_rows())
    old = _parent(rows)
    folds = []

    def fit_fold(samples, *, training_seeds):
        samples = list(samples)
        folds.append((samples, training_seeds))
        return fit(samples, training_seeds=training_seeds)

    fit = base.fit
    monkeypatch.setattr(base, "fit", fit_fold)
    model, report = reserve.fit(old, lambda: iter(rows), training_seeds=SEEDS)
    assert report["accepted"]
    assert len(folds) == 3
    for samples, seeds in folds:
        assert len(seeds) == 2
        assert {r["seed"] for r in samples} == seeds
        assert all(r["parent_sample"] for r in samples)
        assert {r["arm"] for r in samples} == set(reserve._ARMS)
    assert "crossfit" not in old
    assert len(model["crossfit"]["heads"]) == 2
    stable = json.loads(json.dumps(model, allow_nan=False))
    json.dumps(report, allow_nan=False)
    for r in rows:
        if r["doses"] != 32:
            continue
        geo = reserve._geometry(r)
        s, c = r["s"], r["c"]
        x, y, e = base.curve(stable, s, c, **geo)
        a, b, _ = base.curve(stable, s * 0.998, c, **geo)
        np.testing.assert_array_equal(x, a)
        np.testing.assert_allclose(y, b, atol=1.0e-14)
        assert np.all(np.diff(y) >= -1.0e-14)
        assert np.all(np.diff(x - y) >= -1.0e-14)
        assert np.all(y >= np.maximum(x - 1, 0) - 1.0e-14)
        assert np.all(y <= x + 1.0e-14)
        xx, yy, _ = base.curve(old, s, c, **geo)
        np.testing.assert_array_equal(xx, x)
        edge = (x < 0.75) | (x > 1.2)
        np.testing.assert_array_equal(y[edge], yy[edge])
        if geo["redshift"] == 6.3:
            np.testing.assert_array_equal(y, yy)
        m, q = base.predict_mass(stable, s, c, **geo)
        assert m + e == pytest.approx(1 + q, abs=1e-13)


def test_weak_contrast_falls_back_per_epoch():
    """Reject a local arm regression even if another epoch can be improved."""
    rows = list(_rows(paired=False))
    old = _parent(rows)
    model, report = reserve.fit(old, rows, training_seeds=SEEDS)
    key = base._geometry_key(6, 256, 6.5, 8)
    assert report["accepted"]
    assert key not in model["crossfit"]["heads"]
    assert not report["groups"][key]["accepted"]
    assert report["groups"][key]["reason"] == "reserve_pass lost"
    row = next(r for r in rows if r["redshift"] == 6.5)
    args = (row["s"], row["c"])
    assert base.predict_mass(
        model, *args, **reserve._geometry(row)
    ) == base.predict_mass(old, *args, **reserve._geometry(row))


def test_fallbacks():
    """Lack of replicates or matched arms cannot promote a correction."""
    rows = [r for r in _rows() if r["seed"] in SEEDS[:2]]
    old = _parent(rows, SEEDS[:2])
    selected, report = reserve.fit(old, rows, training_seeds=SEEDS[:2])
    assert selected is old
    assert not report["accepted"]
    rows = [r for r in _rows() if r["arm"] == "rising"]
    old = _parent(rows)
    selected, report = reserve.fit(old, rows, training_seeds=SEEDS)
    assert selected is old
    assert not report["accepted"]


@pytest.mark.parametrize(
    ("key", "val", "message"),
    [
        ("seed", 199, "seed"),
        ("directions", 384, "row"),
        ("arm", "flat", "row"),
        ("unabsorbed_per_H", 1.0, "ledger"),
        ("ic", "27", "IC"),
    ],
)
def test_untrusted_row(key, val, message):
    """Reject wrong calibration data or duplicate exposure keys before scoring."""
    rows = list(_rows())
    old = _parent(rows)
    rows[0][key] = val
    with pytest.raises(ValueError, match=message):
        reserve.fit(old, rows, training_seeds=SEEDS)
    with pytest.raises(ValueError, match="Duplicate"):
        reserve.fit(old, [*rows[1:], rows[1]], training_seeds=SEEDS)


def test_protect_arms_and_passes():
    """A better pooled error never excuses a lost arm or a lost pass."""
    ref = {
        "mass_pass": True,
        "reserve_pass": True,
        "power_feasible": True,
        "endpoint_match": True,
        "mass_error": 1.0e-5,
        "reserve_error": 1.0e-5,
        "joint_bound": 0.04,
    }
    good = {**ref, "mass_error": 1.0e-6, "reserve_error": 1.0e-6, "joint_bound": 0.002}
    records = [
        {"seed": 13, "arm": arm, "baseline": ref, "trial": good}
        for arm in reserve._ARMS
    ]
    assert reserve._decide(records)[0]
    for key in ("mass_pass", "reserve_pass", "power_feasible", "endpoint_match"):
        records[-1]["trial"] = {**good, key: False}
        assert not reserve._decide(records)[0]
    records[-1]["trial"] = {**good, "reserve_error": 1.01e-5}
    assert not reserve._decide(records)[0]

    records[-1]["trial"] = good
    worse = {**ref, "mass_error": 1.01e-5}
    records.append({"seed": 27, "arm": "falling", "baseline": ref, "trial": worse})
    assert reserve._decide(records) == (False, "seed 27 mass_error regression")


def test_zero_emission_anchor():
    """Empty sources are valid complete-neutral endpoints with no response fit."""
    rows = list(_rows())
    anchors = [
        {
            **r,
            "redshift": 12.0,
            "s": np.zeros_like(r["s"]),
            "xhi": np.ones_like(r["c"]),
            "unabsorbed_per_H": 0.0,
        }
        for r in rows
        if r["redshift"] == 6.4
    ]
    rows.extend(anchors)
    parent = _parent(rows)
    model, report = reserve.fit(parent, rows, training_seeds=SEEDS)
    assert report["accepted"]
    key = base._geometry_key(6, 256, 12, 8)
    assert not report["groups"][key]["accepted"]
    r = anchors[0]
    assert base.predict_mass(model, r["s"], r["c"], **reserve._geometry(r)) == (
        1.0,
        0.0,
    )
    r["unabsorbed_per_H"] = 1.0e-10
    with pytest.raises(ValueError, match="ledger"):
        reserve.fit(parent, rows, training_seeds=SEEDS)
