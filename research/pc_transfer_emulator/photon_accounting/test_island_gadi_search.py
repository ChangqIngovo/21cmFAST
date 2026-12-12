"""Exercise real graph gradients and the grouped search on reduced periodic cubes."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.special import expit

from . import island_gadi_search as gs
from . import island_graph_training as training
from . import island_pbs_submit as driver
from .test_island_cubic_graph import _row


def test_design():
    """Every point in the declared Cartesian grid is present exactly once."""
    trials = list(gs.recipes())
    assert len(trials) == len({r.name for r in trials}) == 96
    assert sum(gs._original(t) for t in trials) == 3
    assert len(gs._promote(trials, {t.name: 0 for t in trials})) == 9
    assert not any(t.warm or t.spectrum for t in trials)
    assert {
        (t.kind, (t.depth, t.width), t.name.split("_")[2], t.schedule, t.terminal)
        for t in trials
    } == set(
        product(gs.graph.KINDS, ((3, 24), (4, 32)), gs.OBJECTIVES, gs.DECAY, (1, 3))
    )
    old = next(t for t in trials if gs._original(t))
    row = _row(208)[0]
    legacy = training.fit_member([row], kind=old.kind, steps=2)
    assert gs._fit([row], old, 2) == legacy
    with pytest.raises(ValueError, match="cropped graph"):
        gs._fit([row], replace(old, name="invalid", spectrum=0.1), 2)


def test_star_gradient():
    """Use finite differences on the explicit nonperiodic loss, including border cells."""
    rng = np.random.default_rng(17702)
    x, y = rng.uniform(0.82, 0.99, size=(2, 5, 5, 5))
    v = rng.normal(size=x.shape)
    positive = 2.4
    t = expit((y - 0.9) / 0.004)

    def loss(x):
        p = expit((x - 0.9) / 0.020)
        value = 0.0
        for i in np.ndindex(x.shape):
            star = [p[i], t[i]]
            for a in range(3):
                for step in (-1, 1):
                    if 0 <= i[a] + step < len(x):
                        j = list(i)
                        j[a] += step
                        j = tuple(j)
                        star[0] *= 1 - p[j]
                        star[1] *= 1 - t[j]
                        if step == 1:
                            e, target = p[i] * p[j], t[i] * t[j]
                            value -= (
                                target * np.log(e) + (1 - target) * np.log1p(-e)
                            ) / 3
            if all(0 < k < len(x) - 1 for k in i):
                e, target = star
                value -= positive * target * np.log(e) + (1 - target) * np.log1p(-e)
        return 0.020 * value

    dx = training._crop_topology(x.ravel(), y.ravel(), positive)
    h = 1e-7
    np.testing.assert_allclose(
        dx @ v.ravel(),
        (loss(x + h * v) - loss(x - h * v)) / (2 * h),
        rtol=2.0e-7,
        atol=2.0e-7,
    )


def _samples():
    rows = []
    for seed, arm in product((1, 2, 3), gs.data.ARMS):
        row = _row(seed + 101 * gs.data.ARMS.index(arm))[0]
        rows.extend(dict(row, seed=seed, arm=arm, k=k) for k in (8, 32))
    return rows


def test_grouped_search_and_replay(tmp_path, monkeypatch, capsys):
    """Refit the winner once. Reuse only checked folds from identical inputs."""
    rows = _samples()
    trials = [
        t
        for t in gs.recipes()
        if t.name
        in (
            "straight_3_default_cosine_1",
            "pool_4_island_linear_3",
            "axial_3_neutral_linear_1",
        )
    ]
    assert len(trials) == 3
    args = {
        "output": tmp_path / "competition-search" / "search",
        "parent": "parent",
        "workers": 1,
        "trials": trials,
        "screen_steps": 1,
        "full_steps": 2,
    }
    fitted = []
    fn = gs._fit

    def fit(subset, trial, steps):
        fitted.append(({r["seed"] for r in subset}, len(subset), steps))
        return fn(subset, trial, steps)

    monkeypatch.setattr(gs, "_fit", fit)
    monkeypatch.setattr(gs, "_eligible", lambda folds: True)
    network, report = gs.select(rows, {1, 2, 3}, **args)
    assert report["selected"]
    assert report["folds"][report["method"]]["eligible"]
    assert network["training_seeds"] == [1, 2, 3]
    assert fitted == [
        ({1, 2, 3} - {s}, 8, step) for step in (1, 2) for _ in trials for s in (1, 2, 3)
    ] + [({1, 2, 3}, 12, 2)]
    assert len(report["folds"]) == 12
    assert len(report["screen"]) == 3
    for score in report["folds"].values():
        assert [(r["seed"], r["arm"]) for r in score["folds"]] == list(
            product((1, 2, 3), gs.data.ARMS)
        )
    driver.status(args["output"].parent, False)
    assert "patch=9 full=9" in capsys.readouterr().out
    fitted.clear()
    assert gs.select(rows, {1, 2, 3}, **args) == (network, report)
    assert fitted == [({1, 2, 3}, 12, 2)]
    monkeypatch.setattr(gs, "_eligible", lambda folds: False)
    fitted.clear()
    assert gs.select(rows, {1, 2, 3}, **args)[0] is None
    assert not fitted
    args["parent"] = "different"
    with pytest.raises(ValueError, match="fold identity"):
        gs.select(rows, {1, 2, 3}, **args)
    args["parent"] = "parent"
    rows[0]["y"].flat[0] += 0.001
    with pytest.raises(ValueError, match="fold identity"):
        gs.select(rows, {1, 2, 3}, **args)


def test_coverage_and_gate(tmp_path):
    """Do not accept a missing arm, a duplicate row or a lost volume pass."""
    rows = _samples()
    args = {"output": tmp_path, "parent": "parent", "workers": 1}
    head, report = gs.select(rows[:-1], {1, 2, 3}, **args)
    assert head is None
    assert not report["selected"]
    with pytest.raises(ValueError, match="repeated"):
        gs.select([*rows, rows[-1]], {1, 2, 3}, **args)
    base = {
        "mae": 0.01,
        "wrong_cells": 4,
        "false": 0,
        "missed": 0,
        "primary": True,
        "power": True,
        "grid": True,
        "volume": True,
    }
    test = dict(base, mae=0.009, wrong_cells=3)
    folds = [{"trial": test, "control": base}]
    assert gs._eligible(folds)
    test["volume"] = False
    assert not gs._eligible(folds)


@pytest.mark.parametrize("bad", ["shared", "split", "calibrated"])
def test_split_by_initial_density(bad, monkeypatch):
    """Reject crossed physical ICs before launching any search fits."""
    from . import island_spatial_gadi as spatial

    seeds = sorted(spatial.FIT_SEEDS)
    model = {
        "training_seeds": seeds,
        "geometry": {},
        "spectral_initial_conditions": ["reserved"],
    }

    def records():
        for seed, arm in product(seeds, gs.data.ARMS):
            ic = str(seed)
            if bad == "shared":
                ic = "common"
            if bad == "split":
                ic = ic + arm
            if bad == "calibrated":
                ic = "reserved"
            yield {
                "seed": seed,
                "arm": arm,
                "ic_sha256": ic,
                "redshift": gs.data.LATE,
                "directions": 1536,
                "periods": 8,
                "box_len": 256,
                "stages": (0, *spatial.STAGES),
                "c": np.broadcast_to(1.0, (128,) * 3),
            }

    monkeypatch.setattr(gs.model.decoder, "_verify", lambda _: None)
    monkeypatch.setattr(training, "examples", lambda parent, stream: stream)
    with pytest.raises(ValueError, match="overlapping"):
        gs.model.build_l256(
            model, records, selector=lambda *args: pytest.fail("training started")
        )


def test_prior_training_and_missing_input(tmp_path, monkeypatch):
    """Discover the old spatial seed archive and report a missing companion during planning."""
    from types import SimpleNamespace

    from . import island_distilled_gadi as g
    from . import island_distilled_gadi_train as train
    from . import island_reference_pbs as refs

    args = SimpleNamespace(
        action="competition-search",
        root=tmp_path / "root",
        revision="new",
        repo=tmp_path,
        runtime=tmp_path / "runtime",
        study=tmp_path / "study",
        work=tmp_path / g.PARENT,
        previous=tmp_path / g.REFERENCE,
        angular=tmp_path / "angular",
        path_root=tmp_path / "paths",
        forecast=[],
    )
    monkeypatch.delenv("PC_SUCCESSOR_FINE_PATH", raising=False)
    driver._normalize_action(args)
    out = driver._output(args)
    with pytest.raises(SystemExit, match="PC_DISTILLED_RUNTIME"):
        driver._resolve_runtime(args)
    old = args.root / driver.PRIOR_SPATIAL / "spatial" / "train"
    old.mkdir(parents=True)
    g._save(old / "campaign.json", g.data.signed({"runtime": str(args.runtime)}))
    assert driver._resolve_runtime(args) == args.runtime
    monkeypatch.setattr(
        refs,
        "schedule_references",
        lambda *a, **k: refs.ReferenceJobs([], [], [], {c: [] for c in g.cases()}, {}),
    )

    def submit(*args, **opts):
        assert opts["reuse_train"] == old
        raise FileNotFoundError(old / "missing.npz")

    monkeypatch.setattr(train, "submit", submit)
    with pytest.raises(SystemExit, match=r"missing.npz.*competition-search-retry"):
        driver._paired(args, out)
    assert driver.read(out / "recovery_state.json")["phase"] == "stopped"
