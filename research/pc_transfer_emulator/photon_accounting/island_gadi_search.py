"""Bounded search on L256 training ICs inside the single adoption allocation.

All validation folds below are internal to graph training. The shared
backbone has seen these ICs. The independent campaign uses different ICs.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product

import numpy as np
from scipy.special import expit

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_aperture_training as metrics
from . import island_competition_model as model
from . import island_cubic_graph as graph
from . import island_graph_training as training
from . import island_v3_gadi_data as data
from .island_graph_search import Trial

SCHEMA = "l256-graph-search-v1"
SCREEN = 256
GAINS = (0.75, 1.0)
OBJECTIVES = {
    "default": {"mask": 0.0, "volume": 0.30, "huber": 0.009},
    "neutral": {"mask": 0.22, "volume": 0.45, "huber": 0.009, "emphasis": 4.0},
    "sharp": {"mask": 0.07, "volume": 0.20, "huber": 0.003, "ce": 0.08},
    "island": {
        "mask": 0.10,
        "volume": 0.30,
        "huber": 0.009,
        "topology": 0.09,
        "positive": 2.4,
    },
}
DECAY = {"cosine": (0.0025, 3000), "linear": (0.0018, 4800)}


def recipes():
    """Enumerate the crossed design, keeping the previous three fits as controls."""
    for kind, size, loss, schedule, terminal in product(
        graph.KINDS, ((3, 24), (4, 32)), OBJECTIVES, DECAY, (1, 3)
    ):
        depth, width = size
        name = f"{kind}_{depth}_{loss}_{schedule}_{terminal}"
        yield Trial(
            name=name,
            seed=6840,
            lr=DECAY[schedule][0],
            spectrum=0,
            warm=False,
            kind=kind,
            depth=depth,
            width=width,
            schedule=schedule,
            terminal=terminal,
            **OBJECTIVES[loss],
        )


def _original(trial):
    return trial == Trial(
        name=f"{trial.kind}_3_default_cosine_1",
        kind=trial.kind,
        depth=3,
        width=24,
        warm=False,
        seed=6840,
        lr=0.0025,
        spectrum=0,
        terminal=1,
        **OBJECTIVES["default"],
    )


def _fit(rows, trial, steps):
    return training.fit_member(
        rows,
        kind=trial.kind,
        depth=trial.depth,
        steps=steps,
        seed=trial.seed,
        trial=None if _original(trial) else trial,
    )


def _patch_score(row, trial, member):
    """Use matched patch locations and the proposal's own local mass to screen."""
    rng = np.random.default_rng([77121, row["seed"], data.ARMS.index(row["arm"])])
    w = graph.parameters(member)
    before, after = [], []
    for _ in range(24 if len(row["x"]) > 18 else 1):
        f, idx, core, (odds, u, c, y) = training._crop(row, trial.depth, 10, rng)
        x = u * expit(odds)
        delta = graph._run(f, idx, w, trial.kind)[core]
        fit = graph._capped_odds(odds + 0.75 * delta, u, c, np.average(x, weights=c))
        for result, field in ((before, x), (after, fit)):
            result.append(
                (
                    float(np.mean(np.abs(field - y))),
                    float(np.mean((field > 0.9) != (y > 0.9))),
                )
            )
    return {
        "seed": row["seed"],
        "arm": row["arm"],
        "control": np.mean(before, axis=0).tolist(),
        "trial": np.mean(after, axis=0).tolist(),
    }


def _rank(folds):
    before, after = (
        np.mean([row[key] for row in folds], axis=0) for key in ("control", "trial")
    )
    # Smooth the sparse mask rates by 0.0001 before taking relative changes.
    relative = (after - before) / (before + np.array([1e-7, 1e-4]))
    return float(relative.mean())


def _promote(trials, ranks):
    """Carry controls and two challengers per message rule to whole-box checks."""
    selected = [t for t in trials if _original(t)]
    for kind in graph.KINDS:
        eligible = [t for t in trials if t.kind == kind and not _original(t)]
        selected.extend(sorted(eligible, key=lambda t: (ranks[t.name], t.name))[:2])
    return selected


def _metrics(field, row):
    return {
        **metrics._metrics(field, row),
        "volume": bool(abs(np.mean(field - row["y"])) <= 0.001),
    }


def _eligible(folds):
    return (
        model._selection(folds)
        and sum(r["trial"]["volume"] - r["control"]["volume"] for r in folds) >= 0
    )


def _order(folds):
    """Break ties by island and cell errors, then spectra and MAE."""

    def total(key):
        return sum(r["trial"][key] for r in folds)

    return (
        total("missed"),
        total("false"),
        total("wrong_cells"),
        -total("primary"),
        -total("power"),
        -total("volume"),
        total("mae"),
    )


def _full(rows, member, seeds, baseline):
    scores = {}
    for gain, guard in product(GAINS, (False, True)):
        head = dict(model._network(member, seeds, gain), boundary_guard=guard)
        name = f"gain{gain:g}" + ("_guard" if guard else "")
        folds = []
        for r in rows:
            x, c = r["x"], r["rho"]
            fit = graph.correct(
                head, r["f"], r["l"], x, r["u"], c, float(np.average(x, weights=c))
            )
            folds.append(
                {
                    "seed": r["seed"],
                    "arm": r["arm"],
                    "control": baseline[r["seed"], r["arm"]],
                    "trial": _metrics(fit, r),
                }
            )
        scores[name] = {"gain": gain, "boundary_guard": guard, "folds": folds}
    return scores


def _cached(path, identity, run):
    """Reuse a successful fold after interruption for identical inputs only."""
    if path.is_file():
        saved = data.read_result(path)
        if saved["identity"] != identity:
            raise ValueError(f"Changed graph fold identity at {path}")
        return saved["scores"]
    scores = run()
    _save(path, data.signed({"identity": identity, "scores": scores}))
    return scores


def select(
    rows,
    seeds,
    *,
    output,
    parent,
    workers,
    trials=None,
    screen_steps=SCREEN,
    full_steps=None,
):
    """Select by whole-volume validation of two withheld arms per initial condition."""
    trials = list(recipes() if trials is None else trials)
    names = {t.name for t in trials}
    if not trials or len(names) != len(trials) or workers not in range(1, 4):
        raise ValueError("Invalid search budget")
    finals = [r for r in rows if r["k"] == 32]
    expected = set(product(seeds, data.ARMS))
    keys = [(r["seed"], r["arm"], r["k"]) for r in rows]
    if (
        len(seeds) != 3
        or any(k[:2] not in expected for k in keys)
        or len(keys) != len(set(keys))
    ):
        raise ValueError("Unexpected or repeated graph training row")
    report = {
        "schema": SCHEMA,
        "method": "response",
        "selected": False,
        "training_seeds": sorted(seeds),
        "screen_steps": screen_steps,
        "recipes": {t.name: asdict(t) for t in trials},
        "steps": {t.name: full_steps or DECAY[t.schedule][1] for t in trials},
        "screen": {},
        "folds": {},
    }
    if len(finals) != len(expected):
        report["reason"] = "Incomplete support for six terminal training fields"
        return None, report
    output.mkdir(parents=True, exist_ok=True)
    signature = data.teacher._checksum(
        {
            "parent": parent,
            "schema": SCHEMA,
            "gains": GAINS,
            "keys": keys,
            "rows": [
                [data.teacher._digest(r[k]) for k in ("f", "l", "rho", "x", "y", "u")]
                for r in rows
            ],
        }
    )
    report["input_sha256"] = signature
    baseline = {(r["seed"], r["arm"]): _metrics(r["x"], r) for r in finals}

    def fold(task):
        stage, t, seed = task
        steps = screen_steps if stage == "patch" else report["steps"][t.name]
        identity = {
            "signature": signature,
            "stage": stage,
            "recipe": asdict(t),
            "held": seed,
            "steps": steps,
        }
        path = output / f"{stage}_{t.name}_{seed}.json"

        def run():
            member = _fit([r for r in rows if r["seed"] != seed], t, steps)
            withheld = [r for r in finals if r["seed"] == seed]
            if stage == "patch":
                return [_patch_score(r, t, member) for r in withheld]
            return _full(withheld, member, seeds - {seed}, baseline)

        return _cached(path, identity, run)

    candidates = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ranks = {}
        for trial in trials:
            parts = pool.map(fold, product(("patch",), (trial,), sorted(seeds)))
            rows_cv = [r for part in parts for r in part]
            ranks[trial.name] = _rank(rows_cv)
            report["screen"][trial.name] = {"rank": ranks[trial.name], "folds": rows_cv}
        finalists = _promote(trials, ranks)
        report["promoted"] = [t.name for t in finalists]
        for trial in finalists:
            parts = list(pool.map(fold, product(("full",), (trial,), sorted(seeds))))
            for variant, info in parts[0].items():
                fields = [r for part in parts for r in part[variant]["folds"]]
                name = f"{trial.name}_{variant}"
                accepted = _eligible(fields)
                report["folds"][name] = {
                    **info,
                    "recipe": trial.name,
                    "eligible": accepted,
                    "folds": fields,
                    "totals": {
                        group: {
                            key: sum(row[group][key] for row in fields) / len(fields)
                            if key == "mae"
                            else sum(row[group][key] for row in fields)
                            for key in fields[0][group]
                        }
                        for group in ("control", "trial")
                    },
                }
                if accepted:
                    candidates.append((_order(fields), name, trial))
    if not candidates:
        report["reason"] = "No graph improved the joint training-fold criteria"
        return None, report
    _, name, trial = min(candidates)
    winner = report["folds"][name]
    member = _fit(rows, trial, report["steps"][trial.name])
    report.update(method=name, selected=True, reason="Passed full-field training folds")
    return dict(
        model._network(member, seeds, winner["gain"]),
        boundary_guard=winner["boundary_guard"],
    ), report
