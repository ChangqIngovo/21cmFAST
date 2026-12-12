"""Replay the scalar search on 320 legacy labels and 100 development coevals.

Run with --control response.json --data <split-root> --output search.csv.
Only the 60 ICs external to the frozen spatial predictors rotate through five
whole-IC folds. The 56 other coevals stay in training. Development is the
previously scored subset with N=8, z=6.5 and E in [0.8, 1.024].

All combinations use a 201-knot inverse curve as a search proxy. The deployed
curve has 1201 knots, enforces local capacity and joins the parent inventory.
The two-member recipe was chosen after exploring these development samples.
This table describes tuning. Its feasible count is a necessary mass bound
for joint power accuracy, not a measurement of the actual power spectrum.

With --transfer, fit only the old 320 records and use the complete deployed
scalar predictor on the subsequent 72 training examples in tail7 instead.
"""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import island_competition_cv as cv
from . import island_competition_inventory as competition
from . import island_competition_pilot as pilot
from . import island_distilled_score as score
from . import island_geometry_pilot as history
from . import island_inverse_inventory as inverse
from . import island_latent_trajectory as decoder
from . import island_survival_inventory as survival
from . import island_tail_inventory as tail
from .island_v3_study import POWER_TOL, RESERVE_ATOL_PER_H, RESERVE_RTOL

_DEV = (*pilot.DEV, "spectrum_v6", "transfer_v6")
_TRAIN = ("fineearly", "finelearn", "reservoir", "knee", "transition", "ensemble6")
_GRID = (
    (0.08, 0.13, 0.17, 0.22),
    (0.28, 0.30, 0.48),
    (0.27, 0.35, 0.55),
    (0.23, 0.40, 0.42, 0.70),
    (0.0, 0.5, 2.0, 5.0),
    ("sum", "log"),
    (0.0, 0.5),
)
_COLUMNS = ("exponent", "width", "length", "amplitude", "slab", "target", "rbf")


def _dev():
    path = Path(__file__).with_name("ISLAND_COMPETITION_PILOT.csv")
    cases = {(p, n): c for p in _DEV for n, c in score._cases(p).items()}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] != "guard_extended_inverse_tail":
                continue
            case = cases.pop((row["panel"], row["case"]))
            if case[1] == "N16" or case[2] != 6.5:
                continue
            s, c = score._native(case)
            e = s.sum() / c.sum()
            if not 0.8 - 1e-14 <= e <= 1.024 + 1e-14:
                continue
            mass = float(row["reference_mass"])
            reserve = max(mass + e - 1, 0.0)
            yield {
                "s": s,
                "c": c,
                "seed": case[0],
                "arm": case[1],
                "reference_mass": mass,
                "reference_reserve": reserve,
                "reference_floor": row["reference_floor"] == "True",
            }
    if cases:
        raise ValueError("Incomplete historical development panel")


def _data(control, data):
    train = [cv._native(r) for r in pilot.rows(data, _TRAIN)]
    dev = list(_dev())
    # The response checkpoint also contains regressors trained on six
    # reservoir ICs. They are not used in this scalar comparison.
    prior = control["parent"]["inventory"]
    fields = [prior["conditional"]["field"], control["geometry"]["fields"][0]]
    fixed = set(prior["training_seeds"]) | set(control["spectral_training_seeds"])
    for field in fields:
        fixed.update(field["training_seeds"])
    used = set(control["training_seeds"]) | fixed
    seeds = np.array([r["seed"] for r in train + dev])
    independent = sorted(set(pilot._training(_TRAIN[2:])))
    if (
        len(train) != 320
        or len(dev) != 100
        or len(independent) != 60
        or set(independent) & fixed
        or set(seeds[:320]) & set(control["spectral_training_seeds"])
        or set(seeds[320:]) & (set(seeds[:320]) | used)
    ):
        raise ValueError("Incorrect or overlapping training and evaluation ICs")
    cache = {}
    profiles, targets = [], []
    for i, row in enumerate(train + dev):
        s, c = row["s"], row["c"]
        energy = float(s.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))
        mass, reserve = row["reference_mass"], row["reference_reserve"]
        if i < len(train):
            sample = {**row, "xhi": row["xhi_stages"][-1], "unabsorbed_per_H": reserve}
            survival._observation(sample, energy, c)
        key = (np.round(s / s.mean(), 10).tobytes(), c.tobytes())
        if key not in cache:
            cache[key] = tail._profile(s, c, fields, (6.5, 16.0, 8))
        profiles.append(cache[key])
        targets.append((energy, mass, reserve, row["reference_floor"]))
    indices = np.arange(len(seeds))
    development = indices >= len(train)
    splits = [(indices[~development], indices[development])]
    for i in range(5):
        test = np.isin(seeds, independent[i::5])
        splits.append((indices[~development & ~test], indices[test]))
    return np.array(profiles), np.asarray(targets).T, splits


def _geometry(profiles, train, weight, mixing):
    if weight < 0:
        profiles = profiles[:, :130]
        scale = 0.45 * competition._scale(profiles[train])
    else:
        scale = tail._scale(profiles[train], weight)
    z = (profiles - profiles[train].mean(axis=0)) / scale
    sim = z @ z[train].T
    if mixing:
        q = (z * z).sum(1)
        radial = np.exp(-0.5 * (q[:, None] + q[train] - 2 * sim))
        sim = (1 - mixing) * sim + mixing * radial
    return sim


def _predict(targets, splits, similarities, spec, n=201):
    exponent, width, length, amplitude, _, target, _ = spec
    energy, mass, reserve, _ = targets
    u, total = tail._encode(energy, np.where(energy >= 1, mass, reserve), exponent)
    y = total if target == "sum" else np.log(total)
    x = np.linspace(-(0.25**exponent), 0.06**exponent, n)
    probe = x[:, None] / 0.04**exponent - u
    phi = np.exp(-0.5 * (probe / width) ** 2)
    psi = amplitude**2 * np.exp(-0.5 * (probe / length) ** 2)
    prediction = np.full(len(energy), np.nan)
    for (train, test), similarity in zip(splits, similarities, strict=True):
        z = u[train]
        k = tail._kernel(z[:, None] - z, similarity[train], width, length, amplitude)
        k.flat[:: len(k) + 1] += tail._RIDGE
        center = y[train].mean()
        alpha = cho_solve(cho_factor(k), y[train] - center)
        smooth = (phi[:, train] @ alpha)[None, :] + center
        values = smooth + (similarity[test] * alpha) @ psi[:, train].T
        values = values.clip(y[train].min(), y[train].max())
        if target == "log":
            values = np.exp(values)
        m = np.minimum.accumulate(
            np.maximum((values - x) / 2, 0) ** (1 / exponent), axis=1
        )
        r = np.maximum.accumulate(
            np.maximum((values + x) / 2, 0) ** (1 / exponent), axis=1
        )
        for i, d, q in zip(test, r - m, r, strict=True):
            offset = energy[i] - 1
            prediction[i] = np.interp(offset, d, q) + max(0, offset - d[-1])
    return prediction


def _summary(targets, prediction, indices, name):
    energy, mass, reserve, floor = targets[:, indices]
    p = prediction[indices]
    active = ~floor.astype(bool)
    high = active & (energy > 1)
    estimate = np.maximum(1 - energy + p, 0)
    error = np.abs(estimate - mass)
    good = np.abs(p - reserve) <= np.maximum(RESERVE_ATOL_PER_H, RESERVE_RTOL * reserve)
    possible = active & (
        np.abs(estimate**2 - mass**2) <= POWER_TOL * (estimate**2 + mass**2)
    )
    values = {
        "n": len(indices),
        "active": active.sum(),
        "above_one_active": high.sum(),
        "mae": f"{error.mean():.9g}",
        "above_one_mae": f"{error[high].mean():.9g}",
        "reserve": good.sum(),
        "feasible": possible.sum(),
        "joint": (possible & good).sum(),
        "above_one_joint": (high & possible & good).sum(),
    }
    return {f"{name}_{key}": value for key, value in values.items()}


def search(control, data):
    """Cross every listed value, with an inverse baseline and the selected pair."""
    profiles, targets, splits = _data(control, data)
    members = []
    held = np.concatenate([i for _, i in splits[1:]])

    def row(spec, p, family):
        return {
            "family": family,
            **dict(zip(_COLUMNS, spec, strict=True)),
            **_summary(targets, p, held, "cv"),
            **_summary(targets, p, splits[0][1], "dev"),
        }

    baseline = (0.15, 0.45, 0.30, 0.3, -1.0, "log", 0.0)
    old = [_geometry(profiles, j, -1, 0) for j, _ in splits]
    yield row(baseline, _predict(targets, splits, old, baseline), "inverse")
    selected = [(*spec, "sum", 0.0) for spec in tail._MEMBERS]
    for w, mix in product(_GRID[4], _GRID[6]):
        s = [_geometry(profiles, j, w, mix) for j, _ in splits]
        for spec in product(*_GRID[:4], [w], _GRID[5], [mix]):
            p = _predict(targets, splits, s, spec)
            chosen = spec in selected
            if chosen:
                members.append(p)
            yield row(spec, p, "member" if chosen else "trial")
    if len(members) != len(selected):
        raise ValueError("Incomplete ensemble search")
    yield row([""] * len(_COLUMNS), np.mean(members, axis=0), "tail")


def transfer(control, data):
    """No hyperparameter selection on the subsequent 12 training ICs."""
    records = pilot.rows(data, _TRAIN)
    params = {
        "field_model": control["geometry"]["fields"][0],
        "training_seeds": set(control["training_seeds"]) | set(history._seeds(records)),
    }
    test = pilot.rows(data, ("tail7",))
    if (
        len(test) != 72
        or params["training_seeds"] & set(control["spectral_training_seeds"])
        or set(history._seeds(test))
        & (params["training_seeds"] | set(control["spectral_training_seeds"]))
    ):
        raise ValueError("Incomplete transfer sample or IC overlap")
    parent = control["parent"]["inventory"]
    models = {
        name: module.fit(parent, history._inventory(records), **params)
        for name, module in (("inverse", inverse), ("tail", tail))
    }
    for record in test:
        yield from cv._measure(models, cv._native(record))


def main(argv=None):
    """Write the requested replay as one CSV file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args(argv)
    model = decoder.load(args.control)
    rows = list((transfer if args.transfer else search)(model, args.data))
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
