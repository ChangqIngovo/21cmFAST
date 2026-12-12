"""Compare three scalar heads on the 72 subsequent tail7 training coevals.

Use --data <split-root> --control response.json --output transfer.csv to
fit on the legacy splits only and reproduce ISLAND_ACTIVATION_TRANSFER.csv.
These 12 initial conditions are excluded from all three scalar fits. They
join the training set in the later 392-coeval fit. Each power_feasible flag
tests a necessary mass bound. It does not evaluate a spatial power spectrum.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from . import island_competition_cv as cv
from . import island_competition_pilot as pilot
from . import island_exposure_inventory as activation
from . import island_geometry_pilot as history
from . import island_inverse_inventory as inverse
from . import island_latent_trajectory as decoder
from . import island_tail_inventory as planes

_TRAIN = (
    "fineearly",
    "finelearn",
    "finewide",
    "reservoir",
    "knee",
    "transition",
    "ensemble6",
)
_MODELS = {"activation": activation, "tail": planes, "inverse": inverse}


def fit_models(control, data):
    """Fit all heads on a common cohort before loading the subsequent records."""
    records = pilot.rows(data, _TRAIN)
    permitted = set(control["training_seeds"]) | set(history._seeds(records))
    if (
        permitted & set(control["spectral_training_seeds"])
        or sum(len(r["c"]) == 8 for r in records) != 320
    ):
        raise ValueError("Invalid or overlapping scalar training cohort")
    models = {
        name: module.fit(
            control["parent"]["inventory"],
            history._inventory(records),
            training_seeds=permitted,
            field_model=control["geometry"]["fields"][0],
            directions=1536,
        )
        for name, module in _MODELS.items()
    }
    if any(
        name not in model
        or model["training_seeds"] != models["inverse"]["training_seeds"]
        for name, model in models.items()
    ):
        raise ValueError("Mismatched scalar training domains")
    return models


def compare(control, data, models):
    """Score the deployed scalar curves on all held-out 8-cell cases."""
    test = pilot.rows(data, ("tail7",))
    frozen = set(control["training_seeds"]) | set(control["spectral_training_seeds"])
    if (
        len(test) != 72
        or len(set(history._seeds(test))) != 12
        or set(history._seeds(test)) & frozen
        or any(
            len(r["c"]) != 8
            or r["redshift"] != 6.5
            or r["directions"] != 1536
            or r["periods"] != 8
            or r["doses"] != 32
            for r in test
        )
    ):
        raise ValueError("Incorrect or overlapping transfer ICs")
    for record in test:
        yield from cv._measure(models, cv._native(record))


def summarize(rows):
    """Estimate paired mass gains by resampling whole ICs with both source arms."""
    seeds = sorted({r["seed"] for r in rows})
    result, errors = {}, {}
    for name in _MODELS:
        subset = [r for r in rows if r["model"] == name]
        parts = [[r for r in subset if r["seed"] == seed] for seed in seeds]
        if len(seeds) != 12 or any(len(group) != 6 for group in parts):
            raise ValueError("Unpaired transfer comparison")
        errors[name] = np.array(
            [np.mean([r["mass_error"] for r in group]) for group in parts]
        )
        result[name] = {
            **cv._summary(subset),
            "above_one": cv._summary([r for r in subset if r["energy"] > 1]),
            "joint": sum(
                bool(r["reserve_pass"] and r["power_feasible"]) for r in subset
            ),
        }
    sample = np.random.default_rng(7463).integers(0, 12, size=(20000, 12))
    for name in ("inverse", "tail"):
        old, new = errors[name], errors["activation"]
        ratios = new[sample].mean(axis=1) / old[sample].mean(axis=1)
        result[name]["gain_from_activation"] = {
            "lower_mae_seeds": int(np.count_nonzero(new < old)),
            "fractional_mae_reduction": float(1 - new.mean() / old.mean()),
            "paired_bootstrap_p025_p975": np.quantile(
                1 - ratios, [0.025, 0.975]
            ).tolist(),
        }
    return result


def save(path, rows):
    """Write a complete comparison without replacing previous reports."""
    rows = list(rows)
    if len(rows) != len(_MODELS) * 72:
        raise ValueError("Incomplete scalar transfer report")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    """Generate the 216 model-coeval results directly from signed training data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    control = decoder.load(args.control)
    models = fit_models(control, args.data)
    rows = list(compare(control, args.data, models))
    save(args.output, rows)
    sys.stdout.write(json.dumps(summarize(rows), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
