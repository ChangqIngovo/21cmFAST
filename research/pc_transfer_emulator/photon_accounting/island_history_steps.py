"""Compare changes between adjacent reference coevals for the same native source family."""

import argparse
import itertools
import math
import sys
from pathlib import Path

from . import island_v3_epochs as controlled
from . import island_v3_gadi_data as gadi
from . import island_v3_pilot as pilot


def changes(records, redshifts, arms):
    """Report signed late-minus-early steps only for adjacent scheduled snapshots."""
    epochs = sorted(redshifts, reverse=True)
    if len(set(epochs)) != len(epochs) or len(epochs) < 2:
        raise ValueError("Expected at least two distinct redshifts")
    series = {}
    for z, arm, score in records:
        if z not in epochs or arm not in arms or (z, arm) in series:
            raise ValueError("Duplicate or unexpected coeval")
        series[z, arm] = score
    steps, missing = [], []
    for early, late in itertools.pairwise(epochs):
        for arm in arms:
            label = {"early_z": early, "late_z": late, "arm": arm}
            if (early, arm) not in series or (late, arm) not in series:
                missing.append(label)
                continue
            a, b = series[early, arm], series[late, arm]
            row = {}
            for quantity, pred, ref in (
                ("volume_xhi_pp", "mean_xhi", "reference_xhi"),
                ("mass_xhi_pp", "mass_xhi", "reference_mass_xhi"),
                ("unabsorbed_per_H", "unabsorbed_per_H", "reference_unabsorbed_per_H"),
            ):
                factor = 1 if quantity == "unabsorbed_per_H" else 100
                model = factor * (b[pred] - a[pred])
                teacher = factor * (b[ref] - a[ref])
                if not math.isfinite(model) or not math.isfinite(teacher):
                    raise ValueError("Nonfinite reference or prediction")
                row[quantity] = {
                    "prediction": model,
                    "reference": teacher,
                    "error": model - teacher,
                }
            steps.append({**label, **row})
    quantities = ("volume_xhi_pp", "mass_xhi_pp", "unabsorbed_per_H")
    return {
        "complete": not missing,
        "expected": (len(epochs) - 1) * len(arms),
        "missing": missing,
        "max_abs_step_error": {
            k: max((abs(r[k]["error"]) for r in steps), default=None)
            for k in quantities
        },
        "steps": steps,
    }


def run(work, mode, output):
    """Trace the locked forecast against the corresponding signed reference scores."""
    if mode == "controlled":
        record = pilot._read(work / "controlled_epochs.json")
        if record["seed"] != controlled.SEED:
            raise ValueError("Unexpected controlled realization")
        rows = [(r["redshift"], r["arm"], r) for r in record["rows"]]
        histories = {
            record["seed"]: changes(rows, dict(controlled.EPOCHS), controlled.ARMS)
        }
        seal = record["coefficients_sha256"]
    else:
        selection = gadi.read_result(work / "selection.json")
        seal = gadi.teacher._checksum(selection)
        histories = {}
        ic_by_seed = {}
        for seed in gadi.HISTORY_SEEDS[: int(mode[-1])]:
            rows = []
            for z in gadi.EPOCHS:
                f = work / f"score_seed{seed}_z{z:g}.json"
                if not f.is_file():
                    continue
                coeval = gadi.read_result(f)
                if (coeval["scope"], coeval["seed"], coeval["z"]) != ("score", seed, z):
                    raise ValueError(f"Incorrect coeval identity in {f}")
                if set(coeval["arms"]) != set(gadi.ARMS):
                    raise ValueError(f"Missing or unknown source arm in {f}")
                for arm, r in coeval["arms"].items():
                    if (r["seed"], r["z"], r["slope"], r["selection_sha256"]) != (
                        seed,
                        z,
                        arm,
                        seal,
                    ):
                        raise ValueError(f"Incompatible forecast in {f}")
                    if r["ic_sha256"] != ic_by_seed.setdefault(seed, r["ic_sha256"]):
                        raise ValueError(f"Mixed initial conditions for seed {seed}")
                    if r["model_supported"] and "score" in r:
                        rows.append((z, arm, r["score"]))
            histories[seed] = changes(rows, gadi.EPOCHS, gadi.ARMS)
        if len(set(ic_by_seed.values())) != len(ic_by_seed):
            raise ValueError("Repeated cosmological initial conditions")
    result = {
        "mode": mode,
        "model_sha256" if mode == "controlled" else "selection_sha256": seal,
        "complete": all(h["complete"] for h in histories.values()),
        "histories": histories,
    }
    pilot._signed(output, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("controlled", "history1", "history2"))
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = run(args.work, args.mode, args.output)
    for seed, h in result["histories"].items():
        sys.stdout.write(
            f"{seed} {len(h['steps'])}/{h['expected']} steps {h['max_abs_step_error']}\n"
        )
