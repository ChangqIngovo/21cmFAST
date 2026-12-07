"""Recheck the archived L256 labels and frozen finite-transport regression benchmark."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
from itertools import product
from pathlib import Path

from research.pc_transfer_emulator.fesc_validation.protocol import SEEDS, redshifts
from research.pc_transfer_emulator.gadi_campaign.protocol import (
    MODEL_PATH,
    MODEL_SHA256,
)

from .diagnose import ARMS, CASES, SLOPES, _epochs

HERE = Path(__file__).resolve().parent
VERIFICATION = HERE / "verification"


def check_history(rows, budgets):
    """Verify paired input identities, labels and the documented late-time degeneracy."""
    archive, _, _, finite_ledger = _epochs(budgets)
    expected = set(product(SEEDS, redshifts(), CASES))
    indexed = {(int(r["seed"]), float(r["z"]), r["case"]): r for r in rows}
    if (
        set(indexed) != expected
        or len(rows) != len(expected)
        or len(budgets) != len(expected)
    ):
        raise ValueError("Incomplete or duplicate coeval in the frozen history matrix")
    archived_rows = {(int(r["seed"]), float(r["z"]), r["case"]): r for r in budgets}
    if set(archived_rows) != expected:
        raise ValueError("Budget archive does not match the history matrix")

    for (seed, z, case), row in indexed.items():
        archived = archive[seed, z][case]
        if (
            row["archive_control_pass"] != "True"
            or row["archived_source_sha256"]
            != archived_rows[seed, z, case]["source_sha256"]
            or float(row["finite_xM"]) != archived["pc_xHI_mass"]
            or float(row["finite_xV"]) != archived["pc_xHI_volume"]
        ):
            raise ValueError(
                f"Archived finite reference mismatch at {seed}, {z}, {case}"
            )
        if not (
            abs(float(row["ledger"])) <= 1e-9
            and abs(float(row["closed_mass_error"])) <= 1e-5
        ):
            raise ValueError(f"Closed photon budget failed at {seed}, {z}, {case}")

    for seed, z in product(SEEDS, redshifts()):
        capacities = {indexed[seed, z, case]["capacity_sha256"] for case in CASES}
        if len(capacities) != 1:
            raise ValueError(f"Different capacity fields at {seed}, {z}")

    seed, z = 107031, 6.4
    falling, rising = (indexed[seed, z, f"matched_{slope}"] for slope in SLOPES)
    if any(float(r["xV"]) != 0 or float(r["xM"]) != 0 for r in (falling, rising)):
        raise ValueError("Closed fields no longer saturate on the late regression pair")
    emitted = [float(r["emitted_per_H"]) for r in (falling, rising)]
    delta = float(rising["finite_xV"]) - float(falling["finite_xV"])
    if (
        falling["source_sha256"] == rising["source_sha256"]
        or not min(emitted) >= 1
        or not abs(emitted[1] - emitted[0]) < 1e-6
        or not delta > 0.03
    ):
        raise ValueError("Late matched-source regression failed")

    return {
        "coevals": len(rows),
        "seeds": list(SEEDS),
        "redshifts": len(redshifts()),
        "max_archived_finite_relative_ledger": finite_ledger,
        "matched_closed_field_collision": {
            "seed": seed,
            "z": z,
            "capacity_sha256": falling["capacity_sha256"],
            "closed_xHI_volume_both": 0.0,
            "emitted_per_H_falling_rising": emitted,
            "finite_xHI_volume_falling": float(falling["finite_xV"]),
            "finite_xHI_volume_rising": float(rising["finite_xV"]),
            "finite_rising_minus_falling_percentage_points": 100 * delta,
        },
    }


def check_benchmark(benchmark):
    """Check the individual shell-error maxima, core counts and frozen model identities."""
    repo = HERE.parents[2]
    checkpoint = hashlib.sha256((repo / MODEL_PATH).read_bytes()).hexdigest()
    if benchmark["checkpoint"] != checkpoint or checkpoint != MODEL_SHA256:
        raise ValueError("Frozen learned-opacity checkpoint mismatch")
    reference = benchmark["finite_reference"]
    for name in ("packed_reference.cpp", "transport_kernel.cpp"):
        kernel = repo / "research" / "pc_analytic" / name
        if (
            hashlib.sha256(kernel.read_bytes()).hexdigest()
            != reference["kernel_files_sha256"][name]
        ):
            raise ValueError(f"Frozen finite reference mismatch in {name}")
    fields = benchmark["fields"]
    keys = {(r["seed"], r["arm"], r["alpha_esc"]) for r in fields}
    if (
        benchmark["grid"] != 128
        or keys != set(product(SEEDS, ARMS, (-0.5, 0.5)))
        or len(fields) != len(keys)
    ):
        raise ValueError("Incomplete frozen N128 benchmark matrix")
    for r in fields:
        if (
            r["z"] != 7.5
            or r["primary_defined"] != 31
            or r["core_fp"] != 0
            or r["core_fn"] != 0
            or not 0 <= r["max_primary_fractional_power_error"] <= 0.01
            or not 0 <= r["max_primary_normalized_fractional_power_error"] <= 0.01
        ):
            raise ValueError(
                f"Frozen field benchmark failed at {r['seed']}, {r['arm']}, {r['alpha_esc']}"
            )
    return {
        "coevals": len(fields),
        "redshift": 7.5,
        "primary_shells_per_coeval": 31,
        "checkpoint_sha256": checkpoint,
    }


# Prospective seeds fit in a signed 32-bit integer. The existing slope campaign
# was used in model development and is reserved for regression comparisons.
SPLITS = {
    "train": (1295033862, 1672169639, 1746889418, 2068664566),
    "validation": (416931095, 1835530573),
    "blind": (64952193, 38102271),
    "regression": SEEDS,
}
METRICS = {
    "xHI_strong_neutral_strictly_above": 0.9,
    "minimum_strong_neutral_precision": 0.95,
    "minimum_strong_neutral_recall": 0.95,
    "max_raw_and_mean_normalized_power_error_each_defined_primary_shell": 0.01,
    "power_field": "(1 + delta) * xHI",
    "paired_slope_arms": ["original", "matched"],
    "max_absolute_paired_volume_contrast_error": 0.01,
    "min_teacher_volume_contrast_for_same_sign_and_resolved_prediction": 0.01,
    "relative_finite_photon_ledger_tolerance": 1e-9,
    "continuity_diagnostic": "max cell change and mass-weighted L1 under nested yield perturbations",
    "timing": "end-to-end inference wall time and threads on the same inputs as explicit transport",
}


def check_split_manifest(path):
    """Validate sample assignments using the unsliced parent IC density hash across all derivatives."""
    seed_split = {seed: split for split, seeds in SPLITS.items() for seed in seeds}
    report = {
        "planned_seed_groups": SPLITS,
        "metrics": METRICS,
        "manifest_supplied": path is not None,
    }
    if path is None:
        return report

    native = json.loads(
        (VERIFICATION / "continuous_history_native_N128.json").read_text()
    )
    hash_seed = {r["IC_sha256"]: r["seed"] for r in native["provenance"]}
    seed_hash = {}
    observed = set()
    samples = 0
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        if not {"seed", "split", "ic_sha256"} <= columns:
            raise ValueError("Sample manifest requires seed, split, ic_sha256")
        assess_coevals = {"z", "case"} <= columns
        if bool(columns & {"z", "case"}) != assess_coevals:
            raise ValueError("Supply z and case together to measure coeval coverage")
        for row in reader:
            samples += 1
            seed = int(row["seed"])
            if seed not in seed_split or seed_split[seed] != row["split"]:
                raise ValueError(
                    f"Unexpected split assignment for seed {seed} on line {reader.line_num}"
                )
            digest = str(row["ic_sha256"]).lower()
            if re.fullmatch("[0-9a-f]{64}", digest) is None:
                raise ValueError(f"Invalid parent IC hash on line {reader.line_num}")
            if hash_seed.setdefault(digest, seed) != seed:
                raise ValueError(
                    f"Identical parent IC registered under multiple seeds on line {reader.line_num}"
                )
            if seed_hash.setdefault(seed, digest) != digest:
                raise ValueError(f"Inconsistent parent IC hash for seed {seed}")
            if assess_coevals:
                z, case = float(row["z"]), row["case"]
                if z not in redshifts() or case not in CASES:
                    raise ValueError(
                        f"Unknown redshift or case on line {reader.line_num}"
                    )
                observed.add((seed, z, case))
    if samples == 0:
        raise ValueError("Sample manifest contains no samples")
    report["supplied_sample_rows"] = samples
    report["missing_planned_seeds"] = sorted(seed_split.keys() - seed_hash.keys())
    report["coeval_coverage_assessed"] = assess_coevals
    if assess_coevals:
        report["coeval_coverage_by_split"] = {
            split: {
                "present": sum(seed in seeds for seed, _, _ in observed),
                "planned": len(seeds) * len(redshifts()) * len(CASES),
            }
            for split, seeds in SPLITS.items()
        }
    return report


def audit(manifest=None):
    """Verify the committed regressions and an optional prospective sample manifest."""
    with gzip.open(
        VERIFICATION / "continuous_history_native_N128.csv.gz", "rt", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    archive = HERE.parent / "budget_match" / "results_l256" / "budget_audit.csv"
    with archive.open(newline="") as stream:
        budgets = list(csv.DictReader(stream))
    frozen = json.loads((VERIFICATION / "finite_canonical_N128.json").read_text())
    return {
        "history": check_history(rows, budgets),
        "frozen_opacity_benchmark": check_benchmark(frozen),
        "prospective_split": check_split_manifest(manifest),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        metavar="SAMPLES.csv",
        help="Validate seed,split,ic_sha256 for every tile/coeval; optional z,case for coverage. "
        "Hash the complete parent initial density on its native grid before slicing.",
    )
    json.dump(
        audit(parser.parse_args().manifest), sys.stdout, indent=2, allow_nan=False
    )
    sys.stdout.write("\n")
