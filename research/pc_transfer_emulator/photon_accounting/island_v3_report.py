"""Summarize field, object, spectrum, photon and timing evidence for one locked pilot."""

import argparse
import json
import sys
from pathlib import Path

from . import island_multifidelity_data as data
from . import island_v3_epochs as epochs
from . import island_v3_pilot as pilot


def _cohort(out, split, name, model_hash):
    record = pilot._read(out / f"{split}.json")
    if (
        record["selected"] != name
        or record["coefficients_sha256"] != model_hash
        or record["seeds"] != list(data.SPLITS[split])
    ):
        raise ValueError(f"Inconsistent {split} model or seed split")
    for rows in record["rows"].values():
        if [r["seed"] for r in rows] != record["seeds"]:
            raise ValueError(f"Inconsistent {split} field order")
    new = record["rows"][name]
    old = record["rows"][pilot.BASELINE]
    if any(
        a["source_sha256"] != b["source_sha256"] or a["fine_sha256"] != b["fine_sha256"]
        for a, b in zip(new, old, strict=True)
    ):
        raise ValueError(f"Unmatched benchmark fields in {split}")
    return record


def report(out: Path):
    """Read the two locked 16³ cohorts and the separate controlled 8³ experiment."""
    name, model = pilot.locked(out)
    mh = pilot._checksum(model)
    both = [_cohort(out, split, name, mh) for split in ("blind", "confirm")]
    combined = {
        method: [r for co in both for r in co["rows"][method]]
        for method in (name, pilot.BASELINE)
    }
    performance = pilot.summarize(combined)
    test = pilot._read(out / "controlled_epochs.json")
    expected = {(z, arm) for z, _ in epochs.EPOCHS for arm in epochs.ARMS}
    found = {(r["redshift"], r["arm"]) for r in test["rows"]}
    if (
        test["coefficients_sha256"] != mh
        or test["selected"] != name
        or test["seed"] != epochs.SEED
        or expected != found
        or len(found) != len(test["rows"])
        or [r["z"] for r in test["contrasts"]] != [z for z, _ in epochs.EPOCHS]
    ):
        raise ValueError("Unmatched controlled epochs")
    rows = test["rows"]
    result = {
        "complete": True,
        "selected": name,
        "coefficients_sha256": mh,
        "cohort_seeds": {r["cohort"]: r["seeds"] for r in both},
        "N16": performance,
        "N16_pass_each_cohort": all(
            r["summary"][name]["all_targets_measured_and_passed"] for r in both
        ),
        "N8_controlled": {
            "fields": len(rows),
            "individual_fields_passing": sum(
                r["scientific_pass"] and r["response"]["pass"] for r in rows
            ),
            "paired_contrasts_passing": sum(r["pass"] for r in test["contrasts"]),
            "paired_contrasts_total": len(test["contrasts"]),
            "failed_fields": [
                {
                    "z": r["redshift"],
                    "arm": r["arm"],
                    "gates": [
                        k
                        for k, passed in {
                            **r["gates"],
                            "fluence_response": r["response"]["pass"],
                        }.items()
                        if not passed
                    ],
                }
                for r in rows
                if not r["scientific_pass"] or not r["response"]["pass"]
            ],
            "power_below_binary64_resolution": [
                [r["redshift"], r["arm"]]
                for r in rows
                if r["power"]["reference_within_one_ulp_of_ionized"]
            ],
            "maximum_abs_volume_contrast_error_pp": max(
                abs(r["dense_minus_diffuse_volume_pp"] - r["reference_volume_pp"])
                for r in test["contrasts"]
            ),
            "maximum_abs_mass_contrast_error_pp": max(
                abs(r["dense_minus_diffuse_mass_pp"] - r["reference_mass_pp"])
                for r in test["contrasts"]
            ),
            "max_local_increase": max(
                r["response"]["max_local_increase"] for r in rows
            ),
        },
        "L256_cosmological_validation_included": False,
    }
    result["all_pilot_targets_passed"] = (
        result["N16_pass_each_cohort"]
        and test["scientific_pass"]
        and test["paired_pass"]
    )
    pilot._signed(out / "report.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--output", type=Path, required=True, help="Existing locked study directory"
    )
    sys.stdout.write(json.dumps(report(cli.parse_args().output), indent=2) + "\n")
