"""Compare measured escape-fraction histories at fixed redshift using the exported per_epoch.csv."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

from research.pc_transfer_emulator.fesc_validation.protocol import SCENARIOS, SEEDS, redshifts


FIELDS = ("native_xHI_volume", "teacher_xHI_volume", "teacher_mass")
NORMS = ("low", "fid", "high")
SLOPES = ("falling", "rising")


def read_campaign(path):
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = int(row["seed"]), float(row["z"])
            scenario = row["scenario"]
            group = groups.setdefault(key, {})
            if scenario in group or scenario not in SCENARIOS:
                raise ValueError(f"Duplicate or unknown scenario {scenario} for {key}")
            if any(float(row[k]) != v for k, v in SCENARIOS[scenario].items()):
                raise ValueError(f"Unexpected escape parameters at {key} in {scenario}")
            values = {k: float(row[k]) for k in ("mean_source", *FIELDS)}
            if (not all(map(math.isfinite, values.values())) or values["mean_source"] < 0
                    or any(not 0 <= values[k] <= 1 for k in FIELDS)):
                raise ValueError(f"Invalid budget or neutral fraction at {key} in {scenario}")
            group[scenario] = values
    if (set(groups) != {(s, z) for s in SEEDS for z in redshifts()}
            or any(set(g) != SCENARIOS.keys() for g in groups.values())):
        raise ValueError("Expected one entry for every frozen scenario, seed and redshift")
    return groups


def bracket(group, slope, target):
    entries = [(group[f"{norm}_{slope}"]["mean_source"], norm) for norm in NORMS]
    if not entries[0][0] < entries[1][0] < entries[2][0]:
        raise ValueError(f"Non-increasing mean photon budget for {slope}: {entries}")
    for budget, norm in entries:
        if budget == target:
            return (budget, norm), (budget, norm)
    for lo, hi in zip(entries, entries[1:]):
        if lo[0] < target < hi[0]:
            return lo, hi
    return None


def differences(falling, rising, fields):
    return {k: rising[k] - falling[k] for k in fields}


def compare(group):
    target = group["fid_flat"]["mean_source"]
    direct = {n: differences(group[f"{n}_falling"], group[f"{n}_rising"], ("mean_source", *FIELDS))
              for n in NORMS}
    bounds = {s: bracket(group, s, target) for s in SLOPES}
    row = dict(target_fid_flat=target, raw_rising_minus_falling=direct,
               bounds=bounds, matched_rising_minus_falling={})
    if any(b is None for b in bounds.values()):
        return row
    for name in ("linear_budget", "log_budget"):
        fitted = {}
        for slope, ((a, lo), (b, hi)) in bounds.items():
            left, right = group[f"{lo}_{slope}"], group[f"{hi}_{slope}"]
            if a == b:
                fitted[slope] = left
                continue
            if name == "log_budget" and a == 0:
                break
            w = (target-a)/(b-a) if name == "linear_budget" else math.log(target/a)/math.log(b/a)
            fitted[slope] = {k: left[k] + w*(right[k]-left[k]) for k in FIELDS}
        if len(fitted) == len(SLOPES):
            row["matched_rising_minus_falling"][name] = differences(fitted["falling"], fitted["rising"], FIELDS)
    return row


def analyze(path, focus_z):
    groups = read_campaign(path)
    if focus_z not in redshifts():
        raise ValueError(f"Requested z={focus_z:g} is absent from the frozen redshift grid")
    by_z = {}
    focus = {}
    for z in redshifts():
        paired = {s: compare(groups[s, z]) for s in SEEDS}
        if z == focus_z:
            focus = paired
        reversals = {}
        for norm in NORMS:
            reversals[norm] = [
                s for s, pair in paired.items()
                if (d := pair["raw_rising_minus_falling"][norm])["native_xHI_volume"] * d["teacher_xHI_volume"] < 0
            ]
        matched = {}
        for method in ("linear_budget", "log_budget"):
            valid = [p["matched_rising_minus_falling"][method] for p in paired.values()
                     if method in p["matched_rising_minus_falling"]]
            matched[method] = dict(seeds_covered=len(valid), mean_delta=(
                {k: fmean(r[k] for r in valid) for k in FIELDS} if valid else None))
        by_z[z] = dict(direct_reversal_seeds=reversals, matched=matched)
    return dict(focus_z=focus_z, focus_per_seed=focus, by_redshift=by_z,
                bracketed_seed_redshift_pairs=sum(b["matched"]["linear_budget"]["seeds_covered"]
                                                  for b in by_z.values()),
                total_seed_redshift_pairs=len(groups))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("per_epoch_csv", type=Path)
    parser.add_argument("--z", default=7.5, type=float, help="Redshift for per-seed detail")
    args = parser.parse_args()
    print(json.dumps(analyze(args.per_epoch_csv, args.z), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
