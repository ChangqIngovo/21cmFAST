"""Re-evaluate the low-k power requirement from a paired correction campaign's rows.csv."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

POWER_TOL = 0.05
REQUIRED_SHELLS = 8


def _within_limit(max_error):
    if max_error is None or max_error == "":
        return False
    value = float(max_error)
    return math.isfinite(value) and 0. <= value <= POWER_TOL


def five_percent(row):
    """Return raw and mass-normalized gate decisions; zero teacher power at saturation is N/A."""
    teacher = float(row["teacher_mass"])
    predicted = float(row["predicted_mass"])
    if not (0. <= teacher <= 1. and 0. <= predicted <= 1.):
        raise ValueError("Invalid neutral mass fraction")
    if teacher == 0.:
        return None, None
    complete = (int(row["low_k_defined"]) == REQUIRED_SHELLS and int(row["low_k_undefined"]) == 0)
    if predicted == 0. or not complete:
        return False, False
    raw = _within_limit(row["worst_low_k_fractional_error"])
    normalized = (int(row["normalized_low_k_defined"]) == REQUIRED_SHELLS
                  and _within_limit(row["worst_normalized_low_k_fractional_error"]))
    return raw, normalized


def assess_rows(rows):
    """Aggregate paired per-snapshot shell maxima; keep undefined endpoints out of the denominator."""
    methods = {}
    teacher_masses = {}
    for row in rows:
        name, seed, z = row["method"], int(row["seed"]), float(row["z"])
        if not name or not math.isfinite(z) or z < 0.:
            raise ValueError("Invalid method or redshift")
        epochs = methods.setdefault(name, {})
        key = seed, z
        if key in epochs:
            raise ValueError(f"Duplicate {name} row for seed {seed} at z={z}")
        teacher = float(row["teacher_mass"])
        if teacher_masses.setdefault(key, teacher) != teacher:
            raise ValueError(f"Unpaired reference at seed {seed}, z={z}")
        epochs[key] = five_percent(row)
    if not methods or any(epochs.keys() != teacher_masses.keys() for epochs in methods.values()):
        raise ValueError("Incomplete paired method coverage")

    counts = ("eligible", "raw_passed", "normalized_passed", "both_passed", "excluded_zero_teacher")
    output = {}
    for name, epochs in methods.items():
        seeds = {}
        for (seed, z), (raw, normalized) in sorted(epochs.items(), reverse=True):
            if seed not in seeds:
                seeds[seed] = dict.fromkeys(counts, 0)
                seeds[seed].update(failed_raw_z=[], failed_normalized_z=[], zero_teacher_z=[])
            s = seeds[seed]
            if raw is None:
                s["excluded_zero_teacher"] += 1
                s["zero_teacher_z"].append(z)
                continue
            s["eligible"] += 1
            s["raw_passed"] += raw
            s["normalized_passed"] += normalized
            s["both_passed"] += raw and normalized
            if not raw:
                s["failed_raw_z"].append(z)
            if not normalized:
                s["failed_normalized_z"].append(z)
        output[name] = {k: sum(s[k] for s in seeds.values()) for k in counts}
        output[name]["seeds"] = seeds
    return dict(power_tolerance=POWER_TOL, required_shells=REQUIRED_SHELLS, methods=output)


def rescore(directory):
    directory = Path(directory)
    rows_bytes = (directory / "rows.csv").read_bytes()
    digest = hashlib.sha256(rows_bytes).hexdigest()
    manifest = directory / "outputs.json"
    summary_file = directory / "summary.json"
    summary_bytes = summary_file.read_bytes() if summary_file.exists() else None
    if manifest.exists():
        expected = json.loads(manifest.read_bytes())["outputs"]
        if (digest != expected["rows.csv"] or summary_bytes is None
                or hashlib.sha256(summary_bytes).hexdigest() != expected["summary.json"]):
            raise ValueError("Campaign rows or summary differ from the recorded checksum")
    rows = list(csv.DictReader(io.StringIO(rows_bytes.decode("utf-8"))))
    report = assess_rows(rows)
    if summary_bytes is not None:
        summary = json.loads(summary_bytes)
        expected = {(int(s), float(z)) for s, zs in summary["evaluation_epochs"].items() for z in zs}
        observed = {(int(row["seed"]), float(row["z"])) for row in rows}
        if (summary.get("complete") is not True or set(summary["methods"]) != set(report["methods"])
                or observed != expected):
            raise ValueError("Campaign rows differ from the completed method or redshift coverage")
    report.update(rows_sha256=digest, snapshots_by_method_checked_against_summary=summary_bytes is not None)
    out = directory / "power_5pct.json"
    with NamedTemporaryFile(mode="w", dir=directory, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", type=Path, help="Directory containing the completed correction rows.csv")
    args = cli.parse_args()
    print(rescore(args.reports))
