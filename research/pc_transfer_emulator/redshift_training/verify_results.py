"""Verify Gadi's redshift-training reports against the published benchmark."""
import argparse
import csv
from decimal import Decimal, InvalidOperation
import gzip
import hashlib
import json
from pathlib import Path


ARCHIVE = Path(__file__).with_name("results_64seeds")
SUMMARY_FIELDS = ("complete", "evaluation_seeds", "redshifts", "train_seed", "interactions_per_arm",
                  "model_sha256", "implementation_sha256", "statistics", "independent_seeds_statistics")


def read_table(path, indices):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not set(indices).issubset(header):
            raise ValueError(f"Invalid CSV header in {path}")
        records = {}
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Invalid CSV width in {path} on line {reader.line_num}")
            key = tuple(Decimal(row[k]) for k in indices)
            if key in records or not all(value.is_finite() for value in key):
                raise ValueError(f"Invalid or duplicate key {key} in {path}")
            records[key] = row
    return set(header), records


def same_value(a, b):
    if a == b:
        return True
    try:
        return Decimal(a) == Decimal(b)
    except InvalidOperation:
        return False


def compare_table(reference_path, run_path, indices):
    ref_header, ref_rows = read_table(reference_path, indices)
    header, rows = read_table(run_path, indices)
    if header != ref_header or rows.keys() != ref_rows.keys():
        raise ValueError(f"CSV columns or snapshot IDs differ in {run_path}")
    for key, ref in ref_rows.items():
        for column in header:
            if not same_value(ref[column], rows[key][column]):
                raise ValueError(f"{run_path.name} differs at {key}, {column}: "
                                 f"expected {ref[column]!r}, found {rows[key][column]!r}")
    return rows


def verify(reports):
    expected = json.loads((ARCHIVE / "summary.json").read_text())
    summary = json.loads((reports / "summary.json").read_text())
    for key in SUMMARY_FIELDS:
        if key not in summary or summary[key] != expected[key]:
            raise ValueError(f"summary.json disagrees with the benchmark at {key}")
    rows = compare_table(ARCHIVE / "per_epoch.csv.gz", reports / "per_epoch.csv", ("seed", "z"))
    compare_table(ARCHIVE / "per_seed.csv", reports / "per_seed.csv", ("seed",))
    compare_table(ARCHIVE / "per_redshift.csv", reports / "per_redshift.csv", ("z",))
    if len(rows) != summary["statistics"]["snapshot_pairs"]:
        raise ValueError("Snapshot count differs between per_epoch.csv and summary.json")
    fits = reports.parent / "fits"
    for arm, digest in summary["model_sha256"].items():
        if fits.is_dir():
            path = fits / arm / "model.json"
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Fitted model digest differs for {path}")
        passed = sum(row[arm + "_status"] == "passed" for row in rows.values())
        if passed != summary["statistics"][arm + "_strict_pass_epochs"]:
            raise ValueError(f"Strict pass count differs between table and summary for {arm}")
        print(f"{arm}: {passed}/{len(rows)} snapshots passed the strict criteria")
    print(f"Verified {len(rows)} paired snapshots across "
          f"{len(summary['evaluation_seeds'])} seeds and {len(summary['redshifts'])} redshifts.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reports", required=True, type=Path, help="Original Gadi reports directory")
    args = cli.parse_args()
    try:
        verify(args.reports)
    except (OSError, ValueError, KeyError, InvalidOperation) as exc:
        cli.exit(1, f"Verification failed: {exc}\n")


if __name__ == "__main__":
    main()
