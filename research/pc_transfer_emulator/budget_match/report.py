"""Report paired native ES and PC histories after coeval photon-yield calibration."""
import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from research.pc_transfer_emulator.budget_match.native import BUDGET_RTOL, SHAPE_RTOL
from research.pc_transfer_emulator.budget_match.score import _checksum
from research.pc_transfer_emulator.budget_match.spectra import METHODS, SLOPES, match_histories
from research.pc_transfer_emulator.fesc_validation.protocol import SEEDS, redshifts

ARMS = ("original", "matched")


def read_epochs(root, seeds, epochs):
    records = {}
    implementation = set()
    for seed in seeds:
        initial = set()
        for z in epochs:
            path = root / "scores" / f"seed{seed}" / f"z{z:g}.json"
            row = json.loads(path.read_text())
            if row.pop("score_sha256", None) != _checksum(row):
                raise ValueError(f"Score checksum mismatch at {path}")
            cases = {"original_flat"} | {f"{a}_{s}" for a in ARMS for s in SLOPES}
            if set(row["cases"]) != cases or (row["seed"], row["z"]) != (seed, z):
                raise ValueError(f"Unexpected epoch in {path}")
            implementation.add((row["implementation_sha256"], row["shell_implementation_sha256"]))
            initial.add(row["initial_density_sha256"])
            records[seed, z] = row
        if len(initial) != 1:
            raise ValueError(f"Inconsistent initial conditions for {seed}")
    if len(implementation) != 1:
        raise ValueError("Scores are from different solver implementations")
    if len({r["initial_density_sha256"] for r in records.values()}) != len(seeds):
        raise ValueError("The supplied seeds do not have distinct initial conditions")
    return records


def compare_case_pair(record, arm):
    cases = record["cases"]
    falling, rising = [cases[f"{arm}_{slope}"] for slope in SLOPES]
    result = dict(seed=record["seed"], z=record["z"], arm=arm,
                  fid_flat_budget=cases["original_flat"]["mean_source"],
                  falling_budget=falling["mean_source"], rising_budget=rising["mean_source"])
    for method in METHODS:
        for weight in ("volume", "mass"):
            name = f"{method.lower()}_xHI_{weight}"
            result[f"delta_{name}"] = rising[name] - falling[name]
    result["opposite_volume_ordering"] = result["delta_es_xHI_volume"] * result["delta_pc_xHI_volume"] < 0
    return result


def check_match(case, reference, original):
    m = case["match"]
    target = reference["mean_source"]
    relative = abs(case["mean_source"] - target) / target if target else float(case["mean_source"] != 0)
    if (not math.isfinite(target) or target < 0 or not 0 <= relative <= BUDGET_RTOL
            or not 0 <= m["source_shape_relative_l1"] <= SHAPE_RTOL
            or m["original_archive_sha256"] != original["native_sha256"]
            or m["target_archive_sha256"] != reference["native_sha256"]
            or m["archive_sha256"] != case["native_sha256"]):
        raise ValueError("Budget, source pattern or input archive identity differs from the control")
    return relative, m["source_shape_relative_l1"]


def _write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(root, seeds=SEEDS, epochs=None):
    epochs = redshifts() if epochs is None else epochs
    records = read_epochs(root, seeds, epochs)
    ranking, auditing, matched_power = [], [], []
    budget_errors, shape_errors = [], []
    ledger_errors = []
    for row in records.values():
        cases = row["cases"]
        for case_name, case in cases.items():
            entry = {k: v for k, v in case.items() if k not in ("match", "spectra")
                     and not isinstance(v, (list, dict))}
            entry.update(case=case_name, seed=row["seed"], z=row["z"])
            ledger_errors.append(abs(case["pc_relative_ledger"]))
            entry.update(budget_relative_error=None, source_shape_relative_l1=None, yield_factor=None)
            if case_name.startswith("matched_"):
                orig = cases[case_name.replace("matched_", "original_", 1)]
                budget_error, shape_error = check_match(case, cases["original_flat"], orig)
                entry.update(budget_relative_error=budget_error, source_shape_relative_l1=shape_error,
                             yield_factor=case["match"]["yield_factor"])
                budget_errors.append(budget_error)
                shape_errors.append(shape_error)
            auditing.append(entry)
        for arm in ARMS:
            ranking.append(compare_case_pair(row, arm))
    for seed in seeds:
        for arm in ARMS:
            histories = {(s, m): [(z, records[seed, z]["cases"][f"{arm}_{s}"]["spectra"][m])
                                    for z in epochs] for s in SLOPES for m in METHODS}
            for row in match_histories(histories):
                matched_power.append(dict(seed=seed, arm=arm, **row))

    # Summarize the 5% effect size per seed without treating Fourier shells as independent trials.
    groups = defaultdict(list)
    for r in matched_power:
        if r["primary_shell"]:
            groups[r["arm"], r["seed"], r["target_xhi"]].append(r)
    primary = []
    for (arm, seed, target), shells in groups.items():
        for ratio in ("falling_PC_over_ES", "rising_PC_over_ES", "ES_rising_over_falling", "PC_rising_over_falling"):
            values = [r[ratio] for r in shells if r[ratio] is not None]
            primary.append(dict(arm=arm, seed=seed, target_xhi=target, ratio=ratio,
                                shells=len(shells), defined=len(values),
                                below_0_95=sum(v < .95 for v in values), above_1_05=sum(v > 1.05 for v in values),
                                minimum=min(values, default=None), maximum=max(values, default=None)))
    focus = [r for r in ranking if r["z"] == 7.5]
    by_z = defaultdict(list)
    for r in ranking:
        by_z[r["z"], r["arm"]].append(r)
    by_redshift = []
    for (z, arm), rows in sorted(by_z.items(), key=lambda key: (-key[0][0], key[0][1])):
        by_redshift.append(dict(z=z, arm=arm, seeds=len(rows),
                                **{f"mean_{k}": mean(r[k] for r in rows) for k in rows[0]
                                   if k.startswith("delta_")},
                                opposite_volume_ordering_seeds=sum(r["opposite_volume_ordering"] for r in rows)))

    # Count crossings once per seed, target, arm and method (not once per Fourier shell).
    crossings = Counter()
    visited = set()
    for row in matched_power:
        key = (row["seed"], row["arm"], row["target_xhi"])
        if key not in visited:
            visited.add(key)
            crossings.update(row[f"{s}_{m}_status"] for s in SLOPES for m in METHODS)
    summary = dict(complete=True, commit=root.name, implementation_sha256=next(iter(records.values()))["implementation_sha256"],
                   seeds=list(seeds), redshifts=list(epochs), paired_epochs=len(records),
                   matched_native_coevals=len(budget_errors),
                   max_relative_budget_error=max(budget_errors), max_relative_source_L1_error=max(shape_errors),
                   max_abs_pc_relative_ledger=max(ledger_errors), power_crossings=dict(crossings),
                   z7_5_per_seed=focus, z7_5_means=[r for r in by_redshift if r["z"] == 7.5])
    dest = root / "reports"
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as d:
        stage = Path(d)
        for name, rows in (("per_epoch.csv", ranking), ("by_redshift.csv", by_redshift),
                           ("budget_audit.csv", auditing), ("matched_power.csv", matched_power), ("primary_power.csv", primary)):
            _write_csv(stage / name, rows)
        (stage / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
        for path in sorted(stage.glob("*.csv")):
            os.replace(path, dest / path.name)
        os.replace(stage / "summary.json", dest / "summary.json")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(json.dumps(report(parser.parse_args().root.resolve()), indent=2))
