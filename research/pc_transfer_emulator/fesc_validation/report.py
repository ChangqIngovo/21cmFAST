"""Summarize frozen-weight validation with paired changes of native escape fraction."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from research.pc_transfer_emulator.gadi_campaign import report as checks
from .evaluate import measured_times
from .native import escape_parameters
from .protocol import FIDUCIAL, MODEL_SHA256, SCENARIOS, SEEDS, redshifts


def read_run(evaluation, scenario, seed, epochs):
    folder = evaluation / scenario / f"seed{seed}"
    receipt = checks._read(folder / "complete.json")
    params = escape_parameters(**SCENARIOS[scenario])
    if (receipt["seed"] != seed or receipt["scenario"] != scenario or receipt["astro_params"] != params
            or receipt["model_sha256"] != MODEL_SHA256 or receipt["redshifts"] != list(epochs)
            or receipt["threads"] != 32 or not checks._sha(receipt["initial_density_sha256"])
            or not checks._sha(receipt["implementation_sha256"])):
        raise ValueError(f"Incompatible evaluation receipt at {folder}")
    if {p.name for p in folder.glob("z*.json")} != {f"z{z:g}.json" for z in epochs}:
        raise ValueError(f"Unexpected or missing coeval files at {folder}")
    rows = []
    for z in epochs:
        raw = checks._read(folder / f"z{z:g}.json")
        scored = checks._score_row(raw, seed, z, model_sha256=MODEL_SHA256)
        for key in ("astro_params", "scenario", "initial_density_sha256", "implementation_sha256", "threads"):
            if raw[key] != receipt[key]:
                raise ValueError(f"Mismatch in {key} for {folder} at z={z:g}")
        fingerprints = raw["array_sha256"]
        if not all(checks._sha(fingerprints[k]) for k in ("x", "s", "c")):
            raise ValueError(f"Incomplete field fingerprints for {folder} at z={z:g}")
        volume = {k: raw[k] for k in ("native_xHI_volume", "teacher_xHI_volume", "model_xHI_volume")}
        if (not all(checks._finite(v) and 0 <= v <= 1 for v in volume.values())
                or not checks._finite(raw["mean_source"]) or raw["mean_source"] < 0):
            raise ValueError(f"Invalid field means for {folder} at z={z:g}")
        rows.append(dict(scenario=scenario, seed=seed, z=z, **SCENARIOS[scenario], **scored, **volume,
                         mean_source=raw["mean_source"], source_sha256=fingerprints["s"],
                         capacity_sha256=fingerprints["c"], both_power_pass=raw["both_power_pass"]))
    times = measured_times(rows, receipt["native_seconds"])
    if any(not math.isclose(v, receipt[k], rel_tol=1e-12) for k, v in times.items()):
        raise ValueError(f"Timing totals disagree at {folder}")
    return rows, dict(scenario=scenario, seed=seed, **times,
                      initial_density_sha256=receipt["initial_density_sha256"],
                      implementation_sha256=receipt["implementation_sha256"])


def check_pairing(rows, runs, seeds, epochs):
    if len({r["implementation_sha256"] for r in runs}) != 1:
        raise ValueError("Multiple solver implementations in campaign")
    by_pair = {(r["scenario"], r["seed"], r["z"]): r for r in rows}
    for seed in seeds:
        if len({r["initial_density_sha256"] for r in runs if r["seed"] == seed}) != 1:
            raise ValueError(f"Initial conditions differ across scenarios for seed {seed}")
        histories = set()
        for scenario in SCENARIOS:
            fingerprints = []
            for z in epochs:
                row = by_pair[scenario, seed, z]
                fid = by_pair[FIDUCIAL, seed, z]
                if row["capacity_sha256"] != fid["capacity_sha256"]:
                    raise ValueError(f"Absorber densities differ at {scenario}, seed {seed}, z={z:g}")
                fingerprints.append(row["source_sha256"])
                for field in ("teacher_xHI_volume", "model_xHI_volume", "native_xHI_volume", "mean_source"):
                    row[field + "_minus_fiducial"] = row[field] - fid[field]
            signature = tuple(fingerprints)
            if signature in histories:
                raise ValueError(f"Duplicate native source history at {scenario}, seed {seed}")
            histories.add(signature)


def summarize(rows, runs):
    signal = [r for r in rows if r["teacher_mass"] > 0]
    cores = [r for r in rows if r["core_teacher"]]
    totals = {k: math.fsum(r[k] for r in runs) for k in
              ("native_seconds", "teacher_forward_seconds", "model_forward_seconds",
               "teacher_total_seconds", "model_total_seconds")}
    return dict(snapshots=len(rows), strict_pass=sum(r["status"] == "passed" for r in rows),
                mean_MAE=fmean(r["MAE"] for r in rows), max_MAE=max(r["MAE"] for r in rows),
                core_fp=sum(r["core_fp"] for r in rows), core_fn=sum(r["core_fn"] for r in rows),
                teacher_core_epochs=len(cores), core_95_pass=sum(
                    100*r["core_tp"] >= 95*max(r["core_teacher"], r["core_predicted"]) for r in cores),
                signal_epochs=len(signal), both_power_pass_5pct=sum(bool(r["both_power_pass"]) for r in signal),
                max_relative_ledger=max(r["relative_ledger"] for r in rows),
                false_saturations=sum(r["false_saturation"] for r in rows),
                missed_saturations=sum(r["missed_saturation"] for r in rows),
                solver_speedup=totals["teacher_forward_seconds"]/totals["model_forward_seconds"],
                native_plus_solver_speedup=totals["teacher_total_seconds"]/totals["model_total_seconds"],
                **totals)


def report(evaluation, output):
    epochs = redshifts()
    rows, runs = [], []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            subset, run = read_run(evaluation, scenario, seed, epochs)
            rows.extend(subset)
            runs.append(run)
    check_pairing(rows, runs, SEEDS, epochs)
    by_scenario = {s: summarize([r for r in rows if r["scenario"] == s],
                                [r for r in runs if r["scenario"] == s]) for s in SCENARIOS}
    summary = dict(complete=True, model_sha256=MODEL_SHA256, seeds=list(SEEDS), redshifts=list(epochs),
                   settings=SCENARIOS, statistics=summarize(rows, runs), by_scenario=by_scenario,
                   failed=[{k: r[k] for k in ("scenario", "seed", "z", "reason")}
                           for r in rows if r["status"] != "passed"])
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        for name, table in (("per_epoch.csv", rows), ("timings.csv", runs),
                            ("per_scenario.csv", [dict(scenario=s, **v) for s,v in by_scenario.items()])):
            checks._csv(stage/name, tuple(table[0]), table)
            os.replace(stage/name, output/name)
        (stage/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        os.replace(stage/"summary.json", output/"summary.json")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = report(args.evaluation, args.output)
    stats = result["statistics"]
    print(f"{stats['strict_pass']} / {stats['snapshots']} snapshots pass. Reports at {args.output}")
