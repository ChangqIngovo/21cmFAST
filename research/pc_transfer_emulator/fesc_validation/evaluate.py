"""Compare a frozen opacity fit with the finite PC teacher on a changed native source field."""
import argparse
import fcntl
import json
import math
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.causal_opaque import series
from research.pc_transfer_emulator.gadi_campaign import report as validation
from research.pc_transfer_emulator.gadi_campaign.protocol import redshifts
from research.pc_transfer_emulator.native_replay.replay import fingerprint
from research.pc_transfer_emulator.redshift_training.evaluate import score_pair
from research.pc_transfer_emulator.validated.run import write
from .native import read_native_timing
from .protocol import MODEL_SHA256, SCENARIOS, SEEDS


def measured_times(rows, native_seconds):
    """Add the common native history once to each model's measured solver time."""
    solver_times = {key: math.fsum(row[key] for row in rows)
                    for key in ("teacher_forward_seconds", "model_forward_seconds")}
    if any(not math.isfinite(t) or t <= 0 for t in (native_seconds, *solver_times.values())):
        raise ValueError("Expected positive finite measured timings")
    return dict(native_seconds=native_seconds, **solver_times,
                teacher_total_seconds=native_seconds + solver_times["teacher_forward_seconds"],
                model_total_seconds=native_seconds + solver_times["model_forward_seconds"])


def validate_row(row, seed, z, identity, receipt):
    if any(row.get(k) != v for k, v in identity.items()):
        raise ValueError(f"Stale scenario, native IC, or implementation for seed={seed} z={z:g}")
    if (row.get("array_sha256") != receipt["array_sha256"]
            or row.get("input_sha256", {}).get("native") != receipt["archive_sha256"]):
        raise ValueError(f"Native input mismatch for seed={seed} z={z:g}")
    if any(not math.isfinite(row[k]) or not 0 <= row[k] <= 1
           for k in ("native_xHI_volume", "teacher_xHI_volume", "model_xHI_volume")):
        raise ValueError("Invalid volume-averaged neutral fraction")
    if not math.isfinite(row["mean_source"]) or row["mean_source"] < 0:
        raise ValueError("Invalid photon source mean")
    if any(not math.isfinite(row[k]) or row[k] <= 0
           for k in ("teacher_forward_seconds", "model_forward_seconds")):
        raise ValueError("Invalid coeval forward timing")
    return validation._score_row(row, seed, z, model_sha256=MODEL_SHA256)


def evaluate(native, model, output, scenario, seed, threads):
    if seed not in SEEDS or scenario not in SCENARIOS or not 1 <= threads <= 32:
        raise ValueError("Expected a prespecified scenario, evaluation seed and 1–32 threads")
    if series.digest(model) != MODEL_SHA256:
        raise ValueError("Model bytes differ from the pinned late redshift fit")
    config = json.loads(model.read_text())
    if config["train_seed"] == seed:
        raise ValueError("The evaluation seed was used for fitting")
    timing = read_native_timing(native, seed, **SCENARIOS[scenario])
    record = json.loads((native / "native_run.json").read_text())
    identity = dict(scenario=scenario, astro_params=timing["astro_params"],
                    initial_density_sha256=record["initial_density_sha256"],
                    implementation_sha256=series.implementation_hash(), threads=threads)
    output.mkdir(exist_ok=True, parents=True)
    epochs = redshifts()
    rows = []
    with (output / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for z in epochs:
            path = native / f"z{z:g}.npz"
            receipt = json.loads(path.with_suffix(".json").read_text())
            if (receipt["identity"] != record["identity"] or receipt["z"] != z
                    or receipt["initial_density_sha256"] != identity["initial_density_sha256"]
                    or series.digest(path) != receipt["archive_sha256"]):
                raise ValueError(f"Inconsistent native snapshot at {path}")
            result = output / f"z{z:g}.json"
            if result.exists():
                row = json.loads(result.read_text())
                validate_row(row, seed, z, identity, receipt)
            else:
                with np.load(path, allow_pickle=False) as data:
                    fields = {k: data[k] for k in ("x", "s", "c")}
                if (any(a.shape != (128,)*3 for a in fields.values())
                        or fingerprint(fields) != receipt["array_sha256"]):
                    raise ValueError(f"Invalid native arrays at {path}")
                row = score_pair(seed, z, fields, {"late": config}, {"late": MODEL_SHA256},
                                 receipt["archive_sha256"], threads, include_field_means=True)["late"]
                row.update(**identity, array_sha256=receipt["array_sha256"])
                validate_row(row, seed, z, identity, receipt)
                write(result, row)
                print(f"{scenario} seed={seed} z={z:g} strict_pass={row['strict_pass']}", flush=True)
            rows.append(row)
        complete = dict(**identity, seed=seed, redshifts=list(epochs), model_sha256=MODEL_SHA256,
                        **measured_times(rows, timing["native_seconds"]))
        write(output / "complete.json", complete)
        return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=32)
    evaluate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
