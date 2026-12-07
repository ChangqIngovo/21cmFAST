"""Score two frozen opacity fits against one independent PC field per coeval."""
import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from research.pc_analytic import packed_reference
from research.pc_analytic_emulator.late_validation import LEDGER_TOL
from research.pc_transfer_emulator.causal_opaque import series
from research.pc_transfer_emulator.gadi_campaign import protocol
from research.pc_transfer_emulator.gadi_campaign.report import _score_row
from research.pc_transfer_emulator.native_replay.replay import TEMPLATE_SHA, fingerprint
from research.pc_transfer_emulator.validated.run import write


def native_run(folder, seed):
    record = json.loads((folder / "native_run.json").read_text())
    identity = record["identity"]
    geometry = {"dimension": 128, "highres_dimension": 384, "box_len": 256, "threads": 1}
    if (identity["seed"] != seed or identity["geometry"] != geometry
            or identity["native_template_sha256"] != TEMPLATE_SHA):
        raise ValueError(f"Unexpected native run for seed {seed} at {folder}")
    return record


def score_pair(seed, z, fields, models, hashes, native_sha, threads, *, include_field_means=False):
    x, s, c = (fields[k] for k in ("x", "s", "c"))
    start = perf_counter()
    truth, teacher_audit = packed_reference.solve(s, c, box_len=256., redshift=z, threads=threads)
    teacher_seconds = perf_counter() - start
    rows = {}
    for arm, model in models.items():
        model_audit = {}
        start = perf_counter()
        pred, reserve = series.predict_fields(model, protocol.METHOD, s, c, z, box=256.,
                                               threads=threads, audit=model_audit)
        seconds = perf_counter() - start
        row = series.score_field(seed, z, 256., x, s, c, truth, pred, reserve)
        if include_field_means:
            row.update(native_xHI_volume=float(np.mean(x, dtype=np.float64)),
                       teacher_xHI_volume=float(np.mean(truth, dtype=np.float64)),
                       model_xHI_volume=float(np.mean(pred, dtype=np.float64)),
                       mean_source=float(np.mean(s, dtype=np.float64)))
        row.update(seed=seed, z=z, model=protocol.METHOD, configuration=hashes[arm],
                   input_sha256={"native": native_sha, "reference": None},
                   model_preprojection_signed_ledger=model_audit["signed_raw_ledger"],
                   model_transport_audit=model_audit, model_forward_seconds=seconds,
                   teacher_relative_ledger=teacher_audit["relative_photon_residual"],
                   teacher_transport_audit=teacher_audit, teacher_forward_seconds=teacher_seconds)
        for key in ("teacher_relative_ledger", "model_preprojection_signed_ledger"):
            if abs(row[key]) > LEDGER_TOL:
                row["strict_failures"].append(key)
                row.update(strict_pass=False, ledger_passed=False)
        rows[arm] = row
    return rows


def validate_pair(pair, seed, z, native_sha, models, implementation):
    if (pair["seed"] != seed or pair["z"] != z or pair["native_sha256"] != native_sha
            or pair["implementation_sha256"] != implementation or set(pair["arms"]) != set(models)):
        raise ValueError(f"Incompatible evaluation row for seed {seed} z={z:g}")
    for arm, model_hash in models.items():
        row = pair["arms"][arm]
        if row["input_sha256"]["native"] != native_sha:
            raise ValueError("Evaluation row uses a different native input")
        _score_row(row, seed, z, model_sha256=model_hash)


def evaluate(native, fits, output, seed, threads):
    if seed not in protocol.seeds() or not 1 <= threads <= 32:
        raise ValueError("Expected a campaign evaluation seed and 1–32 threads")
    record = native_run(native, seed)
    epochs = protocol.redshifts()
    implementation = series.implementation_hash()
    paths = {arm: fits / arm / "model.json" for arm in ("late", "full")}
    hashes = {arm: series.digest(path) for arm, path in paths.items()}
    training = json.loads((fits / "training.json").read_text())
    if training["design"]["train_seed"] == seed:
        raise ValueError(f"Evaluation seed {seed} was used for training")
    if any(hashes[arm] != training["arms"][arm]["model_sha256"] for arm in paths):
        raise ValueError("Fit files do not match the training manifest")
    models = {arm: json.loads(path.read_text()) for arm, path in paths.items()}
    dest = output / f"seed{seed}"
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for z in epochs:
            path = native / f"z{z:g}.npz"
            info = json.loads(path.with_suffix(".json").read_text())
            native_sha = series.digest(path)
            if (info["z"] != z or info["identity"] != record["identity"]
                    or info["initial_density_sha256"] != record["initial_density_sha256"]
                    or info["archive_sha256"] != native_sha):
                raise ValueError(f"Native input disagrees with receipt at {path}")
            result = dest / f"z{z:g}.json"
            if result.exists():
                validate_pair(json.loads(result.read_text()), seed, z, native_sha, hashes, implementation)
                continue
            with np.load(path, allow_pickle=False) as data:
                fields = {k: data[k] for k in ("x", "s", "c")}
            if (any(a.shape != (128,)*3 for a in fields.values())
                    or fingerprint(fields) != info["array_sha256"]):
                raise ValueError(f"Native arrays failed validation at {path}")
            pair = dict(seed=seed, z=z, native_sha256=native_sha, implementation_sha256=implementation,
                        arms=score_pair(seed, z, fields, models, hashes, native_sha, threads))
            validate_pair(pair, seed, z, native_sha, hashes, implementation)
            write(result, pair)
            print(f"Scored both fits for seed {seed} z={z:g}", flush=True)
        write(dest / "complete.json", dict(seed=seed, model_sha256=hashes,
              redshifts=list(epochs), implementation_sha256=implementation))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "fits", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()
    evaluate(**vars(args))


if __name__ == "__main__":
    main()
