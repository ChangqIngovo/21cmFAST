"""Diagnose global neutral mass and spatial allocation in the frozen 12-seed fit."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

# PBS executes this file by path from a release separate from the frozen fit.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "pc_mass_diagnostic"

REPORTS = ("rows.csv", "shells.csv", "summary.json")
REPLAY_RTOL = 1.e-8
REPLAY_ATOL = 2.e-13


def key(row):
    return int(row["seed"]), float(row.get("redshift", row.get("z")))


def reference_rows(path, expected, role):
    with path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["method"] == "native_neural"]
    indexed = {key(r): r for r in rows}
    if (len(rows) != len(indexed) or set(indexed) != expected or
            any(r["role"] != role or int(r["dimension"]) != 128 or r["input_kind"] != "coeval" for r in rows)):
        raise ValueError(f"Unexpected baseline coverage or role in {path}")
    return indexed


def check_replay(metrics, reference, location):
    """Discrete counts/status are exact. Allow FFT and reduction round-off in floats."""
    for name, value in metrics.items():
        old = reference[name]
        if value is None:
            same = old == ""
        elif isinstance(value, (bool, np.bool_, str)):
            same = str(value) == old
        elif isinstance(value, (int, np.integer)):
            same = int(value) == int(old)
        else:
            same = bool(old) and math.isclose(float(value), float(old), rel_tol=REPLAY_RTOL, abs_tol=REPLAY_ATOL)
        if not same:
            raise ValueError(f"12-seed baseline replay differs at {location}, {name}: measured {value}, archived {old}")


def transitions(teacher, baseline, oracle):
    high, before, after = teacher > .9, baseline > .9, oracle > .9
    return dict(recovered_fn=int(np.count_nonzero(high & ~before & after)),
                new_fn=int(np.count_nonzero(high & before & ~after)),
                persistent_fn=int(np.count_nonzero(high & ~before & ~after)),
                removed_fp=int(np.count_nonzero(~high & before & ~after)),
                new_fp=int(np.count_nonzero(~high & ~before & after)),
                persistent_fp=int(np.count_nonzero(~high & before & after)))


def score_epoch(weights, data, sample, reference, split, fit, paired):
    seed, z = key(sample)
    x, source, capacity, teacher, _, _ = data
    box = fit.gadi.BOX
    exp = fit.experiment
    upper = exp.local_bound(source, capacity, z, box)
    teacher_mass = paired.neutral_mass(teacher, capacity)
    bfield, reserve, ofield, budget = paired.predict_pair(weights, x, source, capacity, z, upper,
                                                         teacher_mass, box_len=box)
    context = dict(split=split, seed=seed, z=z)
    result = dict(**context, teacher_mass=teacher_mass, core_teacher=int(np.count_nonzero(teacher > .9)),
                  **transitions(teacher, bfield, ofield), **budget)
    components = exp._components(teacher)
    shells = []
    for arm, method, field, photons in (("baseline", exp.METHOD, bfield, reserve),
                                       ("oracle", "teacher_mass_projection", ofield, None)):
        metrics = exp._score(method, exp.bounded_field(field, upper), photons, x, source, capacity,
                             teacher, upper, box, teacher_components=components, include_shells=True)
        measured_shells = metrics.pop("spectral_shells")
        if arm == "baseline":
            check_replay(metrics, reference, (seed, z))
        for shell in measured_shells:
            shells.append(dict(**context, arm=arm, acceptance_band=shell["band"] == exp.late_validation.BANDS[0],
                               **shell))
        result.update({f"{arm}_{k}": v for k, v in metrics.items() if k != "method"})
    return result, shells


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root, baseline_root, output):
    code = (root / "code").resolve()
    sys.path.insert(0, str(code))
    from research.pc_analytic_emulator.late_campaign.neural_runtime import sampling_fit as fit
    if fit.CODE_ROOT.resolve() != code:
        raise ValueError(f"Runtime must be imported from the frozen sampling release: {code}")

    from . import paired, summary
    make_summary = summary.make_summary

    folder = root / "fits/n12"
    manifest, train, dev, _ = fit.inputs_for(root, baseline_root, 12)
    _, fit_hash = fit.sealed_file(root, "fit_12", "fits/n12/outputs.json")
    if (fit.archive.read(folder / "inputs.json") != manifest
            or fit.archive.read(folder / "outputs.json") != fit.output_receipt(folder)):
        raise ValueError("The published 12-seed fit or its inputs have changed")
    weights = fit.archive.read(folder / "model.json")
    origin = weights.pop("training_provenance")
    weight_hash = weights.pop("weights_sha256")
    if (fit.experiment._digest(weights) != weight_hash or origin["train_seeds"] != manifest["train_seeds"]
            or origin["training_code_sha256"] != manifest["training_code_sha256"]
            or origin["physics_identity"] != manifest["physics_identity"] or origin["fit_options"] != {}):
        raise ValueError("Frozen model weights or training provenance differ from the 12-seed fit")
    train = [r for r in train if r["seed"] in fit.BASE_SEEDS and r["redshift"] in fit.IN_SAMPLE_Z]
    dev_keys = {(fit.DEV_SEED, z) for z in fit.gadi.EVAL_EPOCHS}
    train_keys = {(s, z) for s in fit.BASE_SEEDS for z in fit.IN_SAMPLE_Z}
    dev_ref = reference_rows(folder / "rows.csv", dev_keys, "development")
    train_ref = reference_rows(folder / "training_late.csv", train_keys, "in_sample")
    provenance = dict(fit_outputs_sha256=fit_hash, weights_sha256=weight_hash,
                      frozen_sources_sha256=manifest["source_code_sha256"],
                      parent_protocol_sha256=manifest["parent_protocol_sha256"],
                      diagnostic_sources_sha256={p.name: fit.archive.digest(p) for p in
                                                 (Path(__file__), Path(paired.__file__), Path(summary.__file__))},
                      development_seed=fit.DEV_SEED, in_sample_seeds=list(fit.BASE_SEEDS),
                      in_sample_redshifts=list(fit.IN_SAMPLE_Z), box_cMpc=fit.gadi.BOX,
                      dimension=fit.gadi.DIM, baseline_replay_rtol=REPLAY_RTOL, baseline_replay_atol=REPLAY_ATOL)
    def receipt(dest):
        return dict(inputs=provenance, outputs={f: fit.archive.digest(dest/f) for f in REPORTS})
    if output.exists():
        if fit.archive.read(output/"outputs.json") != receipt(output):
            raise ValueError(f"Existing diagnostic differs from its sealed inputs or outputs: {output}")
        print(f"Verified existing diagnostic: {output}")
        return
    rows, shells = [], []
    for split, samples, ref in (("development", dev, dev_ref), ("in_sample", train, train_ref)):
        for sample in sorted(samples, key=lambda r: (r["seed"], -r["redshift"])):
            if split == "in_sample":
                fit.verify_cache(sample)
            row, bands = score_epoch(weights, fit.load(sample), sample, ref[key(sample)], split, fit, paired)
            rows.append(row)
            shells.extend(bands)
            print(f"Verified baseline and scored mass intervention: seed={row['seed']} z={row['z']:g}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / "reports"
        staged.mkdir()
        write_csv(staged/"rows.csv", rows)
        write_csv(staged/"shells.csv", shells)
        (staged/"summary.json").write_text(json.dumps(make_summary(rows, provenance),
                                                       indent=2, allow_nan=False)+"\n")
        (staged/"outputs.json").write_text(json.dumps(receipt(staged), indent=2)+"\n")
        staged.rename(output)
    print(f"Published verified mass-projection diagnostic: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "baseline-root", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.baseline_root.resolve(), args.output.resolve())
