"""Cross-fit the native neural network on the two archived L256 N32 realizations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from research.pc_analytic_emulator import late_candidate, late_validation
from . import experiment
from .serve import physics_identity

SEEDS = (2821, 2822)
COEVAL = (10., 9., 8., 7.5, 7., 6.5, 6.)
INTERIOR = (6.45, 6.425, 6.4, 6.375, 6.35, 6.3, 6.25)
KEYS = ("native", "src", "cap", "truth")


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def _coeval(controls, seed, z):
    path = controls / f"seed{seed}_z{z:g}"
    meta = json.loads((path / "native.json").read_text())
    receipt = json.loads((path / "teacher_receipt.json").read_text())
    record = receipt["record"]
    if ((record["seed"], record["redshift"], record["dimension"], record["box_len"]) != (seed, z, 32, 256.)
            or not record["complete"] or meta["identity"]["inputs"]["random_seed"] != seed
            or meta["identity"]["redshift"] != z
            or late_candidate.sha(path / "teacher.npz") != receipt["files"]["fields.npz"]):
        raise ValueError(f"Invalid archived teacher or coeval metadata in {path}")
    with np.load(path / "source.npz", allow_pickle=False) as inp, np.load(path / "teacher.npz", allow_pickle=False) as pc:
        x, s, c = (inp[k] for k in ("native_es_xhi", "source", "capacity"))
        for name, value in (("native_es_xhi", x), ("source", s), ("capacity", c)):
            if (_sha(value) != meta["array_sha256"][name]
                    or not np.array_equal(pc["native_es_xHI" if name == "native_es_xhi" else name], value)):
                raise ValueError(f"Unpaired native field {name} in {path}")
        truth = pc["teacher_xHI"]
    baseline = reserve = None
    if (path / "prediction.npz").exists():
        old = json.loads((path / "prediction_report.json").read_text())
        if old["field_sha256"] != late_candidate.sha(path / "prediction.npz"):
            raise ValueError(f"Changed archived comparison at {path}")
        with np.load(path / "prediction.npz", allow_pickle=False) as pred:
            baseline, reserve = pred["xHI"], float(pred["predicted_unabsorbed_photons"])
    return (x, s, c, truth, baseline, reserve), meta, receipt


def pairs(controls, seed, threads, *, paired=None, v2_release=None):
    """Verify coeval archives and the array digests of any supplied pair cache."""
    if threads < 1:
        raise ValueError("Expected positive teacher thread count")
    cases, rows, initials, receipts = {}, [], set(), {}
    for z in COEVAL:
        cases[z], meta, receipts[z] = _coeval(controls, seed, z)
        initials.add(meta["initial_conditions_sha256"])
    if len(initials) != 1:
        raise ValueError(f"Coeval history mixes initial conditions at seed {seed}")
    ic = initials.pop()
    cfg = receipts[6.5]["identity"]["campaign"]["configuration"]
    hydrogen = receipts[6.5]["record"]["input"]["nH_mean_comoving_cm3"]
    if paired is not None:
        seal = json.loads((paired / "pairs.json").read_text())["seeds"][str(seed)]
    else:
        from research.pc_analytic.solver import solve
    for z in (*COEVAL, *INTERIOR):
        coeval = z in COEVAL
        if coeval:
            x,s,c,truth,baseline,reserve = cases[z]
            ledger = receipts[z]["record"]["photon_ledger"]["relative_photon_residual"]
        else:
            w = (6.5-z)/.5
            x,s,c = ((1.-w)*a + w*b for a,b in zip(cases[6.5][:3], cases[6.][:3]))
            baseline = reserve = None
        if paired is not None:
            path = paired / f"{seed}_z{z:g}.npz"
            hashes = seal[f"{z:g}"]
            with np.load(path, allow_pickle=False) as data:
                if (str(data["initial_conditions_sha256"].item()) != ic or hashes["initial_conditions_sha256"] != ic
                        or any(_sha(data[k]) != hashes[k] for k in KEYS)
                        or any(not np.array_equal(v,data[k]) for k,v in zip(KEYS[:3],(x,s,c)))
                        or float(data["teacher_ledger"]) != hashes["teacher_relative_ledger"]
                        or (coeval and (not np.array_equal(truth,data["truth"])
                            or late_candidate.sha(controls / f"seed{seed}_z{z:g}" / "teacher_receipt.json")
                            != hashes["teacher_receipt_sha256"]))):
                    raise ValueError(f"Unverified paired development input at {path}")
                truth, ledger = data["truth"], float(data["teacher_ledger"])
        elif not coeval or z in (6.,6.5):
            solution = solve(s,c,box_len=256., redshift=z,nH_mean_comoving_cm3=hydrogen,
                             sigma_cm2=cfg["sigma_cm2"],threads=threads,**cfg["analytic"])
            if not (solution["audit"]["complete"] and solution["audit"]["ledger_passed"]):
                raise ValueError(f"Incomplete finite teacher seed={seed}, z={z}")
            y = 1.-solution["ionized"]/c
            if coeval:
                np.testing.assert_allclose(y, truth, rtol=0., atol=2.e-15)
            truth = cases[z][3] if coeval else y
            ledger = solution["audit"]["relative_photon_residual"]
        if not np.isfinite(ledger) or abs(ledger) > late_validation.LEDGER_TOL:
            raise ValueError(f"Invalid teacher ledger at seed={seed}, z={z}")
        name = "archived_emulator"
        if v2_release is not None:
            from highres_transfer import predict_transfer
            ref, _ = predict_transfer(v2_release, s, c, x, z, 256.)
            baseline, reserve, name = ref["xHI"], float(ref["predicted_unabsorbed_photons"]), "frozen_v2"
        cases[z] = (x,s,c,truth,baseline,reserve)
        rows.append(dict(seed=seed, redshift=z, initial_conditions_sha256=ic,
                         sha256={k:_sha(v) for k,v in zip(KEYS,cases[z])}, baseline_method=name,
                         input_kind="coeval" if coeval else "interpolated_native"))
    return rows, cases


def run(controls, out, *, threads=2, paired=None, v2_release=None, epochs=None):
    data = {s:pairs(controls,s,threads,paired=paired,v2_release=v2_release) for s in SEEDS}
    physics = [physics_identity(json.loads((controls / f"seed{s}_z{z:g}" / "native.json").read_text()))
               for s in SEEDS for z in COEVAL]
    if any(item != physics[0] for item in physics):
        raise ValueError("Controls span multiple physical configurations")
    redshifts = (*COEVAL, *INTERIOR)
    def load(row):
        return data[row["seed"]][1][row["redshift"]]
    for train, test in (SEEDS, SEEDS[::-1]):
        experiment.run(data[train][0], data[test][0], load, out / f"seed{test}",
                       expected_train={train:redshifts}, expected_eval={test:redshifts},
                       seed_roles={test:"development"}, physics_identity=physics[0],
                       train_options={} if epochs is None else dict(epochs=epochs))
    return summarize(out)


def summarize(out):
    """Combine seed-held-out diagnostics, retaining coeval/interpolated coverage."""
    groups = {}
    for seed in SEEDS:
        with (out / f"seed{seed}" / "rows.csv").open() as file:
            rows = list(csv.DictReader(file))
        if {int(r["seed"]) for r in rows} != {seed}:
            raise ValueError("Unexpected evaluation seed in cross-fit results")
        for r in rows:
            for kind in (r["input_kind"], "both"):
                groups.setdefault((r["method"], kind), []).append(r)
    report = []
    for (name, kind), rows in sorted(groups.items()):
        alive = [r for r in rows if float(r["teacher_mass"]) > 0.]
        tp,fp,fn = (sum(int(r[key]) for r in rows) for key in ("core_tp","core_fp","core_fn"))
        def top(key):
            return max((float(r[key]) for r in rows if r[key]), default=None)
        fail = [(int(r["seed"]), float(r["z"]), r["failed_checks"]) for r in rows if r["failed_checks"]]
        report.append(dict(method=name, input_kind=kind, snapshots=len(rows), eligible=len(alive),
                           raw_passed=sum(r["all_raw_low_k_within_five_percent"]=="True" for r in alive),
                           normalized_passed=sum(r["all_normalized_low_k_within_five_percent"]=="True" for r in alive),
                           both_passed=sum(all(r[k]=="True" for k in ("all_raw_low_k_within_five_percent",
                                           "all_normalized_low_k_within_five_percent")) for r in alive),
                           snapshot_passed=sum(r["passed"]=="True" for r in rows) if all(r["passed"] for r in rows) else None,
                           worst_raw=top("worst_low_k_fractional_error"),
                           worst_normalized=top("worst_normalized_low_k_fractional_error"),
                           mean_MAE=float(np.mean([float(r["MAE"]) for r in rows])), max_MAE=top("MAE"),
                           max_relative_ledger=top("relative_ledger"), core_tp=tp, core_fp=fp, core_fn=fn,
                           core_precision=tp/(tp+fp) if tp+fp else None, core_recall=tp/(tp+fn) if tp+fn else None,
                           missed_saturations=sum(r["missed_saturation"]=="True" for r in rows),
                           false_saturations=sum(r["false_saturation"]=="True" for r in rows),
                           failed_checks=json.dumps(fail, separators=(",",":"))))
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=report[0])
        writer.writeheader()
        writer.writerows(report)
    experiment.correction_eval.write_atomic(out / "crossfit_groups.csv", write)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--controls", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--paired", type=Path, help="Paired N32 NPZ cache with independently recorded pairs.json digests")
    cli.add_argument("--v2-release", type=Path, help="Additionally score the published frozen v2 comparator")
    cli.add_argument("--epochs", type=int, help="Override the default number of spatial training epochs")
    args = cli.parse_args()
    run(args.controls, args.out, threads=args.threads, paired=args.paired, v2_release=args.v2_release, epochs=args.epochs)
