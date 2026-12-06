"""Compare the frozen finite readout with transport along full, paired native source histories."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

import numpy as np

from tools.validate_lagrangian_slope import Native, ROOT, SRC, TEMPLATE, check, sha
from research.pc_analytic.packed_reference import solve as teacher
from research.pc_transfer_emulator.fesc_validation.protocol import SEEDS, redshifts
from research.pc_transfer_emulator.gadi_campaign.protocol import MODEL_PATH, MODEL_SHA256
from research.pc_transfer_emulator.validated.run import write
from .finite_controls import score
from .finite_learned import solve_frozen


def history(args):
    native = Native(args.library, args.grid, args.headers, args.template, args.tables)
    ic, arrays = native.box("InitialConditions", True)
    check(native.c.ComputeInitialConditions(args.seed, ic), "ComputeInitialConditions")
    rows = []
    for z in redshifts():
        density, evolved = native.box("PerturbedField", True)
        check(native.c.ComputePerturbedField(z, ic, density), "ComputePerturbedField")
        capacity = 1. + evolved["density"].astype(float)
        _, flat = native.source(ic, density, z, 0., 5000.)
        target = flat["n_ion"].mean(dtype=float)
        for alpha in (-.5, .5):
            _, original = native.source(ic, density, z, alpha, 5000.)
            adjusted = 5000. * target / original["n_ion"].mean(dtype=float)
            _, matched = native.source(ic, density, z, alpha, adjusted)
            if not np.isclose(matched["n_ion"].mean(dtype=float), target, rtol=1e-6, atol=0.):
                raise ValueError("Source yield failed to match the flat reference budget")
            for arm, fields in (("original", original), ("matched", matched)):
                s = fields["n_ion"]
                t, a = teacher(s, capacity, box_len=256., redshift=z, threads=args.threads)
                y, p = solve_frozen(s, capacity, box_len=256., redshift=z, threads=args.threads,
                                    model_path=args.model, expected_sha256=args.model_sha)
                sig = score(dict(s=s, c=capacity), t, y, box=256.)
                rows.append(dict(z=z, alpha=alpha, arm=arm, teacher_ledger=a["relative_photon_residual"],
                                 teacher_xHI_volume=float(t.mean()), delivered_ledger=p["relative_ledger"], **sig))
        print(f"Completed seed {args.seed} at z={z:g}", flush=True)
    write(args.out / f"seed{args.seed}.json", dict(seed=args.seed, grid=args.grid, box_cMpc=256,
          IC_sha256=hashlib.sha256(arrays["hires_density"]).hexdigest(), library_sha256=sha(args.library),
          model_sha256=args.model_sha, rows=rows))


def aggregate(args):
    expected = {(z, a, arm) for z in redshifts() for a in (-.5, .5) for arm in ("original", "matched")}
    rows = []
    provenance = []
    for seed in SEEDS:
        run = json.loads((args.out / f"seed{seed}.json").read_text())
        sample = run.pop("rows")
        if (run["seed"] != seed or len(sample) != len(expected) or
                {(r["z"], r["alpha"], r["arm"]) for r in sample} != expected):
            raise ValueError("Incomplete seed/epoch comparison")
        rows.extend(dict(seed=seed, **r) for r in sample)
        provenance.append(run)
    if len({(p["model_sha256"], p["library_sha256"], p["grid"]) for p in provenance}) != 1:
        raise ValueError("Different model or native settings across seeds")
    signal = [r for r in rows if not r["zero_reference_mean_B"]]
    fail = [r for r in rows if (r["false_saturation"] or r["missed_saturation"]
            or not r["core_precision_recall_pass"] or r["both_primary_power_pass_5pct"] is False)]
    summary = dict(provenance=provenance, coevals=len(rows), core_fp=sum(r["core_fp"] for r in rows),
                   core_fn=sum(r["core_fn"] for r in rows), signal_epochs=len(signal),
                   both_power_pass=sum(r["both_primary_power_pass_5pct"] for r in signal),
                   mean_MAE=fmean(r["MAE_vs_finite"] for r in rows), max_MAE=max(r["MAE_vs_finite"] for r in rows),
                   max_ledger=max(r["delivered_ledger"] for r in rows), finite_joint_pass=len(rows)-len(fail),
                   false_saturations=sum(r["false_saturation"] for r in rows),
                   missed_saturations=sum(r["missed_saturation"] for r in rows), failed=fail)
    by_key = {}
    for r in rows:
        seed, z, alpha, arm = r["seed"], r["z"], r["alpha"], r["arm"]
        if args.reference_cases:
            path = args.reference_cases/f"seed{seed}"/f"z{z:g}"/f"{arm}-{alpha:g}.json"
            control = json.loads(path.read_text())
            t = control["methods"]["finite_PC"]
            if (not np.isclose(control["finite_audit"]["emitted"], r["emitted_photons"], rtol=1e-12, atol=0.)
                    or not np.isclose(t["xHI_mass"], r["reference_mean_B"] / (r["total_capacity"] / provenance[0]["grid"]**3),
                                      rtol=1e-11, atol=1e-16)):
                raise ValueError(f"Independent reference disagrees in {path}")
            r["teacher_xHI_volume"] = t["xHI_volume"]
        if "teacher_xHI_volume" in r:
            by_key[seed,z,arm,alpha] = r
    if len(by_key) == len(rows):
        effects = []
        for seed in SEEDS:
            for z in redshifts():
                for arm in ("original","matched"):
                    lo, hi = [by_key[seed,z,arm,alpha] for alpha in (-.5,.5)]
                    ref = hi["teacher_xHI_volume"] - lo["teacher_xHI_volume"]
                    pred = hi["xHI_volume"] - lo["xHI_volume"]
                    effects.append((ref,pred))
        summary["slope_response"] = dict(paired_contrasts=len(effects), effect_floor=.01,
            resolved_teacher_contrasts=sum(abs(t)>=.01 for t,p in effects),
            opposite_sign_on_resolved_teacher=sum(abs(t)>=.01 and t*p<0 for t,p in effects),
            max_abs_delta_volume_error=max(abs(t-p) for t,p in effects))
    with NamedTemporaryFile(dir=args.out, delete=False) as temporary:
        with gzip.GzipFile(filename="", mode="wb", fileobj=temporary, mtime=0) as stream:
            import io
            with io.TextIOWrapper(stream, encoding="utf-8", newline="") as dest:
                writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    Path(temporary.name).replace(args.out / "finite_history_cases.csv.gz")
    write(args.out / "finite_history.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--reference-cases", type=Path, help="Cross-check against independent finite coeval scores when aggregating")
    cli.add_argument("--seed", choices=SEEDS, type=int)
    cli.add_argument("--library", type=Path)
    cli.add_argument("--model", type=Path, default=ROOT / MODEL_PATH)
    cli.add_argument("--model-sha", default=MODEL_SHA256)
    cli.add_argument("--headers", type=Path, default=SRC)
    cli.add_argument("--tables", type=Path, default=ROOT / "src/py21cmfast/_data")
    cli.add_argument("--template", type=Path, default=TEMPLATE)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--grid", choices=(32, 128), type=int, default=32)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.seed is None:
        aggregate(args)
    elif args.library:
        history(args)
    else:
        cli.error("--seed needs --library")
