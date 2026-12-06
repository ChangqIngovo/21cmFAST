"""Compare the frozen finite readout with transport along full, paired native source histories."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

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
                                 delivered_ledger=p["relative_ledger"], **sig))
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
    write(args.out / "finite_history.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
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
