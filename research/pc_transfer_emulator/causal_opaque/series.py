"""Evaluate a frozen photon-conserving surrogate against independent coeval references."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.pc_analytic import packed_reference
from research.pc_transfer_emulator import evaluate, source_limited, transport
from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_transfer_emulator.opacity_network import run as opacity
from research.pc_transfer_emulator.validated import run as validated
from . import run, sparse_backend


def predict_fields(model, method, s, c, z, *, box, threads):
    if method == "opacity_relu":
        p, reserve, _ = opacity.predict(model, s, c, z, box=box, threads=threads)
        return p, reserve
    if method == "opaque_sparse":
        direct = source_limited.predict(s, c, z, box_len=box)
        if direct is not None:
            return direct
        front, _, _ = sparse_backend.features(s, c)
        return transport.readout(model, front, s, c, z, local_bound(s,c,z,box), box_len=box)
    p, reserve, _, _ = run.predict(model, s, c, z, box=box, threads=threads, backend="packed")
    return p, reserve


def score_field(seed, z, box, x, s, c, t, p, reserve):
    if box != validated.BOX:
        return evaluate.score(x,s,c,t,p,reserve,z,box=box)
    m = validated.score(seed,z,x,s,c,t,p,reserve,direct=False)
    physical = m["physical_band"]
    failed = m["failed_checks"]
    return dict(m, strict_failures=failed, strict_pass=not failed, core_mask_pass="core@95" not in failed,
                both_power_pass=("physical_power" not in failed) if m["teacher_mass"] > 0. else None,
                signed_mass_error=m["predicted_mass"]-m["teacher_mass"],
                ledger_passed=m["relative_ledger"] <= 1.e-10,
                worst_low_k_fractional_error=physical["raw"],
                worst_normalized_low_k_fractional_error=physical["normalized"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", required=True, type=Path, help="Directory of z<redshift>.npz with x, s, c")
    cli.add_argument("--seed", required=True, type=int)
    cli.add_argument("--box", required=True, type=float)
    cli.add_argument("--method", choices=("opaque_sparse","opaque_packed","opacity_relu"), default="opaque_packed")
    cli.add_argument("--threads", default=1, type=int)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--redshifts", type=float, nargs="+",
                     help="Default: all 48 redshifts in the frozen L256 protocol")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--reference", type=Path,
                     help="Optional directory of field_<seed>_<z>.npz containing x,s,c,t")
    args = cli.parse_args()
    if args.threads < 1 or args.threads > 32:
        cli.error("Use between 1 and 32 worker threads")
    model_file = args.model or (opacity.HERE/"model.json" if args.method=="opacity_relu"
                                else validated.HERE/"l64_model.json")
    model=json.loads(model_file.read_text())
    epochs=args.redshifts or json.loads((validated.HERE/"protocol.json").read_text())["eval_epochs"]
    if len(epochs)!=len(set(epochs)):
        cli.error("Each coeval may be listed once")
    pairs=[(args.seed,z) for z in epochs]
    rows=[]
    for _,z in pairs:
        with np.load(args.native/f"z{z:g}.npz", allow_pickle=False) as f:
            x,s,c=(f[k] for k in ("x","s","c"))
        p,reserve=predict_fields(model,args.method,s,c,z,box=args.box,threads=args.threads)
        if args.reference is None:
            t,_=packed_reference.solve(s,c,box_len=args.box,redshift=z,threads=args.threads)
        else:
            with np.load(args.reference/f"field_{args.seed}_{z:g}.npz",allow_pickle=False) as f:
                if any(not np.array_equal(a,f[k]) for a,k in ((x,"x"),(s,"s"),(c,"c"))):
                    raise ValueError(f"Reference input grids differ at z={z:g}")
                t=f["t"]
        row=score_field(args.seed,z,args.box,x,s,c,t,p,reserve)
        row.update(seed=args.seed,model=args.method)
        rows.append(row)
        validated.write(args.output/"rows"/f"z{z:g}.json",row)
        print(f"seed={args.seed} z={z:g} pass={row['strict_pass']} FP={row['core_fp']} FN={row['core_fn']}",flush=True)
    validated.write(args.output/"summary.json",evaluate.summarize(rows,expected_pairs=pairs))


if __name__ == "__main__":
    main()
