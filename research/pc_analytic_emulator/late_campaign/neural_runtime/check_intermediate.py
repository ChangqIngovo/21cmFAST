"""Score two preregistered native interpolation stages with each frozen opposite-seed model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.pc_analytic.solver import solve
from research.pc_analytic_emulator.late_candidate import hash_json, local_bound
from . import check_native, experiment, network, serve

REDSHIFTS = (6.325, 6.275)


def _frozen(directory, seed):
    path = directory / f"seed{seed}"
    model = json.loads((path/"model.json").read_text())
    report = json.loads((path/"summary.json").read_text())
    origin = model.pop("training_provenance")
    digest = model.pop("weights_sha256")
    train = next(s for s in check_native.SEEDS if s != seed)
    stages = sorted((*check_native.COEVAL,*check_native.INTERIOR),reverse=True)
    if (model["schema"]!=network.SCHEMA or hash_json(model)!=digest or
            report["training_weight_sha256"]!=digest or not report["complete"] or
            report["training_epochs"]!={str(train):stages} or origin["train_seeds"]!=[train] or
            any(origin["training_code_sha256"].get(k)!=v for k,v in serve.model_source_hashes().items())):
        raise ValueError("The checkpoint must match the completed opposite-seed 14-stage fit and running implementation")
    return model, digest, origin["physics_identity"], report["initial_conditions_sha256"][str(seed)]


def run(controls, models, output, *, threads):
    if threads<1:
        raise ValueError("A positive teacher thread count is required")
    if output.exists():
        raise FileExistsError(output)
    weights = {s:_frozen(models,s) for s in check_native.SEEDS}
    records = []
    for seed in check_native.SEEDS:
        model,digest,physics,ic = weights[seed]
        earlier,m0,r0=check_native._coeval(controls,seed,6.5)
        later,m1,r1=check_native._coeval(controls,seed,6.)
        config=r0["identity"]["campaign"]["configuration"]
        density=r0["record"]["input"]["nH_mean_comoving_cm3"]
        if (not all(serve.physics_identity(m)==physics and m["initial_conditions_sha256"]==ic
                    for m in (m0,m1)) or config!=r1["identity"]["campaign"]["configuration"] or
                density!=r1["record"]["input"]["nH_mean_comoving_cm3"]):
            raise ValueError("Inconsistent initial conditions or physical solver configuration")
        for z in REDSHIFTS:
            w = (6.5-z)/.5
            x,s,c = [(1.-w)*a+w*b for a,b in zip(earlier[:3],later[:3])]
            upper = local_bound(s,c,z,256.)
            predicted,reserve = network.predict(model,x,s,c,z,upper,box_len=256.)
            predicted = serve.bounded_field(predicted, upper)
            finite = solve(s,c,box_len=256.,redshift=z,nH_mean_comoving_cm3=density,
                           sigma_cm2=config["sigma_cm2"],threads=threads,**config["analytic"])
            audit=finite["audit"]
            if not (audit["complete"] and audit["ledger_passed"]):
                raise ValueError(f"Incomplete finite teacher at {seed}, z={z:g}")
            truth=1.-finite["ionized"]/c
            metrics=experiment._score(experiment.METHOD,predicted,reserve,x,s,c,truth,upper,256.,include_shells=True)
            fingerprints={k:hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
                          for k,v in zip(check_native.KEYS,(x,s,c,truth))}
            records.append(dict(seed=seed,z=z,weight_later=w,model_sha256=digest,
                                initial_conditions_sha256=ic,sha256=fingerprints,
                                teacher_relative_ledger=audit["relative_photon_residual"],**metrics))
    report=dict(complete=True,model_schema=network.SCHEMA,input_kind="interpolated_native",
                redshifts=list(REDSHIFTS),strict_pass=all(r["passed"] for r in records),records=records)
    output.parent.mkdir(exist_ok=True,parents=True)
    experiment.correction_eval.save_json(output,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controls",type=Path,required=True)
    p.add_argument("--models",type=Path,required=True,help="Completed check_native output with both seed directories")
    p.add_argument("--out",type=Path,required=True,help="New JSON output path")
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    report=run(args.controls,args.models,args.out,threads=args.threads)
    for r in report["records"]:
        print(f"seed={r['seed']} z={r['z']:g} passed={r['passed']} "
              f"raw={r['worst_low_k_fractional_error']} normalized={r['worst_normalized_low_k_fractional_error']} "
              f"TP/FP/FN={r['core_tp']}/{r['core_fp']}/{r['core_fn']}",flush=True)


if __name__=="__main__":
    main()
