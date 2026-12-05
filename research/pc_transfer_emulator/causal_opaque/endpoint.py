"""Evaluate the opaque model's native-only saturation proof at one coeval."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from research.pc_transfer_emulator.validated import run as validated
from .saturation_certificate import prediction


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native",type=Path,required=True)
    cli.add_argument("--model",type=Path,default=validated.HERE/"l64_model.json")
    cli.add_argument("--z",type=float,required=True)
    cli.add_argument("--box",type=float,default=256.)
    cli.add_argument("--threads",type=int,default=2)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--extend",action="store_true",help="Try longer rays for an undecided endpoint")
    opts=cli.parse_args()
    with np.load(opts.native,allow_pickle=False) as f:
        source,capacity=f["s"],f["c"]
    model=json.loads(opts.model.read_text())
    result,report,upper=prediction(source,capacity,opts.z,opts.box,model,threads=opts.threads)
    if opts.extend and result is None:
        from .saturation_refinement import refine
        from research.pc_analytic_emulator.late_candidate import local_bound
        from research.pc_transfer_emulator import transport
        _,report=refine(source,capacity,upper,report,threads=opts.threads)
        if report["certified"]:
            field,reserve=transport.readout(model,np.zeros_like(capacity),source,capacity,opts.z,
                                           local_bound(source,capacity,opts.z,opts.box),box_len=opts.box)
            if np.any(field):
                raise RuntimeError("Unexpected nonzero field in certified readout")
            result=field,reserve
    report["model_sha256"]=hashlib.sha256(opts.model.read_bytes()).hexdigest()
    report["z"]=opts.z
    if result is not None:
        field,reserve=result
        # Opening exclusively protects an existing inference artifact on a different run.
        with opts.output.open("xb") as f:
            np.savez_compressed(f,p=field,reserve=np.float64(reserve))
        report.update(output=str(opts.output),field_sha256=hashlib.sha256(field).hexdigest(),
                      reserve=reserve)
    print(json.dumps(report,indent=2,allow_nan=False))
