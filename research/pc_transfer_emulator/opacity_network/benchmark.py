"""Compare the learned and analytic collision laws with the same packed traversal."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import numpy as np

from research.pc_analytic import packed_reference
from research.pc_transfer_emulator.causal_opaque import packed
from research.pc_transfer_emulator.validated.run import write
from . import run


def benchmark(model,s,c,z,box,threads, *, matched_fp64=False):
    with np.errstate(over="raise"):
        coefs=np.asarray(model["coefficients"],dtype=float)
        values=tuple(run.basis(np.r_[0.,run.KNOTS,1.])@coefs)
    learned = packed.compile_kernel(run.HERE / "packed.cpp", values)
    if matched_fp64:
        analytic = packed.compile_kernel(run.HERE / "analytic_fp64.cpp")
        opacity = run.CAMPAIGN_NH * run.CAMPAIGN_SIGMA * (1. + z)**2 * box / len(c) * run.MPC_CM
    else:
        packed_reference._library()
    rows=[]
    for method in ("finite","learned","learned","finite","finite","learned"):
        started=time.monotonic()
        cpu=time.process_time()
        if matched_fp64:
            kernel = analytic if method == "finite" else learned
            field, _, _ = packed.propagate(s, c, kernel, opacity=opacity, threads=threads)
        elif method=="finite":
            field,_=packed_reference.solve(s,c,box_len=box,redshift=z,threads=threads)
        else:
            field,_,_=run.predict(model,s,c,z,box=box,threads=threads)
        dt=time.process_time()-cpu
        elapsed=time.monotonic()-started
        rows.append(dict(method=method,CPU_seconds=dt,wall_seconds=elapsed,xHI_mean=float(field.mean())))
    result=dict(z=z,dimension=len(c),box_cMpc=box,threads=threads,rows=rows)
    result["scope"] = ("matched float64 collision laws, both before final projection" if matched_fp64
                       else "frozen reference and learned prediction, including final projection")
    for key in ("CPU_seconds","wall_seconds"):
        base,net=(median(r[key] for r in rows if r["method"]==m) for m in ("finite","learned"))
        result[key]=dict(finite=base,learned=net,speedup=base/net)
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native",type=Path,required=True)
    cli.add_argument("--model",type=Path,default=run.HERE/"model.json")
    cli.add_argument("--z",type=float,required=True)
    cli.add_argument("--box",type=float,required=True)
    cli.add_argument("--threads",type=int,default=1)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--matched-fp64", action="store_true",
                     help="Compare analytic and learned float64 collisions in the same propagation loop")
    args=cli.parse_args()
    with np.load(args.native,allow_pickle=False) as f:
        s,c=(np.asarray(f[key],dtype=float)for key in ("s","c"))
    write(args.output,benchmark(json.loads(args.model.read_text()),s,c,args.z,args.box,args.threads,
                                matched_fp64=args.matched_fp64))


if __name__=="__main__":
    main()
