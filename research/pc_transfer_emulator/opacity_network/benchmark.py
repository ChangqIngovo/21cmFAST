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


def benchmark(model,s,c,z,box,threads):
    with np.errstate(over="raise"):
        coefs=np.asarray(model["coefficients"],dtype=float)
        values=tuple(run.basis(np.r_[0.,run.KNOTS,1.])@coefs)
    packed.compile_kernel(run.HERE/"packed.cpp",values)
    packed_reference._library()
    rows=[]
    for method in ("finite","learned","learned","finite","finite","learned"):
        started=time.monotonic()
        cpu=time.process_time()
        if method=="finite":
            field,_=packed_reference.solve(s,c,box_len=box,redshift=z,threads=threads)
        else:
            field,_,_=run.predict(model,s,c,z,box=box,threads=threads)
        dt=time.process_time()-cpu
        elapsed=time.monotonic()-started
        rows.append(dict(method=method,CPU_seconds=dt,wall_seconds=elapsed,xHI_mean=float(field.mean())))
    result=dict(z=z,dimension=len(c),box_cMpc=box,threads=threads,rows=rows)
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
    args=cli.parse_args()
    with np.load(args.native,allow_pickle=False) as f:
        s,c=(np.asarray(f[key],dtype=float)for key in ("s","c"))
    write(args.output,benchmark(json.loads(args.model.read_text()),s,c,args.z,args.box,args.threads))


if __name__=="__main__":
    main()
