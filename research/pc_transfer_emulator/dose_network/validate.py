"""Evaluate the frozen MLP over the full 48-epoch, 64 cMpc resolution-transfer experiment."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .network import encode, readout
from .run import atomic
from research.pc_transfer_emulator.native_replay.replay import EPOCHS
from research.pc_transfer_emulator.validated.run import prepare, score


def validate(data,model_path,seed,threads):
    model=json.loads(model_path.read_text())
    rows=[]
    for z in EPOCHS:
        path=data/f"field_{seed}_{z:g}.npz"
        with np.load(path,allow_pickle=False) as a:
            x,s,c=(np.asarray(a[k],dtype=float) for k in ("x","s","c"))
            if x.shape!=(32,)*3:
                raise ValueError("The benchmark requires a 64 cMpc box with 32 cells on each axis")
            raw,direct=encode(s,c,z,box=64.,threads=threads)
            p,r=(raw,0.) if direct else readout(model,raw,s,c,z,box=64.)
            truth=np.asarray(a["t"],dtype=float)
        rows.append(score(seed,z,x,s,c,truth,p,r,direct))
    if len(rows)!=48 or len(set(row["z"] for row in rows))!=48:
        raise ValueError("Incomplete redshift series")
    missed=[row["z"] for row in rows if row["failed_checks"]]
    return dict(seed=seed,box_cMpc=64,dimension=32,
                model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                snapshots=len(rows),failed_redshifts=missed,passed=len(rows)-len(missed),
                rows=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--prepare",action="store_true",help="Generate any missing native and paired fields")
    parser.add_argument("--model",type=Path,default=Path(__file__).with_name("l64_model.json"))
    a=parser.parse_args()
    if a.prepare:
        prepare(a.data,a.seed,EPOCHS,a.threads)
    result=validate(a.data,a.model,a.seed,a.threads)
    atomic(a.output,json.dumps(result,allow_nan=False,indent=2)+"\n")
    print(f"{result['passed']}/{result['snapshots']} snapshots passed. Report at {a.output}")


if __name__=="__main__":
    main()
