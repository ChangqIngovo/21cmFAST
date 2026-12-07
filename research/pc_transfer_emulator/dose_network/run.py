"""Fit the dose network on paired coevals or predict a field from native counts."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from . import network


def atomic(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as target:
        if isinstance(data,dict):
            np.savez(target,**data)
        else:
            target.write(data.encode())
    os.replace(target.name,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    train=sub.add_parser("fit")
    train.add_argument("--sample",nargs=2,action="append",required=True,metavar=("Z","PAIRED_NPZ"))
    run=sub.add_parser("predict")
    run.add_argument("--native",type=Path,required=True)
    run.add_argument("--z",type=float,required=True)
    run.add_argument("--model",type=Path,default=Path(__file__).with_name("l64_model.json"))
    for cmd in (train,run):
        cmd.add_argument("--box",type=float,required=True,help="comoving Mpc")
        cmd.add_argument("--threads",type=int,default=1)
        cmd.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="fit":
        def training():
            for z,path in args.sample:
                with np.load(path,allow_pickle=False) as a:
                    s,c,t=(a[k] for k in ("s","c","t"))
                z=float(z)
                p,_=network.encode(s,c,z,box=args.box,threads=args.threads)
                yield p,s,c,z,network.local_bound(s,c,z,args.box),t
        model=network.fit_precomputed(training(),box=args.box)
        atomic(args.output,json.dumps(model,allow_nan=False,indent=2)+"\n")
    else:
        with np.load(args.native,allow_pickle=False) as a:
            s,c=(a[k] for k in ("s","c"))
        model=json.loads(args.model.read_text())
        p,r=network.predict(model,s,c,args.z,box=args.box,threads=args.threads)
        atomic(args.output,dict(p=p,reserve=np.float64(r)))


if __name__=="__main__":
    main()
