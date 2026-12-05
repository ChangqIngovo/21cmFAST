"""Fit a scalar ReLU opacity response or embed it in a periodic photon transport."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.pc_analytic.packed_reference import CAMPAIGN_NH, CAMPAIGN_SIGMA
from research.pc_matched.rt import MPC_CM
from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_analytic_emulator.late_campaign.neural_runtime.projection import project
from research.pc_transfer_emulator.causal_opaque import packed
from research.pc_transfer_emulator.validated.run import archive, write

HERE=Path(__file__).resolve().parent
KNOTS=np.arange(1,16,dtype=float)/16.


def basis(t):
    t=np.asarray(t,dtype=float)
    return np.column_stack((np.ones_like(t),t,np.maximum(t[:,None]-KNOTS[None,:],0.)))


def fit(t, response):
    t,y=(np.asarray(a,dtype=float) for a in (t,response))
    if (t.ndim!=1 or t.size==0 or y.shape!=t.shape or not np.isfinite(y).all()
            or not np.isfinite(t).all() or np.min(t)<0. or np.max(t)>1.):
        raise ValueError("Expected finite aligned scalar response labels in the physical input range")
    A=basis(t)
    coefs,_,rank,_=np.linalg.lstsq(A,y,rcond=None)
    if rank!=17:
        raise ValueError("Interactions do not cover the full opacity interval")
    return dict(schema="finite-opacity-relu-1",knots=KNOTS.tolist(),coefficients=coefs.tolist(),
                samples=int(t.size),loss=float(np.mean((A@coefs-y)**2)),relu_units=15)


def predict(model,source,capacity,z,*,box,threads=1):
    if (model.get("schema")!="finite-opacity-relu-1"
            or not np.array_equal(model["knots"],KNOTS)):
        raise ValueError("Unknown opacity network")
    coef=np.asarray(model["coefficients"],dtype=float)
    if coef.shape!=(17,) or not np.isfinite(coef).all():
        raise ValueError("Expected 17 finite fitted opacity coefficients")
    values=tuple(basis(np.r_[0.,KNOTS,1.])@coef)
    if min(values)<=0 or max(values)>=1:
        raise ValueError("Response is outside its physical range")
    s,c=(np.asarray(a,dtype=float) for a in (source,capacity))
    if not np.isfinite(z) or z<0 or not np.isfinite(box) or box<=0. or c.ndim!=3 or not c.size:
        raise ValueError("Expected a positive coeval box and redshift")
    k=CAMPAIGN_NH*CAMPAIGN_SIGMA*(1.+z)**2*box/len(c)*MPC_CM
    kernel=packed.compile_kernel(HERE/"packed.cpp",values)
    front,reserve,signed=packed.propagate(s,c,kernel,opacity=k,threads=threads)
    if not np.any(front):
        return front,reserve,signed
    atoms=np.sum(c,dtype=np.longdouble)
    target=np.clip(1.-(np.sum(s,dtype=np.longdouble)-reserve)/atoms,0.,1.)
    upper=local_bound(s,c,z,box)
    return project(np.clip(front,0.,upper),c,float(target),upper),reserve,signed


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    stages=cli.add_subparsers(dest="stage",required=True)
    train=stages.add_parser("fit")
    train.add_argument("--interactions",type=Path,help="Optional NPZ with t and correction arrays")
    apply=stages.add_parser("predict")
    apply.add_argument("--native",type=Path,required=True)
    apply.add_argument("--model",type=Path,default=HERE/"model.json")
    apply.add_argument("--z",type=float,required=True)
    apply.add_argument("--box",type=float,required=True)
    apply.add_argument("--threads",type=int,default=1)
    for cmd in (train,apply):
        cmd.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    if args.stage=="fit":
        if args.interactions is None:
            stats=json.loads((HERE/"training_statistics.json").read_text())
            R=np.asarray(stats["design_R"],dtype=float)
            v=np.asarray(stats["projected_response"],dtype=float)
            coefs=np.linalg.lstsq(R,v,rcond=None)[0]
            result=dict(schema="finite-opacity-relu-1",knots=KNOTS.tolist(),coefficients=coefs.tolist(),
                        samples=stats["samples"],relu_units=15)
        else:
            with np.load(args.interactions,allow_pickle=False) as f:
                result=fit(f["t"],f["correction"])
        write(args.output,result)
        return
    with np.load(args.native,allow_pickle=False) as f:
        y,reserve,signed=predict(json.loads(args.model.read_text()),f["s"],f["c"],args.z,
                                box=args.box,threads=args.threads)
    archive(args.output,p=y,reserve=reserve,preprojection_signed_ledger=signed)


if __name__=="__main__":
    main()
