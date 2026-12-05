"""Apply the fitted ReLU opacity law with sparse donor tracking at early redshifts."""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np

from research.pc_analytic import sparse_reference
from research.pc_transfer_emulator import source_limited
from research.pc_transfer_emulator.causal_opaque import packed
from . import run


def predict(model,source,capacity,z,*,box):
    s,c=(np.ascontiguousarray(a,dtype=np.float64) for a in (source,capacity))
    if (model.get("schema")!="finite-opacity-relu-1" or not np.array_equal(model.get("knots"),run.KNOTS)
            or len(c) not in (8,16,32,64,128)):
        raise ValueError("Expected the frozen scalar opacity model and a supported grid side")
    coef=np.asarray(model["coefficients"],dtype=float)
    if coef.shape!=(17,) or not np.isfinite(coef).all():
        raise ValueError("Expected 17 finite fitted response coefficients")
    values=tuple(run.basis(np.r_[0.,run.KNOTS,1.])@coef)
    if min(values)<=0 or max(values)>=1:
        raise ValueError("Opacity response outside physical interval")
    local=source_limited.predict(s,c,z,box_len=box)
    total=s.sum(dtype=np.longdouble)
    if local is not None:
        # A source-cell margin above 40 triggers the fitted law's exact min(p,h) branch.
        y,r=local
        ledger=(total-np.sum(c*(1.-y),dtype=np.longdouble)-r)/(total or 1.)
        return y,r,dict(local=True,raw_ledger=float(ledger),explicit_hosts=0)
    library=packed.compile_kernel(Path(__file__).with_suffix(".cpp"),values)
    fun=library.sparse_highz
    ptr=ctypes.c_void_p
    fun.argtypes=[ctypes.c_int]+[ptr]*4+[ctypes.c_double]*2+[ptr]*4
    fun.restype=ctypes.c_int
    direction,w=sparse_reference._angles(96,None,None)
    ion=np.zeros_like(c)
    kept=np.zeros(1,dtype=np.longdouble)
    escaped=np.zeros(96,dtype=np.float64)
    stats=np.zeros(3,dtype=np.int64)
    k=run.CAMPAIGN_NH*run.CAMPAIGN_SIGMA*(1.+z)**2*box/len(c)*run.MPC_CM
    rc=fun(len(c),s.ctypes.data,w.ctypes.data,c.ctypes.data,direction.ctypes.data,k,1e-7,
           ion.ctypes.data,kept.ctypes.data,escaped.ctypes.data,stats.ctypes.data)
    r=kept[0]+escaped.sum(dtype=np.longdouble)
    raw=(total-ion.sum(dtype=np.longdouble)-r)/(total or 1.)
    if rc or not np.isfinite(raw) or abs(raw)>2.e-12 or np.any(ion<0.) or np.any(ion>c):
        raise RuntimeError(f"Sparse learned transport failed with code {rc}, ledger {raw}")
    front=1.-ion/c
    if np.any(front):
        target=np.clip(1.-(total-r)/c.sum(dtype=np.longdouble),0.,1.)
        upper=run.local_bound(s,c,z,box)
        y=run.project(np.clip(front,0.,upper),c,float(target),upper)
    else:
        y=front
    return y,float(r),dict(local=False,raw_ledger=float(raw),explicit_hosts=int(stats[2]))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native",type=Path,required=True)
    cli.add_argument("--z",type=float,required=True)
    cli.add_argument("--box",type=float,required=True)
    cli.add_argument("--model",type=Path,default=run.HERE/"model.json")
    cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args()
    with np.load(a.native,allow_pickle=False) as f:
        y,r,audit=predict(json.loads(a.model.read_text()),f["s"],f["c"],a.z,box=a.box)
    run.archive(a.output,p=y,reserve=r,preprojection_signed_ledger=audit["raw_ledger"],
                source_limited=audit["local"],explicit_hosts=audit["explicit_hosts"])


if __name__=="__main__":
    main()
