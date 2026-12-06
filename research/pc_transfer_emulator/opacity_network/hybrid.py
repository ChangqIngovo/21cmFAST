"""Use sparse early doses and a packed continuation with a certified transparent tail."""
import argparse
import ctypes
import json
from pathlib import Path
import numpy as np
from research.pc_transfer_emulator.causal_opaque import packed
from research.pc_transfer_emulator import source_limited
from . import run


def predict(model,source,capacity,z,*,box,threads=1,prefix=None,finite_readout=False,inventory=None):
    """Apply the frozen transport fit. The finite readout returns its delivered grid and counters."""
    if prefix is not None and (type(prefix) is not int or not 0<=prefix<=32):
        raise ValueError("The sparse prefix must contain between zero and 32 complete doses")
    if type(threads) is not int or not 1<=threads<=32:
        raise ValueError("Use one to 32 threads")
    if model.get("schema")!="finite-opacity-relu-1" or not np.array_equal(model.get("knots"),run.KNOTS):
        raise ValueError("Expected the scalar opacity response")
    coef=np.asarray(model["coefficients"],dtype=float)
    if coef.shape!=(17,) or not np.isfinite(coef).all():
        raise ValueError("Expected 17 finite fitted coefficients")
    values=tuple(run.basis(np.r_[0.,run.KNOTS,1.])@coef)
    if min(values)<=0 or max(values)>=1:
        raise ValueError("Opacity response outside physical interval")
    s,c=(np.ascontiguousarray(a,dtype=float)for a in (source,capacity))
    direct=source_limited.predict(s,c,z,box_len=box)
    if direct is not None:
        y,r=direct;photons=np.sum(s,dtype=np.longdouble)
        signed=(photons-np.sum(c*(1.-y),dtype=np.longdouble)-r)/(photons or 1.)
        audit = dict(local=True,prefix=32,signed_raw_ledger=float(signed))
        if finite_readout:
            audit.update(escaped=0., unprocessed=0., crossings=0)
        if inventory is not None:
            inventory["absorbed"] = s.copy()
        return y,r,audit
    lib=packed.compile_kernel(Path(__file__).with_suffix(".cpp"),values)
    lib.set_prefix_override.argtypes=[ctypes.c_int]
    lib.set_prefix_override.restype=None
    lib.set_prefix_override(-1 if prefix is None else prefix)
    k=run.CAMPAIGN_NH*run.CAMPAIGN_SIGMA*(1.+z)**2*box/len(c)*run.MPC_CM
    split = {} if finite_readout else None
    capture = {"inventory": inventory} if inventory is not None else {}
    front,r,signed=packed.propagate(s,c,lib,opacity=k,threads=threads,audit=split,**capture)
    audit=dict(local=False,prefix=lib.last_prefix_count(),signed_raw_ledger=signed)
    if finite_readout:
        return front, r, dict(audit, **split)
    if not np.any(front):
        return front,r,audit
    target=np.clip(1.-(s.sum(dtype=np.longdouble)-r)/c.sum(dtype=np.longdouble),0.,1.)
    upper=run.local_bound(s,c,z,box)
    return run.project(np.clip(front,0.,upper),c,float(target),upper),r,audit


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--model",type=Path,default=run.HERE/"model.json")
    cli.add_argument("--z",type=float,required=True)
    cli.add_argument("--box",type=float,required=True)
    cli.add_argument("--threads",type=int,default=1)
    cli.add_argument("--prefix",type=int)
    a=cli.parse_args()
    with np.load(a.native,allow_pickle=False)as f:
        y,r,info=predict(json.loads(a.model.read_text()),f["s"],f["c"],a.z,box=a.box,
                         threads=a.threads,prefix=a.prefix)
    run.archive(a.output,p=y,reserve=r,preprojection_signed_ledger=info["signed_raw_ledger"],
                sparse_prefix=info["prefix"],source_limited=info["local"])


if __name__=="__main__":
    main()
