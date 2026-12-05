"""Reproduce the resolution-matched 64 cMpc transfer experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from research.pc_analytic import solver
from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_analytic_emulator.late_campaign.neural_runtime import experiment
from research.pc_analytic_emulator.late_validation import _spectra
from research.pc_transfer_emulator import source_limited, transport
from research.pc_transfer_emulator.native_replay.replay import EPOCHS, fingerprint, replay

HERE = Path(__file__).resolve().parent
TRAIN = (10.,8.,7.,6.5,6.25,6.,5.5)
BOX, DIM, HIRES, LAYERS = 64., 32, 96, 32
N_H = 2.06445302513783e-7
SIGMA = 2.7173135802469135e-18


def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(data,tmp,sort_keys=True,indent=2,allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name,path)


def archive(path, **arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        np.savez(tmp,**arrays)
    os.replace(tmp.name,path)


def prepare(data, seed, epochs, threads):
    """Generate paired stock-native cubes and the frozen full transport teacher."""
    native = data / f"native_{seed}"
    replay(seed,DIM,HIRES,BOX,epochs,native)
    for z in epochs:
        path = data/f"field_{seed}_{z:g}.npz"
        with np.load(native/f"z{z:g}.npz",allow_pickle=False) as f:
            fields = {k:f[k] for k in ("x","s","c")}
        seal = path.with_suffix(".json")
        if path.exists() and seal.exists():
            saved = json.loads(seal.read_text())
            if (saved["native_sha256"] != fingerprint(fields)
                    or saved["archive_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
                raise ValueError(f"Changed paired input at {path}")
            continue
        result = solver.solve(fields["s"],fields["c"],box_len=BOX,redshift=z,
                              nH_mean_comoving_cm3=N_H,sigma_cm2=SIGMA,
                              directions=96,exposure_steps=32,threads=threads,
                              boundary="source_periodic_cube",transport_mode="characteristic")
        audit = result["audit"]
        if not (audit["complete"] and audit["ledger_passed"]):
            raise ValueError(f"Incomplete teacher at {seed}, z={z:g}")
        archive(path,**fields,t=1.-result["ionized"]/fields["c"])
        write(seal,dict(seed=seed,z=z,native_sha256=fingerprint(fields),
                        archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        solver_relative_ledger=audit["relative_photon_residual"]))


def estimate(source,capacity,z,threads):
    direct = source_limited.predict(source,capacity,z,box_len=BOX)
    if direct is not None:
        return direct[0],direct[1],True
    field, reserve = transport.features(source,capacity,layers=LAYERS,threads=threads)
    return field,reserve,False


def fit(data,threads):
    def samples():
        for z in TRAIN:
            with np.load(data/f"field_34791_{z:g}.npz",allow_pickle=False) as f:
                s,c,teacher = (np.asarray(f[k],float) for k in ("s","c","t"))
            if c.shape != (DIM,)*3:
                raise ValueError("The resolution transfer uses 32 cubed cells")
            field, _, _ = estimate(s,c,z,threads)
            yield field,c,z,local_bound(s,c,z,BOX),teacher
    return transport.fit_precomputed(samples(),box_len=BOX,grid_dimension=DIM,layers=LAYERS)


def predict(model,source,capacity,z,threads=1):
    """Predict from the photon and atom grids with no access to a PC map."""
    s,c = (np.asarray(a,float) for a in (source,capacity))
    if s.shape!=(DIM,)*3 or s.shape!=c.shape or model.get("layers")!=LAYERS:
        raise ValueError("This frozen transfer model expects the 64 cMpc, 32-cell experiment")
    field,reserve,direct = estimate(s,c,z,threads)
    if not direct:
        field,reserve = transport.readout(model,field,s,c,z,local_bound(s,c,z,BOX),box_len=BOX)
    return field,reserve,direct


def _band(y,truth,c,radial_limit):
    # late_validation applies the same radius cutoff kmax/kfund. Set its
    # scale so the desired dimensionless cutoff is obtained. Ratios and FFT
    # normalisation are independent of that conversion. Do not reuse k labels
    # from this auxiliary call in physical comparisons.
    kmax = np.pi/16.
    shells = _spectra(y,truth,c,radial_limit*2*np.pi/kmax)["previous_physical_band"]["shells"]
    errors = [r["signed_error"] for r in shells if r["signed_error"] is not None]
    my,mt=(np.average(a,weights=c) for a in (y,truth))
    return dict(shells=len(errors),raw=max(map(abs,errors),default=None),
                normalized=max((abs((1.+v)*(mt/my)**2-1.) for v in errors),default=None)
                    if my>0. else None)


def score(seed,z,native,s,c,truth,y,reserve,direct):
    u=local_bound(s,c,z,BOX)
    m=experiment._score("ordered",y,reserve,native,s,c,truth,u,BOX)
    physical=_band(y,truth,c,2.)
    eight=_band(y,truth,c,8.)
    failed=[k for k in m["failed_checks"].split("|")
            if k and k not in {"core_precision_recall","raw_low_k","normalized_low_k"}]
    if 100*m["core_tp"] < 95*max(m["core_teacher"],m["core_predicted"]):
        failed.append("core@95")
    if m["teacher_mass"]>0 and not (physical["shells"]==2 and physical["normalized"] is not None
            and max(physical["raw"],physical["normalized"])<=.05):
        failed.append("physical_power")
    fields = ("MAE","teacher_mass","predicted_mass","core_tp","core_fp","core_fn","core_teacher",
              "core_predicted","core_precision","core_recall","core_iou","false_saturation",
              "missed_saturation","relative_ledger","max_above_local_bound","phase_disagreement",
              "low_k_complex_rms")
    photons = s.sum(dtype=np.longdouble)
    signed=float((photons-np.sum(c*(1.-y),dtype=np.longdouble)-reserve)
                 /max(photons,np.finfo(float).tiny))
    return dict(seed=seed,z=z,direct=direct,**{k:m[k] for k in fields},signed_ledger=signed,
                physical_band=physical,eight_fundamental=eight,failed_checks=failed)


def evaluate(data,model,seed,threads):
    rows=[]
    for z in EPOCHS:
        with np.load(data/f"field_{seed}_{z:g}.npz",allow_pickle=False) as f:
            native,s,c=(np.asarray(f[k],float) for k in ("x","s","c"))
            field,reserve,direct=predict(model,s,c,z,threads)
            rows.append(score(seed,z,native,s,c,np.asarray(f["t"],float),field,reserve,direct))
    return rows


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["prepare","fit","evaluate","predict"])
    cli.add_argument("--data",type=Path,default=Path("."))
    cli.add_argument("--model",type=Path,default=HERE/"l64_model.json")
    cli.add_argument("--seed",type=int,default=34793)
    cli.add_argument("--threads",type=int,default=1)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--native",type=Path)
    cli.add_argument("--z",type=float)
    args=cli.parse_args()
    if not 1<=args.threads<=32:
        cli.error("Use 1 to 32 threads")
    if args.stage=="prepare":
        epochs=TRAIN if args.seed==34791 else EPOCHS
        prepare(args.data,args.seed,epochs,args.threads)
        return
    if args.output is None:
        cli.error("Set --output for this stage")
    if args.stage=="fit":
        write(args.output,fit(args.data,args.threads))
        return
    model=json.loads(args.model.read_text())
    if args.stage=="evaluate":
        write(args.output,evaluate(args.data,model,args.seed,args.threads))
    else:
        if args.native is None or args.z is None:
            cli.error("Set --native and --z for predict")
        with np.load(args.native,allow_pickle=False) as f:
            field,reserve,direct=predict(model,f["s"],f["c"],args.z,args.threads)
        archive(args.output,xHI=field,independent_reserve=reserve,source_limited=direct)


if __name__=="__main__":
    main()
