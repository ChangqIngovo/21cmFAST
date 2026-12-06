"""Score independently generated native coevals against the finite PC and periodic solvers."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from research.pc_analytic.packed_reference import solve
from research.pc_transfer_emulator.budget_match.spectra import spectra
from research.pc_transfer_emulator.photon_accounting import conservative
from research.pc_transfer_emulator.photon_accounting.campaign import statistics


def field_identity(path, seed, z, arm, alpha):
    group_file = path.parents[4]/"result.json"
    if group_file.exists():
        summary=json.loads(group_file.read_text())
        if path.parents[3].name != f"N{summary['HII_DIM']}":
            return json.loads((path.parent / "identity.json").read_text())
        matches=[row for row in summary["rows"] if (row["seed"],row["z"],row["arm"])==(seed,z,arm)]
        if len(matches)!=1:
            raise ValueError(f"Ambiguous coeval in {group_file}")
        row=matches[0]
        return dict(seed=seed,z=z,N=summary["HII_DIM"],DIM=summary["DIM"],L=summary["box_cMpc"],
                    arm=arm,alpha_esc=alpha,log10_fesc10=summary["log10_fesc10"],
                    hires_density_sha256=row["initial_density_sha256"],
                    native_library_sha256=summary["native_library_sha256"],template_sha256=summary["template_sha256"],
                    native_audit=row["falling" if alpha<0 else "rising"])
    return json.loads((path.parent/"identity.json").read_text())


def score_file(path, output, seed, z, arm, alpha, threads, periodic_threads, teacher_root=None):
    identity = field_identity(path,seed,z,arm,alpha)
    if (identity["seed"],identity["z"],identity["arm"],identity["alpha_esc"]) != (seed,z,arm,alpha):
        raise ValueError(f"Provenance mismatch for {path}")
    with path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    destination=output / f"seed{seed}" / f"z{z:g}" / f"{arm}-{alpha:g}.json"
    teacher_path = None
    if teacher_root is not None:
        slope = "falling" if alpha < 0 else "rising"
        teacher_path = teacher_root / f"seed{seed}" / f"z{z:g}" / f"{arm}_{slope}" / "finite_xHI.npy"
    if destination.is_file():
        old=json.loads(destination.read_text())
        if old["native_identity"]!=identity or old["npz_sha256"]!=digest:
            raise ValueError(f"Native source for cached scores has changed at {path}")
        if teacher_path is None or teacher_path.is_file():
            return
    with np.load(path,allow_pickle=False) as archive:
        s,c,x,corrected=[archive[k] for k in ("s","c","x","corrected")]
    if c.shape!=(identity["N"],)*3:
        raise ValueError(f"Grid disagrees with identity at {path}")
    native=identity["native_audit"]
    measured_source=float(s.sum(dtype=np.longdouble))
    measured_corrected=float(np.sum(c*(1.-corrected.astype(float)),dtype=np.longdouble))
    if "pc_photons" not in native:
        denom=float(c.sum(dtype=np.longdouble))
        if (abs(measured_source/denom-native["emitted_per_atom"])>1e-10
                or abs(float(np.sum(c*x,dtype=np.longdouble))/denom-native["stock_mass"])>1e-10
                or abs((1.-measured_corrected/denom)-native["global_mass"])>1e-10):
            raise ValueError(f"Delivered fields mismatch the independent native report at {path}")
        native=dict(**native, pc_photons=measured_source, pc_ionized_atoms=measured_corrected,
                    pc_remaining_photons=native["pending"],
                    accounting_counts_origin="Counts reconstructed from archived fields. Pending reservoir from native photon accounting.")
    elif (abs(native["pc_photons"]-measured_source)>1e-10*max(1.,measured_source)
          or abs(native["pc_ionized_atoms"]-measured_corrected)>1e-10*max(1.,measured_source)):
        raise ValueError(f"Native inventory mismatch at {path}")
    truth,finite_audit=solve(s,c,box_len=identity["L"],redshift=z,threads=threads)
    if teacher_path is not None:
        teacher_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("wb", dir=teacher_path.parent, delete=False) as f:
            np.save(f, truth, allow_pickle=False)
            stage=Path(f.name)
        stage.replace(teacher_path)
    periodic,periodic_audit=conservative.solve(s,c,box_len=identity["L"],threads=periodic_threads)
    methods={}
    for name,field in (("stock_ES",x),("global_budget_ES",corrected),("finite_PC",truth),("periodic",periodic)):
        methods[name]=statistics(field,c,s,truth)
        methods[name]["spectra"]=spectra(field,c,identity["L"])
    payload=dict(seed=seed,z=z,arm=arm,alpha=alpha,npz_sha256=digest,native_identity=identity,
                 emitted_per_H=float(s.sum(dtype=np.float64)/c.sum(dtype=np.float64)),
                 native_audit=native,finite_audit=finite_audit,
                 finite_xHI_raw_sha256=hashlib.sha256(np.ascontiguousarray(truth).view(np.uint8)).hexdigest(),
                 periodic_mixing=periodic_audit["final_mixing_fraction"],methods=methods)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile("w",dir=destination.parent,delete=False) as f:
        json.dump(payload,f,allow_nan=False)
        stage=Path(f.name)
    stage.replace(destination)
    print(f"Scored {path}: finite wall {finite_audit['elapsed_seconds']:.1f} s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields","--native",dest="native",type=Path,required=True,help="Parent of seed directories")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--save-teacher",type=Path,help="Optional destination for the exact finite teacher grids")
    parser.add_argument("--seeds",type=int,nargs="+",required=True)
    parser.add_argument("--redshifts",type=float,nargs="+",required=True)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--periodic-threads",type=int,default=1)
    args=parser.parse_args()
    for seed in args.seeds:
        for z in args.redshifts:
            for arm in ("original","matched"):
                for slope,alpha in (("falling",-.5),("rising",.5)):
                    path=args.native / f"seed{seed}" / f"z{z:g}" / f"{arm}_{slope}" / "fields.npz"
                    score_file(path,args.output,seed,z,arm,alpha,args.threads,args.periodic_threads,args.save_teacher)
