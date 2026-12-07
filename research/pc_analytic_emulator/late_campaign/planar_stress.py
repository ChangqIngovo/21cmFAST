"""Independent late-stage synthetic test of the full PC solver and emulator.

Each realization has independent x-dependent density/source planes repeated
along y and z. These fields excite the lowest box modes with a small number
of independent coefficients. They test sensitivity to anisotropic islands;
they cannot validate a cosmological realization. The full, unmodified frozen
transport solver, v2 baseline and native-only candidate all use the target
three-dimensional grid. No 21cmFAST initial conditions are necessary.

Example (run under a compute-node allocation with the full PC source imported):

    python3 planar_stress.py --release /path/to/Gadi_PC_L256_Emulator_v2 \
        --adapter /path/to/Gadi_PC_L256_z20_to_3 --dimension 128 \
        --threads 32 --output ./planar_stress.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

from research.pc_analytic.solver import solve
from research.pc_analytic_emulator import late_candidate as candidate

TRAIN = (1921, 1922, 1923, 1924, 1925)
BLIND = (1935, 1936, 1937, 1938)
TRAIN_LOADS = (.87, .98, 1.08, 1.50)
BLIND_LOADS = (.90, .98, 1.08, 1.50)
BOX = 256.0
REDSHIFT = 6.5


def initial_profiles(seed, n, load):
    rng = np.random.default_rng(seed)
    contrast = gaussian_filter1d(rng.normal(size=n), n/35, mode="wrap")
    contrast /= contrast.std()
    scatter = gaussian_filter1d(rng.normal(size=n), n/18, mode="wrap")
    scatter /= scatter.std()
    atoms = np.exp(.18*contrast)
    atoms /= atoms.mean()
    photons = np.exp(.80*contrast + .32*scatter + .14*rng.normal(size=n))
    photons *= load / photons.mean()
    es = np.maximum(0, 1 - photons/atoms)
    # Discrete spherical tophat. At each x offset every contributing y,z
    # pair samples the same input value; sum their multiplicities exactly.
    for radius in (4.0, 8.0, 12.0, 16.6666667):
        r = radius / (BOX/n)
        offsets = np.arange(-int(r), int(r)+1)
        mask = (offsets[:,None,None]**2 + offsets[None,:,None]**2
                + offsets[None,None,:]**2 <= r**2)
        averaged = sum(w*np.roll(photons-atoms, dx) for dx,w in zip(offsets, mask.sum(axis=(1,2))))
        es[averaged >= 0] = 0.
    return photons, atoms, es


def cube(values):
    n = len(values)
    return np.broadcast_to(values[:,None,None], (n,n,n)).copy()


def full_fields(seed, n, load, threads, release):
    from highres_transfer import predict_transfer
    photons, atoms, es = map(cube, initial_profiles(seed, n, load))
    teacher = solve(photons, atoms, box_len=BOX, redshift=REDSHIFT,
                    nH_mean_comoving_cm3=2.06445302513783e-7, sigma_cm2=2.7173135802469135e-18,
                    directions=96, exposure_steps=32, threads=threads, boundary="source_periodic_cube",
                    transport_mode="characteristic", exhaustion_tolerance=1e-7,
                    batch_tail_tolerance=1e-4, max_sweeps=40_000)
    if not teacher["audit"]["complete"] or not teacher["audit"]["ledger_passed"]:
        raise ValueError("Incomplete photon-conserving reference")
    truth = 1 - teacher["ionized"]/atoms
    del teacher
    inputs = dict(source=photons, capacity=atoms, native_es_xHI=es)
    baseline, _ = predict_transfer(release, **inputs, redshift=REDSHIFT, box_len=BOX)
    return inputs, baseline, truth


def scores(field, truth, density):
    if not np.allclose(field, field[:,0:1,0:1], atol=1e-11, rtol=0):
        raise AssertionError("Broken planar symmetry in the predicted field")
    d = density[:,0,0] / density.mean()
    truth = truth[:,0,0]
    field = field[:,0,0]
    # Each represented shell has only the conjugate kx modes. Their shell
    # dilution and common volume normalization cancel in the power ratio.
    start, stop = 1, min(8, len(d)//2)
    modes = np.fft.rfft(d*truth)[start:stop]
    pred = np.fft.rfft(d*field)[start:stop]
    power = abs(modes)**2
    valid = power > 64*np.finfo(float).eps**2 * len(d)**2 * np.mean((d*truth)**2)
    ratio = abs(pred[valid])**2 / power[valid]
    return {"mass_xHI":float(np.mean(d*field)), "field_MAE":float(np.mean(abs(field-truth))),
            "active_low_k_shells":int(valid.sum()), "low_k_shells_over_1pct":int(np.count_nonzero(abs(ratio-1)>.01)),
            "fully_ionized":not np.any(field),
            "mean_absolute_shell_error":float(np.mean(abs(ratio-1))) if ratio.size else None,
            "max_absolute_shell_error":float(max(abs(ratio-1))) if ratio.size else None}


def aggregate(rows):
    partial = [r for r in rows if not r["teacher"]["fully_ionized"]]
    saturated = [r for r in rows if r["teacher"]["fully_ionized"]]
    summary = {"partially_neutral":len(partial), "saturated":len(saturated),
               "max_relative_ledger":max(r["candidate_relative_ledger"] for r in rows)}
    for method in ("v2","candidate"):
        cases = [r[method] for r in partial]
        defined = [c for c in cases if c["active_low_k_shells"]]
        summary[method] = {
            "missed_saturations":sum(not r[method]["fully_ionized"] for r in saturated),
            "false_saturations":sum(c["fully_ionized"] for c in cases),
            "partial_field_MAE_mean":float(np.mean([c["field_MAE"] for c in cases])) if cases else None,
            "partial_field_MAE_max":max((c["field_MAE"] for c in cases), default=None),
            "active_shells":sum(c["active_low_k_shells"] for c in defined),
            "shells_over_one_percent":sum(c["low_k_shells_over_1pct"] for c in defined),
            "worst_absolute_shell_error":max((c["max_absolute_shell_error"] for c in defined),default=None),
        }
    return summary


def experiment(n, generator):
    implementation = candidate.code_version()

    def train_snapshots():
        for seed in TRAIN:
            for load in TRAIN_LOADS:
                inputs, baseline, truth = generator(seed,n,load)
                yield inputs, baseline, truth, seed, REDSHIFT
                print(f"Train {seed} photons/atom={load:g}",flush=True)

    model = dict(schema=candidate.SCHEMA, dimension=n, box_len=BOX,
                 implementation=implementation, **candidate.fit_heads(train_snapshots(),BOX))
    report = {"scope":"Synthetic periodic planes; all directions and the full box light-path cap.",
              "box_len_cMpc":BOX, "redshift":REDSHIFT,"dimension":n,
              "training_seeds":list(TRAIN), "training_loads":list(TRAIN_LOADS),
              "blind_seeds":list(BLIND), "blind_loads":list(BLIND_LOADS),
              "endpoint_rule":model["budget"]["endpoint"], "implementation":implementation, "blind":[]}
    for seed in BLIND:
        for load in BLIND_LOADS:
            inp,base,truth = generator(seed,n,load)
            pred = candidate.predict(model,inp,base,redshift=REDSHIFT,box_len=BOX)
            cap=inp["capacity"]
            emitted=np.sum(inp["source"],dtype=np.longdouble)
            used=np.sum(np.multiply(cap,pred["xHII"],dtype=np.longdouble),dtype=np.longdouble)
            residual=float(abs(emitted-used-pred["predicted_unabsorbed_photons"])/emitted)
            if not np.isfinite(residual) or residual>1e-10:
                raise AssertionError(f"Failed candidate ledger {residual}")
            row = {"seed":seed, "photons_per_atom":load,
                   "teacher":scores(truth,truth,cap), "v2":scores(base["xHI"],truth,cap),
                   "candidate":scores(pred["xHI"],truth,cap),"candidate_relative_ledger":residual}
            report["blind"].append(row)
            print(f"Blind {seed} photons/atom={load:g}",flush=True)
    report["aggregate"] = aggregate(report["blind"])
    report["by_load"] = {str(load):aggregate([r for r in report["blind"] if r["photons_per_atom"]==load])
                         for load in BLIND_LOADS}
    if implementation != candidate.code_version():
        raise ValueError("Candidate implementation changed during the stress test")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--dimension",type=int,choices=(32,64,128),default=128)
    parser.add_argument("--threads",type=int,default=32)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0, str(args.adapter.resolve()))
    def generator(seed,n,load):
        return full_fields(seed,n,load,args.threads,args.release.resolve())
    candidate.write_json(args.output,experiment(args.dimension,generator),immutable=True)
