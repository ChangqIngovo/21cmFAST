"""Fit the N128 8/16-dose spatial and escape response on independently simulated training boxes."""
import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
from research.pc_analytic_emulator import late_candidate as ref
from research.pc_analytic_emulator.sweep_models import operator_models
from .common import finite, native_and_v2, native_record, paired_training
from .fidelity_runtime import neural_input


def fit(indices, path, threads):
    rows = [native_record(p,6.5) for p in indices]
    rows.sort(key=lambda r:int(r['seed']))
    seeds = [int(r['seed']) for r in rows]
    if len(set(seeds)) != len(seeds) or len(seeds)<2 or 95417 in seeds:
        raise ValueError('Use at least two different calibration seeds and keep the original regression separate')
    if path.exists():
        raise FileExistsError(path)
    rng = np.random.default_rng(70603)
    features, targets, weights, drift, records = [], [], [], [], []
    known_identity = None
    initial = set()
    for row in rows:
        identity, inputs, _, seed = native_and_v2(row)
        if known_identity is not None and identity!=known_identity:
            raise ValueError('Mixed native geometry, physics or frozen V2 implementation')
        known_identity = identity
        src,c,es = (inputs[k] for k in ('source','capacity','native_es_xHI'))
        target,reserve,ic = paired_training(row,inputs)
        if ic in initial:
            raise ValueError('Training indices share the same initial conditions')
        initial.add(ic)
        low = finite(inputs,6.5,8,threads)
        high = finite(inputs,6.5,16,threads)
        lo,hi = low['xHI'],high['xHI']
        denominator = high['unabsorbed']-low['unabsorbed']
        if abs(denominator)>1.e-8*c.sum():
            drift.append((reserve-high['unabsorbed'])/denominator)
        live = (lo>0.) | (hi>0.) | (target>0.)
        positive = np.flatnonzero(live)
        if not len(positive) or np.all(target==1):
            raise ValueError('A shape calibration epoch must be partially neutral')
        positive = rng.choice(positive, min(180000,len(positive)), replace=False)
        edge = np.flatnonzero((~live)&(uniform_filter(live.astype('f4'),3,mode='wrap')>0))
        edge = rng.choice(edge,min(20000,len(edge)),replace=False)
        ids = np.concatenate((positive,edge))
        mobility = .0003+.24*np.sqrt(hi*(1.-hi))+.2*np.abs(hi-lo)
        features.append(neural_input(src,c,es,lo,hi,ids))
        targets.append(((target-hi)/mobility).ravel()[ids])
        weights.append(mobility.ravel()[ids])
        records.append(dict(seed=seed,initial_conditions_sha256=ic,native_sha256=ref.sha(row['native']),
                            teacher_sha256=ref.sha(row['pc_teacher'])))
    x, y, w = (np.concatenate(q) for q in (features,targets,weights))
    center = np.average(x,weights=w,axis=0)
    scale = np.maximum(np.sqrt(np.average((x-center)**2,weights=w,axis=0)),.001)
    unit = max(float(np.average(abs(y),weights=w)),.0001)
    network = operator_models._train_mlp(operator_models._standardized(x,center,scale),
                        np.clip(y/unit,-20.,20.).astype('f4'),w.astype('f4'),'wavelet_mlp')
    # (1/16 - 1/32) / (1/8 - 1/16) is one half.
    beta = float(np.clip(np.median(drift),0.,.75)) if drift else .5
    ref.write_json(path,dict(schema='native128-b8-b16-mlp-1',identity=known_identity,train=records,
        doses=[8,16],target_doses=32,directions=96,geometry=[128,256.],
        shape=dict(reserve_drift=beta,field_drift=dict(center=center.tolist(),scale=scale.tolist(),
             unit=unit,layers=network['layers'])),training_redshift=6.5),immutable=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--indices',type=Path,required=True,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=32)
    args=parser.parse_args()
    fit(args.indices,args.output,args.threads)
