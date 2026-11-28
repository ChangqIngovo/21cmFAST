"""Apply the target-grid emulator to 35 frozen native coevals spanning redshift 20 to 3."""
import argparse
import csv
import fcntl
from pathlib import Path
import tempfile
import time
import numpy as np
from research.pc_analytic_emulator import late_candidate as ref
from research.pc_analytic_emulator.predict import _saved_ledger
from .common import finite, native_and_v2, native_record
from .fidelity_runtime import predict as spatial_prediction


def location(index,value):
    return (Path(index).parent/value).resolve()


def index_rows(index):
    rows = ref.read(index)
    zs = {float(r['redshift']) for r in rows}
    if len(rows)!=35 or len({int(r['seed']) for r in rows})!=1 or zs!={20.-.5*i for i in range(35)}:
        raise ValueError('Expected one complete index spanning redshift 20 to 3 in increments of 0.5')
    return sorted(rows,key=lambda r:-float(r['redshift']))


def exact_terminal(inputs, z, threads):
    exact = finite(inputs,z,32,threads)
    x=exact['xHI'];h=exact['xHII']
    audit=exact['audit']
    used = float(audit['absorbed'])
    maximum = min(float(audit['photon_total']),float(audit['atom_total']))
    prediction=dict(xHI=x,xHII=h,raw_xHI=x,raw_xHII=h,latent_xHII=h,
                predicted_absorbed_photons=used,predicted_unabsorbed_photons=exact['unabsorbed'],
                absorption_efficiency=used/maximum if maximum>0 else 1.)
    return prediction, audit


def infer(model, inputs, baseline, z, threads):
    if threads<1 or not 3.<=z<=20.:
        raise ValueError('Invalid redshift or thread count')
    if model['schema']!='native128-b8-b16-mlp-1' or model['doses']!=[8,16] or model['target_doses']!=32:
        raise ValueError('Unsupported calibration')
    src,atoms,es = (inputs[name] for name in ('source','capacity','native_es_xHI'))
    native_mass=float(np.average(es,weights=atoms))
    near_endpoint = (src.sum(dtype=np.longdouble)>=atoms.sum(dtype=np.longdouble) and
                     native_mass<=.02536870445869864)
    audit=dict(branch='frozen_v2',target_solver_calls=0,reduced_transport=[])
    if near_endpoint:
        predicted=None
    elif z<=6.5:
        low=finite(inputs,z,8,threads)
        high=finite(inputs,z,16,threads)
        predicted=spatial_prediction(model['shape'],src,atoms,es,low,high,z,256.)
        audit.update(branch='learned_8_16',reduced_transport=[low['audit'],high['audit']])
    else:
        predicted=baseline
    if predicted is None or not np.any(predicted['xHI']):
        # Recompute even a model that claims zero at every point. A small global residual
        # or a closed scalar ledger cannot establish the last island has disappeared.
        predicted,exact=exact_terminal(inputs,z,threads)
        audit.update(branch='exact_terminal',target_solver_calls=1,terminal_transport=exact)
    return predicted,audit


def run(model_path, index, destination, threads):
    model=ref.read(model_path); model_sha=ref.sha(model_path)
    epoch_list=index_rows(index)
    if int(epoch_list[0]['seed']) in {int(r['seed']) for r in model['train']}:
        raise ValueError('The evaluation seed is also present in the calibration')
    destination.mkdir(parents=True,exist_ok=True)
    index_hash=ref.sha(index)
    with (destination/'series.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        all_rows=[]
        initials=set()
        for epoch in epoch_list:
            z=float(epoch['redshift']);seed=int(epoch['seed'])
            row=native_record(index,z)
            record=ref.read(row['emulator'].parent.parent/'paired_inputs.json')
            ic=record['initial_conditions_sha256'];initials.add(ic)
            if ic in {r['initial_conditions_sha256'] for r in model['train']}:
                raise ValueError('The evaluation and calibration share initial conditions')
            if len(initials)>1 or not isinstance(ic,str) or len(ic)!=64:
                raise ValueError('The grid sequence changes initial conditions')
            ndigest, bdigest=(ref.sha(row[k]) for k in ('native','emulator'))
            nmeta=ref.sha(row['native'].with_name('native.json'))
            fingerprint=dict(seed=seed,redshift=z,model_sha256=model_sha,native_sha256=ndigest,
                            v2_sha256=bdigest,native_meta_sha256=nmeta,initial_conditions_sha256=ic)
            output=destination/f'z{z:g}'; field=output/'fields.npz'
            if output.exists():
                result=ref.read(output/'report.json')
                if not result.get('complete') or any(result.get(k)!=v for k,v in fingerprint.items()) or result['field_sha256']!=ref.sha(field):
                    raise ValueError(f'Different or interrupted result at {output}')
            else:
                identity,inputs,base,_=native_and_v2(row)
                if identity!=model['identity']:
                    raise ValueError('Calibration and target simulation do not share the same physics and native build')
                start=time.perf_counter()
                p,detail=infer(model,inputs,base,z,threads)
                elapsed=time.perf_counter()-start
                with tempfile.TemporaryDirectory(dir=destination) as folder:
                    tmp=Path(folder)/'finished';tmp.mkdir()
                    cache=tmp/'fields.npz'
                    np.savez_compressed(cache,**inputs,**{k:p[k] for k in (*ref.FIELD_ARRAYS,*ref.SCALARS)})
                    ledger=_saved_ledger(cache,inputs)
                    if not ledger['passed']:
                        raise ArithmeticError('Stored field fails its photon balance')
                    result=dict(complete=True,field_sha256=ref.sha(cache),runtime_s=elapsed,
                            neutral_volume=float(np.mean(p['xHI'])),neutral_mass=float(np.average(p['xHI'],weights=inputs['capacity'])),
                            positive_cells=int(np.count_nonzero(p['xHI'])),saved_ledger=ledger,**detail,**fingerprint)
                    ref.write_json(tmp/'report.json',result)
                    tmp.rename(output)
            all_rows.append(result)
            print(f'z={z:g} {result["branch"]} mass={result["neutral_mass"]:.8g}',flush=True)
        names=['seed','redshift','branch','neutral_volume','neutral_mass','positive_cells','runtime_s','target_solver_calls']
        tmp=destination/'history.csv.tmp'
        with tmp.open('w',newline='') as f:
            writer=csv.DictWriter(f,names,extrasaction='ignore');writer.writeheader();writer.writerows(all_rows)
        tmp.replace(destination/'history.csv')
        ref.write_json(destination/'summary.json',dict(complete=True,model_sha256=model_sha,index_sha256=index_hash,
             seed=seed,redshifts=35,box_len_cMpc=256.,dimension=128,initial_conditions_sha256=next(iter(initials)),
             target_solver_calls=sum(r['target_solver_calls'] for r in all_rows),
             reduced_solver_calls=sum(len(r['reduced_transport']) for r in all_rows),
             max_ledger=max(r['saved_ledger']['relative_photon_residual'] for r in all_rows)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('model','index','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--threads',type=int,default=32)
    opt=parser.parse_args()
    run(opt.model,opt.index,opt.output,opt.threads)
