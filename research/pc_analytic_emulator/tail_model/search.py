"""Select endpoint corrections on an independent validation split and freeze one model."""
import argparse
from itertools import product
from pathlib import Path
import tempfile

import numpy as np

from research.pc_analytic_emulator import late_candidate as ref
from research.pc_analytic_emulator.sweep_models import inference, search
from . import survival

KINDS=('direct','quantized','environment')
MASS_LIMITS=(.00015,.001,.0035)
GAINS=(.85,.95,1.,1.05,1.15)
LOAD_LIMIT=1.6


def spatial_models(manifest, incumbent_path, previous):
    selection=ref.read(previous/'selection.json')
    provenance=ref.read(previous/'protocol.json')
    if (selection['manifest_sha256']!=ref.sha(manifest) or provenance['manifest_sha256']!=ref.sha(manifest)
            or provenance['incumbent_sha256']!=ref.sha(incumbent_path) or provenance['implementation']!=inference.version()
            or selection['protocol_sha256']!=ref.sha(previous/'protocol.json')):
        raise ValueError('Prior spatial search, model, code and requested manifest must match')
    incumbent,rows=search.base_design(manifest,incumbent_path)
    # These are the spatial-inventory configurations whose components and
    # projections can be reproduced from frozen, fitted numerical weights.
    viable=[]
    for label,summary in selection['candidates'].items():
        root, separator, mode=label.partition('+')
        if (separator and mode in ('spatial_inventory','half_spatial_inventory') and
                root in inference.registry() and (previous/'fitted'/(root+'.json')).exists() and
                summary['late']['MAE'] is not None):
            viable.append((summary['late']['MAE'],label,root,mode))
    models={}
    for _,name,root,mode in sorted(viable)[:4]:
        fitted=ref.read(previous/'fitted'/(root+'.json'))
        if fitted['protocol_sha256']!=ref.sha(previous/'protocol.json'):
            raise ValueError('Stored component is from another fit')
        alternative={'mode':'spatial'}
        if mode.startswith('half'):
            alternative['weight']=.5
        models[name]=search.artifact(incumbent,[fitted['component']],name,alternative)
    if not models:raise ValueError('The spatial sweep has no reproducible spatial-inventory candidate')
    return incumbent,models,rows


def configuration_names(spatial):
    configs={}
    for parent,kind,q,gain,cal in product(spatial,KINDS,MASS_LIMITS,GAINS,(False,True)):
        name=f"{parent}/{kind}/mass{q:g}/gain{gain:g}/"+('cal' if cal else 'raw')
        configs[name]=(parent,kind,q,gain,cal)
    return configs


def fit_heads(rows, incumbent):
    examples=[]
    maxima=[]
    for row in rows:
        if row['split']!='train':continue
        inputs,base,truth=search.checked(row,incumbent)
        load,q=survival.region(inputs,base)
        if not(1.<=load<LOAD_LIMIT and q<=.008):continue
        ids,x,upper=survival.features(inputs,base)
        examples.append((x,upper,truth.ravel()[ids]))
        maxima.append((x,upper,float(truth.max())))
    if not examples or not any(np.any(r[2]>0) for r in examples):
        raise ValueError('Training must include partially neutral terminal fields')
    fitted={}
    for kind in KINDS:
        p=survival.solve(examples,kind)
        fitted[kind]=(p,survival.fit_maximum(p,maxima))
    return fitted


def validation_case(row, incumbent, spatial, heads, box):
    inputs,base,truth=search.checked(row,incumbent)
    ctx=inference.Context(incumbent,inputs,base,row['redshift'],box)
    ctx.prepare_comparison(spatial.values())
    scores={label:search.metrics(inputs,truth,inference.predict(model,inputs,base,redshift=ctx.z,
                    box_len=ctx.box,context=ctx),box) for label,model in spatial.items()}
    load,q=survival.region(inputs,base)
    endpoints={}
    if 1.<=load<LOAD_LIMIT and q<=max(MASS_LIMITS):
        descriptors=survival.features(inputs,base)
        for (kind,(fit,maximum)),gain,cal in product(heads.items(),GAINS,(False,True)):
            new=survival.raw(fit,descriptors,truth.shape,gain,maximum if cal else None)
            out=survival.terminal_result(inputs,base,new)
            endpoints[(kind,gain,cal)]=search.metrics(inputs,truth,out,box)
    return search.metrics(inputs,truth,base,box),scores,endpoints,q


def select(manifest, incumbent_path, previous, output):
    manifest,incumbent_path,previous,output=map(Path,(manifest,incumbent_path,previous,output))
    incumbent,spatial,rows=spatial_models(manifest,incumbent_path,previous)
    vals=[row for row in rows if row['split']=='validation']
    expected={(r['seed'],r['redshift']) for r in vals}
    if not expected or {s for s,z in expected}&set(incumbent['training_seeds']):
        raise ValueError('Independent validation realizations are required')
    protocol=dict(manifest_sha256=ref.sha(manifest),prior_selection_sha256=ref.sha(previous/'selection.json'),
                  source_sha256=ref.sha(__file__),field_source_sha256=ref.sha(survival.__file__),
                  parents=list(spatial),training_seeds=incumbent['training_seeds'],validation_seeds=sorted({s for s,z in expected}),
                  kinds=KINDS,mass_limits=MASS_LIMITS,gains=GAINS,load_limit=LOAD_LIMIT,
                  calibration=['raw','isotonic'],policy=search.POLICY)
    ref.write_json(output/'protocol.json',protocol,immutable=True)
    frozen_heads=output/'fitted.json'
    if frozen_heads.exists():
        saved=ref.read(frozen_heads)
        if saved['protocol_sha256']!=ref.sha(output/'protocol.json'):raise ValueError('Stored fit protocol mismatch')
        heads=saved['heads']
    else:
        heads=fit_heads(rows,incumbent)
        ref.write_json(frozen_heads,dict(protocol_sha256=ref.sha(output/'protocol.json'),heads=heads),immutable=True)
    configs=configuration_names(spatial)
    scores={name:[] for name in configs}
    for row in vals:
        v2,parents,endpoints,q=validation_case(row,incumbent,spatial,heads,incumbent['box_len'])
        for name,(p,kind,limit,gain,cal) in configs.items():
            value=endpoints[(kind,gain,cal)] if endpoints and q<=limit else parents[p]
            scores[name].append(dict(seed=row['seed'],redshift=row['redshift'],baseline=v2,candidate=value))
    reports={name:search.assessment(cases,expected) for name,cases in scores.items()}
    eligible=[n for n,v in reports.items() if v['passed']]
    winner=min(eligible,key=lambda n:search.rank(n,reports[n])) if eligible else None
    chosen=dict(suitable=bool(winner),winner=winner,number_compared=len(configs),number_eligible=len(eligible),
                protocol_sha256=ref.sha(output/'protocol.json'),manifest_sha256=ref.sha(manifest),model_sha256=None,
                candidates={n:dict(passed=v['passed'],late=v['equal_seed_late'],failed=v['candidate']['failed'],
                      transition_shells=v['transition_shells'],worst_active_shell=v['candidate']['worst_active_low_k_error'])
                      for n,v in reports.items()})
    if winner:
        p,kind,limit,gain,cal=configs[winner]
        fit,maximum=heads[kind]
        model=dict(schema='late-tail-v1',name=winner,spatial=spatial[p],fit=fit,qmax=limit,gain=gain,load_max=LOAD_LIMIT,
                   maximum=maximum if cal else None,implementation=ref.sha(survival.__file__),
                   manifest_sha256=ref.sha(manifest),design_sha256=incumbent['design_sha256'])
        path=output/'winner.json'
        ref.write_json(path,model,immutable=True)
        chosen['model_sha256']=ref.sha(path)
        report=search.complete_report(reports[winner],scores[winner],'validation',manifest,path,model)
        ref.write_json(output/'validation.json',report,immutable=True)
    ref.write_json(output/'selection.json',chosen,immutable=True)
    return chosen


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','incumbent','previous-search','output'):parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    chosen=select(args.manifest,args.incumbent,args.previous_search,args.output)
    print(chosen['number_eligible'],'eligible of',chosen['number_compared'],'winner',chosen['winner'],flush=True)
    raise SystemExit(0 if chosen['suitable'] else 2)
