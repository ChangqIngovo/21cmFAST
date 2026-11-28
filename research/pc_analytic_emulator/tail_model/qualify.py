"""Require exact training endpoint/phase states before testing fresh prospective fields."""
import argparse
from pathlib import Path

import numpy as np

from research.pc_analytic_emulator import late_candidate as ref
from research.pc_analytic_emulator.sweep_models import inference, search
from . import survival
from . import search as terminal


def state(array):
    return bool(np.any(array)),bool(np.any(array>=.5))


def histories(records):
    return {(r['seed'],r['redshift'],r['split']):r.get('sha256',{}) for r in records if r['split'] in ('train','validation')}


def qualify(manifest,incumbent_path,spatial_search,tail_search,score_manifest,output):
    manifest,incumbent_path,spatial_search,tail_search,score_manifest,output=map(Path,(
        manifest,incumbent_path,spatial_search,tail_search,score_manifest,output))
    incumbent,spatial,rows=terminal.spatial_models(manifest,incumbent_path,spatial_search)
    _,new,design=ref.manifest_rows(score_manifest)
    prospective={r['seed'] for r in new if r['split']=='blind'}
    if (not prospective or prospective&{r['seed'] for r in rows} or histories(rows)!=histories(new)
            or any(set(v)!=set(('native','emulator','pc_teacher')) for v in histories(rows).values())):
        raise ValueError('New prospective seeds must be disjoint; training and validation fields must match by digest')
    selected=ref.read(tail_search/'selection.json')
    saved=ref.read(tail_search/'fitted.json')
    if (selected['manifest_sha256']!=ref.sha(manifest) or
            selected['protocol_sha256']!=ref.sha(tail_search/'protocol.json') or
            saved['protocol_sha256']!=selected['protocol_sha256']):
        raise ValueError('Original validation and fitted endpoint heads do not match')
    choices=terminal.configuration_names(spatial)
    eligible={n:choices[n] for n,r in selected['candidates'].items() if r['passed']}
    if not eligible:raise ValueError('No original eligibility checks passed')
    heads=saved['heads']
    protocol=dict(scoring_manifest_sha256=ref.sha(score_manifest),fitting_manifest_sha256=ref.sha(manifest),
            original_selection_sha256=ref.sha(tail_search/'selection.json'),seeds=sorted(prospective),
            requirement='Exact global saturation and neutral-phase presence on every training snapshot',
            known_configuration_names=sorted(eligible),source_sha256=ref.sha(__file__),
            field_source_sha256=ref.sha(survival.__file__),policy=search.POLICY)
    ref.write_json(output/'protocol.json',protocol,immutable=True)
    failures={n:[] for n in eligible}
    training=[r for r in rows if r['split']=='train']
    for r in training:
        inputs,base,truth=search.checked(r,incumbent)
        load,q=survival.region(inputs,base)
        observed=state(truth)
        originals={p for p,k,lim,g,c in eligible.values() if not (1<=load<terminal.LOAD_LIMIT and q<=lim)}
        ctx=inference.Context(incumbent,inputs,base,r['redshift'],incumbent['box_len'])
        ctx.prepare_comparison([spatial[p] for p in originals])
        states={p:state(inference.predict(spatial[p],inputs,base,redshift=ctx.z,box_len=ctx.box,context=ctx)['xHI'])
                for p in originals}
        descriptors=None
        for name,(parent,kind,limit,gain,cal) in eligible.items():
            if 1<=load<terminal.LOAD_LIMIT and q<=limit:
                key=kind,gain,cal
                if key not in states:
                    if descriptors is None:descriptors=survival.features(inputs,base)
                    coefficients,maxima=heads[kind]
                    field=survival.raw(coefficients,descriptors,truth.shape,gain,maxima if cal else None)
                    states[key]=state(1.-(1.-field))
                prediction=states[key]
            else:
                prediction=states[parent]
            if prediction!=observed:
                failures[name].append(dict(seed=r['seed'],redshift=r['redshift'],truth=observed,prediction=prediction))
    def rank(n):
        r=selected['candidates'][n];late=r['late']
        return late['MAE'],late['phase_disagreement'],late['low_k_residual_rms'],r['worst_active_shell'],n
    rank_order=sorted([n for n in failures if not failures[n]],key=rank)
    result=dict(suitable=bool(rank_order),number_compared=len(failures),number_eligible=len(rank_order),
                training_qualification_count=len(training),protocol_sha256=ref.sha(output/'protocol.json'),
                original_scoring_sha256=ref.sha(tail_search/'selection.json'),training_failures=failures,
                winner=rank_order[0] if rank_order else None,order=rank_order,model_sha256=None)
    if rank_order:
        n=rank_order[0]
        parent,kind,limit,gain,cal=choices[n]
        fit,maximum=heads[kind]
        model=dict(schema='late-tail-v1',name=n,spatial=spatial[parent],fit=fit,qmax=limit,gain=gain,load_max=terminal.LOAD_LIMIT,
                   maximum=maximum if cal else None,implementation=ref.sha(survival.__file__),
                   manifest_sha256=ref.sha(manifest),design_sha256=incumbent['design_sha256'],
                   known_training_endpoint_checks=len(training),training_qualification_design_sha256=ref.sha(output/'protocol.json'),
                   independent_scores={'blind':dict(seeds=sorted(prospective),manifest_sha256=ref.sha(score_manifest),design_sha256=design)})
        path=output/'winner.json'
        ref.write_json(path,model,immutable=True)
        result['model_sha256']=ref.sha(path)
    ref.write_json(output/'selection.json',result,immutable=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','incumbent','spatial-search','tail-search','score-manifest','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    decision=qualify(args.manifest,args.incumbent,args.spatial_search,args.tail_search,args.score_manifest,args.output)
    print(decision['number_eligible'],'eligible',decision['winner'],flush=True)
    raise SystemExit(0 if decision['suitable'] else 2)
