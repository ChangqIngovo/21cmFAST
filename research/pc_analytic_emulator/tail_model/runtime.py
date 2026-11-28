"""Serve or score a frozen terminal-field model."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import tempfile

import numpy as np
from research.pc_analytic_emulator import late_candidate as ref
from research.pc_analytic_emulator.sweep_models import inference, search
from . import survival


def load(path):
    model=ref.read(path)
    spatial=model['spatial']
    if (model['schema']!='late-tail-v1' or model['implementation']!=ref.sha(survival.__file__)
        or spatial['implementation']!=inference.version() or spatial['incumbent']['implementation']!=ref.code_version()
        or model['manifest_sha256']!=spatial['manifest_sha256'] or model['design_sha256']!=spatial['design_sha256']):
        raise ValueError('Terminal or base model provenance mismatch')
    return model


def serve(path,native,baseline,v2_release,z,output):
    model=load(path)
    parent=model['spatial']
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError(output)
    with ExitStack() as stack:
        if baseline is None:
            from highres_transfer import run_transfer
            directory=Path(stack.enter_context(tempfile.TemporaryDirectory()))
            run_transfer(v2_release,Path(native).parent,directory/'v2',redshift=z,box_len=parent['box_len'])
            baseline=directory/'v2/fields.npz'
        ident,inputs,base,seed=ref.snapshot(Path(native),Path(baseline),z=z,n=parent['dimension'],box=parent['box_len'])
        if ident!=parent['identity']:raise ValueError('Unmatched native settings, build, or v2 assets')
        emitted=survival.predict(model,inputs,base,z,parent['box_len'])
        temp=Path(stack.enter_context(tempfile.TemporaryDirectory(dir=output.parent)))/'prediction'
        temp.mkdir()
        fields=temp/'fields.npz'
        np.savez_compressed(fields,**inputs,**{k:emitted[k] for k in (*ref.FIELD_ARRAYS,*ref.SCALARS)})
        ledger=ref._saved_ledger(fields,inputs)
        if not ledger['passed']:raise FloatingPointError('Stored endpoint field violates photon budget')
        ref.write_json(temp/'report.json',dict(complete=True,method=model['name'],seed=seed,redshift=z,
                       teacher_calls_in_inference=0,model_sha256=ref.sha(path),field_sha256=ref.sha(fields),
                       saved_field_photon_ledger=ledger))
        temp.rename(output)


def evaluate(path,manifest,split,output):
    if split not in ('validation','regression','blind'):raise ValueError('Unknown scoring split')
    model=load(path)
    parent=model['spatial']
    _,records,design=ref.manifest_rows(manifest)
    same_fit = model['manifest_sha256']==ref.sha(manifest) and design==model['design_sha256']
    independent = model.get('independent_scores',{}).get(split,{})
    separate = (split=='blind' and independent.get('manifest_sha256')==ref.sha(manifest)
                and independent.get('design_sha256')==design)
    if not (same_fit or separate):
        raise ValueError('Scoring design must match the fit or an independent study frozen with the model')
    rows=[r for r in records if r['split']==split]
    expected={(r['seed'],r['redshift']) for r in rows}
    if not rows or len(rows)!=len(expected) or {r['seed'] for r in rows}&set(parent['training_seeds']):
        raise ValueError('Missing, duplicate or contaminated scoring rows')
    if separate and {s for s,z in expected}!=set(independent['seeds']):
        raise ValueError('Independent score seed mismatch')
    scores=[]
    for row in rows:
        inputs,base,truth=search.checked(row,parent['incumbent'])
        pred=survival.predict(model,inputs,base,row['redshift'],parent['box_len'])
        scores.append(dict(seed=row['seed'],redshift=row['redshift'],
                      baseline=search.metrics(inputs,truth,base,parent['box_len']),
                      candidate=search.metrics(inputs,truth,pred,parent['box_len'])))
    result=search.complete_report(search.assessment(scores,expected),scores,split,manifest,path,model)
    if separate:
        result.update(design_sha256=design,training_design_sha256=model['design_sha256'],
                      independent_score_predeclared=True)
    ref.write_json(output,result,immutable=True)
    return result['passed']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    verbs=parser.add_subparsers(dest='verb',required=True)
    p=verbs.add_parser('predict')
    for k in ('native','model','output'):p.add_argument('--'+k,required=True,type=Path)
    options=p.add_mutually_exclusive_group(required=True)
    for k in ('baseline','v2-release'):options.add_argument('--'+k,type=Path)
    p.add_argument('--redshift',required=True,type=float)
    e=verbs.add_parser('evaluate')
    for k in ('manifest','model','output'):e.add_argument('--'+k,type=Path,required=True)
    e.add_argument('--split',choices=('regression','blind','validation'),required=True)
    a=parser.parse_args()
    if a.verb=='predict':
        serve(a.model,a.native,a.baseline,a.v2_release,a.redshift,a.output)
        return 0
    return 0 if evaluate(a.model,a.manifest,a.split,a.output) else 2

if __name__=='__main__':raise SystemExit(main())
