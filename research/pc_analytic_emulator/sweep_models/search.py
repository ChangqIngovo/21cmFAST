"""Train on assigned seeds, select on validation, and evaluate one frozen winner."""
import argparse
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
import tempfile

import numpy as np

from research.pc_analytic_emulator import late_candidate as ref
from . import inference as inf


POLICY = {
    "late_structure": "0 < teacher mass-weighted xHI <= 0.2",
    "rank": ["equal-seed late voxel MAE", "late mask disagreement", "late complex RMS", "worst active low-k power error", "name"],
    "eligibility": "Original photon, field, endpoint, every-active-shell and per-seed late non-regression checks; also every original-band shell within 1% for 0.02 <= teacher mass-weighted xHI <= 0.05.",
    "alternatives": "Test a local regression inventory and spatial inventories (full or 50% blend) on the lowest-MAE three, pairwise mixtures with the lowest-MAE eligible candidate, and the three lowest-MAE spatial fields with independent phase masks.",
}


def checked(row, incumbent):
    identity, inputs, base, truth = ref.labeled(row, incumbent["dimension"], incumbent["box_len"])
    if identity != incumbent["identity"]:
        raise ValueError("Snapshot native build or physics differs from the frozen fit")
    return inputs, base, truth


def training_examples(rows, incumbent):
    # Only partially neutral training fields are retained in memory for the spatial fits.
    examples = []
    for row in rows:
        if row["split"]!="train":
            continue
        inp, base, truth = checked(row,incumbent)
        cap = inp["capacity"]
        q = np.sum(base["xHI"]*cap)/np.sum(cap)
        if q < .30 and np.any(truth):
            examples.append((inp["source"],cap,inp["native_es_xHI"],base["xHI"],truth,row["redshift"],incumbent["box_len"]))
    if not examples:
        raise ValueError("Training split contains no partially neutral fields")
    return examples


def metrics(inputs, truth, prediction, box):
    return ref.score_snapshot(inputs["source"],inputs["capacity"],truth,prediction["xHI"],
                              box_len=box,unabsorbed_photons=prediction["predicted_unabsorbed_photons"],
                              predicted_xHII=prediction["xHII"])


def collect(models, rows, split):
    scored = {name:[] for name in models}
    incumbent = next(iter(models.values()))["incumbent"]
    for row in rows:
        if row["split"]!=split:
            continue
        inputs, base, truth = checked(row,incumbent)
        ctx = inf.Context(incumbent,inputs,base,row["redshift"],incumbent["box_len"])
        base_score = metrics(inputs,truth,base,ctx.box)
        ctx.prepare_comparison(models.values())
        common_score = None
        for name, model in models.items():
            if name == "frozen_v2":
                score = base_score
            elif common_score is not None and not ctx.w:
                score = common_score
            else:
                field = inf.predict(model,inputs,base,redshift=ctx.z,box_len=ctx.box,context=ctx)
                score = metrics(inputs,truth,field,ctx.box)
                if not ctx.w:
                    common_score = score
            scored[name].append(dict(seed=row["seed"],redshift=ctx.z,baseline=base_score,candidate=score))
    return scored


def assessment(cases, expected):
    summary = ref.summarize_snapshots(cases,expected_pairs=expected)
    tail = [r["candidate"]["bands"]["previous_physical_band"] for r in cases
            if .02<=r["candidate"]["teacher_xHI_mass"]<=.05]
    bad = sum(b["above_one_percent"] for b in tail)
    undefined = sum(b["undefined"] for b in tail)
    summary["transition_shells"] = dict(defined=sum(b["defined"] for b in tail),above_one_percent=bad,
                                       undefined=undefined,passed=not (bad or undefined))
    summary["passed"] = bool(summary["passed"] and summary["transition_shells"]["passed"])
    means = [v["means"] for v in summary["late_structure_by_seed"].values() if v["hard_snapshots"]]
    def equal_seed(name):
        return float(np.mean([x[name]["candidate"] for x in means])) if means else None
    summary["equal_seed_late"] = {name:equal_seed(name) for name in ("MAE","phase_disagreement","low_k_residual_rms")}
    return summary


def rank(name, summary):
    means = summary["equal_seed_late"]
    values = [means[k] for k in ("MAE","phase_disagreement","low_k_residual_rms")]
    values.append(summary["candidate"]["worst_active_low_k_error"])
    return tuple(float("inf") if x is None else x for x in values)+(name,)


def base_design(manifest, path):
    _, rows, design = ref.manifest_rows(manifest)
    incumbent = ref.load_model(path)
    ids = {s:{r["seed"] for r in rows if r["split"]==s} for s in ref.SPLITS}
    if (not ids["validation"] or set(incumbent["training_seeds"])!=ids["train"]
            or design!=incumbent["design_sha256"] or ref.sha(manifest)!=incumbent["manifest_sha256"]):
        raise ValueError("Model, development seeds and manifest differ")
    return incumbent,rows


def artifact(incumbent, parts, name, alt=None):
    return dict(schema=inf.SCHEMA,name=name,implementation=inf.version(),incumbent=incumbent,
                components=parts,weights=[1./len(parts)]*len(parts),alternative_inventory=alt,
                dimension=incumbent["dimension"],box_len=incumbent["box_len"],
                identity=incumbent["identity"],design_sha256=incumbent["design_sha256"],
                manifest_sha256=incumbent["manifest_sha256"],training_seeds=incumbent["training_seeds"])


def complete_report(summary, cases, split, manifest, path, model):
    return dict(summary,split=split,snapshots=cases,manifest_sha256=ref.sha(manifest),
                design_sha256=model["design_sha256"],model_sha256=ref.sha(path),
                frozen_before_scoring=True,used_for_model_selection=(split=="validation"),
                teacher_calls_in_inference=0)


def select(manifest, incumbent_path, output):
    output=Path(output)
    incumbent,rows=base_design(manifest,incumbent_path)
    expected={(r["seed"],r["redshift"]) for r in rows if r["split"]=="validation"}
    modules=inf.registry()
    identity=dict(incumbent_sha256=ref.sha(incumbent_path),manifest_sha256=ref.sha(manifest),
                  implementation=inf.version(),policy=POLICY,
                  declared_variants=list(inf.CONTROLS)+list(modules))
    ref.write_json(output/"protocol.json",identity,immutable=True)
    examples=training_examples(rows,incumbent)
    models={}
    batched={}
    for name in identity["declared_variants"]:
        part={"name":name}
        if name in modules:
            path=output/"fitted"/(name+".json")
            if path.exists():
                saved=ref.read(path)
                if saved["protocol_sha256"]!=ref.sha(output/"protocol.json"):
                    raise ValueError("Cached component belongs to a different experiment")
                part=saved["component"]
            else:
                mod=modules[name]
                if hasattr(mod,"fit_many") and name not in batched:
                    missing=[n for n in mod.variants() if not (output/"fitted"/(n+".json")).exists()]
                    batched.update(mod.fit_many(iter(examples),missing))
                part["parameters"]=batched.pop(name) if name in batched else mod.fit(iter(examples),name)
                ref.write_json(path,dict(protocol_sha256=ref.sha(output/"protocol.json"),component=part),immutable=True)
        models[name]=artifact(incumbent,[part],name)
        print("Fitted",name,flush=True)
    alt=inf.fit_inventory(examples)
    classifier=inf.phase.fit(iter(examples))
    del examples
    scores=collect(models,rows,"validation")
    summaries={name:assessment(data,expected) for name,data in scores.items()}
    ordered=sorted((n for n in models if n!="frozen_v2"),key=lambda n:rank(n,summaries[n]))
    top=ordered[:3]
    second={}
    for name in top:
        label=name+"+inventory"
        second[label]=artifact(incumbent,models[name]["components"],label,alt)
        label=name+"+spatial_inventory"
        second[label]=artifact(incumbent,models[name]["components"],label,{"mode":"spatial"})
        label=name+"+half_spatial_inventory"
        second[label]=artifact(incumbent,models[name]["components"],label,{"mode":"spatial","weight":.5})
    eligible_first=[n for n in ordered if summaries[n]["passed"]]
    mix=list(dict.fromkeys(top+eligible_first[:1]))
    for a,b in combinations(mix,2):
        label=a+"+"+b
        second[label]=artifact(incumbent,models[a]["components"]+models[b]["components"],label)
    best_mask=min(ordered,key=lambda n:(summaries[n]["equal_seed_late"]["phase_disagreement"]
                  if summaries[n]["equal_seed_late"]["phase_disagreement"] is not None else float("inf"),n))
    mask_heads={"learned_mask":{"kind":"classifier","parameters":classifier}}
    for name in dict.fromkeys(["incumbent",best_mask]):
        mask_heads["mask_"+name]={"kind":"regressor","component":models[name]["components"][0]}
    for name in top:
        for key,head in mask_heads.items():
            if head.get("component",{}).get("name")==name:
                continue
            label=name+"+"+key
            second[label]=dict(models[name],name=label,phase_head=head)
    second_scores=collect(second,rows,"validation")
    models.update(second)
    scores.update(second_scores)
    summaries.update({k:assessment(v,expected) for k,v in second_scores.items()})
    eligible=[n for n in models if summaries[n]["passed"]]
    winner=min(eligible,key=lambda n:rank(n,summaries[n])) if eligible else None
    result=dict(suitable=bool(eligible),winner=winner,policy=POLICY,protocol_sha256=ref.sha(output/"protocol.json"),
                development_seeds=sorted({s for s,_ in expected}),design_sha256=incumbent["design_sha256"],
                manifest_sha256=ref.sha(manifest),number_compared=len(models),
                candidates={k:dict(passed=v["passed"],late=v["equal_seed_late"],
                                  worst_active_shell=v["candidate"]["worst_active_low_k_error"],
                                  max_relative_photon_residual=v["candidate"]["max_relative_photon_residual"],
                                  transition_shells=v["transition_shells"],failed_snapshots=v["candidate"]["failed"],
                                  max_half_nyquist_extension=v["candidate"]["active_shells_by_band"]["extended_half_nyquist"]["worst"],
                                  late_structure_by_seed=v["late_structure_by_seed"]) for k,v in summaries.items()})
    if inf.version()!=identity["implementation"]:
        raise RuntimeError("Search implementation changed before the winner was frozen")
    if winner is not None:
        path=output/"winner.json"
        ref.write_json(path,models[winner],immutable=True)
        result["model_sha256"]=ref.sha(path)
        report=complete_report(summaries[winner],scores[winner],"validation",manifest,path,models[winner])
        ref.write_json(output/"validation.json",report)
    ref.write_json(output/"selection.json",result,immutable=True)
    return result


def evaluate(manifest, model_path, split, output):
    _,rows,design=ref.manifest_rows(manifest)
    model=inf.load(model_path)
    if model["design_sha256"]!=design or model["manifest_sha256"]!=ref.sha(manifest):
        raise ValueError("Evaluation design differs from development")
    if split not in ("regression","blind"):
        raise ValueError("Use an independent scoring split")
    expected={(r["seed"],r["redshift"]) for r in rows if r["split"]==split}
    if not expected or {s for s,_ in expected}.intersection(model["training_seeds"]):
        raise ValueError("Empty or contaminated evaluation split")
    cases=collect({model["name"]:model},rows,split)[model["name"]]
    result=complete_report(assessment(cases,expected),cases,split,manifest,model_path,model)
    ref.write_json(output,result)
    return result


def serve(path, native, baseline, v2_release, redshift, output):
    model=inf.load(path)
    output=Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        if baseline is None:
            from highres_transfer import run_transfer
            tmp=Path(stack.enter_context(tempfile.TemporaryDirectory()))
            run_transfer(v2_release,Path(native).parent,tmp/"v2",redshift=redshift,box_len=model["box_len"])
            baseline=tmp/"v2"/"fields.npz"
        identity, inp, base, seed=ref.snapshot(Path(native),Path(baseline),z=redshift,n=model["dimension"],box=model["box_len"])
        if model["identity"]!=identity:
            raise ValueError("Native/v2 settings differ from calibration")
        pred=inf.predict(model,inp,base,redshift=redshift,box_len=model["box_len"])
        tmp=Path(stack.enter_context(tempfile.TemporaryDirectory(dir=output.parent)))/"prediction"
        tmp.mkdir()
        fields=tmp/"fields.npz"
        np.savez_compressed(fields,**inp,**{k:pred[k] for k in (*ref.FIELD_ARRAYS,*ref.SCALARS)})
        ledger=ref._saved_ledger(fields,inp)
        if not ledger["passed"]:
            raise FloatingPointError("Saved field fails its photon ledger")
        ref.write_json(tmp/"report.json",dict(complete=True,method=model["name"],seed=seed,redshift=redshift,
                       model_sha256=ref.sha(path),field_sha256=ref.sha(fields),saved_field_photon_ledger=ledger,
                       teacher_calls_in_inference=0))
        tmp.rename(output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(required=True,dest="operation")
    select_p=sub.add_parser("select")
    for k in ("manifest","incumbent","output"):
        select_p.add_argument("--"+k,required=True,type=Path)
    evaluate_p=sub.add_parser("evaluate")
    for k in ("manifest","model","output"):
        evaluate_p.add_argument("--"+k,required=True,type=Path)
    evaluate_p.add_argument("--split",required=True,choices=("regression","blind"))
    p=sub.add_parser("predict")
    for k in ("native","model","output"):
        p.add_argument("--"+k,required=True,type=Path)
    options=p.add_mutually_exclusive_group(required=True)
    for k in ("baseline","v2-release"):
        options.add_argument("--"+k,type=Path)
    p.add_argument("--redshift",required=True,type=float)
    args=parser.parse_args()
    if args.operation=="select":
        return 0 if select(args.manifest,args.incumbent,args.output)["suitable"] else 2
    if args.operation=="evaluate":
        return 0 if evaluate(args.manifest,args.model,args.split,args.output)["passed"] else 2
    serve(args.model,args.native,args.baseline,args.v2_release,args.redshift,args.output)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
