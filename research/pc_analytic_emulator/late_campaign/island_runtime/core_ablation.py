"""Fit one unchanged ordinal objective at paired feature/weight settings and score entire histories."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

if __package__:
    from . import experiment
else:
    import experiment

experiment.prior.use_checkout()
from island_runtime import core_model, history_training, model, score
from verify_runtime import score as validation

archive = experiment.archive
VARIANTS = tuple(f"{features}_w{weight:g}" for features in core_model.FEATURE_SETS for weight in core_model.WEIGHTS)
METHODS = ("wavelet_mlp", "original_ordinal", "profile_only", *VARIANTS)
CONTENDERS = METHODS
SCHEMA = "global-neutral-weight-input-v1"


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def fit(core_root, source_root, wavelet, parent_seal):
    from research.pc_analytic_emulator.sweep_models import inference, search

    store = core_root / "models"
    receipt, path = store / "training.json", store / "heads.json"
    rows = [r for s in experiment.TRAIN for r in history_training.read_records(core_root, source_root, s)]
    ic = {str(r["seed"]): r["initial_conditions_sha256"] for r in rows}
    if (ic != parent_seal["training_initial_conditions_sha256"] or len(set(ic.values())) != len(experiment.TRAIN)
            or [(r["seed"], r["redshift"]) for r in rows]
            != [(s, z) for s in experiment.TRAIN for z in experiment.BLIND_EPOCHS]
            or any(r["split"] != "train" or r["initial_conditions_sha256"] != ic[str(r["seed"])] for r in rows)):
        raise ValueError("Unpaired training fields or incomplete full histories")
    design = dict(schema=SCHEMA, variants=list(VARIANTS), scope="all_epochs", phases=list(experiment.BLIND_EPOCHS),
                  fit_parent_sha256=archive.digest(source_root / "models" / "freeze.json"),
                  code_sha256=archive.digest(core_root / "code" / "sources.sha256"),
                  fields_signature=signature([(r["seed"], r["redshift"], r["sha256"]) for r in rows]),
                  initial_conditions=ic, training_rows=len(rows))
    archive.freeze(store / "design.json", design)
    if receipt.exists():
        expected = {"design_sha256": signature(design), "weights_sha256": archive.digest(path)}
        if archive.read(receipt) != expected:
            raise ValueError("Training receipt or frozen heads changed")
        return archive.read(path), expected["weights_sha256"]

    def examples():
        for row in rows:
            seed, z = row["seed"], row["redshift"]
            inputs, base, truth = search.checked(row, wavelet["incumbent"])
            anchor = inference.predict(wavelet, inputs, base, redshift=z, box_len=experiment.BOX)
            print(f"Fit input seed={seed} z={z:g}", flush=True)
            yield seed, z, inputs, base, anchor, truth

    heads = core_model.fit(examples(), box_len=experiment.BOX, scope="all_epochs")
    if set(heads["heads"]) != set(VARIANTS):
        raise ValueError("Missing or unexpected registered weight/input settings")
    # Canonicalise tuples in the learned profiles before an interrupted fit rechecks existing JSON.
    heads = json.loads(json.dumps(heads, allow_nan=False))
    archive.freeze(path, heads)
    stamp = archive.digest(path)
    archive.freeze(receipt, {"design_sha256": signature(design), "weights_sha256": stamp})
    return heads, stamp


def measure(inputs, truth, pred):
    m = validation.diagnostics(inputs, truth, pred, experiment.BOX)
    m["support"] = score.support_metrics(inputs, truth, pred["xHI"])
    score.audit_spectra(m)
    return m


def assess(m, wavelet):
    score.assess(m, wavelet)
    c = m["cores_gt_0p9"]
    core_ok = ((c["precision"] is not None and c["precision"] >= .9 and c["recall"] >= .9)
               if c["teacher"] else c["predicted"] == 0)
    m["all_epoch_core_pass"] = bool(core_ok)
    if not core_ok and m["core_precision_recall_ge_90pct"] is None and m["core_overlaps_or_absent"] is not False:
        m["strict_failed_checks"].append("all_epoch_core_precision_recall_or_absence")
    m["strict_pass"] = not m["strict_failed_checks"]


def score_epoch(row, wavelet, original, heads):
    from research.pc_analytic_emulator.sweep_models import inference, search

    z = row["redshift"]
    inputs, base, truth = search.checked(row, wavelet["incumbent"])
    anchor = inference.predict(wavelet, inputs, base, redshift=z, box_len=experiment.BOX)
    baseline = model.predict(original, inputs, base, anchor, z, experiment.BOX)
    wave = measure(inputs, truth, anchor)
    old = wave if baseline is anchor else measure(inputs, truth, baseline)
    fields = {"wavelet_mlp": dict(wave), "original_ordinal": dict(old)}
    for key, pred in core_model.predict_all(heads, inputs, base, anchor, z, experiment.BOX,
                                            variants=("profile_only", *VARIANTS)):
        fields[key] = dict(wave) if pred is anchor else measure(inputs, truth, pred)
        fields[key]["identical_to_wavelet"] = bool((pred["xHI"] == anchor["xHI"]).all())
    if set(fields) != set(METHODS):
        raise ValueError("Missing a prespecified model")
    for m in fields.values():
        assess(m, wave)
    return fields


def score_seed(core_root, archive_root, seed, wavelet, original, heads, stamp, seen, selection):
    rows = experiment.records(archive_root, seed)
    expected = (experiment.BLIND_EPOCHS if seed in experiment.BLIND else
                archive.COARSE if seed == experiment.prior.REGRESSION else list(experiment.prior.EPOCHS))
    ics = {r["initial_conditions_sha256"] for r in rows}
    if (len(ics) != 1 or seen & ics or any(r["seed"] != seed for r in rows)
            or [r["redshift"] for r in rows] != list(expected)):
        raise ValueError(f"Duplicate IC, unexpected seed or incomplete redshift history: {seed}")
    seen.update(ics)
    cases = []
    for row in rows:
        z = row["redshift"]
        identity = dict(seed=seed, z=z, IC_sha256=row["initial_conditions_sha256"],
                        fields_sha256=row["sha256"], weights_sha256=stamp, selection_sha256=selection)
        dest = core_root / "checkpoints" / f"seed{seed}" / f"z{z:g}.json"
        if dest.exists():
            case = archive.read(dest)
            if any(case.get(k) != v for k, v in identity.items()) or set(case["methods"]) != set(METHODS):
                raise ValueError(f"Changed paired input or model in checkpoint {dest}")
        else:
            case = dict(identity, methods=score_epoch(row, wavelet, original, heads))
            archive.freeze(dest, case)
        cases.append(case)
        print(f"Scored seed={seed} z={z:g}", flush=True)
    reports = core_root / "reports"
    reports.mkdir(exist_ok=True)
    score.write_csv(reports / f"seed{seed}.csv", cases)
    archive.freeze(reports / f"seed{seed}.json", dict(schema=SCHEMA, complete=True, seed=seed,
                   weights_sha256=stamp, selection_sha256=selection, IC_sha256=next(iter(ics)), epochs=cases))
    return cases


def summarize(by_seed, name):
    failures, unchanged_failures, mae, means = [], [], [], []
    raw, norm, pr, rc, iou = [], [], [], [], []
    epochs_with_cores, exact, fp, fn, tp = 0, 0, 0, 0, 0
    for seed, cases in by_seed.items():
        each = []
        for case in cases:
            z = case["z"]
            m = case["methods"][name]
            each.append(m["MAE"])
            mae.append((m["MAE"], seed, z))
            if not m["strict_pass"]:
                failures.append(dict(seed=seed, z=z, checks=m["strict_failed_checks"]))
                if m.get("identical_to_wavelet"):
                    unchanged_failures.append(dict(seed=seed, z=z))
            c = m["cores_gt_0p9"]
            tp += c["tp"]
            fp += c["fp"]
            fn += c["fn"]
            if c["teacher"]:
                epochs_with_cores += 1
                pr.append((c["precision"] or 0., seed, z))
                rc.append((c["recall"], seed, z))
                iou.append((c["iou"], seed, z))
            exact += int(not m["exact_endpoint_matches"])
            for vals, key in ((raw,"max_abs_error"), (norm,"mass_normalized_max_abs_error")):
                value = m["bands"][score.BAND][key]
                if value is not None:
                    vals.append((value,seed,z))
        means.append(fmean(each))

    def worst(vals, operator):
        if vals:
            value, seed, z = operator(vals)
            return dict(value=value, seed=seed, z=z)
        return None

    return dict(method=name, all_epochs_pass=not failures, failed_epochs=failures,
                inherited_wavelet_failures=unchanged_failures, epochs=sum(map(len, by_seed.values())),
                epochs_with_cores=epochs_with_cores, TP=tp, FP=fp, FN=fn, wrong_endpoints=exact,
                equal_seed_mean_MAE=fmean(means), worst_MAE=worst(mae,max), worst_raw=worst(raw,max),
                worst_normalized=worst(norm,max), minimum_core_precision=worst(pr,min),
                minimum_core_recall=worst(rc,min), minimum_core_IoU=worst(iou,min))


def ranking(reports):
    def key(item):
        # Max MAE across epochs leads among eligible models; simpler heads win exact ties.
        k, row = item
        count = len(row["failed_epochs"])
        return (count, row["worst_MAE"]["value"], row["equal_seed_mean_MAE"],
                (row["worst_raw"] or {"value": 0})["value"],
                (row["worst_normalized"] or {"value": 0})["value"],
                0 if k in ("wavelet_mlp", "profile_only") else 1 if k.startswith("compact8") else 2,
                0 if k == "original_ordinal" else 1, k)
    return [name for name, _ in sorted(reports.items(), key=key)]


def run(root, island):
    root, island = Path(root).resolve(), Path(island).resolve()
    parents, original, parent_seal = experiment.frozen(island)
    wavelet = parents["wavelet_mlp"]
    heads, stamp = fit(root, island, wavelet, parent_seal)
    seen = set(parent_seal["training_initial_conditions_sha256"].values())
    known = {s:score_seed(root, island, s, wavelet, original, heads, stamp, seen, None) for s in experiment.KNOWN}
    metrics = {n:summarize(known,n) for n in CONTENDERS}
    order = ranking(metrics)
    winner = order[0] if metrics[order[0]]["all_epochs_pass"] else None
    choice = root / "models" / "selection.json"
    archive.freeze(choice, dict(schema=SCHEMA, weights_sha256=stamp, ranking=order, selected_model=winner,
                                diagnostics=metrics, diagnostic_first=order[0], evaluation_used_in_selection=False,
                                reports_sha256={str(s):archive.digest(root / "reports" / f"seed{s}.json") for s in known}))
    # No validation on the two reserved realizations takes place before this decision is immutable.
    locked = archive.digest(choice)
    evaluation = {s:score_seed(root, island, s, wavelet, original, heads, stamp, seen, locked) for s in experiment.BLIND}
    results = {n:summarize(evaluation,n) for n in METHODS}
    insufficient = [s for s, cases in evaluation.items()
                    if not (any(0 < c["methods"]["wavelet_mlp"]["teacher_xHI_mass"] <= .2 and
                                c["methods"]["wavelet_mlp"]["cores_gt_0p9"]["teacher"] for c in cases)
                            and any(c["methods"]["wavelet_mlp"]["teacher_nonzero_cells"] == 0 for c in cases))]
    confirmed = winner if winner and not insufficient and results[winner]["all_epochs_pass"] else None
    summary = root / "reports" / "summary.json"
    archive.freeze(summary, dict(schema=SCHEMA, complete=True, selection_sha256=locked,
                   selected_model=winner, confirmed_all_epoch_model=confirmed,
                   development=metrics, evaluation=results, insufficient_late_coverage=insufficient,
                   evaluation_used_in_selection=False, eval_role="archived island-campaign seeds independent of fit",
                   evaluated_seeds=list(experiment.BLIND), epochs_per_evaluation_seed=len(experiment.BLIND_EPOCHS),
                   reports_sha256={str(s):archive.digest(root / "reports" / f"seed{s}.json") for s in (*known,*evaluation)}))
    print(f"Confirmed full-history model = {confirmed}; output {summary}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--island-root", type=Path, required=True)
    args = cli.parse_args()
    run(args.root, args.island_root)
