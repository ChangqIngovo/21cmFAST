"""Reproduce the paired N32 cell-weight and feature-count development experiment."""
import argparse
from pathlib import Path
from statistics import fmean

import numpy as np

from research.pc_analytic_emulator import late_candidate as ref
from research.pc_analytic_emulator.late_campaign.verify_runtime.score import diagnostics
from . import check_n32, core_model
from .score import BAND, audit_spectra


OTHER_COEVAL = (10., 9., 8., 7.5, 7.)


def score(seed, z, inputs, truth, pred):
    metrics = diagnostics(inputs, truth, pred, check_n32.BOX)
    audit_spectra(metrics)
    if not metrics["checks"]["photon_ledger"]:
        raise ValueError(f"Prediction violates photon conservation (seed={seed}, z={z:g})")
    band = metrics["bands"][BAND]
    return dict(z=z, input_kind=("coeval" if z in (*OTHER_COEVAL, 6.5, 6.) else "interpolated_native"),
                teacher_mass=metrics["teacher_xHI_mass"], predicted_mass=metrics["prediction_xHI_mass"],
                MAE=metrics["MAE"], cores=metrics["cores_gt_0p9"],
                nonzero_teacher=metrics["teacher_nonzero_cells"], nonzero_predicted=metrics["prediction_nonzero_cells"],
                raw_power_max=band["max_abs_error"], normalized_power_max=band["mass_normalized_max_abs_error"],
                low_k_complex_rms=metrics["low_k_residual_rms"], relative_ledger=metrics["relative_photon_residual"])


def summarize(rows):
    """Pool cell counts separately from equal-epoch metrics; reject spurious cores even on empty epochs."""
    cores = [r["cores"] for r in rows]
    positive = [c for c in cores if c["teacher"]]
    tp = sum(c["tp"] for c in cores)
    fp = sum(c["fp"] for c in cores)
    fn = sum(c["fn"] for c in cores)
    def worst(name):
        return max((r[name] for r in rows if r[name] is not None), default=None)
    return dict(snapshots=len(rows), core_bearing_epochs=len(positive), tp=tp, fp=fp, fn=fn,
                pooled_recall=tp / (tp + fn) if tp+fn else None,
                pooled_precision=tp / (tp + fp) if tp+fp else None,
                pooled_iou=tp / (tp+fp+fn) if tp+fp+fn else None,
                mean_recall_core_bearing=fmean(c["recall"] for c in positive) if positive else None,
                mean_iou_core_bearing=fmean(c["iou"] for c in positive) if positive else None,
                false_cores_on_empty_epochs=sum(c["fp"] for c in cores if c["teacher"] == 0),
                mean_MAE=fmean(r["MAE"] for r in rows),
                worst_raw_power=worst("raw_power_max"), worst_normalized_power=worst("normalized_power_max"),
                relative_ledger_max=worst("relative_ledger"),
                endpoint_mismatches=sum((r["nonzero_teacher"] == 0) != (r["nonzero_predicted"] == 0) for r in rows))


def evaluate(training, testing, train_ic, test_ic, *, scope="late",
             training_seed=check_n32.TRAIN, evaluation_seed=check_n32.EVALUATE):
    """Fit on one complete realization, freeze the heads, then evaluate the comparison."""
    if {training_seed, evaluation_seed} != {check_n32.TRAIN, check_n32.EVALUATE}:
        raise ValueError("Expected the two archived N32 realizations in opposite roles")
    if train_ic == test_ic:
        raise ValueError("The two N32 control realizations have identical initial conditions")
    examples = list(training)
    history = scope == "all_epochs"
    expected = list((*OTHER_COEVAL, *check_n32.EPOCHS) if history else check_n32.EPOCHS)
    if [(r[0], r[1]) for r in examples] != [(training_seed, z) for z in expected]:
        raise ValueError("Unexpected training realization or redshift coverage")
    weights = core_model.fit(iter(examples), box_len=check_n32.BOX, scope=scope)
    variants = (*weights["heads"], "profile_only")
    rows = {name: [] for name in variants}
    controls = {}
    if history:
        # Independently fit the earlier late-only Ordinal on its original redshift set.
        prior = check_n32.model.fit((r for r in examples if r[1] in check_n32.EPOCHS),
                                    box_len=check_n32.BOX)
        controls = {"wavelet_mlp": [], "previous_late_ordinal": []}
    for seed, z, inputs, base, anchor, truth in testing:
        if seed != evaluation_seed:
            raise ValueError("Unexpected evaluation realization")
        if history:
            old = check_n32.model.predict(prior, inputs, base, anchor, z, check_n32.BOX)
            if z in OTHER_COEVAL and not np.array_equal(old["xHI"], anchor["xHI"]):
                raise ValueError("Unexpected deployment change from the original late head")
            for name, field in (("wavelet_mlp", anchor), ("previous_late_ordinal", old)):
                controls[name].append(score(seed, z, inputs, truth, field))
        preds = core_model.predict_all(weights, inputs, base, anchor, z, check_n32.BOX, variants=variants)
        for name, pred in preds:
            rows[name].append(score(seed, z, inputs, truth, pred))
    if any([row["z"] for row in series] != expected for series in rows.values()):
        raise ValueError("Incomplete model evaluation")
    for ix in range(len(expected)):
        inventories = [series[ix]["predicted_mass"] for series in rows.values()]
        if max(inventories) - min(inventories) > 5.e-13:
            raise ValueError("Changing the cell-weight factor or inputs affected the neutral inventory")
    report = dict(schema="neutral-core-weight-n32-development-v1",
                evaluation_role="previously inspected development realization",
                training_seed=training_seed, evaluation_seed=evaluation_seed,
                training_initial_conditions_sha256=train_ic, evaluation_initial_conditions_sha256=test_ic,
                dimension=32, box_cMpc=check_n32.BOX, redshifts=expected,
                native_coeval_epochs=[*OTHER_COEVAL, 6.5, 6.] if history else [6.5, 6.], core_threshold_xHI=.9,
                exploratory_additional_weight_after_inspecting_development=.5,
                feature_sets=["full32", "compact8"], core_cell_weights=list(core_model.WEIGHTS),
                models={name: {"summary": summarize(series), "epochs":series} for name,series in rows.items()})
    if history:
        report.update(scope=scope, training_positive_snapshots=weights["positive_shape_snapshots"],
                      training_snapshots=weights["training_snapshots"], sampled_cells=weights["sampled_cells"],
                      sampled_highly_neutral_cells=weights["sampled_highly_neutral_cells"],
                      controls={name: {"summary": summarize(series), "epochs": series}
                                for name, series in controls.items()})
    return report


def add_coeval(controls, seed, release, expected_ic, cases):
    """Reuse sealed native and finite-teacher cubes at the five additional coeval epochs."""
    from highres_transfer import predict_transfer

    ledgers = []
    for z in OTHER_COEVAL:
        ic, native, receipt, truth = check_n32.native(controls, seed, z)
        directory = controls / f"seed{seed}_z{z:g}"
        record = receipt["record"]
        if (ic != expected_ic or not record["complete"] or (record["seed"], record["redshift"]) != (seed, z)
                or ref.sha(directory / "teacher.npz") != receipt["files"]["fields.npz"]):
            raise ValueError(f"Unpaired archived finite teacher at seed {seed}, z {z:g}")
        inputs = dict(source=native["source"], capacity=native["capacity"], native_es_xHI=native["native_es_xhi"])
        base, _ = predict_transfer(release, inputs["source"], inputs["capacity"], inputs["native_es_xHI"], z, check_n32.BOX)
        cases[z] = (inputs, {k: base[k] for k in (*ref.FIELD_ARRAYS, *ref.SCALARS)}, truth)
        ledgers.append(abs(record["photon_ledger"]["relative_photon_residual"]))
    return max(ledgers)


def paired_examples(seed, cases, wave):
    from research.pc_analytic_emulator.sweep_models import inference

    for z in sorted(cases, reverse=True):
        inputs, base, truth = cases[z]
        anchor = inference.predict(wave, inputs, base, redshift=z, box_len=check_n32.BOX)
        yield seed, z, inputs, base, anchor, truth


def run(controls, release, threads, output, scope="late", *, reverse_seeds=False):
    if threads < 1:
        raise ValueError("Expected a positive teacher thread count")
    if output.exists():
        raise FileExistsError(output)
    training_seed, evaluation_seed = check_n32.TRAIN, check_n32.EVALUATE
    if reverse_seeds:
        training_seed, evaluation_seed = evaluation_seed, training_seed
    train_ic, train, train_resid = check_n32.paired_cases(controls, training_seed, release, threads)
    wave = check_n32.original_wavelet(train, training_seed=training_seed)
    test_ic, test, test_resid = check_n32.paired_cases(controls, evaluation_seed, release, threads)
    if scope == "all_epochs":
        train_resid = max(train_resid, add_coeval(controls, training_seed, release, train_ic, train))
        test_resid = max(test_resid, add_coeval(controls, evaluation_seed, release, test_ic, test))
    report = evaluate(paired_examples(training_seed, train, wave), paired_examples(evaluation_seed, test, wave),
                      train_ic, test_ic, scope=scope, training_seed=training_seed, evaluation_seed=evaluation_seed)
    report["max_finite_teacher_ledger"] = max(train_resid, test_resid)
    ref.write_json(output, report, immutable=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--controls", required=True, type=Path)
    cli.add_argument("--v2-release", required=True, type=Path)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--scope", choices=("late", "all_epochs"), default="late")
    cli.add_argument("--reverse-seeds", action="store_true",
                     help="Refit all heads and the Wavelet parent on 2822, then score 2821")
    args = cli.parse_args()
    run(args.controls, args.v2_release, args.threads, args.output, args.scope,
        reverse_seeds=args.reverse_seeds)
