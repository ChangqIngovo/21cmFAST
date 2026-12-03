"""Measure neutral-island recovery and paired power on complete, frozen realizations."""
import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


BAND = "previous_physical_band"
METHODS = ("frozen_v2", "wavelet_mlp", "scattering_mlp", "anchor_rank", "ordinal")
N_LOW_SHELLS = 8  # fixed by the 256 cMpc box and the archived physical band


def audit_spectra(m):
    """Use the existing paired Fourier modes for P(B) and P(B / <B>)."""
    qt, qp = m["teacher_xHI_mass"], m["prediction_xHI_mass"]
    scale = (qt / qp) ** 2 if qt > 0 and qp > 0 else None
    for band in m["bands"].values():
        values = []
        for shell in band["shells"]:
            raw = shell["signed_error"]
            value = None if scale is None or raw is None else (1. + raw) * scale - 1.
            shell["mass_normalized_signed_error"] = value
            if value is not None:
                values.append(abs(value))
        band["mass_normalized_defined"] = len(values)
        band["mass_normalized_max_abs_error"] = max(values, default=None)
        band["mass_normalized_above_one_percent"] = sum(e > .01 for e in values)
    low = m["bands"][BAND]
    m["raw_shells_pass"] = None if qt == 0 else bool(
        low["defined"] == N_LOW_SHELLS and low["undefined"] == 0 and low["above_one_percent"] == 0)
    m["mass_normalized_shells_pass"] = None if qt == 0 else bool(
        low["mass_normalized_defined"] == N_LOW_SHELLS and low["mass_normalized_above_one_percent"] == 0)
    if qt == 0:
        m["spectral_status"] = "zero_teacher_field"
    elif qp == 0:
        m["spectral_status"] = "zero_prediction_on_neutral_teacher"
    elif low["defined"] != N_LOW_SHELLS or low["undefined"]:
        m["spectral_status"] = "unresolved_teacher_low_k_power"
    else:
        m["spectral_status"] = "defined"


def support_metrics(inputs, truth, predicted):
    cut = 1.e-6
    supported = truth > cut
    visible = predicted > cut
    neutral = inputs["capacity"] * predicted
    mass = np.sum(neutral, dtype=np.float64)
    return dict(xHI_threshold=cut, teacher_cells=int(supported.sum()), predicted_cells=int(visible.sum()),
                predicted_neutral_mass_fraction_outside_teacher_support=(
                    float(np.sum(neutral, where=~supported, dtype=np.float64) / mass) if mass > 0 else None))


def assess(m, wavelet):
    """Require physically present cores to overlap. Do not treat empty masks as a perfect IoU."""
    core, old = m["cores_gt_0p9"], wavelet["cores_gt_0p9"]
    m["exact_endpoint_matches"] = ((m["teacher_nonzero_cells"] == 0) == (m["prediction_nonzero_cells"] == 0))
    late = m["teacher_xHI_mass"] <= .2
    m["core_overlaps_or_absent"] = (core["tp"] > 0 if core["teacher"] else core["predicted"] == 0) if late else None
    m["core_precision_recall_ge_90pct"] = None
    m["core_no_regression_vs_wavelet"] = None
    if late and core["teacher"]:
        m["core_precision_recall_ge_90pct"] = (core["precision"] is not None and core["precision"] >= .9 and core["recall"] >= .9)
        m["core_no_regression_vs_wavelet"] = core["recall"] >= old["recall"] and core["iou"] >= old["iou"]
    checks = dict(original_snapshot_contract=m["passed"], exact_endpoint=m["exact_endpoint_matches"],
                  raw_low_k=m["raw_shells_pass"], mass_normalized_low_k=m["mass_normalized_shells_pass"],
                  core_precision_and_recall_90pct=m["core_precision_recall_ge_90pct"],
                  core_overlap_or_absence=m["core_overlaps_or_absent"], core_no_regression=m["core_no_regression_vs_wavelet"])
    m["strict_failed_checks"] = [key for key, passed in checks.items() if passed is not None and not passed]
    m["strict_pass"] = not m["strict_failed_checks"]


def csv_row(case, name, m):
    c, band = m["cores_gt_0p9"], m["bands"][BAND]
    return dict(seed=case["seed"], z=case["z"], model=name, teacher_mass=m["teacher_xHI_mass"],
                predicted_mass=m["prediction_xHI_mass"], MAE=m["MAE"], phase_disagreement=m["phase_disagreement"],
                core_teacher=c["teacher"], core_predicted=c["predicted"], core_TP=c["tp"], core_FP=c["fp"], core_FN=c["fn"],
                core_IoU=c["iou"], core_precision=c["precision"], core_recall=c["recall"],
                nonzero_teacher=m["teacher_nonzero_cells"], nonzero_predicted=m["prediction_nonzero_cells"],
                max_xHI=m["max_predicted_xHI"], support_spill_mass_fraction=m["support"]["predicted_neutral_mass_fraction_outside_teacher_support"],
                low_k_complex_rms=m["low_k_residual_rms"], worst_low_k_fractional_error=band["max_abs_error"],
                worst_mass_normalized_low_k_fractional_error=band["mass_normalized_max_abs_error"],
                defined_shells=band["defined"], shells_over_1pct=band["above_one_percent"],
                mass_normalized_shells_over_1pct=band["mass_normalized_above_one_percent"], spectral_status=m["spectral_status"],
                raw_shells_pass=m["raw_shells_pass"], mass_normalized_shells_pass=m["mass_normalized_shells_pass"],
                core_precision_recall_ge_90pct=m["core_precision_recall_ge_90pct"],
                core_no_regression_vs_wavelet=m["core_no_regression_vs_wavelet"], exact_endpoint_matches=m["exact_endpoint_matches"],
                relative_ledger=m["relative_photon_residual"], strict_pass=m["strict_pass"],
                failed_checks="|".join(m["strict_failed_checks"]))


def write_csv(path, cases):
    rows = [csv_row(case, name, m) for case in cases for name, m in case["methods"].items()]
    with NamedTemporaryFile(mode="w", dir=path.parent, newline="", delete=False) as f:
        tmp = Path(f.name)
        try:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def summarize(cases, name):
    failed = [{"z": c["z"], "checks": c["methods"][name]["strict_failed_checks"]} for c in cases if not c["methods"][name]["strict_pass"]]
    fields = [c["methods"][name] for c in cases]
    partial = [m for m in fields if 0 < m["teacher_xHI_mass"] <= .2]
    cores = [m["cores_gt_0p9"] for m in partial if m["cores_gt_0p9"]["teacher"] > 0]
    def worst(key):
        return max((m["bands"][BAND][key] for m in fields if m["bands"][BAND][key] is not None), default=None)
    return dict(all_passed=bool(fields) and not failed, failed_epochs=failed, snapshots=len(fields),
                late_unsaturated=len(partial), late_core_bearing=len(cores), late_core_epochs_with_overlap=sum(c["tp"] > 0 for c in cores),
                late_core_epochs_passing_precision_recall_90pct=sum(m["core_precision_recall_ge_90pct"] is True for m in partial),
                minimum_late_core_IoU=min((c["iou"] for c in cores), default=None),
                minimum_late_core_recall=min((c["recall"] for c in cores), default=None),
                worst_low_k_fractional_error=worst("max_abs_error"),
                worst_mass_normalized_low_k_fractional_error=worst("mass_normalized_max_abs_error"),
                zero_teacher_snapshots=sum(m["teacher_saturated"] for m in fields),
                missed_saturation=sum(m["missed_saturation"] for m in fields), false_saturation=sum(m["false_saturation"] for m in fields),
                raw_shell_failed_epochs=sum(m["raw_shells_pass"] is False for m in fields),
                mass_normalized_shell_failed_epochs=sum(m["mass_normalized_shells_pass"] is False for m in fields))


def evaluate(root, seed):
    import experiment
    parents, weights, freeze = experiment.frozen(root)
    from island_runtime import model
    from verify_runtime import score as verification
    from research.pc_analytic_emulator import late_candidate as ref
    from research.pc_analytic_emulator.sweep_models import inference, search

    selection, selection_digest = None, None
    fit_digest = ref.sha(root / "models" / "freeze.json")
    if seed in experiment.BLIND:
        from island_runtime import select_candidate
        selection, selection_digest = select_candidate.verified(root)
        if selection["frozen_training_receipt_sha256"] != fit_digest:
            raise ValueError("Blind score and development selection use different weights")
    saved_methods = {freeze["primary"], freeze["ranking_ablation"]}
    if selection:
        saved_methods.update([selection["selected_model"], selection["selected_late_model"]])
    rows = experiment.records(root, seed)
    expected = (experiment.BLIND_EPOCHS if seed in experiment.BLIND else
                experiment.archive.COARSE if seed == experiment.prior.REGRESSION else list(experiment.prior.EPOCHS))
    initials = {r["initial_conditions_sha256"] for r in rows}
    if ([r["redshift"] for r in rows] != list(expected) or any(r["seed"] != seed for r in rows) or len(initials) != 1
            or initials.intersection(freeze["training_initial_conditions_sha256"].values()) or seed in freeze["training_seeds"]):
        raise ValueError(f"Incomplete or overlapping evaluation series for {seed}")
    incumbent = parents["wavelet_mlp"]["incumbent"]
    if set(parents) != {"wavelet_mlp", "scattering_mlp"} or any(p["incumbent"] != incumbent for p in parents.values()):
        raise ValueError("All methods must share the frozen v2 and incumbent inputs")
    out = root / "reports"
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for row in rows:
        z = row["redshift"]
        inputs, base, truth = search.checked(row, incumbent)
        ctx = inference.Context(incumbent, inputs, base, z, experiment.BOX)
        predictions = {"frozen_v2": base}
        for name in ("wavelet_mlp", "scattering_mlp"):
            predictions[name] = inference.predict(parents[name], inputs, base, redshift=z, box_len=experiment.BOX, context=ctx)
        for variant in ("anchor_rank", "ordinal"):
            predictions[variant] = model.predict(weights, inputs, base, predictions["wavelet_mlp"], z, experiment.BOX, variant=variant)
        # Gated models frequently return the exact same prediction object outside the late phase.
        # Score its FFTs once. Method-specific fields are attached to separate dictionaries.
        by_identity = {}
        metrics = {}
        for name, pred in predictions.items():
            if id(pred) not in by_identity:
                result = verification.diagnostics(inputs, truth, pred, experiment.BOX)
                result["support"] = support_metrics(inputs, truth, pred["xHI"])
                audit_spectra(result)
                by_identity[id(pred)] = result
            m = dict(by_identity[id(pred)])
            if name in saved_methods and z in (6.5, 6.25, 6.):
                path = root / "predictions" / f"seed{seed}" / f"z{z:g}" / (name + ".npz")
                verification.save_arrays(path, pred)
                m["saved_prediction"] = str(path.relative_to(root))
                m["saved_prediction_sha256"] = ref.sha(path)
            metrics[name] = m
        for m in metrics.values():
            assess(m, metrics["wavelet_mlp"])
        cases.append(dict(seed=seed, z=z, IC_sha256=row["initial_conditions_sha256"], fields_sha256=row["sha256"], methods=metrics))
        print(f"Scored seed={seed} z={z:g}", flush=True)
    report = dict(complete=True, seed=seed, role="prospective" if seed in experiment.BLIND else "previously inspected",
                  IC_sha256=next(iter(initials)), dimension=experiment.DIM, box_cMpc=experiment.BOX, observed_redshifts=list(expected),
                  frozen_training_receipt_sha256=fit_digest, primary=freeze["primary"],
                  selection_sha256=selection_digest, selected_model=selection["selected_model"] if selection else None,
                  selected_late_model=selection["selected_late_model"] if selection else None,
                  strict_summary={name: summarize(cases, name) for name in METHODS}, epochs=cases)
    write_csv(out / f"seed{seed}.csv", cases)
    ref.write_json(out / f"seed{seed}.json", report)
    print(json.dumps(report["strict_summary"][report["primary"]], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(77021, 95417, 88231, 88232))
    args = parser.parse_args()
    evaluate(args.root.resolve(), args.seed)
