"""Compare signed native-to-PC corrections and independently estimated photon budgets."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import numpy as np

from research.pc_analytic_emulator.late_campaign.island_runtime import correction_budget, residual_amplitude, residual_gain, residual_model
from research.pc_analytic_emulator.late_campaign.island_runtime.score import audit_spectra
from research.pc_analytic_emulator.late_campaign.island_runtime.correction_predict import checked_budget, mass, reconstruct
from research.pc_analytic_emulator.late_campaign.island_runtime import correction_power
from research.pc_analytic_emulator import late_validation
from research.pc_analytic_emulator.late_campaign.verify_runtime.score import mask_counts


def check_split(train, evaluation, expected):
    seen, ics, seeds = set(), {}, {}
    for split, rows in (("train", train), ("evaluation", evaluation)):
        if not rows:
            raise ValueError(f"Empty {split} split")
        for row in rows:
            s, z = int(row["seed"]), float(row["redshift"])
            if not np.isfinite(z) or z < 0 or (s, z) in seen:
                raise ValueError(f"Duplicate or invalid seed/redshift {s}, {z}")
            seen.add((s, z))
            ic = row.get("initial_conditions_sha256")
            if seeds.setdefault(s, (ic, split)) != (ic, split):
                raise ValueError(f"Inconsistent initial conditions or seed reused across splits: {s}")
            if ic is not None and ics.setdefault(ic, s) != s:
                raise ValueError(f"Multiple seeds share initial conditions {ic}")
    observed = {}
    for row in evaluation:
        observed.setdefault(int(row["seed"]), []).append(float(row["redshift"]))
    if expected is not None and ({s: sorted(z) for s, z in observed.items()} !=
                                 {int(s): sorted(z) for s, z in expected.items()}):
        raise ValueError("Missing or unexpected evaluation redshifts")
    return {s: sorted(z, reverse=True) for s, z in observed.items()}


def core_ranking(truth, predicted):
    """Expected recall selecting the top K predicted cells, with proportional credit for ties.

    K comes from the reference during evaluation only. Threshold recall is recorded separately.
    """
    core = truth > .9
    k = int(np.count_nonzero(core))
    if k == 0:
        return None, None
    cut = np.partition(predicted.ravel(), predicted.size-k)[predicted.size-k]
    above, tied = predicted > cut, predicted == cut
    ties = int(np.count_nonzero(tied))
    take_fraction = (k - np.count_nonzero(above)) / ties
    return float((np.count_nonzero(above & core) + take_fraction*np.count_nonzero(tied & core)) / k), ties


def score(native, src, cap, truth, pred, upper, budget, box, *, charged, include_shells=False):
    shape = cap.shape
    if (len(shape) != 3 or len(set(shape)) != 1 or shape[0] < 8
            or any(a.shape != shape or not np.isfinite(a).all() for a in (native, src, cap, truth, pred, upper))
            or cap.min() <= 0 or src.min() < 0
            or any(a.min() < 0 or a.max() > 1 for a in (native, truth, pred, upper))):
        raise ValueError("Invalid native, budget, teacher, or prediction arrays")
    dy = truth - native
    error = pred - truth
    mae = float(np.mean(abs(error)))
    native_mae = float(np.mean(abs(dy)))
    result = dict(MAE=mae, native_MAE=native_mae,
                  correction_fraction_recovered=(1-mae/native_mae) if native_mae else None,
                  teacher_mass=mass(truth, cap), predicted_mass=mass(pred, cap),
                  signed_mass_error=mass(error, cap),
                  max_above_local_bound=float(max(0., np.max(pred-upper))),
                  phase_disagreement=float(np.mean((pred >= .5) != (truth >= .5))),
                  false_saturation=bool(np.any(truth) and not np.any(pred)),
                  missed_saturation=bool(not np.any(truth) and np.any(pred)))
    # Correct sign and conditional MAE in both physical directions. Keep tiny float noise out of the masks.
    for direction, mask in (("increase", dy > 1.e-6), ("decrease", dy < -1.e-6)):
        result[direction+"_cells"] = int(np.count_nonzero(mask))
        result[direction+"_MAE"] = float(np.mean(abs(error[mask]))) if mask.any() else None
        result[direction+"_correct_sign_fraction"] = (
            float(np.mean(np.sign(pred[mask]-native[mask]) == np.sign(dy[mask]))) if mask.any() else None)
    core = mask_counts(truth, pred, core=True)
    result.update({"core_"+k:v for k,v in core.items()})
    result["core_topK_recall"], result["core_topK_boundary_ties"] = core_ranking(truth, pred)
    bands = late_validation._spectra(pred, truth, cap, box)
    spectral = dict(teacher_xHI_mass=result["teacher_mass"], prediction_xHI_mass=result["predicted_mass"], bands=bands)
    audit_spectra(spectral)
    if include_shells:
        result["spectral_shells"] = [dict(band=name, **s) for name, b in bands.items() for s in b["shells"]]
    band = bands[late_validation.BANDS[0]]
    result.update(low_k_defined=band["defined"], low_k_undefined=band["undefined"],
                  low_k_above_one_percent=band["above_one_percent"],
                  worst_low_k_fractional_error=band["max_abs_error"],
                  low_k_complex_rms=band["complex_residual_rms_over_neutral_rms"],
                  normalized_low_k_defined=band["mass_normalized_defined"],
                  normalized_low_k_above_one_percent=band["mass_normalized_above_one_percent"],
                  worst_normalized_low_k_fractional_error=band["mass_normalized_max_abs_error"],
                  low_k_spectral_status=spectral["spectral_status"],
                  all_raw_low_k_within_one_percent=spectral["raw_shells_pass"],
                  all_normalized_low_k_within_one_percent=spectral["mass_normalized_shells_pass"])
    for field, key in (("signed_error", "low_k_above_five_percent"),
                       ("mass_normalized_signed_error", "normalized_low_k_above_five_percent")):
        result[key] = sum(s[field] is not None and abs(s[field]) > correction_power.POWER_TOL
                          for s in band["shells"])
    raw, normalized = correction_power.five_percent(result)
    result.update(all_raw_low_k_within_five_percent=raw,
                  all_normalized_low_k_within_five_percent=normalized)
    result["relative_ledger"] = None
    if charged and budget is not None:
        emitted = np.sum(src, dtype=np.longdouble)
        absorbed = np.sum(np.multiply(cap, 1.-pred, dtype=np.longdouble))
        residual = abs(emitted - np.longdouble(budget) - absorbed)
        # At zero source the exact absolute ledger can be checked directly.
        result["relative_ledger"] = float(residual/emitted) if emitted else (0. if residual == 0 else None)
        result["ledger_passed"] = bool(residual <= late_validation.LEDGER_TOL * emitted)
    else:
        result["ledger_passed"] = None
    return result


def write_atomic(dest, emit):
    with NamedTemporaryFile(mode="w", dir=dest.parent, newline="", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            emit(stream)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(dest, obj):
    write_atomic(dest, lambda f: json.dump(obj, f, allow_nan=False, indent=2))


def run(train_rows, eval_rows, load, out, *, box_len=256., samples_per_snapshot=16384, seed=421,
        expected_eval=None, budget_label="frozen_v2", native_physics_identity=None):
    """load(row) -> native xHI, source, capacity, teacher xHI, baseline xHI, independently predicted unabsorbed count."""
    from research.pc_analytic_emulator.late_candidate import local_bound

    def by_seed_redshift(r):
        return r["seed"], -r["redshift"]
    train, evaluation = sorted(train_rows, key=by_seed_redshift), sorted(eval_rows, key=by_seed_redshift)
    coverage = check_split(train, evaluation, expected_eval)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    methods = ("native_es", "native_budget_only", "signed_correction", "calibrated_correction",
               "amplitude_correction", "native_learned_budget", "calibrated_learned_budget", "amplitude_learned_budget")
    if budget_label in methods:
        raise ValueError("Baseline label collides with a model name")
    if (out/"summary.json").exists():
        raise FileExistsError(f"Completed experiment already exists: {out}")
    model = residual_model.fit((load(row)[:4] for row in train),
                               samples_per_snapshot=samples_per_snapshot, seed=seed)
    gain_model = residual_gain.fit((load(row)[:5] for row in train),
                                  samples_per_snapshot=samples_per_snapshot, seed=seed)
    amplitude = residual_amplitude.fit((load(row)[:5] for row in train))
    budget_model = correction_budget.fit((*load(row)[:5], row["seed"]) for row in train)
    artifact = dict(schema="pc-native-correction-1", box_cMpc=box_len, dimension=model["shape"][0],
                    frozen_budget_source=budget_label, training_seeds=sorted({r["seed"] for r in train}),
                    native_physics_identity=native_physics_identity, budget_model=budget_model,
                    models={"signed_correction":model, "calibrated_correction":gain_model, "amplitude_correction":amplitude})
    save_json(out/"model.json", artifact)
    results = []
    for row in evaluation:
        s, z = int(row["seed"]), float(row["redshift"])
        native, src, cap, truth, frozen, unabsorbed = load(row)
        upper = local_bound(src, cap, z, box_len)
        target = checked_budget(src, cap, frozen, unabsorbed)
        new_target, reserve = correction_budget.predict(budget_model, native, src, cap, frozen, unabsorbed, upper)
        for name, target_mass, saved_reserve in (
                ("native_es", None, None), (budget_label, target, unabsorbed),
                ("native_budget_only", target, unabsorbed), ("signed_correction", target, unabsorbed),
                ("calibrated_correction", target, unabsorbed), ("amplitude_correction", target, unabsorbed),
                ("native_learned_budget", new_target, reserve),
                ("calibrated_learned_budget", new_target, reserve), ("amplitude_learned_budget", new_target, reserve)):
            if name == "native_es":
                field = native
            elif name == budget_label:
                field = frozen
            elif name in ("native_budget_only", "native_learned_budget"):
                field = residual_model.project_mass(native, cap, target_mass, upper=upper)
            else:
                field = reconstruct(artifact, name, native, src, cap, frozen, target_mass, upper)
            values = score(native, src, cap, truth, field, upper, saved_reserve, box_len, charged=name != "native_es")
            results.append(dict(seed=s, z=z, dimension=len(cap), method=name, target_mass=target_mass,
                                predicted_unabsorbed_photons=None if saved_reserve is None else float(saved_reserve),
                                **values))
        print(f"Correction comparison seed={s}, z={z:g}", flush=True)

    def write_csv(f):
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    write_atomic(out/"rows.csv", write_csv)
    summary = {}
    frozen_mae = {(r["seed"],r["z"]):r["MAE"] for r in results if r["method"] == budget_label}
    for method in dict.fromkeys(r["method"] for r in results):
        subset = [r for r in results if r["method"] == method]
        worst = max(subset, key=lambda r:r["MAE"])
        summary[method] = dict(
            equal_seed_mean_MAE=float(np.mean([np.mean([r["MAE"] for r in subset if r["seed"] == s]) for s in coverage])),
            worst_MAE={"seed":worst["seed"], "z":worst["z"], "value":worst["MAE"]},
            false_saturations=sum(r["false_saturation"] for r in subset),
            missed_saturations=sum(r["missed_saturation"] for r in subset),
            teacher_cores_missed_all=[(r["seed"], r["z"]) for r in subset if r["core_teacher"] and not r["core_tp"]],
            epoch_core_precision_or_recall_below_90pct=[(r["seed"],r["z"]) for r in subset
                if (r["core_teacher"] and ((r["core_precision"] or 0.) < .9 or (r["core_recall"] or 0.) < .9))
                or (not r["core_teacher"] and r["core_predicted"])],
            worst_core_recall_where_defined=min((r["core_recall"] for r in subset if r["core_recall"] is not None),
                                                default=None),
            worst_core_IoU_where_defined=min((r["core_iou"] for r in subset if r["core_iou"] is not None),
                                             default=None),
            epochs_MAE_above_frozen=[(r["seed"], r["z"]) for r in subset
                                     if r["MAE"] > frozen_mae[r["seed"],r["z"]] + 1.e-14],
            ledger_failures=[(r["seed"],r["z"]) for r in subset if r["ledger_passed"] is False],
            ledger_defined=sum(r["ledger_passed"] is not None for r in subset),
            defined_low_k_shells_over_1pct=sum(r["low_k_above_one_percent"] for r in subset),
            undefined_low_k_shells=sum(r["low_k_undefined"] for r in subset),
            normalized_defined_low_k_shells_over_1pct=sum(r["normalized_low_k_above_one_percent"] for r in subset),
            defined_low_k_shells_over_5pct=sum(r["low_k_above_five_percent"] for r in subset),
            normalized_defined_low_k_shells_over_5pct=sum(r["normalized_low_k_above_five_percent"] for r in subset),
            epochs_failing_raw_low_k=[(r["seed"],r["z"]) for r in subset if r["all_raw_low_k_within_five_percent"] is False],
            epochs_failing_normalized_low_k=[(r["seed"],r["z"]) for r in subset if r["all_normalized_low_k_within_five_percent"] is False])
    report = dict(complete=True, status="experimental_comparison", promoted=False, training_seeds=sorted({r["seed"] for r in train}), evaluation_epochs=coverage,
                  low_k_power_fractional_tolerance=correction_power.POWER_TOL,
                  low_k_power_assessment=correction_power.assess_rows(results),
                  split_checks_include_ic_hash=all(bool(r.get("initial_conditions_sha256")) for r in train+evaluation),
                  expected_evaluation_epochs_checked=expected_eval is not None,
                  full_range_z20_to_3_by_seed={s:all(z in zs for z in np.arange(3.,20.5,.5)) for s,zs in coverage.items()},
                  samples_per_snapshot=samples_per_snapshot, fit_seed=seed, box_cMpc=box_len,
                  frozen_budget_source=budget_label, learned_endpoint_trained=budget_model["endpoint_trained"],
                  teacher_input_at_inference=False, methods=summary)
    save_json(out/"summary.json", report)
    return report


def control_rows(root, seeds):
    rows = []
    for s in seeds:
        matches = list(Path(root).glob(f"seed{s}_z*/native.json"))
        if not matches:
            raise ValueError(f"No paired controls for requested seed {s}")
        for meta in matches:
            data = json.loads(meta.read_text())
            z = data["identity"]["redshift"]
            if data["identity"]["inputs"]["random_seed"] != s or data["identity"]["inputs"]["simulation_options"]["BOX_LEN"] != 256.:
                raise ValueError(f"Control seed or physical box length disagrees: {meta}")
            rows.append(dict(seed=s, redshift=z, initial_conditions_sha256=data["initial_conditions_sha256"], dir=meta.parent))
    return sorted(rows, key=lambda r:(r["seed"],-r["redshift"]))


def load_control(row):
    directory = row["dir"]
    with (np.load(directory/"source.npz", allow_pickle=False) as native,
          np.load(directory/"teacher.npz", allow_pickle=False) as teacher,
          np.load(directory/"prediction.npz", allow_pickle=False) as pred):
        x, s, c = (native[k] for k in ("native_es_xhi","source","capacity"))
        for name, a in (("native_es_xHI", x),("source", s),("capacity", c)):
            if not np.array_equal(a, teacher[name]) or not np.array_equal(a, pred[name]):
                raise ValueError(f"Unpaired {name}: {directory}")
        return x, s, c, teacher["teacher_xHI"], pred["xHI"], float(pred["predicted_unabsorbed_photons"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controls", required=True, type=Path)
    p.add_argument("--train-seeds", required=True, nargs="+", type=int)
    p.add_argument("--eval-seeds", required=True, nargs="+", type=int)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--samples-per-snapshot", default=16384, type=int)
    args = p.parse_args()
    epochs = [10., 9., 8., 7.5, 7., 6.5, 6.]
    training = control_rows(args.controls, args.train_seeds)
    if any(sorted(r["redshift"] for r in training if r["seed"] == s) != sorted(epochs) for s in args.train_seeds):
        raise ValueError("Training controls incomplete")
    run(training, control_rows(args.controls, args.eval_seeds), load_control, args.out,
        samples_per_snapshot=args.samples_per_snapshot, expected_eval={s:epochs for s in args.eval_seeds},
        budget_label="archived_emulator")
