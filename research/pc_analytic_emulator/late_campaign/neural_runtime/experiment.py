"""Fit a native-only neural emulator, freeze it, and score complete paired histories."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from research.pc_analytic_emulator import late_validation
from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_analytic_emulator.late_campaign.island_runtime import correction_eval, correction_power
from .serve import bounded_field, model_source_hashes


METHOD = "native_neural"
TRAIN_EPOCHS = frozenset(i / 2 for i in range(6, 41)) | frozenset(i / 10 for i in range(60, 71)) | {6.15, 6.25, 6.35}
EVAL_EPOCHS = TRAIN_EPOCHS | {6.275, 6.325}
ROLES = {"development", "regression", "blind"}
FULL_TRAIN = {77011, 77012, 77013}
FULL_ROLES = {77021:"regression", 88231:"development", 88241:"blind"}


def _digest(data):
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _coverage(rows):
    result = {}
    for r in rows:
        result.setdefault(int(r["seed"]), []).append(float(r["redshift"]))
    return {s: sorted(z, reverse=True) for s, z in result.items()}


def _full_campaign(training, evaluation, roles, physics, model, records, *, box, coeval, prespecified):
    return bool(prespecified and coeval and box == 256.
                and isinstance(physics, dict) and all(physics.get(k) for k in ("native_physics", "native_extension_sha256"))
                and set(training) == FULL_TRAIN and roles == FULL_ROLES and set(evaluation) == set(FULL_ROLES)
                and all(set(z) == TRAIN_EPOCHS for z in training.values())
                and all(set(z) == EVAL_EPOCHS for z in evaluation.values())
                and model.get("field", {}).get("shape") == [128]*3
                and model.get("budget", {}).get("shape") == [128]*3
                and {r["dimension"] for r in records} == {128})


def _criteria(m, predicted, teacher, charged):
    """Keep established field/late absolute tolerances and enforce the new shell criterion."""
    late = m["teacher_mass"] <= late_validation.LATE
    raw, norm = correction_power.five_percent(m)
    cores = (m["core_precision"] is not None and m["core_precision"] >= .9
             and m["core_recall"] >= .9) if m["core_teacher"] else m["core_predicted"] == 0
    return {
        "core_precision_recall": bool(cores),
        "endpoint": not (m["missed_saturation"] or m["false_saturation"]),
        "neutral_phase_presence": bool(np.any(predicted >= .5)) == bool(np.any(teacher >= .5)),
        "field_MAE": m["MAE"] <= (.01 if late else .03),
        "mass_error": abs(m["signed_mass_error"]) <= (.002 if late else .005),
        "late_absolute_brightness": (m["low_k_complex_rms"] <= late_validation.POWER_TOL) if late else None,
        "local_bound": m["max_above_local_bound"] <= 32 * np.finfo(float).eps,
        "ledger": m["ledger_passed"] if charged else None,
        "raw_low_k": raw,
        "normalized_low_k": norm,
    }


def _components(field):
    """Count periodic face-connected structures with xHI > 0.9 and their largest size."""
    labels, count = ndimage.label(field > .9)
    sizes = np.bincount(labels.ravel(), minlength=count+1)[1:]
    if count < 2:
        return int(count), int(sizes[0]) if count else 0
    roots = np.arange(count+1)
    def root(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i
    for axis in range(3):
        lo, hi = labels.take(0, axis), labels.take(-1, axis)
        crossing = (lo != 0) & (hi != 0) & (lo != hi)
        for i, j in np.unique(np.column_stack((lo[crossing], hi[crossing])), axis=0):
            roots[root(i)] = root(j)
    periodic = np.bincount([root(i) for i in range(1, count+1)], weights=sizes)
    return int(np.count_nonzero(periodic)), int(periodic.max())


def _score(name, field, reserve, native, source, cap, teacher, upper, box, *, teacher_components=None,
           include_shells=False):
    charged = reserve is not None
    if name == METHOD and (not charged or not np.isfinite(reserve) or reserve < 0):
        raise ValueError("The neural model must supply an independent finite photon reserve")
    m = correction_eval.score(native, source, cap, teacher, field, upper, reserve, box, charged=charged,
                              include_shells=include_shells)
    m["teacher_components"], m["teacher_largest_component_cells"] = (
        _components(teacher) if teacher_components is None else teacher_components)
    m["predicted_components"], m["predicted_largest_component_cells"] = _components(field)
    checks = _criteria(m, field, teacher, charged)
    failed = [key for key, value in checks.items() if value is not None and not value]
    # The normalized power ratio is the raw ratio divided by (q_pred / q_true)^2.
    # The allowed raw and normalized intervals must overlap for either field shape to work.
    ratio = m["predicted_mass"] / m["teacher_mass"] if m["teacher_mass"] > 0. else None
    e = correction_power.POWER_TOL
    hi = ((1. + e) / (1. - e))**.5
    feasible = 1./hi <= ratio <= hi if ratio is not None and m["low_k_defined"] else None
    return dict(method=name, **m, predicted_unabsorbed_photons=reserve,
                neutral_mass_ratio=ratio, joint_power_mass_feasible=feasible,
                passed=not failed if charged else None, failed_checks="|".join(failed))


def _summary(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)
    methods = {}
    for name, sample in grouped.items():
        # A historical comparison can be available at only some epochs.
        # Evaluate its own coverage separately from the two always-paired methods.
        power = correction_power.assess_rows(sample)["methods"][name]
        failed = [dict(seed=r["seed"], z=r["z"], checks=r["failed_checks"].split("|"))
                  for r in sample if r["failed_checks"]]
        present_cores = [r for r in sample if r["core_teacher"]]
        ledger = [r["relative_ledger"] for r in sample if r["relative_ledger"] is not None]
        tp, fp, fn = (sum(r[k] for r in sample) for k in ("core_tp","core_fp","core_fn"))
        methods[name] = dict(
            evaluated_snapshots=len(sample), failed_epochs=failed, power=power,
            core_tp=tp, core_fp=fp, core_fn=fn,
            pooled_core_precision=tp / (tp + fp) if tp + fp else None,
            pooled_core_recall=tp / (tp + fn) if tp + fn else None,
            pooled_core_iou=tp/(tp+fp+fn) if tp+fp+fn else None,
            worst_core_iou=min((r["core_iou"] for r in present_cores), default=None),
            worst_core_recall=min((r["core_recall"] for r in present_cores), default=None),
            max_component_count_error=max(abs(r["predicted_components"]-r["teacher_components"]) for r in sample),
            max_phase_disagreement=max(r["phase_disagreement"] for r in sample),
            mean_MAE=float(np.mean([r["MAE"] for r in sample])),
            max_MAE=max(r["MAE"] for r in sample),
            max_abs_mass_error=max(abs(r["signed_mass_error"]) for r in sample),
            max_relative_ledger=max(ledger, default=None),
            missed_saturations=sum(r["missed_saturation"] for r in sample),
            false_saturations=sum(r["false_saturation"] for r in sample),
            joint_power_mass_infeasible_epochs=[(r["seed"], r["z"]) for r in sample
                                               if r["joint_power_mass_feasible"] is False],
            strict_pass=all(r["passed"] for r in sample) if all(r["passed"] is not None for r in sample) else None)
    return methods


def run(train_rows, eval_rows, load, out, *, box_len=256., expected_train=None,
        expected_eval=None, seed_roles, physics_identity=None, train_options=None, input_kind="coeval"):
    """load(row) supplies native xHI, photons, atoms, teacher xHI, optional old field and reserve.

    fit() and predict() see only their native model interfaces. Freeze training weights
    before opening any evaluation fields. Treat previously inspected seeds as development.
    """
    from . import network

    train = sorted(train_rows, key=lambda r: (r["seed"], -r["redshift"]))
    evaluation = sorted(eval_rows, key=lambda r: (r["seed"], -r["redshift"]))
    if any(not r.get("initial_conditions_sha256") for r in (*train, *evaluation)):
        raise ValueError("Initial-condition hashes are required to pair seeds and separate folds")
    coverage = correction_eval.check_split(train, evaluation, expected_eval)
    training = _coverage(train)
    if expected_train is not None and training != {int(s): sorted(z, reverse=True) for s, z in expected_train.items()}:
        raise ValueError("Incomplete training history")
    if set(seed_roles) != set(coverage) or not set(seed_roles.values()) <= ROLES:
        raise ValueError("Assign each evaluation seed an explicit development, regression or blind role")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError(f"Completed evaluation already exists: {out}")
    options = {} if train_options is None else dict(train_options)
    def record(r):
        return [int(r["seed"]), float(r["redshift"]), r["initial_conditions_sha256"],
                r.get("input_kind", input_kind), r.get("sha256")]
    origin = dict(box_cMpc=box_len, train_seeds=sorted(training), physics_identity=physics_identity,
                  fit_options=options, records_sha256=_digest([record(r) for r in train]))
    origin["training_code_sha256"] = model_source_hashes(training=True)

    def samples():
        for row in train:
            native, source, cap, truth, _, _ = load(row)
            z = row["redshift"]
            yield native, source, cap, z, local_bound(source, cap, z, box_len), truth

    frozen = out / "model.json"
    if frozen.exists():
        weights = json.loads(frozen.read_text())
        saved = weights.pop("training_provenance")
        receipt = weights.pop("weights_sha256")
        if _digest(origin) != _digest(saved) or _digest(weights) != receipt:
            raise ValueError("Existing neural fit differs from the requested training history or weights")
    else:
        weights = network.fit(samples, box_len=box_len, **options)
        receipt = _digest(weights)
        correction_eval.save_json(frozen, dict(weights, weights_sha256=receipt, training_provenance=origin))
    records, shells = [], []
    for row in evaluation:
        seed, z = int(row["seed"]), float(row["redshift"])
        native, source, cap, teacher, baseline, old_reserve = load(row)
        upper = local_bound(source, cap, z, box_len)
        field, reserve = network.predict(weights, native, source, cap, z, upper, box_len=box_len)
        predictions = [(METHOD, bounded_field(field, upper), reserve), ("native_es", native, None)]
        morphology = _components(teacher)
        if baseline is not None:
            predictions.append((row.get("baseline_method", "frozen_baseline"), baseline, old_reserve))
        for name, pred, photons in predictions:
            metrics = _score(name, pred, photons, native, source, cap, teacher, upper, box_len,
                             teacher_components=morphology, include_shells=True)
            context = dict(seed=seed, z=z, role=seed_roles[seed], dimension=len(cap),
                           input_kind=row.get("input_kind", input_kind))
            for shell in metrics.pop("spectral_shells"):
                raw, normalized = shell["signed_error"], shell["mass_normalized_signed_error"]
                status = "defined"
                if not metrics["teacher_mass"]:
                    status = "zero_teacher_field"
                elif raw is None:
                    status = "below_teacher_power_floor"
                elif normalized is None:
                    status = "zero_prediction_mean"
                shells.append(dict(**context, method=name, **shell, status=status,
                                   acceptance_band=shell["band"] == late_validation.BANDS[0]))
            records.append(dict(**context, **metrics))
        print(f"Neural evaluation seed={seed} z={z:g}", flush=True)

    def save_rows(path, rows):
        def write_csv(stream):
            csv_writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            csv_writer.writeheader()
            csv_writer.writerows(rows)
        correction_eval.write_atomic(path, write_csv)
    save_rows(out / "rows.csv", records)
    save_rows(out / "shells.csv", shells)
    methods = _summary(records)
    by_role = {role: _summary([r for r in records if r["role"] == role])[METHOD]
               for role in sorted(set(seed_roles.values()))}
    by_kind = {kind: _summary([r for r in records if r["input_kind"] == kind])[METHOD]
               for kind in sorted({r["input_kind"] for r in records})}
    native_shape = records[0]["dimension"]
    coeval = all(r.get("input_kind", input_kind) == "coeval" for r in (*train, *evaluation))
    full = _full_campaign(training, coverage, seed_roles, physics_identity, weights, records,
                          box=box_len, coeval=coeval,
                          prespecified=expected_train is not None and expected_eval is not None)
    report = dict(complete=True, model=METHOD, training_epochs=training, evaluation_epochs=coverage,
                  initial_conditions_sha256={int(r["seed"]):r["initial_conditions_sha256"] for r in (*train,*evaluation)},
                  evaluation_roles=seed_roles, shape=[native_shape]*3, box_cMpc=box_len,
                  training_weight_sha256=receipt, declared_complete_blind_history=full,
                  required_coeval_train_epochs=len(TRAIN_EPOCHS), required_coeval_evaluation_epochs=len(EVAL_EPOCHS),
                  evaluation_only_checkpoints=sorted(EVAL_EPOCHS - TRAIN_EPOCHS, reverse=True),
                  passed_full_history_with_blind=methods[METHOD]["strict_pass"] if full else None,
                  low_k_power_tolerance=correction_power.POWER_TOL,
                  relative_photon_ledger_tolerance=late_validation.LEDGER_TOL,
                  neutral_cell_threshold=.9, neutral_cell_min_precision_recall=.9,
                  component_connectivity="face-adjacent, 6-neighbor periodic; xHI > 0.9",
                  methods=methods, neural_by_role=by_role, neural_by_input_kind=by_kind)
    correction_eval.save_json(out / "summary.json", report)
    return report
