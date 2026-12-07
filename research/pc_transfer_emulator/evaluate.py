"""Paired acceptance checks for a native-only prediction of a PC coeval field."""
import math
from statistics import mean

import numpy as np

from research.pc_analytic_emulator.late_campaign.island_runtime import correction_eval, correction_power
from research.pc_analytic_emulator.late_campaign.neural_runtime import experiment
from research.pc_analytic_emulator.late_campaign.verify_runtime.score import mask_counts


def stage_score(teacher, proposed, *, before=None):
    """Diagnose a training or projection stage, including an unbounded pre-activation."""
    teacher = np.asarray(teacher)
    proposed = np.asarray(proposed)
    if (teacher.ndim != 3 or proposed.shape != teacher.shape or not np.isfinite(proposed).all()
            or not np.isfinite(teacher).all() or np.min(teacher) < 0 or np.max(teacher) > 1):
        raise ValueError("Expected finite paired cell arrays and a physical teacher")
    counts = mask_counts(teacher, proposed, core=True)
    rank, ties = correction_eval.core_ranking(teacher, proposed)
    components, largest = experiment._components(proposed)
    result = dict(core_topK_recall=rank, core_topK_boundary_ties=ties,
                  predicted_components=components, predicted_largest_component_cells=largest,
                  **{"core_" + k: v for k, v in counts.items()})
    if before is not None:
        before = np.asarray(before)
        if before.shape != teacher.shape or not np.isfinite(before).all():
            raise ValueError("Expected a finite paired field for the preceding stage")
        expected, old, new = teacher > .9, before > .9, proposed > .9
        for label, mask in (("recovered_fn", expected & ~old & new),
                            ("persistent_fn", expected & ~old & ~new),
                            ("new_fn", expected & old & ~new)):
            result[label] = int(np.count_nonzero(mask))
    return result


def score(native, source, capacity, teacher, prediction, reserve, z, *, box=256.,
          upper=None, include_shells=False):
    """Score an already-predicted field. Reserve is the independent emitted-photon remainder."""
    if not math.isfinite(z) or z < 0 or not math.isfinite(box) or box <= 0:
        raise ValueError("Expected a finite redshift and positive box length")
    if reserve is None or np.ndim(reserve) != 0 or not np.isfinite(reserve) or reserve < 0:
        raise ValueError("Missing or nonphysical independent photon reserve")
    native, source, capacity, teacher, prediction = (
        np.asarray(a, dtype=np.float64) for a in (native, source, capacity, teacher, prediction))
    if upper is None:
        upper = experiment.local_bound(source, capacity, z, box)
    upper = np.asarray(upper, dtype=np.float64)
    metrics = experiment._score(experiment.METHOD, prediction, float(reserve), native, source, capacity,
                                teacher, upper, box, include_shells=include_shells)
    failed = metrics["failed_checks"].split("|") if metrics["failed_checks"] else []
    tp = metrics["core_tp"]
    # Count inequalities include the exact 95% boundary without floating-point thresholds.
    core_ok = (100*tp >= 95*metrics["core_teacher"] and 100*tp >= 95*metrics["core_predicted"]
               if metrics["core_teacher"] else metrics["core_predicted"] == 0)
    if not core_ok:
        failed.append("core_precision_recall_95")
    raw, norm = correction_power.five_percent(metrics)
    both = None if raw is None else bool(raw and norm and metrics["low_k_spectral_status"] == "defined")
    if both is False and not any(k in failed for k in ("raw_low_k", "normalized_low_k")):
        failed.append("incomplete_low_k")
    return dict(**metrics, z=float(z), core_mask_pass=bool(core_ok), both_power_pass=both,
                strict_failures=failed, strict_pass=not failed)


def summarize(rows, *, expected_pairs):
    """Summarize a single candidate on a predeclared set of evaluation (seed,z) pairs."""
    rows = list(rows)
    actual = [(int(row["seed"]), float(row["z"])) for row in rows]
    expected = [(int(s), float(z)) for s, z in expected_pairs]
    if (not rows or len(actual) != len(set(actual)) or len(expected) != len(set(expected))
            or set(actual) != set(expected)):
        raise ValueError("Incomplete, duplicate or unexpected evaluation coverage")
    core = [r for r in rows if r["core_teacher"]]
    signal = [r for r in rows if r["teacher_mass"] > 0]
    return dict(epochs=len(rows), passed_epochs=sum(r["strict_pass"] for r in rows),
                all_epochs_passed=all(r["strict_pass"] for r in rows),
                mean_field_MAE=mean(r["MAE"] for r in rows),
                max_field_MAE=max(r["MAE"] for r in rows),
                max_abs_mass_error=max(abs(r["signed_mass_error"]) for r in rows),
                core_epochs=len(core), core_passed_epochs=sum(r["core_mask_pass"] for r in core),
                empty_core_with_false_cells=sum(r["core_teacher"] == 0 and r["core_fp"] > 0 for r in rows),
                min_recall=min((r["core_recall"] for r in core), default=None),
                min_defined_precision=min((r["core_precision"] for r in core
                                           if r["core_precision"] is not None), default=None),
                power_epochs=len(signal), power_passed_epochs=sum(r["both_power_pass"] for r in signal),
                worst_defined_raw_error=max((r["worst_low_k_fractional_error"] for r in signal
                                            if r["worst_low_k_fractional_error"] is not None), default=None),
                worst_defined_normalized_error=max((r["worst_normalized_low_k_fractional_error"] for r in signal
                                                   if r["worst_normalized_low_k_fractional_error"] is not None),
                                                  default=None),
                ledger_failures=sum(not r["ledger_passed"] for r in rows),
                missed_saturations=sum(r["missed_saturation"] for r in rows),
                false_saturations=sum(r["false_saturation"] for r in rows),
                failures=[{"seed": int(r["seed"]), "z": float(r["z"]), "checks": r["strict_failures"]}
                          for r in rows if not r["strict_pass"]])
