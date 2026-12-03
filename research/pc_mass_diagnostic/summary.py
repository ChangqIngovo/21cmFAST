"""Summarize paired production / teacher-mass projections on identical fields."""
from math import isfinite
from statistics import mean


def _morphology_pass(row, method):
    truth = row["core_teacher"]
    tp, fp = row[f"{method}_core_tp"], row[f"{method}_core_fp"]
    # Integer comparisons preserve the inclusive 95% cut on small masks.
    return bool(truth and 100 * tp >= 95 * truth and 100 * tp >= 95 * (tp + fp))


def _has_power(row, method):
    return (row[f"{method}_low_k_spectral_status"] == "defined"
            and row[f"{method}_low_k_defined"] == row[f"{method}_normalized_low_k_defined"] == 8
            and all(x is not None and isfinite(x) for x in _errors(row, method)))


def _errors(row, method):
    return (row[f"{method}_worst_low_k_fractional_error"],
            row[f"{method}_worst_normalized_low_k_fractional_error"])


def _power_pass(row, method):
    return _has_power(row, method) and max(_errors(row, method)) <= .05


def _transitions(sample, criterion):
    transitions = {"both_pass": 0, "both_fail": 0, "fail_to_pass": 0, "pass_to_fail": 0}
    labels = {(True, True): "both_pass", (False, False): "both_fail",
              (False, True): "fail_to_pass", (True, False): "pass_to_fail"}
    for row in sample:
        transitions[labels[criterion(row, "baseline"), criterion(row, "oracle")]] += 1
    return transitions


def _method_metrics(rows, method, core_rows, signal_rows):
    mass_errors = [abs(float(r[f"{method}_predicted_mass"]) - float(r["teacher_mass"])) for r in rows]
    field_errors = [float(r[f"{method}_MAE"]) for r in rows]
    if not all(isfinite(x) for x in mass_errors + field_errors):
        raise ValueError("Non-finite field MAE or mass error in mass diagnostic")
    return dict(
        mean_field_MAE=mean(field_errors), mean_abs_mass_error=mean(mass_errors),
        max_abs_mass_error=max(mass_errors),
        core_fn=sum(int(r[f"{method}_core_fn"]) for r in rows),
        core_fp=sum(int(r[f"{method}_core_fp"]) for r in rows),
        precision_and_recall_pass_95=sum(_morphology_pass(r, method) for r in core_rows),
        empty_teacher_masks_with_predictions=sum(r["core_teacher"] == 0 and
                                                r[f"{method}_core_fp"] > 0 for r in rows),
        incomplete_power_on_nonzero_teacher=sum(not _has_power(r, method) for r in signal_rows),
        both_power_pass_5pct=sum(_power_pass(r, method) for r in signal_rows),
        missed_saturations=sum(bool(r[f"{method}_missed_saturation"]) for r in rows),
        false_saturations=sum(bool(r[f"{method}_false_saturation"]) for r in rows))


def _subset(rows):
    core_rows = [r for r in rows if r["core_teacher"] > 0]
    signal_rows = [r for r in rows if r["teacher_mass"] > 0.]
    baseline = _method_metrics(rows, "baseline", core_rows, signal_rows)
    oracle = _method_metrics(rows, "oracle", core_rows, signal_rows)
    gaps = [float(r["best_gain_mass_error_infimum"]) for r in rows]
    if not all(isfinite(x) and x >= 0. for x in gaps):
        raise ValueError("Invalid mass-error bound in budget diagnosis")
    return dict(
        snapshots=len(rows), snapshots_with_teacher_cores=len(core_rows),
        snapshots_with_nonzero_teacher=len(signal_rows),
        teacher_mass_outside_gain_model=sum(not r["teacher_mass_reachable"] for r in rows),
        positive_teacher_mass_outside_gain_model=sum(not r["teacher_mass_reachable"] for r in signal_rows),
        fitted_gain_at_boundary=sum(bool(r["gain_on_boundary"]) for r in rows),
        unresolved_mass_fallbacks=sum(bool(r["fallback_applied"]) for r in rows),
        max_best_gain_abs_mass_error_infimum=max(gaps),
        baseline=baseline, teacher_mass_projection=oracle,
        oracle_minus_baseline={k: oracle[k] - baseline[k]
                               for k in ("mean_field_MAE", "mean_abs_mass_error", "core_fn", "core_fp")},
        paired_cell_counts={k: sum(int(r[k]) for r in rows)
                            for k in ("recovered_fn", "new_fn", "persistent_fn",
                                      "removed_fp", "new_fp", "persistent_fp")},
        morphology_transitions=_transitions(core_rows, _morphology_pass),
        power_transitions=_transitions(signal_rows, _power_pass))


def make_summary(rows, provenance):
    """Report changes over common epochs, with undefined measurements kept explicit."""
    seen = set()
    for row in rows:
        key = (row["split"], row["seed"], row["z"])
        if key in seen:
            raise ValueError(f"Duplicate diagnostic snapshot {key}")
        seen.add(key)
    dev = [r for r in rows if r["split"] == "development"]
    train = [r for r in rows if r["split"] == "in_sample"]
    if not dev or len(rows) != len(dev) + len(train):
        raise ValueError("Expected development snapshots and optional in-sample snapshots")
    late = [r for r in dev if 6.1 <= r["z"] <= 6.9]
    groups = {"development_full": dev, "development_late": late, "in_sample_fixed_late": train}
    return dict(
        complete=True, purpose="Frozen 12-seed model with a diagnostic teacher-mass projection",
        provenance=provenance, development_late_redshift_range=[6.1, 6.9],
        neutral_cell_threshold=.9, min_precision_and_recall=.95,
        raw_and_normalized_low_k_tolerance=.05, required_defined_low_k_shells=8,
        subsets={k: _subset(sample) for k, sample in groups.items() if sample},
        development_at_z6_25=[r for r in dev if r["z"] == 6.25])
