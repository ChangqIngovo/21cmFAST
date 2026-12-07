"""Combine complete, frozen neutral-island validation reports on the Gadi login node."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

COARSE = [half / 2 for half in range(40, 5, -1)]
DENSE = sorted(set(COARSE).union((i / 10 for i in range(60, 71)), (6.35, 6.25, 6.15)), reverse=True)
KNOWN_EPOCHS = {77021: [7.0, 6.5, 6.25, 6.0], 95417: COARSE}
BLIND_EPOCHS = {88231: DENSE, 88232: DENSE}


def read_artifact(path):
    content = path.read_bytes()
    return json.loads(content), hashlib.sha256(content).hexdigest()


def validate_ic(digest):
    if not isinstance(digest, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
        raise ValueError("Invalid initial-conditions SHA-256")
    return digest.lower()


def extremum(values, *, maximum):
    defined = []
    for seed, z, value in values:
        if value is None:
            continue
        if not math.isfinite(value):
            raise ValueError(f"Non-finite metric for seed {seed}, z={z}")
        defined.append(dict(seed=seed, z=z, value=value))
    if not defined:
        return None
    select = max if maximum else min
    return select(defined, key=lambda row: row["value"])


def atomic_json(path, result):
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


METHODS = ("frozen_v2", "wavelet_mlp", "scattering_mlp", "anchor_rank", "ordinal")
BAND = "previous_physical_band"


def validate_report(report, seed, epochs, receipt_digest, seen_ics, primary):
    role = "prospective" if seed in BLIND_EPOCHS else "previously inspected"
    if (report["complete"] is not True or report["seed"] != seed or report["role"] != role
            or (report["dimension"], report["box_cMpc"]) != (128, 256.)
            or report["frozen_training_receipt_sha256"] != receipt_digest or report["primary"] != primary):
        raise ValueError(f"Incorrect validation identity or model receipt for seed {seed}")
    ic = validate_ic(report["IC_sha256"])
    if ic in seen_ics:
        raise ValueError(f"Evaluation seed {seed} reuses initial conditions")
    seen_ics.add(ic)
    cases = report["epochs"]
    if report["observed_redshifts"] != epochs or [case["z"] for case in cases] != epochs:
        raise ValueError(f"Incomplete or duplicate redshifts for seed {seed}")
    for case in cases:
        if (case["seed"] != seed or validate_ic(case["IC_sha256"]) != ic or set(case["methods"]) != set(METHODS)):
            raise ValueError(f"Unpaired fields or missing models for seed {seed}, z={case['z']}")
        for name, m in case["methods"].items():
            if m["strict_pass"] is not (not m["strict_failed_checks"]):
                raise ValueError(f"Inconsistent checks for {name} at seed {seed}, z={case['z']}")
    for name in METHODS:
        passed = all(c["methods"][name]["strict_pass"] for c in cases)
        if report["strict_summary"][name]["all_passed"] is not passed:
            raise ValueError(f"Inconsistent per-seed summary for {name}, seed {seed}")
    return cases


def summarize(cases, name):
    raw, normalized, cores, late_cores, recall = [], [], [], [], []
    missed, false, weak = [], [], []
    saturated = 0
    for case in cases:
        seed, z = case["seed"], case["z"]
        m = case["methods"][name]
        band = m["bands"][BAND]
        raw.append((seed, z, band["max_abs_error"]))
        normalized.append((seed, z, band["mass_normalized_max_abs_error"]))
        t, p = m["teacher_nonzero_cells"], m["prediction_nonzero_cells"]
        saturated += t == 0
        if (t == 0) != (p == 0):
            (missed if t == 0 else false).append({"seed": seed, "z": z})
        c = m["cores_gt_0p9"]
        if c["teacher"] > 0:
            if c["iou"] is None or c["recall"] is None:
                raise ValueError(f"Undefined overlap for teacher-bearing core at seed {seed}, z={z}")
            cores.append((seed, z, c["iou"]))
            if 0. < m["teacher_xHI_mass"] <= .2:
                late_cores.append((seed, z, c["iou"]))
                recall.append((seed, z, c["recall"]))
        if not m["strict_pass"]:
            weak.append({"seed": seed, "z": z, "checks": m["strict_failed_checks"]})
    return dict(snapshots=len(cases), passed_snapshots=len(cases)-len(weak),
                worst_raw_low_k_fractional_error=extremum(raw, maximum=True),
                worst_mass_normalized_low_k_fractional_error=extremum(normalized, maximum=True),
                minimum_core_IoU_teacher_present=extremum(cores, maximum=False),
                minimum_late_core_IoU_teacher_present=extremum(late_cores, maximum=False),
                minimum_late_core_recall_teacher_present=extremum(recall, maximum=False),
                late_partial_core_bearing_snapshots=len(late_cores), teacher_saturated_snapshots=saturated,
                missed_saturation=missed, false_saturation=false, failed_epochs=weak)


def build(root):
    if __package__:
        from .select_candidate import verified
    else:
        from select_candidate import verified

    root = Path(root)
    freeze, receipt_digest = read_artifact(root / "models" / "freeze.json")
    primary = freeze["primary"]
    if (freeze["schema"] != "neutral-island-fit-v1" or primary != "ordinal"
            or set(freeze["training_seeds"]) != {77011, 77012, 77013}
            or set(freeze["independent_seeds"]) != set(BLIND_EPOCHS)
            or freeze["independent_epochs"] != DENSE or freeze["selected_using_evaluation_seeds"] is not False):
        raise ValueError("The model receipt differs from the announced selection and evaluation protocol")
    training = freeze["training_initial_conditions_sha256"]
    seen = {validate_ic(d) for d in training.values()}
    if set(training) != {str(k) for k in freeze["training_seeds"]} or len(seen) != len(training):
        raise ValueError("Training realizations are incomplete or share initial conditions")
    selection, selection_digest = verified(root)
    chosen = selection["selected_model"]
    chosen_late = selection["selected_late_model"]
    if selection["frozen_training_receipt_sha256"] != receipt_digest:
        raise ValueError("Selection and score evaluation use different frozen models")
    digests, seeds, blind_cases = {}, {}, []
    for seed, grid in {**KNOWN_EPOCHS, **BLIND_EPOCHS}.items():
        report, digest = read_artifact(root / "reports" / f"seed{seed}.json")
        cases = validate_report(report, seed, grid, receipt_digest, seen, primary)
        if seed in KNOWN_EPOCHS and selection["known_report_sha256"][str(seed)] != digest:
            raise ValueError(f"The selection used a different score report for seed {seed}")
        if seed in BLIND_EPOCHS and (report["selection_sha256"] != selection_digest
                                    or report["selected_model"] != chosen
                                    or report["selected_late_model"] != chosen_late):
            raise ValueError(f"Prospective scores for seed {seed} use a different locked selection")
        digests[seed] = digest
        item = summarize(cases, primary)
        item.update(role=report["role"], IC_sha256=report["IC_sha256"],
                    min_redshift=min(grid), max_redshift=max(grid))
        if seed in BLIND_EPOCHS:
            blind_cases.extend(cases)
        seeds[seed] = item
    insufficient = [s for s in BLIND_EPOCHS if not (seeds[s]["late_partial_core_bearing_snapshots"]
                                                     and seeds[s]["teacher_saturated_snapshots"])]
    prospective = {name: summarize(blind_cases, name) for name in METHODS}
    late_cases = [case for case in blind_cases if case["methods"][primary]["teacher_xHI_mass"] <= .2]
    late = {name: summarize(late_cases, name) for name in METHODS}
    primary_passed = not prospective[primary]["failed_epochs"] and not insufficient
    selected_passed = None if chosen is None else not prospective[chosen]["failed_epochs"] and not insufficient
    late_passed = None if chosen_late is None else not late[chosen_late]["failed_epochs"] and not insufficient
    return dict(complete=True, primary=primary, frozen_training_receipt_sha256=receipt_digest,
                selection_sha256=selection_digest, score_report_sha256=digests, primary_by_seed=seeds,
                prospective_by_method=prospective, prospective_late_by_method=late,
                prospective_seeds_without_both_late_core_and_saturation=insufficient,
                primary_passed_both_prospective_full_histories=primary_passed,
                selected_model=chosen, selected_model_passed_both_prospective_full_histories=selected_passed,
                confirmed_selected_model=chosen if selected_passed else None,
                selected_late_model=chosen_late, selected_late_model_passed_both_prospective_late_histories=late_passed,
                confirmed_late_model=chosen_late if late_passed else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    root = parser.parse_args().root.resolve()
    result = build(root)
    target = root / "reports" / "summary.json"
    atomic_json(target, result)
    print(target)
    print("Predeclared ordinal model passed both full histories:", result["primary_passed_both_prospective_full_histories"])
    print("Confirmed validation-selected model over both full histories:", result["confirmed_selected_model"])
    print("Confirmed validation-selected model in both late phases:", result["confirmed_late_model"])


if __name__ == "__main__":
    main()
