"""Freeze a model choice from the two previously inspected realizations."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

if __package__:
    from . import summary
else:
    import summary


SCHEMA = "neutral-island-selection-v1"
TRAIN = {77011, 77012, 77013}


def number(value, label, *, maximum=None):
    if not math.isfinite(value) or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid {label}: {value}")
    return value


def candidate(cases_by_seed, method):
    failed, failed_late, missed_cores = 0, 0, 0
    raw, normalized, late_raw, late_normalized, ious = [], [], [], [], []
    snapshots = {}
    for seed, cases in cases_by_seed.items():
        mae = []
        cores, saturated = 0, 0
        for case in cases:
            m = case["methods"][method]
            q = number(m["teacher_xHI_mass"], "teacher mass", maximum=1.)
            late = q <= .2
            if not m["strict_pass"]:
                failed += 1
                failed_late += int(late)
            band = m["bands"][summary.BAND]
            for name, all_vals, late_vals in (("max_abs_error", raw, late_raw),
                                             ("mass_normalized_max_abs_error", normalized, late_normalized)):
                if band[name] is not None:
                    value = number(band[name], name)
                    all_vals.append(value)
                    if late:
                        late_vals.append(value)
            if q == 0.:
                saturated += 1
            elif late:
                mae.append(number(m["MAE"], "voxel MAE", maximum=1.))
                core = m["cores_gt_0p9"]
                if core["teacher"]:
                    cores += 1
                    missed_cores += int(core["tp"] == 0)
                    ious.append(number(core["iou"], "core IoU", maximum=1.))
        snapshots[str(seed)] = dict(partial_epochs=len(mae), core_bearing_partial_epochs=cores,
                                    saturated_epochs=saturated, partial_mean_MAE=fmean(mae) if mae else None)
    covered = all(s["core_bearing_partial_epochs"] and s["saturated_epochs"] for s in snapshots.values())
    averages = [s["partial_mean_MAE"] for s in snapshots.values()]
    return dict(model=method, eligible_full=(not failed and all(v is not None for v in averages)),
                eligible_late=(not failed_late and covered), failed_epochs=failed, failed_late_epochs=failed_late,
                late_epochs_missing_all_cores=missed_cores, by_seed=snapshots,
                equal_seed_partial_mean_MAE=fmean(averages) if all(v is not None for v in averages) else None,
                worst_raw_band_error=max(raw, default=None), worst_normalized_band_error=max(normalized, default=None),
                worst_late_raw_band_error=max(late_raw, default=None),
                worst_late_normalized_band_error=max(late_normalized, default=None), min_late_core_IoU=min(ious, default=None))


def accuracy_order(row, *, late):
    prefix = "worst_late_" if late else "worst_"
    values = [row[k] for k in ("equal_seed_partial_mean_MAE", prefix+"raw_band_error", prefix+"normalized_band_error")]
    iou = row["min_late_core_IoU"]
    return (*[v if v is not None else math.inf for v in values], -iou if iou is not None else math.inf,
            summary.METHODS.index(row["model"]))


def rank_models(rows):
    # Diagnostic order starts with total failed snapshots. Scientific failures stay visible
    # even when every candidate misses the known-history requirements.
    ranked = sorted(rows, key=lambda r: (not r["eligible_full"], r["failed_epochs"],
                                         r["late_epochs_missing_all_cores"], r["failed_late_epochs"],
                                         accuracy_order(r, late=False)))
    full = [r for r in ranked if r["eligible_full"]]
    late = sorted((r for r in rows if r["eligible_late"]), key=lambda r: accuracy_order(r, late=True))
    return ranked, full, late


def build(root):
    """Read the fit receipt and only the two predeclared known reports."""
    root = Path(root)
    freeze, stamp = summary.read_artifact(root / "models" / "freeze.json")
    ic = freeze["training_initial_conditions_sha256"]
    seen = {summary.validate_ic(v) for v in ic.values()}
    if (freeze["schema"] != "neutral-island-fit-v1" or freeze["primary"] != "ordinal"
            or set(freeze["training_seeds"]) != TRAIN or set(ic) != {str(seed) for seed in TRAIN}
            or len(seen) != len(TRAIN) or freeze["selected_using_evaluation_seeds"] is not False):
        raise ValueError("Unexpected training design or initial conditions in freeze.json")
    hashes, datasets = {}, {}
    for seed, expected in summary.KNOWN_EPOCHS.items():
        report, hashes[str(seed)] = summary.read_artifact(root / "reports" / f"seed{seed}.json")
        cases = summary.validate_report(report, seed, expected, stamp, seen, freeze["primary"])
        for case in cases:
            teacher = {(m["teacher_xHI_mass"], m["cores_gt_0p9"]["teacher"], m["teacher_nonzero_cells"])
                       for m in case["methods"].values()}
            if len(teacher) != 1:
                raise ValueError(f"Models disagree on teacher identity at seed {seed} z={case['z']}")
        datasets[seed] = cases
    rows = [candidate(datasets, name) for name in summary.METHODS]
    ranked, full, late = rank_models(rows)
    return dict(schema=SCHEMA, complete=True, selector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                frozen_training_receipt_sha256=stamp, known_report_sha256=hashes, primary=freeze["primary"],
                selected_model=full[0]["model"] if full else None,
                selected_late_model=late[0]["model"] if late else None,
                diagnostic_candidate=ranked[0]["model"], ranked_candidates=ranked,
                selected_using_prospective_seeds=False)


def load_selection(root):
    """Load the frozen choice for serving without any scoring reports or teacher data."""
    root = Path(root)
    data, _ = summary.read_artifact(root / "models" / "selection.json")
    _, digest = summary.read_artifact(root / "models" / "freeze.json")
    if (data["schema"] != SCHEMA or data["complete"] is not True
            or data["frozen_training_receipt_sha256"] != digest or data["selected_using_prospective_seeds"] is not False
            or data["selector_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            or any(data[k] not in (*summary.METHODS, None) for k in ("selected_model", "selected_late_model"))
            or data["diagnostic_candidate"] not in summary.METHODS):
        raise ValueError("Selection does not match this frozen release")
    rows = data["ranked_candidates"]
    if (len(rows) != len(summary.METHODS) or {r["model"] for r in rows} != set(summary.METHODS)
            or set(data["known_report_sha256"]) != {str(s) for s in summary.KNOWN_EPOCHS}):
        raise ValueError("Incomplete ranking or known-report hashes in selection")
    for value in data["known_report_sha256"].values():
        summary.validate_ic(value)
    ranked, full, late = rank_models(rows)
    if (ranked != rows or data["diagnostic_candidate"] != ranked[0]["model"]
            or data["selected_model"] != (full[0]["model"] if full else None)
            or data["selected_late_model"] != (late[0]["model"] if late else None)):
        raise ValueError("Model choices do not reproduce the frozen candidate ranking")
    return data


def verified(root):
    """Recompute from both known histories and require exact agreement with the receipt."""
    data, stamp = summary.read_artifact(Path(root) / "models" / "selection.json")
    if data != build(root):
        raise ValueError("Frozen model selection differs from known reports or protocol")
    return data, stamp


def save(root):
    root = Path(root)
    data = build(root)
    target = root / "models" / "selection.json"
    with NamedTemporaryFile(dir=target.parent, mode="w", delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        try:
            os.link(tmp, target)
        except FileExistsError:
            if target.read_bytes() != tmp.read_bytes():
                raise ValueError(f"Existing selection is immutable: {target}")
    finally:
        tmp.unlink(missing_ok=True)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    data = verified(args.root)[0] if args.verify else save(args.root)
    print(json.dumps({k: data[k] for k in ("selected_model", "selected_late_model", "diagnostic_candidate")}))
