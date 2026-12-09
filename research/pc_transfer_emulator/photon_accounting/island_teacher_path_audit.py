"""Check finite teacher domains on matched developmental and historical source fields."""

import argparse
import fcntl
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.validated.run import write

from . import final_teacher_check as teacher
from . import island_v3_epochs as epochs
from . import island_v3_gadi_data as receipt
from . import island_v3_study as metrics
from .angular_mask_geometry import _periodic_labels
from .island_score import _islands, _mask_scores

CONTROLLED_SEEDS = {
    "controlled": epochs.DEVELOPMENT_SEED,
    "controlled_confirm": epochs.SEED,
}
PERIODS = (8, 12, 16)
DEVELOPMENT_PERIODS = (*PERIODS, 24)
Z, ORDER, DOSES = 6.5, 1536, 32


def _case(source, arm):
    if source in CONTROLLED_SEEDS:
        if arm not in epochs.ARMS:
            raise ValueError("Expected a controlled dense or diffuse source")
        seed, box = CONTROLLED_SEEDS[source], epochs.BOX
    else:
        if source != "historical" or arm not in teacher.SLOPES:
            raise ValueError("Expected a historical rising or falling source")
        seed, box = 107097, 256.0
    return seed, box


def _inputs(source, parent, arm, *, need_baseline=True):
    seed, _ = _case(source, arm)
    if source in CONTROLLED_SEEDS:
        if not need_baseline:
            src, cap = epochs.native(Z, arm, seed=seed)
            return src, cap, None
        src, cap, x, _, inventory = epochs.read(
            parent, Z, arm, seed=seed, separate_inventory=True
        )
        return src, cap, (x, inventory)
    from research.pc_transfer_emulator.budget_match import native
    from research.pc_transfer_emulator.budget_match.score import _load

    from .island_convergence import _folders, load_case_fields
    from .island_revision_gadi import STUDY_COMMIT

    campaign = json.loads((parent / "campaign.json").read_text())
    if campaign["commit"] != STUDY_COMMIT or parent.name != STUDY_COMMIT:
        raise ValueError("Expected the pinned Gadi island archive")
    name = f"seed{seed}_z{Z:g}_{arm}_path8_d{ORDER}"
    angular = Path(campaign["angular"])
    folders, _, matched = _folders(parent, angular, name)
    location = matched / "native" / f"fid_{arm}" / f"seed{seed}" / f"z{Z:g}"
    match = native.read_match(location)
    if (match["seed"], match["z"], match["scenario"]) != (seed, Z, f"fid_{arm}"):
        raise ValueError("Unexpected paired-slope native archive")
    native_fields = _load(
        location / "native.npz",
        json.loads((location / "stock_receipt.json").read_text()),
    )
    src, cap = native_fields["s"], native_fields["c"]
    old = None
    if need_baseline and (folders[ORDER] / "result.json").exists():
        refs, _, rows = load_case_fields(parent, angular, name)
        row = rows[ORDER]
        if row["identity"]["archive_sha256"] != match["archive_sha256"]:
            raise ValueError("Historical teacher has different native inputs")
        atoms = float(np.sum(cap, dtype=np.longdouble))
        old = (
            refs[ORDER],
            {
                "escaped": row["boundary_per_H"] * atoms,
                "pending": row["pending_per_H"] * atoms,
            },
        )
    return src, cap, old


def _identity(source, arm, s, c, p, directions=ORDER):
    seed, box = _case(source, arm)
    return {
        "experiment": "domain_length",
        "cohort": source,
        "seed": seed,
        "arm": arm,
        "z": Z,
        "box": box,
        "periods": p,
        "directions": directions,
        "doses": DOSES,
        "s": teacher._digest(s),
        "c": teacher._digest(c),
        "kernel": teacher.solver.build_identity(source_cube_periods=p),
    }


def _state(path, s, c, identity):
    with np.load(path, allow_pickle=False) as cp:
        state, ions = json.loads(str(cp["state"])), cp["ions"]
    checksum = state.pop("checksum")
    if (
        checksum != teacher._checksum(state)
        or state["identity"] != identity
        or state["completed"] != DOSES
        or ions.dtype != np.float64
        or ions.shape != c.shape
        or teacher._digest(ions) != state["ions_sha256"]
        or not np.isfinite(ions).all()
        or np.any(ions < 0)
        or np.any(ions > c)
    ):
        raise ValueError(f"Invalid signed path-convergence checkpoint at {path}")
    e = np.sum(s, dtype=np.longdouble)
    escaped, pending = state["escaped"], state["pending"]
    if (
        not np.isfinite([escaped, pending]).all()
        or min(escaped, pending) < 0
        or abs(e - np.sum(ions, dtype=np.longdouble) - escaped - pending)
        > 2e-10 * (e if e else 1.0)
    ):
        raise ValueError("Independent teacher photon ledger failed")
    return 1.0 - ions / c, {"escaped": escaped, "pending": pending}


def case_dir(out, source, arm, period, directions):
    """Return the registered location of a fine reference or its matched coarse control."""
    if directions == 384 and source == "historical" and period in (12, 16):
        return out / source / arm / f"path{period}_d384"
    if directions == ORDER:
        return out / source / arm / f"path{period}"
    raise ValueError("Unregistered matched path or angular order")


def run(source, parent, out, arm, p, threads, *, directions=ORDER):
    """Resume one matched folded transport, or reuse the verified archived 8L field."""
    periods = DEVELOPMENT_PERIODS if source == "controlled" else PERIODS
    if p not in periods or not 1 <= threads <= 32:
        raise ValueError("Invalid path length or thread count")
    s, c, old = _inputs(source, parent, arm, need_baseline=p == 8)
    ident = _identity(source, arm, s, c, p, directions)
    folder = case_dir(out, source, arm, p, directions)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "solve.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if p == 8 and old is not None:
            return
        teacher._solve_doses(
            s,
            c,
            Z,
            ident["box"],
            (p, directions, DOSES),
            threads,
            folder,
            ident,
            folded=True,
        )
        field, inventory = _state(folder / "checkpoint.npz", s, c, ident)
        write(
            folder / "result.json",
            receipt.signed(
                {"identity": ident, "field_sha256": teacher._digest(field), **inventory}
            ),
        )


def _field_stats(x, s, c, ledger):
    atoms = float(np.sum(c, dtype=np.longdouble))
    emitted = float(np.sum(s, dtype=np.longdouble))
    absorbed = float(np.sum((1.0 - x) * c, dtype=np.longdouble))
    escaped, pending = ledger["escaped"], ledger["pending"]
    resid = abs(emitted - absorbed - escaped - pending) / (emitted if emitted else 1.0)
    if (
        not np.isfinite([escaped, pending, resid]).all()
        or min(escaped, pending) < 0
        or resid > 2e-10
        or x.shape != c.shape
        or not np.isfinite(x).all()
        or np.any(x < 0)
        or np.any(x > 1)
    ):
        raise ValueError("Teacher field or photon budget is not physical")
    labels = _periodic_labels(x > 0.9)
    sizes = np.bincount(labels.ravel())[1:]
    return {
        "volume_xhi": float(x.mean()),
        "mass_xhi": float(np.average(x, weights=c)),
        "strong_neutral_cells": int(np.count_nonzero(labels)),
        "islands": int(np.count_nonzero(sizes)),
        "largest_island_cells": int(sizes.max(initial=0)),
        "escaped_per_H": escaped / atoms,
        "pending_per_H": pending / atoms,
        "emitted_per_H": emitted / atoms,
        "absorbed_per_H": absorbed / atoms,
        "relative_photon_residual": resid,
        "field_sha256": teacher._digest(x),
    }


def _pair(x, y, c, box, short, long, stats):
    mask = _mask_scores(x > 0.9, y > 0.9, x - y)
    objects = _islands(x > 0.9, y > 0.9, y > 0.9)
    power = metrics._power(x, y, c, box)
    primary = [b for b in power["bins"] if b["primary"]]
    for key in ("raw", "normalized"):
        power["primary_" + key + "_max"] = max(
            (
                abs(b["signed_" + key])
                for b in primary
                if b["signed_" + key] is not None
            ),
            default=None,
        )
    short_mean, long_mean = (float(np.mean(a * c)) for a in (x, y))
    for b in power["bins"]:
        p, r = b["prediction_power"], b["reference_power"]
        b["raw_power_long_minus_short"] = r - p
        b["absolute_raw_power_difference"] = abs(r - p)
        a = p / short_mean**2 if short_mean > 0 else None
        d = r / long_mean**2 if long_mean > 0 else None
        b["normalized_power_short"], b["normalized_power_long"] = a, d
        b["normalized_difference_long_minus_short"] = (
            d - a if a is not None and d is not None else None
        )
    return {
        "short": short,
        "long": long,
        "volume_change_pp": 100
        * (stats[long]["volume_xhi"] - stats[short]["volume_xhi"]),
        "mass_change_pp": 100 * (stats[long]["mass_xhi"] - stats[short]["mass_xhi"]),
        "escaped_change_per_H": stats[long]["escaped_per_H"]
        - stats[short]["escaped_per_H"],
        "pending_change_per_H": stats[long]["pending_per_H"]
        - stats[short]["pending_per_H"],
        "shared_neutral": mask["tp"],
        "only_short": mask["fp"],
        "only_long": mask["fn"],
        "strong_neutral_iou": mask["iou"],
        "short_precision": mask["precision"],
        "short_recall": mask["recall"],
        "grid_pass_95pct": mask["pass_95pct"],
        "islands_short_without_overlap": objects["false_islands"],
        "islands_long_without_overlap": objects["missed_islands"],
        "long_islands_linking_multiple_short": objects["split_teacher_islands"],
        "short_islands_linking_multiple_long": objects["merged_predicted_islands"],
        "island_matches_iou_above_half": objects["matched_iou_gt_half"],
        "continuous_mae": mask["mae"],
        "continuous_max_abs_delta": float(np.max(abs(x - y))),
        "power": power,
    }


def print_comparisons(result):
    """Print all pairwise changes with their spectral domain and response convention."""
    lines = [
        "arm lengths only_short only_long max_raw[%] max_normalized[%] delta_escape/H delta_pending/H"
    ]

    def percent(v):
        return "undefined" if v is None else f"{100 * v:.4g}"

    for arm, pairs in result["field_comparisons"].items():
        for pair in pairs:
            p = pair["power"]
            lines.append(
                f"{arm} {pair['short']}->{pair['long']} {pair['only_short']} {pair['only_long']} "
                f"{percent(p['raw_max'])} {percent(p['normalized_max'])} "
                f"{pair['escaped_change_per_H']:.4g} {pair['pending_change_per_H']:.4g}"
            )
    lines += [result["contrast_definition"], "periods volume[pp] mass[pp]"]
    for p in result["periods"]:
        row = result["paired_responses_pp"][str(p)]
        lines.append(f"{p} {row['volume_xhi']:.6g} {row['mass_xhi']:.6g}")
    sys.stdout.write("\n".join(lines) + "\n")


def report(source, parent, out):
    """Compare every available domain pair, holding all native inputs and solver controls fixed."""
    periods = DEVELOPMENT_PERIODS if source == "controlled" else PERIODS
    arms = epochs.ARMS if source in CONTROLLED_SEEDS else ("rising", "falling")
    seed, box = _case(source, arms[0])
    stats, comparisons, inputs = {}, {}, {}
    cap = None
    for arm in arms:
        s, c, old = _inputs(source, parent, arm)
        if cap is not None and not np.array_equal(cap, c):
            raise ValueError("Arms have different density grids")
        cap = c
        inputs[arm] = {
            "source_sha256": teacher._digest(s),
            "capacity_sha256": teacher._digest(c),
        }
        xs, stats[arm] = {}, {}
        for p in periods:
            if p == 8 and old is not None:
                field, ledger = old
            else:
                place = out / source / arm / f"path{p}" / "checkpoint.npz"
                field, ledger = _state(place, s, c, _identity(source, arm, s, c, p))
            xs[p] = field
            stats[arm][p] = _field_stats(field, s, c, ledger)
        comparisons[arm] = [
            _pair(xs[p], xs[q], c, box, p, q, stats[arm])
            for p, q in combinations(periods, 2)
        ]
    budget = [stats[a][8]["emitted_per_H"] for a in arms]
    scale = max(budget)
    mismatch = abs(budget[0] - budget[1]) / scale if scale else 0.0
    from research.pc_transfer_emulator.budget_match.native import BUDGET_RTOL

    if mismatch > 2 * BUDGET_RTOL / (1 - BUDGET_RTOL):
        raise ValueError("Source-placement arms have different total emission budgets")
    # Apply the same signed contrast to volume- and mass-weighted neutral fractions.
    contrast = {
        p: {
            k: 100 * (stats[arms[0]][p][k] - stats[arms[1]][p][k])
            for k in ("volume_xhi", "mass_xhi")
        }
        for p in periods
    }
    delta = []
    for p, q in combinations(periods, 2):
        row = {
            "short": p,
            "long": q,
            **{k + "_change_pp": contrast[q][k] - contrast[p][k] for k in contrast[p]},
        }
        row["both_changes_within_1pp"] = all(
            abs(contrast[q][k] - contrast[p][k]) <= 1.0 for k in contrast[p]
        )
        delta.append(row)
    terminal = periods[-3:]
    selected = [
        row for arm in arms for row in comparisons[arm] if row["short"] in terminal
    ]
    terminal_metrics = {
        "periods": list(terminal),
        "field_pairs": len(selected),
        "strong_neutral_grid_pass_95pct": all(r["grid_pass_95pct"] for r in selected),
        "all_raw_and_normalized_shells_pass_5pct": all(
            r["power"]["pass"] for r in selected
        ),
        "all_primary_raw_and_normalized_shells_pass_5pct": all(
            r["power"]["primary_pass"] for r in selected
        ),
        "both_paired_response_changes_within_1pp": all(
            r["both_changes_within_1pp"] for r in delta if r["short"] in terminal
        ),
        "max_abs_escaped_change_per_H": max(
            abs(r["escaped_change_per_H"]) for r in selected
        ),
        "max_abs_pending_change_per_H": max(
            abs(r["pending_change_per_H"]) for r in selected
        ),
    }
    for name in (
        "raw_max",
        "normalized_max",
        "primary_raw_max",
        "primary_normalized_max",
    ):
        terminal_metrics[name] = max(
            (r["power"][name] for r in selected if r["power"][name] is not None),
            default=None,
        )
    terminal_metrics["max_changed_strong_cells"] = max(
        r["only_short"] + r["only_long"] for r in selected
    )
    for name in ("volume_xhi_change_pp", "mass_xhi_change_pp"):
        terminal_metrics["max_abs_" + name] = max(
            abs(row[name]) for row in delta if row["short"] in terminal
        )
    value = {
        "scope": source,
        "seed": seed,
        "redshift": Z,
        "box_cMpc": box,
        "periods": list(periods),
        "domain_definition": "Side length of the source-centred escape cube divided by box length",
        "relative_emission_budget_difference": mismatch,
        "directions": ORDER,
        "doses": DOSES,
        "boundary": "source_periodic_cube",
        "strong_neutral_threshold_exclusive": 0.9,
        "inputs": inputs,
        "contrast_definition": f"{arms[0]} minus {arms[1]}, percentage points",
        "power_definition": "short divided by long minus one, for the power of xHI times density in units of the mean density. Mean-normalized power also divides by the square of the individual field mean.",
        "folded_kernel": teacher.solver.build_identity(source_cube_periods=8),
        "nH_mean_comoving_cm3": teacher.CAMPAIGN_NH,
        "sigma_cm2": teacher.CAMPAIGN_SIGMA,
        "domains": stats,
        "field_comparisons": comparisons,
        "paired_responses_pp": contrast,
        "paired_response_changes": delta,
        "three_longest": terminal_metrics,
    }
    path = out / source / "path_stability.json"
    # JSON object keys are strings; use their serialized form before signing.
    write(path, receipt.signed(json.loads(json.dumps(value, allow_nan=False))))
    print_comparisons(receipt.read_result(path))
    sys.stdout.write(f"Verified {path}\n")
    return value


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "report"))
    cli.add_argument(
        "--cohort", choices=(*CONTROLLED_SEEDS, "historical"), default="controlled"
    )
    cli.add_argument("--parent", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--arm", choices=(*epochs.ARMS, *teacher.SLOPES))
    cli.add_argument("--periods", choices=DEVELOPMENT_PERIODS, type=int)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--directions", choices=(384, ORDER), type=int, default=ORDER)
    opts = cli.parse_args()
    if opts.action == "run" and opts.arm and opts.periods:
        run(
            opts.cohort,
            opts.parent,
            opts.output,
            opts.arm,
            opts.periods,
            opts.threads,
            directions=opts.directions,
        )
    elif opts.action == "report":
        report(opts.cohort, opts.parent, opts.output)
    else:
        cli.error("Run requires --arm and --periods")
