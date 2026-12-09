"""Compare 32, 64, 128 and optional 256 equal pulses on the same historical 8L teachers."""

import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.budget_match.native import BUDGET_RTOL
from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_successor_gadi as schedule
from . import island_successor_gadi_score as matched
from . import island_teacher_path_audit as path
from . import island_teacher_path_gadi as teachers
from . import island_v3_gadi_data as data
from . import island_v3_study as metrics

ARMS = ("rising", "falling")
SCHEMA = "historical-teacher-dose-convergence-v1"
WORKER = (
    "research/pc_transfer_emulator/photon_accounting/island_dose_convergence_gadi.pbs"
)


def _baseline(study, fine, arm):
    s, c, old = path._inputs("historical", study, arm)
    if old is None:
        x, lg, _ = matched._read_ref(fine, arm, 8, path.ORDER, s, c)
    else:
        x, lg = old
    if c.shape != (128,) * 3 or s.shape != c.shape:
        raise ValueError("Unexpected historical L256 grid")
    return s, c, x, lg


def _identity(arm, s, c, doses):
    return {
        **path._identity("historical", arm, s, c, 8),
        "experiment": "dose_convergence",
        "doses": doses,
        "nH_mean_comoving_cm3": path.teacher.CAMPAIGN_NH,
        "sigma_cm2": path.teacher.CAMPAIGN_SIGMA,
        "exhaustion_tolerance": path.teacher.TOLERANCE,
    }


def _inventory(low, high):
    inventory = {}
    for name in ("escaped", "pending", "unabsorbed"):
        a, b = float(low[name + "_per_H"]), float(high[name + "_per_H"])
        tolerance = max(metrics.RESERVE_ATOL_PER_H, metrics.RESERVE_RTOL * b)
        inventory[name] = {
            "lower_per_H": a,
            "higher_per_H": b,
            "higher_minus_lower_per_H": b - a,
            "relative_change_using_higher": (b - a) / b if b > 0 else None,
            "tolerance_per_H": tolerance,
            "pass": abs(b - a) <= tolerance,
        }
    return inventory


def _stats(x, s, c, lg):
    row = path._field_stats(x, s, c, {key: float(value) for key, value in lg.items()})
    row["unabsorbed_per_H"] = row["escaped_per_H"] + row["pending_per_H"]
    return row


def _metadata(folder, arm, doses):
    pathname = folder / "checkpoint.npz"
    if not pathname.is_file():
        return None
    with np.load(pathname, allow_pickle=False) as cp:
        state = json.loads(str(cp["state"]))
    digest = state.pop("checksum", None)
    ident = state["identity"]
    if (
        path.teacher._checksum(state) != digest
        or (ident["experiment"], ident["arm"], ident["doses"])
        != ("dose_convergence", arm, doses)
        or (
            ident["cohort"],
            ident["seed"],
            ident["z"],
            ident["periods"],
            ident["directions"],
        )
        != ("historical", 107097, path.Z, 8, path.ORDER)
        or not 0 <= state["completed"] <= doses
    ):
        raise ValueError(f"Corrupt or unrelated dose checkpoint at {folder}")
    return state, digest


def _receipt(output, arm, doses, revision):
    folder = output / arm / f"dose{doses}"
    if not (folder / "result.json").exists():
        return None
    row = data.read_result(folder / "result.json")
    meta = _metadata(folder, arm, doses)
    if (
        row["schema"] != SCHEMA
        or row["revision"] != revision
        or not meta
        or meta[0]["completed"] != doses
        or meta[0]["identity"] != row["identity"]
        or meta[1] != row["checkpoint_checksum"]
    ):
        raise ValueError(f"Checkpoint and receipt disagree at {folder}")
    return row


def _failed(row, lower):
    return not row["comparisons"][str(lower)]["inventory"]["unabsorbed"]["pass"]


def _requested(output, name, revision):
    opt = output / (name + ".json")
    if not opt.is_file():
        return False
    if data.read_result(opt) != {
        "requested": True,
        "revision": revision,
        "option": name,
    }:
        raise ValueError(f"Invalid refinement request at {opt}")
    return True


def _task(output, arm):
    # Reconnect active work, but allocate a fresh worker when the previous one
    # has already committed to stopping at the lower ceiling.
    for previous, request in ((128, "allow256"), (64, "force128")):
        if (output / arm / f"stop{previous}.json").is_file() and (
            output / (request + ".json")
        ).is_file():
            return f"doses{2 * previous}_" + arm
    return "doses_" + arm


def run(study, fine, output, arm, revision, threads, *, force128=False, allow256=False):
    """Run genuine equal-fluence folded teachers and checkpoint every finished dose."""
    if arm not in ARMS or not 1 <= threads <= 32:
        raise ValueError("Invalid historical arm or thread count")
    with schedule._lock(output / arm, "run"):
        s, c, x, lg = _baseline(study, fine, arm)
        fields, stats = {32: x}, {32: _stats(x, s, c, lg)}
        atoms = float(np.sum(c, dtype=np.longdouble))
        for doses in (64, 128, 256):
            ident = _identity(arm, s, c, doses)
            folder = output / arm / f"dose{doses}"
            folder.mkdir(parents=True, exist_ok=True)
            previous = _receipt(output, arm, doses, revision)
            field, audit = path.teacher._solve_doses(
                s,
                c,
                path.Z,
                256.0,
                (8, path.ORDER, doses),
                threads,
                folder,
                ident,
                folded=True,
            )
            lg = {
                "escaped": audit["boundary_per_H"] * atoms,
                "pending": audit["pending_per_H"] * atoms,
            }
            stats[doses] = _stats(field, s, c, lg)
            state, digest = _metadata(folder, arm, doses)
            if state["completed"] != doses or state["identity"] != ident:
                raise ValueError(
                    f"Folded solver did not finish its registered doses at {folder}"
                )
            if previous:
                if (
                    previous["baseline_stats"] != stats[32]
                    or previous["stats"] != stats[doses]
                ):
                    raise ValueError(
                        f"Archived reference or completed field changed at {folder}"
                    )
                row = previous
            else:
                comparisons = {}
                for lower, lower_field in fields.items():
                    pair = path._pair(lower_field, field, c, 256.0, lower, doses, stats)
                    pair["lower_doses"] = pair.pop("short")
                    pair["higher_doses"] = pair.pop("long")
                    delta = np.abs(lower_field - field)
                    pair["p99_abs_delta_xhi"] = float(np.quantile(delta, 0.99))
                    pair["cells_abs_delta_xhi_gt_0p1"] = int(
                        np.count_nonzero(delta > 0.1)
                    )
                    pair["inventory"] = _inventory(stats[lower], stats[doses])
                    comparisons[str(lower)] = pair
                row = {
                    "schema": SCHEMA,
                    "revision": revision,
                    "identity": ident,
                    "baseline_doses": 32,
                    "baseline_stats": stats[32],
                    "stats": stats[doses],
                    "checkpoint_checksum": digest,
                    "comparisons": comparisons,
                }
                _save(folder / "result.json", data.signed(row))
            fields[doses] = field
            if doses < 256:
                with schedule._lock(output, "refinement"):
                    if doses == 64:
                        advance = (
                            force128
                            or _requested(output, "force128", revision)
                            or _failed(row, 32)
                        )
                    else:
                        advance = (
                            allow256 or _requested(output, "allow256", revision)
                        ) and _failed(row, 64)
                    if not advance:
                        schedule._pin(
                            output / arm / f"stop{doses}.json", {"revision": revision}
                        )
                        break


def _contrasts(levels, results):
    """Compute the two matched-volume/mass contrasts for every jointly observed exposure."""
    shared = sorted(set.intersection(*(set(levels[a]) for a in ARMS)), key=int)
    contrasts, changes = {}, {}
    if shared:
        rows = [results[a]["64"] for a in ARMS]
        rising, falling = (r["baseline_stats"]["emitted_per_H"] for r in rows)
        if rows[0]["identity"]["c"] != rows[1]["identity"]["c"] or abs(
            rising - falling
        ) > max(rising, falling) * 2 * BUDGET_RTOL / (1 - BUDGET_RTOL):
            raise ValueError("Arms have different density or unmatched photon budgets")
    for d in shared:
        contrasts[d] = {
            k: 100 * (levels["rising"][d][k] - levels["falling"][d][k])
            for k in ("volume_xhi", "mass_xhi")
        }
    for a, b in itertools.combinations(shared, 2):
        change = {k: contrasts[b][k] - contrasts[a][k] for k in contrasts[a]}
        changes[a + "_to_" + b] = {
            **change,
            "both_within_1pp": all(abs(v) <= 1 for v in change.values()),
        }
    return contrasts, changes


def summary(output, revision, *, force128=False, allow256=False):
    """Compare slopes only where both equal-dose endpoint fields exist."""
    force128 = force128 or _requested(output, "force128", revision)
    allow256 = allow256 or _requested(output, "allow256", revision)
    pending, levels, refs, results, refinement = {}, {}, {}, {}, {}
    for arm in ARMS:
        rows = {d: _receipt(output, arm, d, revision) for d in (64, 128, 256)}
        low, high, deepest = (rows[d] for d in (64, 128, 256))
        if (deepest and not high) or (high and not low):
            raise ValueError("Missing lower comparator for an existing dose receipt")
        if deepest and (not allow256 or not _failed(high, 64)):
            raise ValueError(
                "256-dose endpoint without a registered 64-to-128 reserve failure"
            )
        results[arm] = {str(d): row for d, row in rows.items() if row}
        levels[arm], pending[arm], refs[arm] = {}, [], {}
        if force128:
            refinement[arm] = "both_arms_requested"
        elif not low:
            refinement[arm] = "awaiting_64"
        else:
            refinement[arm] = (
                "32_to_64_reserve_failed"
                if _failed(low, 32)
                else "32_to_64_reserve_passed"
            )
        if not low:
            pending[arm].append(64)
            if force128:
                pending[arm].append(128)
            continue
        levels[arm]["32"] = low["baseline_stats"]
        for n, row in results[arm].items():
            if row["baseline_stats"] != low["baseline_stats"] or any(
                row["identity"][k] != v
                for k, v in low["identity"].items()
                if k != "doses"
            ):
                raise ValueError("Registered doses use different native inputs")
            levels[arm][n] = row["stats"]
            refs[arm][n] = path.teacher._checksum(row)
        if not high and (force128 or _failed(low, 32)):
            pending[arm].append(128)
        if high and allow256 and _failed(high, 64) and not deepest:
            pending[arm].append(256)
    contrasts, changes = _contrasts(levels, results)
    common = {}
    for arm in ARMS:
        for doses, row in results[arm].items():
            for d, p in row["comparisons"].items():
                common.setdefault(arm, {})[d + "_to_" + doses] = {
                    "inventory": p["inventory"],
                    "volume_change_pp": p["volume_change_pp"],
                    "mass_change_pp": p["mass_change_pp"],
                    "mae": p["continuous_mae"],
                    "max_abs_delta": p["continuous_max_abs_delta"],
                    "neutral_iou": p["strong_neutral_iou"],
                    "neutral_precision": p["short_precision"],
                    "neutral_recall": p["short_recall"],
                    "raw_power_max": p["power"]["raw_max"],
                    "normalized_power_max": p["power"]["normalized_max"],
                    "power_pass": p["power"]["pass"],
                }
    terminal = {}
    for arm, records in results.items():
        if records:
            n = max(map(int, records))
            terminal[arm] = {
                "compared_doses": [n // 2, n],
                "reserve_pass": not _failed(records[str(n)], n // 2),
            }
    return {
        "schema": SCHEMA + "-pair",
        "revision": revision,
        "seed": 107097,
        "redshift": path.Z,
        "directions": path.ORDER,
        "periods": 8,
        "box_cMpc": 256.0,
        "threshold_xhi_exclusive": 0.9,
        "force_128_for_both_arms": force128,
        "allow_256_only_after_64_to_128_reserve_failure": allow256,
        "complete": not any(pending.values()),
        "pending_doses": pending,
        "128_refinement_reason": refinement,
        "comparison_definition": "lower and higher refer to exposure counts at fixed source, path, angular order and total emitted photons. Spectral ratios use lower/higher minus one. Paired slopes require both arms at the indicated dose count.",
        "levels": levels,
        "receipt_sha256": refs,
        "field_comparisons": common,
        "finest_measured_reserve_check": terminal,
        "paired_responses_pp": contrasts,
        "paired_response_changes_pp": changes,
        "contrast_definition": "rising minus falling, in percentage points, at equal total emitted photons",
        "reserve_rule": "Test escaped plus pending per H against the higher-dose result; tolerance max(1e-7/H, 5% of higher-dose reserve/H).",
    }


def _stored_summary(output, revision):
    with schedule._lock(output, "report"):
        report = summary(output, revision)
        _save(output / "summary.json", data.signed(report))
        return report


def submit(repo, study, fine, output, revision, *, force128=False, allow256=False):
    """Submit up to two workers and depend on archived or already scheduled 32-dose endpoints."""
    with schedule._lock(output, "submit"):
        schedule._pin(
            output / "campaign.json",
            {"revision": revision, "study": str(study), "fine": str(fine)},
        )
        with schedule._lock(output, "refinement"):
            for enabled, name in ((force128, "force128"), (allow256, "allow256")):
                if enabled:
                    schedule._pin(
                        output / (name + ".json"),
                        data.signed(
                            {"requested": True, "revision": revision, "option": name}
                        ),
                    )
        report = _stored_summary(output, revision)
        jobs_file = fine / "jobs.json"
        old = schedule._read(jobs_file) if jobs_file.exists() else {}
        tasks = []
        for arm in ARMS:
            if not report["pending_doses"][arm]:
                continue
            dependency = []
            if not teachers._ready(study, fine, arm, 8):
                history = old.get(arm + "_8", [])
                live = schedule.current_job(history[-1]) if history else None
                if not live:
                    raise ValueError(
                        f"Missing active or completed {arm} 32-dose q1536 reference in {study} and {fine}; point PC_SUCCESSOR_FINE_PATH to the existing matched teacher archive."
                    )
                dependency = [live]
            tasks.append((arm, dependency))
        for arm, dependency in tasks:
            env = {
                "PC_DOSE_REVISION": revision,
                "PC_DOSE_OUTPUT": str(output),
                "PC_DOSE_ARM": arm,
                "PC_DOSE_RUNTIME": str(
                    schedule._read(study / "campaign.json")["parent"]
                ),
            }
            schedule._launch(
                repo, revision, output, _task(output, arm), WORKER, env, dependency
            )
        return report


def main():
    """Submit, resume, or inspect the two-arm dose experiment."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action",
        choices=("submit", "submit128", "submit256", "status", "watch", "worker"),
    )
    cli.add_argument("--revision", required=True)
    for key in ("study", "fine", "path-root", "output-root", "output"):
        cli.add_argument("--" + key, type=Path)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--threads", type=int, default=1)
    a = cli.parse_args()
    if a.action == "worker":
        cfg = schedule._read(a.output / "campaign.json")
        if cfg["revision"] != a.revision:
            raise ValueError("Dose worker revision differs from its campaign")
        run(
            Path(cfg["study"]),
            Path(cfg["fine"]),
            a.output,
            a.arm,
            a.revision,
            a.threads,
        )
        _stored_summary(a.output, a.revision)
        return
    study, out = a.study.resolve(), a.output_root.resolve() / a.revision
    if (
        study.name != teachers.STUDY_COMMIT
        or schedule._read(study / "campaign.json")["commit"] != teachers.STUDY_COMMIT
    ):
        raise ValueError("Expected the pinned L256 historical study")
    record = out / "campaign.json"
    if record.exists():
        cfg = schedule._read(record)
        fine = Path(cfg["fine"])
        if (cfg["study"], cfg["revision"]) != (str(study), a.revision) or (
            a.fine and a.fine.resolve() != fine
        ):
            raise ValueError("Requested inputs disagree with this dose campaign")
    elif a.action in ("submit", "submit128", "submit256"):
        fine, _ = schedule._fine_root(study, a.path_root.resolve(), a.revision, a.fine)
    else:
        cli.exit(1, f"No dose campaign submitted at {out}\n")
    if a.action in ("submit", "submit128", "submit256"):
        submit(
            Path(__file__).resolve().parents[3],
            study,
            fine,
            out,
            a.revision,
            force128=a.action == "submit128",
            allow256=a.action == "submit256",
        )
    transient = 0
    while True:
        report = _stored_summary(out, a.revision)
        for arm, waiting in report["pending_doses"].items():
            counts = []
            for n in waiting:
                m = _metadata(out / arm / f"dose{n}", arm, n)
                counts.append(f"{m[0]['completed'] if m else 0}/{n}")
            sys.stdout.write(f"{arm}: {', '.join(counts) if counts else 'complete'}\n")
        sys.stdout.write(f"Summary {out / 'summary.json'}\n")
        sys.stdout.flush()
        if report["complete"] or a.action != "watch":
            return
        missing = [
            (out / "successor_jobs.json", _task(out, arm))
            for arm in ARMS
            if report["pending_doses"][arm]
        ]
        try:
            failure = schedule._terminal(missing)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            transient += 1
            if transient >= 3:
                raise RuntimeError(
                    "PBS unavailable on three consecutive polls; restart watch"
                ) from exc
            failure = None
        else:
            transient = 0
        if failure:
            latest = _stored_summary(out, a.revision)
            if any(
                failure[0][1] == _task(out, arm) and latest["pending_doses"][arm]
                for arm in ARMS
            ):
                cli.exit(1, failure[1] + "\n")
        time.sleep(60)


if __name__ == "__main__":
    main()
