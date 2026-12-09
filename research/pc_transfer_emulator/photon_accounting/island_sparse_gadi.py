"""Optional 8L sparse pulse check on the two historical 107097 coevals at z=6.5."""

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.gadi_campaign.submit import _save
from research.pc_transfer_emulator.validated.run import archive

from . import angular_checkpoint
from . import island_successor_gadi as schedule
from . import island_successor_gadi_score as long
from . import island_teacher_path_audit as path
from . import island_teacher_path_gadi as teachers
from . import island_v3_gadi_data as data
from . import island_v3_study as metrics
from .island_convergence import _folders, _track
from .island_refine_worker import FOCUS_CASE

WORKER = "research/pc_transfer_emulator/photon_accounting/island_sparse_gadi.pbs"
MEMORY_MIB = 144 * 1024
ARMS = data.ARMS


def _checkpoint(pathname):
    if not pathname.is_file():
        return 0
    with np.load(pathname, allow_pickle=False) as a:
        state = json.loads(str(a["state"]))
    seal = state.pop("checksum")
    if seal != data.teacher._checksum(state) or not 0 <= state["completed"] <= 32:
        raise ValueError(f"Invalid sparse dose checkpoint at {pathname}")
    return state["completed"]


def _references(study, fine_root, arm):
    name = f"seed107097_z6.5_{arm}_path8_d1536"
    angular = Path(json.loads((study / "campaign.json").read_text())["angular"])
    s, c, old = path._inputs("historical", study, arm, need_baseline=True)
    dirs, scan, matched = _folders(study, angular, name)
    x96, x384 = angular_checkpoint.load_pair(
        angular, scan, matched, dirs[384].name, (107097, 6.5, arm)
    )
    if old is None:
        x, lg, _ = long._read_ref(fine_root, arm, 8, 1536, s, c)
    else:
        x, lg = old
    # Track the original 96-only 48-cell object selected before the 1536 calculation.
    coords = {}
    if name == FOCUS_CASE:
        focus = _track({96: x96, 384: x384, 1536: x}, angular)
        coords = {k: [r["ijk"] for r in focus[k]["cells"]] for k in ("island", "shell")}
        if len(coords["island"]) != 48:
            raise ValueError("Historical 96-only component changed")
    return s, c, x96, x384, x, lg, coords


def _receipt(output, arm, revision):
    folder = output / arm
    if not (folder / "result.json").exists():
        return None
    row = data.read_result(folder / "result.json")
    if (row["seed"], row["arm"], row["revision"], row["settings"]) != (
        107097,
        arm,
        revision,
        [8, 1536, 32, 2048],
    ):
        raise ValueError(f"Sparse score belongs to another experiment at {folder}")
    with np.load(folder / "xHI.npz", allow_pickle=False) as store:
        x = store["xHI"]
        if (
            list(x.shape) != row["shape"]
            or x.dtype != np.float64
            or data.teacher._digest(x) != row["forecast_sha256"]
        ):
            raise ValueError(f"Changed sparse neutral field at {folder}")
    return row


def run(study, fine_root, output, arm, revision):
    """Solve the native source only and score the resulting continuous field and pulse inventory."""
    from . import island_sparse_pulse_audit as pulse

    folder = output / arm
    with schedule._lock(folder, "measure"):
        if _receipt(output, arm, revision):
            return
        s, c, x96, coarse, fine, ref_ledger, coords = _references(study, fine_root, arm)
        stamps = [data.teacher._digest(a) for a in (s, c, coarse, fine)]
        check = folder / "pulse.npz"
        start_dose = _checkpoint(check)
        attempts_file = folder / "attempts.json"
        attempts = schedule._read(attempts_file) if attempts_file.exists() else []
        attempts.append({"start_dose": start_dose, "utc_start_unix": time.time()})
        _save(attempts_file, attempts)
        start = time.perf_counter()
        pred = pulse.predict(
            s,
            c,
            periods=8,
            directions=1536,
            doses=32,
            redshift=6.5,
            box_len=256.0,
            memory_mib=MEMORY_MIB,
            checkpoint=check,
        )
        elapsed = time.perf_counter() - start
        attempts[-1]["solver_call_seconds"] = elapsed
        _save(attempts_file, attempts)
        field = pred["xHI"]
        ident = json.loads(pred["identity"])
        if (
            ident["shape"],
            ident["redshift"],
            ident["box_len_cMpc"],
            ident["periods"],
            ident["directions"],
            ident["doses"],
            ident["bins_per_octave"],
            ident["source_sha256"],
            ident["capacity_sha256"],
        ) != (list(c.shape), 6.5, 256.0, 8, 1536, 32, 2048, *stamps[:2]):
            raise ValueError("Returned sparse transport uses other inputs or geometry")
        atoms = float(c.sum(dtype=np.longdouble))
        per = float(pred["unabsorbed_per_H"][-1])
        score = metrics.assess(
            field,
            fine,
            coarse,
            s,
            c,
            6.5,
            256.0,
            {"predicted_unabsorbed": per * atoms},
            sum(ref_ledger.values()),
        )
        regions = {}
        for region, points in coords.items():
            rows = []
            for xyz in points:
                idx = tuple(xyz)
                vals = {
                    k: float(a[idx])
                    for k, a in (
                        ("d96", x96),
                        ("d384", coarse),
                        ("d1536", fine),
                        ("sparse", field),
                    )
                }
                rows.append(
                    {
                        "ijk": xyz,
                        **vals,
                        "sparse_abs_delta": abs(vals["sparse"] - vals["d1536"]),
                    }
                )
            regions[region] = {
                "cells": rows,
                "mae_to_d1536": float(np.mean([r["sparse_abs_delta"] for r in rows]))
                if rows
                else None,
            }
        archive(folder / "xHI.npz", xHI=field)
        row = {
            "schema": "sparse-focal-gadi-v1",
            "revision": revision,
            "seed": 107097,
            "redshift": 6.5,
            "arm": arm,
            "settings": [8, 1536, 32, 2048],
            "shape": list(c.shape),
            "source_sha256": stamps[0],
            "capacity_sha256": stamps[1],
            "coarse_sha256": stamps[2],
            "fine_sha256": stamps[3],
            "forecast_sha256": data.teacher._digest(field),
            "solver": ident,
            "solver_memory_limit_MiB": MEMORY_MIB,
            "max_process_RSS_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "completed_doses": 32,
            "resumed_after_doses": start_dose,
            "solver_call_seconds": elapsed,
            "uninterrupted_solver_seconds": elapsed if not start_dose else None,
            "emitted_per_H": pred["emitted_per_H"],
            "escaped_per_H_by_dose": pred["escaped_per_H"].tolist(),
            "pending_per_H_by_dose": pred["pending_per_H"].tolist(),
            "relative_photon_residual_by_dose": pred[
                "relative_photon_residual"
            ].tolist(),
            "reference_escaped_per_H": ref_ledger["escaped"] / atoms,
            "reference_pending_per_H": ref_ledger["pending"] / atoms,
            "score": score,
            "focal_regions": regions,
        }
        _save(folder / "result.json", data.signed(row))


def summary(output, revision):
    """Report the paired rising-minus-falling response after both angular comparisons finish."""
    from .island_path_forecast_score import _contrast

    pair = {arm: _receipt(output, arm, revision) for arm in ARMS}
    if not all(pair.values()):
        return None
    contrast = _contrast(pair["rising"]["score"], pair["falling"]["score"])
    for k in ("volume", "mass"):
        contrast[k]["rising_minus_falling_pp"] = contrast[k].pop(
            "dense_minus_diffuse_pp"
        )
    result = {
        "schema": "sparse-focal-gadi-pair-v1",
        "seed": 107097,
        "redshift": 6.5,
        "settings": [8, 1536, 32, 2048],
        "revision": revision,
        "scores": {a: data.teacher._checksum(v) for a, v in pair.items()},
        "field_gates": {a: v["score"]["gates"] for a, v in pair.items()},
        "slope": contrast,
        "all_field_and_slope_checks_pass": all(
            v["score"]["scientific_pass"] for v in pair.values()
        )
        and contrast["pass"],
    }
    _save(output / "summary.json", data.signed(result))
    return result


def submit(repo, study, fine, fine_rev, output, revision):
    """Schedule at most two independent sparse solves, reusing or acquiring only their 8L labels."""
    with schedule._lock(output, "submit"):
        schedule._pin(
            output / "campaign.json",
            {
                "revision": revision,
                "study": str(study),
                "fine": str(fine),
                "fine_revision": fine_rev,
            },
        )
        teachers.submit(
            repo, fine_rev, study, fine, cases=tuple((arm, 8) for arm in ARMS)
        )
        original = fine / "jobs.json"
        jobs = schedule._read(original) if original.exists() else {}
        for arm in ARMS:
            if _receipt(output, arm, revision):
                continue
            deps = (
                []
                if teachers._ready(study, fine, arm, 8)
                else [jobs[f"{arm}_8"][-1]["job_id"]]
            )
            env = {
                "PC_SPARSE_REVISION": revision,
                "PC_SPARSE_RUNTIME": str(
                    schedule._read(study / "campaign.json")["parent"]
                ),
                "PC_SPARSE_OUTPUT": str(output),
                "PC_SPARSE_ARM": arm,
            }
            schedule._launch(repo, revision, output, "pulse_" + arm, WORKER, env, deps)
        summary(output, revision)


def progress(study, fine, output, revision):
    """Show completed pulse counts and identify each missing signed reference or model result."""
    pending = []
    for arm in ARMS:
        if not teachers._ready(study, fine, arm, 8):
            pending.append((fine / "jobs.json", arm + "_8"))
        done = _receipt(output, arm, revision)
        n = 32 if done else _checkpoint(output / arm / "pulse.npz")
        sys.stdout.write(
            f"{arm}: {n}/32 doses, receipt {'available' if done else 'pending'}\n"
        )
        if not done:
            pending.append((output / "successor_jobs.json", "pulse_" + arm))
    return pending


def main():
    """Run the explicitly requested two-arm offline sparse solver audit."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("submit", "status", "watch", "worker"))
    for flag in ("study", "fine", "path-root", "output-root", "output"):
        cli.add_argument("--" + flag, type=Path)
    cli.add_argument("--revision", required=True)
    cli.add_argument("--arm", choices=ARMS)
    a = cli.parse_args()
    if a.action == "worker":
        cfg = schedule._read(a.output / "campaign.json")
        if cfg["revision"] != a.revision:
            raise ValueError("Sparse PBS revision changed")
        run(Path(cfg["study"]), Path(cfg["fine"]), a.output, a.arm, a.revision)
        with schedule._lock(a.output, "report"):
            summary(a.output, a.revision)
        return
    study = a.study.resolve()
    if (
        study.name != teachers.STUDY_COMMIT
        or schedule._read(study / "campaign.json")["commit"] != teachers.STUDY_COMMIT
    ):
        raise ValueError("Expected original L256 study")
    out = a.output_root.resolve() / a.revision
    record = out / "campaign.json"
    if record.exists():
        cfg = schedule._read(record)
        fine, rev = Path(cfg["fine"]), cfg["fine_revision"]
        if (
            cfg["study"] != str(study)
            or cfg["revision"] != a.revision
            or (a.fine and fine != a.fine.resolve())
        ):
            raise ValueError("Sparse source archive differs from campaign")
    else:
        fine, rev = schedule._fine_root(
            study, a.path_root.resolve(), a.revision, a.fine
        )
    if a.action == "submit":
        submit(Path(__file__).resolve().parents[3], study, fine, rev, out, a.revision)
        return
    if a.action == "watch" and not record.exists():
        cli.exit(1, "No sparse audit submitted at this revision.\n")
    transient = 0
    while True:
        missing = progress(study, fine, out, a.revision)
        sys.stdout.flush()
        if not missing:
            row = summary(out, a.revision)
            sys.stdout.write(
                f"{out / 'summary.json'}; all field/slope checks passed {row['all_field_and_slope_checks_pass']}\n"
            )
            return
        if a.action == "status":
            sys.stdout.write(f"Output {out}\n")
            return
        try:
            failure = schedule._terminal(missing)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            transient += 1
            if transient >= 3:
                raise RuntimeError(
                    "PBS unavailable on three consecutive checks; restart watch"
                ) from exc
        else:
            transient = 0
            if failure and failure[0] in progress(study, fine, out, a.revision):
                cli.exit(1, failure[1] + "\n")
        time.sleep(60)


if __name__ == "__main__":
    main()
