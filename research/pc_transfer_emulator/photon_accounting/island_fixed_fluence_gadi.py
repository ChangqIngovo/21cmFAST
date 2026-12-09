"""Opt-in fixed-fluence comparison on the original two 107097 Gadi source maps."""

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.budget_match import native
from research.pc_transfer_emulator.gadi_campaign.submit import _save
from research.pc_transfer_emulator.validated.run import archive

from . import island_sparse_gadi as original
from . import island_successor_gadi as jobs
from . import island_v3_gadi_data as data
from . import island_v3_study as metrics

SCALES = (0.999, 0.99999, 1.0, 1.00001, 1.001)
PIVOT = 0.87
WORKER = "research/pc_transfer_emulator/photon_accounting/island_fixed_fluence_gadi.pbs"
SOURCES = {
    "island_monotone_pulse.py": "fd7cac04500a133facf667a765749eef919eb128d248c733fc5b1d382e6dbd47",
    "island_sparse_pulse_audit.py": "60a5c195205748379c57a22b88925c92d6b06070a7f0141da548d783032371e5",
    "island_sparse_pulse_audit.cpp": "6560c3ce1dc8916de0716cfa34d7c168075eb6dd812962ee21cd43e93eff6b59",
}
SETTINGS = {
    "box_cMpc": 256.0,
    "redshift": 6.5,
    "seed": 107097,
    "periods": 8,
    "directions": 1536,
    "pivot": PIVOT,
    "pulse_per_H": PIVOT / 32,
    "scales": list(SCALES),
    "source_sha256": SOURCES,
}


def _check_code():
    if any(
        hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest() != s
        for k, s in SOURCES.items()
    ):
        raise ValueError(
            "Fixed-fluence model differs from the registered implementation"
        )


def _case_ids(study, arm):
    name = f"seed107097_z6.5_{arm}_path8_d1536"
    angular = Path(jobs._read(study / "campaign.json")["angular"])
    _, _, matched = original._folders(study, angular, name)
    record = native.read_match(
        matched / "native" / f"fid_{arm}" / "seed107097" / "z6.5"
    )
    if (record["seed"], record["z"], record["scenario"]) != (107097, 6.5, f"fid_{arm}"):
        raise ValueError("Incorrect historical matched native source")
    return {
        k: record[k]
        for k in ("initial_density_sha256", "target_archive_sha256", "archive_sha256")
    }


def _knot(folder):
    path = folder / "knots.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as cp:
        record = json.loads(str(cp["state"]))
    signature = record.pop("checksum")
    ident = record["identity"]
    if (
        signature != data.teacher._checksum(record)
        or ident["sources"] != SOURCES
        or (ident["periods"], ident["directions"], ident["pivot"], ident["scales"])
        != (8, 1536, PIVOT, list(SCALES))
    ):
        raise ValueError(f"Corrupt or incompatible fixed-fluence checkpoint: {path}")
    return record["step"]


def _read(output, arm, revision, *, verify_fields=True):
    folder = output / arm
    if not (folder / "result.json").exists():
        return None
    row = data.read_result(folder / "result.json")
    if (row["schema"], row["settings"], row["revision"], row["arm"]) != (
        "fixed-fluence-focal-v1",
        SETTINGS,
        revision,
        arm,
    ):
        raise ValueError(f"Unexpected fixed-fluence result at {folder}")
    if verify_fields:
        with np.load(folder / "xHI_scales.npz", allow_pickle=False) as arrays:
            for i, scale in enumerate(SCALES):
                item = row["scaled_ledgers"][i]
                x = arrays[f"x{i}"]
                if (
                    item["scale"] != scale
                    or x.dtype != np.float64
                    or list(x.shape) != row["shape"]
                    or data.teacher._digest(x) != item["xHI_sha256"]
                ):
                    raise ValueError(
                        f"Changed fixed-fluence forecast {scale} at {folder}"
                    )
    return row


def _ledger(pred, scale, s, c):
    atoms = c.sum(dtype=np.longdouble)
    emitted = float(s.sum(dtype=np.longdouble) * scale / atoms)
    absorbed = float(((1.0 - pred["xHI"]) * c).sum(dtype=np.longdouble) / atoms)
    residual = emitted - absorbed - pred["escaped_per_H"] - pred["pending_per_H"]
    fields = (
        "emitted_per_H",
        "absorbed_per_H",
        "field_absorbed_per_H",
        "escaped_per_H",
        "pending_per_H",
        "unabsorbed_per_H",
        "predicted_unabsorbed",
        "relative_photon_residual",
        "field_ledger_residual_per_H",
        "pulse_per_H",
        "lower_knot",
        "upper_knot",
        "fraction",
    )
    inventory = {k: pred[k] for k in fields}
    if (
        not np.isfinite(list(inventory.values())).all()
        or min(pred["escaped_per_H"], pred["pending_per_H"]) < 0
        or pred["pulse_per_H"] != PIVOT / 32
    ):
        raise ValueError("Invalid fixed-fluence inventory")
    relative = abs(residual) / (emitted if emitted else 1.0)
    return {
        "scale": scale,
        "xHI_sha256": data.teacher._digest(pred["xHI"]),
        "measured_emitted_per_H": emitted,
        "measured_absorbed_per_H": absorbed,
        "measured_residual_per_H": residual,
        "independent_ledger_pass": relative <= metrics.LEDGER_TOL
        and pred["relative_photon_residual"] <= metrics.LEDGER_TOL,
        **inventory,
    }


def run(study, fine_root, output, revision, arm):
    """Advance all five amplitudes on one native trajectory, then score its measured response."""
    from . import island_monotone_pulse as pulse

    _check_code()
    folder = output / arm
    with jobs._lock(folder, "measure"):
        if _read(output, arm, revision):
            return
        started = time.perf_counter()
        s, c, x96, coarse, fine, lg, coords = original._references(
            study, fine_root, arm
        )
        source = _case_ids(study, arm)
        stages = {"inputs_seconds": time.perf_counter() - started}
        start_knot = _knot(folder)
        began = time.perf_counter()
        out = pulse.predict_scales(
            s,
            c,
            scales=SCALES,
            redshift=6.5,
            box_len=256.0,
            directions=1536,
            periods=8,
            pivot=PIVOT,
            memory_mib=original.MEMORY_MIB,
            checkpoint=folder / "knots.npz",
        )
        stages["shared_five_scale_solve_seconds"] = time.perf_counter() - began
        began = time.perf_counter()
        ledgers = [_ledger(o, f, s, c) for f, o in zip(SCALES, out, strict=True)]
        field = [o["xHI"] for o in out]
        response = metrics.response_metrics(field)
        central = metrics.assess(
            field[2], fine, coarse, s, c, 6.5, 256.0, out[2], sum(lg.values())
        )
        regions = {}
        for region, points in coords.items():
            values = []
            for point in points:
                idx = tuple(point)
                x = float(field[2][idx])
                values.append(
                    {
                        "ijk": point,
                        "d96": float(x96[idx]),
                        "d384": float(coarse[idx]),
                        "d1536": float(fine[idx]),
                        "central_xHI": x,
                        "central_abs_delta": abs(x - float(fine[idx])),
                        "xHI_by_scale": [float(a[idx]) for a in field],
                    }
                )
            regions[region] = {
                "cells": values,
                "central_mae": float(np.mean([v["central_abs_delta"] for v in values]))
                if values
                else None,
            }
        stages["assessment_seconds"] = time.perf_counter() - began
        began = time.perf_counter()
        archive(folder / "xHI_scales.npz", **{f"x{i}": a for i, a in enumerate(field)})
        stages["field_archive_seconds"] = time.perf_counter() - began
        stages["total_before_receipt_seconds"] = time.perf_counter() - started
        atoms = float(c.sum(dtype=np.longdouble))
        row = {
            "schema": "fixed-fluence-focal-v1",
            "settings": SETTINGS,
            "revision": revision,
            "arm": arm,
            "shape": list(c.shape),
            "matched_native": source,
            "source_sha256": data.teacher._digest(s),
            "capacity_sha256": data.teacher._digest(c),
            "fine_sha256": data.teacher._digest(fine),
            "coarse_sha256": data.teacher._digest(coarse),
            "reference_per_H": {k: v / atoms for k, v in lg.items()},
            "resumed_after_knot": start_knot,
            "completed_knot": _knot(folder),
            "stage_times": stages,
            "max_process_RSS_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "scaled_ledgers": ledgers,
            "central_score": central,
            "fluence_response": response,
            "focal_regions": regions,
            "field_response_and_ledger_pass": central["scientific_pass"]
            and response["pass"]
            and all(r["independent_ledger_pass"] for r in ledgers),
        }
        _save(folder / "result.json", data.signed(row))
        _print_arm(row)


def _print_arm(row):
    sys.stdout.write(
        f"{row['arm']} stage times (seconds) {row['stage_times']}\nscale   emitted/H   absorbed/H   escaped/H   pending/H   field residual/H\n"
    )
    for r in row["scaled_ledgers"]:
        vals = [
            r[k]
            for k in (
                "scale",
                "measured_emitted_per_H",
                "measured_absorbed_per_H",
                "escaped_per_H",
                "pending_per_H",
                "measured_residual_per_H",
            )
        ]
        sys.stdout.write("  ".join(f"{float(v):.9g}" for v in vals) + "\n")


def pair(output, revision):
    """Bind both phase-matched arms to their scores and evaluate the paired slope."""
    from .island_path_forecast_score import _contrast

    rows = {arm: _read(output, arm, revision) for arm in data.ARMS}
    if not all(rows.values()):
        return None
    for k in ("initial_density_sha256", "target_archive_sha256"):
        if len({r["matched_native"][k] for r in rows.values()}) != 1:
            raise ValueError(
                "The two slope predictions must share their IC and target photon budget"
            )
    delta = _contrast(rows["rising"]["central_score"], rows["falling"]["central_score"])
    for k in ("volume", "mass"):
        delta[k]["rising_minus_falling_pp"] = delta[k].pop("dense_minus_diffuse_pp")
    result = {
        "schema": "fixed-fluence-focal-pair-v1",
        "revision": revision,
        "settings": SETTINGS,
        "receipts": {k: data.teacher._checksum(v) for k, v in rows.items()},
        "slope": delta,
        "all_measured_checks_pass": delta["pass"]
        and all(r["field_response_and_ledger_pass"] for r in rows.values()),
    }
    _save(output / "summary.json", data.signed(result))
    return result


def submit(repo, study, fine, out, revision):
    """Reuse the 8L fine references or attach to the existing transport allocations."""
    with jobs._lock(out, "submit"):
        jobs._pin(
            out / "campaign.json",
            {
                "revision": revision,
                "study": str(study),
                "fine": str(fine),
                "settings": SETTINGS,
            },
        )
        tasks = {}
        for arm in data.ARMS:
            if _read(out, arm, revision):
                continue
            deps = []
            if not original.teachers._ready(study, fine, arm, 8):
                journal = fine / "jobs.json"
                history = (
                    jobs._read(journal).get(f"{arm}_8", []) if journal.is_file() else []
                )
                job = jobs.current_job(history[-1]) if history else None
                if not job:
                    raise ValueError(
                        f"No signed or running existing 8L q1536 {arm} reference in {fine}; complete the original focal 8L reference first"
                    )
                deps.append(job)
            tasks[arm] = deps
        for arm, deps in tasks.items():
            env = {
                "PC_FIXED_REVISION": revision,
                "PC_FIXED_RUNTIME": str(jobs._read(study / "campaign.json")["parent"]),
                "PC_FIXED_OUTPUT": str(out),
                "PC_FIXED_ARM": arm,
            }
            jobs._launch(repo, revision, out, "fixed_" + arm, WORKER, env, deps)
        pair(out, revision)


def _monitor(study, fine, out, revision, action):
    transient = 0
    while True:
        pending = []
        for arm in data.ARMS:
            row = _read(out, arm, revision, verify_fields=False)
            if not row:
                if not original.teachers._ready(study, fine, arm, 8):
                    pending.append((fine / "jobs.json", arm + "_8"))
                pending.append((out / "successor_jobs.json", "fixed_" + arm))
                sys.stdout.write(
                    f"{arm}: pending; last completed knot {_knot(out / arm)}\n"
                )
            elif action == "status":
                _print_arm(row)
        sys.stdout.flush()
        if not pending:
            report = pair(out, revision)
            for key in ("volume", "mass"):
                sys.stdout.write(
                    f"rising-minus-falling {key}: {report['slope'][key]}\n"
                )
            sys.stdout.write(
                f"All measured checks pass {report['all_measured_checks_pass']}\n{out / 'summary.json'}\n"
            )
            return
        if action == "status":
            return
        try:
            failure = jobs._terminal(pending)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            transient += 1
            if transient >= 3:
                raise RuntimeError(
                    "PBS unavailable after three checks; restart watch"
                ) from exc
        else:
            transient = 0
            if failure:
                key = failure[0][1]
                if key.endswith("_8"):
                    unfinished = not original.teachers._ready(
                        study, fine, key.removesuffix("_8"), 8
                    )
                else:
                    unfinished = not _read(out, key.removeprefix("fixed_"), revision)
                if unfinished:
                    raise SystemExit(failure[1])
        time.sleep(60)


def main():
    """Submit, monitor or score only the fixed-fluence historical pair."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("submit", "watch", "status", "worker"))
    for f in ("study", "fine", "path-root", "output-root", "output"):
        cli.add_argument("--" + f, type=Path)
    cli.add_argument("--revision", required=True)
    cli.add_argument("--arm", choices=data.ARMS)
    a = cli.parse_args()
    _check_code()
    if a.action == "worker":
        cfg = jobs._read(a.output / "campaign.json")
        if cfg["revision"] != a.revision or cfg["settings"] != SETTINGS:
            raise ValueError("Fixed-fluence job no longer matches its plan")
        run(Path(cfg["study"]), Path(cfg["fine"]), a.output, a.revision, a.arm)
        with jobs._lock(a.output, "summary"):
            pair(a.output, a.revision)
        return
    study = a.study.resolve()
    if (
        study.name != original.teachers.STUDY_COMMIT
        or jobs._read(study / "campaign.json")["commit"] != study.name
    ):
        raise ValueError("The historical L256 source study is required")
    out = a.output_root.resolve() / a.revision
    record = out / "campaign.json"
    if record.exists():
        cfg = jobs._read(record)
        fine = Path(cfg["fine"])
        if (cfg["study"], cfg["revision"], cfg["settings"]) != (
            str(study),
            a.revision,
            SETTINGS,
        ) or (a.fine and a.fine.resolve() != fine):
            raise ValueError("Fixed-fluence campaign inputs changed")
    else:
        fine, _ = jobs._fine_root(study, a.path_root.resolve(), a.revision, a.fine)
    if a.action == "submit":
        submit(Path(__file__).resolve().parents[3], study, fine, out, a.revision)
        return
    if a.action == "watch" and not record.is_file():
        cli.exit(1, "No fixed-fluence campaign to monitor.\n")
    _monitor(study, fine, out, a.revision, a.action)


if __name__ == "__main__":
    main()
