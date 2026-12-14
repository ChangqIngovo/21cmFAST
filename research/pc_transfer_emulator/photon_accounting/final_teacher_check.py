"""Audit late matched-budget finite transport at the native L256 resolution.

Run `python -m research.pc_transfer_emulator.photon_accounting.final_teacher_check
submit` from the Gadi checkout. Repeating the command resumes unfinished jobs.
`status` reports completed cases and prints the paired scientific verdict when
the full matrix is available. Each worker atomically checkpoints every dose.
"""

import argparse
import csv
import fcntl
import getpass
import hashlib
import json
import os
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

from research.pc_analytic import solver
from research.pc_analytic.packed_reference import CAMPAIGN_NH, CAMPAIGN_SIGMA, TOLERANCE
from research.pc_transfer_emulator.budget_match import native, spectra
from research.pc_transfer_emulator.budget_match.score import _checksum, _load
from research.pc_transfer_emulator.fesc_validation.protocol import SEEDS
from research.pc_transfer_emulator.fesc_validation.submit import current_job
from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _pbs, _save
from research.pc_transfer_emulator.validated.run import archive, write

from .campaign import _strict_primary_power, primary_power
from .submit import MATCHED_COMMIT

HERE = Path(__file__).resolve().parent
SCRIPT = "research/pc_transfer_emulator/photon_accounting/final_teacher_check.pbs"
SLOPES = ("falling", "rising")
EPOCHS = (6.4, 6.5)
# (periodic copies along each axis, angular directions, equal emission doses).
SETTINGS = {
    "production": (1, 96, 32),
    "path": (2, 96, 32),
    "directions": (1, 384, 32),
    "doses": (1, 96, 64),
}
CASES = {
    f"seed{s}_z{z:g}_{a}_{v}": (s, z, a, v)
    for s, z, a, v in product(SEEDS, EPOCHS, SLOPES, SETTINGS)
}
SLOPE_TOLERANCE_PP = 1.0


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def _anchor(seed: int, z: float, slope: str) -> dict:
    path = HERE.parent / "budget_match/results_l256/budget_audit.csv"
    with path.open() as stream:
        return next(
            r
            for r in csv.DictReader(stream)
            if int(r["seed"]) == seed
            and float(r["z"]) == z
            and r["case"] == "matched_" + slope
        )


def _solve_doses(
    s: np.ndarray,
    c: np.ndarray,
    z: float,
    box: float,
    settings: tuple,
    threads: int,
    work: Path,
    identity: dict,
    *,
    folded: bool = False,
    retain_doses: tuple[int, ...] = (),
    stop_after: int | None = None,
    deadline: float | None = None,
) -> tuple:
    """Advance exposures, optionally stopping before a new dose at a Unix deadline."""
    periods, directions, doses = settings
    stop = doses if stop_after is None else stop_after
    if type(stop) is not int or not 1 <= stop <= doses:
        raise ValueError(
            "Expected a requested exposure within the complete dose sequence"
        )
    c = np.asarray(c, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    if min(periods, directions, doses) < 1 or doses & (doses - 1):
        raise ValueError(
            "Expected positive settings and exactly representable power-of-two doses"
        )
    emitted, atoms = (float(x.sum(dtype=np.longdouble)) for x in (s, c))
    threshold = TOLERANCE * min(emitted, atoms) / doses
    checkpoint = work / "checkpoint.npz"
    state = {"identity": identity, "completed": 0, "escaped": 0.0, "pending": 0.0}
    ions = np.zeros_like(c)
    if checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as data:
            state, ions = json.loads(str(data["state"])), data["ions"]
        seal = state.pop("checksum", None)
        if (
            seal != _checksum(state)
            or state["identity"] != identity
            or state["ions_sha256"] != _digest(ions)
            or ions.shape != c.shape
            or not 0 <= state["completed"] <= stop
        ):
            raise ValueError(f"Damaged or stale dose checkpoint {checkpoint}")
    copies = 1 if folded else periods
    shape = (copies,) * 3
    source = s / doses if copies == 1 else np.tile(s / doses, shape)
    capacity = c if copies == 1 else np.tile(c, shape)
    cells = len(c)
    for step in range(state["completed"], stop):
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError(f"Paused after dose {step}/{doses} at {work}")
        # The monolithic solver thresholds each dose against the original
        # neutral inventory. Its one-dose entry point uses the current inventory.
        # Rescale its tolerance so the absolute stopping count stays identical.
        neutral = float((c - ions).sum(dtype=np.longdouble))
        normalization = (
            min(emitted / doses, neutral) if neutral > 0 else emitted / doses
        )
        tolerance = threshold / normalization if normalization else TOLERANCE
        stopping = {}
        if tolerance >= 1:
            # A nearly ionized cube can have fewer neutral atoms than the
            # original dose's absolute photon threshold. Keep transporting
            # the full dose, including escape, using that same count directly.
            stopping["absolute_tail_photons"] = threshold * copies**3
            tolerance = TOLERANCE
        result = solver.solve(
            source,
            capacity,
            box_len=box * copies,
            source_cube_periods=periods if folded else 1,
            redshift=z,
            nH_mean_comoving_cm3=CAMPAIGN_NH,
            sigma_cm2=CAMPAIGN_SIGMA,
            directions=directions,
            exposure_steps=1,
            initial_ionized=ions if copies == 1 else np.tile(ions, shape),
            boundary="source_periodic_cube",
            threads=threads,
            max_sweeps=1000000,
            exhaustion_tolerance=tolerance,
            batch_tail_tolerance=max(1.0e-4, tolerance),
            **stopping,
        )
        audit = result["audit"]
        if (
            not audit["complete"]
            or not audit["ledger_passed"]
            or audit["unemitted_photons"] != 0
        ):
            raise ValueError("Incomplete dose or photon accounting failure")
        entire = result["ionized"]
        ions = entire[:cells, :cells, :cells].copy()
        if copies > 1:
            for i, j, k in product(range(copies), repeat=3):
                block = entire[
                    i * cells : (i + 1) * cells,
                    j * cells : (j + 1) * cells,
                    k * cells : (k + 1) * cells,
                ]
                if not np.allclose(block, ions, rtol=0.0, atol=1.0e-12):
                    raise ValueError("Periodic copies lost translation symmetry")
        state.update(
            completed=step + 1,
            escaped=state["escaped"] + audit["escaped_photons"] / copies**3,
            pending=state["pending"] + audit["remaining_photons"] / copies**3,
            ions_sha256=_digest(ions),
        )
        if "absolute_tail_photons" in audit:
            state["absolute_tail_kernel_sha256"] = audit["kernel_source_sha256"]
        signed_state = json.dumps(dict(state, checksum=_checksum(state)))
        if step + 1 in retain_doses:
            archive(
                work / "prefix" / f"dose{step + 1:02d}.npz",
                ions=ions,
                state=signed_state,
            )
        archive(checkpoint, ions=ions, state=signed_state)
        sys.stdout.write(f"dose {step + 1}/{doses}\n")
        sys.stdout.flush()
        del entire, result
    emitted_at_stop = emitted * (stop / doses)
    residual = abs(
        emitted_at_stop
        - ions.sum(dtype=np.longdouble)
        - state["escaped"]
        - state["pending"]
    )
    relative = float(residual / (emitted_at_stop or 1.0))
    if not np.isfinite(relative) or relative > 2.0e-10:
        raise ValueError("Independent final photon ledger disagrees with field")
    neutral = 1.0 - ions / c
    metrics = {
        "xHI_volume": float(neutral.mean()),
        "xHI_mass": float(np.average(neutral, weights=c)),
        "strong_neutral_cells": int((neutral > 0.9).sum()),
        "emitted_per_H": emitted_at_stop / atoms,
        "boundary_per_H": state["escaped"] / atoms,
        "pending_per_H": state["pending"] / atoms,
        "relative_photon_residual": relative,
    }
    if "absolute_tail_kernel_sha256" in state:
        metrics["absolute_tail_kernel_sha256"] = state["absolute_tail_kernel_sha256"]
    return neutral, metrics


def _run(work: Path, matched: Path, case: str, threads: int) -> None:
    seed, z, slope, variant = CASES[case]
    _run_settings(
        work, matched, case, threads, seed, z, slope, variant, SETTINGS[variant]
    )


def _run_settings(
    work: Path,
    matched: Path,
    case: str,
    threads: int,
    seed: int,
    z: float,
    slope: str,
    variant: str,
    settings: tuple[int, int, int],
    *,
    folded: bool = False,
    deadline: float | None = None,
) -> None:
    folder = matched / "native" / f"fid_{slope}" / f"seed{seed}" / f"z{z:g}"
    match = native.read_match(folder)
    receipt = json.loads((folder / "stock_receipt.json").read_text())
    archive_path = folder / "native.npz"
    fields = _load(archive_path, receipt)
    anchor = _anchor(seed, z, slope)
    if (
        match["seed"] != seed
        or match["z"] != z
        or match["scenario"] != f"fid_{slope}"
        or match["archive_sha256"] != anchor["native_sha256"]
        or receipt["array_sha256"]["s"] != anchor["source_sha256"]
    ):
        raise ValueError("Inputs differ from the original Gadi campaign")
    identity = {
        "commit": work.name,
        "case": case,
        "seed": seed,
        "z": z,
        "variant": variant,
        "slope": slope,
        "settings": list(settings),
        "archive_sha256": match["archive_sha256"],
        "target_archive_sha256": match["target_archive_sha256"],
        "ic_sha256": match["initial_density_sha256"],
        "arrays": receipt["array_sha256"],
        "kernel": solver.build_identity(
            source_cube_periods=settings[0] if folded else 1
        ),
    }
    if folded:
        identity["periodic_storage"] = "fundamental_box"
    out = work / case
    out.mkdir(parents=True, exist_ok=True)
    path = out / "result.json"
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if _read(path)["identity"] != identity:
                raise ValueError("Existing result is for different inputs")
            return
        field, result = _solve_doses(
            fields["s"],
            fields["c"],
            z,
            256.0,
            settings,
            threads,
            out,
            identity,
            folded=folded,
            deadline=deadline,
        )
        if variant == "production":
            result["max_abs_archived_mean_error"] = max(
                abs(result[k] - float(anchor["pc_" + k]))
                for k in ("xHI_mass", "xHI_volume")
            )
            if result["max_abs_archived_mean_error"] > 1.0e-7:
                raise ValueError(f"Replayed baseline differs from Gadi: {result}")
        core = np.packbits(field > 0.9)
        archive(out / "core.npz", core=core)
        record = dict(
            identity=identity,
            threads=threads,
            core_sha256=_digest(core),
            spectra=spectra.spectra(field, fields["c"]),
            mean_B=float(np.mean(field * fields["c"])),
            **result,
        )
        write(path, dict(record, checksum=_checksum(record)))


def _read(path: Path) -> dict:
    result = json.loads(path.read_text())
    if result.pop("checksum", None) != _checksum(result):
        raise ValueError(f"Invalid result checksum at {path}")
    return result


def _field_change(
    work: Path, base: dict, refined: dict, *, folders: tuple[Path, Path] | None = None
) -> dict:
    if folders is None:
        folders = (work / base["identity"]["case"], work / refined["identity"]["case"])
    masks = []
    for row, folder in zip((base, refined), folders, strict=True):
        path = folder / "core.npz"
        with np.load(path, allow_pickle=False) as data:
            core = data["core"]
        if _digest(core) != row["core_sha256"]:
            raise ValueError(f"Invalid neutral-core mask in {path}")
        masks.append(core)
    nb, nr = base["strong_neutral_cells"], refined["strong_neutral_cells"]
    tp = int(np.unpackbits(np.bitwise_and(*masks)).sum())
    template, candidate = base["spectra"], refined["spectra"]
    spectra._same_shells(template, candidate)
    power = primary_power(
        candidate["delta2_B"],
        template["delta2_B"],
        np.asarray(template["primary_shell"], dtype=bool),
        refined["mean_B"],
        base["mean_B"],
    )
    strict_power = _strict_primary_power(power)
    endpoint = (base["xHI_volume"] == 0) == (refined["xHI_volume"] == 0)
    return dict(
        core_tp=tp,
        core_fp=nr - tp,
        core_fn=nb - tp,
        precision=tp / nr if nr else None,
        recall=tp / nb if nb else None,
        core_pass=tp >= 0.95 * max(nb, nr),
        endpoint_pass=endpoint,
        strict_power_pass=strict_power,
        field_pass=bool(
            tp >= 0.95 * max(nb, nr) and endpoint and strict_power is not False
        ),
        **power,
    )


def _report(work: Path) -> dict:
    loaded = {}
    for case, (seed, z, slope, variant) in CASES.items():
        path = work / case / "result.json"
        if path.is_file():
            row = _read(path)
            who = row["identity"]
            if (
                who["case"] != case
                or who["commit"] != work.name
                or who["seed"] != seed
                or who["z"] != z
                or who["slope"] != slope
                or who["variant"] != variant
                or who["settings"] != list(SETTINGS[variant])
            ):
                raise ValueError(f"Unexpected identity at {path}")
            loaded[seed, z, slope, variant] = row
    info = {
        "work_directory": str(work),
        "completed": len(loaded),
        "expected": len(CASES),
        "complete": len(loaded) == len(CASES),
    }
    if not info["complete"]:
        return info
    comparisons = []
    for seed, z in product(SEEDS, EPOCHS):
        response, field_changes = {}, {}
        for variant in SETTINGS:
            f, r = (loaded[seed, z, slope, variant] for slope in SLOPES)
            if (
                f["identity"]["arrays"]["c"] != r["identity"]["arrays"]["c"]
                or f["identity"]["ic_sha256"] != r["identity"]["ic_sha256"]
                or f["identity"]["target_archive_sha256"]
                != r["identity"]["target_archive_sha256"]
                or not np.isclose(
                    f["emitted_per_H"], r["emitted_per_H"], rtol=1.0e-6, atol=0
                )
            ):
                raise ValueError(
                    "Pair has different density, initial conditions, or emission budget"
                )
            for slope, row in zip(SLOPES, (f, r), strict=True):
                base = loaded[seed, z, slope, "production"]["identity"]
                if any(
                    row["identity"][key] != base[key]
                    for key in ("arrays", "archive_sha256", "kernel")
                ):
                    raise ValueError(
                        "Refinement changed the input fields or transport implementation"
                    )
                if variant != "production":
                    field_changes.setdefault(variant, {})[slope] = _field_change(
                        work, loaded[seed, z, slope, "production"], row
                    )
            response[variant] = {
                k: 100 * (r[k] - f[k]) for k in ("xHI_volume", "xHI_mass")
            }
        base = response["production"]["xHI_volume"]
        shifts = {
            v: a["xHI_volume"] - base for v, a in response.items() if v != "production"
        }
        stable = all(
            abs(shift) <= SLOPE_TOLERANCE_PP
            and (
                abs(base) < SLOPE_TOLERANCE_PP
                or np.sign(base) * response[v]["xHI_volume"] >= SLOPE_TOLERANCE_PP
            )
            for v, shift in shifts.items()
        )
        comparisons.append(
            {
                "seed": seed,
                "redshift": z,
                "rising_minus_falling_pp": response,
                "volume_response_change_pp": shifts,
                "changes_relative_to_production": field_changes,
                "stable_under_tested_refinements": bool(stable),
            }
        )
    info.update(
        comparisons=comparisons,
        slope_tolerance_pp=SLOPE_TOLERANCE_PP,
        all_slope_checks_passed=all(
            v["stable_under_tested_refinements"] for v in comparisons
        ),
    )
    info["all_field_checks_passed"] = all(
        row["field_pass"]
        for pair in comparisons
        for arms in pair["changes_relative_to_production"].values()
        for row in arms.values()
    )
    info["all_checks_passed"] = (
        info["all_slope_checks_passed"] and info["all_field_checks_passed"]
    )
    write(work / "summary.json", info)
    return info


def _submit(repo: Path, work: Path, matched: Path) -> None:
    previous = json.loads((matched.parent / "campaign.json").read_text())
    parent = Path(previous["parent"])
    if previous["commit"] != MATCHED_COMMIT:
        raise ValueError("Expected the original matched-budget campaign")
    for name in (
        "runtime.env",
        "python_path.txt",
        "compiler_path.txt",
        "native_source_path.txt",
    ):
        if not (parent / name).is_file():
            raise FileNotFoundError(parent / name)
    for seed, z, slope in product(SEEDS, EPOCHS, SLOPES):
        folder = matched / "native" / f"fid_{slope}" / f"seed{seed}" / f"z{z:g}"
        for name in ("native.npz", "match.json", "stock_receipt.json"):
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (work / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = work / "jobs.json"
        jobs = json.loads(path.read_text()) if path.exists() else {}
        script = subprocess.check_output(
            ["git", "-C", repo, "show", f"{work.name}:{SCRIPT}"], text=True
        )
        design = {"commit": work.name, "matched": str(matched), "parent": str(parent)}
        manifest = work / "campaign.json"
        if manifest.exists() and json.loads(manifest.read_text()) != design:
            raise ValueError(
                "This output revision already belongs to a different input campaign"
            )
        _save(manifest, design)
        for case in CASES:
            if (work / case / "result.json").is_file():
                _read(work / case / "result.json")
                continue
            history = jobs.setdefault(case, [])
            if history and current_job(history[-1]):
                continue
            token = hashlib.sha256(
                f"{work}/{case}/{len(history)}".encode()
            ).hexdigest()[:12]
            name = "pf" + token
            log = logs / f"{case}.{len(history) + 1}.log"
            attempt = {"name": name, "log": str(log)}
            history.append(attempt)
            _save(path, jobs)
            env = {
                "PC_FINAL_CASE": case,
                "PC_FINAL_WORK": str(work),
                "PC_FINAL_MATCHED": str(matched),
                "PC_FINAL_PARENT": str(parent),
            }
            got = _pbs(
                ["qsub", "-N", name, "-o", str(log), "-v", ",".join(env)],
                input=script,
                cwd=repo,
                env={**os.environ, **env},
            )
            if got.returncode or not JOB_ID.fullmatch(got.stdout.strip()):
                raise RuntimeError(f"qsub failed for {case}: {got.stdout} {got.stderr}")
            attempt["job_id"] = got.stdout.strip()
            _save(path, jobs)
            sys.stdout.write(f"{case} {attempt['job_id']}\n")
            sys.stdout.flush()
    sys.stdout.write(json.dumps(_report(work), indent=2) + "\n")


def main() -> None:
    """Run, resume or summarize the fixed high-resolution paired checks."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("submit", "status", "worker"))
    cli.add_argument("--root", type=Path)
    cli.add_argument("--matched", type=Path)
    cli.add_argument("--work", type=Path)
    cli.add_argument("--case", choices=CASES)
    cli.add_argument("--threads", type=int, default=1)
    args = cli.parse_args()
    repo = HERE.parents[2]
    if args.action == "worker":
        if not (args.case and args.work and args.matched):
            cli.error("worker requires --case, --matched, --work")
        _run(args.work, args.matched, args.case, args.threads)
        with (args.work / "report.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            sys.stdout.write(json.dumps(_report(args.work), indent=2) + "\n")
        return
    commit = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    runs = (
        Path("/g/data/qp00")
        / (os.getenv("USER") or getpass.getuser())
        / "21cmfast_runs"
    )
    work = (args.root or runs / "pc_final_teacher_checks_L256_v1").resolve() / commit
    if args.action == "submit":
        matched = (
            args.matched
            or Path(
                os.getenv(
                    "PC_ACCOUNTING_MATCHED",
                    runs / "pc_budget_match_L256_v1" / MATCHED_COMMIT,
                )
            )
        ).resolve()
        _submit(repo, work, matched)
    else:
        result = _report(work)
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
        if result.get("all_checks_passed") is False:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
