"""Generate fresh, budget-matched native coevals and folded 8L teacher checkpoints."""

import csv
import fcntl
import json
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from research.pc_native_rt.workflow import _runtime_identity
from research.pc_transfer_emulator.budget_match import native
from research.pc_transfer_emulator.budget_match.score import _load
from research.pc_transfer_emulator.fesc_validation.native import (
    GEOMETRY,
    escape_parameters,
)
from research.pc_transfer_emulator.fesc_validation.protocol import SCENARIOS, redshifts
from research.pc_transfer_emulator.native_replay import replay as stock

from . import final_teacher_check as teacher
from .angular_check import PERIODS, REDSHIFT
from .angular_checkpoint import _neutral
from .path_scan_report import _record
from .pretraining_audit import SPLITS, check_split_manifest

_SPLIT_FOR = {
    seed: split for split in ("train", "validation", "blind") for seed in SPLITS[split]
}


def prospective_name(seed: int, slope: str, directions: int) -> str:
    """Return the case name for a prospective paired late coeval."""
    return f"seed{seed}_z{REDSHIFT:g}_{slope}_path{PERIODS}_d{directions}"


PROSPECTIVE_CASES = {
    prospective_name(seed, slope, count): (seed, REDSHIFT, slope, count)
    for seed in _SPLIT_FOR
    for slope in teacher.SLOPES
    for count in (96, 384, 1536)
}
STUDY_CASES = {
    name: case
    for name, case in PROSPECTIVE_CASES.items()
    if case[3] in ((384, 1536) if _SPLIT_FOR[case[0]] == "blind" else (96, 384))
}


def _parent_series(output: Path, scenario: str, seed: int) -> tuple[Path, dict]:
    """Reproduce the original requested redshift history and retain its target coeval."""
    dest = output / "original" / f"seed{seed}" / scenario
    dest.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(redshifts())
    params = escape_parameters(**SCENARIOS[scenario])
    identity = {
        "seed": seed,
        "geometry": GEOMETRY,
        "native_template_sha256": stock.TEMPLATE_SHA,
        "native_runtime": _runtime_identity(),
        "astro_overrides": params,
    }
    with (dest.parent / f"{scenario}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.exists():
            with TemporaryDirectory(dir=dest.parent) as tmp:
                cold, stage = Path(tmp) / "cold", Path(tmp) / "publish"
                stock.replay(
                    seed,
                    GEOMETRY["dimension"],
                    GEOMETRY["highres_dimension"],
                    GEOMETRY["box_len"],
                    epochs,
                    cold,
                    astro_overrides=params,
                )
                series = json.loads((cold / "native_run.json").read_text())
                if series["identity"] != identity:
                    raise ValueError(
                        f"Unexpected native history identity for {scenario}, seed={seed}"
                    )
                path, _ = native._coeval(cold, series, REDSHIFT)
                stage.mkdir()
                path.rename(stage / path.name)
                path.with_suffix(".json").rename(stage / path.with_suffix(".json").name)
                teacher.write(
                    stage / "native_run.json", {**series, "requested_redshifts": epochs}
                )
                stage.rename(dest)
        series = json.loads((dest / "native_run.json").read_text())
        if series["identity"] != identity or series["requested_redshifts"] != epochs:
            raise ValueError(
                f"Different original native runtime or redshift history at {dest}"
            )
        return dest, series


def _prepare(output: Path, seed: int, slope: str) -> None:
    scenario = f"fid_{slope}"
    records = {s: _parent_series(output, s, seed) for s in ("fid_flat", scenario)}
    if (
        records["fid_flat"][1]["initial_density_sha256"]
        != records[scenario][1]["initial_density_sha256"]
    ):
        raise ValueError(
            f"Flat and slope parents use different initial conditions for seed {seed}"
        )
    base_yield = json.loads(stock.TEMPLATE.read_text())["astro_params"]["POP2_ION"]
    native._match_epoch(output, scenario, seed, REDSHIFT, records, base_yield)


def _inputs(work: Path, case: str) -> tuple[dict, dict]:
    seed, z, slope, count = PROSPECTIVE_CASES[case]
    folder = (
        work / "prospective" / "native" / f"fid_{slope}" / f"seed{seed}" / f"z{z:g}"
    )
    match = native.read_match(folder)
    if (match["seed"], match["z"], match["scenario"]) != (seed, z, f"fid_{slope}"):
        raise ValueError(f"Matched archive has wrong seed, slope or epoch at {folder}")
    receipt = json.loads((folder / "stock_receipt.json").read_text())
    fields = _load(folder / "native.npz", receipt)
    identity = {
        "commit": work.name,
        "case": case,
        "seed": seed,
        "split": _SPLIT_FOR[seed],
        "z": z,
        "slope": slope,
        "variant": f"path{PERIODS}_d{count}",
        "settings": [PERIODS, count, 32],
        "periodic_storage": "fundamental_box",
        "archive_sha256": match["archive_sha256"],
        "target_archive_sha256": match["target_archive_sha256"],
        "ic_sha256": match["initial_density_sha256"],
        "arrays": receipt["array_sha256"],
    }
    return fields, identity


def read_prospective(work: Path, case: str) -> dict:
    """Verify the case receipt, split, ledger and archived neutral-core mask."""
    seed, z, slope, count = PROSPECTIVE_CASES[case]
    row = _record((seed, z, slope, PERIODS), work / case, directions=count)
    who = row["identity"]
    if (
        who["split"] != _SPLIT_FOR[seed]
        or who["periodic_storage"] != "fundamental_box"
        or who["variant"] != f"path{PERIODS}_d{count}"
    ):
        raise ValueError(f"Unexpected split or teacher settings for {case}")
    return row


def load_prospective(work: Path, case: str) -> tuple[dict, np.ndarray]:
    """Read verified native x, s and c arrays and the completed continuous teacher field."""
    row = read_prospective(work, case)
    fields, expected = _inputs(work, case)
    if any(row["identity"][k] != val for k, val in expected.items()):
        raise ValueError(f"Teacher and matched native archive disagree for {case}")
    capacity = fields["c"]
    return fields, _neutral(
        work / case,
        row,
        capacity,
        float(capacity.sum(dtype=np.longdouble)),
        float(fields["s"].sum(dtype=np.longdouble)),
    )


def audit_prospective_splits(
    work: Path, cases: Iterable[str], *, audit_directory: Path | None = None
) -> dict:
    """Check split isolation using the initial-density fingerprints of individual receipts.

    Parameters
    ----------
    work : Path
        Directory holding the completed transport results.
    cases : iterable of str
        Transport case names used in the study.
    audit_directory : Path, optional
        Directory for the temporary manifest when reading an immutable parent study.
    """
    with NamedTemporaryFile(
        mode="w", newline="", suffix=".csv", dir=audit_directory or work
    ) as temp:
        writer = csv.writer(temp)
        writer.writerow(("seed", "split", "ic_sha256", "z", "case"))
        for case in cases:
            who = read_prospective(work, case)["identity"]
            writer.writerow(
                (
                    who["seed"],
                    who["split"],
                    who["ic_sha256"],
                    who["z"],
                    "matched_" + who["slope"],
                )
            )
        temp.flush()
        return check_split_manifest(Path(temp.name))


def run_prospective(work: Path, case: str, threads: int) -> None:
    """Generate an independently seeded matched coeval, then run or resume its 32 doses.

    Parameters
    ----------
    work : Path
        Commit-scoped campaign directory shared by the workers.
    case : str
        An entry of PROSPECTIVE_CASES.
    threads : int
        Allocated OpenMP threads for the folded transport kernel.
    """
    seed, z, slope, count = PROSPECTIVE_CASES[case]
    if threads < 1:
        raise ValueError("Teacher requires a positive thread count")
    _prepare(work / "prospective", seed, slope)
    fields, identity = _inputs(work, case)
    identity["kernel"] = teacher.solver.build_identity(source_cube_periods=PERIODS)
    folder = work / case
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "result.json").is_file():
            if read_prospective(work, case)["identity"] != identity:
                raise ValueError(f"Existing teacher used different inputs at {folder}")
            return
        field, measured = teacher._solve_doses(
            fields["s"],
            fields["c"],
            z,
            GEOMETRY["box_len"],
            (PERIODS, count, 32),
            threads,
            folder,
            identity,
            folded=True,
        )
        core = np.packbits(field > 0.9)
        teacher.archive(folder / "core.npz", core=core)
        row = {
            "identity": identity,
            "threads": threads,
            "core_sha256": teacher._digest(core),
            "mean_B": float((field * fields["c"]).mean()),
            "spectra": teacher.spectra.spectra(field, fields["c"]),
            **measured,
        }
        teacher.write(
            folder / "result.json", {**row, "checksum": teacher._checksum(row)}
        )
