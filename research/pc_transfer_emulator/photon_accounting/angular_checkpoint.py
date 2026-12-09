"""Reconstruct continuous neutral fractions from final, folded angular checkpoints."""

import json
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.budget_match import native
from research.pc_transfer_emulator.budget_match.score import _checksum, _load

from .angular_check import CASES, PERIODS, VARIANT, baseline_folder, check_baseline
from .final_teacher_check import _digest
from .path_scan_report import LEDGER_TOL, _record


def _neutral(
    folder: Path, row: dict, capacity: np.ndarray, atoms: float, emitted: float
) -> np.ndarray:
    path = folder / "checkpoint.npz"
    with np.load(path, allow_pickle=False) as data:
        state, ions = json.loads(str(data["state"])), data["ions"]
    seal = state.pop("checksum", None)
    if (
        seal != _checksum(state)
        or state["identity"] != row["identity"]
        or state["completed"] != row["identity"]["settings"][2]
        or ions.dtype != np.float64
        or ions.shape != capacity.shape
        or _digest(ions) != state["ions_sha256"]
    ):
        raise ValueError(f"Expected an intact final dose checkpoint at {path}")
    if not np.isfinite(ions).all() or np.any(ions < 0) or np.any(ions > capacity):
        raise ValueError(f"Ionized counts outside the available capacity at {path}")
    # Match the teacher's operation order, including rounding near full ionization.
    neutral = 1.0 - ions / capacity
    if _digest(np.packbits(neutral > 0.9)) != row["core_sha256"]:
        raise ValueError(
            f"Reconstructed neutral mask differs from the stored mask at {folder}"
        )
    escaped, pending = state["escaped"], state["pending"]
    residual = float(
        abs(emitted - ions.sum(dtype=np.longdouble) - escaped - pending)
        / (emitted or 1.0)
    )
    measured = {
        "xHI_volume": float(neutral.mean()),
        "xHI_mass": float(np.average(neutral, weights=capacity)),
        "mean_B": float((neutral * capacity).mean()),
        "emitted_per_H": emitted / atoms,
        "boundary_per_H": escaped / atoms,
        "pending_per_H": pending / atoms,
        "relative_photon_residual": residual,
    }
    if (
        residual > LEDGER_TOL
        or min(escaped, pending) < 0
        or not np.allclose(
            list(measured.values()), [row[k] for k in measured], rtol=1e-12, atol=1e-14
        )
    ):
        raise ValueError(
            f"Checkpoint averages or photon inventory differ from {folder / 'result.json'}"
        )
    return neutral


def load_pair(
    work: Path, scan: Path, matched: Path, name: str, case: tuple[int, float, str]
) -> tuple[np.ndarray, np.ndarray]:
    """Read the two final angular fields using their original capacity array.

    Parameters
    ----------
    work, scan, matched : Path
        Directories of the 384-direction campaign, 96-direction path scan and
        matched native fields, respectively.
    name : str
        Case directory name in the 384-direction campaign.
    case : tuple
        Seed, redshift and escape-fraction slope.

    Returns
    -------
    tuple of ndarray
        The continuous 96- and 384-direction neutral fractions in native grid order.
    """
    if CASES.get(name) != case:
        raise ValueError(f"Unknown angular pair {name}: {case}")
    seed, z, slope = case
    base = check_baseline(scan, *case)
    refined = _record((*case, PERIODS), work / name, directions=384)
    original, updated = base["identity"], refined["identity"]
    if (
        updated["variant"] != VARIANT
        or updated["kernel"] != original["kernel"]
        or updated.get("periodic_storage") != original["periodic_storage"]
    ):
        raise ValueError(f"Angular kernels or geometry differ for {name}")
    native_dir = matched / "native" / f"fid_{slope}" / f"seed{seed}" / f"z{z:g}"
    match = native.read_match(native_dir)
    receipt = json.loads((native_dir / "stock_receipt.json").read_text())
    expected = {
        "archive_sha256": match["archive_sha256"],
        "target_archive_sha256": match["target_archive_sha256"],
        "ic_sha256": match["initial_density_sha256"],
        "arrays": receipt["array_sha256"],
    }
    if (match["seed"], match["z"], match["scenario"]) != (
        seed,
        z,
        f"fid_{slope}",
    ) or any(who[k] != expected[k] for who in (original, updated) for k in expected):
        raise ValueError(
            f"Angular inputs do not match the verified native archive at {native_dir}"
        )
    fields = _load(native_dir / "native.npz", receipt)
    capacity = fields["c"]
    atoms = float(capacity.sum(dtype=np.longdouble))
    emitted = float(fields["s"].sum(dtype=np.longdouble))
    return (
        _neutral(baseline_folder(scan, *case), base, capacity, atoms, emitted),
        _neutral(work / name, refined, capacity, atoms, emitted),
    )
