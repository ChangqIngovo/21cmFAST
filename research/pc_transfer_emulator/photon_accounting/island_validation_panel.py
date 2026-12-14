"""Frozen synthetic holdouts for the Gadi validation campaign.

Each case uses a different initial condition. The two arms share the density,
source counts and photon budget. They vary concentration only. Their response
does not measure a halo-mass dependence of escape fraction. Both sparse and
native refer to the reference solver on synthetic fields.
"""

import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter, time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

_Z = 6.5
_ARMS = {"falling": -1, "rising": 1}
_CASES = {
    f"{kind}_{n}_{first + i}": (kind, n, first + i, energy)
    for kind, n, first in (
        ("native", 16, 7600),
        ("native", 32, 7610),
        ("sparse", 32, 7620),
        ("sparse", 64, 7630),
    )
    for i, energy in enumerate((0.92, 0.9551535, 0.98))
}


def tasks() -> list[str]:
    """List the paired cases without loading numerical libraries on a login host."""
    return list(_CASES)


def _source(n: int, ic: int, arm: int, energy: float) -> tuple:
    from . import island_ordered_control as synthetic

    s, c = synthetic._source(ic, arm, energy, dimension=max(32, n))
    if n < 32:
        crop = slice(16 - n // 2, 16 + n // 2)
        s, c = (x[crop, crop, crop].copy() for x in (s, c))
        c /= c.mean()
        s *= energy * c.sum() / s.sum()
    return s, c


def _deadline() -> float:
    stop = float(os.environ.get("PC_VALIDATION_STOP", "inf"))
    if time() >= stop:
        raise TimeoutError("Synthetic panel paused at worker deadline")
    return stop


def _forecast(s: "np.ndarray", c: "np.ndarray") -> dict:
    _deadline()
    from . import island_validation_infer as predict

    return predict.predict_all(s, c, redshift=_Z, box_len=2.0 * len(c))


def _reference(
    method: str,
    s: "np.ndarray",
    c: "np.ndarray",
    directory: Path,
    threads: int,
    *,
    periods: int = 8,
    directions: int = 384,
    doses: int = 32,
) -> tuple:
    stop = _deadline()
    from . import final_teacher_check as teacher
    from . import island_sparse_pulse_audit as sparse

    start = perf_counter()
    folder = directory / f"{method}_{periods}L_{directions}_{doses}"
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.npz"
    resumed = checkpoint.exists()
    box = 2.0 * len(c)
    geometry = {"periods": periods, "directions": directions, "doses": doses}
    if method == "sparse":
        row = sparse.predict(
            s,
            c,
            redshift=_Z,
            box_len=box,
            checkpoint=checkpoint,
            memory_mib=8192,
            **geometry,
        )
        x = row["xHI"]
        unabsorbed = float(row["unabsorbed_per_H"][-1])
        residual = float(row["relative_photon_residual"][-1])
    elif method == "native":
        identity = {
            "method": "synthetic-validation-native-v1",
            "s": teacher._digest(s),
            "c": teacher._digest(c),
            "box_len": box,
            "redshift": _Z,
            **geometry,
            "kernel": teacher.solver.build_identity(source_cube_periods=periods),
            "driver_sha256": sha256(Path(teacher.__file__).read_bytes()).hexdigest(),
        }
        x, info = teacher._solve_doses(
            s,
            c,
            _Z,
            box,
            (periods, directions, doses),
            threads,
            folder,
            identity,
            folded=True,
            deadline=stop,
        )
        unabsorbed = info["boundary_per_H"] + info["pending_per_H"]
        residual = info["relative_photon_residual"]
    else:
        raise ValueError("Unknown reference solver")
    return x, {
        "method": method,
        **geometry,
        "xhi_sha256": teacher._digest(x),
        "unabsorbed_per_H": unabsorbed,
        "relative_photon_residual": residual,
        "seconds": perf_counter() - start,
        "resumed": resumed,
    }


def _difference(
    other: "np.ndarray", fine: "np.ndarray", coarse: "np.ndarray", c: "np.ndarray"
) -> dict:
    """Measure reference sensitivity independently of any forecast."""
    import numpy as np

    from . import island_v3_study as study

    delta = other - fine
    power = study._power(other, fine, c, 2.0 * len(c))
    islands = study._islands(other > 0.9, fine > 0.9, coarse > 0.9)
    return {
        "mae": float(np.abs(delta).mean()),
        "max_abs_delta": float(np.abs(delta).max()),
        "volume_change_pp": 100 * float(delta.mean()),
        "mass_change_pp": 100 * float(np.average(delta, weights=c)),
        "changed_grids": int(np.count_nonzero((other > 0.9) != (fine > 0.9))),
        "missed_islands": islands["missed_islands"],
        "false_islands": islands["false_islands"],
        "stable_island_recall": islands["stable_island_recall"],
        "raw_max": power["raw_max"],
        "normalized_max": power["normalized_max"],
        "primary_pass": power["primary_pass"],
        "all_shells_pass": power["pass"],
    }


def _labels(
    method: str, s: "np.ndarray", c: "np.ndarray", folder: Path, threads: int
) -> tuple:
    coarse, low = _reference(method, s, c, folder, threads, directions=96)
    fine, high = _reference(method, s, c, folder, threads)
    variants = {"angle96": (coarse, low)}
    if method == "native" and len(c) == 16:
        variants["path4"] = _reference(method, s, c, folder, threads, periods=4)
        variants["doses64"] = _reference(method, s, c, folder, threads, doses=64)
        variants["sparse384"] = _reference("sparse", s, c, folder, threads)
    controls = {
        name: {**info, "relative_to_8L384_32": _difference(x, fine, coarse, c)}
        for name, (x, info) in variants.items()
    }
    return coarse, fine, {"reference": high, "controls": controls}


def _robustness(s: "np.ndarray", c: "np.ndarray", base: dict) -> dict:
    """Probe local continuity, high/low budgets, determinism and grid symmetry."""
    import numpy as np

    from .island_v3_study import response_metrics

    factors = (0.999, 0.99999, 1.0, 1.00001, 1.001)
    points = [base if a == 1 else _forecast(s * a, c) for a in factors]
    shifts = (1, -2, 3)
    axes = (0, 1, 2)
    moves = _forecast(np.roll(s, shifts, axes), np.roll(c, shifts, axes))
    swap = _forecast(s.swapaxes(0, 2), c.swapaxes(0, 2))
    repeat = _forecast(s, c)
    zero = _forecast(0.0 * s, c)
    excess = _forecast(2.0 * c, c)
    rows = {}
    for name, (x, _) in base.items():
        moved = np.roll(moves[name][0], tuple(-v for v in shifts), axes)
        permuted = swap[name][0].swapaxes(0, 2)
        rows[name] = {
            **response_metrics([p[name][0] for p in points]),
            "peak_ledger": max(
                q[name][1]["relative_photon_residual"]
                for q in (*points, moves, swap, repeat, zero, excess)
            ),
            "repeat_max_abs": float(np.abs(repeat[name][0] - x).max()),
            "shift_max_abs": float(np.abs(moved - x).max()),
            "shift_mask_changes": int(np.count_nonzero((x > 0.9) != (moved > 0.9))),
            "axis_max_abs": float(np.abs(permuted - x).max()),
            "axis_mask_changes": int(np.count_nonzero((x > 0.9) != (permuted > 0.9))),
            "zero_photon_min_xhi": float(zero[name][0].min()),
            "twice_capacity_max_xhi": float(excess[name][0].max()),
        }
    return rows


def run(case: str, work: Path, threads: int) -> dict:
    """Evaluate both concentration arms on a compute host.

    Parameters
    ----------
    case : str
        An identifier from tasks().
    work : Path
        Campaign root for authenticated reference checkpoints.
    threads : int
        OpenMP thread count for the native solver.

    Returns
    -------
    dict
        Per-model fields and paired responses, plus independent teacher
        sensitivity checks and timings under metadata.references.
    """
    if case not in _CASES:
        raise ValueError("Unknown synthetic case")
    if type(threads) is not int or not 1 <= threads <= 32:
        raise ValueError("Expected 1 to 32 native threads")
    import numpy as np

    from . import island_validation_score as score

    method, n, ic, energy = _CASES[case]
    inputs = {k: _source(n, ic, a, energy) for k, a in _ARMS.items()}
    atoms = float(inputs["falling"][1].sum(dtype=np.longdouble))
    if not np.array_equal(inputs["falling"][1], inputs["rising"][1]) or any(
        abs(float(s.sum(dtype=np.longdouble)) / atoms - energy) > 1e-12
        for s, _ in inputs.values()
    ):
        raise ValueError("Unpaired density or photon budget")

    # Forecast both arms before opening any checkpoint, even on a retry.
    predictions = {k: _forecast(s.copy(), c.copy()) for k, (s, c) in inputs.items()}
    modes = predictions["falling"].keys()
    if not modes or modes != predictions["rising"].keys():
        raise ValueError("Incomplete paired predictions")
    models = {mode: {"fields": {}} for mode in modes}
    probes = (
        {a: _robustness(s, c, predictions[a]) for a, (s, c) in inputs.items()}
        if n == 16
        else {}
    )
    references = {}
    for arm, (s, c) in inputs.items():
        directory = work / "synthetic_references" / case / arm
        coarse, fine, info = _labels(method, s, c, directory, threads)
        references[arm] = info
        reserve = atoms * info["reference"]["unabsorbed_per_H"]
        for mode, (x, audit) in predictions[arm].items():
            row = score.field(
                x,
                audit,
                s,
                c,
                coarse,
                fine,
                redshift=_Z,
                box_len=2.0 * n,
                reference_unabsorbed=reserve,
            )
            models[mode]["fields"][arm] = {**row, "seconds": audit["seconds"]}
    for model in models.values():
        model["response"] = score.pair(**model["fields"])
    return {
        "case": case,
        "kind": method,
        "group": f"{method}_{n}",
        "models": models,
        "metadata": {
            "seed": ic,
            "ic": ic,
            "dimension": n,
            "yield": energy,
            "redshift": _Z,
            "box_len": 2.0 * n,
            "periods": 8,
            "doses": 32,
            "arm_meaning": "synthetic concentration only",
            "robustness": probes,
            "references": references,
        },
    }
