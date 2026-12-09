"""Native fixed-absolute-fluence pulse forecasts with shared monotone trajectories.

The learned training pivot sets the photon quantum for every source amplitude.
The 32-relative-dose characteristic teacher is an independent reference.
"""

import fcntl
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from research.pc_analytic_emulator.late_candidate import OPACITY_PREFACTOR
from research.pc_transfer_emulator.validated.run import archive

from . import island_sparse_pulse_audit as sparse
from .final_teacher_check import _checksum, _digest
from .island_transport_surrogate import _inputs, checked_periods

TRAINING_PIVOT = 0.87
PULSES_PER_PIVOT = 32


def _write(checkpoint, identity, step, neutral, flux, knots):
    arrays = {"neutral": neutral}
    records = {}
    for k, (field, balance) in knots.items():
        key = str(k)
        arrays["k" + key] = field
        records[key] = {"field_sha256": _digest(field), "flux": balance.tolist()}
    state = {
        "identity": identity,
        "step": step,
        "flux": flux.tolist(),
        "field_sha256": _digest(neutral),
        "knots": records,
    }
    archive(
        checkpoint, **arrays, state=json.dumps({**state, "checksum": _checksum(state)})
    )


def _read(checkpoint, identity, capacity, required):
    with np.load(checkpoint, allow_pickle=False) as data:
        state = json.loads(str(data["state"]))
        seal = state.pop("checksum")
        if seal != _checksum(state) or state["identity"] != identity:
            raise ValueError("Changed fixed-fluence checkpoint or incompatible inputs")
        step = state["step"]
        if type(step) is not int or not 0 <= step <= max(required):
            raise ValueError("Invalid completed fixed-fluence knot")
        neutral = data["neutral"]

        def checked(field, digest):
            if (
                field.dtype != np.float64
                or field.shape != capacity.shape
                or not np.isfinite(field).all()
                or np.any((field < 0) | (field > capacity))
                or _digest(field) != digest
            ):
                raise ValueError("Damaged fixed-fluence atom inventory")
            return np.ascontiguousarray(field)

        def budget(v):
            a = np.asarray(v, dtype=np.float64)
            if a.shape != (2,) or not np.isfinite(a).all() or a.min() < 0:
                raise ValueError("Invalid fixed-fluence flux inventory")
            return a

        neutral = checked(neutral, state["field_sha256"])
        knots = {
            int(k): (checked(data["k" + k], v["field_sha256"]), budget(v["flux"]))
            for k, v in state["knots"].items()
        }
    if set(knots) != {k for k in required if k <= step}:
        raise ValueError("Incomplete fixed-fluence interpolation checkpoints")
    return step, neutral, budget(state["flux"]), knots


def _one_pulse(source32, neutral, geometry, directions, available, opacity):
    # Every entry uses exactly 1/32 of the same pivot-normalized source.
    # Rebase the atom ledger here to count only this dose's absorption.
    before = neutral.copy()
    flux = np.zeros(2)
    history = np.zeros((3, PULSES_PER_PIVOT))
    sparse._advance(
        geometry,
        directions,
        PULSES_PER_PIVOT,
        0,
        1,
        available,
        opacity,
        source32,
        before,
        neutral,
        flux,
        history,
    )
    if np.any(neutral > before):
        raise FloatingPointError("Pulse transport increased a cell's neutral inventory")
    return flux, np.array_equal(neutral, before)


def _trajectory(
    source32,
    capacity,
    geometry,
    directions,
    available,
    opacity,
    quantum,
    required,
    checkpoint,
    identity,
):
    if checkpoint is not None and checkpoint.exists():
        step, neutral, flux, knots = _read(checkpoint, identity, capacity, required)
    else:
        step = 0
        neutral = capacity.copy()
        flux = np.zeros(2)
        knots = {0: (neutral.copy(), flux.copy())} if 0 in required else {}
    atoms = capacity.sum(dtype=np.longdouble)
    while step < max(required):
        pulse, unchanged = _one_pulse(
            source32, neutral, geometry, directions, available, opacity
        )
        step += 1
        flux += pulse / atoms
        if step in required:
            knots[step] = (neutral.copy(), flux.copy())
        if unchanged and step < max(required):
            # With constant incident photons and unchanged atoms, this entire
            # deterministic dose repeats. Split later photons in the measured
            # boundary:pending proportion, including trapped but inaccessible H.
            fraction = pulse / pulse.sum() if pulse.sum() > 0 else np.zeros(2)
            if not np.isclose(fraction.sum(), 1.0, rtol=0, atol=3e-15):
                raise FloatingPointError("Missing photon flux at a stationary knot")
            for target in sorted(k for k in required if k > step):
                extra = float(np.longdouble(target - step) * quantum)
                knots[target] = (neutral.copy(), flux + fraction * extra)
            step = max(required)
            neutral, flux = knots[step]
        if checkpoint is not None:
            _write(checkpoint, identity, step, neutral, flux, knots)
    if checkpoint is not None and step == 0 and not checkpoint.exists():
        _write(checkpoint, identity, step, neutral, flux, knots)
    return knots


def predict_scales(
    source,
    capacity,
    scales=(1.0,),
    *,
    redshift=6.5,
    box_len=256.0,
    periods=8,
    directions=1536,
    pivot=TRAINING_PIVOT,
    checkpoint=None,
    memory_mib=1024,
):
    """Predict source-amplitude multiples in given order, sharing all physical dose knots.

    Volumes and redshift use the sparse audit's conventions. The returned
    absolute predicted_unabsorbed is in input atom units; escaped_per_H and
    pending_per_H are separately counted. Checkpoints bind the requested
    scales as well as the input fields, physical settings and implementation.
    """
    s, raw_c = _inputs(source, capacity, redshift, box_len)
    periods = checked_periods(periods)
    multipliers = np.asarray(scales, dtype=np.float64)
    if (
        multipliers.ndim != 1
        or not len(multipliers)
        or not np.isfinite(multipliers).all()
        or multipliers.min() < 0
    ):
        raise ValueError("Supply finite nonnegative source-amplitude multipliers")
    if (
        type(directions) is not int
        or directions not in (96, 384, 1536)
        or not np.isfinite(pivot)
        or pivot <= 0
        or type(memory_mib) is not int
        or not 1 <= memory_mib < 2**44
    ):
        raise ValueError("Invalid fluence pivot, angular grid or memory budget")
    total_atoms = raw_c.sum(dtype=np.longdouble)
    energy = s.sum(dtype=np.longdouble) / total_atoms
    quantum = np.longdouble(pivot) / PULSES_PER_PIVOT
    energies = multipliers.astype(np.longdouble) * energy
    if (
        not np.isfinite(energies).all()
        or energies.max() > np.finfo(np.float64).max
        or energies.max() * total_atoms > np.finfo(np.float64).max
    ):
        raise ValueError("Requested photon yield exceeds the supported range")
    coords = energies / quantum
    indices = [int(np.floor(q)) for q in coords]
    mixing = [float(q - np.floor(q)) for q in coords]
    required = set(indices) | {
        k + 1 for k, t in zip(indices, mixing, strict=True) if t > 0
    }
    c = raw_c / float(total_atoms / raw_c.size)
    n = len(c)
    if not np.isfinite(c).all() or c.min() <= 0:
        raise ValueError("Atom count dynamic range exceeds normalized units")
    available = 0
    source32 = geometry = None
    opacity = OPACITY_PREFACTOR * (1.0 + redshift) ** 2 * (box_len / n)
    if not np.isfinite(opacity):
        raise ValueError("Opacity exceeds the supported range")
    if max(required) > 0:
        max_steps = 3 * (n * periods // 2) + 3
        fixed = (
            52 * directions * max_steps
            + (240 + 16 * len(required) + 8 * len(multipliers)) * c.size
            + (2 << 20)
        )
        limit = memory_mib * (1 << 20)
        if fixed >= limit:
            raise MemoryError(
                "Fixed-fluence geometry and knot fields exceed the memory budget"
            )
        # Factor out the source amplitude before tracing. At every checkpoint
        # the same normalized sources supply pivot/32 photons per initial atom.
        shape = s / s.max()
        source32 = np.ascontiguousarray(
            shape
            * float(
                np.longdouble(pivot)
                * c.sum(dtype=np.longdouble)
                / shape.sum(dtype=np.longdouble)
            )
        )
        geometry = sparse._geometry(n, periods, directions)
        available = limit - fixed
    identity = {
        "schema": "fixed-fluence-pulse-v1",
        "shape": list(c.shape),
        "s": _digest(s),
        "c": _digest(raw_c),
        "periods": periods,
        "directions": directions,
        "pivot": float(pivot),
        "redshift": redshift,
        "box_len": box_len,
        "scales": multipliers.tolist(),
        "opacity": opacity,
        "sources": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(sparse.__file__),
                Path(sparse.__file__).with_suffix(".cpp"),
            )
        },
    }
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    guard = (
        checkpoint.with_name(checkpoint.name + ".lock").open("a")
        if checkpoint
        else nullcontext()
    )
    with guard as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        knots = _trajectory(
            source32,
            c,
            geometry,
            directions,
            available,
            opacity,
            quantum,
            required,
            checkpoint,
            identity,
        )
    outputs = []
    atoms = c.sum(dtype=np.longdouble)
    knot_absorbed = {
        k: np.sum(c - field, dtype=np.longdouble) / atoms
        for k, (field, _) in knots.items()
    }
    for e, k, t in zip(energies, indices, mixing, strict=True):
        left, flux0 = knots[k]
        if t == 0:
            h, flux = left, flux0
        else:
            right, flux1 = knots[k + 1]
            # The right endpoint never exceeds the left. All inventories
            # use the same convex weight, preserving the photon ledger.
            # This single floating-point expression is nonincreasing in t.
            # The min catches a possible one-ULP roundoff at the left endpoint.
            h = np.minimum(left, right + (1.0 - t) * (left - right))
            flux = np.minimum(flux1, flux0 + t * (flux1 - flux0))
        xhi = h / c
        reserve = float(flux.sum())
        absorbed = knot_absorbed[k]
        if t > 0:
            absorbed = (1 - np.longdouble(t)) * absorbed + np.longdouble(
                t
            ) * knot_absorbed[k + 1]
        relative = float(abs(e - absorbed - reserve) / (e if e > 0 else 1))
        # The returned binary64 field may round to one for sub-ULP emission.
        # Preserve the integrated absorption separately from that representation.
        field_absorbed = np.sum((1.0 - xhi) * c, dtype=np.longdouble) / atoms
        field_residual = float(e - field_absorbed - reserve)
        if (
            not np.isfinite(relative)
            or relative > 2e-10
            or np.any((xhi < 0) | (xhi > 1))
        ):
            raise FloatingPointError(
                "Fixed-fluence interpolation failed its field or photon ledger"
            )
        outputs.append(
            {
                "xHI": xhi,
                "escaped_per_H": float(flux[0]),
                "pending_per_H": float(flux[1]),
                "unabsorbed_per_H": reserve,
                "predicted_unabsorbed": float(reserve * total_atoms),
                "relative_photon_residual": relative,
                "absorbed_per_H": float(absorbed),
                "field_absorbed_per_H": float(field_absorbed),
                "field_ledger_residual_per_H": field_residual,
                "emitted_per_H": float(e),
                "pulse_per_H": float(quantum),
                "lower_knot": k,
                "upper_knot": k + (t > 0),
                "fraction": t,
                "method": "fixed_absolute_fluence_pulses",
            }
        )
    return outputs


def predict(source, capacity, **settings):
    """Forecast one native source amplitude with the fixed training-pivot pulse."""
    return predict_scales(source, capacity, scales=(1.0,), **settings)[0]
