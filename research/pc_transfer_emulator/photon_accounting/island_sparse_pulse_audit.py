"""Run an opt-in approximate finite-pulse reference on native photon and atom counts.

The audit propagates directional photons. Its time and memory are separate from
the learned field forecast. Travel distances are grouped into logarithmic bins
before absorption, and the pending ledger tracks this solver's own tiny packets.
"""

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import subprocess
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.pc_analytic_emulator.late_candidate import OPACITY_PREFACTOR
from research.pc_matched.rt import directions as quadrature
from research.pc_transfer_emulator.validated.run import archive

from .final_teacher_check import _checksum, _digest
from .island_transport_surrogate import _inputs, checked_periods


@lru_cache(maxsize=1)
def _kernel():
    with TemporaryDirectory(prefix="island_pulse_audit_") as tmp:
        lib = Path(tmp) / "audit.so"
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(lib),
            ],
            check=True,
            timeout=120,
        )
        dll = ctypes.CDLL(str(lib))
    call = dll.sparse_pulse_audit
    call.argtypes = (
        [ctypes.c_int] * 6 + [ctypes.c_uint64, ctypes.c_double] + [ctypes.c_void_p] * 12
    )
    call.restype = ctypes.c_int
    return call


def _geometry(n, periods, directions):
    # Include the donor chord and the last chord terminating at the boundary.
    rays, weights = quadrature(directions)
    extent = n * periods
    lower, upper = -(extent // 2), (extent - 1) // 2
    segments = 3 * (extent // 2) + 3
    offsets = np.empty((directions, segments, 3), dtype=np.int32)
    lengths = np.empty((directions, segments), dtype=float)
    bins = np.empty((directions, segments), dtype=np.int32)
    cell = np.zeros((directions, 3), dtype=np.int32)
    signs = np.sign(rays).astype(np.int32)
    pitch = np.divide(
        1.0, np.abs(rays), where=rays != 0, out=np.full_like(rays, np.inf)
    )
    crossing = 0.5 * pitch
    previous = np.zeros(directions)
    count = np.zeros(directions, dtype=np.int32)
    for j in range(segments):
        inside = np.all((cell >= lower) & (cell <= upper), axis=1)
        if not np.any(inside):
            break
        edge = crossing.min(axis=1)
        offsets[:, j] = cell % n
        lengths[:, j] = edge - previous
        bins[:, j] = (2048.0 * np.log2(1.0 + edge)).astype(np.int32)
        count += inside
        axes = crossing <= edge[:, None] + 1.0e-10
        cell += axes * signs
        np.add(crossing, pitch, out=crossing, where=axes)
        previous = edge
    use = np.arange(segments) < count[:, None]
    starts = np.zeros(directions + 1, dtype=np.int32)
    np.cumsum(count, out=starts[1:])
    return starts, offsets[use], bins[use], lengths[use], weights


def _save(checkpoint, identity, completed, neutral, flux, history):
    state = {
        "identity": identity,
        "completed": completed,
        "arrays": [_digest(a) for a in (neutral, flux, history)],
    }
    archive(
        checkpoint,
        neutral=neutral,
        flux=flux,
        history=history,
        state=json.dumps({**state, "checksum": _checksum(state)}),
    )


def _restore(checkpoint, identity, capacity, doses):
    with np.load(checkpoint, allow_pickle=False) as cp:
        state = json.loads(str(cp["state"]))
        neutral, flux, history = (
            np.ascontiguousarray(cp[k]) for k in ("neutral", "flux", "history")
        )
    seal = state.pop("checksum")
    completed = state["completed"]
    if (
        _checksum(state) != seal
        or state["identity"] != identity
        or type(completed) is not int
        or not 1 <= completed <= doses
        or neutral.shape != capacity.shape
        or flux.shape != (2,)
        or history.shape != (3, doses)
        or any(a.dtype != np.float64 for a in (neutral, flux, history))
        or state["arrays"] != [_digest(a) for a in (neutral, flux, history)]
        or not np.isfinite(neutral).all()
        or np.any((neutral < 0) | (neutral > capacity))
        or not np.isfinite(history).all()
        or not np.isfinite(flux).all()
        or np.any(flux < 0)
        or np.any(history < 0)
    ):
        raise ValueError(
            f"Changed inputs or damaged sparse pulse checkpoint at {checkpoint}"
        )
    return completed, neutral, flux, history


def _check_pulse(emitted, capacity, neutral, flux, history, completed):
    absorbed = np.sum(capacity - neutral, dtype=np.longdouble)
    ledger = abs(emitted - absorbed - flux.sum(dtype=np.longdouble))
    if (
        not np.isfinite(neutral).all()
        or np.any((neutral < 0) | (neutral > capacity))
        or not np.isfinite(history[:, :completed]).all()
        or not np.isfinite(flux).all()
        or np.any(flux < 0)
        or np.any(history[:, :completed] < 0)
        or np.any(np.diff(history[:2, :completed], axis=1) < 0)
        or history[2, :completed].max() > 2e-10
        or ledger > (2e-10 * emitted if emitted else 0)
    ):
        raise RuntimeError(
            "Sparse pulse audit failed its bounded field or independent photon ledger"
        )


def _advance(
    geometry,
    directions,
    doses,
    step,
    stop,
    packet_bytes,
    depth,
    s,
    c,
    neutral,
    flux,
    history,
):
    status = _kernel()(
        len(s),
        directions,
        doses,
        step,
        stop,
        int(geometry[2].max()) + 1,
        packet_bytes,
        depth,
        *[v.ctypes.data for v in (*geometry, s, c, neutral, flux, *history)],
    )
    if status == 2:
        raise MemoryError("Sparse pulse audit reached its active-packet memory limit")
    if status:
        raise RuntimeError("Sparse pulse audit failed in the native kernel")
    emitted = s.sum(dtype=np.longdouble) * stop / doses
    _check_pulse(emitted, c, neutral, flux, history, stop)


def predict(
    source,
    capacity,
    *,
    redshift=6.5,
    box_len=256.0,
    periods=8,
    directions=1536,
    doses=32,
    memory_mib=1024,
    checkpoint=None,
):
    """Transport equal source pulses with counts normalized by the input mean capacity.

    Bins have width 1/2048 in log2(1 + distance/cell_size). Incident rays in
    one bin share the available neutral atoms. Very opaque donor cells absorb
    their local pulse, transparent chords advance without interaction, and
    surviving packets below 1e-20 are retained in the scalar pending ledger.
    When a checkpoint is supplied, the field and both counted fluxes are
    saved atomically after each completed dose. The memory budget covers
    geometry, numerical work arrays and packet reservations.
    """
    s, c = _inputs(source, capacity, redshift, box_len)
    periods = checked_periods(periods)
    if (
        type(directions) is not int
        or directions not in (96, 384, 1536)
        or type(doses) is not int
        or not 1 <= doses <= 128
    ):
        raise ValueError("Use 96, 384 or 1536 directions and 1 to 128 equal pulses")
    if type(memory_mib) is not int or not 1 <= memory_mib < 2**44:
        raise ValueError(
            "The audit requires a positive integer memory allocation in MiB"
        )
    n = len(s)
    limit = memory_mib * (1 << 20)
    # Upper bounds cover simultaneous geometry construction buffers, native
    # fields, output, per-cell accumulators and the bucket directory. The C++
    # scheduler checks packet reservations, including transient reallocation.
    max_steps = 3 * (n * periods // 2) + 3
    fixed_bytes = 52 * directions * max_steps + 156 * s.size + (2 << 20)
    if fixed_bytes >= limit:
        raise MemoryError(
            "Audit geometry and accumulators exceed the requested memory budget"
        )
    identity = {
        "schema": "sparse-pulse-audit-v1",
        "source_sha256": _digest(s),
        "capacity_sha256": _digest(c),
        "shape": list(c.shape),
        "box_len_cMpc": box_len,
        "redshift": redshift,
        "periods": periods,
        "directions": directions,
        "doses": doses,
        "opacity_prefactor": OPACITY_PREFACTOR,
        "bins_per_octave": 2048,
        "kernel_sha256": hashlib.sha256(
            Path(__file__).with_suffix(".cpp").read_bytes()
        ).hexdigest(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    geometry = _geometry(n, periods, directions)
    depth = OPACITY_PREFACTOR * (1.0 + redshift) ** 2 * (box_len / n)
    norm = c.mean()
    s = np.ascontiguousarray(s / norm)
    c = np.ascontiguousarray(c / norm)
    if not np.isfinite(s).all() or not np.isfinite(c).all() or c.min() <= 0:
        raise ValueError("Native photon or atom count dynamic range is too large")
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    lock_context = (
        checkpoint.with_name(checkpoint.name + ".lock").open("a")
        if checkpoint
        else nullcontext()
    )
    with lock_context as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        if checkpoint and checkpoint.exists():
            completed, neutral, flux, history = _restore(checkpoint, identity, c, doses)
            _check_pulse(
                s.sum(dtype=np.longdouble) * completed / doses,
                c,
                neutral,
                flux,
                history,
                completed,
            )
        else:
            completed, neutral, flux, history = (
                0,
                c.copy(),
                np.zeros(2),
                np.zeros((3, doses)),
            )
        while completed < doses:
            stop = completed + 1 if checkpoint else doses
            _advance(
                geometry,
                directions,
                doses,
                completed,
                stop,
                limit - fixed_bytes,
                depth,
                s,
                c,
                neutral,
                flux,
                history,
            )
            completed = stop
            if checkpoint:
                _save(checkpoint, identity, completed, neutral, flux, history)
    field = neutral / c
    escaped, pending, residual = history
    return {
        "xHI": field,
        "method": "approximate_sparse_finite_pulse_audit",
        "identity": json.dumps(identity, sort_keys=True),
        "escaped_per_H": escaped,
        "pending_per_H": pending,
        "unabsorbed_per_H": escaped + pending,
        "relative_photon_residual": residual,
        "emitted_per_H": float(s.mean()),
        "periods": periods,
        "doses": doses,
        "directions": directions,
        "radial_bins_per_octave": 2048,
    }


def main():
    """Audit one native NPZ with source and capacity arrays and write a new result NPZ."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--redshift", type=float, required=True)
    parser.add_argument("--box-len", type=float, required=True)
    parser.add_argument("--periods", type=int, default=8)
    parser.add_argument("--directions", type=int, choices=(96, 384, 1536), default=1536)
    parser.add_argument("--doses", type=int, default=32)
    parser.add_argument("--memory-mib", type=int, default=1024)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Persist every completed dose and resume the same native calculation",
    )
    args = parser.parse_args()
    names = [
        p.resolve() for p in (args.input, args.output, args.checkpoint) if p is not None
    ]
    if len(set(names)) != len(names):
        parser.error("Choose distinct input, audit output and checkpoint paths")
    with np.load(args.input, allow_pickle=False) as inputs:
        keys = ("s", "c") if {"s", "c"} <= set(inputs.files) else ("source", "capacity")
        result = predict(
            inputs[keys[0]],
            inputs[keys[1]],
            redshift=args.redshift,
            box_len=args.box_len,
            periods=args.periods,
            directions=args.directions,
            doses=args.doses,
            memory_mib=args.memory_mib,
            checkpoint=args.checkpoint,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    archive(args.output, **result)


if __name__ == "__main__":
    main()
