"""Sparse, ordered evaluation of static activation features from native inputs.

At each voxel i solve the opaque, continuous onset equation

    D_i = S_i t_i + sum_j w_j S_j max(t_i - a_ji, 0),

where a_ji is the maximum upstream onset along one donor-centred prefix.
For weak donors the local approximation replaces (D_i, S_i) by
(D_i - S_i, 0). Prefixes arrive in increasing a_ji, so only their first
unfinalized target can be affected. Stop when all remaining onsets are >= 1.
This is a nonlinear geometric encoder. It does not reproduce the finite
opacity, arrival bins or 32 discrete pulses of the reference calculation.
"""

import ctypes
import os
import shlex
import subprocess
import tempfile
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from research.pc_analytic_emulator.exposure_features import _offsets

from . import island_static_model as network

SCHEMA = "ordered-prefix-v1"
EXTENDED_SCHEMA = "ordered-prefix-extended-v2"


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    with tempfile.TemporaryDirectory(prefix="pc_ordered_") as directory:
        library = Path(directory) / "ordered.so"
        subprocess.run(
            [
                *shlex.split(os.environ.get("CXX") or "g++"),
                "-std=c++17",
                "-O3",
                "-march=native",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(library),
            ],
            check=True,
            timeout=120,
        )
        return ctypes.CDLL(str(library))


@lru_cache(maxsize=2)
def _compile(*, priority: bool = False):
    if priority:
        kernel = _library().ordered_priority_v3
        kernel.restype = ctypes.c_int
        kernel.argtypes = (
            [ctypes.c_int] * 3
            + [ctypes.c_double]
            + [ctypes.c_void_p] * 9
            + [ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p]
        )
    else:
        kernel = _library().ordered_features_v2
        kernel.restype = ctypes.c_int
        kernel.argtypes = [ctypes.c_int] * 3 + [ctypes.c_double] + [ctypes.c_void_p] * 7
    return kernel


def _scalar(x) -> bool:
    return (
        isinstance(x, (float, int, np.floating, np.integer))
        and not isinstance(x, bool)
        and bool(np.isfinite(float(x)))
    )


def _inputs(source, capacity):
    if any(np.asarray(a).dtype.kind not in "fiu" for a in (source, capacity)):
        raise ValueError("Expected real-valued source and capacity fields")
    s, c = (np.asarray(a, dtype=float) for a in (source, capacity))
    n = c.shape[0] if c.ndim == 3 else 0
    if (
        n not in (8, 16, 32, 64, 128)
        or c.shape != (n,) * 3
        or s.shape != c.shape
        or not np.isfinite(c).all()
        or not np.isfinite(s).all()
        or c.min() <= 0
        or s.min() < 0
    ):
        raise ValueError("Invalid ordered source, capacity or geometry")
    return s, c


def _check_coeval(redshift, box_len):
    if (
        not _scalar(redshift)
        or redshift < 0
        or (box_len is not None and (not _scalar(box_len) or box_len <= 0))
    ):
        raise ValueError("Invalid redshift or box length")


def encode(
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    directions: int = 384,
    periods: int = 8,
    min_fraction: float = 0.2,
    extended: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ordered onsets and prefix statistics in a single serial sweep.

    Weak sources with S/D <= min_fraction contribute locally only. Use zero
    for the full source set. The channels follow the static model's ordering,
    retaining only prefixes that set a new maximum at their target before
    the terminal exposure. Channel 7 records the unallocated gain per donor.
    With extended=True, channels 8 to 11 accumulate gain times traversal
    steps, gain times remaining exposure, the strongest individual gain and
    total gain from prefixes whose maximum first exceeds 31/32. The latter
    are static descriptors. Channel 12 sums the rates of escaping prefixes
    per donor with peak strictly below one. Its mean is the left derivative
    of the unallocated gain per atom with respect to terminal exposure.
    Train the readout on this encoder's own features.

    The reusable prefix pool allocates at most 64 * (N + K * directions // 7)
    bytes for N voxels and K retained sources, independent of path length.
    The one-entry history measures the mean change in clipped onset when
    reevaluating the final static equation with the retained prefixes.
    """
    s, c = _inputs(source, capacity)
    n = len(c)
    if (
        type(extended) is not bool
        or type(directions) is not int
        or directions not in (96, 384)
        or type(periods) is not int
        or periods not in (1, 8)
        or not _scalar(min_fraction)
        or not 0 <= min_fraction < 1
    ):
        raise ValueError("Invalid ordered geometry or donor cutoff")
    norm = c.mean()
    d = np.ascontiguousarray(c / norm)
    p = np.ascontiguousarray(s / norm)
    if d.min() <= 0 or any(
        not np.isfinite(x).all() or x.max() > np.finfo("f").max for x in (d, p)
    ):
        raise ValueError("Unrepresentable normalized fields")
    starts, shifts, weights = _offsets(n * periods, directions)
    offsets = np.ascontiguousarray(shifts % n, dtype=np.int32)
    onset = np.empty_like(d)
    moments = np.zeros((13 if extended else 8, *d.shape))
    args = starts, offsets, weights, p, d, onset, moments
    status = _compile()(
        n,
        directions,
        int(extended),
        float(min_fraction),
        *[a.ctypes.data for a in args],
    )
    if status == 2:
        raise MemoryError("Insufficient memory for ordered prefixes")
    if status or not np.isfinite(onset).all() or not np.isfinite(moments).all():
        raise RuntimeError(f"Invalid ordered features, kernel status {status}")
    rate = moments[1] + np.where(p > min_fraction * d, p, 0)
    excess = np.maximum(0, p + moments[0] - d)
    active = np.divide(excess, rate, out=np.zeros_like(rate), where=rate > 0)
    change = np.mean(np.abs(active - np.maximum(0, 1 - onset)))
    if not np.isfinite(change):
        raise RuntimeError("Non-finite ordered onset change")
    return onset, moments, np.array([change])


def prepare(
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    directions: int = 384,
    periods: int = 8,
    min_fraction: float = 0.2,
    extended: bool = False,
    redshift: float = 6.5,
    box_len: float | None = None,
) -> network.Field:
    """Build a 28-column or extended 34-column feature matrix.

    The extra columns are the log of one plus gain-weighted depth in stencil
    steps, mean remaining exposure, strongest share, late-onset share, early
    gain per atom and the log of one plus the incoming rate per atom.
    """
    _check_coeval(redshift, box_len)
    maps = encode(
        source,
        capacity,
        directions=directions,
        periods=periods,
        min_fraction=min_fraction,
        extended=extended,
    )
    return from_maps(source, capacity, maps, redshift=redshift, box_len=box_len)


def from_maps(
    source: np.ndarray,
    capacity: np.ndarray,
    maps: tuple,
    *,
    redshift: float = 6.5,
    box_len: float | None = None,
) -> network.Field:
    """Prepare a compact or extended readout from matching ordered maps."""
    _check_coeval(redshift, box_len)
    s, c = _inputs(source, capacity)
    onset, m, history = maps
    shape = c.shape
    if (
        onset.shape != shape
        or m.shape not in ((8, *shape), (13, *shape))
        or history.shape != (1,)
        or not all(np.isfinite(a).all() for a in maps)
    ):
        raise ValueError("Invalid ordered maps")
    extended = len(m) == 13
    field = network.prepare(
        s,
        c,
        (onset, m[:8], history),
        redshift=float(redshift),
        box_len=2.0 * len(capacity) if box_len is None else float(box_len),
    )
    if extended:

        def at(a):
            return a.ravel()[field.ids]

        total = np.maximum(at(m[0]), 1.0e-5)
        density = at(field.density)
        extra = np.column_stack(
            [
                np.log1p(at(m[8]) / total),
                at(m[9]) / total,
                at(m[10]) / total,
                at(m[11]) / total,
                at(m[2]) / density,
                np.log1p(at(m[1]) / density),
            ]
        ).astype(np.float32)
        field = replace(field, features=np.column_stack((field.features, extra)))
    if not all(np.isfinite(a).all() for a in vars(field).values()):
        raise ValueError("Non-finite ordered descriptors")
    return field
