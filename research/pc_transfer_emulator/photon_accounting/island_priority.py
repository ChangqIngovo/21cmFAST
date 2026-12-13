"""Static arrival ordering on the frozen continuous prefix graph.

Use exactly one scalar per pending prefix to approximate competition for the
remaining local capacity. All paths and cell memberships are fixed by the
continuous ordered encoder. The resulting proposal may strand excess yield
at terminal sites and needs mass projection before scientific evaluation.
"""

from functools import lru_cache
from itertools import pairwise

import numpy as np

from research.pc_analytic_emulator.late_candidate import OPACITY_PREFACTOR
from research.pc_matched.rt import directions as quadrature

from . import island_ordered as ordered

# Fixed effective chord at z=6.5 and 2 cMpc per grid.
DEPTH = 110.0


@lru_cache(maxsize=6)
def _geometry(n: int, directions: int, *, include_weak: bool = False) -> tuple:
    starts, shifts, weights = ordered._offsets(n * 8, directions)
    ray, _ = quadrature(directions)
    if include_weak:
        if directions != 384:
            raise ValueError("Mixed stencil requires a 384-direction base")
        # Merge unwrapped physical distances before assigning ranks. Both
        # direction families retain independent unit-normalized weights.
        a, b, w = ordered._offsets(n * 8, 96)
        starts = np.concatenate((a, a[-1] + starts[1:]))
        shifts = np.concatenate((b, shifts))
        weights = np.concatenate((w, weights))
        ray = np.concatenate((quadrature(96)[0], ray))
        directions = len(ray)
    pitch = 1 / np.abs(ray)
    # Exit of a ray from a grid is the nearest forward face. Each source
    # chord begins at the centre. Round only to combine symmetry ties.
    distance = np.empty(len(shifts) + directions)
    distance[:directions] = 0.5 * pitch.min(1)
    for k, (a, b) in enumerate(pairwise(starts)):
        distance[directions + a : directions + b] = (
            (np.abs(shifts[a:b]) + 0.5) * pitch[k]
        ).min(1)
    _, ranks = np.unique(distance.round(9), return_inverse=True)
    chords = distance.copy()
    for k, (a, b) in enumerate(pairwise(starts)):
        part = slice(directions + a, directions + b)
        chords[part] = np.diff(distance[part], prepend=distance[k])
    if not np.isfinite(chords).all() or chords.min() <= 0:
        raise ValueError("Invalid ray segment")
    chords *= OPACITY_PREFACTOR * (1 + 6.5) ** 2 * 2.0
    return (
        starts,
        np.ascontiguousarray(shifts % n, dtype=np.int32),
        weights,
        ranks.astype(np.int32),
        chords,
    )


def encode(
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    directions: int = 384,
    min_fraction: float = 0.2,
    effective_depth: float = 0.0,
    ledger: dict | None = None,
    chord_weighted: bool = False,
) -> tuple:
    """Compute continuous maps and a source-only arrival-order proposal jointly.

    Parameters
    ----------
    source, capacity : ndarray
        Co-registered photon and hydrogen amounts in a periodic cubic box.
    directions : int
        Static angular order, either 96 or 384.
    min_fraction : float
        Minimum photon yield per local hydrogen atom to retain a donor.
    effective_depth : float
        Positive effective optical depth on activated prefixes. Zero selects
        the opaque approximation. The continuous onset graph stays fixed.

    ledger : dict, optional
        If supplied, record the ordered exit flux and raw inventory defect.

    chord_weighted : bool
        Use the traversed chord in each rank group in the crossing interval.
        This setting assumes the 2 cMpc grid and z=6.5.

    Returns
    -------
    tuple
        Extended ordered maps at 8L and a bounded, unprojected xHI proposal.
    """
    s, c = ordered._inputs(source, capacity)
    if type(directions) is not int or directions not in (96, 384):
        raise ValueError("Expected 96 or 384 directions")
    if not ordered._scalar(min_fraction) or not 0 <= min_fraction < 1:
        raise ValueError("Invalid donor cutoff")
    if not ordered._scalar(effective_depth) or effective_depth < 0:
        raise ValueError("Invalid effective depth")
    if type(chord_weighted) is not bool or (chord_weighted and not effective_depth > 0):
        raise ValueError("Chord weighting requires positive depth")
    norm = c.mean()
    d = np.ascontiguousarray(c / norm)
    p = np.ascontiguousarray(s / norm)
    if d.min() <= 0 or any(
        not np.isfinite(a).all() or a.max() > np.finfo("f").max for a in (p, d)
    ):
        raise ValueError("Unrepresentable normalized fields")
    starts, shifts, weights, ranks, chords = _geometry(len(c), directions)
    onset = np.empty_like(d)
    m = np.zeros((13, *d.shape))
    gain = np.zeros_like(d)
    escaped = np.zeros_like(d)
    args = starts, shifts, weights, p, d, onset, m, ranks, gain
    status = ordered._compile(priority=True)(
        len(d),
        directions,
        1,
        float(min_fraction),
        *[a.ctypes.data for a in args],
        float(effective_depth),
        escaped.ctypes.data,
        chords.ctypes.data if chord_weighted else None,
    )
    if status or not all(np.isfinite(a).all() for a in (onset, m, gain, escaped)):
        raise RuntimeError(f"Priority encoding failed with status {status}")
    rate = m[1] + np.where(p > min_fraction * d, p, 0)
    excess = np.maximum(0, p + m[0] - d)
    active = np.divide(excess, rate, out=np.zeros_like(rate), where=rate > 0)
    change = np.mean(np.abs(active - np.maximum(0, 1 - onset)))
    x = np.clip(1 - (p + gain) / d, 0, 1)
    if ledger is not None:
        flux = float(escaped.mean())
        ledger.update(
            exit_per_H=flux, raw_defect_per_H=float(np.mean(p - d * (1 - x)) - flux)
        )
    return (onset, m, np.array([change])), x
