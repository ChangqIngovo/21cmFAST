"""Closed coeval hydrogen accounting with conservative multiscale photon sharing.

The inputs are emitted photons and available atoms per equal-volume cell in the
same units. First absorb locally. At cell radii 1, 2, 4, ... each surplus donor
offers its photons uniformly to a periodic cube. Overlapping offers share each
receiver's remaining atoms proportionally. The symmetric kernel debits exactly
the donors whose photons were accepted. The last, whole-box step is complete
mixing; excess photons survive in a reservoir. This last step assumes eventual
absorption wherever neutral gas remains in the periodic domain. It provides an
infinite-exposure control, not finite-time radiative transfer.

The finite neighborhoods are cubical real-space top hats whose widths stay below
the grid side. No ES barrier,
halo-slope label, native ionization mask or learned correction is used.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from operator import index

import numpy as np
from scipy.ndimage import correlate1d


def _total(array):
    return np.sum(array, dtype=np.longdouble)


def _box_average(field, radius, pool, workers):
    """Symmetric positive normalized kernel without FFT cancellation in empty cells."""
    width = 2 * radius + 1
    weights = np.full(width, 1. / width)
    side = field.shape[0]
    slab_width = (side + workers - 1) // workers
    for axis in range(3):
        result = np.empty_like(field)
        if pool is None:
            correlate1d(field, weights, axis=axis, output=result, mode="wrap")
        else:
            # Split perpendicular to the filter axis so each line retains its periodic neighbors.
            split = (axis + 1) % 3
            futures = []
            for begin in range(0, side, slab_width):
                slab = [slice(None)] * 3
                slab[split] = slice(begin, min(side, begin + slab_width))
                slab = tuple(slab)
                futures.append(pool.submit(correlate1d, field[slab], weights, axis, result[slab], "wrap"))
            for job in futures:
                job.result()
        field = result
    return field


def solve(source, capacity, *, box_len=256., threads=1):
    """Return neutral fractions and photon counts for one independent, periodic coeval.

    Empty cells with zero atoms have zero reported neutral fraction. All global
    fractions of photons in the audit use the emitted count as denominator.
    """
    source, capacity = (np.asarray(a, dtype=np.float64) for a in (source, capacity))
    if (source.ndim != 3 or min(source.shape) == 0 or len(set(source.shape)) != 1
            or source.shape != capacity.shape):
        raise ValueError("Source and capacity must use the same nonempty cubic grid")
    if (not np.isfinite(source).all() or not np.isfinite(capacity).all()
            or np.min(source) < 0 or np.min(capacity) < 0):
        raise ValueError("Photon and atom counts must be finite and nonnegative")
    nthreads = index(threads)
    if nthreads < 1 or not np.isfinite(box_len) or box_len <= 0:
        raise ValueError("Threads and box length must be positive")

    emitted = _total(source)
    atoms = _total(capacity)
    if max(emitted, atoms) > np.finfo(np.float64).max:
        raise ValueError("Global inventory exceeds the audit's floating-point range")
    local = np.minimum(source, capacity)
    local_absorbed = _total(local)
    supply = source - local
    free = capacity - local
    del local
    absorbed = local_absorbed
    passes = []
    side = source.shape[0]
    workers = min(nthreads, side)
    pool_context = ThreadPoolExecutor(workers) if workers > 1 and side >= 32 else nullcontext(None)
    with pool_context as pool:
        radius = 1
        while 2 * radius + 1 < side and np.any(supply) and np.any(free):
            # K_ij = 1/width^3 in the cube; receiver j accepts a_j of every offered photon.
            offer = _box_average(supply, radius, pool, workers)
            receive = np.minimum(free, offer)
            accept = np.divide(receive, offer, out=np.zeros_like(offer), where=offer > 0)
            # Send back the accepted fraction through K^T = K. Debit donors before advancing.
            accepted_fraction = _box_average(accept, radius, pool, workers)
            np.clip(accepted_fraction, 0., 1., out=accepted_fraction)
            spent = supply * accepted_fraction
            supplied, received = _total(spent), _total(receive)
            supply -= spent
            free -= receive
            absorbed += received
            remaining = _total(supply)
            passes.append(dict(radius_cells=radius, radius_cMpc=radius * float(box_len) / side,
                               debited=float(supplied), absorbed=float(received), remaining=float(remaining),
                               debit_minus_absorption=float(supplied - received),
                               signed_ledger=float(emitted - absorbed - remaining)))
            radius *= 2

    # Complete mixing allocates min(remaining_supply, remaining_atoms) photons
    # in proportion to each cell's remaining atoms. Use long-double totals near
    # saturation to avoid losing the small difference in 1-amount/free.
    remaining_supply, remaining_atoms = _total(supply), _total(free)
    if emitted >= atoms:
        mixed_absorbed = remaining_atoms
        free.fill(0.)
        reservoir = np.maximum(remaining_supply - mixed_absorbed, 0)
    else:
        mixed_absorbed = min(remaining_atoms, remaining_supply)
        if remaining_atoms > 0:
            free *= float((remaining_atoms - mixed_absorbed) / remaining_atoms)
        reservoir = remaining_supply - mixed_absorbed
    absorbed += mixed_absorbed
    xhi = np.divide(free, capacity, out=np.zeros_like(free), where=capacity > 0)
    residual = emitted - absorbed - reservoir
    field_ions = _total(capacity * (1. - xhi))
    audit = dict(boundary="closed_periodic_complete_mixing", emitted=float(emitted), capacity=float(atoms),
                 absorbed=float(absorbed), reservoir=float(reservoir), local_absorbed=float(local_absorbed),
                 final_mixed_absorbed=float(mixed_absorbed), final_mixing_fraction=float(mixed_absorbed / emitted)
                 if emitted else 0., relative_photon_residual=float(abs(residual) / emitted) if emitted else 0.,
                 signed_ledger=float(residual), field_ionized_atoms=float(field_ions),
                 field_minus_absorption=float(field_ions - absorbed), passes=passes)
    return xhi, audit
