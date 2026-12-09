"""Learn a finite-dose correction to grey angular illumination from native source and atom fields."""

import ctypes
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_matched.rt import directions
from research.pc_transfer_emulator import source_limited

from . import island_emulator as legacy


@lru_cache(maxsize=1)
def _library():
    with tempfile.TemporaryDirectory(prefix="pc_event_encoder_") as tmp:
        lib = Path(tmp) / "events.so"
        src = Path(__file__).with_name("island_event_encoder.cpp")
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(lib),
            ],
            check=True,
            timeout=120,
        )
        dll = ctypes.CDLL(str(lib))
    pint, ptr, dbl = ctypes.c_int, ctypes.c_void_p, ctypes.c_double
    dll.pc_event_paths.argtypes = [pint, pint, pint, ptr, ptr]
    dll.pc_event_paths.restype = ptr
    dll.pc_free_event_paths.argtypes = [ptr]
    dll.pc_free_event_paths.restype = None
    dll.pc_event_features_v3.argtypes = (
        [pint, ptr, ptr, dbl] + [ptr] * 6 + [pint, ptr, ptr, pint, ptr, ptr]
    )
    dll.pc_event_features_v3.restype = pint
    return dll


class _Geometry:
    def __init__(self, n, q, periods):
        self.library = _library()
        v, w = directions(q)
        self.handle = self.library.pc_event_paths(
            n, periods, q, v.ctypes.data, w.ctypes.data
        )
        if not self.handle:
            raise MemoryError("Cannot allocate angular event geometry")

    def __del__(self):
        if getattr(self, "handle", None):
            self.library.pc_free_event_paths(self.handle)


@lru_cache(maxsize=6)
def _geometry(n, q, periods=8):
    return _Geometry(n, q, periods)


def checked_periods(periods):
    """Validate a finite source-centred domain in units of the native box length."""
    if (
        isinstance(periods, (bool, np.bool_))
        or not isinstance(periods, (int, np.integer))
        or not 1 <= periods <= 24
    ):
        raise ValueError("Expected a whole number of periodic box lengths from 1 to 24")
    return int(periods)


def _inputs(source, capacity, redshift, box_len):
    s, c = (np.asarray(x, dtype=np.float64, order="C") for x in (source, capacity))
    if (
        c.ndim != 3
        or s.shape != c.shape
        or len(set(c.shape)) != 1
        or not 2 <= len(c) <= 128
        or not np.isfinite(c).all()
        or not np.isfinite(s).all()
        or c.min() <= 0
        or s.min() < 0
        or not np.isfinite(redshift)
        or redshift < 0
        or not np.isfinite(box_len)
        or box_len <= 0
    ):
        raise ValueError("Expected physical native fields on a periodic grid")
    return s, c


def transport_features(
    source,
    capacity,
    *,
    directions=1536,
    diffuse_fraction=0.5,
    diffuse_directions=96,
    times=(),
    escape_only=False,
    escape_times=(),
    periods=8,
):
    """Compute normalized exposure, opening times and boundary flux on the finite, source-centred periodic domain.

    Native rates are constant over one unit of time. When a cell absorbs its
    capacity, all ray groups waiting there advance to the next closed cell. An
    emitted ray group reaching the boundary supplies the independent escape
    ledger. Source rates below a fixed fraction of the **mean rate** use a
    lower angular order, preserving scale invariance of this choice.
    """
    s, c = _inputs(source, capacity, 0.0, 1.0)
    if not np.isfinite(diffuse_fraction) or diffuse_fraction < 0:
        raise ValueError("Invalid angular source partition")
    n = len(c)
    periods = checked_periods(periods)
    hi = _geometry(n, directions, periods)
    lo = _geometry(n, diffuse_directions, periods)
    x, t, r = (np.empty_like(c, order="C") for _ in range(3))
    times, extra = (
        np.ascontiguousarray(v, dtype=np.float64) for v in (times, escape_times)
    )
    for v in (times, extra):
        if (
            v.ndim != 1
            or not np.isfinite(v).all()
            or np.any(np.diff(v) < 0)
            or np.any((v < 0) | (v > 1))
        ):
            raise ValueError("Grey event samples must be ordered times on [0,1]")
    union = np.union1d(times, extra)
    history = (
        None if escape_only else np.empty((len(times), *c.shape), dtype=np.float64)
    )
    esc_history = np.empty(len(union))
    meta = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    rc = _library().pc_event_features_v3(
        n,
        hi.handle,
        lo.handle,
        float(diffuse_fraction),
        *[a.ctypes.data for a in (s, c, x, t, r, meta)],
        len(times),
        times.ctypes.data,
        None if escape_only else history.ctypes.data,
        len(union),
        union.ctypes.data,
        esc_history.ctypes.data,
    )
    if rc:
        raise RuntimeError(f"Grey exposure frontier failed with status {rc}")
    if not np.all(np.isfinite(meta)) or meta[1] > 1.0e-9 * max(
        float(s.sum() / c.sum()), 1.0e-25
    ):
        raise FloatingPointError("Grey event exposure failed its photon inventory")
    return {
        "xhi": x,
        "opening": t,
        "rate_per_H": r,
        "escape_per_H": float(meta[0]),
        "closure_per_H": float(meta[1]),
        "frontier_packets": int(meta[2]),
        "first_escape_time": float(meta[4]),
        "escape_rate_per_H": float(meta[3]),
        "history": history,
        "escape_history_per_H": esc_history[np.searchsorted(union, times)],
        "extra_escape_history_per_H": esc_history[np.searchsorted(union, extra)],
    }


_SCHEMA = "grey-event-residual-v2"
_SPACING = 1 / 64


def _geometry_channels(source, capacity):
    # All channels are invariant under rescaling the common photon yield.
    c = capacity / capacity.mean()
    s = source / source.mean() if source.max() else np.zeros_like(c)
    channels = [np.ones_like(c), np.tanh(np.log(c)), np.tanh(np.log1p(s / c))]
    for sigma in (1.0, 3.0):
        ss = gaussian_filter(s, sigma, mode="wrap")
        cs = gaussian_filter(c, sigma, mode="wrap")
        channels.extend((np.tanh(np.log1p(ss / c)), np.tanh(np.log(cs))))
    for sigma in (0.65, 1.5):
        nearby = gaussian_filter(s, sigma, mode="wrap")
        density = gaussian_filter(c, sigma, mode="wrap")
        channels.extend(
            (
                np.tanh(np.log1p(nearby) / 2),
                np.tanh(np.log(density / c)),
                np.tanh((s - nearby) / (0.1 + nearby)),
            )
        )
    return channels


def _energy(s, c):
    return float(s.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))


def _knots(energy, extra, scale=None):
    # A shared absolute E/H lattice ensures the same response interpolation on
    # either side of bin boundaries. Put endpoints well outside the fitted
    # finite-dose timing correction, then expand if the spatial solution needs it.
    def index(e):
        if e < 1.0:
            return e / _SPACING
        exponent = int(np.floor(np.log2(e)))
        return (exponent + np.ldexp(e, -exponent)) / _SPACING

    if scale is None:
        left = int(np.floor(index(0.94 * energy))) - 2 * extra
        right = int(np.ceil(index(1.06 * energy))) + 2 * extra
    else:
        left = int(np.floor(index(min(1.0, scale) * energy))) - extra
        right = int(np.ceil(index(max(1.0, scale) * energy))) + extra
    # Retain 1/64 of an atom below E/H=2, then 64 shared intervals per
    # doubling. Very luminous sources cannot request O(E/H) dense 3-D fields.
    ii = np.arange(max(0, left), right + 1)
    exponent = np.maximum(ii // 64 - 1, 0)
    middle = np.where(
        ii < 64, ii * _SPACING, np.ldexp(1 + (ii % 64) * _SPACING, exponent)
    )
    return np.unique(np.r_[0.0, middle])


def _native_trajectory(s, c, energy, q, scale, order):
    # The escape tail can switch on sharply. Sample it independently at finer
    # times while retaining only a few large 3-D snapshots on the energy grid.
    horizon = float(q[-1])
    end = min(energy * scale, horizon)
    escape_q = np.linspace(energy, end, 65)
    feat = transport_features(
        s * (horizon / energy),
        c,
        directions=order,
        times=q / horizon,
        escape_times=escape_q / horizon,
    )
    feat["escape_energies"] = escape_q
    feat["first_escape_energy"] = float(feat["first_escape_time"] * horizon)
    return q, feat


def _trajectory(s, c, energy, extra=1, order=1536, scale=None):
    q = _knots(energy, extra, scale)
    return _native_trajectory(s, c, energy, q, 1.05 if scale is None else scale, order)


def _interpolate(q, history, x):
    j = int(np.clip(np.searchsorted(q, x, side="right"), 1, len(q) - 1))
    fac = float(np.clip((x - q[j - 1]) / (q[j] - q[j - 1]), 0.0, 1.0))
    return history[j - 1] + fac * (history[j] - history[j - 1])


def _finite_dose_escape(q, escaped, energy, scale, first_escape=0.0):
    # Ahead of a grey front the finite source pulse can illuminate partly open
    # paths. Limit this clock advance to half the remaining neutral inventory:
    # the clock returns exactly to E once all gas is ionized. During the
    # very first open emission pulse use one-third of the mature phase
    # advance, transitioning to the trained clock within one pulse. This
    # emergence correction is calibrated on the independent development draw.
    age = np.clip(32 * (energy - first_escape) / energy, 0.0, 1.0)
    scale = 1 + (scale - 1) * (1 + 2 * age) / 3
    neutral = max(0.0, 1 - energy + np.interp(energy, q, escaped))
    clock = energy + np.minimum((scale - 1) * energy, 0.5 * neutral)
    return np.interp(clock, q, escaped) * energy / clock


def _warp_label(q, escaped, energy, true_escape, first_escape):
    trial = np.linspace(1.0, 1.05, 101)
    proxy = _finite_dose_escape(q, escaped, energy, trial, first_escape)
    if true_escape < 1.0e-10 or np.ptp(proxy) < 1.0e-12:
        return None
    return float(np.interp(true_escape, proxy, trial))


def _shape_budget(s, c):
    r = s / s.mean() if s.max() else s
    return np.array(
        [1.0, float(np.mean(np.log1p(r))), float(np.mean(c * r) / c.mean())]
    )


def _exposures(prefixes, fine, energy, c):
    """Validate finite-dose inventories and their alignment with the native source."""
    clean = []
    seen = set()
    for dose, field, reserve in prefixes:
        if type(dose) is not int or not 1 <= dose < 32 or dose in seen:
            raise ValueError("Repeated or invalid exposure dose")
        seen.add(dose)
        ref = legacy._field(field, c.shape)
        e = energy * (dose / 32)
        inventory = e - float(np.average(1 - ref, weights=c))
        if (
            not np.isfinite(reserve)
            or reserve < 0
            or abs(inventory - reserve) > 2e-9 * max(1, e)
        ):
            raise ValueError("Prefix photon inventory disagrees with the native source")
        clean.append((dose, e, ref, float(reserve)))
    final = max(0.0, energy - float(np.average(1 - fine, weights=c)))
    return [*sorted(clean, key=lambda row: row[0]), (32, energy, fine, final)]


def _spatial_equations(channels, ids, capacity, field, coarse, q, history, energy):
    """Linearize the same mass-constrained readout used by the forecast."""
    p = _interpolate(q, history, energy).ravel()[ids]
    y = field.ravel()[ids]
    c = capacity.ravel()[ids]
    c /= c.sum()
    tangent = (
        _interpolate(q, history, energy + _SPACING / 2)
        - _interpolate(q, history, energy - _SPACING / 2)
    ).ravel()[ids]
    slope = tangent @ c
    if slope >= -1.0e-14:
        return None
    tangent /= slope
    offset = p * (1 - p)
    a = channels * offset[:, None]
    a = np.column_stack((a, a * (1 - 2 * p)[:, None]))
    a -= tangent[:, None] * (c @ a)
    delta = y - p
    delta -= tangent * (c @ delta)
    w = (1 + 4 * (y > 0.75)) / len(ids)
    if coarse is not None:
        w *= 1 - 0.5 * np.abs(y - coarse.ravel()[ids])
    volume = np.mean(a, axis=0)
    return (
        (a.T * w) @ a + 8 * np.outer(volume, volume),
        (a.T * w) @ delta + 8 * volume * np.mean(delta),
    )


def _support(model, descriptor):
    # Shrink towards grey transport outside the source distributions used in
    # fitting. The attenuation depends only on source shape, independent of yield.
    lo, hi = np.asarray(model["source_descriptor_range"])
    offset = np.maximum(np.maximum(lo - descriptor, descriptor - hi), 0)
    width = np.maximum(hi - lo, 0.05 * np.maximum(abs(lo), abs(hi)))
    distance = np.linalg.norm(offset / np.maximum(width, 1e-12))
    return float(1 / (1 + distance / 2))


def fit(
    samples,
    *,
    redshift=6.5,
    box_len=256.0,
    training_seeds=None,
    directions=1536,
    extra_exposures=None,
):
    """Fit constrained field residuals using full-dose and optional earlier exposures.

    Prefixes are aligned with each sample, with entries (dose, xHI, unabsorbed/H).
    Each realization supplies its endpoint budget label independently of its prefixes.
    """
    permitted = set(
        legacy.SPLITS["train"] if training_seeds is None else training_seeds
    )
    samples = list(samples)
    if not samples:
        raise ValueError("No registered training coevals")
    if extra_exposures is None:
        extra_exposures = [()] * len(samples)
    gram = np.zeros((26, 26))
    rhs = np.zeros(26)
    budget_x, warp_y, descriptors = [], [], []
    seen = set()
    count = prefix_count = 0
    geometry = None
    for row, prefixes in zip(samples, extra_exposures, strict=True):
        seed, source, capacity, _prior, _reserve, fine, coarse = row
        if seed not in permitted:
            raise ValueError(f"{seed} is not a registered training realization")
        s, c = _inputs(source, capacity, redshift, box_len)
        if geometry is not None and c.shape != geometry:
            raise ValueError("Mixed training grids")
        geometry = c.shape
        seen.add(int(seed))
        descriptors.append(_shape_budget(s, c))
        fine = legacy._field(fine, c.shape)
        coarse = legacy._field(coarse, c.shape)
        energy = _energy(s, c)
        targets = _exposures(prefixes, fine, energy, c)
        if (
            energy == 0
            or source_limited.predict(s, c, redshift, box_len=box_len) is not None
        ):
            continue
        # All exposures on this native density/source pair share one angular solve.
        q = np.unique(np.concatenate([_knots(e, 1) for _, e, _, _ in targets]))
        _, ft = _native_trajectory(s, c, energy, q, 1.05, directions)
        ids = (
            np.arange(c.size)
            if c.size <= 65536
            else np.random.default_rng(seed).choice(c.size, 65536, replace=False)
        )
        channels = np.column_stack([a.ravel()[ids] for a in _geometry_channels(s, c)])
        for dose, e, ref, unabsorbed in targets:
            if dose == 32:
                warp = _warp_label(
                    ft["escape_energies"],
                    ft["extra_escape_history_per_H"],
                    e,
                    unabsorbed,
                    ft["first_escape_energy"],
                )
                if warp is not None:
                    budget_x.append(descriptors[-1])
                    warp_y.append(warp - 1)
            eq = _spatial_equations(
                channels,
                ids,
                c,
                ref,
                coarse if dose == 32 else None,
                q,
                ft["history"],
                e,
            )
            if eq is not None:
                gram += eq[0]
                rhs += eq[1]
                count += 1
                prefix_count += int(dose < 32)
    beta = np.linalg.solve(gram + 3.0e-5 * max(count, 1) * np.eye(len(rhs)), rhs)
    warp_beta = np.zeros(3)
    if budget_x:
        a = np.array(budget_x)
        warp_beta = np.linalg.solve(
            a.T @ a + np.diag([0.001, 0.05, 0.05]), a.T @ warp_y
        )
    return {
        "schema": _SCHEMA,
        "directions": directions,
        "redshift": redshift,
        "box_len": box_len,
        "shape": list(geometry),
        "cell_cMpc": box_len / geometry[0],
        "training_seeds": sorted(seen),
        "prefix_constraints": prefix_count,
        "spatial_constraints": count,
        "source_descriptor_range": [
            np.min(descriptors, axis=0).tolist(),
            np.max(descriptors, axis=0).tolist(),
        ],
        "readout": beta.tolist(),
        "warp": warp_beta.tolist(),
        "mean_clock_shift": float(np.mean(warp_y)) if warp_y else 0.0,
    }


def predict(
    model,
    source,
    capacity,
    frozen_field=None,
    frozen_reserve=None,
    *,
    redshift=6.5,
    box_len=256.0,
    threads=None,
):
    """Forecast a continuous native-only field by interpolating the causal exposure trajectory.

    The grey event encoder is single-core and independent of the historical
    frozen emulator. Redshift enters the local optical-depth bound. Geometry
    transfer keeps the physical cell size fixed; the audit identifies extrapolation.
    """
    if threads is not None and (type(threads) is not int or threads < 1):
        raise ValueError("Expected a positive thread budget")
    s, c = _inputs(source, capacity, redshift, box_len)
    if model["schema"] != _SCHEMA or not np.isclose(
        model["cell_cMpc"], box_len / len(c), rtol=1.0e-12, atol=0
    ):
        raise ValueError("Input cell spacing differs from the trained model")
    direct = source_limited.predict(s, c, redshift, box_len=box_len)
    meta = {
        "encoder_threads": 1,
        "redshift_extrapolation": model["redshift"] != redshift,
        "geometry_extrapolation": model["shape"] != list(c.shape),
    }
    if direct is not None:
        field, reserve = direct
        return field, {**legacy._audit(s, c, field, reserve), **meta}
    energy = _energy(s, c)
    bound = local_bound(s, c, redshift, box_len)
    ctot = c.sum(dtype=np.longdouble)
    if not np.any(bound) and energy >= 1:
        # Guaranteed local absorption already fills every cell.
        return bound, {
            **legacy._audit(s, c, bound, float(np.sum(s - c, dtype=np.longdouble))),
            **meta,
        }
    descriptor = _shape_budget(s, c)
    shrink = _support(model, descriptor)
    readout = np.asarray(model["readout"]).reshape(2, -1)
    shape = np.zeros((2, *c.shape))
    for channel, weights in zip(_geometry_channels(s, c), readout.T, strict=True):
        for i in range(2):
            shape[i] += weights[i] * channel
    shape = shrink * np.clip(shape, -0.4, 0.4)
    meta["source_descriptor_weight"] = shrink
    advance = (
        shrink * (descriptor @ model["warp"]) + (1 - shrink) * model["mean_clock_shift"]
    )
    scale = 1.0 + float(np.clip(advance, 0.0, 0.05))
    for extra in (1, 2, 4, 8):
        q, ft = _trajectory(s, c, energy, extra, model["directions"], scale)
        # Escape scheduled independently of the learned spatial readout.
        unused = float(
            _finite_dose_escape(
                ft["escape_energies"],
                ft["extra_escape_history_per_H"],
                energy,
                scale,
                ft["first_escape_energy"],
            )
        )
        upper_mass = float(np.average(bound, weights=c))
        unused = np.clip(
            unused, max(0.0, energy - 1.0), max(0.0, energy - 1.0 + upper_mass)
        )
        target = float(np.clip(1.0 - energy + unused, 0.0, upper_mass))
        if target <= 2.0e-15 and energy >= 1:
            field = np.zeros_like(c)
            unused = energy - 1.0
            break
        if target >= upper_mass:
            field = bound.copy()
            unused = energy - 1.0 + upper_mass
            break
        # This shape-only remap is strictly increasing in the grey xHI.
        hist = ft["history"]
        mass = []
        for v in hist:
            v += v * (1.0 - v) * (shape[0] + (1 - 2 * v) * shape[1])
            np.minimum(v, bound, out=v)
            mass.append(float(np.average(v, weights=c)))
        if target < mass[-1] - 2.0e-14:
            continue
        j = int(
            np.clip(
                np.searchsorted(-np.asarray(mass), -target, side="left"), 1, len(q) - 1
            )
        )
        ratio = (
            float(np.clip((mass[j - 1] - target) / (mass[j - 1] - mass[j]), 0.0, 1.0))
            if mass[j - 1] > mass[j]
            else 0.0
        )
        field = hist[j - 1] + ratio * (hist[j] - hist[j - 1])
        break
    else:
        raise ArithmeticError(
            "Cannot bracket learned neutral inventory within the grey exposure sequence"
        )
    audit = legacy._audit(s, c, field, float(unused * ctot))
    return field, {**audit, **meta}
