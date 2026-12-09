"""Predict the finite-path unabsorbed inventory for a fixed native source pattern."""

import ctypes
import os
import subprocess
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from research.pc_analytic_emulator.exposure_features import _offsets
from research.pc_analytic_emulator.late_candidate import OPACITY_PREFACTOR, local_bound

from .pretraining_audit import SPLITS

_SCHEMA = "finite-angular-surplus-inventory-v2"


def _fields(source, capacity, redshift, box_len):
    s, c = (np.asarray(v, dtype=np.float64) for v in (source, capacity))
    if (
        s.ndim != 3
        or s.shape != c.shape
        or len(set(s.shape)) != 1
        or not 2 <= len(s) <= 128
        or not np.isfinite(s).all()
        or not np.isfinite(c).all()
        or s.min() < 0
        or c.min() <= 0
        or not np.isfinite(redshift)
        or redshift < 0
        or not np.isfinite(box_len)
        or box_len <= 0
    ):
        raise ValueError("Expected finite physical native coevals")
    return s, c


@lru_cache(maxsize=1)
def _library():
    with TemporaryDirectory(prefix="pc-island-escape-") as tmp:
        lib = Path(tmp) / "escape.so"
        subprocess.run(
            [
                os.getenv("CXX", "g++"),
                "-std=c++17",
                "-O3",
                "-fopenmp",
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
    call = dll.terminal_exposure
    call.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 8
    call.restype = ctypes.c_int
    surplus = dll.local_surplus_curve
    surplus.argtypes = [ctypes.c_int] * 3 + [ctypes.c_double] + [ctypes.c_void_p] * 4
    surplus.restype = ctypes.c_int
    return dll


@lru_cache(maxsize=4)
def _paths(n, directions):
    start, offsets, weights = _offsets(8 * n, directions)
    return start, np.ascontiguousarray(offsets % n), weights


def _threads():
    return max(1, min(32, int(os.getenv("OMP_NUM_THREADS", "1").split(",")[0])))


def terminal_curve(s, c, onset, epochs, *, directions=1536):
    """Integrate escaped photons and terminal rates on normalized emission epochs.

    Escape and flux use per-H units. Each ray transmits after the last
    intervening grid has opened. The final rate is the left derivative of the
    fluence with respect to normalized emission time away from opening events.
    """
    s, c = _fields(s, c, 6.5, 2.0 * len(c))
    onset = np.ascontiguousarray(onset, dtype=np.float64)
    epochs = np.ascontiguousarray(epochs, dtype=np.float64)
    if (
        onset.shape != c.shape
        or not np.isfinite(onset).all()
        or onset.min() < 0
        or onset.max() > 1
        or directions not in (96, 384, 1536)
        or epochs.ndim != 1
        or not len(epochs)
        or not np.isfinite(epochs).all()
        or epochs[0] < 0
        or epochs[-1] > 1
        or np.any(np.diff(epochs) <= 0)
    ):
        raise ValueError("Invalid opening times, emission epochs or angle count")
    s = np.ascontiguousarray(s / c.mean())
    photons, rate = np.zeros(len(epochs)), np.zeros(len(epochs))
    args = (*_paths(len(c), directions), s, onset, epochs, photons, rate)
    if _library().terminal_exposure(
        len(c), directions, _threads(), len(epochs), *[v.ctypes.data for v in args]
    ):
        raise RuntimeError("Terminal angular exposure failed")
    return photons / s.size, rate / s.size


def terminal_escape(s, c, onset, *, directions=1536):
    """Return total escaped photons per H at the end of 8L paths."""
    photons, _ = terminal_curve(s, c, onset, [1.0], directions=directions)
    return float(photons[-1])


def _native_history(s, c, anchor, *, spacing=None, periods=8):
    from .island_transport_surrogate import transport_features

    if s.max() == 0:
        return {
            "times": [0.0, 1.0],
            "escape_history_per_H": [0.0, 0.0],
            "anchor_emitted_per_H": anchor,
            "escape_rate_per_H": 0.0,
        }
    if spacing is None:
        spacing = anchor / 1088.0
    count = int(np.ceil(anchor / spacing - 1.0e-12))
    anchor = count * spacing
    pivot = np.ascontiguousarray(s * (anchor * c.mean() / s.mean()))
    times = np.arange(count + 1, dtype=float) / count
    info = transport_features(
        pivot,
        c,
        times=times,
        directions=1536,
        diffuse_fraction=0.02,
        escape_only=True,
        periods=periods,
    )
    return {
        "times": times,
        "escape_history_per_H": info["escape_history_per_H"],
        "anchor_emitted_per_H": anchor,
        "escape_rate_per_H": info["escape_rate_per_H"],
    }


def _curve_arrays(times, history, horizon, rate):
    times, history = np.asarray(times, dtype=float), np.asarray(history, dtype=float)
    if (
        times.ndim != 1
        or times.shape != history.shape
        or len(times) < 2
        or not np.isfinite(times).all()
        or not np.isfinite(history).all()
        or not np.isfinite(horizon)
        or horizon <= 0
        or times[0] < 0
        or times[-1] > 1.0 + 1.0e-12
        or not np.all(np.diff(times) > 0)
        or np.min(history) < -1.0e-14
        or np.any(np.diff(history) < -1.0e-12)
    ):
        raise ValueError("Invalid native cumulative escape history")
    x = times * horizon
    if times[0] != 0:
        x, history = np.r_[0.0, x], np.r_[0.0, history]
    slope = (
        (history[-1] - history[-2]) / (x[-1] - x[-2])
        if rate is None
        else float(rate) / horizon
    )
    return (
        x,
        np.maximum.accumulate(np.maximum(0.0, history)),
        float(np.clip(slope, 0.0, 1.0)),
    )


def _phase_value(x, h, r, energy, beta, packet, periods=8):
    amount = np.asarray(energy, dtype=float)

    # Very few rays may have emerged in the first resolved escape interval.
    # R/(packet*F) is their flux-weighted open time in units of one packet.
    # A reduced initial phase admits channels within the last finite pulse.
    # The square-root cap then returns smoothly to the mature-channel fit.
    def lookup(value):
        return np.interp(value, x, h) + r * np.maximum(value - x[-1], 0.0)

    lower = np.maximum(0.0, amount - packet / 64.0)
    upper = amount + packet / 64.0
    derivative = np.divide(
        lookup(upper) - lookup(lower),
        upper - lower,
        out=np.zeros_like(amount),
        where=upper > lower,
    )
    amount_seen = lookup(amount)
    active = packet * derivative
    age = np.divide(
        amount_seen,
        active,
        out=np.where(amount_seen > 0, np.inf, 0.0),
        where=active > 0,
    )
    phase = np.clip(np.sqrt(np.maximum(0, age)), beta / 3.0, beta)
    shifted = amount + phase * packet
    val = lookup(shifted)
    if periods > 8:
        # Long paths admit a more restricted set of pulse arrival times.
        # Integrate the native instantaneous flux over centred subintervals
        # of each packet. Window narrowing is an empirical transfer model.
        # Subtract the full window so 8L recovers the parent phase exactly.
        halfwidth = 0.5 * np.sqrt(8.0 / periods)
        correction = np.zeros_like(amount)
        for index in range(32):
            centre = amount + (index - 31.5 + phase) * packet
            narrow = (
                lookup(centre + halfwidth * packet)
                - lookup(centre - halfwidth * packet)
            ) / (2.0 * halfwidth)
            full = lookup(centre + 0.5 * packet) - lookup(centre - 0.5 * packet)
            correction += narrow - full
        val = np.maximum(0.0, val + correction)
    return val * np.divide(
        amount, shifted, out=np.zeros_like(amount), where=shifted > 0.0
    )


def _inventory(s, c, upper):
    atoms = np.sum(c, dtype=np.longdouble)
    photons = np.sum(s, dtype=np.longdouble)
    direct = np.sum(c * (1.0 - upper), dtype=np.longdouble)
    return atoms, photons, max(0.0, photons - direct)


def _proxy_fraction(proxy, surplus_per_h):
    if not np.isfinite(proxy) or proxy < 0:
        raise ValueError("Predicted terminal fluence must be finite and nonnegative")
    return (
        float(np.clip(proxy / surplus_per_h, 1.0e-9, 1 - 1.0e-9))
        if surplus_per_h > 0
        else 0.0
    )


def fit(
    samples: Iterable[tuple],
    *,
    redshift=6.5,
    box_len=256.0,
    training_seeds=None,
    escape_proxies=None,
    anchor=None,
    trajectories=None,
) -> dict:
    """Fit the finite-dose phase from training fields and optional cumulative ledgers.

    Optional escape_proxies is an iterable aligned with the seven-element
    training samples. Each mapping contains times, escape_history_per_H,
    anchor_emitted_per_H and optionally escape_rate_per_H. A scalar supports
    forecasting from a single boundary measurement at the common anchor.
    Trajectories, when available, are aligned lists of (source_scale, unused/H).
    """
    allowed = set(SPLITS["train"] if training_seeds is None else training_seeds)
    rows = []
    for seed, s, c, _, _, fine, _ in samples:
        if seed not in allowed:
            raise ValueError(f"Unregistered calibration seed {seed}")
        s, c = _fields(s, c, redshift, box_len)
        fine = np.asarray(fine, dtype=float)
        if (
            fine.shape != s.shape
            or not np.isfinite(fine).all()
            or fine.min() < 0
            or fine.max() > 1
        ):
            raise ValueError("Invalid neutral reference field")
        rows.append((int(seed), s, c, fine))
    if not rows or len({s.shape for _, s, _, _ in rows}) != 1:
        raise ValueError("Need aligned training cubes with common geometry")
    energies = [float(s.mean() / c.mean()) for _, s, c, _ in rows if s.max() > 0]
    anchor = (
        float(np.median(energies))
        if anchor is None and energies
        else (1.0 if anchor is None else float(anchor))
    )
    if not np.isfinite(anchor) or anchor <= 0:
        raise ValueError("Invalid anchor emitted-photon budget")
    proxy_rows = [None] * len(rows) if escape_proxies is None else escape_proxies
    prefixes = [()] * len(rows) if trajectories is None else trajectories
    offsets, observations = [], []
    for (_, s, c, fine), info, trace in zip(rows, proxy_rows, prefixes, strict=True):
        atoms, photons, surplus = _inventory(s, c, local_bound(s, c, redshift, box_len))
        if surplus <= 1.0e-12 * atoms:
            continue
        served = np.sum(c * (1.0 - fine), dtype=np.longdouble)
        if atoms - served <= 1.0e-12 * atoms:
            continue
        e, r = float(photons / atoms), float(max(0.0, photons - served) / atoms)
        if info is None:
            info = _native_history(s, c, 1.0625 * e)
        if isinstance(info, dict):
            x, h, rate = _curve_arrays(
                info["times"],
                info["escape_history_per_H"],
                info["anchor_emitted_per_H"],
                info.get("escape_rate_per_H"),
            )
            curves = [
                (float(frac) * e, float(truth))
                for frac, truth in trace
                if 0 < float(frac) < 1 and truth >= 0
            ]
            curves.append((e, r))
            observations.append((x, h, rate, e / 32.0, curves))
        else:
            v = _proxy_fraction(float(info), float(surplus / atoms))
            if v > 0:
                offsets.append(
                    logit(np.clip(r / (surplus / atoms), 1.0e-9, 1.0 - 1.0e-9))
                    - logit(v)
                )

    # Learn the correction in units of transport time. Fitting a pooled
    # reserve loss would weight a given geometry in proportion to the escape
    # derivative at its openings. Give each independent source pattern one
    # vote and include only epochs where the phase is measurable.
    phase_by_field = []
    measured = 0

    def residual(beta, x, h, rate, energy, dose, target):
        return float(_phase_value(x, h, rate, energy, beta, dose)) - target

    for x, h, rate, dose, curve in observations:
        labels = []
        for energy, target in curve:
            args = (x, h, rate, energy, dose, target)
            left, right = residual(0.0, *args), residual(0.90, *args)
            if target < 1.0e-7 or right - left < 1.0e-7:
                continue
            if left >= 0.0:
                labels.append(0.0)
            elif right <= 0.0:
                labels.append(0.90)
            else:
                labels.append(brentq(residual, 0.0, 0.90, args=args))
        if labels:
            measured += len(labels)
            phase_by_field.append(float(np.mean(labels)))
    phase = float(np.mean(phase_by_field)) if phase_by_field else 0.30
    return {
        "schema": _SCHEMA,
        "redshift": redshift,
        "box_len": box_len,
        "shape": list(rows[0][1].shape),
        "training_seeds": sorted({r[0] for r in rows}),
        "anchor_emitted_per_H": anchor,
        "phase_doses": phase,
        "phase_measurements": measured,
        "inventory_components": "combined boundary and pending",
        "trajectory_points": sum(len(o[-1]) - 1 for o in observations),
        "logit_offset": float(np.median(offsets)) if offsets else 0.0,
    }


def _configuration(model, c, box_len):
    if model["schema"] != _SCHEMA or not np.isclose(
        model["box_len"] / model["shape"][0], box_len / len(c), rtol=1.0e-12, atol=0
    ):
        raise ValueError("Escape-budget training and forecast cell geometry differ")


def response_from_history(
    model,
    source,
    capacity,
    *,
    times,
    escape_history_per_H,
    anchor_emitted_per_H,
    escape_rate_per_H=None,
    packet_emitted_per_H=None,
    periods=8,
    redshift=6.5,
    box_len=256.0,
):
    """Calibrate one fixed-pattern angular curve, limiting d(unused)/d(surplus) to [0,1]."""
    s, c = _fields(source, capacity, redshift, box_len)
    _configuration(model, c, box_len)
    from .island_transport_surrogate import checked_periods

    periods = checked_periods(periods)
    x, h, r = _curve_arrays(
        times, escape_history_per_H, anchor_emitted_per_H, escape_rate_per_H
    )
    if s.max() == 0:
        return {"surplus": [0.0], "unused": [0.0], "slope": 0.0}
    normalized = s * (c.mean() / s.mean())
    # Fixed energies and geometry keep the interpolation invariant to amplitude.
    q = np.unique(np.r_[x, model["anchor_emitted_per_H"]])
    if packet_emitted_per_H is not None and (
        not np.isfinite(packet_emitted_per_H) or packet_emitted_per_H <= 0
    ):
        raise ValueError("Invalid finite exposure packet")
    # Independent endpoint forecasts always emit 32 packets. An explicit
    # packet reproduces a truncated cumulative 32-dose training trajectory.
    packet = q / 32.0 if packet_emitted_per_H is None else packet_emitted_per_H
    raw = _phase_value(x, h, r, q, model["phase_doses"], packet, periods)
    saturated = (x >= 1) & (1.0 - x + h <= 1.0e-12)
    if np.any(saturated):
        # The total reserve must reach E-H at complete ionization. Bounding the
        # previous curve by its first saturated budget preserves continuity and
        # prevents the finite-dose clock from creating neutral atoms there.
        ceiling = max(0.0, float(x[np.flatnonzero(saturated)[0]] - 1.0))
        raw = np.maximum(np.minimum(raw, ceiling), q - 1.0)
    q = np.ascontiguousarray(q)
    s_norm = np.ascontiguousarray(normalized / c.mean())
    c_norm = np.ascontiguousarray(c / c.mean())
    d = np.empty_like(q)
    depth = OPACITY_PREFACTOR * (1.0 + redshift) ** 2 * (box_len / len(c)) / 2.0
    if _library().local_surplus_curve(
        c.size,
        len(q),
        _threads(),
        depth,
        *[a.ctypes.data for a in (s_norm, c_norm, q, d)],
    ):
        raise RuntimeError("Failed to evaluate local finite-opacity surplus")
    d = np.maximum.accumulate(np.maximum(0.0, d))
    # Constant or zero surplus cannot transport any additional photons.
    ids = np.r_[np.diff(d) > 32 * np.finfo(float).eps, True]
    d, raw = d[ids], raw[ids]
    if d[0] > 1.0e-14:
        d, raw = np.r_[0.0, d], np.r_[0.0, raw]
    unused = [0.0]
    for dd, val in zip(np.diff(d), raw[1:], strict=True):
        unused.append(float(np.clip(val, unused[-1], unused[-1] + dd)))
    slope = float((unused[-1] - unused[-2]) / (d[-1] - d[-2])) if len(d) > 1 else 0.0
    return {"surplus": d.tolist(), "unused": unused, "slope": slope}


def prepare_response(
    model, source, capacity, *, redshift=6.5, box_len=256.0, periods=8
):
    """Prepare a reusable response on a shape-normalized high-angle field."""
    s, c = _fields(source, capacity, redshift, box_len)
    anchor = model["anchor_emitted_per_H"]
    energy = float(s.mean() / c.mean())
    extent = max(1.0625 * anchor, 1.04 * energy + anchor / 1024)
    history = _native_history(s, c, extent, spacing=anchor / 1024, periods=periods)
    return response_from_history(
        model, s, c, **history, redshift=redshift, box_len=box_len, periods=periods
    )


def surplus_escape_fraction(
    model, source, capacity, *, redshift=6.5, box_len=256.0, escape_proxy=None
):
    """Return the unabsorbed fraction of the anchor's nonlocal photon surplus."""
    s, c = _fields(source, capacity, redshift, box_len)
    _configuration(model, c, box_len)
    if s.max() == 0:
        return 0.0
    pivot = np.ascontiguousarray(
        s * (model["anchor_emitted_per_H"] * c.mean() / s.mean())
    )
    atoms, _, d = _inventory(pivot, c, local_bound(pivot, c, redshift, box_len))
    if d <= 1.0e-12 * atoms:
        return 0.0
    if escape_proxy is None:
        response = prepare_response(model, pivot, c, redshift=redshift, box_len=box_len)
        return min(1.0, _unused(response, float(d / atoms)) / float(d / atoms))
    frac = _proxy_fraction(escape_proxy, float(d / atoms))
    return float(expit(logit(frac) + model["logit_offset"]))


def _unused(response, d):
    x, y = response["surplus"], response["unused"]
    return float(
        np.interp(d, x, y) + np.clip(response["slope"], 0.0, 1.0) * max(0.0, d - x[-1])
    )


def predict(
    model,
    source,
    capacity,
    *,
    redshift=6.5,
    box_len=256.0,
    upper=None,
    escape_proxy=None,
    response=None,
):
    """Return target neutral mass fraction and unabsorbed photon count.

    The unabsorbed count has a slope between zero and one against surplus;
    hence total local and transported absorption increase with normalization
    until the inventory saturates. The forecast represents boundary plus
    pending photons as one measured inventory.
    """
    s, c = _fields(source, capacity, redshift, box_len)
    _configuration(model, c, box_len)
    u = local_bound(s, c, redshift, box_len) if upper is None else np.asarray(upper)
    if u.shape != c.shape or not np.isfinite(u).all() or u.max() > 1 or u.min() < 0:
        raise ValueError("Invalid local direct-absorption bound")
    atoms, photons, d = _inventory(s, c, u)
    if escape_proxy is not None and response is not None:
        raise ValueError("Provide one escape representation")
    if d == 0:
        reserve = max(0.0, photons - atoms)
    elif escape_proxy is not None:
        f = surplus_escape_fraction(
            model, s, c, redshift=redshift, box_len=box_len, escape_proxy=escape_proxy
        )
        reserve = max(photons - atoms, f * d)
    else:
        if response is None:
            response = prepare_response(model, s, c, redshift=redshift, box_len=box_len)
        reserve = max(photons - atoms, atoms * _unused(response, float(d / atoms)))
    return float(np.clip((atoms - photons + reserve) / atoms, 0.0, 1.0)), float(reserve)
