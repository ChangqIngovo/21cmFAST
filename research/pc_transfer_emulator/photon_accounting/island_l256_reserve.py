"""Select a local reserve correction by holding out whole L256 training seeds.

Each matched pair spans two source distributions at fixed initial conditions.
We scale leakage widths by the rms mismatch of smoothed source and H fields.
A prediction uses no seed, arm, realization identifier or reference field.
"""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter

from . import island_learned_inventory as base
from .island_conditional_inventory import _width
from .island_v3_study import POWER_TOL, RESERVE_ATOL_PER_H, RESERVE_RTOL

_SCHEMA = "paired-local-reserve-v1"
_ARMS = ("falling", "rising")


def _contrast(s, c):
    """Use the middle periodic smoothing scale of the parent inventory."""
    if not s.any():
        return 0.0
    excess = base._pool(s / s.mean() - c / c.mean())
    smoothed = gaussian_filter(excess, max(0.5, 0.09 * len(excess)), mode="wrap")
    return float(np.std(smoothed))


def _geometry(row):
    return {k: row[k] for k in ("redshift", "box_len", "periods")}


def _record(row):
    s, c = base._fields(row["s"], row["c"])
    complete = base._complete_label(row)
    n = c.sum(dtype=np.longdouble)
    e = float(s.sum(dtype=np.longdouble) / n)
    m = float(np.sum(c * row["xhi"], dtype=np.longdouble) / n)
    q = float(row["unabsorbed_per_H"])
    if (
        not np.isfinite([e, q]).all()
        or q < 0
        or abs(m + e - 1 - q) > 1e-8
        or (e == 0 and (q != 0 or np.any(np.asarray(row["xhi"]) != 1)))
    ):
        raise ValueError("Training field contradicts the photon ledger")
    return {
        "energy": e,
        "mass": m,
        "reserve": q,
        "endpoint": complete,
        "contrast": _contrast(s, c) if row["doses"] == 32 else None,
    }


def _group(rows, seeds):
    grouped = defaultdict(lambda: defaultdict(dict))
    ics = {}
    for r in rows:
        seed, arm, k = r["seed"], r["arm"], r["doses"]
        if seed not in seeds or not r["ic"] or ics.setdefault(seed, r["ic"]) != r["ic"]:
            raise ValueError("Inconsistent inventory training seed or IC")
        if (
            arm not in _ARMS
            or r["directions"] != 1536
            or r["periods"] != 8
            or r.get("fidelity", "native_finite_pulse") != "native_finite_pulse"
            or isinstance(k, bool)
            or not isinstance(k, (int, np.integer))
            or not 1 <= k <= 32
            or type(r["parent_sample"]) is not bool
            or (k == 32 and not r["parent_sample"])
        ):
            raise ValueError("Invalid paired training row")
        key = base._geometry_key(len(r["c"]), r["box_len"], r["redshift"], r["periods"])
        series = grouped[key][seed]
        if (arm, k) in series:
            raise ValueError("Duplicate training exposure")
        series[arm, k] = (_record(r), r)
    if len(set(ics.values())) != len(ics):
        raise ValueError("Independent seeds share an inventory training IC")
    return grouped


def _profile(series, arm):
    # Prefixes determine the lower-dose shape. The last point is always a
    # full 32-dose label. Above one photon/H, train on neutral mass directly.
    rows = [rec for (a, _), (rec, _) in sorted(series.items()) if a == arm]
    energy = np.array([rec["energy"] for rec in rows])
    if np.any(np.diff(energy) <= 0):
        raise ValueError("Exposure energies must increase within a trajectory")
    tails = np.array([r["reserve"] if r["energy"] < 1 else r["mass"] for r in rows])
    return {
        "contrast": rows[-1]["contrast"],
        "energy": energy.tolist(),
        "log_width": np.log(_width(energy, tails)).tolist(),
    }


def _head(group):
    return [
        sorted((_profile(series, arm) for arm in _ARMS), key=lambda x: x["contrast"])
        for series in group.values()
    ]


def _log_width(x, contrast, pair):
    a, b = pair
    # Interpolate log(width / rms) between the two nearest arm endpoints
    # with inverse squared distance. Continue the endpoint ratio outside.
    lo, hi = np.log([a["contrast"], b["contrast"]])
    u = np.log(contrast)
    p = np.clip((u - lo) / (hi - lo), 0.0, 1.0) if hi > lo else 0.5
    weight = p * p / (p * p + (1 - p) ** 2)
    ya, yb = (np.interp(x, r["energy"], r["log_width"]) for r in pair)
    return u + (1 - weight) * (ya - lo) + weight * (yb - hi)


def curve(model, source, capacity, *, redshift, box_len, periods=8):
    """Replace an interpolant near measured full-dose yields, preserving both endpoints."""
    parent = model.copy()
    fit = parent.pop("crossfit")
    if fit["schema"] != _SCHEMA:
        raise ValueError("Unsupported paired reserve model")
    grid, q, energy = base.curve(
        parent, source, capacity, redshift=redshift, box_len=box_len, periods=periods
    )
    key = base._geometry_key(len(capacity), box_len, redshift, periods)
    if not energy or key not in fit["heads"]:
        return grid, q, energy
    pairs = fit["heads"][key]
    anchors = [r["energy"][-1] for pair in pairs for r in pair]
    lo, hi = min(anchors), max(anchors)
    pulse = float(np.median(anchors)) / 32
    # One pulse of full correction on either side, fading over one more.
    left = max(0, np.searchsorted(grid, lo - 2 * pulse, side="right") - 1)
    right = min(len(grid) - 1, np.searchsorted(grid, hi + 2 * pulse))
    x = grid[left : right + 1]
    if len(x) < 3:
        return grid, q, energy
    c = _contrast(*base._fields(source, capacity))
    if c <= base.FLOOR:
        return grid, q, energy
    width = np.exp([_log_width(x, c, pair) for pair in pairs])
    pred = np.maximum(x - 1, 0) + width * np.logaddexp(0, -abs(x - 1) / width)
    # Keep the original response whenever two training ICs disagree on the
    # sign of a correction. Otherwise take the smallest supported change.
    pred = np.clip(q[left : right + 1], pred.min(axis=0), pred.max(axis=0))
    fade = np.clip(2 - np.maximum(lo - x, x - hi) / pulse, 0, 1)
    target = q[left : right + 1] + fade * (pred - q[left : right + 1])
    # Both q(E) and E-q(E) must be nondecreasing, including at the two
    # fixed boundaries and any independently certified completion limit.
    low = np.maximum(q[left], q[right] - (x[-1] - x))
    high = np.minimum(q[right], q[left] + (x - x[0]))
    limit = parent["completed_energy_per_H"].get(key)
    if limit is not None:
        high = np.minimum(high, np.maximum(x - 1, limit - 1))
    monotone = np.maximum.accumulate(np.clip(target, low, high))
    absorbed = np.maximum.accumulate(np.minimum(1, x - monotone))
    values = q.copy()
    values[left + 1 : right] = x[1:-1] - absorbed[1:-1]
    return grid, values, energy


def _attach(parent, heads):
    return {**parent, "crossfit": {"schema": _SCHEMA, "heads": heads}}


def _score(model, ref, row):
    mass, reserve = base.predict_mass(model, row["s"], row["c"], **_geometry(row))
    dm = abs(mass - ref["mass"])
    dq = abs(reserve - ref["reserve"])
    # Smallest joint raw and normalized spectral error achievable at this mass.
    b, t = mass, ref["mass"]
    bound = None if ref["endpoint"] else abs(b * b - t * t) / (b * b + t * t)
    return {
        "mass_error": dm,
        "reserve_error": dq,
        "joint_bound": bound,
        "mass_pass": dm <= 0.001,
        "reserve_pass": dq <= max(RESERVE_ATOL_PER_H, RESERVE_RTOL * ref["reserve"]),
        "power_feasible": bound is None or bound <= POWER_TOL,
        "endpoint_match": (mass == 0) == ref["endpoint"],
    }


def _decide(records):
    """Protect both arms and each previously passed field-level check."""
    for row in records:
        a, b = row["baseline"], row["trial"]
        for metric in ("mass_pass", "reserve_pass", "power_feasible", "endpoint_match"):
            if a[metric] and not b[metric]:
                return False, metric + " lost"
    for metric in ("mass_error", "reserve_error", "joint_bound"):
        active = [r for r in records if r["trial"][metric] is not None]
        if not active:
            return False, "no resolved labels"
        changes = []
        for arm in _ARMS:
            change = sum(
                r["trial"][metric] - r["baseline"][metric]
                for r in active
                if r["arm"] == arm
            )
            if change > 0:
                return False, arm + " " + metric + " regression"
            changes.append(change)
        for seed in {r["seed"] for r in active}:
            if (
                sum(
                    r["trial"][metric] - r["baseline"][metric]
                    for r in active
                    if r["seed"] == seed
                )
                > 0
            ):
                return False, f"seed {seed} {metric} regression"
        if sum(changes) >= -np.finfo(float).eps:
            return False, "no improvement in " + metric
    return True, "accepted"


def _eligible(group):
    return (
        len(group) >= 2
        and all(all((arm, 32) in series for arm in _ARMS) for series in group.values())
        and all(
            series[arm, 32][0]["contrast"] > base.FLOOR
            for series in group.values()
            for arm in _ARMS
        )
        and any(
            not series[arm, 32][0]["endpoint"]
            for series in group.values()
            for arm in _ARMS
        )
    )


def fit(parent_inventory, samples, *, training_seeds):
    """Return the selected inventory and grouped training diagnostics.

    Each control fold reproduces the parent fit on its original sample subset.
    Both variants omit the held seed at every epoch, slope and prefix. These
    selection scores require a separate evaluation on independent seeds.
    """
    seeds = set(map(int, training_seeds))
    if (
        parent_inventory.get("schema") != base.SCHEMA
        or set(parent_inventory["training_seeds"]) != seeds
        or any(k in parent_inventory for k in ("survival", "conditional", "crossfit"))
    ):
        raise ValueError("Expected the registered pooled parent inventory")
    rows = list(samples() if callable(samples) else samples)
    groups = _group(rows, seeds)
    report = {"accepted": False, "groups": {}, "training_seeds": sorted(seeds)}
    original = [r for r in rows if r["parent_sample"]]
    if len(seeds) < 3 or {r["seed"] for r in original} != seeds:
        report["reason"] = "insufficient training seed coverage"
        return parent_inventory, report
    selected = {}
    controls = {}
    for key, group in groups.items():
        if not _eligible(group):
            report["groups"][key] = {
                "accepted": False,
                "reason": "insufficient paired active coverage",
            }
            continue
        records = []
        for held, series in group.items():
            if held not in controls:
                controls[held] = base.fit(
                    (r for r in original if r["seed"] != held),
                    training_seeds=seeds - {held},
                )
            control = controls[held]
            train = {seed: values for seed, values in group.items() if seed != held}
            candidate = _attach(control, {key: _head(train)})
            for arm in _ARMS:
                ref, row = series[arm, 32]
                records.append(
                    {
                        "seed": int(held),
                        "arm": arm,
                        "baseline": _score(control, ref, row),
                        "trial": _score(candidate, ref, row),
                    }
                )
        accept, reason = _decide(records)
        report["groups"][key] = {"accepted": accept, "reason": reason, "folds": records}
        if accept:
            selected[key] = _head(group)
    report["accepted"] = bool(selected)
    return (
        _attach(parent_inventory, selected) if selected else parent_inventory
    ), report
